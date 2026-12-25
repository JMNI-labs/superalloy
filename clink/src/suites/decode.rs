use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::Barrier;
use tokio_util::sync::CancellationToken;

use crate::cli::AggMode;
use crate::client::{ChatRequest, ForgeClient};
use crate::models::{
    DecodeCellResult, DecodeDomain, DecodeSuiteResult, ForgeMetricsDelta, ModelInfo,
};
use crate::prompts;
use crate::stats;
use crate::suites::SuiteEvent;

#[derive(Clone, Copy, Debug)]
pub struct DecodeOptions {
    pub c1_decode_tokens: usize,
    pub batched_decode_tokens: usize,
    pub temperature: Option<f64>,
    pub no_thinking: bool,
    pub thinking_budget: Option<u32>,
    pub agg_mode: AggMode,
}

/// Runs the 4-Domain Decode Sweep (**Prose**, **STEM**, **Business**, **Coding**) across
/// configured concurrencies (default `1,2,4` on local Apple Silicon), measuring:
/// - `AGG:OVL` (strict full-C steady-state overlap) and `AGG:SUS` (sustained batch decode span)
/// - `PER-REQ` decode tok/s, content-only `ANS` (excluding `<think>...</think>`)
/// - TTFT p50/p95, ITL p50/p95
/// - Raw `verify_steps/s` and speculative acceptance length `alpha` (`accepted_tokens / steps`)
///   from `forge` `/metrics` deltas (critical for DFlash2 & MTP A/B benchmarking).
#[allow(clippy::too_many_arguments)]
pub async fn run_decode_suite(
    client: &ForgeClient,
    model: &ModelInfo,
    seed: u64,
    run_nonce: u64,
    concurrency_levels: &[usize],
    opts: DecodeOptions,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> DecodeSuiteResult {
    let mut cells = Vec::new();
    let total_cells = DecodeDomain::ALL.len() * concurrency_levels.len();
    let mut idx = 0usize;

    if !cancel.is_cancelled() && !concurrency_levels.is_empty() {
        warmup_decode_engine(
            client,
            model,
            run_nonce,
            concurrency_levels,
            opts,
            cancel,
            emit,
        )
        .await;
    }

    for &domain in &DecodeDomain::ALL {
        for &c in concurrency_levels {
            if cancel.is_cancelled() {
                break;
            }
            idx += 1;
            let target_decode_tokens = if c == 1 && opts.c1_decode_tokens > 0 {
                opts.c1_decode_tokens
            } else {
                opts.batched_decode_tokens
            };
            emit(SuiteEvent::Status(format!(
                "Decode [{idx}/{total_cells}] {} @ C{c} ({target_decode_tokens} tok{})...",
                domain.label(),
                if opts.no_thinking {
                    ", no-think".to_string()
                } else if let Some(b) = opts.thinking_budget {
                    format!(", think≤{b}")
                } else {
                    String::new()
                }
            )));

            let cell = run_decode_cell(
                client,
                model,
                domain,
                c,
                target_decode_tokens,
                opts,
                seed,
                run_nonce,
                cancel,
                emit,
            )
            .await;

            emit(SuiteEvent::DecodeCell(cell.clone()));
            cells.push(cell);
        }
    }

    DecodeSuiteResult { cells }
}

async fn warmup_decode_engine(
    client: &ForgeClient,
    model: &ModelInfo,
    run_nonce: u64,
    concurrency_levels: &[usize],
    opts: DecodeOptions,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) {
    let max_c = concurrency_levels.iter().copied().max().unwrap_or(1);
    let prime_c = max_c.min(8);

    if prime_c > 1 && !cancel.is_cancelled() {
        emit(SuiteEvent::Status(format!(
            "Warming decode pool & batch paths (C{prime_c} × 16 tok, discarded)..."
        )));
        if let Some(lc) = client.live_counters() {
            lc.reset_cell((prime_c * 16) as u64);
        }
        let barrier = Arc::new(Barrier::new(prime_c));
        let mut handles = Vec::with_capacity(prime_c);
        for slot in 0..prime_c {
            let c = client.clone();
            let model_id = model.id.clone();
            let bar = Arc::clone(&barrier);
            let tok = cancel.clone();
            let prompt = format!(
                "[warmup:{run_nonce:016x}:pool:{slot}] Count upward from 1 to 30 separated by commas."
            );
            handles.push(tokio::spawn(async move {
                bar.wait().await;
                let req = build_decode_request(model_id, prompt, 16, opts, Some(slot as u64));
                let _ = c.chat_completions(&req, Some(&tok)).await;
            }));
        }
        for h in handles {
            let _ = h.await;
        }
    }

    if !cancel.is_cancelled() {
        emit(SuiteEvent::Status(
            "Warming C1 decode clocks & Metal 4 replay pipelines (32 tok, discarded)...".into(),
        ));
        if let Some(lc) = client.live_counters() {
            lc.reset_cell(32);
        }
        let prompt = format!(
            "[warmup:{run_nonce:016x}:c1] Count upward from 1 to 50 separated by commas."
        );
        let req = build_decode_request(model.id.clone(), prompt, 32, opts, Some(0));
        let _ = client.chat_completions(&req, Some(cancel)).await;
    }

    if let Some(lc) = client.live_counters() {
        lc.reset_cell(0);
    }
}

fn build_decode_request(
    model_id: String,
    prompt: String,
    max_tokens: usize,
    opts: DecodeOptions,
    seed: Option<u64>,
) -> ChatRequest {
    let mut req = ChatRequest::simple(model_id, prompt, max_tokens);
    req.temperature = opts.temperature;
    req.seed = seed;
    req.stream = true;
    let mut extra = serde_json::Map::new();
    if opts.no_thinking {
        extra.insert("enable_thinking".into(), serde_json::json!(false));
        extra.insert("reasoning_effort".into(), serde_json::json!("none"));
    } else if let Some(budget) = opts.thinking_budget {
        extra.insert("thinking_token_budget".into(), serde_json::json!(budget));
    }
    if !extra.is_empty() {
        req.extra = Some(extra);
    }
    req
}

#[allow(clippy::too_many_arguments)]
async fn run_decode_cell(
    client: &ForgeClient,
    model: &ModelInfo,
    domain: DecodeDomain,
    concurrency: usize,
    target_decode_tokens: usize,
    opts: DecodeOptions,
    seed: u64,
    run_nonce: u64,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> DecodeCellResult {
    let before = client.fetch_metrics().await.ok();
    if let Some(lc) = client.live_counters() {
        lc.reset_cell((concurrency * target_decode_tokens) as u64);
    }
    let barrier = Arc::new(Barrier::new(concurrency));
    let wall_start = Instant::now();

    let step_samples: Arc<Mutex<Vec<(f64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let gen_samples: Arc<Mutex<Vec<(f64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    if let Some(ref b) = before {
        step_samples
            .lock()
            .unwrap()
            .push((0.0, b.effective_steps_counter()));
        gen_samples.lock().unwrap().push((0.0, b.generated_tokens));
    }
    let poll_cancel = CancellationToken::new();
    let poll_handle = {
        let c = client.clone();
        let ss = Arc::clone(&step_samples);
        let gs = Arc::clone(&gen_samples);
        let pc = poll_cancel.clone();
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_millis(500));
            iv.tick().await;
            loop {
                tokio::select! {
                    _ = pc.cancelled() => break,
                    _ = iv.tick() => {
                        if let Ok(m) = c.fetch_metrics().await {
                            let t = wall_start.elapsed().as_secs_f64();
                            let steps_n = m.effective_steps_counter();
                            if let Ok(mut guard) = ss.lock() {
                                guard.push((t, steps_n));
                            }
                            if let Ok(mut guard) = gs.lock() {
                                guard.push((t, m.generated_tokens));
                            }
                        }
                    }
                }
            }
        })
    };

    let mut handles = Vec::with_capacity(concurrency);
    for slot in 0..concurrency {
        let c = client.clone();
        let model_id = model.id.clone();
        let bar = Arc::clone(&barrier);
        let tok = cancel.clone();
        let prompt = prompts::decode_prompt(domain, seed, run_nonce, slot, target_decode_tokens);
        let req_seed = seed
            .wrapping_add((domain as u64) * 1009)
            .wrapping_add((concurrency as u64) * 131)
            .wrapping_add(slot as u64);

        handles.push(tokio::spawn(async move {
            bar.wait().await;
            let req = build_decode_request(
                model_id,
                prompt,
                target_decode_tokens,
                opts,
                Some(req_seed),
            );
            c.chat_completions(&req, Some(&tok)).await
        }));
    }

    let mut observations = Vec::with_capacity(concurrency);
    let mut join_errors: Vec<String> = Vec::new();
    for h in handles {
        match h.await {
            Ok(obs) => {
                if !obs.ok {
                    let reason = obs
                        .error
                        .clone()
                        .unwrap_or_else(|| format!("HTTP {}", obs.http_status));
                    emit(SuiteEvent::Error(format!(
                        "Decode {} C{} failed: {reason}",
                        domain.label(),
                        concurrency
                    )));
                }
                observations.push(obs);
            }
            Err(je) => {
                let msg = format!("task join error: {je}");
                emit(SuiteEvent::Error(format!(
                    "Decode {} C{} failed: {msg}",
                    domain.label(),
                    concurrency
                )));
                join_errors.push(msg);
            }
        }
    }

    let wall_s = wall_start.elapsed().as_secs_f64().max(0.0001);
    poll_cancel.cancel();
    let _ = poll_handle.await;
    let after = client.fetch_metrics().await.ok();
    if let Some(ref a) = after {
        step_samples
            .lock()
            .unwrap()
            .push((wall_s, a.effective_steps_counter()));
        gen_samples.lock().unwrap().push((wall_s, a.generated_tokens));
    }

    let mut ttfts = Vec::new();
    let mut ttfas = Vec::new();
    let mut all_itls = Vec::new();
    let mut req_tok_s = Vec::new();
    let mut req_peak_1s = Vec::new();
    let mut merged_token_ts_s = Vec::new();
    let mut merged_answer_ts_s = Vec::new();
    let mut stream_spans: Vec<StreamDecodeSpan> = Vec::new();
    let mut first_token_times_s: Vec<f64> = Vec::new();
    let mut total_chunks = 0usize;
    let mut total_reasoning_chunks = 0usize;
    let mut total_answer_chunks = 0usize;
    let mut total_completion_tokens = 0u64;
    let mut streams_with_tokens = 0usize;
    let mut first_token_s: Option<f64> = None;
    let mut last_token_s: Option<f64> = None;
    let mut earliest_finish_s: Option<f64> = None;
    let mut ok_streams_with_answers = 0usize;
    let mut max_first_ans_s: Option<f64> = None;
    let mut earliest_ans_finish_s: Option<f64> = None;
    let mut requests_ok = 0usize;
    let mut requests_failed = join_errors.len();
    let mut early_stops = 0usize;
    let mut hygiene_issues = 0usize;
    let mut any_silently_suppressed = false;
    let mut error_samples: Vec<String> = join_errors.into_iter().take(5).collect();

    for obs in &observations {
        if obs.ok {
            requests_ok += 1;
        } else {
            requests_failed += 1;
            let err = obs
                .error
                .clone()
                .unwrap_or_else(|| format!("HTTP {} (unknown error)", obs.http_status));
            if error_samples.len() < 5 && !error_samples.contains(&err) {
                error_samples.push(err);
            }
        }
        if !obs.hygiene.is_clean() {
            hygiene_issues += 1;
        }
        if let Some(t) = obs.ttft_ms {
            ttfts.push(t);
        }
        if let Some(t) = obs.ttfa_ms {
            ttfas.push(t);
        }
        all_itls.extend_from_slice(&obs.itl_ms);
        if let Some(tps) = obs.decode_tok_s {
            req_tok_s.push(tps);
        }
        if let Some(pk) = obs.peak_1s_tok_s {
            req_peak_1s.push(pk);
        }

        let ct = obs.completion_tokens.unwrap_or(obs.token_instants.len() as u64);
        total_completion_tokens += ct;
        if obs.ok && (ct as usize) < (target_decode_tokens * 8) / 10 {
            early_stops += 1;
        }

        let stream_first = obs
            .first_token_instant
            .or_else(|| obs.token_instants.first().copied());
        let stream_last = match (obs.token_instants.last().copied(), obs.finish_instant) {
            (Some(lt), Some(fin)) => Some(lt.max(fin)),
            (Some(lt), None) => Some(lt),
            (None, Some(fin)) if stream_first.is_some() => Some(fin),
            _ => None,
        };
        let chunk_ts_s: Vec<f64> = obs
            .token_instants
            .iter()
            .map(|&inst| inst.saturating_duration_since(wall_start).as_secs_f64())
            .collect();

        if let (Some(first_inst), Some(last_inst)) = (stream_first, stream_last) {
            streams_with_tokens += 1;
            let f_s = first_inst.saturating_duration_since(wall_start).as_secs_f64();
            let l_s = last_inst.saturating_duration_since(wall_start).as_secs_f64();
            first_token_times_s.push(f_s);
            first_token_s = Some(first_token_s.map_or(f_s, |cur| cur.min(f_s)));
            last_token_s = Some(last_token_s.map_or(l_s, |cur| cur.max(l_s)));
            if obs.ok {
                earliest_finish_s = Some(earliest_finish_s.map_or(l_s, |cur| cur.min(l_s)));
                let span = StreamDecodeSpan {
                    first_s: f_s,
                    finish_s: l_s,
                    completion_tokens: ct,
                    chunk_ts_s: chunk_ts_s.clone(),
                };
                if !span.chunks_cover_stream() {
                    any_silently_suppressed = true;
                }
                stream_spans.push(span);
            }
        }
        if obs.ok
            && let (Some(&first_ans), Some(&last_ans)) =
                (obs.answer_instants.first(), obs.answer_instants.last())
        {
            ok_streams_with_answers += 1;
            let fa_s = first_ans.saturating_duration_since(wall_start).as_secs_f64();
            let la_s = last_ans.saturating_duration_since(wall_start).as_secs_f64();
            max_first_ans_s = Some(max_first_ans_s.map_or(fa_s, |cur| cur.max(fa_s)));
            earliest_ans_finish_s = Some(earliest_ans_finish_s.map_or(la_s, |cur| cur.min(la_s)));
        }
        merged_token_ts_s.extend_from_slice(&chunk_ts_s);
        for &inst in &obs.answer_instants {
            merged_answer_ts_s.push(inst.saturating_duration_since(wall_start).as_secs_f64());
        }
        total_chunks += obs.token_instants.len();
        total_reasoning_chunks += obs.reasoning_instants.len();
        total_answer_chunks += obs.answer_instants.len();
    }

    let ttft_stats = stats::summarize(&ttfts);
    let ttfa_stats = stats::summarize(&ttfas);
    let itl_stats = stats::summarize(&all_itls);
    let req_decode_stats = stats::summarize(&req_tok_s);
    let peak_1s_req_stats = stats::summarize(&req_peak_1s);

    let weight = if !any_silently_suppressed && total_chunks > 0 && total_completion_tokens > 0 {
        (total_completion_tokens as f64 / total_chunks as f64).clamp(0.5, 16.0)
    } else {
        1.0
    };
    let client_peak_1s = (!any_silently_suppressed)
        .then(|| stats::peak_window_rate(&merged_token_ts_s, weight, 1.0))
        .flatten();
    let server_peak_1s_tok = stats::peak_counter_window_rate(&gen_samples.lock().unwrap(), 1.0);
    let peak_1s_agg_tok_s = client_peak_1s.or(server_peak_1s_tok);
    let peak_3s_agg_tok_s = (!any_silently_suppressed)
        .then(|| stats::peak_window_rate(&merged_token_ts_s, weight, 3.0))
        .flatten();

    let answer_peak_1s_agg_tok_s = stats::peak_window_rate(&merged_answer_ts_s, weight, 1.0);
    let answer_agg_tok_s = if merged_answer_ts_s.len() >= 2 {
        let mut sorted = merged_answer_ts_s.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let span = sorted[sorted.len() - 1] - sorted[0];
        (span > 0.01).then(|| ((sorted.len() - 1) as f64 * weight) / span)
    } else {
        None
    };
    let answer_overlap_agg_tok_s = compute_overlap_rate(
        &merged_answer_ts_s,
        weight,
        ok_streams_with_answers,
        max_first_ans_s,
        earliest_ans_finish_s,
        None,
    )
    .map(|(_, rate)| rate);
    let answer_share_pct = if total_chunks > 0 {
        Some((total_answer_chunks as f64 / total_chunks as f64) * 100.0)
    } else {
        None
    };

    let peak_1s_verify_steps_per_sec =
        stats::peak_counter_window_rate(&step_samples.lock().unwrap(), 1.0);

    let median_first_token_s = if !first_token_times_s.is_empty() {
        Some(stats::summarize(&first_token_times_s).p50)
    } else {
        (ttft_stats.count > 0).then_some(ttft_stats.p50 / 1000.0)
    };
    let (decode_window_s, sustained_agg_tok_s) = compute_decode_phase_metrics(
        wall_s,
        total_completion_tokens,
        streams_with_tokens,
        first_token_s,
        last_token_s,
        earliest_finish_s,
        median_first_token_s,
    );
    let overlap_result = compute_streams_overlap_rate(&stream_spans);
    let overlap_window_s = overlap_result.map(|(w, _)| w);
    let overlap_agg_tok_s = overlap_result.map(|(_, r)| r);
    let aggregate_tok_s = match opts.agg_mode {
        AggMode::Overlap => overlap_agg_tok_s.unwrap_or(sustained_agg_tok_s),
        AggMode::Sustained => sustained_agg_tok_s,
    };
    let metrics_delta = match (before, after) {
        (Some(b), Some(a)) => Some(ForgeMetricsDelta::between(&b, &a, decode_window_s)),
        _ => None,
    };

    DecodeCellResult {
        domain,
        concurrency,
        target_decode_tokens,
        wall_s,
        decode_window_s,
        overlap_window_s,
        requests_ok,
        requests_failed,
        early_stops,
        total_completion_tokens,
        total_reasoning_chunks,
        total_answer_chunks,
        answer_share_pct,
        aggregate_tok_s,
        overlap_agg_tok_s,
        sustained_agg_tok_s: Some(sustained_agg_tok_s),
        peak_1s_agg_tok_s,
        peak_3s_agg_tok_s,
        answer_agg_tok_s,
        answer_overlap_agg_tok_s,
        answer_peak_1s_agg_tok_s,
        peak_1s_req_tok_s: peak_1s_req_stats,
        ttft_ms: ttft_stats,
        ttfa_ms: ttfa_stats,
        itl_ms: itl_stats,
        request_decode_tok_s: req_decode_stats,
        verify_steps_per_sec: metrics_delta.as_ref().and_then(|d| d.verify_steps_per_sec),
        peak_1s_verify_steps_per_sec,
        draft_steps_per_sec: metrics_delta.as_ref().and_then(|d| d.draft_steps_per_sec),
        speculative_acceptance_rate: metrics_delta
            .as_ref()
            .and_then(|d| d.speculative_acceptance_rate),
        speculative_alpha: metrics_delta.as_ref().and_then(|d| d.speculative_alpha),
        tokens_per_verify_step: metrics_delta
            .as_ref()
            .and_then(|d| d.tokens_per_verify_step),
        effective_weight_bandwidth_gb_s: metrics_delta
            .as_ref()
            .and_then(|d| d.effective_weight_bandwidth_gb_s),
        hygiene_issues,
        error_samples,
        metrics_delta,
    }
}

pub(crate) fn compute_decode_phase_metrics(
    wall_s: f64,
    total_completion_tokens: u64,
    streams_with_tokens: usize,
    first_token_s: Option<f64>,
    last_token_s: Option<f64>,
    earliest_finish_s: Option<f64>,
    median_ttft_s: Option<f64>,
) -> (f64, f64) {
    let end_s = last_token_s.unwrap_or(wall_s).max(0.0001);
    let start_s = match (first_token_s, earliest_finish_s, median_ttft_s) {
        (Some(ft), Some(ef), Some(med)) if med < ef => med.max(ft),
        (Some(ft), _, _) => ft,
        _ => 0.0,
    };
    let raw_span = end_s - start_s;
    let decode_window_s = if raw_span > 0.005 {
        raw_span
    } else {
        wall_s.max(0.0001)
    };
    let decode_tokens = if total_completion_tokens > streams_with_tokens as u64 && raw_span > 0.005
    {
        total_completion_tokens - streams_with_tokens as u64
    } else {
        total_completion_tokens
    };
    (decode_window_s, decode_tokens as f64 / decode_window_s)
}

#[derive(Clone, Debug)]
pub(crate) struct StreamDecodeSpan {
    pub first_s: f64,
    pub finish_s: f64,
    pub completion_tokens: u64,
    pub chunk_ts_s: Vec<f64>,
}

impl StreamDecodeSpan {
    /// Returns true if recorded SSE chunk timestamps actually cover the stream's full decode span
    /// (as opposed to a server that silently stopped emitting SSE events mid-stream while
    /// continuing to decode internally).
    pub(crate) fn chunks_cover_stream(&self) -> bool {
        let decode_chunks = self.chunk_ts_s.len().saturating_sub(1);
        if decode_chunks == 0 {
            return false;
        }
        let span = (self.finish_s - self.first_s).max(0.0);
        if span <= 0.005 {
            return true;
        }
        let last_chunk_s = self.chunk_ts_s.last().copied().unwrap_or(self.first_s);
        let trailing_gap = (self.finish_s - last_chunk_s).max(0.0);
        trailing_gap <= 0.25_f64.max(0.20 * span)
    }
}

/// Computes the exact full-C overlap aggregate tok/s across `[max_i first_s, min_i finish_s]`
/// using per-stream decode burst weights (handling heterogeneous speculative acceptance lengths
/// and multi-token bursts accurately, plus linear proration if a server silently suppressed SSE
/// chunks mid-stream).
pub(crate) fn compute_streams_overlap_rate(streams: &[StreamDecodeSpan]) -> Option<(f64, f64)> {
    if streams.is_empty() {
        return None;
    }
    let start_s = streams
        .iter()
        .map(|s| s.first_s)
        .reduce(f64::max)?;
    let end_s = streams
        .iter()
        .map(|s| s.finish_s)
        .reduce(f64::min)?;
    let overlap_s = end_s - start_s;
    if overlap_s < 0.05 {
        return None;
    }
    if streams.len() == 1 {
        let ct = streams[0].completion_tokens;
        let decode_toks = if ct > 1 { (ct - 1) as f64 } else { ct as f64 };
        if decode_toks <= 0.0 {
            return None;
        }
        return Some((overlap_s, decode_toks / overlap_s));
    }

    let mut total_overlap_tokens = 0.0_f64;
    for s in streams {
        let decode_toks = s.completion_tokens.saturating_sub(1) as f64;
        if decode_toks <= 0.0 {
            continue;
        }
        if s.chunks_cover_stream() {
            let total_decode_chunks = s.chunk_ts_s.len().saturating_sub(1);
            let per_burst_weight = decode_toks / total_decode_chunks as f64;
            let in_win = s.chunk_ts_s[1..]
                .iter()
                .filter(|&&t| t > start_s && t <= end_s)
                .count();
            total_overlap_tokens += in_win as f64 * per_burst_weight;
        } else {
            let stream_span = (s.finish_s - s.first_s).max(1e-6);
            total_overlap_tokens += decode_toks * (overlap_s / stream_span);
        }
    }
    if total_overlap_tokens <= 0.0 {
        return None;
    }
    Some((overlap_s, total_overlap_tokens / overlap_s))
}

pub(crate) fn compute_overlap_rate(
    timestamps_s: &[f64],
    weight: f64,
    ok_streams: usize,
    max_ttft_s: Option<f64>,
    earliest_finish_s: Option<f64>,
    exact_c1_decode_tokens: Option<f64>,
) -> Option<(f64, f64)> {
    if ok_streams == 0 || weight <= 0.0 {
        return None;
    }
    let (start_s, end_s) = (max_ttft_s?, earliest_finish_s?);
    let overlap_s = end_s - start_s;
    if overlap_s < 0.05 {
        return None;
    }
    if ok_streams == 1
        && let Some(exact_toks) = exact_c1_decode_tokens
    {
        return Some((overlap_s, exact_toks / overlap_s));
    }
    let in_window = timestamps_s
        .iter()
        .filter(|&&t| t > start_s && t <= end_s)
        .count();
    if in_window < 2 {
        return None;
    }
    Some((overlap_s, (in_window as f64 * weight) / overlap_s))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_stream(
        first_s: f64,
        itl_s: f64,
        decode_bursts: usize,
        completion_tokens: u64,
    ) -> StreamDecodeSpan {
        let mut ts = Vec::with_capacity(decode_bursts + 1);
        ts.push(first_s);
        for i in 1..=decode_bursts {
            ts.push(first_s + i as f64 * itl_s);
        }
        let finish_s = *ts.last().unwrap();
        StreamDecodeSpan {
            first_s,
            finish_s,
            completion_tokens,
            chunk_ts_s: ts,
        }
    }

    #[test]
    fn overlap_window_excludes_ramp_up_and_straggler_tail() {
        let starts = [0.2_f64, 0.4, 0.6, 0.8];
        let counts = [100usize, 100, 100, 200];
        let mut ts = Vec::new();
        let mut streams = Vec::new();
        for (&s, &n) in starts.iter().zip(counts.iter()) {
            ts.push(s);
            for i in 1..=n {
                ts.push(s + i as f64 * 0.04);
            }
            streams.push(make_stream(s, 0.04, n, (n + 1) as u64));
        }
        let (ovl_w, ovl_r) =
            compute_overlap_rate(&ts, 1.0, 4, Some(0.8), Some(4.2), None).unwrap();
        assert!((ovl_w - 3.4).abs() < 1e-6);
        assert!((98.5..=101.5).contains(&ovl_r));

        let (s_ovl_w, s_ovl_r) = compute_streams_overlap_rate(&streams).unwrap();
        assert!((s_ovl_w - 3.4).abs() < 1e-6);
        assert!((98.5..=101.5).contains(&s_ovl_r));
    }

    #[test]
    fn c1_single_token_agg_matches_per_req_in_overlap_and_sustained() {
        // 512 tokens at 16ms ITL => 511 / (511 * 0.016) = 62.5 tok/s
        let stream = make_stream(0.30, 0.016, 511, 512);
        let req_tok_s = 511.0 / (stream.finish_s - stream.first_s);
        let (ovl_w, ovl_r) = compute_streams_overlap_rate(&[stream.clone()]).unwrap();
        let (sus_w, sus_r) = compute_decode_phase_metrics(
            stream.finish_s,
            512,
            1,
            Some(stream.first_s),
            Some(stream.finish_s),
            Some(stream.finish_s),
            Some(stream.first_s),
        );
        assert!((ovl_w - sus_w).abs() < 1e-9);
        assert!((ovl_r - req_tok_s).abs() < 1e-6);
        assert!((sus_r - req_tok_s).abs() < 1e-6);
        assert!((req_tok_s - 62.5).abs() < 1e-6);
    }

    #[test]
    fn c1_multi_token_speculative_burst_agg_matches_per_req() {
        // Coding C1 with MTP alpha = 2.52: 1024 tokens across 406 decode bursts at 15.2ms ITL.
        // True rate = 1023 / (406 * 0.0152) = 165.77 tok/s.
        let stream = make_stream(0.25, 0.0152, 406, 1024);
        let req_tok_s = 1023.0 / (stream.finish_s - stream.first_s);
        let (_, ovl_r) = compute_streams_overlap_rate(&[stream.clone()]).unwrap();
        let (_, sus_r) = compute_decode_phase_metrics(
            stream.finish_s,
            1024,
            1,
            Some(stream.first_s),
            Some(stream.finish_s),
            Some(stream.finish_s),
            Some(stream.first_s),
        );
        assert!((ovl_r - req_tok_s).abs() < 1e-6);
        assert!((sus_r - req_tok_s).abs() < 1e-6);
        assert!((164.0..=167.0).contains(&ovl_r));
    }

    #[test]
    fn c1_and_c16_silently_suppressed_streams_never_inflate_agg() {
        // Reproduces thinking_token_budget=64 where only the first 20 chunks (~0.304s) had visible
        // timestamps while the stream actually finished at t=6.42s with 1024 completion tokens.
        let mut first_20_ts = Vec::with_capacity(21);
        for i in 0..=20 {
            first_20_ts.push(0.25 + i as f64 * 0.0152);
        }
        let c1_suppressed = StreamDecodeSpan {
            first_s: 0.25,
            finish_s: 6.4212,
            completion_tokens: 1024,
            chunk_ts_s: first_20_ts,
        };
        assert!(!c1_suppressed.chunks_cover_stream());
        let expected_c1 = 1023.0 / (6.4212 - 0.25);
        let (_, ovl_c1) = compute_streams_overlap_rate(&[c1_suppressed.clone()]).unwrap();
        let (_, sus_c1) = compute_decode_phase_metrics(
            6.4212,
            1024,
            1,
            Some(0.25),
            Some(6.4212),
            Some(6.4212),
            Some(0.25),
        );
        assert!((ovl_c1 - expected_c1).abs() < 1e-6);
        assert!((sus_c1 - expected_c1).abs() < 1e-6);

        // C=16 suppressed streams at ~34.7 tok/s per request (512 tokens over 14.726s each).
        // True aggregate = 16 * 34.7 = 555.2 tok/s (NEVER 4626.5 tok/s!).
        let mut c16_streams = Vec::with_capacity(16);
        for i in 0..16 {
            let f_s = 0.20 + i as f64 * 0.02;
            let finish_s = f_s + 511.0 / 34.7;
            let mut ts = Vec::with_capacity(64);
            for k in 0..64 {
                ts.push(f_s + k as f64 * 0.028);
            }
            c16_streams.push(StreamDecodeSpan {
                first_s: f_s,
                finish_s,
                completion_tokens: 512,
                chunk_ts_s: ts,
            });
        }
        let (_, ovl_c16) = compute_streams_overlap_rate(&c16_streams).unwrap();
        let first_s = c16_streams.iter().map(|s| s.first_s).reduce(f64::min).unwrap();
        let last_s = c16_streams.iter().map(|s| s.finish_s).reduce(f64::max).unwrap();
        let ef_s = c16_streams.iter().map(|s| s.finish_s).reduce(f64::min).unwrap();
        let med_s = 0.20 + 7.5 * 0.02;
        let (_, sus_c16) = compute_decode_phase_metrics(
            last_s,
            16 * 512,
            16,
            Some(first_s),
            Some(last_s),
            Some(ef_s),
            Some(med_s),
        );
        assert!(
            (550.0..=560.0).contains(&ovl_c16),
            "expected C16 overlap ~555 tok/s, got {ovl_c16}"
        );
        assert!(
            (540.0..=560.0).contains(&sus_c16),
            "expected C16 sustained ~550 tok/s, got {sus_c16}"
        );
    }

    #[test]
    fn c4_heterogeneous_speculative_bursts_compute_exact_overlap_and_sustained() {
        // Stream 0: alpha=3.0 (170 bursts * 18ms = 3.06s, 511 decode tok => 167.0 tok/s)
        // Streams 1..4: alpha=2.0 (255 bursts * 18ms = 4.59s, 511 decode tok => 111.3 tok/s)
        // True full-C4 overlap rate = 167.0 + 3 * 111.3 = 500.9 tok/s.
        let streams = vec![
            make_stream(0.20, 0.018, 170, 512),
            make_stream(0.22, 0.018, 255, 512),
            make_stream(0.24, 0.018, 255, 512),
            make_stream(0.26, 0.018, 255, 512),
        ];
        let (ovl_w, ovl_r) = compute_streams_overlap_rate(&streams).unwrap();
        assert!((ovl_w - 3.0).abs() < 0.01);
        assert!(
            (495.0..=507.0).contains(&ovl_r),
            "expected C4 heterogeneous overlap ~501 tok/s, got {ovl_r}"
        );

        let first_s = 0.20;
        let med_s = 0.23;
        let ef_s = streams[0].finish_s;
        let last_s = streams[3].finish_s;
        let (_, sus_r) = compute_decode_phase_metrics(
            last_s,
            4 * 512,
            4,
            Some(first_s),
            Some(last_s),
            Some(ef_s),
            Some(med_s),
        );
        // Sustained includes straggler tail after stream 0 finishes at 3.26s until 4.85s:
        // 2044 / (4.85 - 0.23) = 442.4 tok/s
        assert!(
            (438.0..=447.0).contains(&sus_r),
            "expected C4 sustained ~442 tok/s, got {sus_r}"
        );
    }

    #[test]
    fn c16_matched_concurrent_streams_equal_16x_per_req() {
        // 16 matched streams, 512 tokens each, 28ms ITL (35.71 tok/s each => 571.4 tok/s aggregate)
        let mut streams = Vec::with_capacity(16);
        for i in 0..16 {
            streams.push(make_stream(0.15 + i as f64 * 0.01, 0.028, 511, 512));
        }
        let per_req = 511.0 / (511.0 * 0.028);
        let expected_agg = 16.0 * per_req;
        let (_, ovl_r) = compute_streams_overlap_rate(&streams).unwrap();
        let first_s = streams[0].first_s;
        let med_s = 0.15 + 7.5 * 0.01;
        let ef_s = streams[0].finish_s;
        let last_s = streams[15].finish_s;
        let (_, sus_r) = compute_decode_phase_metrics(
            last_s,
            16 * 512,
            16,
            Some(first_s),
            Some(last_s),
            Some(ef_s),
            Some(med_s),
        );
        assert!(
            (ovl_r - expected_agg).abs() / expected_agg < 0.01,
            "overlap {ovl_r} should be within 1% of {expected_agg}"
        );
        assert!(
            (sus_r - expected_agg).abs() / expected_agg < 0.02,
            "sustained {sus_r} should be within 2% of {expected_agg}"
        );
    }
}
