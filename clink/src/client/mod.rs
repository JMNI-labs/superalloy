pub mod calibrate;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use futures_util::StreamExt;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::hygiene;
use crate::models::{
    ApiProtocol, ForgeMetrics, ModelInfo, ObservedToolCall, RequestObservation,
};
use crate::stats;

/// Lock-free atomic counters updated on every streamed SSE chunk so the TUI can render
/// real-time tok/s, thinking-vs-content phase, and progress bars without waiting for completion.
#[derive(Default, Debug)]
pub struct LiveCounters {
    pub active_requests: AtomicU64,
    pub total_chunks: AtomicU64,
    pub reasoning_chunks: AtomicU64,
    pub answer_chunks: AtomicU64,
    pub cell_reasoning: AtomicU64,
    pub cell_answer: AtomicU64,
    pub cell_target_tokens: AtomicU64,
}

impl LiveCounters {
    pub fn reset_cell(&self, target_tokens: u64) {
        self.cell_reasoning.store(0, Ordering::Relaxed);
        self.cell_answer.store(0, Ordering::Relaxed);
        self.cell_target_tokens
            .store(target_tokens, Ordering::Relaxed);
    }
}

struct ActiveGuard(Option<Arc<LiveCounters>>);
impl Drop for ActiveGuard {
    fn drop(&mut self) {
        if let Some(ref c) = self.0 {
            c.active_requests.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

#[derive(Clone)]
pub struct ForgeClient {
    base_url: String,
    api_key: Option<String>,
    http: reqwest::Client,
    live: Option<Arc<LiveCounters>>,
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Value>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f64>,
    pub seed: Option<u64>,
    pub stream: bool,
    pub stop: Option<Vec<String>>,
    pub tools: Option<Vec<Value>>,
    pub response_format: Option<Value>,
    pub logprobs: Option<usize>,
    pub extra: Option<serde_json::Map<String, Value>>,
}

impl ChatRequest {
    pub fn simple(
        model: impl Into<String>,
        user_prompt: impl Into<String>,
        max_tokens: usize,
    ) -> Self {
        Self {
            model: model.into(),
            messages: vec![json!({"role": "user", "content": user_prompt.into()})],
            max_tokens: Some(max_tokens),
            temperature: None,
            seed: Some(42),
            stream: true,
            stop: None,
            tools: None,
            response_format: None,
            logprobs: None,
            extra: None,
        }
    }

    pub fn unbounded(
        model: impl Into<String>,
        system_prompt: impl Into<String>,
        user_prompt: impl Into<String>,
    ) -> Self {
        Self {
            model: model.into(),
            messages: vec![
                json!({"role": "system", "content": system_prompt.into()}),
                json!({"role": "user", "content": user_prompt.into()}),
            ],
            max_tokens: None,
            temperature: None,
            seed: Some(42),
            stream: true,
            stop: None,
            tools: None,
            response_format: None,
            logprobs: None,
            extra: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: Option<f64>,
    pub seed: Option<u64>,
    pub stream: bool,
    pub stop: Option<Vec<String>>,
    pub logprobs: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct AnthropicRequest {
    pub model: String,
    pub messages: Vec<Value>,
    pub system: Option<String>,
    pub max_tokens: usize,
    pub temperature: Option<f64>,
    pub stream: bool,
    pub stop_sequences: Option<Vec<String>>,
    pub tools: Option<Vec<Value>>,
}

#[derive(Clone, Debug)]
pub struct ResponsesRequest {
    pub model: String,
    pub input: String,
    pub max_output_tokens: usize,
    pub temperature: Option<f64>,
    pub stream: bool,
}

impl ForgeClient {
    pub fn new(base_url: &str, api_key: Option<String>) -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(1800))
            .pool_max_idle_per_host(64)
            .build()
            .context("failed to build reqwest client")?;
        Ok(Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            api_key,
            http,
            live: None,
        })
    }

    pub fn with_live_counters(mut self, live: Arc<LiveCounters>) -> Self {
        self.live = Some(live);
        self
    }

    pub fn live_counters(&self) -> Option<&Arc<LiveCounters>> {
        self.live.as_ref()
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn auth_headers(&self, anthropic: bool) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(ref key) = self.api_key {
            if let Ok(v) = HeaderValue::from_str(&format!("Bearer {key}")) {
                h.insert(AUTHORIZATION, v);
            }
            if anthropic && let Ok(v) = HeaderValue::from_str(key) {
                h.insert("x-api-key", v);
            }
        }
        if anthropic {
            h.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        }
        h
    }

    pub async fn check_health(&self) -> Result<bool> {
        let url = format!("{}/health", self.base_url);
        let resp = self
            .http
            .get(&url)
            .timeout(Duration::from_secs(3))
            .send()
            .await?;
        Ok(resp.status().is_success())
    }

    /// Scrapes `forge` `GET /metrics` (Prometheus exposition 0.0.4 or JSON fallback).
    pub async fn fetch_metrics(&self) -> Result<ForgeMetrics> {
        let url = format!("{}/metrics", self.base_url);
        let resp = self
            .http
            .get(&url)
            .timeout(Duration::from_secs(3))
            .send()
            .await?;
        if !resp.status().is_success() {
            bail!("GET /metrics returned HTTP {}", resp.status());
        }
        let body = resp.text().await?;
        let trimmed = body.trim();
        if trimmed.starts_with('{') {
            return parse_json_metrics(trimmed);
        }
        Ok(parse_prometheus_metrics(trimmed))
    }

    pub async fn fetch_models(&self) -> Result<(Vec<ModelInfo>, Value)> {
        let url = format!("{}/v1/models", self.base_url);
        let resp = self
            .http
            .get(&url)
            .headers(self.auth_headers(false))
            .timeout(Duration::from_secs(5))
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            bail!("GET /v1/models returned HTTP {status}: {body}");
        }
        let raw: Value = resp.json().await?;
        let mut models = Vec::new();
        for card in raw["data"].as_array().into_iter().flatten() {
            let meta = &card["superalloy"];
            let allow_logprobs = card["permission"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|p| p["allow_logprobs"].as_bool())
                .unwrap_or(false)
                || meta["max_top_logprobs"].as_u64().unwrap_or(0) > 0;
            let input_modalities = meta["input_modalities"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                })
                .unwrap_or_else(|| vec!["text".into()]);

            let default_temperature = meta["sampling_defaults"]["temperature"].as_f64();
            let has_sampling_ranges = meta.get("sampling_ranges").is_some_and(|v| v.is_object());
            let temperature_range = meta["sampling_ranges"]["temperature"]
                .as_object()
                .and_then(|obj| Some((obj.get("min")?.as_f64()?, obj.get("max")?.as_f64()?)));

            models.push(ModelInfo {
                id: card["id"].as_str().unwrap_or_default().to_string(),
                root: card["root"].as_str().map(str::to_owned),
                max_model_len: card["max_model_len"]
                    .as_u64()
                    .or_else(|| meta["max_model_len"].as_u64())
                    .map(|v| v as usize),
                allow_logprobs,
                max_top_logprobs: meta["max_top_logprobs"].as_u64().map(|v| v as usize),
                max_concurrency: meta["max_concurrency"].as_u64().map(|v| v as usize),
                prefill_chunk_size: meta["prefill_chunk_size"].as_u64().map(|v| v as usize),
                default_max_tokens: meta["default_max_tokens"].as_u64().map(|v| v as usize),
                thinking_token_budget: meta["thinking_token_budget"].as_u64().map(|v| v as u32),
                input_modalities,
                vocab_size: meta["vocab_size"].as_u64().map(|v| v as usize),
                default_temperature,
                temperature_range,
                has_sampling_ranges,
            });
        }
        Ok((models, raw))
    }

    pub async fn count_tokens(&self, model: &str, messages: &[Value]) -> Result<usize> {
        let url = format!("{}/v1/messages/count_tokens", self.base_url);
        let body = json!({
            "model": model,
            "messages": messages,
        });
        let resp = self
            .http
            .post(&url)
            .headers(self.auth_headers(true))
            .json(&body)
            .timeout(Duration::from_secs(30))
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let txt = resp.text().await.unwrap_or_default();
            bail!("count_tokens HTTP {status}: {txt}");
        }
        let val: Value = resp.json().await?;
        val["input_tokens"]
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| anyhow!("count_tokens response missing input_tokens: {val}"))
    }

    /// Sends a raw JSON POST to a path and returns `(status_code, response_body_preview)` for error-status checks.
    pub async fn raw_post_json(&self, path: &str, body: Value) -> Result<(u16, String)> {
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .http
            .post(&url)
            .headers(self.auth_headers(false))
            .json(&body)
            .timeout(Duration::from_secs(10))
            .send()
            .await?;
        let code = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        Ok((code, truncate(&text, 240)))
    }

    pub async fn chat_completions(
        &self,
        req: &ChatRequest,
        cancel: Option<&CancellationToken>,
    ) -> RequestObservation {
        let mut body = json!({
            "model": req.model,
            "messages": req.messages,
            "stream": req.stream,
        });
        let obj = body.as_object_mut().unwrap();
        if let Some(t) = req.temperature {
            obj.insert("temperature".into(), json!(t));
        }
        if let Some(mt) = req.max_tokens {
            obj.insert("max_tokens".into(), json!(mt));
        }
        if req.stream {
            obj.insert("stream_options".into(), json!({"include_usage": true}));
        }
        if let Some(seed) = req.seed {
            obj.insert("seed".into(), json!(seed));
        }
        if let Some(ref stop) = req.stop {
            obj.insert("stop".into(), json!(stop));
        }
        if let Some(ref tools) = req.tools {
            obj.insert("tools".into(), json!(tools));
        }
        if let Some(ref rf) = req.response_format {
            obj.insert("response_format".into(), rf.clone());
        }
        if let Some(top_lp) = req.logprobs {
            obj.insert("logprobs".into(), json!(true));
            if top_lp > 0 {
                obj.insert("top_logprobs".into(), json!(top_lp));
            }
        }
        if let Some(ref extra) = req.extra {
            for (k, v) in extra {
                obj.insert(k.clone(), v.clone());
            }
        }

        self.execute_request(
            ApiProtocol::ChatCompletions,
            "/v1/chat/completions",
            false,
            req.stream,
            body,
            cancel,
            None,
        )
        .await
    }

    pub async fn completions(
        &self,
        req: &CompletionRequest,
        cancel: Option<&CancellationToken>,
    ) -> RequestObservation {
        let mut body = json!({
            "model": req.model,
            "prompt": req.prompt,
            "max_tokens": req.max_tokens,
            "stream": req.stream,
        });
        let obj = body.as_object_mut().unwrap();
        if let Some(t) = req.temperature {
            obj.insert("temperature".into(), json!(t));
        }
        if req.stream {
            obj.insert("stream_options".into(), json!({"include_usage": true}));
        }
        if let Some(seed) = req.seed {
            obj.insert("seed".into(), json!(seed));
        }
        if let Some(ref stop) = req.stop {
            obj.insert("stop".into(), json!(stop));
        }
        if let Some(lp) = req.logprobs {
            obj.insert("logprobs".into(), json!(lp));
        }

        self.execute_request(
            ApiProtocol::Completions,
            "/v1/completions",
            false,
            req.stream,
            body,
            cancel,
            None,
        )
        .await
    }

    pub async fn anthropic_messages(
        &self,
        req: &AnthropicRequest,
        cancel: Option<&CancellationToken>,
    ) -> RequestObservation {
        let mut body = json!({
            "model": req.model,
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "stream": req.stream,
        });
        let obj = body.as_object_mut().unwrap();
        if let Some(t) = req.temperature {
            obj.insert("temperature".into(), json!(t));
        }
        if let Some(ref sys) = req.system {
            obj.insert("system".into(), json!(sys));
        }
        if let Some(ref stops) = req.stop_sequences {
            obj.insert("stop_sequences".into(), json!(stops));
        }
        if let Some(ref tools) = req.tools {
            obj.insert("tools".into(), json!(tools));
        }

        self.execute_request(
            ApiProtocol::AnthropicMessages,
            "/v1/messages",
            true,
            req.stream,
            body,
            cancel,
            None,
        )
        .await
    }

    pub async fn responses(
        &self,
        req: &ResponsesRequest,
        cancel: Option<&CancellationToken>,
    ) -> RequestObservation {
        let mut body = json!({
            "model": req.model,
            "input": req.input,
            "max_output_tokens": req.max_output_tokens,
            "stream": req.stream,
        });
        if let Some(t) = req.temperature {
            body.as_object_mut()
                .unwrap()
                .insert("temperature".into(), json!(t));
        }

        self.execute_request(
            ApiProtocol::Responses,
            "/v1/responses",
            false,
            req.stream,
            body,
            cancel,
            None,
        )
        .await
    }

    pub async fn chat_abort_mid_stream(
        &self,
        req: &ChatRequest,
        abort_after_chunks: usize,
    ) -> RequestObservation {
        let mut body = json!({
            "model": req.model,
            "messages": req.messages,
            "stream": true,
        });
        let obj = body.as_object_mut().unwrap();
        if let Some(mt) = req.max_tokens {
            obj.insert("max_tokens".into(), json!(mt));
        }
        if let Some(t) = req.temperature {
            obj.insert("temperature".into(), json!(t));
        }
        self.execute_request(
            ApiProtocol::ChatCompletions,
            "/v1/chat/completions",
            false,
            true,
            body,
            None,
            Some(abort_after_chunks),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_request(
        &self,
        protocol: ApiProtocol,
        path: &str,
        anthropic: bool,
        stream: bool,
        body: Value,
        cancel: Option<&CancellationToken>,
        abort_after_chunks: Option<usize>,
    ) -> RequestObservation {
        let mut obs = RequestObservation {
            protocol: Some(protocol),
            streamed: stream,
            ..Default::default()
        };
        let _active_guard = {
            if let Some(ref lc) = self.live {
                lc.active_requests.fetch_add(1, Ordering::Relaxed);
            }
            ActiveGuard(self.live.clone())
        };
        let url = format!("{}{}", self.base_url, path);
        let start = Instant::now();

        let send_fut = self
            .http
            .post(&url)
            .headers(self.auth_headers(anthropic))
            .json(&body)
            .send();

        let resp = if let Some(tok) = cancel {
            tokio::select! {
                _ = tok.cancelled() => {
                    obs.total_ms = start.elapsed().as_secs_f64() * 1000.0;
                    obs.error = Some("cancelled".into());
                    return obs;
                }
                res = send_fut => res,
            }
        } else {
            send_fut.await
        };

        let resp = match resp {
            Ok(r) => r,
            Err(e) => {
                obs.total_ms = start.elapsed().as_secs_f64() * 1000.0;
                obs.error = Some(format!("request error: {:#}", anyhow::Error::from(e)));
                return obs;
            }
        };

        obs.http_status = resp.status().as_u16();
        if !resp.status().is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            obs.total_ms = start.elapsed().as_secs_f64() * 1000.0;
            obs.error = Some(format!(
                "HTTP {}: {}",
                obs.http_status,
                truncate(&err_body, 300)
            ));
            return obs;
        }

        if !stream {
            let text_body = match resp.text().await {
                Ok(t) => t,
                Err(e) => {
                    obs.total_ms = start.elapsed().as_secs_f64() * 1000.0;
                    obs.error = Some(format!("read body failed: {e}"));
                    return obs;
                }
            };
            let end = Instant::now();
            obs.total_ms = (end - start).as_secs_f64() * 1000.0;
            match serde_json::from_str::<Value>(&text_body) {
                Ok(val) => {
                    parse_non_streaming(protocol, &val, &mut obs);
                    obs.ok = true;
                }
                Err(e) => {
                    obs.error = Some(format!("invalid JSON response: {e}"));
                }
            }
            finalize_observation(&mut obs, start, None, end);
            return obs;
        }

        // Streaming SSE parser with inline `<think>...</think>` state machine
        let mut byte_stream = resp.bytes_stream();
        let mut buf = Vec::<u8>::new();
        let mut first_token_at: Option<Instant> = None;
        let mut first_answer_at: Option<Instant> = None;
        let mut prev_token_at: Option<Instant> = None;
        let mut finish_at: Option<Instant> = None;
        let mut content_chunks_seen = 0usize;
        let mut aborted_intentionally = false;
        let mut in_think_block = false;
        let mut pending_tool_calls: BTreeMap<usize, ObservedToolCall> = BTreeMap::new();

        loop {
            let next_item = if let Some(tok) = cancel {
                tokio::select! {
                    _ = tok.cancelled() => {
                        obs.error = Some("cancelled".into());
                        break;
                    }
                    item = byte_stream.next() => item,
                }
            } else {
                byte_stream.next().await
            };

            let Some(chunk_res) = next_item else {
                break;
            };
            let chunk = match chunk_res {
                Ok(c) => c,
                Err(e) => {
                    obs.error = Some(format!("stream read error: {:#}", anyhow::Error::from(e)));
                    break;
                }
            };
            buf.extend_from_slice(&chunk);

            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                let line = line.trim();
                if line.is_empty() || line.starts_with(':') || line.starts_with("event:") {
                    continue;
                }
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                let now = Instant::now();
                if data == "[DONE]" {
                    finish_at.get_or_insert(now);
                    continue;
                }
                let parsed: Value = match serde_json::from_str(data) {
                    Ok(v) => v,
                    Err(_) => {
                        obs.malformed_sse_chunks += 1;
                        continue;
                    }
                };
                if let Some(err_obj) = parsed.get("error").filter(|v| !v.is_null()) {
                    let msg = err_obj["message"]
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| truncate(&err_obj.to_string(), 240));
                    obs.error = Some(format!("SSE error: {msg}"));
                    continue;
                }

                let (got_any, got_answer) = parse_sse_chunk(
                    protocol,
                    &parsed,
                    &mut obs,
                    &mut in_think_block,
                    &mut pending_tool_calls,
                );
                if got_any {
                    if first_token_at.is_none() {
                        first_token_at = Some(now);
                        obs.ttft_ms = Some((now - start).as_secs_f64() * 1000.0);
                    }
                    if let Some(prev) = prev_token_at {
                        obs.itl_ms.push((now - prev).as_secs_f64() * 1000.0);
                    }
                    obs.token_instants.push(now);
                    if got_answer {
                        obs.answer_instants.push(now);
                        if let Some(ref lc) = self.live {
                            lc.total_chunks.fetch_add(1, Ordering::Relaxed);
                            lc.answer_chunks.fetch_add(1, Ordering::Relaxed);
                            lc.cell_answer.fetch_add(1, Ordering::Relaxed);
                        }
                    } else {
                        obs.reasoning_instants.push(now);
                        if let Some(ref lc) = self.live {
                            lc.total_chunks.fetch_add(1, Ordering::Relaxed);
                            lc.reasoning_chunks.fetch_add(1, Ordering::Relaxed);
                            lc.cell_reasoning.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    prev_token_at = Some(now);
                    content_chunks_seen += 1;
                }
                if got_answer && first_answer_at.is_none() {
                    first_answer_at = Some(now);
                    obs.ttfa_ms = Some((now - start).as_secs_f64() * 1000.0);
                }
                if obs.finish_reason.is_some() {
                    finish_at.get_or_insert(now);
                }

                if let Some(limit) = abort_after_chunks
                    && content_chunks_seen >= limit
                {
                    aborted_intentionally = true;
                    break;
                }
            }
            if aborted_intentionally {
                break;
            }
        }

        if !pending_tool_calls.is_empty() {
            for (_, tc) in pending_tool_calls {
                if !tc.name.is_empty() || !tc.arguments.is_empty() {
                    obs.tool_calls.push(tc);
                }
            }
            obs.tool_calls_seen = obs.tool_calls.len();
        }

        let end = finish_at.unwrap_or_else(Instant::now);
        obs.ok = obs.error.is_none();
        finalize_observation(&mut obs, start, first_token_at, end);
        obs
    }
}

/// Parses Prometheus exposition format 0.0.4 from `forge` `GET /metrics`.
pub fn parse_prometheus_metrics(text: &str) -> ForgeMetrics {
    let mut m = ForgeMetrics::default();
    let mut saw_free_pages = false;
    let mut saw_prefill_tokens = false;
    let mut saw_decode_tokens = false;
    let mut fallback_prompt_tokens = 0u64;
    let mut fallback_generated_tokens = 0u64;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Split metric+optional_labels from numeric value (and optional timestamp)
        let (head, rest) = if let Some(brace_end) = line.find('}') {
            let h = &line[..=brace_end];
            let r = line[brace_end + 1..].trim();
            (h, r)
        } else {
            let Some((h, r)) = line.split_once(char::is_whitespace) else {
                continue;
            };
            (h, r.trim())
        };
        let val_token = rest.split_whitespace().next().unwrap_or("");
        let Ok(val_f) = val_token.parse::<f64>() else {
            continue;
        };
        if !val_f.is_finite() || val_f < 0.0 {
            continue;
        }
        let val_u = val_f.round() as u64;
        let metric_name = head.split('{').next().unwrap_or(head).trim();

        match metric_name {
            "superalloy_prefill_tokens_total" => {
                m.prefill_tokens = val_u;
                saw_prefill_tokens = true;
            }
            "superalloy_tokens_prompt_total" => {
                m.prompt_tokens_total = val_u;
                fallback_prompt_tokens = fallback_prompt_tokens.max(val_u);
            }
            "superalloy_decode_tokens_total" => {
                m.generated_tokens = val_u;
                saw_decode_tokens = true;
            }
            "superalloy_tokens_generated_total" => {
                fallback_generated_tokens = fallback_generated_tokens.max(val_u);
            }
            "superalloy_speculative_drafted_tokens"
            | "superalloy_speculative_drafted_tokens_total" => {
                m.speculative_drafted_tokens = m.speculative_drafted_tokens.max(val_u);
            }
            "superalloy_speculative_accepted_tokens"
            | "superalloy_speculative_accepted_tokens_total" => {
                m.speculative_accepted_tokens = m.speculative_accepted_tokens.max(val_u);
            }
            "superalloy_speculative_steps" | "superalloy_speculative_steps_total" => {
                m.speculative_steps = m.speculative_steps.max(val_u);
            }
            "superalloy_verify_steps_total" => {
                m.verify_steps = m.verify_steps.max(val_u);
            }
            "superalloy_draft_steps_total" => {
                m.draft_steps = m.draft_steps.max(val_u);
            }
            "superalloy_prefix_cache_reused_tokens"
            | "superalloy_prefix_cache_reused_tokens_total" => {
                m.reused_tokens = m.reused_tokens.max(val_u);
            }
            "superalloy_prefix_hits_total" => {
                m.prefix_hits = val_u;
            }
            "superalloy_prefix_misses_total" => {
                m.prefix_misses = val_u;
            }
            "superalloy_temper_restores_total" => {
                m.temper_restores = val_u;
                m.host_hits = val_u;
            }
            "superalloy_temper_spills_total" => {
                m.temper_spills = val_u;
            }
            "superalloy_active_requests" | "superalloy_requests_active" => {
                m.active = val_u;
            }
            "superalloy_requests_queued"
            | "superalloy_waiting_requests"
            | "superalloy_requests_waiting" => {
                m.pending = val_u;
            }
            "superalloy_requests_completed_total" => {
                m.completed = val_u;
            }
            "superalloy_requests_failed_total" => {
                m.failed = val_u;
            }
            "superalloy_kv_used_bytes" => {
                m.kv_used_bytes = val_u;
            }
            "superalloy_residency_allocated_bytes" => {
                m.residency_allocated_bytes = val_u;
            }
            "superalloy_kv_pages_used" => {
                m.kv_pages_used = val_u;
            }
            "superalloy_kv_pages_total" => {
                m.total_pages = val_u;
            }
            "superalloy_kv_pages_free" => {
                m.free_pages = val_u;
                saw_free_pages = true;
            }
            "superalloy_kv_pages_cached" => {
                m.cached_pages = val_u;
            }
            "superalloy_kv_page_tokens" => {
                m.page_tokens = val_u;
            }
            "superalloy_max_inflight" => {
                m.max_inflight = val_u;
            }
            "superalloy_constrained_max_inflight" => {
                m.constrained_max_inflight = val_u;
            }
            "superalloy_pipelined_frames_total" => {
                m.pipelined_frames_total = val_u;
            }
            "superalloy_executor_poisoned" => {
                m.executor_poisoned = val_u > 0;
            }
            "superalloy_decode_weight_bytes" => {
                m.decode_weight_bytes = val_u;
            }
            "superalloy_scheduler_executions_total" => {
                m.scheduler_executions_total = m.scheduler_executions_total.saturating_add(val_u);
            }
            "superalloy_scheduler_execution_nanoseconds_total" => {
                m.replay_gpu_ns = m.replay_gpu_ns.saturating_add(val_u);
            }
            "superalloy_time_to_first_token_seconds_sum" => {
                m.ttft_seconds_sum = val_f;
            }
            "superalloy_time_to_first_token_seconds_count" => {
                m.ttft_seconds_count = val_u;
            }
            "superalloy_inter_token_latency_seconds_sum" => {
                m.itl_seconds_sum = val_f;
            }
            "superalloy_inter_token_latency_seconds_count" => {
                m.itl_seconds_count = val_u;
            }
            "superalloy_time_per_output_token_seconds_sum" => {
                m.tpot_seconds_sum = val_f;
            }
            "superalloy_time_per_output_token_seconds_count" => {
                m.tpot_seconds_count = val_u;
            }
            "superalloy_request_prefill_time_seconds_sum" => {
                m.prefill_time_seconds_sum = val_f;
            }
            "superalloy_request_prefill_time_seconds_count" => {
                m.prefill_time_seconds_count = val_u;
            }
            "superalloy_request_decode_time_seconds_sum" => {
                m.decode_time_seconds_sum = val_f;
            }
            "superalloy_request_decode_time_seconds_count" => {
                m.decode_time_seconds_count = val_u;
            }
            _ => {}
        }
    }

    if !saw_prefill_tokens {
        m.prefill_tokens = fallback_prompt_tokens;
    }
    if !saw_decode_tokens {
        m.generated_tokens = fallback_generated_tokens;
    }
    if !saw_free_pages && m.total_pages > 0 {
        m.free_pages = m.total_pages.saturating_sub(m.kv_pages_used);
    }
    if m.kv_used_bytes == 0 && m.residency_allocated_bytes > 0 {
        m.kv_used_bytes = m.residency_allocated_bytes;
    }
    m
}

fn parse_json_metrics(text: &str) -> Result<ForgeMetrics> {
    let val: Value = serde_json::from_str(text)?;
    let mut m: ForgeMetrics = serde_json::from_value(val.clone()).unwrap_or_default();
    // Map legacy JSON field names when present.
    if m.speculative_drafted_tokens == 0
        && let Some(v) = val["verification_drafts"].as_u64()
    {
        m.speculative_drafted_tokens = v;
    }
    if m.speculative_accepted_tokens == 0
        && let Some(v) = val["accepted_drafts"].as_u64()
    {
        m.speculative_accepted_tokens = v;
    }
    if m.speculative_steps == 0
        && let Some(v) = val["verify_steps"].as_u64()
    {
        m.speculative_steps = v;
    }
    Ok(m)
}

fn route_inline_think_text(
    chunk: &str,
    obs: &mut RequestObservation,
    in_think_block: &mut bool,
) -> (bool, bool) {
    let mut got_any = false;
    let mut got_answer = false;
    let mut rest = chunk;

    while !rest.is_empty() {
        if *in_think_block {
            if let Some(end_idx) = rest.find("</think>") {
                let before = &rest[..end_idx];
                if !before.is_empty() {
                    obs.reasoning_text.push_str(before);
                    obs.reasoning_tokens_est += 1;
                }
                got_any = true;
                *in_think_block = false;
                rest = &rest[end_idx + "</think>".len()..];
            } else {
                obs.reasoning_text.push_str(rest);
                obs.reasoning_tokens_est += 1;
                got_any = true;
                break;
            }
        } else if let Some(start_idx) = rest.find("<think>") {
            let before = &rest[..start_idx];
            if !before.is_empty() {
                obs.full_text.push_str(before);
                obs.answer_tokens_est += 1;
                got_answer = true;
            }
            got_any = true;
            *in_think_block = true;
            rest = &rest[start_idx + "<think>".len()..];
        } else {
            obs.full_text.push_str(rest);
            obs.answer_tokens_est += 1;
            got_any = true;
            got_answer = true;
            break;
        }
    }

    (got_any, got_answer)
}

fn parse_sse_chunk(
    protocol: ApiProtocol,
    val: &Value,
    obs: &mut RequestObservation,
    in_think_block: &mut bool,
    pending_tools: &mut BTreeMap<usize, ObservedToolCall>,
) -> (bool, bool) {
    let mut got_any = false;
    let mut got_answer = false;

    if obs.response_id.is_none()
        && let Some(id) = val["id"].as_str()
    {
        obs.response_id = Some(id.to_string());
    }

    match protocol {
        ApiProtocol::ChatCompletions => {
            let has_usage = val.get("usage").is_some_and(|u| u.is_object());
            if let Some(usage) = val.get("usage").filter(|u| u.is_object()) {
                if let Some(pt) = usage["prompt_tokens"].as_u64() {
                    obs.prompt_tokens = Some(pt);
                }
                if let Some(ct) = usage["completion_tokens"].as_u64() {
                    obs.completion_tokens = Some(ct);
                }
            }
            for choice in val["choices"].as_array().into_iter().flatten() {
                let is_terminal = choice["finish_reason"].as_str().is_some();
                if let Some(fr) = choice["finish_reason"].as_str() {
                    obs.finish_reason = Some(fr.to_string());
                }
                let prev_ids_len = obs.token_ids_seen.len();
                collect_token_ids(choice, &mut obs.token_ids_seen);
                if let Some(delta) = choice.get("delta") {
                    collect_token_ids(delta, &mut obs.token_ids_seen);
                    if let Some(r) = delta["reasoning_content"]
                        .as_str()
                        .or_else(|| delta["reasoning"].as_str())
                        && !r.is_empty()
                    {
                        obs.reasoning_text.push_str(r);
                        obs.reasoning_tokens_est += 1;
                        got_any = true;
                    }
                    if let Some(c) = delta["content"].as_str()
                        && !c.is_empty()
                    {
                        let (a, ans) = route_inline_think_text(c, obs, in_think_block);
                        got_any |= a;
                        got_answer |= ans;
                    }
                    if let Some(tcs) = delta["tool_calls"].as_array() {
                        for tc in tcs {
                            let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                            let entry = pending_tools.entry(idx).or_default();
                            if let Some(name) = tc["function"]["name"].as_str() {
                                entry.name.push_str(name);
                            }
                            if let Some(args) = tc["function"]["arguments"].as_str() {
                                entry.arguments.push_str(args);
                            }
                            got_any = true;
                        }
                    }
                    // Active non-terminal decode burst whose visible text was suppressed/buffered
                    // (e.g. `thinking_token_budget` exhausted on `forge`, which emits `delta: {}`
                    // or `delta: {"role": "assistant"}` with `finish_reason: null` per GPU step).
                    // Excludes OpenAI/vLLM `{"role": "assistant", "content": ""}` preambles.
                    if !got_any && !is_terminal && !has_usage {
                        let emitted_ids = obs.token_ids_seen.len() > prev_ids_len;
                        let is_suppressed_burst = delta.as_object().is_some_and(|map| {
                            if map.is_empty() {
                                true
                            } else if map.len() == 1 && map.contains_key("role") {
                                true
                            } else {
                                !map.contains_key("role")
                                    && map.iter().all(|(k, v)| {
                                        matches!(
                                            k.as_str(),
                                            "content" | "reasoning_content" | "reasoning"
                                        ) && v.as_str().is_some_and(str::is_empty)
                                    })
                            }
                        });
                        if emitted_ids || is_suppressed_burst {
                            obs.reasoning_tokens_est += 1;
                            got_any = true;
                        }
                    }
                }
                collect_chat_logprobs(choice, &mut obs.top_logprobs_sample);
            }
        }
        ApiProtocol::Completions => {
            let has_usage = val.get("usage").is_some_and(|u| u.is_object());
            if let Some(usage) = val.get("usage").filter(|u| u.is_object()) {
                if let Some(pt) = usage["prompt_tokens"].as_u64() {
                    obs.prompt_tokens = Some(pt);
                }
                if let Some(ct) = usage["completion_tokens"].as_u64() {
                    obs.completion_tokens = Some(ct);
                }
            }
            for choice in val["choices"].as_array().into_iter().flatten() {
                let is_terminal = choice["finish_reason"].as_str().is_some();
                if let Some(fr) = choice["finish_reason"].as_str() {
                    obs.finish_reason = Some(fr.to_string());
                }
                if let Some(t) = choice["text"].as_str() {
                    if !t.is_empty() {
                        obs.full_text.push_str(t);
                        obs.answer_tokens_est += 1;
                        got_any = true;
                        got_answer = true;
                    } else if !is_terminal && !has_usage {
                        obs.reasoning_tokens_est += 1;
                        got_any = true;
                    }
                }
            }
        }
        ApiProtocol::AnthropicMessages => {
            let kind = val["type"].as_str().unwrap_or("");
            match kind {
                "message_start" => {
                    if let Some(pt) = val["message"]["usage"]["input_tokens"].as_u64() {
                        obs.prompt_tokens = Some(pt);
                    }
                }
                "content_block_delta" => {
                    if let Some(t) = val["delta"]["text"].as_str()
                        && !t.is_empty()
                    {
                        obs.full_text.push_str(t);
                        obs.answer_tokens_est += 1;
                        got_any = true;
                        got_answer = true;
                    }
                    if let Some(t) = val["delta"]["thinking"].as_str()
                        && !t.is_empty()
                    {
                        obs.reasoning_text.push_str(t);
                        obs.reasoning_tokens_est += 1;
                        got_any = true;
                    }
                }
                "message_delta" => {
                    if let Some(ct) = val["usage"]["output_tokens"].as_u64() {
                        obs.completion_tokens = Some(ct);
                    }
                    if let Some(sr) = val["delta"]["stop_reason"].as_str() {
                        obs.finish_reason = Some(sr.to_string());
                    }
                }
                _ => {}
            }
        }
        ApiProtocol::Responses => {
            let kind = val["type"].as_str().unwrap_or("");
            if (kind == "response.output_text.delta" || kind.ends_with(".delta"))
                && let Some(delta) = val["delta"].as_str()
                && !delta.is_empty()
            {
                obs.full_text.push_str(delta);
                obs.answer_tokens_est += 1;
                got_any = true;
                got_answer = true;
            }
            if let Some(usage) = val["response"].get("usage").or_else(|| val.get("usage")) {
                if let Some(pt) = usage["input_tokens"].as_u64() {
                    obs.prompt_tokens = Some(pt);
                }
                if let Some(ct) = usage["output_tokens"].as_u64() {
                    obs.completion_tokens = Some(ct);
                }
            }
        }
    }

    (got_any, got_answer)
}

fn parse_non_streaming(protocol: ApiProtocol, val: &Value, obs: &mut RequestObservation) {
    if let Some(id) = val["id"].as_str() {
        obs.response_id = Some(id.to_string());
    }
    match protocol {
        ApiProtocol::ChatCompletions => {
            obs.prompt_tokens = val["usage"]["prompt_tokens"].as_u64();
            obs.completion_tokens = val["usage"]["completion_tokens"].as_u64();
            if let Some(choice) = val["choices"].as_array().and_then(|c| c.first()) {
                obs.finish_reason = choice["finish_reason"].as_str().map(str::to_owned);
                collect_token_ids(choice, &mut obs.token_ids_seen);
                if let Some(msg) = choice.get("message") {
                    collect_token_ids(msg, &mut obs.token_ids_seen);
                    if let Some(r) = msg["reasoning_content"]
                        .as_str()
                        .or_else(|| msg["reasoning"].as_str())
                    {
                        obs.reasoning_text.push_str(r);
                    }
                    if let Some(c) = msg["content"].as_str() {
                        let mut in_think = false;
                        route_inline_think_text(c, obs, &mut in_think);
                    }
                    if let Some(tcs) = msg["tool_calls"].as_array() {
                        for tc in tcs {
                            let name = tc["function"]["name"]
                                .as_str()
                                .unwrap_or_default()
                                .to_string();
                            let arguments = tc["function"]["arguments"]
                                .as_str()
                                .map(str::to_owned)
                                .unwrap_or_else(|| tc["function"]["arguments"].to_string());
                            obs.tool_calls.push(ObservedToolCall { name, arguments });
                        }
                        obs.tool_calls_seen = obs.tool_calls.len();
                    }
                }
                collect_chat_logprobs(choice, &mut obs.top_logprobs_sample);
            }
        }
        ApiProtocol::Completions => {
            obs.prompt_tokens = val["usage"]["prompt_tokens"].as_u64();
            obs.completion_tokens = val["usage"]["completion_tokens"].as_u64();
            if let Some(choice) = val["choices"].as_array().and_then(|c| c.first()) {
                obs.finish_reason = choice["finish_reason"].as_str().map(str::to_owned);
                if let Some(t) = choice["text"].as_str() {
                    obs.full_text.push_str(t);
                }
            }
        }
        ApiProtocol::AnthropicMessages => {
            obs.prompt_tokens = val["usage"]["input_tokens"].as_u64();
            obs.completion_tokens = val["usage"]["output_tokens"].as_u64();
            obs.finish_reason = val["stop_reason"].as_str().map(str::to_owned);
            for block in val["content"].as_array().into_iter().flatten() {
                match block["type"].as_str() {
                    Some("text") => {
                        if let Some(t) = block["text"].as_str() {
                            obs.full_text.push_str(t);
                        }
                    }
                    Some("thinking") => {
                        if let Some(t) = block["thinking"].as_str() {
                            obs.reasoning_text.push_str(t);
                        }
                    }
                    Some("tool_use") => {
                        let name = block["name"].as_str().unwrap_or_default().to_string();
                        let arguments = block["input"].to_string();
                        obs.tool_calls.push(ObservedToolCall { name, arguments });
                        obs.tool_calls_seen = obs.tool_calls.len();
                    }
                    _ => {}
                }
            }
        }
        ApiProtocol::Responses => {
            obs.prompt_tokens = val["usage"]["input_tokens"].as_u64();
            obs.completion_tokens = val["usage"]["output_tokens"].as_u64();
            if let Some(t) = val["output_text"].as_str() {
                obs.full_text.push_str(t);
            } else {
                for item in val["output"].as_array().into_iter().flatten() {
                    for part in item["content"].as_array().into_iter().flatten() {
                        if let Some(t) = part["text"].as_str() {
                            obs.full_text.push_str(t);
                        }
                    }
                }
            }
        }
    }
}

fn collect_token_ids(obj: &Value, out: &mut Vec<u64>) {
    if let Some(arr) = obj["token_ids"].as_array() {
        for v in arr {
            if let Some(id) = v.as_u64() {
                out.push(id);
            }
        }
    }
    if let Some(id) = obj["token_id"].as_u64() {
        out.push(id);
    }
}

fn collect_chat_logprobs(choice: &Value, out: &mut Vec<(String, f64)>) {
    if out.len() >= 16 {
        return;
    }
    for entry in choice["logprobs"]["content"].as_array().into_iter().flatten() {
        if out.len() >= 16 {
            break;
        }
        if let (Some(tok), Some(lp)) = (entry["token"].as_str(), entry["logprob"].as_f64()) {
            out.push((tok.to_string(), lp));
        }
    }
}

fn finalize_observation(
    obs: &mut RequestObservation,
    start: Instant,
    first_token_at: Option<Instant>,
    end: Instant,
) {
    obs.first_token_instant = first_token_at;
    obs.finish_instant = Some(end);
    obs.total_ms = end.saturating_duration_since(start).as_secs_f64() * 1000.0;
    if !obs.itl_ms.is_empty() {
        obs.itl_stats = Some(stats::summarize(&obs.itl_ms));
    }

    let chunk_count = obs
        .token_instants
        .len()
        .max(obs.reasoning_tokens_est + obs.answer_tokens_est);
    let effective_completion = obs.completion_tokens.unwrap_or(chunk_count as u64);

    if let Some(first) = first_token_at {
        let decode_s = end.saturating_duration_since(first).as_secs_f64();
        if decode_s > 0.001 && effective_completion > 1 {
            obs.decode_tok_s = Some((effective_completion.saturating_sub(1)) as f64 / decode_s);
        }
        let instant_count = obs.token_instants.len();
        let last_tok_gap = obs
            .token_instants
            .last()
            .map(|lt| end.saturating_duration_since(*lt).as_secs_f64())
            .unwrap_or(0.0);
        let chunks_cover_stream = instant_count >= 2
            && (decode_s <= 0.001 || last_tok_gap <= 0.25_f64.max(0.20 * decode_s));

        let toks_per_chunk = if instant_count > 0 && effective_completion > 0 {
            (effective_completion as f64 / instant_count as f64).clamp(0.5, 16.0)
        } else {
            1.0
        };
        if chunks_cover_stream {
            let rel_all: Vec<f64> = obs
                .token_instants
                .iter()
                .map(|t| t.saturating_duration_since(start).as_secs_f64())
                .collect();
            obs.peak_1s_tok_s = stats::peak_window_rate(&rel_all, toks_per_chunk, 1.0);
            obs.peak_3s_tok_s = stats::peak_window_rate(&rel_all, toks_per_chunk, 3.0);
        }

        if obs.answer_instants.len() >= 2 && chunks_cover_stream {
            let ans_span = obs
                .answer_instants
                .last()
                .unwrap()
                .saturating_duration_since(obs.answer_instants[0])
                .as_secs_f64();
            if ans_span > 0.001 {
                obs.answer_decode_tok_s = Some(
                    ((obs.answer_instants.len() - 1) as f64 * toks_per_chunk) / ans_span,
                );
            }
            let rel_ans: Vec<f64> = obs
                .answer_instants
                .iter()
                .map(|t| t.saturating_duration_since(start).as_secs_f64())
                .collect();
            obs.answer_peak_1s_tok_s = stats::peak_window_rate(&rel_ans, toks_per_chunk, 1.0);
        }
    } else if obs.total_ms > 1.0 && effective_completion > 0 {
        obs.decode_tok_s = Some(effective_completion as f64 / (obs.total_ms / 1000.0));
    }

    obs.hygiene = hygiene::scan_output(
        &obs.full_text,
        &obs.reasoning_text,
        obs.tool_calls_seen == 0,
    );
    let preview_src = if !obs.full_text.trim().is_empty() {
        obs.full_text.trim()
    } else {
        obs.reasoning_text.trim()
    };
    obs.text_preview = truncate(preview_src, 120);
}

fn truncate(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push('…');
            break;
        }
        if ch == '\n' || ch == '\r' {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ForgeMetricsDelta;

    #[test]
    fn parses_superalloy_prometheus_metrics_and_computes_alpha() {
        let prom_before = "\
# HELP superalloy_prefill_tokens_total Total prefill tokens
# TYPE superalloy_prefill_tokens_total counter
superalloy_prefill_tokens_total 1024
superalloy_decode_tokens_total 256
superalloy_speculative_drafted_tokens 300
superalloy_speculative_accepted_tokens 210
superalloy_speculative_steps 100
superalloy_prefix_cache_reused_tokens 512
superalloy_active_requests 2
superalloy_kv_used_bytes 1048576
superalloy_constrained_max_inflight 1
superalloy_kv_pages_used 8
superalloy_kv_pages_total 64
";
        let prom_after = "\
superalloy_prefill_tokens_total 5120
superalloy_decode_tokens_total 896
superalloy_speculative_drafted_tokens 900
superalloy_speculative_accepted_tokens 710
superalloy_speculative_steps 300
superalloy_prefix_cache_reused_tokens 512
superalloy_active_requests 0
superalloy_kv_used_bytes 2097152
superalloy_constrained_max_inflight 1
superalloy_kv_pages_used 4
superalloy_kv_pages_total 64
";
        let b = parse_prometheus_metrics(prom_before);
        let a = parse_prometheus_metrics(prom_after);
        assert_eq!(b.active, 2);
        assert_eq!(b.free_pages, 56);
        assert_eq!(a.kv_used_bytes, 2_097_152);
        assert_eq!(a.constrained_max_inflight, 1);

        let d = ForgeMetricsDelta::between(&b, &a, 4.0);
        assert_eq!(d.prefill_tokens, 4096);
        assert_eq!(d.generated_tokens, 640);
        assert_eq!(d.reused_tokens, 0);
        assert_eq!(d.speculative_steps, 200);
        assert_eq!(d.speculative_accepted_tokens, 500);
        assert_eq!(d.speculative_drafted_tokens, 600);
        // alpha = 500 / 200 = 2.5
        assert!((d.speculative_alpha.unwrap() - 2.5).abs() < 1e-6);
        assert!((d.verify_steps_per_sec.unwrap() - 50.0).abs() < 1e-6);

        // Also verify superalloy_* aliases and labeled scheduler metrics
        let labeled = "\
superalloy_tokens_prompt_total 2048
superalloy_tokens_generated_total 512
superalloy_speculative_accepted_tokens_total 400
superalloy_speculative_steps_total 100
superalloy_prefix_cache_reused_tokens_total 64
superalloy_requests_active 1
superalloy_kv_used_bytes 4096
superalloy_constrained_max_inflight 1
superalloy_scheduler_executions_total{reason=\"ordinary\"} 42
superalloy_scheduler_executions_total{reason=\"discovery\"} 3
";
        let m = parse_prometheus_metrics(labeled);
        assert_eq!(m.prefill_tokens, 2048);
        assert_eq!(m.generated_tokens, 512);
        assert_eq!(m.speculative_accepted_tokens, 400);
        assert_eq!(m.speculative_steps, 100);
        assert_eq!(m.reused_tokens, 64);
        assert_eq!(m.active, 1);
        assert_eq!(m.kv_used_bytes, 4096);
        assert_eq!(m.scheduler_executions_total, 45);
    }

    #[test]
    fn parses_full_forge_prometheus_metrics_including_pipelining_and_histograms() {
        let full = "\
superalloy_constrained_max_inflight 1
superalloy_max_inflight 2
superalloy_pipelined_frames_total 12450
superalloy_kv_pages_used 32
superalloy_kv_pages_total 256
superalloy_kv_used_bytes 536870912
superalloy_prefix_hits_total 14
superalloy_prefix_misses_total 6
superalloy_prefix_cache_reused_tokens_total 12000
superalloy_temper_restores_total 2
superalloy_temper_spills_total 5
superalloy_executor_poisoned 1
superalloy_active_requests 4
superalloy_requests_active 4
superalloy_requests_queued 3
superalloy_requests_completed_total 99
superalloy_requests_failed_total 1
superalloy_tokens_prompt_total 20000
superalloy_tokens_generated_total 8800
superalloy_prefill_tokens_total 8000
superalloy_decode_tokens_total 8800
superalloy_speculative_steps_total 1000
superalloy_speculative_drafted_tokens_total 3000
superalloy_speculative_accepted_tokens_total 2750
superalloy_residency_allocated_bytes 10737418240
superalloy_scheduler_executions_total{reason=\"ordinary\"} 900
superalloy_scheduler_executions_total{reason=\"discovery\"} 100
superalloy_scheduler_execution_nanoseconds_total{reason=\"ordinary\"} 4500000000
superalloy_time_to_first_token_seconds_sum 12.5
superalloy_time_to_first_token_seconds_count 50
superalloy_inter_token_latency_seconds_sum 4.25
superalloy_inter_token_latency_seconds_count 1000
superalloy_time_per_output_token_seconds_sum 2.0
superalloy_time_per_output_token_seconds_count 400
superalloy_request_prefill_time_seconds_sum 6.0
superalloy_request_prefill_time_seconds_count 20
superalloy_request_decode_time_seconds_sum 30.0
superalloy_request_decode_time_seconds_count 20
";
        let m = parse_prometheus_metrics(full);
        assert_eq!(m.constrained_max_inflight, 1);
        assert_eq!(m.max_inflight, 2);
        assert_eq!(m.pipelined_frames_total, 12450);
        assert_eq!(m.kv_pages_used, 32);
        assert_eq!(m.total_pages, 256);
        assert_eq!(m.free_pages, 224);
        assert_eq!(m.kv_used_bytes, 536_870_912);
        assert_eq!(m.prefix_hits, 14);
        assert_eq!(m.prefix_misses, 6);
        assert_eq!(m.reused_tokens, 12000);
        assert_eq!(m.temper_restores, 2);
        assert_eq!(m.temper_spills, 5);
        assert!(m.executor_poisoned);
        assert_eq!(m.active, 4);
        assert_eq!(m.pending, 3);
        assert_eq!(m.completed, 99);
        assert_eq!(m.failed, 1);
        // Must preserve exact GPU prefill_tokens_total (8000) rather than overwritten by tokens_prompt_total (20000).
        assert_eq!(m.prompt_tokens_total, 20000);
        assert_eq!(m.prefill_tokens, 8000);
        assert_eq!(m.generated_tokens, 8800);
        assert_eq!(m.speculative_steps, 1000);
        assert_eq!(m.speculative_drafted_tokens, 3000);
        assert_eq!(m.speculative_accepted_tokens, 2750);
        assert_eq!(m.residency_allocated_bytes, 10_737_418_240);
        assert_eq!(m.scheduler_executions_total, 1000);
        assert_eq!(m.replay_gpu_ns, 4_500_000_000);
        assert!((m.ttft_seconds_sum - 12.5).abs() < 1e-9);
        assert_eq!(m.ttft_seconds_count, 50);
        assert!((m.itl_seconds_sum - 4.25).abs() < 1e-9);
        assert_eq!(m.itl_seconds_count, 1000);
        assert!((m.tpot_seconds_sum - 2.0).abs() < 1e-9);
        assert_eq!(m.tpot_seconds_count, 400);
        assert!((m.prefill_time_seconds_sum - 6.0).abs() < 1e-9);
        assert_eq!(m.prefill_time_seconds_count, 20);
        assert!((m.decode_time_seconds_sum - 30.0).abs() < 1e-9);
        assert_eq!(m.decode_time_seconds_count, 20);
    }

    #[test]
    fn splits_inline_think_tags_into_reasoning_and_answer() {
        let mut obs = RequestObservation::default();
        let mut in_think = false;
        let (a1, ans1) = route_inline_think_text("<think>internal plan", &mut obs, &mut in_think);
        assert!(a1 && !ans1 && in_think);
        let (a2, ans2) = route_inline_think_text(" step2</think>Final answer", &mut obs, &mut in_think);
        assert!(a2 && ans2 && !in_think);
        assert_eq!(obs.reasoning_text, "internal plan step2");
        assert_eq!(obs.full_text, "Final answer");
    }

    #[test]
    fn counts_suppressed_empty_delta_decode_bursts_without_counting_terminal_or_preamble() {
        let mut obs = RequestObservation::default();
        let mut in_think = false;
        let mut tools = BTreeMap::new();

        // OpenAI/vLLM initial role preamble with empty content string -> ignored
        let preamble = json!({
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
        });
        assert_eq!(
            parse_sse_chunk(
                ApiProtocol::ChatCompletions,
                &preamble,
                &mut obs,
                &mut in_think,
                &mut tools
            ),
            (false, false)
        );

        // Forge first suppressed burst (delayed role only, no content key) -> counted as reasoning
        let forge_role_burst = json!({
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
        });
        assert_eq!(
            parse_sse_chunk(
                ApiProtocol::ChatCompletions,
                &forge_role_burst,
                &mut obs,
                &mut in_think,
                &mut tools
            ),
            (true, false)
        );

        // Forge suppressed thinking burst after thinking_token_budget exhausted -> counted
        let empty_burst = json!({
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "delta": {}, "finish_reason": null}]
        });
        assert_eq!(
            parse_sse_chunk(
                ApiProtocol::ChatCompletions,
                &empty_burst,
                &mut obs,
                &mut in_think,
                &mut tools
            ),
            (true, false)
        );

        // Pure `<think>` and `</think>` marker chunks -> counted as reasoning
        let open_think = json!({
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "delta": {"content": "<think>"}, "finish_reason": null}]
        });
        assert_eq!(
            parse_sse_chunk(
                ApiProtocol::ChatCompletions,
                &open_think,
                &mut obs,
                &mut in_think,
                &mut tools
            ),
            (true, false)
        );
        assert!(in_think);
        let close_think = json!({
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "delta": {"content": "</think>"}, "finish_reason": null}]
        });
        assert_eq!(
            parse_sse_chunk(
                ApiProtocol::ChatCompletions,
                &close_think,
                &mut obs,
                &mut in_think,
                &mut tools
            ),
            (true, false)
        );
        assert!(!in_think);

        // Terminal finish + usage chunk -> NOT counted as a burst, but records usage & finish_reason
        let terminal = json!({
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 1024}
        });
        assert_eq!(
            parse_sse_chunk(
                ApiProtocol::ChatCompletions,
                &terminal,
                &mut obs,
                &mut in_think,
                &mut tools
            ),
            (false, false)
        );
        assert_eq!(obs.finish_reason.as_deref(), Some("length"));
        assert_eq!(obs.completion_tokens, Some(1024));
    }
}
