use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Cell, Clear, Paragraph, Row, Sparkline, Table, Tabs, Wrap,
};

use crate::compare;
use crate::tui::{App, InstanceViewState, Tab};

const ACCENT: Color = Color::Rgb(245, 194, 66); // Molten gold / superalloy amber
const CYAN: Color = Color::Rgb(56, 189, 248);
const GREEN: Color = Color::Rgb(52, 211, 153);
const VIOLET: Color = Color::Rgb(167, 139, 250);
const AMBER: Color = Color::Rgb(251, 146, 60);
const RED: Color = Color::Rgb(248, 113, 113);
const MUTED: Color = Color::Rgb(148, 163, 184);

pub fn render(frame: &mut Frame, app: &App) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(2),
        ])
        .split(frame.area());

    render_header(frame, app, chunks[0]);
    render_tabs(frame, app, chunks[1]);

    match app.tab {
        Tab::Overview => render_overview(frame, app, chunks[2]),
        Tab::Smoke => render_smoke(frame, app, chunks[2]),
        Tab::Prefill => render_prefill(frame, app, chunks[2]),
        Tab::Decode => render_decode(frame, app, chunks[2]),
        Tab::Mixed => render_mixed(frame, app, chunks[2]),
        Tab::Topology => render_topology(frame, app, chunks[2]),
        Tab::Compare => render_compare(frame, app, chunks[2]),
        Tab::Evals => render_evals(frame, app, chunks[2]),
    }

    render_footer(frame, app, chunks[3]);

    if let Some(ref md) = app.modal_markdown {
        render_markdown_modal(frame, md, app.modal_scroll);
    }
}

fn render_header(frame: &mut Frame, app: &App, area: Rect) {
    let target = app
        .selected_instance()
        .map(|i| i.display_label())
        .unwrap_or_else(|| "<no forge server discovered>".into());
    let running = if app.running_url.is_some() {
        Span::styled(
            " RUNNING ",
            Style::default().fg(Color::Black).bg(ACCENT).add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(" IDLE ", Style::default().fg(Color::Black).bg(GREEN))
    };

    let line = Line::from(vec![
        Span::styled(
            " CLINK — superalloy Observatory ",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" | "),
        running,
        Span::raw(" | "),
        Span::styled(target, Style::default().fg(CYAN)),
        Span::raw(format!(
            " | {:?} | agg:{} | think:{}",
            app.profile,
            app.agg_mode.short_label(),
            app.thinking_label()
        )),
    ]);

    let p = Paragraph::new(line).block(Block::default().borders(Borders::ALL));
    frame.render_widget(p, area);
}

fn render_tabs(frame: &mut Frame, app: &App, area: Rect) {
    let titles: Vec<Line> = Tab::ALL
        .iter()
        .enumerate()
        .map(|(i, t)| Line::from(format!("{}:{}", i + 1, t.label())))
        .collect();
    let tabs = Tabs::new(titles)
        .select(app.tab.index())
        .block(Block::default().borders(Borders::ALL).title("Views"))
        .highlight_style(Style::default().fg(ACCENT).add_modifier(Modifier::BOLD));
    frame.render_widget(tabs, area);
}

fn render_footer(frame: &mut Frame, app: &App, area: Rect) {
    let hotkeys = "[r] All  [s] Smoke  [p] Prefill  [e] Decode  [m] Mixed  [b] Speed-Bench  [v] Evals  [a] Agg  [k] Profile  [d] Rescan  [y] Card  [w] Save  [c] Cancel  [q] Quit";
    let lines = vec![
        Line::from(Span::styled(app.banner_note.as_str(), Style::default().fg(CYAN))),
        Line::from(Span::styled(hotkeys, Style::default().fg(MUTED))),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_overview(frame: &mut Frame, app: &App, area: Rect) {
    let sections = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(12),
            Constraint::Length(9),
        ])
        .split(area);

    render_live_status_strip(frame, app, sections[0]);
    render_live_sparklines(frame, app, sections[1]);

    // Bottom strip: endpoints table (left) + live activity log & cumulative counters (right)
    let bottom = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(sections[2]);

    let rows: Vec<Row> = app
        .instances
        .iter()
        .enumerate()
        .map(|(i, inst)| {
            let marker = if i == app.selected_idx { ">" } else { " " };
            let view_opt = app.views.get(&inst.base_url);
            let health = match view_opt {
                Some(v) if v.live_metrics.as_ref().is_some_and(|m| m.executor_poisoned) => "POISON",
                Some(v) if v.server_reachable => "OK",
                Some(_) => "DOWN",
                None if inst.healthy => "OK",
                None => "DOWN",
            };
            let model = inst
                .model
                .as_ref()
                .map(|m| m.id.as_str())
                .unwrap_or("?");
            Row::new(vec![
                Cell::from(marker),
                Cell::from(inst.base_url.clone()),
                Cell::from(model.to_string()),
                Cell::from(health),
                Cell::from(inst.topology.mode.clone()),
            ])
        })
        .collect();

    let srv_table = Table::new(
        rows,
        [
            Constraint::Length(2),
            Constraint::Percentage(36),
            Constraint::Percentage(32),
            Constraint::Length(6),
            Constraint::Percentage(22),
        ],
    )
    .header(
        Row::new(vec!["", "Endpoint", "Model", "Hlth", "Telemetry"])
            .style(Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
    )
    .block(
        Block::default()
            .borders(Borders::ALL)
            .title("Discovered forge Endpoints ([ / ] to switch)"),
    );
    frame.render_widget(srv_table, bottom[0]);

    let mut log_lines = build_compact_counter_lines(app.current_view());
    if let Some(v) = app.current_view() {
        for l in v.logs.iter().rev().take(6).rev() {
            log_lines.push(Line::from(Span::styled(
                l.as_str(),
                Style::default().fg(MUTED),
            )));
        }
    }
    let log_widget = Paragraph::new(log_lines)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("Live Activity & Cumulative Counters"),
        )
        .wrap(Wrap { trim: true });
    frame.render_widget(log_widget, bottom[1]);
}

fn render_live_status_strip(frame: &mut Frame, app: &App, area: Rect) {
    let inst = app.selected_instance();
    let view = app.current_view();
    let latest = view.and_then(|v| v.telemetry_ring.latest());
    let host = view.and_then(|v| v.latest_host.as_ref());

    let model_name = inst
        .and_then(|i| i.model.as_ref())
        .map(|m| m.id.as_str())
        .unwrap_or("<no model>");

    let (health_label, health_style) = match (inst, view, latest) {
        (_, _, Some(s)) if s.executor_poisoned => (
            " POISONED ",
            Style::default()
                .fg(Color::White)
                .bg(RED)
                .add_modifier(Modifier::BOLD),
        ),
        (_, Some(v), _) if v.server_reachable => (
            " HEALTHY ",
            Style::default()
                .fg(Color::Black)
                .bg(GREEN)
                .add_modifier(Modifier::BOLD),
        ),
        (Some(i), None, _) if i.healthy => (
            " HEALTHY ",
            Style::default()
                .fg(Color::Black)
                .bg(GREEN)
                .add_modifier(Modifier::BOLD),
        ),
        _ => (
            " OFFLINE ",
            Style::default()
                .fg(Color::White)
                .bg(RED)
                .add_modifier(Modifier::BOLD),
        ),
    };

    let active = latest.map(|s| s.active_requests).unwrap_or(0);
    let waiting = latest.map(|s| s.waiting_requests).unwrap_or(0);
    let max_inflight = latest.map(|s| s.max_inflight).unwrap_or(0);
    let kv_pct = latest.and_then(|s| s.kv_used_pct);
    let kv_used = latest.map(|s| s.kv_pages_used).unwrap_or(0);
    let kv_total = latest.map(|s| s.kv_pages_total).unwrap_or(0);

    let kv_color = match kv_pct {
        Some(p) if p >= 85.0 => RED,
        Some(p) if p >= 65.0 => AMBER,
        _ => GREEN,
    };
    let kv_str = match kv_pct {
        Some(p) => format!("KV {p:.1}% ({kv_used}/{kv_total}p)"),
        None => "KV --".into(),
    };

    let gpu_str = host
        .and_then(|h| h.gpu_util_pct)
        .map(|u| format!("GPU {u:.0}%"))
        .unwrap_or_else(|| "GPU --".into());
    let uma_str = match (
        host.and_then(|h| h.uma_used_gib),
        host.and_then(|h| h.uma_total_gib),
    ) {
        (Some(u), Some(t)) => format!("UMA {u:.1}/{t:.0}G"),
        _ => "UMA --".into(),
    };
    let swap_str = host
        .and_then(|h| h.swap_used_mib)
        .map(|s| format!("Swap {s:.0}M"))
        .unwrap_or_else(|| "Swap --".into());
    let (therm_label, therm_color) = match host {
        Some(h) if h.throttled => (h.thermal_state.as_str(), RED),
        Some(h) => (h.thermal_state.as_str(), GREEN),
        None => ("--", MUTED),
    };

    let mut spans = vec![
        Span::raw(" "),
        Span::styled(health_label, health_style),
        Span::raw(" "),
        Span::styled(
            model_name,
            Style::default().fg(CYAN).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" | "),
        Span::styled(
            format!("req:{active} act/{waiting} q"),
            Style::default().fg(if active > 0 { ACCENT } else { MUTED }),
        ),
        Span::raw(" | "),
    ];

    if max_inflight >= 2 {
        spans.push(Span::styled(
            format!(" {max_inflight}-FRAME "),
            Style::default()
                .fg(Color::Black)
                .bg(ACCENT)
                .add_modifier(Modifier::BOLD),
        ));
    } else {
        spans.push(Span::styled(
            format!("inflight:{max_inflight}"),
            Style::default().fg(MUTED),
        ));
    }

    spans.extend([
        Span::raw(" | "),
        Span::styled(kv_str, Style::default().fg(kv_color)),
        Span::raw(" | "),
        Span::styled(gpu_str, Style::default().fg(GREEN)),
        Span::raw(" · "),
        Span::styled(uma_str, Style::default().fg(CYAN)),
        Span::raw(" · "),
        Span::styled(
            swap_str,
            Style::default().fg(
                if host.and_then(|h| h.swap_used_mib).unwrap_or(0.0) >= 64.0 {
                    AMBER
                } else {
                    MUTED
                },
            ),
        ),
        Span::raw(" · "),
        Span::styled(therm_label, Style::default().fg(therm_color)),
    ]);

    let strip = Paragraph::new(Line::from(spans)).block(
        Block::default()
            .borders(Borders::ALL)
            .title("Live Telemetry Strip (500ms)"),
    );
    frame.render_widget(strip, area);
}

fn render_live_sparklines(frame: &mut Frame, app: &App, area: Rect) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(area);
    let top_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[0]);
    let bot_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[1]);

    let view = app.current_view();
    let ring = view.map(|v| &v.telemetry_ring);
    let latest = ring.and_then(|r| r.latest());
    let summary = ring.map(|r| r.summary()).unwrap_or_default();

    // 1. Inst. Decode (tok/s) — Molten Gold
    let dec_w = top_cols[0].width.saturating_sub(2) as usize;
    let dec_data = ring
        .map(|r| r.decode_sparkline(dec_w))
        .unwrap_or_default();
    let cur_dec = latest.map(|s| s.inst_decode_tok_s).unwrap_or(0.0);
    let dec_title = format!(
        "Inst. Decode {cur_dec:.1} tok/s · peak {:.1} · avg {:.1}",
        summary.peak_decode_tok_s, summary.avg_decode_tok_s
    );
    let dec_spark = Sparkline::default()
        .block(Block::default().borders(Borders::ALL).title(dec_title))
        .data(&dec_data)
        .style(Style::default().fg(ACCENT));
    frame.render_widget(dec_spark, top_cols[0]);

    // 2. Inst. Prefill (tok/s) — Electric Cyan
    let pre_w = top_cols[1].width.saturating_sub(2) as usize;
    let pre_data = ring
        .map(|r| r.prefill_sparkline(pre_w))
        .unwrap_or_default();
    let cur_pre = latest.map(|s| s.inst_prefill_tok_s).unwrap_or(0.0);
    let pfx_str = latest
        .and_then(|s| s.prefix_cache_hit_pct)
        .map(|p| format!("{p:.0}%"))
        .unwrap_or_else(|| "--".into());
    let pre_title = format!(
        "Inst. Prefill {cur_pre:.0} tok/s · peak {:.0} · pfx-hit {pfx_str}",
        summary.peak_prefill_tok_s
    );
    let pre_spark = Sparkline::default()
        .block(Block::default().borders(Borders::ALL).title(pre_title))
        .data(&pre_data)
        .style(Style::default().fg(CYAN));
    frame.render_widget(pre_spark, top_cols[1]);

    // 3. Speculative alpha & Step Rate / Active Requests — Violet
    let spec_w = bot_cols[0].width.saturating_sub(2) as usize;
    let has_spec = summary.last_spec_alpha.is_some();
    let spec_data = ring
        .map(|r| {
            if has_spec {
                r.alpha_sparkline_x100(spec_w)
            } else {
                r.active_sparkline(spec_w)
            }
        })
        .unwrap_or_default();
    let cur_alpha = latest
        .and_then(|s| s.inst_spec_alpha)
        .or(summary.last_spec_alpha);
    let alpha_str = cur_alpha
        .map(|a| format!("{a:.2}"))
        .unwrap_or_else(|| "--".into());
    let pk_alpha_str = summary
        .peak_spec_alpha
        .map(|a| format!("{a:.2}"))
        .unwrap_or_else(|| "--".into());
    let cur_steps = latest.map(|s| s.inst_spec_steps_s).unwrap_or(0.0);
    let cur_act = latest.map(|s| s.active_requests).unwrap_or(0);
    let spec_title = format!(
        "Spec α {alpha_str} (pk {pk_alpha_str}) · {cur_steps:.1} stp/s · active {cur_act} (pk {})",
        summary.peak_active_requests
    );
    let spec_spark = Sparkline::default()
        .block(Block::default().borders(Borders::ALL).title(spec_title))
        .data(&spec_data)
        .style(Style::default().fg(VIOLET));
    frame.render_widget(spec_spark, bot_cols[0]);

    // 4. GPU Util % & KV Cache % — Emerald / Amber
    let gpu_w = bot_cols[1].width.saturating_sub(2) as usize;
    let gpu_data = ring
        .map(|r| r.gpu_util_sparkline(gpu_w))
        .unwrap_or_default();
    let cur_gpu = latest.and_then(|s| s.gpu_util_pct);
    let cur_kv = latest.and_then(|s| s.kv_used_pct);
    let cur_uma_pct = latest.and_then(|s| s.uma_used_pct);
    let gpu_color = if cur_gpu.unwrap_or(0.0) >= 92.0 || cur_kv.unwrap_or(0.0) >= 85.0 {
        AMBER
    } else {
        GREEN
    };
    let gpu_title = format!(
        "GPU {} (pk {}) · KV {} · UMA {}",
        cur_gpu
            .map(|u| format!("{u:.0}%"))
            .unwrap_or_else(|| "--".into()),
        summary
            .peak_gpu_util_pct
            .map(|u| format!("{u:.0}%"))
            .unwrap_or_else(|| "--".into()),
        cur_kv
            .map(|k| format!("{k:.1}%"))
            .unwrap_or_else(|| "--".into()),
        cur_uma_pct
            .map(|u| format!("{u:.0}%"))
            .unwrap_or_else(|| "--".into()),
    );
    let gpu_spark = Sparkline::default()
        .block(Block::default().borders(Borders::ALL).title(gpu_title))
        .data(&gpu_data)
        .max(100)
        .style(Style::default().fg(gpu_color));
    frame.render_widget(gpu_spark, bot_cols[1]);
}

fn build_compact_counter_lines(view: Option<&InstanceViewState>) -> Vec<Line<'static>> {
    let Some(v) = view else {
        return vec![Line::from("No endpoint selected.")];
    };
    let mut lines = Vec::new();
    if let Some(ref m) = v.live_metrics {
        lines.push(Line::from(vec![
            Span::styled("Totals: ", Style::default().fg(ACCENT)),
            Span::raw(format!(
                "prefill={} · decode={} · reused={} · done={} · fail={}",
                m.prefill_tokens, m.generated_tokens, m.reused_tokens, m.completed, m.failed
            )),
        ]));
    }
    if let Some(ref h) = v.latest_host {
        lines.push(Line::from(vec![
            Span::styled("Host:   ", Style::default().fg(CYAN)),
            Span::raw(format!(
                "{} ({}) · {}c · {}",
                h.chip_name,
                h.hardware_model,
                h.gpu_core_count
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "?".into()),
                h.thermal_state
            )),
        ]));
    }
    lines.push(Line::from(format!("Status: {}", v.status_message)));
    lines
}

fn render_smoke(frame: &mut Frame, app: &App, area: Rect) {
    let rows: Vec<Row> = app
        .current_view()
        .map(|v| {
            v.smoke_checks
                .iter()
                .map(|c| {
                    let (tag, col) = if c.skipped {
                        ("SKIP", MUTED)
                    } else if !c.passed {
                        ("FAIL", RED)
                    } else if c.soft_warning {
                        ("WARN", ACCENT)
                    } else {
                        ("PASS", GREEN)
                    };
                    Row::new(vec![
                        Cell::from(tag).style(Style::default().fg(col)),
                        Cell::from(c.name.clone()),
                        Cell::from(format!("{:.1} ms", c.latency_ms)),
                        Cell::from(c.detail.clone()),
                    ])
                })
                .collect()
        })
        .unwrap_or_default();

    let table = Table::new(
        rows,
        [
            Constraint::Length(6),
            Constraint::Length(34),
            Constraint::Length(11),
            Constraint::Min(20),
        ],
    )
    .header(
        Row::new(vec!["State", "Check", "Latency", "Detail"])
            .style(Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
    )
    .block(Block::default().borders(Borders::ALL).title("Smoke Suite"));
    frame.render_widget(table, area);
}

fn render_prefill(frame: &mut Frame, app: &App, area: Rect) {
    let rows: Vec<Row> = app
        .current_view()
        .map(|v| {
            v.prefill_points
                .iter()
                .map(|p| {
                    Row::new(vec![
                        Cell::from(p.label.clone()),
                        Cell::from(
                            p.actual_prompt_tokens
                                .map(|n| n.to_string())
                                .unwrap_or_else(|| "?".into()),
                        ),
                        Cell::from(
                            p.ttft_ms
                                .map(|t| format!("{t:.1} ms"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(
                            p.prefill_tok_s
                                .map(|r| format!("{r:.0} t/s"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(if p.verified_cold { "COLD" } else { "HIT" }),
                        Cell::from(if p.needle_matched { "OK" } else { "MISS" }),
                    ])
                })
                .collect()
        })
        .unwrap_or_default();

    let table = Table::new(
        rows,
        [
            Constraint::Length(18),
            Constraint::Length(10),
            Constraint::Length(12),
            Constraint::Length(14),
            Constraint::Length(8),
            Constraint::Length(8),
        ],
    )
    .header(
        Row::new(vec!["Point", "Tokens", "TTFT", "Prefill", "Cold", "Needle"])
            .style(Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
    )
    .block(
        Block::default()
            .borders(Borders::ALL)
            .title("Cold Prefill, temper Prefix-Cache & Deep-Context Retention"),
    );
    frame.render_widget(table, area);
}

fn render_decode(frame: &mut Frame, app: &App, area: Rect) {
    let rows: Vec<Row> = app
        .current_view()
        .map(|v| {
            v.decode_cells
                .iter()
                .map(|c| {
                    Row::new(vec![
                        Cell::from(c.domain.label()),
                        Cell::from(format!("C{}", c.concurrency)),
                        Cell::from(format!("{:.1}", c.agg_for_mode(app.agg_mode))),
                        Cell::from(format!("{:.1}", c.request_decode_tok_s.mean)),
                        Cell::from(
                            c.answer_agg_for_mode(app.agg_mode)
                                .map(|a| format!("{a:.1}"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(
                            c.verify_steps_per_sec
                                .map(|s| format!("{s:.1}"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(
                            c.speculative_alpha
                                .map(|a| format!("{a:.2}"))
                                .unwrap_or_else(|| "--".into()),
                        ),
                        Cell::from(format!("{:.1}/{:.1}", c.itl_ms.p50, c.itl_ms.p95)),
                    ])
                })
                .collect()
        })
        .unwrap_or_default();

    let table = Table::new(
        rows,
        [
            Constraint::Length(10),
            Constraint::Length(5),
            Constraint::Length(10),
            Constraint::Length(9),
            Constraint::Length(9),
            Constraint::Length(9),
            Constraint::Length(8),
            Constraint::Min(14),
        ],
    )
    .header(
        Row::new(vec![
            "Domain",
            "C",
            match app.agg_mode {
                crate::cli::AggMode::Overlap => "AGG:OVL",
                crate::cli::AggMode::Sustained => "AGG:SUS",
            },
            "PER-REQ",
            "ANS",
            "Stp/s",
            "Alpha",
            "ITL p50/p95 ms",
        ])
        .style(Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
    )
    .block(
        Block::default()
            .borders(Borders::ALL)
            .title("4-Domain Decode Sweep & Speculative Alpha"),
    );
    frame.render_widget(table, area);
}

fn render_mixed(frame: &mut Frame, app: &App, area: Rect) {
    let text = match app.current_view().and_then(|v| v.mixed_result.as_ref()) {
        Some(m) => format!(
            "Concurrency: C{}\nEvents: {} (ok={}, failed={}, 429/5xx={})\nTrace SHA-256: {}\nAggregate: {:.1} tok/s  (1s peak: {})\nITL p50/p95/p99/max: {:.1} / {:.1} / {:.1} / {:.1} ms\nSpeculative alpha: {}\nPeak active/pending: {}/{}",
            m.concurrency,
            m.trace_events_total,
            m.requests_ok,
            m.requests_failed,
            m.http_429_5xx,
            m.trace_sha256,
            m.aggregate_tok_s,
            m.peak_1s_agg_tok_s
                .map(|v| format!("{v:.1} tok/s"))
                .unwrap_or_else(|| "--".into()),
            m.itl_ms.p50,
            m.itl_ms.p95,
            m.itl_ms.p99,
            m.itl_ms.max,
            m.speculative_alpha
                .map(|a| format!("{a:.2}"))
                .unwrap_or_else(|| "--".into()),
            m.peak_active,
            m.peak_pending
        ),
        None => "No mixed-traffic run recorded yet. Press `m` to run Mixed suite.".into(),
    };
    let p = Paragraph::new(text)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("Mixed Prefill + Decode Interference"),
        )
        .wrap(Wrap { trim: false });
    frame.render_widget(p, area);
}

fn render_topology(frame: &mut Frame, app: &App, area: Rect) {
    let mut rows = Vec::new();
    if let Some(topo) = app.current_view().and_then(|v| v.live_topology.as_ref()) {
        for host in &topo.hosts {
            for gpu in &host.gpus {
                let tot_gb = gpu.memory_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                let free_gb = gpu.memory_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                rows.push(Row::new(vec![
                    Cell::from(host.host.clone()),
                    Cell::from(gpu.name.clone()),
                    Cell::from(gpu.hardware_model.clone()),
                    Cell::from(
                        gpu.gpu_core_count
                            .map(|c| format!("{c}c"))
                            .unwrap_or_else(|| "--".into()),
                    ),
                    Cell::from(
                        gpu.utilization_pct
                            .map(|u| format!("{u}%"))
                            .unwrap_or_else(|| "--".into()),
                    ),
                    Cell::from(format!("{:.1}/{:.1} GiB", (tot_gb - free_gb).max(0.0), tot_gb)),
                    Cell::from(if gpu.throttle_reasons.is_empty() {
                        "NOMINAL".into()
                    } else {
                        gpu.throttle_reasons.join(",")
                    }),
                ]));
            }
        }
    }

    let table = Table::new(
        rows,
        [
            Constraint::Length(16),
            Constraint::Length(20),
            Constraint::Length(10),
            Constraint::Length(6),
            Constraint::Length(7),
            Constraint::Length(16),
            Constraint::Min(14),
        ],
    )
    .header(
        Row::new(vec![
            "Host", "Chip", "Model", "Cores", "GPU%", "Unified Mem", "Thermal",
        ])
        .style(Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)),
    )
    .block(
        Block::default()
            .borders(Borders::ALL)
            .title("Apple Silicon / SSH / lattice Cluster Topology"),
    );
    frame.render_widget(table, area);
}

fn render_compare(frame: &mut Frame, app: &App, area: Rect) {
    let text = match (
        app.baseline_report.as_ref(),
        app.current_view().and_then(|v| v.last_report.as_ref()),
    ) {
        (Some(base), Some(cand)) => {
            let diff = compare::compare_reports(base, cand);
            compare::format_comparison_table(&diff)
        }
        (None, _) => {
            "Launch with `clink tui --baseline baseline.json` to enable live A/B comparison.".into()
        }
        (Some(_), None) => "Baseline loaded. Press `r` to run candidate suites and compare.".into(),
    };
    let p = Paragraph::new(text)
        .block(Block::default().borders(Borders::ALL).title("A/B Compare"))
        .wrap(Wrap { trim: false });
    frame.render_widget(p, area);
}

fn render_evals(frame: &mut Frame, app: &App, area: Rect) {
    let mut lines = Vec::new();
    if let Some(v) = app.current_view() {
        for ev in &v.eval_results {
            lines.push(Line::from(format!(
                "[EVAL] {:<16}  {}/{} ({:.1}%)  alpha={}",
                ev.profile_id,
                ev.correct_count,
                ev.ok_runs,
                ev.pass_rate_pct,
                ev.speculative_alpha
                    .map(|a| format!("{a:.2}"))
                    .unwrap_or_else(|| "--".into())
            )));
        }
        if let Some(ref te) = v.tool_eval_result {
            lines.push(Line::from(format!(
                "[TOOL] score={:.1}% ({}/{}) mode={}",
                te.final_score.unwrap_or(0.0),
                te.pass_count,
                te.scenarios_total,
                te.runner_mode
            )));
        }
        if let Some(ref sb) = v.speed_bench_result {
            lines.push(Line::from(format!(
                "[SPDB] C1={} t/s  C4={} t/s  Prefill={} t/s  Alpha={}",
                sb.c1_decode_tok_s
                    .map(|x| format!("{x:.1}"))
                    .unwrap_or_else(|| "--".into()),
                sb.c4_decode_tok_s
                    .map(|x| format!("{x:.1}"))
                    .unwrap_or_else(|| "--".into()),
                sb.prefill_tok_s
                    .map(|x| format!("{x:.0}"))
                    .unwrap_or_else(|| "--".into()),
                sb.macro_acceptance_len
                    .map(|x| format!("{x:.2}"))
                    .unwrap_or_else(|| "--".into()),
            )));
        }
    }
    if lines.is_empty() {
        lines.push(Line::from(
            "No eval/speed-bench results yet. Press `v` (Evals) or `b` (Speed-Bench).",
        ));
    }
    let p = Paragraph::new(lines)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("Quality Evals, Tool-Eval & Speed-Bench"),
        )
        .wrap(Wrap { trim: true });
    frame.render_widget(p, area);
}

fn render_markdown_modal(frame: &mut Frame, content: &str, scroll: u16) {
    let area = centered_rect(80, 80, frame.area());
    frame.render_widget(Clear, area);
    let p = Paragraph::new(content)
        .scroll((scroll, 0))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("Markdown / Discord Summary Card (↑/↓ scroll, Esc/y close)"),
        )
        .wrap(Wrap { trim: false });
    frame.render_widget(p, area);
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let popup_layout = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(popup_layout[1])[1]
}
