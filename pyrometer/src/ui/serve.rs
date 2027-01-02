//! Serve page: serving groups table, dual prefill/decode braille charts,
//! a three-column metrics strip, and the focused group's accelerators.

use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Widget};

use super::{
    Kv, bold, centered_msg, dim, health_dot, kv_lines, pad, panel_sub, panel_title, rate_cell,
    truncate, truncate_line,
};
use crate::app::{AppState, Hit};
use crate::config::NodeConfig;
use crate::graph::{BrailleAreaChart, GraphPalette, fmt_bytes, fmt_pct, fmt_rate_short};
use crate::history::{Derived, LatticeTelemetry, NodeHistory};
use crate::serving::{GroupState, GroupSummary, summaries};
use crate::theme::Theme;
use crate::ui::widgets::{fmt_latency_ms, fmt_opt_pct, framed_block};

pub(crate) fn draw(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    now_unix: u64,
    theme: &Theme,
    hits: &mut Vec<(Rect, Hit)>,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let visible: Vec<NodeConfig> = app.visible_nodes().into_iter().cloned().collect();
    let groups = summaries(
        &app.cluster_history,
        &visible,
        app.interval,
        now_unix,
        app.paused,
    );
    if groups.is_empty() {
        centered_msg(buf, area, "no nodes in this view", theme);
        return;
    }
    let focused_group = app
        .focused_node()
        .map(|n| n.cluster_name().to_string())
        .unwrap_or_default();
    let sel = groups
        .iter()
        .position(|g| g.name == focused_group)
        .unwrap_or(0);

    let table_h = (groups.len() as u16 + 3)
        .clamp(4, 10)
        .min(area.height / 2)
        .max(4);
    let gpu_rows = groups[sel].gpus().count().max(1) as u16;
    let gpu_h = (gpu_rows + 3).clamp(4, 12).min(area.height / 3).max(4);
    let lattice = groups[sel].lattice.as_ref().filter(|l| l.world_size > 1);
    let lattice_h: u16 = if lattice.is_some() && area.height >= 16 {
        1
    } else {
        0
    };
    let detail_h: u16 = if area.height >= 26 + lattice_h { 6 } else { 0 };
    let rows = Layout::vertical([
        Constraint::Length(table_h),
        Constraint::Min(6),
        Constraint::Length(detail_h),
        Constraint::Length(lattice_h),
        Constraint::Length(gpu_h),
    ])
    .split(area);

    draw_groups(buf, rows[0], &groups, sel, theme, hits);
    draw_charts(buf, rows[1], &groups[sel], app, theme);
    if detail_h > 0 {
        draw_detail(buf, rows[2], &groups[sel], app, theme);
    }
    if let Some(lat) = lattice
        && lattice_h > 0
    {
        draw_lattice_strip(buf, rows[3], lat, theme);
    }
    draw_gpus(buf, rows[4], &groups[sel], app, now_unix, theme);
}

fn fmt_collective_us(us: Option<f64>) -> String {
    match us {
        Some(v) if v.is_finite() && v >= 0.0 => {
            if v >= 1000.0 {
                format!("{:.2} ms", v / 1000.0)
            } else {
                format!("{v:.0} µs")
            }
        }
        _ => "—".to_string(),
    }
}

fn draw_lattice_strip(buf: &mut Buffer, area: Rect, lattice: &LatticeTelemetry, theme: &Theme) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let bg = Style::new().bg(theme.surface);
    let fabric_text = if lattice.qps_active > 0 {
        format!(
            "{} rails · {} QPs",
            lattice.rails_active, lattice.qps_active
        )
    } else {
        format!("{} tcp rails", lattice.rails_active)
    };
    let gbps = if lattice.collective_gbps.is_finite() && lattice.collective_gbps > 0.0 {
        lattice.collective_gbps
    } else {
        0.0
    };
    let gbps_color = if gbps > 0.0 { theme.ok } else { theme.dim };
    let avg_text = match lattice.collective_avg_us {
        Some(_) => format!("{}/op", fmt_collective_us(lattice.collective_avg_us)),
        None => "—/op".to_string(),
    };

    let mut spans: Vec<Span<'static>> = vec![
        Span::styled(
            " lattice ",
            bg.fg(theme.accent)
                .add_modifier(ratatui::style::Modifier::BOLD),
        ),
        Span::styled(
            format!("TP{} ", lattice.world_size),
            bg.fg(theme.fg)
                .add_modifier(ratatui::style::Modifier::BOLD),
        ),
        Span::styled(format!("r{} · {fabric_text} · ", lattice.rank), bg.fg(theme.dim)),
        Span::styled(
            format!("{gbps:.2} Gb/s"),
            bg.fg(gbps_color)
                .add_modifier(ratatui::style::Modifier::BOLD),
        ),
        Span::styled(" · ", bg.fg(theme.dim)),
        Span::styled(
            avg_text,
            bg.fg(theme.series[1])
                .add_modifier(ratatui::style::Modifier::BOLD),
        ),
    ];
    if lattice.collective_max_us.is_some() {
        spans.push(Span::styled(
            format!(" (max {})", fmt_collective_us(lattice.collective_max_us)),
            bg.fg(theme.dim),
        ));
    }
    spans.push(Span::styled(
        format!(" · {} ops", fmt_rate_short(lattice.collectives_total as f64)),
        bg.fg(theme.fg),
    ));
    if lattice.pinned_metal_regions > 0 {
        spans.push(Span::styled(
            format!(" · {} Metal MRs", lattice.pinned_metal_regions),
            bg.fg(theme.accent),
        ));
    }

    let width = area.width as usize;
    let mut line = truncate_line(Line::from(spans), width);
    let used = line.width();
    if used < width {
        line.spans.push(Span::styled(" ".repeat(width - used), bg));
    }
    Paragraph::new(line).style(bg).render(area, buf);
}

#[allow(clippy::too_many_arguments)]
fn draw_groups(
    buf: &mut Buffer,
    area: Rect,
    groups: &[GroupSummary],
    sel: usize,
    theme: &Theme,
    hits: &mut Vec<(Rect, Hit)>,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let block = framed_block(
        panel_title(theme, "groups"),
        panel_sub(
            theme,
            format!(
                "{} groups · cluster tags · config order is rank order",
                groups.len()
            ),
        ),
        false,
        theme,
    );
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.height == 0 || inner.width == 0 {
        return;
    }
    let width = inner.width as usize;
    let wide = inner.width >= 100;
    let name_w = groups
        .iter()
        .map(|g| g.name.chars().count())
        .max()
        .unwrap_or(4)
        .clamp(4, 16);
    let model_w = groups
        .iter()
        .map(|g| model_label(g).chars().count())
        .max()
        .unwrap_or(6)
        .clamp(8, if wide { 26 } else { 14 });

    let header = format!(
        "   {:<name_w$} {:<model_w$} {:>5}  {:<8}{:>8}{:>9}{:>7}{:>7}{:>7}{:>6}  stack",
        "group", "model", "ranks", "state", "prefill", "decode", "act", "queued", "accept", "kv",
    );
    let mut lines: Vec<Line<'static>> = vec![truncate_line(
        Line::from(Span::styled(header, dim(theme))),
        width,
    )];

    let budget = inner.height.saturating_sub(1) as usize;
    let first = if budget > 0 && sel >= budget {
        sel + 1 - budget
    } else {
        0
    };
    for (index, group) in groups.iter().enumerate().skip(first).take(budget) {
        let is_sel = index == sel;
        let base = if is_sel {
            Style::new().bg(theme.surface)
        } else {
            Style::new()
        };

        let (glyph, state_color) = match group.state() {
            GroupState::Live if group.serving_ranks() > 0 => ("●", theme.ok),
            GroupState::Live => ("●", theme.muted),
            GroupState::Partial(..) => ("◐", theme.warn),
            GroupState::Down => ("✕", theme.bad),
        };
        let state_text = format!("{glyph} {}", group.state().text());
        let stack = stack_label(group);
        let accept = group
            .spec_accept_per_step
            .filter(|v| v.is_finite())
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "—".to_string());
        let kv_color = group
            .kv_pct
            .map(|p| theme.meter_color(p, 75.0, 90.0))
            .unwrap_or(theme.dim);
        let kv_text = fmt_opt_pct(group.kv_pct);

        let row_y = inner.y + 1 + (index - first) as u16;
        hits.push((
            Rect {
                x: inner.x,
                y: row_y,
                width: inner.width,
                height: 1,
            },
            Hit::Node(
                group
                    .ranks
                    .first()
                    .map(|r| r.name.clone())
                    .unwrap_or_default(),
            ),
        ));

        let spans = vec![
            Span::styled(
                if is_sel { " ▸ " } else { "   " },
                base.fg(theme.accent),
            ),
            Span::styled(
                format!("{:<name_w$} ", pad(&group.name, name_w)),
                base.fg(theme.fg).add_modifier(ratatui::style::Modifier::BOLD),
            ),
            Span::styled(
                format!("{:<model_w$} ", pad(&model_label(group), model_w)),
                base.fg(theme.accent),
            ),
            Span::styled(
                format!("{:>5}  ", format!("{}/{}", group.live_ranks(), group.total_ranks())),
                base.fg(theme.dim),
            ),
            Span::styled(
                format!("{:<8}", truncate(&state_text, 8)),
                base.fg(state_color).add_modifier(ratatui::style::Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "{:>8}",
                    if group.serving_ranks() > 0 {
                        rate_cell(group.prefill_smooth)
                    } else {
                        "—".to_string()
                    }
                ),
                base.fg(if group.serving_ranks() > 0 {
                    theme.series[0]
                } else {
                    theme.dim
                }),
            ),
            Span::styled(
                format!(
                    "{:>9}",
                    if group.serving_ranks() > 0 {
                        rate_cell(group.decode_smooth)
                    } else {
                        "—".to_string()
                    }
                ),
                base.fg(if group.serving_ranks() > 0 {
                    theme.series[2]
                } else {
                    theme.dim
                }),
            ),
            Span::styled(
                format!("{:>7}", group.active),
                base.fg(if group.queued > 0 { theme.fg } else { theme.dim }),
            ),
            Span::styled(
                format!("{:>7}", group.queued),
                base.fg(if group.queued > 5 {
                    theme.bad
                } else if group.queued > 0 {
                    theme.warn
                } else {
                    theme.dim
                }),
            ),
            Span::styled(format!("{:>7}", accept), base.fg(theme.series[1])),
            Span::styled(format!("{:>6}", kv_text), base.fg(kv_color)),
            Span::styled(format!("  {stack}"), base.fg(theme.dim)),
        ];
        let mut line = truncate_line(Line::from(spans), width);
        let used = line.width();
        if is_sel && used < width {
            line.spans
                .push(Span::styled(" ".repeat(width - used), base));
        }
        lines.push(line);
    }
    Paragraph::new(lines)
        .style(Style::new().bg(theme.bg))
        .render(inner, buf);
}

fn model_label(group: &GroupSummary) -> String {
    match group.model.as_deref() {
        Some(model) => model.rsplit('/').next().unwrap_or(model).to_string(),
        None => "—".to_string(),
    }
}

fn stack_label(group: &GroupSummary) -> String {
    if !group.stack.is_empty() {
        group.stack.clone()
    } else if group.ranks.iter().any(|r| r.standalone_proc.is_some()) {
        "no metrics".to_string()
    } else {
        "—".to_string()
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_side(
    buf: &mut Buffer,
    area: Rect,
    title: &str,
    extract: fn(&Derived) -> f64,
    palette: GraphPalette,
    history: Option<&NodeHistory>,
    window_secs: u64,
    gradient_fill: bool,
    group_smooth: f64,
    raw: f64,
    avg30: f64,
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let values: Vec<f64> = history
        .map(|h| h.window_series(window_secs, extract))
        .unwrap_or_default();
    let peak = history
        .map(|h| h.window_peak(window_secs, extract))
        .unwrap_or(0.0);
    let title_line = Line::from(vec![
        Span::styled(format!(" {title} "), bold(theme.fg)),
        Span::styled(
            format!("5s mean · group {} · ", rate_cell(group_smooth)),
            dim(theme),
        ),
        Span::styled(format!("peak {} ", rate_cell(peak)), dim(theme)),
    ]);
    let bottom = Some(Line::from(Span::styled(
        format!(
            " raw {} · 30s avg {} tok/s ",
            fmt_rate_short(raw),
            fmt_rate_short(avg30)
        ),
        dim(theme),
    )));
    let block = framed_block(
        truncate_line(title_line, area.width.saturating_sub(2) as usize),
        bottom,
        false,
        theme,
    );
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let has_data = history.is_some_and(|h| !h.is_empty());
    if !has_data {
        centered_msg(buf, inner, "waiting for serving metrics…", theme);
        return;
    }
    BrailleAreaChart::new(&values, palette, theme)
        .gradient_fill(gradient_fill)
        .unit_formatter(fmt_rate_short)
        .render(inner, buf);
}

fn draw_charts(
    buf: &mut Buffer,
    area: Rect,
    group: &GroupSummary,
    app: &AppState,
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let cols = Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(area);
    let history = group
        .rank_zero()
        .and_then(|r| app.cluster_history.node(&r.name));
    let window = app.window_secs;
    draw_side(
        buf,
        cols[0],
        "prefill",
        |d| d.prefill_smooth_5s,
        GraphPalette::Prefill,
        history,
        window,
        app.gradient_fill,
        group.prefill_smooth,
        group.prefill_raw,
        group.prefill_avg30,
        theme,
    );
    draw_side(
        buf,
        cols[1],
        "decode",
        |d| d.decode_smooth_5s,
        GraphPalette::Decode,
        history,
        window,
        app.gradient_fill,
        group.decode_smooth,
        group.decode_raw,
        group.decode_avg30,
        theme,
    );
}

fn draw_detail(
    buf: &mut Buffer,
    area: Rect,
    group: &GroupSummary,
    app: &AppState,
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let cols = Layout::horizontal([
        Constraint::Percentage(34),
        Constraint::Percentage(33),
        Constraint::Percentage(33),
    ])
    .split(area);

    // Latency.
    let lat_block = framed_block(
        panel_title(theme, "latency"),
        panel_sub(theme, "30s · delta histograms"),
        false,
        theme,
    );
    let lat_inner = lat_block.inner(cols[0]);
    lat_block.render(cols[0], buf);
    if lat_inner.width > 0 && lat_inner.height > 0 {
        let lat = vec![
            Kv::colored("TTFT p50", fmt_latency_ms(group.ttft_p50_ms), "first token", theme.accent),
            Kv::colored("TTFT p95", fmt_latency_ms(group.ttft_p95_ms), "1-in-20", theme.warn),
            Kv::colored("TPOT p50", fmt_latency_ms(group.tpot_p50_ms), "per token", theme.ok),
            Kv::colored("TPOT p95", fmt_latency_ms(group.tpot_p95_ms), "1-in-20", theme.bad),
        ];
        Paragraph::new(kv_lines(theme, lat, lat_inner.width as usize))
            .style(Style::new().bg(theme.bg))
            .render(lat_inner, buf);
    }

    // Spec & cache.
    let rank_latest = group
        .rank_zero()
        .and_then(|r| app.cluster_history.node(&r.name))
        .and_then(|h| h.latest())
        .map(|(_, d)| d);
    let cache_block = framed_block(
        panel_title(theme, "spec & cache"),
        panel_sub(theme, "30s windows"),
        false,
        theme,
    );
    let cache_inner = cache_block.inner(cols[1]);
    cache_block.render(cols[1], buf);
    if cache_inner.width > 0 && cache_inner.height > 0 {
        let accept = group
            .spec_accept_per_step
            .filter(|v| v.is_finite())
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "—".to_string());
        let kv_gloss = match rank_latest {
            Some(d) if d.kv_pages_total > 0 || d.kv_used_bytes > 0 => format!(
                "{} · {}/{} pages",
                fmt_bytes(d.kv_used_bytes as f64),
                d.kv_pages_used,
                d.kv_pages_total
            ),
            _ => "excl. cached prefixes".to_string(),
        };
        let kv_color = group
            .kv_pct
            .map(|p| theme.meter_color(p, 75.0, 90.0))
            .unwrap_or(theme.dim);
        let prefix = group
            .prefix_hit_pct
            .filter(|v| v.is_finite())
            .map(|p| format!("{p:.0}%"))
            .unwrap_or_else(|| "—".to_string());
        let temper_active = group.temper_restores_ps > 0.0 || group.temper_spills_ps > 0.0;
        let fourth = if temper_active {
            Kv::colored(
                "temper",
                format!(
                    "{} / {}",
                    fmt_rate_short(group.temper_restores_ps),
                    fmt_rate_short(group.temper_spills_ps)
                ),
                "restores/spills",
                theme.series[1],
            )
        } else {
            Kv::colored(
                "preempt",
                format!("{:.0}", group.preemptions),
                "KV evictions",
                if group.preemptions > 0.0 {
                    theme.warn
                } else {
                    theme.dim
                },
            )
        };
        let cache = vec![
            Kv::colored("accept", accept, "tokens/step", theme.series[2]),
            Kv::colored("gpu KV", fmt_opt_pct(group.kv_pct), kv_gloss, kv_color),
            Kv::colored("prefix hit", prefix, "30s reuse", theme.series[0]),
            fourth,
        ];
        Paragraph::new(kv_lines(theme, cache, cache_inner.width as usize))
            .style(Style::new().bg(theme.bg))
            .render(cache_inner, buf);
    }

    // Requests.
    let req_block = framed_block(
        panel_title(theme, "requests"),
        panel_sub(theme, "group total"),
        false,
        theme,
    );
    let req_inner = req_block.inner(cols[2]);
    req_block.render(cols[2], buf);
    if req_inner.width > 0 && req_inner.height > 0 {
        let ranks_value = if group.poisoned {
            format!("{}/{} ⚠", group.live_ranks(), group.total_ranks())
        } else {
            format!("{}/{}", group.live_ranks(), group.total_ranks())
        };
        let ranks_gloss = if group.poisoned {
            "poisoned"
        } else {
            "live · total"
        };
        let ranks_color = if group.poisoned {
            theme.bad
        } else {
            theme.muted
        };
        let mut ranks = Kv::colored("ranks", ranks_value, ranks_gloss, ranks_color);
        if group.poisoned {
            ranks = ranks.gloss_colored(theme.bad);
        }
        let req = vec![
            Kv::colored(
                "active",
                group.active.to_string(),
                "in flight",
                if group.active > 0 { theme.ok } else { theme.dim },
            ),
            Kv::colored(
                "queued",
                group.queued.to_string(),
                "waiting",
                if group.queued > 5 {
                    theme.bad
                } else if group.queued > 0 {
                    theme.warn
                } else {
                    theme.dim
                },
            ),
            Kv::colored("finished", rate_cell(group.finished_rps), "req/s · 30s", theme.accent),
            ranks,
        ];
        Paragraph::new(kv_lines(theme, req, req_inner.width as usize))
            .style(Style::new().bg(theme.bg))
            .render(req_inner, buf);
    }
}

fn draw_gpus(
    buf: &mut Buffer,
    area: Rect,
    group: &GroupSummary,
    app: &AppState,
    now_unix: u64,
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let total = group.gpus().count();
    let block = framed_block(
        panel_title(theme, "accelerators"),
        panel_sub(
            theme,
            format!(
                "{total} gpu{} · {} rank{} · held by group rank",
                if total == 1 { "" } else { "s" },
                group.total_ranks(),
                if group.total_ranks() == 1 { "" } else { "s" }
            ),
        ),
        false,
        theme,
    );
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let width = inner.width as usize;
    let name_w = group
        .ranks
        .iter()
        .map(|r| r.name.chars().count())
        .max()
        .unwrap_or(4)
        .clamp(4, 16);
    let header = format!(
        "   {:<name_w$} {:>4} {:>4} {:>6} {:>20} {:>9} held by",
        "node", "rank", "gpu", "util", "UMA memory", "thermal",
    );
    let mut lines: Vec<Line<'static>> = vec![truncate_line(
        Line::from(Span::styled(header, dim(theme))),
        width,
    )];
    if total == 0 {
        if inner.height >= 2 {
            lines.push(truncate_line(
                Line::from(Span::styled(" no accelerated devices reported", dim(theme))),
                width,
            ));
        }
    } else {
        let budget = inner.height.saturating_sub(1) as usize;
        let mut count = 0usize;
        for (row, gpu) in group.gpus() {
            if count >= budget {
                break;
            }
            let health = app.health_of(&row.name, now_unix);
            let used_pct = if gpu.uma_total_bytes > 0 {
                gpu.uma_used_bytes as f64 / gpu.uma_total_bytes as f64 * 100.0
            } else {
                f64::NAN
            };
            let util_color = theme.meter_color(gpu.util_pct, app.config.alerts.gpu_warn, 97.0);
            let mem_color = theme.meter_color(
                used_pct,
                app.config.alerts.uma_warn * 100.0,
                app.config.alerts.uma_crit * 100.0,
            );
            let (thermal_text, thermal_color) =
                if gpu.throttled || gpu.thermal_state.eq_ignore_ascii_case("throttled") {
                    ("throttled".to_string(), theme.bad)
                } else if gpu.thermal_state.is_empty() {
                    ("—".to_string(), theme.dim)
                } else {
                    (truncate(&gpu.thermal_state, 9), theme.ok)
                };
            let held = match &gpu.held_by {
                Some(label) if !label.is_empty() => {
                    Span::styled(label.clone(), Style::new().fg(theme.accent))
                }
                _ => Span::styled("—".to_string(), dim(theme)),
            };
            let spans = vec![
                Span::styled(" ", Style::new()),
                health_dot(&health, theme),
                Span::styled(
                    format!(" {:<name_w$} ", pad(&row.name, name_w)),
                    Style::new().fg(theme.fg),
                ),
                Span::styled(format!("{:>4} ", format!("r{}", row.rank)), dim(theme)),
                Span::styled(format!("{:>4} ", format!("g{}", gpu.index)), dim(theme)),
                Span::styled(
                    format!("{:>6} ", fmt_pct(gpu.util_pct)),
                    bold(util_color),
                ),
                Span::styled(
                    format!(
                        "{:>20} ",
                        format!(
                            "{} / {}",
                            fmt_bytes(gpu.uma_used_bytes as f64),
                            fmt_bytes(gpu.uma_total_bytes as f64)
                        )
                    ),
                    Style::new().fg(mem_color),
                ),
                Span::styled(format!("{:>9} ", thermal_text), Style::new().fg(thermal_color)),
                held,
            ];
            lines.push(truncate_line(Line::from(spans), width));
            count += 1;
        }
    }
    Paragraph::new(lines)
        .style(Style::new().bg(theme.bg))
        .render(inner, buf);
}
