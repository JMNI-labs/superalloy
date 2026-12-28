//! Cluster page: summary strip plus panels, table, and compare views.

use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Widget};

use super::node::hero_meters;
use super::{
    bold, centered_msg, chart_extract, chart_formatter, chart_is_pct, dim, fmt_chart_value,
    health_dot, health_text, latest_of, pad, panel_sub, panel_title, rate_cell,
    render_chart_body, truncate, truncate_line,
};
use crate::app::{AppState, ChartKind, ClusterView, Hit};
use crate::config::NodeConfig;
use crate::graph::{MultiSeriesChart, fmt_bytes, fmt_bytes_per_sec, fmt_pct};
use crate::history::{Health, NodeHistory};
use crate::theme::Theme;
use crate::ui::widgets::{HeroMeter, framed_block, meter_bar_spans, render_hero_bar};

/// Rows a node panel band needs to stay legible.
const MIN_BAND: u16 = 8;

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
    let visible = app.visible_nodes();
    if visible.is_empty() {
        centered_msg(buf, area, "no nodes in this view", theme);
        return;
    }
    let summary_h: u16 = if area.height >= 20 { 3 } else { 0 };
    if summary_h > 0 {
        draw_summary(
            buf,
            Rect {
                x: area.x,
                y: area.y,
                width: area.width,
                height: summary_h,
            },
            app,
            &visible,
            now_unix,
            theme,
        );
    }
    let body = Rect {
        x: area.x,
        y: area.y + summary_h,
        width: area.width,
        height: area.height.saturating_sub(summary_h),
    };
    match app.cluster_view {
        ClusterView::Panels => {
            let cols = if body.width >= 150 && visible.len() >= 2 {
                2
            } else {
                1
            };
            let rows = visible.len().div_ceil(cols) as u16;
            if rows.saturating_mul(MIN_BAND) > body.height {
                draw_table_with_detail(buf, body, app, &visible, now_unix, theme, hits);
            } else {
                draw_panels(buf, body, app, &visible, now_unix, theme, hits, cols);
            }
        }
        ClusterView::Table => {
            draw_table_with_detail(buf, body, app, &visible, now_unix, theme, hits);
        }
        ClusterView::Compare => draw_compare(buf, body, app, &visible, theme),
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_summary(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    visible: &[&NodeConfig],
    now_unix: u64,
    theme: &Theme,
) {
    let mut up = 0usize;
    let mut stale = 0usize;
    let mut down = 0usize;
    let mut gpu_sum = 0.0f64;
    let mut gpu_n = 0usize;
    let mut gpu_max = f64::NEG_INFINITY;
    let mut gpu_max_node = String::new();
    let mut mem_used = 0u64;
    let mut mem_total = 0u64;
    let mut decode = 0.0f64;
    let mut prefill = 0.0f64;
    let mut serving_n = 0usize;
    let mut rx = 0.0f64;
    let mut tx = 0.0f64;

    for node in visible {
        let health = app.health_of(&node.name, now_unix);
        match health {
            Health::Ok => up += 1,
            Health::Stale(_) => stale += 1,
            Health::Down(_) => down += 1,
            Health::Connecting => {}
        }
        if matches!(health, Health::Down(_) | Health::Connecting) {
            continue;
        }
        let Some((sample, derived)) = latest_of(app, &node.name) else {
            continue;
        };
        if derived.gpu_util_pct.is_finite() {
            gpu_sum += derived.gpu_util_pct;
            gpu_n += 1;
            if derived.gpu_util_pct > gpu_max {
                gpu_max = derived.gpu_util_pct;
                gpu_max_node = node.name.clone();
            }
        }
        mem_used += sample.memory.used_bytes;
        mem_total += sample.memory.total_bytes;
        if derived.serving {
            serving_n += 1;
            decode += derived.decode_smooth_5s;
            prefill += derived.prefill_smooth_5s;
        }
        rx += derived.net_rx_bps;
        tx += derived.net_tx_bps;
    }

    let total = visible.len();
    let up_total = up + stale;
    let nodes_color = if down > 0 {
        theme.bad
    } else if stale > 0 {
        theme.warn
    } else {
        theme.ok
    };
    let mut gloss: Vec<String> = Vec::new();
    if stale > 0 {
        gloss.push(format!("{stale} stale"));
    }
    if down > 0 {
        gloss.push(format!("{down} down"));
    }
    let nodes_sub = if gloss.is_empty() {
        "all healthy".to_string()
    } else {
        gloss.join(" · ")
    };
    let gpu_avg = if gpu_n > 0 {
        gpu_sum / gpu_n as f64
    } else {
        f64::NAN
    };
    let gpu_sub = if gpu_n > 1 && gpu_max.is_finite() {
        format!("max {} {gpu_max_node}", fmt_pct(gpu_max))
    } else {
        "avg · max".to_string()
    };
    let mem_pct = if mem_total > 0 {
        mem_used as f64 / mem_total as f64 * 100.0
    } else {
        f64::NAN
    };
    let mem_color = theme.meter_color(
        mem_pct,
        app.config.alerts.uma_warn * 100.0,
        app.config.alerts.uma_crit * 100.0,
    );

    let meters = vec![
        HeroMeter {
            label: "nodes",
            value_text: format!("{up_total}/{total} up"),
            sub_text: nodes_sub,
            pct: None,
            color: nodes_color,
        },
        HeroMeter {
            label: "gpu avg",
            value_text: fmt_pct(gpu_avg),
            sub_text: gpu_sub,
            pct: if gpu_avg.is_finite() {
                Some(gpu_avg)
            } else {
                None
            },
            color: theme.accent,
        },
        HeroMeter {
            label: "uma pool",
            value_text: fmt_pct(mem_pct),
            sub_text: format!(
                "{} / {}",
                fmt_bytes(mem_used as f64),
                fmt_bytes(mem_total as f64)
            ),
            pct: if mem_pct.is_finite() {
                Some(mem_pct)
            } else {
                None
            },
            color: mem_color,
        },
        HeroMeter {
            label: "decode",
            value_text: rate_cell(decode),
            sub_text: format!(
                "{serving_n} serving rank{}",
                if serving_n == 1 { "" } else { "s" }
            ),
            pct: None,
            color: theme.warn,
        },
        HeroMeter {
            label: "prefill",
            value_text: rate_cell(prefill),
            sub_text: "5s mean · total".to_string(),
            pct: None,
            color: theme.ok,
        },
        HeroMeter {
            label: "net ↓/↑",
            value_text: fmt_bytes_per_sec(rx),
            sub_text: format!("↑ {}", fmt_bytes_per_sec(tx)),
            pct: None,
            color: theme.accent,
        },
    ];
    render_hero_bar(buf, area, &meters, theme);
}

#[allow(clippy::too_many_arguments)]
fn draw_panels(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    visible: &[&NodeConfig],
    now_unix: u64,
    theme: &Theme,
    hits: &mut Vec<(Rect, Hit)>,
    cols: usize,
) {
    let rows = visible.len().div_ceil(cols);
    if rows == 0 {
        return;
    }
    let row_rects =
        Layout::vertical(std::iter::repeat_n(Constraint::Ratio(1, rows as u32), rows)).split(area);
    let focused = app.focused_node().map(|n| n.name.clone());
    for (index, node) in visible.iter().enumerate() {
        let row = row_rects[index / cols];
        let band = if cols == 1 {
            row
        } else {
            Layout::horizontal(std::iter::repeat_n(Constraint::Ratio(1, cols as u32), cols))
                .split(row)[index % cols]
        };
        hits.push((band, Hit::Node(node.name.clone())));
        draw_node_band(
            buf,
            band,
            app,
            node,
            focused.as_deref() == Some(node.name.as_str()),
            now_unix,
            theme,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_table_with_detail(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    visible: &[&NodeConfig],
    now_unix: u64,
    theme: &Theme,
    hits: &mut Vec<(Rect, Hit)>,
) {
    let table_h = (visible.len() as u16 + 3).min(area.height);
    let spare = area.height.saturating_sub(table_h);
    let focused = app.focused_node().cloned();
    match focused {
        Some(node) if spare >= MIN_BAND + 1 => {
            draw_table(
                buf,
                Rect {
                    x: area.x,
                    y: area.y,
                    width: area.width,
                    height: table_h,
                },
                app,
                visible,
                now_unix,
                theme,
                hits,
            );
            let band = Rect {
                x: area.x,
                y: area.y + table_h,
                width: area.width,
                height: spare,
            };
            hits.push((band, Hit::Node(node.name.clone())));
            draw_node_band(buf, band, app, &node, true, now_unix, theme);
        }
        _ => draw_table(buf, area, app, visible, now_unix, theme, hits),
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_node_band(
    buf: &mut Buffer,
    band: Rect,
    app: &AppState,
    node: &NodeConfig,
    focused: bool,
    now_unix: u64,
    theme: &Theme,
) {
    if band.width == 0 || band.height == 0 {
        return;
    }
    let health = app.health_of(&node.name, now_unix);
    let border_color = match &health {
        Health::Down(_) => theme.bad,
        Health::Stale(_) => theme.warn,
        _ if focused => theme.border_focus,
        _ => theme.border,
    };
    let title_spans = vec![
        Span::raw(" "),
        health_dot(&health, theme),
        Span::styled(
            format!(" {} ", node.name),
            if focused {
                bold(theme.accent)
            } else {
                bold(theme.fg)
            },
        ),
        Span::styled(
            format!("[{}] ", node.cluster_name()),
            Style::new().fg(theme.accent),
        ),
    ];
    let sub = match &health {
        Health::Stale(age) => Some(Line::from(Span::styled(
            format!(" ◐ data {age}s old "),
            bold(theme.warn),
        ))),
        Health::Down(err) => Some(Line::from(Span::styled(
            format!(
                " ✕ down: {} ",
                truncate(err.lines().last().unwrap_or(""), 48)
            ),
            bold(theme.bad),
        ))),
        _ => None,
    };
    let title = truncate_line(Line::from(title_spans), band.width.saturating_sub(2) as usize);
    let block = framed_block(title, sub, focused, theme)
        .border_style(Style::new().fg(border_color));
    let inner = block.inner(band);
    block.render(band, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let Some((sample, derived)) = latest_of(app, &node.name) else {
        let msg = match &health {
            Health::Down(err) => format!("unreachable — {}", err.lines().last().unwrap_or("")),
            _ => format!("connecting to {}…", node.host.as_deref().unwrap_or("local")),
        };
        centered_msg(buf, inner, &msg, theme);
        return;
    };
    let Some(history) = app.cluster_history.node(&node.name) else {
        return;
    };
    let hero_h: u16 = if inner.height >= 10 {
        3
    } else if inner.height >= 4 {
        2
    } else {
        0
    };
    if hero_h > 0 {
        let meters = hero_meters(app, sample, derived, theme);
        render_hero_bar(
            buf,
            Rect {
                x: inner.x,
                y: inner.y,
                width: inner.width,
                height: hero_h,
            },
            &meters,
            theme,
        );
    }
    let chart_area = Rect {
        x: inner.x,
        y: inner.y + hero_h,
        width: inner.width,
        height: inner.height.saturating_sub(hero_h),
    };
    if chart_area.height == 0 || chart_area.width == 0 {
        return;
    }
    let charts: Vec<ChartKind> = if app.node_charts.is_empty() {
        ChartKind::DEFAULTS.to_vec()
    } else {
        app.node_charts.clone()
    };
    let cols = charts.len().max(1) as u32;
    let chart_cols =
        Layout::horizontal(std::iter::repeat_n(Constraint::Ratio(1, cols), cols as usize))
            .split(chart_area);
    for (index, kind) in charts.iter().enumerate() {
        draw_compact_chart(
            buf,
            chart_cols[index],
            app,
            history,
            *kind,
            app.window_secs,
            theme,
        );
    }
}

fn draw_compact_chart(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    history: &NodeHistory,
    kind: ChartKind,
    window_secs: u64,
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let current = history
        .latest()
        .map(|(_, d)| fmt_chart_value(kind, chart_extract(kind)(d)))
        .unwrap_or_else(|| "—".to_string());
    let caption = Line::from(vec![
        Span::styled(
            format!(" {} ", kind.short_label()),
            bold(super::chart_color(kind, theme)),
        ),
        Span::styled(current, Style::new().fg(theme.muted)),
    ]);
    Paragraph::new(truncate_line(caption, area.width as usize))
        .style(Style::new().bg(theme.bg))
        .render(
            Rect {
                x: area.x,
                y: area.y,
                width: area.width,
                height: 1,
            },
            buf,
        );
    if area.height < 2 {
        return;
    }
    let chart_area = Rect {
        x: area.x,
        y: area.y + 1,
        width: area.width,
        height: area.height - 1,
    };
    let serving_only = matches!(
        kind,
        ChartKind::Decode | ChartKind::Prefill | ChartKind::Kv
    );
    if serving_only && !history.latest().map(|(_, d)| d.serving).unwrap_or(false) {
        centered_msg(buf, chart_area, "no serving", theme);
        return;
    }
    render_chart_body(buf, chart_area, app, history, kind, window_secs, theme, false);
}

#[allow(clippy::too_many_arguments)]
fn draw_table(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    visible: &[&NodeConfig],
    now_unix: u64,
    theme: &Theme,
    hits: &mut Vec<(Rect, Hit)>,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let block = framed_block(
        panel_title(theme, "nodes"),
        panel_sub(
            theme,
            format!(
                "{} nodes · gpu · uma · cpu · decode · prefill · health",
                visible.len()
            ),
        ),
        false,
        theme,
    );
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.height < 2 || inner.width < 20 {
        return;
    }
    let width = inner.width as usize;
    let name_w = visible
        .iter()
        .map(|n| n.name.chars().count())
        .max()
        .unwrap_or(4)
        .clamp(4, 18);
    // marker(5) + name_w + 1 + gpu(7+bar) + uma(7+bar) + cpu(6) + decode(10) + prefill(10) + health(10)
    let fixed = 5 + name_w + 1 + 7 + 7 + 6 + 10 + 10 + 10;
    let bar_w = width.saturating_sub(fixed) / 2;
    let bar_w = bar_w.clamp(0, 8);

    // Build a header that aligns with the meter bar columns.
    let mut header_line = String::new();
    header_line.push_str("     ");
    header_line.push_str(&pad(&format!("{:<name_w$}", "node"), name_w + 1));
    header_line.push_str(&format!(
        "{:>4} {}  {:>4} {}  {:>4}  {:>9} {:>9} ",
        "gpu",
        " ".repeat(bar_w),
        "uma",
        " ".repeat(bar_w),
        "cpu",
        "decode",
        "prefill"
    ));
    header_line.push_str(&format!("{:<10}", "health"));

    let mut lines: Vec<Line<'static>> = vec![truncate_line(
        Line::from(Span::styled(header_line, dim(theme))),
        width,
    )];

    let rows_avail = inner.height.saturating_sub(1) as usize;
    let focused = app.focused_node().map(|n| n.name.clone());
    let focused_idx = focused
        .as_deref()
        .and_then(|name| visible.iter().position(|n| n.name == name))
        .unwrap_or(0);
    let first = if rows_avail > 0 && focused_idx >= rows_avail {
        focused_idx + 1 - rows_avail
    } else {
        0
    };

    for (ri, node) in visible
        .iter()
        .enumerate()
        .skip(first)
        .take(rows_avail)
    {
        let y = inner.y + 1 + (ri - first) as u16;
        hits.push((
            Rect {
                x: inner.x,
                y,
                width: inner.width,
                height: 1,
            },
            Hit::Node(node.name.clone()),
        ));
        let is_f = focused.as_deref() == Some(node.name.as_str());
        let base = if is_f {
            Style::new().bg(theme.surface)
        } else {
            Style::new()
        };
        let health = app.health_of(&node.name, now_unix);
        let health_color = match health {
            Health::Ok => theme.ok,
            Health::Stale(_) => theme.warn,
            Health::Down(_) => theme.bad,
            Health::Connecting => theme.dim,
        };
        let mut spans: Vec<Span<'static>> = Vec::new();
        spans.push(Span::styled(
            if is_f { " ▸ " } else { "   " },
            base.fg(theme.accent),
        ));
        let mut dot = health_dot(&health, theme);
        dot.style = dot.style.patch(base);
        spans.push(dot);
        spans.push(Span::styled(" ", base));
        spans.push(Span::styled(
            format!("{:<name_w$} ", pad(&node.name, name_w)),
            base.fg(if is_f { theme.accent } else { theme.fg })
                .add_modifier(ratatui::style::Modifier::BOLD),
        ));

        match latest_of(app, &node.name) {
            Some((_, derived)) => {
                let gpu_color = theme.meter_color(
                    derived.gpu_util_pct,
                    app.config.alerts.gpu_warn,
                    97.0,
                );
                spans.push(Span::styled(
                    format!("{:>4} ", pct0(derived.gpu_util_pct)),
                    base.fg(gpu_color)
                        .add_modifier(ratatui::style::Modifier::BOLD),
                ));
                if bar_w > 0 {
                    let mut bar =
                        meter_bar_spans(derived.gpu_util_pct, bar_w, gpu_color, theme);
                    for span in &mut bar {
                        span.style = span.style.patch(base);
                    }
                    spans.extend(bar);
                }
                spans.push(Span::styled("  ", base));
                let mem_color = theme.meter_color(
                    derived.uma_pct,
                    app.config.alerts.uma_warn * 100.0,
                    app.config.alerts.uma_crit * 100.0,
                );
                spans.push(Span::styled(
                    format!("{:>4} ", pct0(derived.uma_pct)),
                    base.fg(mem_color)
                        .add_modifier(ratatui::style::Modifier::BOLD),
                ));
                if bar_w > 0 {
                    let mut bar = meter_bar_spans(derived.uma_pct, bar_w, mem_color, theme);
                    for span in &mut bar {
                        span.style = span.style.patch(base);
                    }
                    spans.extend(bar);
                }
                spans.push(Span::styled("  ", base));
                spans.push(Span::styled(
                    format!("{:>4}  ", pct0(derived.cpu_pct)),
                    base.fg(theme.ok),
                ));
                let (decode, prefill) = if derived.serving {
                    (
                        rate_cell(derived.decode_smooth_5s),
                        rate_cell(derived.prefill_smooth_5s),
                    )
                } else {
                    ("·".to_string(), "·".to_string())
                };
                spans.push(Span::styled(
                    format!("{:>9} ", truncate(&decode, 9)),
                    base.fg(if derived.serving { theme.warn } else { theme.dim }),
                ));
                spans.push(Span::styled(
                    format!("{:>9} ", truncate(&prefill, 9)),
                    base.fg(if derived.serving { theme.ok } else { theme.dim }),
                ));
            }
            None => {
                let blanks = format!(
                    "{:>4} {}  {:>4} {}  {:>4}  {:>9} {:>9} ",
                    "—",
                    " ".repeat(bar_w),
                    "—",
                    " ".repeat(bar_w),
                    "—",
                    "—",
                    "—"
                );
                spans.push(Span::styled(blanks, base.fg(theme.dim)));
            }
        }
        spans.push(Span::styled(
            format!("{:<10}", truncate(&health_text(&health), 10)),
            base.fg(health_color),
        ));

        let mut line = truncate_line(Line::from(spans), width);
        let used = line.width();
        if is_f && used < width {
            line.spans.push(Span::styled(" ".repeat(width - used), base));
        }
        lines.push(line);
    }
    Paragraph::new(lines)
        .style(Style::new().bg(theme.bg))
        .render(inner, buf);
}

fn pct0(v: f64) -> String {
    if v.is_finite() {
        format!("{:.0}%", v.clamp(0.0, 100.0))
    } else {
        "—".to_string()
    }
}

fn draw_compare(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    visible: &[&NodeConfig],
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let kinds: [ChartKind; 6] = [
        ChartKind::Gpu,
        ChartKind::Memory,
        ChartKind::Cpu,
        ChartKind::Decode,
        ChartKind::Prefill,
        ChartKind::Net,
    ];
    let cols: usize = if area.width >= 140 {
        3
    } else if area.width >= 90 {
        2
    } else {
        1
    };
    let rows = kinds.len().div_ceil(cols);
    let row_rects =
        Layout::vertical(std::iter::repeat_n(Constraint::Ratio(1, rows as u32), rows)).split(area);
    for (index, kind) in kinds.iter().enumerate() {
        let row = index / cols;
        let col = index % cols;
        let cell = Layout::horizontal(std::iter::repeat_n(Constraint::Ratio(1, cols as u32), cols))
            .split(row_rects[row])[col];
        draw_compare_chart(buf, cell, app, visible, *kind, theme);
    }
}

fn draw_compare_chart(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    visible: &[&NodeConfig],
    kind: ChartKind,
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let extract = chart_extract(kind);
    let window = app.window_secs;
    let mut owned: Vec<(String, Vec<f64>, Color)> = Vec::new();
    let mut peak = 0.0f64;
    for (index, node) in visible.iter().enumerate() {
        let color = theme.series[index % theme.series.len()];
        let values = app
            .cluster_history
            .node(&node.name)
            .map(|h| h.window_series(window, extract))
            .unwrap_or_default();
        for v in &values {
            if v.is_finite() && *v > peak {
                peak = *v;
            }
        }
        owned.push((node.name.clone(), values, color));
    }
    let series: Vec<(&str, &[f64], Color)> = owned
        .iter()
        .map(|(name, values, color)| (name.as_str(), values.as_slice(), *color))
        .collect();
    let title = Line::from(vec![
        Span::styled(format!(" {} ", kind.label()), bold(theme.fg)),
        Span::styled(format!("peak {} ", fmt_chart_value(kind, peak)), dim(theme)),
    ]);
    let block = framed_block(
        truncate_line(title, area.width.saturating_sub(2) as usize),
        None,
        false,
        theme,
    );
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    if series.is_empty() {
        centered_msg(buf, inner, "no nodes", theme);
        return;
    }
    let mut chart = MultiSeriesChart::new(&series, theme)
        .unit_formatter(chart_formatter(kind))
        .show_legend(inner.height >= 4);
    if chart_is_pct(kind) {
        chart = chart.max_value(Some(100.0));
    }
    chart.render(inner, buf);
}
