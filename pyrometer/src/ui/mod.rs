//! Terminal UI rendering for `superalloy top`.
//!
//! Three pages share one frame: a tab/header bar, an optional node strip,
//! the page body, and a keybinding footer. Modal overlays (help, node picker,
//! chart picker) render on top of the whole frame.

mod cluster;
mod node;
mod serve;
pub mod widgets;

pub use widgets::Page;

use ratatui::buffer::Buffer;
use ratatui::layout::{Alignment, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Widget};

use crate::app::{AppState, ChartKind, Hit, Overlay, MAX_CHARTS};
use crate::graph::{
    BrailleAreaChart, DualBrailleChart, GraphPalette, fmt_bytes_per_sec, fmt_pct, fmt_rate_short,
};
use crate::history::{Derived, Health, NodeHistory};
use crate::sample::Sample;
use crate::theme::Theme;
use widgets::{
    HeaderState, NodePill, PickerItem, framed_block, header_tab_x_offset, render_footer,
    render_header, render_help_overlay, render_node_strip, render_picker_overlay,
};

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

pub(crate) fn bold(color: Color) -> Style {
    Style::new().fg(color).add_modifier(Modifier::BOLD)
}

pub(crate) fn dim(theme: &Theme) -> Style {
    Style::new().fg(theme.dim)
}

pub(crate) fn truncate(s: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

pub(crate) fn pad(s: &str, width: usize) -> String {
    let text = truncate(s, width);
    let used = text.chars().count();
    format!("{text}{}", " ".repeat(width.saturating_sub(used)))
}

pub(crate) fn truncate_line(line: Line<'static>, width: usize) -> Line<'static> {
    if line.width() <= width {
        return line;
    }
    if width == 0 {
        return Line::from("");
    }
    let style = line.style;
    let mut budget = width - 1;
    let mut out: Vec<Span<'static>> = Vec::with_capacity(line.spans.len());
    for span in line.spans {
        let span_w = span.content.chars().count();
        if span_w >= budget {
            let mut text: String = span.content.chars().take(budget).collect();
            text.push('…');
            out.push(Span::styled(text, span.style));
            break;
        }
        budget -= span_w;
        out.push(span);
    }
    Line::from(out).style(style)
}

pub(crate) fn panel_title(theme: &Theme, text: &str) -> Line<'static> {
    Line::from(Span::styled(format!(" {text} "), bold(theme.fg)))
}

pub(crate) fn panel_sub(theme: &Theme, text: impl Into<String>) -> Option<Line<'static>> {
    Some(Line::from(Span::styled(
        format!(" {} ", text.into()),
        dim(theme),
    )))
}

/// Compact tokens-per-second cell (`1.2k/s`, `0/s`, `—`).
pub(crate) fn rate_cell(v: f64) -> String {
    if v.is_finite() {
        format!("{}/s", fmt_rate_short(v.max(0.0)))
    } else {
        "—".to_string()
    }
}

// ---------------------------------------------------------------------------
// Key/value columns
// ---------------------------------------------------------------------------

pub(crate) struct Kv {
    pub k: String,
    pub v: String,
    pub gloss: String,
    pub style: Option<Style>,
    pub gloss_style: Option<Style>,
}

impl Kv {
    pub(crate) fn colored(
        k: &str,
        v: impl Into<String>,
        gloss: impl Into<String>,
        color: Color,
    ) -> Self {
        Self {
            k: k.to_string(),
            v: v.into(),
            gloss: gloss.into(),
            style: Some(Style::new().fg(color)),
            gloss_style: None,
        }
    }

    pub(crate) fn gloss_colored(mut self, color: Color) -> Self {
        self.gloss_style = Some(bold(color));
        self
    }
}

pub(crate) fn kv_lines(theme: &Theme, entries: Vec<Kv>, width: usize) -> Vec<Line<'static>> {
    let key_w = entries
        .iter()
        .map(|e| e.k.chars().count())
        .max()
        .unwrap_or(0)
        .max(6);
    let val_w = entries
        .iter()
        .map(|e| e.v.chars().count())
        .max()
        .unwrap_or(1);
    entries
        .into_iter()
        .map(|e| {
            let value_style = e
                .style
                .unwrap_or_else(|| Style::new().fg(theme.fg))
                .add_modifier(Modifier::BOLD);
            let gloss_style = e.gloss_style.unwrap_or_else(|| dim(theme));
            truncate_line(
                Line::from(vec![
                    Span::styled(format!(" {:<key_w$}  ", e.k), Style::new().fg(theme.fg)),
                    Span::styled(format!("{:<val_w$}  ", e.v), value_style),
                    Span::styled(e.gloss, gloss_style),
                ]),
                width,
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Health + node lookups
// ---------------------------------------------------------------------------

pub(crate) fn health_dot(health: &Health, theme: &Theme) -> Span<'static> {
    match health {
        Health::Ok => Span::styled("●", bold(theme.ok)),
        Health::Stale(_) => Span::styled("◐", bold(theme.warn)),
        Health::Down(_) => Span::styled("✕", bold(theme.bad)),
        Health::Connecting => Span::styled("○", Style::new().fg(theme.dim)),
    }
}

pub(crate) fn health_text(health: &Health) -> String {
    match health {
        Health::Connecting => "connecting".to_string(),
        Health::Ok => "ok".to_string(),
        Health::Stale(age) => format!("{age}s old"),
        Health::Down(_) => "down".to_string(),
    }
}

pub(crate) fn latest_of<'a>(app: &'a AppState, name: &str) -> Option<(&'a Sample, &'a Derived)> {
    app.cluster_history.node(name).and_then(|h| h.latest())
}

// ---------------------------------------------------------------------------
// Chart helpers
// ---------------------------------------------------------------------------

pub(crate) fn chart_extract(kind: ChartKind) -> fn(&Derived) -> f64 {
    match kind {
        ChartKind::Cpu => |d| d.cpu_pct,
        ChartKind::Memory => |d| d.uma_pct,
        ChartKind::Gpu => |d| d.gpu_util_pct,
        ChartKind::Decode => |d| d.decode_smooth_5s,
        ChartKind::Prefill => |d| d.prefill_smooth_5s,
        ChartKind::Kv => |d| d.kv_pct.unwrap_or(f64::NAN),
        ChartKind::Net => |d| d.net_rx_bps,
        ChartKind::Disk => |d| d.disk_read_bps,
    }
}

pub(crate) fn chart_overlay_extract(kind: ChartKind) -> Option<fn(&Derived) -> f64> {
    match kind {
        ChartKind::Net => Some(|d| d.net_tx_bps),
        ChartKind::Disk => Some(|d| d.disk_write_bps),
        _ => None,
    }
}

pub(crate) fn chart_is_pct(kind: ChartKind) -> bool {
    matches!(
        kind,
        ChartKind::Cpu | ChartKind::Memory | ChartKind::Gpu | ChartKind::Kv
    )
}

pub(crate) fn chart_formatter(kind: ChartKind) -> fn(f64) -> String {
    match kind {
        ChartKind::Cpu | ChartKind::Memory | ChartKind::Gpu | ChartKind::Kv => fmt_pct,
        ChartKind::Net | ChartKind::Disk => fmt_bytes_per_sec,
        ChartKind::Decode | ChartKind::Prefill => fmt_rate_short,
    }
}

pub(crate) fn chart_palette(kind: ChartKind, theme: &Theme) -> GraphPalette {
    match kind {
        ChartKind::Cpu | ChartKind::Gpu => GraphPalette::Heat,
        ChartKind::Memory => GraphPalette::Pair(theme.grad_low, theme.grad_high),
        ChartKind::Decode => GraphPalette::Decode,
        ChartKind::Prefill => GraphPalette::Prefill,
        ChartKind::Kv => GraphPalette::Pair(theme.grad_prefill_low, theme.grad_prefill_high),
        ChartKind::Net => GraphPalette::Prefill,
        ChartKind::Disk => GraphPalette::Decode,
    }
}

pub(crate) fn chart_color(kind: ChartKind, theme: &Theme) -> Color {
    match kind {
        ChartKind::Cpu | ChartKind::Prefill => theme.ok,
        ChartKind::Memory | ChartKind::Decode | ChartKind::Disk => theme.warn,
        ChartKind::Gpu | ChartKind::Kv | ChartKind::Net => theme.accent,
    }
}

pub(crate) fn chart_overlay_color(kind: ChartKind, theme: &Theme) -> Color {
    match kind {
        ChartKind::Net | ChartKind::Disk => theme.warn,
        _ => theme.accent,
    }
}

pub(crate) fn fmt_chart_value(kind: ChartKind, v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    match kind {
        ChartKind::Cpu | ChartKind::Memory | ChartKind::Gpu | ChartKind::Kv => fmt_pct(v),
        ChartKind::Decode | ChartKind::Prefill => format!("{}/s", fmt_rate_short(v.max(0.0))),
        ChartKind::Net | ChartKind::Disk => fmt_bytes_per_sec(v),
    }
}

/// Draw one chart kind into `area` with no surrounding frame.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_chart_body(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    history: &NodeHistory,
    kind: ChartKind,
    window_secs: u64,
    theme: &Theme,
    show_grid: bool,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let values = history.window_series(window_secs, chart_extract(kind));
    let formatter = chart_formatter(kind);
    if let Some(secondary_extract) = chart_overlay_extract(kind) {
        let secondary = history.window_series(window_secs, secondary_extract);
        let palette = if app.gradient_fill {
            chart_palette(kind, theme)
        } else {
            GraphPalette::Solid(chart_color(kind, theme))
        };
        let mut chart = DualBrailleChart::new(
            &values,
            &secondary,
            palette,
            chart_overlay_color(kind, theme),
            theme,
        )
        .unit_formatter(formatter)
        .show_grid(show_grid);
        if chart_is_pct(kind) {
            chart = chart.max_value(Some(100.0));
        }
        chart.render(area, buf);
        return;
    }
    let mut chart = BrailleAreaChart::new(&values, chart_palette(kind, theme), theme)
        .gradient_fill(app.gradient_fill)
        .unit_formatter(formatter)
        .show_grid(show_grid);
    if chart_is_pct(kind) {
        chart = chart.max_value(Some(100.0));
    }
    chart.render(area, buf);
}

/// Draw one framed chart panel for the node page primary row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_chart_panel(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    history: &NodeHistory,
    kind: ChartKind,
    window_secs: u64,
    theme: &Theme,
    sub: Option<String>,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let current = history
        .latest()
        .map(|(_, d)| fmt_chart_value(kind, chart_extract(kind)(d)))
        .unwrap_or_else(|| "—".to_string());
    let title = Line::from(vec![
        Span::styled(format!(" {} ", kind.label()), bold(theme.fg)),
        Span::styled(current, bold(chart_color(kind, theme))),
    ]);
    let title = truncate_line(title, area.width.saturating_sub(2) as usize);
    let bottom = sub.map(|s| {
        Line::from(Span::styled(format!(" {s} "), dim(theme)))
    });
    let block = framed_block(title, bottom, false, theme);
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let serving_only = matches!(
        kind,
        ChartKind::Decode | ChartKind::Prefill | ChartKind::Kv
    );
    if serving_only && !history.latest().map(|(_, d)| d.serving).unwrap_or(false) {
        centered_msg(buf, inner, "no serving metrics", theme);
        return;
    }
    render_chart_body(buf, inner, app, history, kind, window_secs, theme, true);
}

// ---------------------------------------------------------------------------
// Shared page bits
// ---------------------------------------------------------------------------

pub(crate) fn centered_msg(buf: &mut Buffer, area: Rect, msg: &str, theme: &Theme) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let row = Rect {
        x: area.x,
        y: area.y + area.height / 2,
        width: area.width,
        height: 1,
    };
    let line = truncate_line(
        Line::from(Span::styled(msg.to_string(), dim(theme))),
        area.width as usize,
    );
    Paragraph::new(line)
        .alignment(Alignment::Center)
        .style(Style::new().bg(theme.bg))
        .render(row, buf);
}

// ---------------------------------------------------------------------------
// Top-level draw
// ---------------------------------------------------------------------------

/// Render the whole dashboard frame into `buf`.
pub fn draw(buf: &mut Buffer, area: Rect, app: &mut AppState, now_unix: u64) {
    let theme = app.theme();
    buf.set_style(area, Style::new().bg(theme.bg).fg(theme.fg));
    app.hits.clear();
    if area.width < 30 || area.height < 8 {
        centered_msg(buf, area, "terminal too small", &theme);
        return;
    }

    let banner = app.banner_text().map(str::to_string);
    let header_h: u16 = if banner.is_some() { 2 } else { 1 };

    let mut hits: Vec<(Rect, Hit)> = Vec::new();
    let footer_y = area.bottom() - 1;
    let mut body_y = area.y + header_h;

    {
        let vis = app.visible_nodes();
        let focused_idx = app.focused_visible_index().unwrap_or(0);
        let up_count = vis
            .iter()
            .filter(|n| {
                matches!(
                    app.health_of(&n.name, now_unix),
                    Health::Ok | Health::Stale(_)
                )
            })
            .count();
        let header_state = HeaderState {
            page: app.page,
            cluster_filter: app.cluster_filter.as_deref(),
            up_count,
            total_count: vis.len(),
            interval_secs: app.interval,
            window_label: app.window_label(),
            theme_name: app.theme_name,
            paused: app.paused,
            status_banner: banner.as_deref(),
        };
        let header_area = Rect {
            x: area.x,
            y: area.y,
            width: area.width,
            height: header_h.min(area.height),
        };
        render_header(buf, header_area, &header_state, &theme);

        // Header tab hit regions mirror render_header's left-aligned spans.
        let mut x = area.x + header_tab_x_offset();
        for page in Page::all() {
            let text = format!(" {} {} ", page.index() + 1, page.label().to_lowercase());
            let width = text.chars().count() as u16;
            hits.push((
                Rect {
                    x,
                    y: area.y,
                    width,
                    height: 1,
                },
                Hit::Page(page),
            ));
            x = x.saturating_add(width);
        }

        if matches!(app.page, Page::Node | Page::Serve)
            && !vis.is_empty()
            && body_y < footer_y
        {
            let pills: Vec<NodePill<'_>> = vis
                .iter()
                .enumerate()
                .map(|(i, node)| {
                    let health = app.health_of(&node.name, now_unix);
                    NodePill {
                        name: node.name.as_str(),
                        color: theme.series[i % theme.series.len()],
                        focused: i == focused_idx,
                        live: matches!(health, Health::Ok),
                        stale: matches!(health, Health::Stale(_)),
                        down: matches!(health, Health::Down(_)),
                    }
                })
                .collect();
            let strip = Rect {
                x: area.x,
                y: body_y,
                width: area.width,
                height: 1,
            };
            render_node_strip(buf, strip, &pills, &theme);
            body_y += 1;
        }

        let body = Rect {
            x: area.x,
            y: body_y,
            width: area.width,
            height: footer_y.saturating_sub(body_y),
        };
        if vis.is_empty() {
            let msg = if app.config.nodes.is_empty() {
                "no nodes configured"
            } else {
                "every node in this view is hidden — press n to pick nodes, g to change cluster"
            };
            centered_msg(buf, body, msg, &theme);
        } else {
            match app.page {
                Page::Cluster => cluster::draw(buf, body, app, now_unix, &theme, &mut hits),
                Page::Node => node::draw(buf, body, app, now_unix, &theme, &mut hits),
                Page::Serve => serve::draw(buf, body, app, now_unix, &theme, &mut hits),
            }
        }
    }

    let footer = Rect {
        x: area.x,
        y: footer_y,
        width: area.width,
        height: 1,
    };
    let bindings: &[(&str, &str)] = match app.page {
        Page::Cluster => &[
            ("↑↓", "node"),
            ("enter", "open"),
            ("v", "view"),
            ("g", "cluster"),
            ("n", "nodes"),
            ("m", "charts"),
            ("w", "window"),
            ("space", "pause"),
            ("?", "help"),
            ("q", "quit"),
        ],
        Page::Node => &[
            ("tab", "node"),
            ("m", "charts"),
            ("e/r", "add/rm"),
            ("w", "window"),
            ("3", "serve"),
            ("esc", "back"),
            ("?", "help"),
            ("q", "quit"),
        ],
        Page::Serve => &[
            ("tab", "group"),
            ("w", "window"),
            ("2", "node"),
            ("g", "cluster"),
            ("esc", "back"),
            ("?", "help"),
            ("q", "quit"),
        ],
    };
    render_footer(buf, footer, bindings, &theme);

    match app.overlay {
        Overlay::None => {}
        Overlay::Help => render_help_overlay(buf, area, &theme),
        Overlay::NodePicker => draw_node_picker(buf, area, app, now_unix, &theme),
        Overlay::ChartPicker => draw_chart_picker(buf, area, app, &theme),
    }

    app.hits.extend(hits);
}

fn draw_node_picker(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    now_unix: u64,
    theme: &Theme,
) {
    let total = app.config.nodes.len();
    if total == 0 {
        render_picker_overlay(buf, area, "nodes", &[], "esc close", theme);
        return;
    }
    let max_rows = area.height.saturating_sub(4).max(1) as usize;
    let cursor = app.picker_cursor.min(total - 1);
    let first = if total > max_rows {
        cursor.saturating_sub(max_rows / 2).min(total - max_rows)
    } else {
        0
    };
    let end = (first + max_rows).min(total);
    let mut labels: Vec<String> = Vec::new();
    let mut details: Vec<String> = Vec::new();
    for node in app.config.nodes.iter().skip(first).take(end - first) {
        labels.push(node.name.clone());
        let health = app.health_of(&node.name, now_unix);
        let location = if node.is_local() {
            "local".to_string()
        } else {
            node.host.clone().unwrap_or_else(|| "remote".to_string())
        };
        details.push(format!(
            "{} · {} · {}",
            node.cluster_name(),
            health_text(&health),
            location
        ));
    }
    let items: Vec<PickerItem<'_>> = labels
        .iter()
        .enumerate()
        .map(|(offset, label)| {
            let index = first + offset;
            PickerItem {
                label: label.as_str(),
                detail: details[offset].as_str(),
                selected: index == cursor,
                checked: !app.hidden_nodes.contains(&app.config.nodes[index].name),
            }
        })
        .collect();
    let hint = if total > max_rows {
        format!(
            "{}–{} of {} · space show/hide · a all · enter focus · esc close",
            first + 1,
            end,
            total
        )
    } else {
        "space show/hide · a all · enter focus · esc close".to_string()
    };
    render_picker_overlay(buf, area, "nodes", &items, &hint, theme);
}

fn draw_chart_picker(buf: &mut Buffer, area: Rect, app: &AppState, theme: &Theme) {
    let choices = ChartKind::ALL;
    let cursor = app.picker_cursor.min(choices.len() - 1);
    let labels: Vec<&'static str> = choices.iter().map(|k| k.label()).collect();
    let details: Vec<&'static str> = choices.iter().map(|k| k.gloss()).collect();
    let items: Vec<PickerItem<'_>> = choices
        .iter()
        .enumerate()
        .map(|(index, kind)| PickerItem {
            label: labels[index],
            detail: details[index],
            selected: index == cursor,
            checked: app.node_charts.contains(kind),
        })
        .collect();
    let title = format!(
        "charts · node page · {}/{} shown",
        app.node_charts.len(),
        MAX_CHARTS
    );
    render_picker_overlay(
        buf,
        area,
        &title,
        &items,
        "space toggle · c reset · enter done",
        theme,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::ClusterView;
    use crate::config::{NodeConfig, TopConfig};
    use crate::history::ClusterHistory;
    use crate::sample::{
        CpuSample, DiskCounters, GpuProcess, GpuSample, NetIface, ServeSample, UmaMemory,
    };
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn test_node(name: &str, cluster: Option<&str>, host: Option<&str>) -> NodeConfig {
        NodeConfig {
            name: name.to_string(),
            host: host.map(str::to_string),
            user: None,
            port: None,
            identity: None,
            cluster: cluster.map(str::to_string),
            metrics_url: Some("http://127.0.0.1:8080".to_string()),
        }
    }

    fn test_config(nodes: Vec<NodeConfig>) -> TopConfig {
        TopConfig {
            interval: 1.0,
            theme: None,
            alerts: Default::default(),
            nodes,
        }
    }

    fn sample_at(unix: u64, mono_ms: u64, tick: u64) -> Sample {
        let gib = 1024u64 * 1024 * 1024;
        let mut serve = ServeSample {
            stack: "superalloy".to_string(),
            model: Some("demo-model".to_string()),
            active_requests: 2,
            queued_requests: 1,
            completed_requests_total: 4 + tick,
            failed_requests_total: 0,
            preemptions_total: tick / 10,
            prefill_tokens_total: tick * 400,
            decode_tokens_total: tick * 120,
            kv_pages_used: 40,
            kv_pages_total: 100,
            kv_used_bytes: 4 * gib,
            kv_occupancy_pct: Some(40.0),
            prefix_hits_total: tick * 30,
            prefix_misses_total: tick * 10,
            prefix_reused_tokens_total: tick * 100,
            temper_restores_total: tick / 2,
            temper_spills_total: tick / 4,
            speculative_steps_total: tick * 5,
            speculative_drafted_total: tick * 8,
            speculative_accepted_total: tick * 6,
            pipelined_frames_total: 0,
            residency_allocated_bytes: 12 * gib,
            poisoned: false,
            ttft_buckets: vec![
                (0.1, tick * 2),
                (0.5, tick * 8),
                (1.0, tick * 10),
                (f64::INFINITY, tick * 10),
            ],
            tpot_buckets: vec![
                (0.01, tick * 5),
                (0.05, tick * 9),
                (f64::INFINITY, tick * 10),
            ],
            ..ServeSample::default()
        };
        if tick == 0 {
            serve.completed_requests_total = 0;
            serve.prefill_tokens_total = 0;
            serve.decode_tokens_total = 0;
            serve.prefix_hits_total = 0;
            serve.prefix_misses_total = 0;
            serve.prefix_reused_tokens_total = 0;
            serve.temper_restores_total = 0;
            serve.temper_spills_total = 0;
            serve.speculative_steps_total = 0;
            serve.speculative_drafted_total = 0;
            serve.speculative_accepted_total = 0;
            serve.ttft_buckets = vec![
                (0.1, 0),
                (0.5, 0),
                (1.0, 0),
                (f64::INFINITY, 0),
            ];
            serve.tpot_buckets = vec![(0.01, 0), (0.05, 0), (f64::INFINITY, 0)];
        }
        let mut s = Sample {
            timestamp_unix: unix,
            monotonic_ms: mono_ms,
            chip_name: "Apple M5 Pro".to_string(),
            hardware_model: "Mac15,10".to_string(),
            cpu: CpuSample {
                aggregate_pct: 37.5,
                load_avg: (2.5, 2.0, 1.8),
                perf_cores: 8,
                eff_cores: 4,
                logical_cpus: 12,
                per_core_pct: vec![
                    81.0, 62.0, 45.0, 30.0, 12.0, 5.0, 0.0, 90.0, 20.0, 10.0, 5.0, 0.0,
                ],
                user_ticks: 100 * tick,
                sys_ticks: 20 * tick,
                idle_ticks: 500 * tick,
                nice_ticks: tick,
            },
            memory: UmaMemory {
                total_bytes: 64 * gib,
                used_bytes: 32 * gib + tick * 1024 * 1024,
                active_bytes: 20 * gib,
                wired_bytes: 12 * gib,
                compressed_bytes: 2 * gib,
                cached_bytes: 8 * gib,
                swap_used_bytes: 512 * 1024 * 1024,
                swap_total_bytes: 2 * gib,
            },
            gpus: vec![GpuSample {
                index: 0,
                name: "Apple M5 Pro GPU".to_string(),
                core_count: 20,
                util_pct: 62.0,
                renderer_pct: 60.0,
                tiler_pct: 40.0,
                in_use_bytes: 16 * gib,
                alloc_bytes: 18 * gib,
                total_uma_bytes: 64 * gib,
                thermal_state: "nominal".to_string(),
                throttled: false,
                cpu_speed_limit_pct: Some(100),
            }],
            net: vec![
                NetIface {
                    name: "en0".to_string(),
                    rx_bytes: tick * 1_000_000,
                    tx_bytes: tick * 2_000_000,
                },
                NetIface {
                    name: "lo0".to_string(),
                    rx_bytes: 0,
                    tx_bytes: 0,
                },
            ],
            disk: DiskCounters {
                read_bytes: tick * 3_000_000,
                write_bytes: tick * 1_500_000,
            },
            processes: vec![
                GpuProcess {
                    pid: 4021,
                    name: "/opt/superalloy/bin/superalloy".to_string(),
                    rss_bytes: 12 * gib,
                    cpu_pct: 45.0,
                },
                GpuProcess {
                    pid: 4100,
                    name: "temper-mgr".to_string(),
                    rss_bytes: 1 * gib,
                    cpu_pct: 3.0,
                },
                GpuProcess {
                    pid: 101,
                    name: "WindowServer".to_string(),
                    rss_bytes: 512 * 1024 * 1024,
                    cpu_pct: 8.5,
                },
            ],
            serve: Some(serve),
        };
        if tick == 0 {
            // keep fields valid for the first sample
            s.timestamp_unix = unix;
        }
        s
    }

    fn test_app(nodes: Vec<NodeConfig>) -> AppState {
        let cfg = test_config(nodes);
        let mut app = AppState::new(cfg, None);
        for node in app.config.nodes.clone() {
            if node.name == "lab-01" {
                continue;
            }
            app.cluster_history
                .push_sample(node.name.clone(), sample_at(100, 0, 0));
            app.cluster_history
                .push_sample(node.name.clone(), sample_at(101, 1000, 1));
        }
        app
    }

    fn draw_app(app: &mut AppState, width: u16, height: u16, now: u64) -> String {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).expect("terminal");
        terminal
            .draw(|frame| {
                let area = frame.area();
                let buf = frame.buffer_mut();
                draw(buf, area, app, now);
            })
            .expect("draw");
        let buf = terminal.backend().buffer().clone();
        let mut out = String::new();
        for y in 0..height {
            for x in 0..width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    fn rich_app() -> AppState {
        let nodes = vec![
            test_node("local", Some("local"), None),
            test_node("studio-r0", Some("studio"), Some("10.0.0.2")),
            test_node("lab-01", Some("lab"), Some("10.0.0.3")),
        ];
        test_app(nodes)
    }

    #[test]
    fn serve_page_renders_all_sections() {
        let mut app = rich_app();
        app.page = Page::Serve;
        let text = draw_app(&mut app, 140, 44, 101);
        assert!(text.contains("superalloy pyro"), "{text}");
        assert!(text.contains("3 serve"));
        assert!(text.contains("groups"));
        assert!(text.contains("demo-model"));
        assert!(text.contains("prefill"));
        assert!(text.contains("decode"));
        assert!(text.contains("5s mean · group"));
        assert!(text.contains("30s avg"));
        assert!(text.contains("latency"));
        assert!(text.contains("TTFT p50"));
        assert!(text.contains("TTFT p95"));
        assert!(text.contains("TPOT p50"));
        assert!(text.contains("TPOT p95"));
        assert!(text.contains("spec & cache"));
        assert!(text.contains("accept"));
        assert!(text.contains("gpu KV"));
        assert!(text.contains("prefix hit"));
        assert!(text.contains("requests"));
        assert!(text.contains("ranks"));
        assert!(text.contains("accelerators"));
        assert!(text.contains("UMA memory"));
        assert!(text.contains("held by"));
        assert!(text.contains("local r0"));
        // Single-Mac group (`world_size <= 1`) keeps the Lattice strip hidden.
        assert!(!text.contains("lattice"), "{text}");
        // Braille charts painted.
        assert!(text.chars().any(|c| ('\u{2800}'..='\u{28ff}').contains(&c)));
    }

    #[test]
    fn serve_page_shows_lattice_rdma_strip_when_world_size_gt_one() {
        let nodes = vec![
            test_node("studio-r0", Some("tp2"), Some("10.0.0.1")),
            test_node("studio-r1", Some("tp2"), Some("10.0.0.2")),
        ];
        let mut app = AppState::new(test_config(nodes), None);
        let mut s0a = sample_at(100, 0, 1);
        let mut s0b = sample_at(101, 1000, 2);
        for (s, ops, bytes, secs) in [
            (&mut s0a, 100u64, 50_000_000u64, 0.015),
            (&mut s0b, 300u64, 300_000_000u64, 0.045),
        ] {
            let sv = s.serve.as_mut().unwrap();
            sv.lattice_world_size = 2;
            sv.lattice_rank = 0;
            sv.lattice_rails_active = 3;
            sv.lattice_qps_active = 6;
            sv.lattice_pinned_metal_regions = 4;
            sv.lattice_collectives_total = ops;
            sv.lattice_collective_bytes_total = bytes;
            sv.lattice_collective_seconds_total = secs;
            sv.lattice_collective_max_seconds = 0.000380;
        }
        app.cluster_history.push_sample("studio-r0", s0a);
        app.cluster_history.push_sample("studio-r0", s0b);
        app.cluster_history
            .push_sample("studio-r1", sample_at(101, 1000, 1));
        app.page = Page::Serve;

        let text = draw_app(&mut app, 140, 44, 101);
        assert!(text.contains("lattice"), "{text}");
        assert!(text.contains("TP2"), "{text}");
        assert!(text.contains("3 rails · 6 QPs"), "{text}");
        assert!(text.contains("2.00 Gb/s"), "{text}");
        assert!(text.contains("150 µs/op"), "{text}");
        assert!(text.contains("max 380 µs"), "{text}");
        assert!(text.contains("4 Metal MRs"), "{text}");
    }

    #[test]
    fn serve_page_handles_missing_metrics_and_poisoned_rank() {
        let nodes = vec![test_node("quiet", Some("quiet"), Some("10.0.0.9"))];
        let mut app = AppState::new(test_config(nodes), None);
        // No samples at all: still renders without panicking.
        app.page = Page::Serve;
        let text = draw_app(&mut app, 120, 36, 101);
        assert!(text.contains("waiting for serving metrics"));
        assert!(text.contains("quiet"));

        // Down error + standalone process alive.
        app.cluster_history.push_error("quiet", "ssh timeout");
        let mut down_sample = sample_at(101, 1000, 1);
        down_sample.serve = None;
        down_sample.processes = vec![GpuProcess {
            pid: 42,
            name: "/opt/bin/superalloy".to_string(),
            rss_bytes: 4096,
            cpu_pct: 1.0,
        }];
        let mut healthy = test_app(vec![test_node("quiet", Some("quiet"), None)]);
        healthy.cluster_history = ClusterHistory::new();
        healthy
            .cluster_history
            .push_sample("quiet", down_sample.clone());
        healthy.cluster_history.push_error("quiet", "boom");
        let text = draw_app(&mut healthy, 120, 36, 101);
        assert!(text.contains("down"), "{text}");

        // Poisoned serving rank surfaces warning text.
        let mut poisoned = test_app(vec![test_node("p0", Some("alpha"), None)]);
        let mut s0 = sample_at(100, 0, 0);
        let mut s1 = sample_at(101, 1000, 1);
        if let Some(serve) = s1.serve.as_mut() {
            serve.poisoned = true;
        }
        if let Some(serve) = s0.serve.as_mut() {
            serve.poisoned = false;
        }
        poisoned.cluster_history = ClusterHistory::new();
        poisoned.cluster_history.push_sample("p0", s0);
        poisoned.cluster_history.push_sample("p0", s1);
        poisoned.page = Page::Serve;
        let text = draw_app(&mut poisoned, 130, 40, 101);
        assert!(text.contains("poisoned"), "{text}");
    }

    #[test]
    fn node_page_renders_hero_charts_cores_net_disk_procs() {
        let mut app = rich_app();
        app.page = Page::Node;
        let text = draw_app(&mut app, 140, 44, 101);
        assert!(text.contains("gpu"), "{text}");
        assert!(text.contains("memory"));
        assert!(text.contains("cpu"));
        assert!(text.contains("thermal"));
        assert!(text.contains("nominal"));
        assert!(text.contains("net ↓/↑"));
        assert!(text.contains("decode"));
        assert!(text.contains("CPU aggregate"));
        assert!(text.contains("UMA unified pool"));
        assert!(text.contains("GPU compute"));
        assert!(text.contains("cores & memory"));
        assert!(text.contains("wired"));
        assert!(text.contains("active"));
        assert!(text.contains("compressed"));
        assert!(text.contains("cached"));
        assert!(text.contains("swap"));
        assert!(text.contains("network"));
        assert!(text.contains("interfaces"));
        assert!(text.contains("en0"));
        assert!(text.contains("disk"));
        assert!(text.contains("processes"));
        assert!(text.contains("superalloy"));
        assert!(text.contains("temper-mgr"));
        assert!(text.chars().any(|c| ('\u{2800}'..='\u{28ff}').contains(&c)));
    }

    #[test]
    fn node_page_optional_charts_render() {
        let mut app = rich_app();
        app.page = Page::Node;
        app.node_charts = vec![ChartKind::Decode, ChartKind::Prefill, ChartKind::Net];
        let text = draw_app(&mut app, 140, 44, 101);
        assert!(text.contains("decode"), "{text}");
        assert!(text.contains("prefill"));
        assert!(text.contains("network"));

        app.node_charts = vec![ChartKind::Kv, ChartKind::Disk, ChartKind::Cpu];
        let text = draw_app(&mut app, 140, 44, 101);
        assert!(text.contains("KV cache"));
        assert!(text.contains("disk"));
    }

    #[test]
    fn node_page_without_serving_or_history_is_safe() {
        let nodes = vec![test_node("bare", None, Some("10.0.0.4"))];
        let mut app = AppState::new(test_config(nodes), None);
        app.page = Page::Node;
        let text = draw_app(&mut app, 120, 36, 101);
        assert!(text.contains("connecting to bare"), "{text}");

        let mut sample = sample_at(101, 1000, 1);
        sample.serve = None;
        sample.gpus.clear();
        sample.processes.clear();
        app.cluster_history.push_sample("bare", sample);
        let text = draw_app(&mut app, 120, 36, 101);
        assert!(text.contains("bare"));
        assert!(text.contains("no serving metrics"));

        app.node_charts = vec![ChartKind::Decode, ChartKind::Prefill, ChartKind::Kv];
        let text = draw_app(&mut app, 120, 36, 101);
        assert!(text.contains("no serving metrics"));
    }

    #[test]
    fn cluster_panels_table_compare_render() {
        let mut app = rich_app();
        app.page = Page::Cluster;
        app.cluster_view = ClusterView::Panels;
        let text = draw_app(&mut app, 180, 48, 101);
        assert!(text.contains("cluster"), "{text}");
        assert!(text.contains("nodes"));
        assert!(text.contains("gpu avg"));
        assert!(text.contains("uma pool"));
        assert!(text.contains("decode"));
        assert!(text.contains("prefill"));
        assert!(text.contains("[local]") || text.contains("local"));
        assert!(text.contains("studio-r0"));
        assert!(text.contains("lab-01"));
        assert!(text.chars().any(|c| ('\u{2800}'..='\u{28ff}').contains(&c)));

        app.cluster_view = ClusterView::Table;
        let text = draw_app(&mut app, 140, 44, 101);
        assert!(text.contains("nodes"), "{text}");
        assert!(text.contains("gpu"));
        assert!(text.contains("uma"));
        assert!(text.contains("health"));
        assert!(text.contains("superalloy"));
        assert!(text.contains("studio-r0"));

        app.cluster_view = ClusterView::Compare;
        let text = draw_app(&mut app, 140, 44, 101);
        assert!(text.contains("GPU compute"), "{text}");
        assert!(text.contains("UMA unified pool"));
        assert!(text.contains("CPU aggregate"));
        assert!(text.contains("network"));
        // Legend labels for nodes appear inside the overlaid charts.
        assert!(text.contains("local") || text.contains("studio-r0"));
    }

    #[test]
    fn overlays_render_help_and_pickers() {
        let mut app = rich_app();
        app.overlay = Overlay::Help;
        let text = draw_app(&mut app, 120, 40, 101);
        assert!(text.contains("help"), "{text}");
        assert!(text.contains("cycle theme"));
        assert!(text.contains("pause / resume polling"));

        app.overlay = Overlay::NodePicker;
        app.picker_cursor = 1;
        let text = draw_app(&mut app, 120, 40, 101);
        assert!(text.contains("nodes"), "{text}");
        assert!(text.contains("studio-r0"));
        assert!(text.contains("space show/hide"));
        assert!(text.contains("lab-01"));

        app.overlay = Overlay::ChartPicker;
        app.picker_cursor = 0;
        let text = draw_app(&mut app, 120, 40, 101);
        assert!(text.contains("charts · node page"), "{text}");
        assert!(text.contains("CPU aggregate"));
        assert!(text.contains("UMA unified pool"));
        assert!(text.contains("space toggle"));
    }

    #[test]
    fn header_banner_tabs_and_empty_views_are_safe() {
        let mut app = rich_app();
        app.flash("config reloaded — 3 nodes (+1 −0)");
        app.page = Page::Serve;
        let text = draw_app(&mut app, 120, 40, 101);
        assert!(text.contains("config reloaded"));
        // Header page tab hit regions exist.
        assert!(app.hits.iter().any(|(_, hit)| *hit == Hit::Page(Page::Cluster)));
        assert!(app.hits.iter().any(|(_, hit)| *hit == Hit::Page(Page::Node)));
        assert!(app.hits.iter().any(|(_, hit)| *hit == Hit::Page(Page::Serve)));

        // Hidden nodes produce the empty view hint.
        app.hidden_nodes = app.config.nodes.iter().map(|n| n.name.clone()).collect();
        let text = draw_app(&mut app, 120, 40, 101);
        assert!(text.contains("every node in this view is hidden"));

        // Tiny terminals degrade gracefully on every page and cluster view.
        for (w, h) in [(20u16, 5u16), (29, 7), (30, 8), (60, 18)] {
            for page in Page::all() {
                for view in ClusterView::ALL {
                    let mut small = rich_app();
                    small.page = page;
                    small.cluster_view = view;
                    let _ = draw_app(&mut small, w, h, 101);
                }
            }
        }
    }

    #[test]
    fn all_themes_render_without_panic() {
        let mut app = rich_app();
        for name in crate::theme::ThemeName::ALL {
            app.theme_name = name;
            for page in Page::all() {
                app.page = page;
                match page {
                    Page::Cluster => {
                        for view in ClusterView::ALL {
                            app.cluster_view = view;
                            let _ = draw_app(&mut app, 120, 40, 101);
                        }
                    }
                    _ => {
                        let _ = draw_app(&mut app, 120, 40, 101);
                    }
                }
            }
        }
    }
}
