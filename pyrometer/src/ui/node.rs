//! Node page: full detail for the focused Apple Silicon host.

use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Widget};

use super::{
    centered_msg, dim, pad, panel_sub, panel_title, render_chart_panel, truncate,
    truncate_line,
};
use crate::app::{AppState, ChartKind, Hit};
use crate::graph::{
    DualBrailleChart, GraphPalette, fmt_bytes, fmt_bytes_per_sec, fmt_pct, fmt_rate_short,
};
use crate::history::{Derived, Health, NodeHistory};
use crate::sample::{GpuProcess, Sample};
use crate::theme::Theme;
use crate::ui::widgets::{HeroMeter, framed_block, meter_bar_spans, render_hero_bar};

pub(crate) fn draw(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    now_unix: u64,
    theme: &Theme,
    _hits: &mut Vec<(Rect, Hit)>,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let Some(node) = app.focused_node() else {
        centered_msg(buf, area, "no nodes in this view", theme);
        return;
    };
    let name = node.name.clone();
    let health = app.health_of(&name, now_unix);
    let history = app.cluster_history.node(&name);
    let Some(history) = history else {
        let msg = match &health {
            Health::Down(err) => format!("{name} unreachable — {}", last_line(err)),
            _ => format!("connecting to {name}…"),
        };
        centered_msg(buf, area, &msg, theme);
        return;
    };
    let Some((sample, derived)) = history.latest() else {
        let msg = match &health {
            Health::Down(err) => format!("{name} unreachable — {}", last_line(err)),
            _ => format!("connecting to {name}…"),
        };
        centered_msg(buf, area, &msg, theme);
        return;
    };

    let show_mid = area.height >= 22;
    let show_bottom = area.height >= 30;
    let mut constraints = vec![Constraint::Length(3), Constraint::Min(8)];
    if show_mid {
        constraints.push(Constraint::Length(11));
    }
    if show_bottom {
        constraints.push(Constraint::Length(8));
    }
    let rows = Layout::vertical(constraints).split(area);

    let meters = hero_meters(app, sample, derived, theme);
    render_hero_bar(buf, rows[0], &meters, theme);

    let charts: Vec<ChartKind> = if app.node_charts.is_empty() {
        ChartKind::DEFAULTS.to_vec()
    } else {
        app.node_charts.clone()
    };
    let chart_count = charts.len().max(1) as u32;
    let chart_cols =
        Layout::horizontal(std::iter::repeat_n(Constraint::Ratio(1, chart_count), chart_count as usize))
            .split(rows[1]);
    for (index, kind) in charts.iter().enumerate() {
        let sub = chart_sub(*kind, sample, derived);
        render_chart_panel(
            buf,
            chart_cols[index],
            app,
            history,
            *kind,
            app.window_secs,
            theme,
            sub,
        );
    }

    if show_mid {
        let mid = Layout::horizontal([
            Constraint::Percentage(34),
            Constraint::Percentage(40),
            Constraint::Percentage(26),
        ])
        .split(rows[2]);
        draw_cores_memory(buf, mid[0], sample, derived, app, theme);
        draw_network(buf, mid[1], app, history, theme);
        draw_ifaces(buf, mid[2], sample, derived, theme);
    }
    if show_bottom {
        let bottom =
            Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)])
                .split(rows[3]);
        draw_disk(buf, bottom[0], app, history, theme);
        draw_processes(buf, bottom[1], sample, theme);
    }
}

fn last_line(err: &str) -> &str {
    err.lines().last().filter(|l| !l.is_empty()).unwrap_or(err)
}

/// Hero meters shared by the node page and the cluster panel bands.
pub(crate) fn hero_meters(
    app: &AppState,
    sample: &Sample,
    derived: &Derived,
    theme: &Theme,
) -> Vec<HeroMeter<'static>> {
    let alerts = &app.config.alerts;
    let gpu = sample.gpus.first();

    let gpu_util = derived.gpu_util_pct;
    let gpu_cores = gpu.map(|g| g.core_count).unwrap_or(0);
    let gpu_color = theme.meter_color(gpu_util, alerts.gpu_warn, 97.0);
    let gpu_sub = if gpu_cores > 0 {
        format!("{gpu_cores} cores")
    } else {
        "no gpu".to_string()
    };

    let uma_pct = derived.uma_pct;
    let mem_color = theme.meter_color(uma_pct, alerts.uma_warn * 100.0, alerts.uma_crit * 100.0);
    let mem_sub = format!(
        "{} / {}",
        fmt_bytes(derived.uma_used_bytes as f64),
        fmt_bytes(derived.uma_total_bytes as f64)
    );

    let logical = if sample.cpu.logical_cpus > 0 {
        sample.cpu.logical_cpus
    } else {
        sample.cpu.per_core_pct.len() as u32
    };
    let cpu_sub = if logical > 0 {
        format!("load {:.2} · {logical}c", sample.cpu.load_avg.0)
    } else {
        format!("load {:.2}", sample.cpu.load_avg.0)
    };

    let (thermal_value, thermal_color, thermal_sub, thermal_pct) = match gpu {
        Some(g) => {
            let throttled =
                g.throttled || g.thermal_state.eq_ignore_ascii_case("throttled");
            let value = if throttled {
                "throttled".to_string()
            } else if g.thermal_state.is_empty() {
                "nominal".to_string()
            } else {
                g.thermal_state.clone()
            };
            let pct = g.cpu_speed_limit_pct.map(|p| p.min(100) as f64);
            let sub = match g.cpu_speed_limit_pct {
                Some(p) => format!("limit {p}%"),
                None => "limit —".to_string(),
            };
            if throttled {
                (value, theme.bad, sub, pct)
            } else {
                (value, theme.ok, sub, pct)
            }
        }
        None => ("—".to_string(), theme.dim, "no gpu".to_string(), None),
    };

    let net_rx = fmt_bytes_per_sec(derived.net_rx_bps);
    let net_tx = fmt_bytes_per_sec(derived.net_tx_bps);
    let (decode_value, decode_sub, decode_color) = if derived.serving {
        (
            format!("{}/s", fmt_rate_short(derived.decode_smooth_5s)),
            format!("prefill {}/s", fmt_rate_short(derived.prefill_smooth_5s)),
            theme.warn,
        )
    } else {
        ("—".to_string(), "no serving metrics".to_string(), theme.dim)
    };

    vec![
        HeroMeter {
            label: "gpu",
            value_text: fmt_pct(gpu_util),
            sub_text: gpu_sub,
            pct: Some(gpu_util),
            color: gpu_color,
        },
        HeroMeter {
            label: "memory",
            value_text: fmt_pct(uma_pct),
            sub_text: mem_sub,
            pct: Some(uma_pct),
            color: mem_color,
        },
        HeroMeter {
            label: "cpu",
            value_text: fmt_pct(derived.cpu_pct),
            sub_text: cpu_sub,
            pct: Some(derived.cpu_pct),
            color: theme.ok,
        },
        HeroMeter {
            label: "thermal",
            value_text: thermal_value,
            sub_text: thermal_sub,
            pct: thermal_pct,
            color: thermal_color,
        },
        HeroMeter {
            label: "net ↓/↑",
            value_text: net_rx,
            sub_text: format!("↑ {net_tx}"),
            pct: None,
            color: theme.accent,
        },
        HeroMeter {
            label: "decode",
            value_text: decode_value,
            sub_text: decode_sub,
            pct: None,
            color: decode_color,
        },
    ]
}

fn chart_sub(kind: ChartKind, sample: &Sample, derived: &Derived) -> Option<String> {
    match kind {
        ChartKind::Cpu => Some(format!(
            "load {:.2}/{:.2}/{:.2} · {} cores",
            sample.cpu.load_avg.0,
            sample.cpu.load_avg.1,
            sample.cpu.load_avg.2,
            if sample.cpu.logical_cpus > 0 {
                sample.cpu.logical_cpus
            } else {
                sample.cpu.per_core_pct.len() as u32
            }
        )),
        ChartKind::Memory => Some(format!(
            "used {} of {} · cached {}",
            fmt_bytes(sample.memory.used_bytes as f64),
            fmt_bytes(sample.memory.total_bytes as f64),
            fmt_bytes(sample.memory.cached_bytes as f64)
        )),
        ChartKind::Gpu => sample
            .gpus
            .first()
            .map(|g| format!("{} · {} cores", g.name, g.core_count)),
        ChartKind::Decode => {
            if derived.serving {
                Some(format!(
                    "30s avg {}/s",
                    fmt_rate_short(derived.decode_avg_30s)
                ))
            } else {
                None
            }
        }
        ChartKind::Prefill => {
            if derived.serving {
                Some(format!(
                    "30s avg {}/s",
                    fmt_rate_short(derived.prefill_avg_30s)
                ))
            } else {
                None
            }
        }
        ChartKind::Kv => {
            if derived.serving && derived.kv_pages_total > 0 {
                Some(format!(
                    "{}/{} pages · {}",
                    derived.kv_pages_used,
                    derived.kv_pages_total,
                    fmt_bytes(derived.kv_used_bytes as f64)
                ))
            } else {
                None
            }
        }
        ChartKind::Net => Some(format!(
            "↓ {} · ↑ {}",
            fmt_bytes_per_sec(derived.net_rx_bps),
            fmt_bytes_per_sec(derived.net_tx_bps)
        )),
        ChartKind::Disk => Some(format!(
            "read {} · write {}",
            fmt_bytes_per_sec(derived.disk_read_bps),
            fmt_bytes_per_sec(derived.disk_write_bps)
        )),
    }
}

fn draw_cores_memory(
    buf: &mut Buffer,
    area: Rect,
    sample: &Sample,
    derived: &Derived,
    app: &AppState,
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let block = framed_block(
        panel_title(theme, "cores & memory"),
        panel_sub(
            theme,
            format!(
                "P {} · E {} · load {:.2}/{:.2}/{:.2}",
                sample.cpu.perf_cores,
                sample.cpu.eff_cores,
                sample.cpu.load_avg.0,
                sample.cpu.load_avg.1,
                sample.cpu.load_avg.2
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
    let height = inner.height as usize;
    let mem = &sample.memory;

    let swap_warn_bytes = app.config.alerts.swap_warn_gib * 1024.0 * 1024.0 * 1024.0;
    let swap_color = if mem.swap_used_bytes as f64 > swap_warn_bytes {
        theme.warn
    } else {
        theme.fg
    };
    let mem_rows: Vec<Line<'static>> = vec![
        mem_kv_line(theme, "wired", fmt_bytes(mem.wired_bytes as f64), width, theme.accent),
        mem_kv_line(theme, "active", fmt_bytes(mem.active_bytes as f64), width, theme.ok),
        mem_kv_line(
            theme,
            "compressed",
            fmt_bytes(mem.compressed_bytes as f64),
            width,
            theme.warn,
        ),
        mem_kv_line(theme, "cached", fmt_bytes(mem.cached_bytes as f64), width, theme.muted),
        mem_kv_line(
            theme,
            "swap",
            format!(
                "{} / {}",
                fmt_bytes(mem.swap_used_bytes as f64),
                fmt_bytes(mem.swap_total_bytes as f64)
            ),
            width,
            swap_color,
        ),
    ];

    let core_budget = height.saturating_sub(mem_rows.len());
    let mut lines: Vec<Line<'static>> = Vec::new();
    if core_budget > 0 {
        let mut core_lines = core_lines(sample, derived, theme, width);
        core_lines.truncate(core_budget);
        lines.extend(core_lines);
    }
    lines.extend(mem_rows);
    lines.truncate(height);
    Paragraph::new(lines)
        .style(Style::new().bg(theme.bg))
        .render(inner, buf);
}

fn mem_kv_line(
    theme: &Theme,
    label: &str,
    value: String,
    width: usize,
    color: Color,
) -> Line<'static> {
    let label_w = 11usize;
    let value_w = width.saturating_sub(label_w + 1).max(1);
    let line = Line::from(vec![
        Span::styled(format!(" {:<label_w$}", label), dim(theme)),
        Span::styled(
            format!("{:>value_w$}", truncate(&value, value_w)),
            super::bold(color),
        ),
    ]);
    truncate_line(line, width)
}

fn core_lines(sample: &Sample, derived: &Derived, theme: &Theme, width: usize) -> Vec<Line<'static>> {
    let cpu = &sample.cpu;
    let total = cpu.per_core_pct.len();
    if total == 0 {
        let logical = if cpu.logical_cpus > 0 {
            cpu.logical_cpus
        } else {
            cpu.logical_cpus.max(cpu.perf_cores + cpu.eff_cores)
        };
        let summary = format!(
            " P{} · E{} · {} logical · load {:.2}",
            cpu.perf_cores, cpu.eff_cores, logical, cpu.load_avg.0
        );
        let mut lines = vec![truncate_line(
            Line::from(Span::styled(summary, dim(theme))),
            width,
        )];
        let bar_w = width.saturating_sub(16).clamp(0, 24);
        let mut spans = vec![Span::styled(format!(" {:<7}", "all"), dim(theme))];
        if bar_w >= 3 {
            spans.extend(meter_bar_spans(derived.cpu_pct, bar_w, theme.ok, theme));
        }
        spans.push(Span::styled(
            format!("{:>5}", fmt_pct(derived.cpu_pct)),
            super::bold(theme.ok),
        ));
        lines.push(truncate_line(Line::from(spans), width));
        return lines;
    }
    let perf = (cpu.perf_cores as usize).min(total);
    let label_w = 3usize;
    // Choose enough rows so each column keeps room for a small meter bar.
    let max_cols = (width / 12).max(1);
    let rows = total.div_ceil(max_cols).clamp(1, total);
    let ncols = total.div_ceil(rows);
    let col_w = (width / ncols.max(1)).max(1);
    let bar_w = col_w.saturating_sub(label_w + 6).clamp(0, 8);
    let mut lines: Vec<Line<'static>> = Vec::new();
    for row in 0..rows {
        let mut spans: Vec<Span<'static>> = Vec::new();
        for col in 0..ncols {
            let index = col * rows + row;
            let Some(&pct) = cpu.per_core_pct.get(index) else {
                break;
            };
            let label = if index < perf {
                format!("P{index}")
            } else {
                format!("E{}", index - perf)
            };
            let color = theme.meter_color(pct, 75.0, 92.0);
            spans.push(Span::styled(format!(" {:<label_w$}", label), dim(theme)));
            if bar_w >= 3 {
                spans.extend(meter_bar_spans(pct, bar_w, color, theme));
            }
            spans.push(Span::styled(
                format!("{:>4}", format!("{:.0}%", pct.clamp(0.0, 100.0))),
                Style::new().fg(color),
            ));
            let used = 1 + label_w + if bar_w >= 3 { bar_w } else { 0 } + 4;
            if col + 1 < ncols && col_w > used {
                spans.push(Span::raw(" ".repeat(col_w - used)));
            }
        }
        if !spans.is_empty() {
            lines.push(truncate_line(Line::from(spans), width));
        }
    }
    lines
}

fn draw_network(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    history: &NodeHistory,
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let (rx, tx) = history
        .latest()
        .map(|(_, d)| (d.net_rx_bps, d.net_tx_bps))
        .unwrap_or((0.0, 0.0));
    let title = Line::from(vec![
        Span::styled(" network ", super::bold(theme.fg)),
        Span::styled(
            format!(
                "↓ {} · ↑ {} ",
                fmt_bytes_per_sec(rx),
                fmt_bytes_per_sec(tx)
            ),
            dim(theme),
        ),
    ]);
    let block = framed_block(
        truncate_line(title, area.width.saturating_sub(2) as usize),
        panel_sub(theme, "rx fill · tx line"),
        false,
        theme,
    );
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let primary = history.window_series(app.window_secs, |d| d.net_rx_bps);
    let secondary = history.window_series(app.window_secs, |d| d.net_tx_bps);
    let palette = if app.gradient_fill {
        GraphPalette::Prefill
    } else {
        GraphPalette::Solid(theme.accent)
    };
    DualBrailleChart::new(&primary, &secondary, palette, theme.warn, theme)
        .unit_formatter(fmt_bytes_per_sec)
        .render(inner, buf);
}

fn draw_ifaces(
    buf: &mut Buffer,
    area: Rect,
    sample: &Sample,
    derived: &Derived,
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let block = framed_block(
        panel_title(theme, "interfaces"),
        panel_sub(theme, "↓ rx · ↑ tx"),
        false,
        theme,
    );
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let width = inner.width as usize;
    let height = inner.height as usize;
    let name_w = derived
        .net_ifaces
        .iter()
        .map(|(name, _, _)| name.chars().count())
        .max()
        .unwrap_or(4)
        .clamp(4, 12);
    let show_boot = height >= 2;
    let list_budget = if show_boot { height - 1 } else { height };
    let mut lines: Vec<Line<'static>> = Vec::new();
    for (name, rx, tx) in derived.net_ifaces.iter().take(list_budget) {
        let idle = *rx + *tx < 1.0;
        let row = Line::from(vec![
            Span::styled(
                format!(" {} ", pad(name, name_w)),
                if idle {
                    dim(theme)
                } else {
                    Style::new().fg(theme.fg)
                },
            ),
            Span::styled(
                format!("↓{:<11}", fmt_bytes_per_sec(*rx)),
                Style::new().fg(if idle { theme.dim } else { theme.accent }),
            ),
            Span::styled(
                format!("↑{}", fmt_bytes_per_sec(*tx)),
                Style::new().fg(if idle { theme.dim } else { theme.warn }),
            ),
        ]);
        lines.push(truncate_line(row, width));
    }
    if derived.net_ifaces.is_empty() {
        lines.push(truncate_line(
            Line::from(Span::styled(" measuring…", dim(theme))),
            width,
        ));
    }
    if show_boot {
        while lines.len() + 1 < height {
            lines.push(Line::from(""));
        }
        let total_rx: u64 = sample
            .net
            .iter()
            .filter(|iface| iface.name != "lo" && iface.name != "lo0")
            .map(|iface| iface.rx_bytes)
            .sum();
        let total_tx: u64 = sample
            .net
            .iter()
            .filter(|iface| iface.name != "lo" && iface.name != "lo0")
            .map(|iface| iface.tx_bytes)
            .sum();
        lines.push(truncate_line(
            Line::from(Span::styled(
                format!(
                    " since boot ↓{} ↑{}",
                    fmt_bytes(total_rx as f64),
                    fmt_bytes(total_tx as f64)
                ),
                dim(theme),
            )),
            width,
        ));
    }
    lines.truncate(height);
    Paragraph::new(lines)
        .style(Style::new().bg(theme.bg))
        .render(inner, buf);
}

fn draw_disk(
    buf: &mut Buffer,
    area: Rect,
    app: &AppState,
    history: &NodeHistory,
    theme: &Theme,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let (read, write) = history
        .latest()
        .map(|(_, d)| (d.disk_read_bps, d.disk_write_bps))
        .unwrap_or((0.0, 0.0));
    let title = Line::from(vec![
        Span::styled(" disk ", super::bold(theme.fg)),
        Span::styled(
            format!(
                "read {} · write {} ",
                fmt_bytes_per_sec(read),
                fmt_bytes_per_sec(write)
            ),
            dim(theme),
        ),
    ]);
    let block = framed_block(
        truncate_line(title, area.width.saturating_sub(2) as usize),
        panel_sub(theme, "read fill · write line"),
        false,
        theme,
    );
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let primary = history.window_series(app.window_secs, |d| d.disk_read_bps);
    let secondary = history.window_series(app.window_secs, |d| d.disk_write_bps);
    let palette = if app.gradient_fill {
        GraphPalette::Decode
    } else {
        GraphPalette::Solid(theme.warn)
    };
    DualBrailleChart::new(&primary, &secondary, palette, theme.accent, theme)
        .unit_formatter(fmt_bytes_per_sec)
        .render(inner, buf);
}

fn draw_processes(buf: &mut Buffer, area: Rect, sample: &Sample, theme: &Theme) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let mut procs: Vec<&GpuProcess> = sample.processes.iter().collect();
    procs.sort_by(|a, b| {
        b.rss_bytes
            .cmp(&a.rss_bytes)
            .then_with(|| b.cpu_pct.total_cmp(&a.cpu_pct))
    });
    let block = framed_block(
        panel_title(theme, "processes"),
        panel_sub(theme, format!("{} · top by RSS", procs.len())),
        false,
        theme,
    );
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }
    let width = inner.width as usize;
    let height = inner.height as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    if procs.is_empty() {
        lines.push(truncate_line(
            Line::from(Span::styled(" none", dim(theme))),
            width,
        ));
    }
    for process in procs.iter().take(height) {
        let base = process.name.rsplit('/').next().unwrap_or(&process.name);
        let lower = base.to_ascii_lowercase();
        let name_style = if lower.contains("superalloy") {
            super::bold(theme.accent)
        } else if lower.contains("temper") {
            super::bold(theme.warn)
        } else {
            Style::new().fg(theme.fg)
        };
        let row = Line::from(vec![
            Span::styled(format!(" {:>7} ", process.pid), dim(theme)),
            Span::styled(
                format!("{:>8} ", fmt_bytes(process.rss_bytes as f64)),
                super::bold(theme.warn),
            ),
            Span::styled(
                format!("{:>5.1}% ", process.cpu_pct),
                Style::new().fg(theme.muted),
            ),
            Span::styled(truncate(base, 24), name_style),
        ]);
        lines.push(truncate_line(row, width));
    }
    Paragraph::new(lines)
        .style(Style::new().bg(theme.bg))
        .render(inner, buf);
}
