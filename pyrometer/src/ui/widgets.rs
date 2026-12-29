//! Shared Ratatui widgets for the `superalloy pyro` TUI.
//!
//! Provides the top header bar, node status strip, hero meters, compact
//! segmented meter bars, footer key bindings, framed panel blocks, and
//! modal overlays (help and picker) reused across the cluster, node, and
//! serve pages.

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, BorderType, Clear, Paragraph, Widget},
};

use crate::theme::{Theme, ThemeName};

// ---------------------------------------------------------------------------
// Pages
// ---------------------------------------------------------------------------

/// Top-level dashboard pages, switched with `1` / `2` / `3` or tab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Page {
    Cluster,
    Node,
    Serve,
}

impl Page {
    /// Zero-based position of the page in the tab bar.
    pub fn index(self) -> usize {
        match self {
            Page::Cluster => 0,
            Page::Node => 1,
            Page::Serve => 2,
        }
    }

    /// Human-readable page label.
    pub fn label(self) -> &'static str {
        match self {
            Page::Cluster => "Cluster",
            Page::Node => "Node",
            Page::Serve => "Serve",
        }
    }

    /// Every page, in tab order.
    pub fn all() -> [Page; 3] {
        [Page::Cluster, Page::Node, Page::Serve]
    }

    /// Next page, wrapping around.
    pub fn next(self) -> Page {
        match self {
            Page::Cluster => Page::Node,
            Page::Node => Page::Serve,
            Page::Serve => Page::Cluster,
        }
    }

    /// Previous page, wrapping around.
    pub fn prev(self) -> Page {
        match self {
            Page::Cluster => Page::Serve,
            Page::Node => Page::Cluster,
            Page::Serve => Page::Node,
        }
    }
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

/// Format a duration in milliseconds: `292ms`, `1.24s`, or `—`.
pub fn fmt_latency_ms(ms: Option<f64>) -> String {
    match ms {
        Some(v) if v.is_finite() && v >= 0.0 => {
            if v >= 1000.0 {
                format!("{:.2}s", v / 1000.0)
            } else {
                format!("{v:.0}ms")
            }
        }
        _ => "—".to_string(),
    }
}

/// Format a tokens-per-second rate: `415/s`, `2.5k/s`, `0/s`.
pub fn fmt_tok_s(v: f64) -> String {
    if !v.is_finite() || v <= 0.0 {
        return "0/s".to_string();
    }
    if v >= 1_000_000.0 {
        format!("{:.1}M/s", v / 1_000_000.0)
    } else if v >= 1000.0 {
        format!("{:.1}k/s", v / 1000.0)
    } else {
        format!("{v:.0}/s")
    }
}

/// Format an optional percentage: `42%` or `—`.
pub fn fmt_opt_pct(v: Option<f64>) -> String {
    match v {
        Some(v) if v.is_finite() => format!("{v:.0}%"),
        _ => "—".to_string(),
    }
}

// ---------------------------------------------------------------------------
// Small internal helpers
// ---------------------------------------------------------------------------

fn bold(color: Color) -> Style {
    Style::new().fg(color).add_modifier(Modifier::BOLD)
}

fn clamp_area(buf: &Buffer, area: Rect) -> Rect {
    area.intersection(buf.area)
}

fn centered_rect(area: Rect, max_w: u16, max_h: u16) -> Rect {
    let width = area.width.min(max_w);
    let height = area.height.min(max_h);
    Rect {
        x: area.x + (area.width.saturating_sub(width)) / 2,
        y: area.y + (area.height.saturating_sub(height)) / 2,
        width,
        height,
    }
}

// ---------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------

/// Leading brand span rendered at the start of the header.
pub const HEADER_BRAND_PREFIX: &str = " superalloy pyro";

/// X offset from the header's left edge where the first page tab begins.
pub fn header_tab_x_offset() -> u16 {
    HEADER_BRAND_PREFIX.len() as u16
}

/// State rendered by [`render_header`].
pub struct HeaderState<'a> {
    /// Active page tab.
    pub page: Page,
    /// Active cluster filter; `None` means all clusters.
    pub cluster_filter: Option<&'a str>,
    /// Number of nodes currently reporting live samples.
    pub up_count: usize,
    /// Total number of configured nodes.
    pub total_count: usize,
    /// Poll interval in seconds.
    pub interval_secs: f64,
    /// Label for the active time window (e.g. `5m`).
    pub window_label: &'a str,
    /// Active palette name shown on the right.
    pub theme_name: ThemeName,
    /// Whether polling is paused.
    pub paused: bool,
    /// Optional transient status banner rendered on a second row.
    pub status_banner: Option<&'a str>,
}

/// Render the top tab bar and status meta line into `frame_buf`.
pub fn render_header(
    frame_buf: &mut Buffer,
    area: Rect,
    state: &HeaderState<'_>,
    theme: &Theme,
) {
    let area = clamp_area(frame_buf, area);
    if area.width == 0 || area.height == 0 {
        return;
    }

    frame_buf.set_style(area, Style::new().bg(theme.bg));

    let row = Rect {
        height: 1,
        ..area
    };

    // Left side: product name, page tabs, cluster summary.
    let mut left: Vec<Span<'static>> = Vec::new();
    left.push(Span::styled(HEADER_BRAND_PREFIX, bold(theme.accent)));
    for page in Page::all() {
        let text = format!(" {} {} ", page.index() + 1, page.label().to_lowercase());
        let style = if page == state.page {
            Style::new()
                .bg(theme.surface)
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::new().fg(theme.muted)
        };
        left.push(Span::styled(text, style));
    }
    let cluster = state.cluster_filter.unwrap_or("all");
    left.push(Span::styled(
        format!("  cluster {cluster} {}/{} up", state.up_count, state.total_count),
        Style::new().fg(theme.dim),
    ));

    let left_line = Line::from(left);
    let left_w = left_line.width() as u16;
    Paragraph::new(left_line)
        .style(Style::new().bg(theme.bg))
        .render(row, frame_buf);

    // Right side: paused indicator or poll/window/theme meta.
    let right_line = if state.paused {
        Line::from(Span::styled("PAUSED ", bold(theme.warn)))
    } else {
        Line::from(Span::styled(
            format!(
                "poll {:.1}s · window {} · {} ",
                state.interval_secs,
                state.window_label,
                state.theme_name.as_str()
            ),
            Style::new().fg(theme.dim),
        ))
    };
    let right_w = right_line.width() as u16;
    if right_w <= area.width && left_w.saturating_add(right_w) <= area.width {
        let right_rect = Rect {
            x: area.right() - right_w,
            y: area.y,
            width: right_w,
            height: 1,
        };
        Paragraph::new(right_line)
            .style(Style::new().bg(theme.bg))
            .render(right_rect, frame_buf);
    }

    // Optional status banner on the second row.
    if area.height >= 2 {
        if let Some(msg) = state.status_banner {
            let banner_area = Rect {
                x: area.x,
                y: area.y + 1,
                width: area.width,
                height: 1,
            };
            frame_buf.set_style(banner_area, Style::new().bg(theme.surface));
            let line = Line::from(Span::styled(
                format!(" {msg}"),
                Style::new()
                    .bg(theme.surface)
                    .fg(theme.accent)
                    .add_modifier(Modifier::BOLD),
            ));
            Paragraph::new(line)
                .style(Style::new().bg(theme.surface))
                .render(banner_area, frame_buf);
        }
    }
}

// ---------------------------------------------------------------------------
// Node strip
// ---------------------------------------------------------------------------

/// One node's status summary in the compact node strip.
pub struct NodePill<'a> {
    pub name: &'a str,
    pub color: Color,
    pub focused: bool,
    pub live: bool,
    pub stale: bool,
    pub down: bool,
}

/// Render a compact one-line strip of node status dots with the focused node
/// highlighted.
pub fn render_node_strip(
    buf: &mut Buffer,
    area: Rect,
    pills: &[NodePill<'_>],
    theme: &Theme,
) {
    let area = clamp_area(buf, area);
    if area.width == 0 || area.height == 0 || pills.is_empty() {
        return;
    }

    let row = Rect {
        height: 1,
        ..area
    };

    let mut spans: Vec<Span<'static>> = Vec::new();
    for (i, pill) in pills.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled("  ", Style::new().fg(theme.dim)));
        }
        let (glyph, color) = if pill.down {
            ("✕", theme.bad)
        } else if pill.stale {
            ("◐", theme.warn)
        } else if pill.live {
            ("●", pill.color)
        } else {
            ("○", theme.dim)
        };

        if pill.focused {
            spans.push(Span::styled(" ", Style::new().bg(theme.surface)));
            spans.push(Span::styled(
                glyph.to_string(),
                Style::new()
                    .bg(theme.surface)
                    .fg(color)
                    .add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(
                format!(" {} ", pill.name),
                Style::new()
                    .bg(theme.surface)
                    .fg(theme.fg)
                    .add_modifier(Modifier::BOLD),
            ));
        } else {
            spans.push(Span::styled(glyph.to_string(), Style::new().fg(color)));
            spans.push(Span::styled(
                format!(" {}", pill.name),
                Style::new().fg(theme.muted),
            ));
        }
    }

    Paragraph::new(Line::from(spans))
        .style(Style::new().bg(theme.bg))
        .render(row, buf);
}

// ---------------------------------------------------------------------------
// Meters
// ---------------------------------------------------------------------------

/// Crisp segmented bar for tables and per-core grids: `▪` for a partial cell,
/// `■` for filled cells, `·` for empty track.
pub fn meter_bar_spans(pct: f64, width: usize, color: Color, theme: &Theme) -> Vec<Span<'static>> {
    if width == 0 {
        return Vec::new();
    }
    let frac = if pct.is_finite() {
        (pct / 100.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let exact = frac * width as f64;
    let full = exact.floor() as usize;
    let partial = exact - full as f64;

    let mut spans = Vec::with_capacity(width);
    let mut used = 0usize;

    for _ in 0..full.min(width) {
        spans.push(Span::styled("■", Style::new().fg(color)));
        used += 1;
    }
    if used < width && partial >= 0.25 && frac > 0.0 {
        spans.push(Span::styled("▪", Style::new().fg(color)));
        used += 1;
    }
    while used < width {
        spans.push(Span::styled("·", Style::new().fg(theme.border)));
        used += 1;
    }
    spans
}

/// Segmented hero bar using `■` filled and `□` empty cells.
fn hero_bar_spans(pct: f64, width: usize, color: Color, theme: &Theme) -> Vec<Span<'static>> {
    if width == 0 {
        return Vec::new();
    }
    let frac = if pct.is_finite() {
        (pct / 100.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let filled = (frac * width as f64).round() as usize;
    (0..width)
        .map(|i| {
            if i < filled {
                Span::styled("■", Style::new().fg(color))
            } else {
                Span::styled("□", Style::new().fg(theme.border))
            }
        })
        .collect()
}

/// One hero meter cell rendered by [`render_hero_bar`].
pub struct HeroMeter<'a> {
    pub label: &'a str,
    pub value_text: String,
    pub sub_text: String,
    /// Percentage on a `0.0..=100.0` scale; `None` hides the bar.
    pub pct: Option<f64>,
    pub color: Color,
}

/// Render evenly spaced horizontal hero meters, each with a label, value,
/// segmented bar, and subtitle.
pub fn render_hero_bar(
    buf: &mut Buffer,
    area: Rect,
    meters: &[HeroMeter<'_>],
    theme: &Theme,
) {
    let area = clamp_area(buf, area);
    if area.width == 0 || area.height == 0 || meters.is_empty() {
        return;
    }

    const MIN_CELL_W: u16 = 12;
    let fit = ((area.width / MIN_CELL_W).max(1) as usize).min(meters.len());
    let cell_w = (area.width / fit as u16).max(1);

    for (i, meter) in meters.iter().take(fit).enumerate() {
        let x = area.x + i as u16 * cell_w;
        let cw = if i + 1 == fit {
            area.right().saturating_sub(x)
        } else {
            cell_w
        };
        if cw == 0 {
            continue;
        }
        let cell = Rect {
            x,
            y: area.y,
            width: cw,
            height: area.height,
        };
        let inner_w = cw.saturating_sub(1) as usize;

        // Label row.
        let label_line = Line::from(Span::styled(
            format!(" {}", meter.label),
            Style::new().fg(theme.dim),
        ));

        // Value row with optional segmented bar.
        let mut value_spans = vec![Span::styled(
            format!(" {}", meter.value_text),
            bold(meter.color),
        )];
        if let Some(pct) = meter.pct {
            let value_w = meter.value_text.chars().count();
            let bar_w = inner_w
                .saturating_sub(value_w + 2)
                .min(16);
            if bar_w >= 3 {
                value_spans.push(Span::raw(" "));
                value_spans.extend(hero_bar_spans(pct, bar_w, meter.color, theme));
            }
        }
        let value_line = Line::from(value_spans);

        // Subtitle row.
        let sub_line = Line::from(Span::styled(
            format!(" {}", meter.sub_text),
            Style::new().fg(theme.muted),
        ));

        let lines: Vec<Line<'static>> = if area.height >= 3 {
            vec![label_line, value_line, sub_line]
        } else if area.height == 2 {
            vec![label_line, value_line]
        } else {
            vec![value_line]
        };

        Paragraph::new(lines)
            .style(Style::new().bg(theme.bg))
            .render(cell, buf);
    }
}

// ---------------------------------------------------------------------------
// Footer
// ---------------------------------------------------------------------------

/// Render a crisp bottom keybinding bar from `(key, description)` pairs.
pub fn render_footer(
    buf: &mut Buffer,
    area: Rect,
    bindings: &[(&str, &str)],
    theme: &Theme,
) {
    let area = clamp_area(buf, area);
    if area.width == 0 || area.height == 0 {
        return;
    }

    let row = Rect {
        x: area.x,
        y: area.bottom() - 1,
        width: area.width,
        height: 1,
    };
    buf.set_style(row, Style::new().bg(theme.surface));

    let mut spans: Vec<Span<'static>> = vec![Span::styled(" ", Style::new().bg(theme.surface))];
    for (i, (key, desc)) in bindings.iter().enumerate() {
        if i > 0 {
            spans.push(Span::styled(
                "  ",
                Style::new().bg(theme.surface).fg(theme.dim),
            ));
        }
        spans.push(Span::styled(
            (*key).to_string(),
            Style::new()
                .bg(theme.surface)
                .fg(theme.accent)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            format!(" {desc}"),
            Style::new().bg(theme.surface).fg(theme.muted),
        ));
    }

    Paragraph::new(Line::from(spans))
        .style(Style::new().bg(theme.surface))
        .render(row, buf);
}

// ---------------------------------------------------------------------------
// Panel frame
// ---------------------------------------------------------------------------

/// Build a rounded-border panel `Block` matching the dashboard aesthetic.
/// Focused panels use `theme.border_focus`; unfocused ones use `theme.border`.
pub fn framed_block<'a>(
    title: Line<'a>,
    bottom: Option<Line<'a>>,
    focused: bool,
    theme: &Theme,
) -> Block<'a> {
    let border_color = if focused {
        theme.border_focus
    } else {
        theme.border
    };
    let mut block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::new().fg(border_color))
        .style(Style::new().bg(theme.bg))
        .title(title);
    if let Some(bottom) = bottom {
        block = block.title_bottom(bottom);
    }
    block
}

// ---------------------------------------------------------------------------
// Overlays
// ---------------------------------------------------------------------------

/// Render the centered help modal.
pub fn render_help_overlay(buf: &mut Buffer, area: Rect, theme: &Theme) {
    let area = clamp_area(buf, area);
    if area.width == 0 || area.height == 0 {
        return;
    }

    let rect = centered_rect(area, 62, 16);
    Clear.render(rect, buf);

    let title = Line::from(Span::styled(" help ", bold(theme.fg)));
    let block = framed_block(title, None, true, theme);
    let inner = block.inner(rect);
    block.render(rect, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let entries: [(&str, &str); 10] = [
        ("tab / shift-tab", "next / previous page"),
        ("1 / 2 / 3", "cluster / node / serve"),
        ("w", "cycle time window"),
        ("t", "cycle theme"),
        ("G", "toggle gradient fill"),
        ("space", "pause / resume polling"),
        ("n", "node picker"),
        ("m", "chart picker"),
        ("?", "close help"),
        ("q / esc", "quit"),
    ];
    let lines: Vec<Line<'static>> = entries
        .iter()
        .map(|(key, desc)| {
            Line::from(vec![
                Span::styled(format!(" {key:<17}"), bold(theme.accent)),
                Span::styled((*desc).to_string(), Style::new().fg(theme.muted)),
            ])
        })
        .collect();

    Paragraph::new(lines)
        .style(Style::new().bg(theme.bg))
        .render(inner, buf);
}

/// One row in the shared picker modal (used for node and chart pickers).
pub struct PickerItem<'a> {
    pub label: &'a str,
    pub detail: &'a str,
    pub selected: bool,
    pub checked: bool,
}

/// Render a centered picker modal with selectable rows and a footer hint.
pub fn render_picker_overlay(
    buf: &mut Buffer,
    area: Rect,
    title: &str,
    items: &[PickerItem<'_>],
    hint: &str,
    theme: &Theme,
) {
    let area = clamp_area(buf, area);
    if area.width == 0 || area.height == 0 {
        return;
    }

    let desired_h = (items.len() as u16).saturating_add(2).max(3);
    let rect = centered_rect(area, 72, desired_h);
    Clear.render(rect, buf);

    let title_line = Line::from(Span::styled(
        format!(" {title} "),
        bold(theme.fg),
    ));
    let hint_line = if hint.is_empty() {
        None
    } else {
        Some(Line::from(Span::styled(
            format!(" {hint} "),
            Style::new().fg(theme.dim),
        )))
    };
    let block = framed_block(title_line, hint_line, true, theme);
    let inner = block.inner(rect);
    block.render(rect, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let lines: Vec<Line<'static>> = items
        .iter()
        .map(|item| {
            let row_bg = if item.selected {
                theme.surface
            } else {
                theme.bg
            };
            let marker = if item.selected { "▸" } else { " " };
            let check = if item.checked { "✓" } else { "·" };
            let marker_style = if item.selected {
                Style::new()
                    .bg(row_bg)
                    .fg(theme.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::new().bg(row_bg).fg(theme.dim)
            };
            let check_color = if item.checked { theme.ok } else { theme.dim };
            let label_style = if item.selected {
                Style::new()
                    .bg(row_bg)
                    .fg(theme.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::new().bg(row_bg).fg(theme.fg)
            };
            let detail_style = Style::new()
                .bg(row_bg)
                .fg(if item.selected { theme.muted } else { theme.dim });

            Line::from(vec![
                Span::styled(format!(" {marker} "), marker_style),
                Span::styled(format!("{check} "), Style::new().bg(row_bg).fg(check_color)),
                Span::styled(format!("{:<16}", item.label), label_style),
                Span::styled(format!("  {}", item.detail), detail_style),
            ])
        })
        .collect();

    let visible = inner.height as usize;
    Paragraph::new(lines)
        .style(Style::new().bg(theme.bg))
        .render(
            Rect {
                height: inner.height.min(visible as u16),
                ..inner
            },
            buf,
        );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{backend::TestBackend, Terminal};

    fn draw<F: FnOnce(&mut Buffer, Rect)>(width: u16, height: u16, f: F) -> Buffer {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).expect("terminal");
        terminal
            .draw(|frame| {
                let area = frame.area();
                let buf = frame.buffer_mut();
                f(buf, area);
            })
            .expect("draw");
        terminal.backend().buffer().clone()
    }

    fn text_of(buf: &Buffer) -> String {
        let area = buf.area;
        let mut out = String::new();
        for y in area.top()..area.bottom() {
            for x in area.left()..area.right() {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    fn header_state<'a>(page: Page) -> HeaderState<'a> {
        HeaderState {
            page,
            cluster_filter: None,
            up_count: 1,
            total_count: 1,
            interval_secs: 1.0,
            window_label: "5m",
            theme_name: ThemeName::Gruvbox,
            paused: false,
            status_banner: None,
        }
    }

    fn sample_meters() -> Vec<HeroMeter<'static>> {
        vec![
            HeroMeter {
                label: "GPU",
                value_text: "82%".to_string(),
                sub_text: "42°C · 31W".to_string(),
                pct: Some(82.0),
                color: Color::Rgb(250, 189, 47),
            },
            HeroMeter {
                label: "Memory",
                value_text: "31.2GB".to_string(),
                sub_text: "of 64GB".to_string(),
                pct: Some(49.0),
                color: Color::Rgb(131, 165, 152),
            },
            HeroMeter {
                label: "CPU",
                value_text: "18%".to_string(),
                sub_text: "4.2 load".to_string(),
                pct: None,
                color: Color::Rgb(142, 192, 124),
            },
        ]
    }

    #[test]
    fn page_metadata_and_navigation() {
        let all = Page::all();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0], Page::Cluster);
        assert_eq!(all[1], Page::Node);
        assert_eq!(all[2], Page::Serve);
        for (i, page) in all.into_iter().enumerate() {
            assert_eq!(page.index(), i);
            assert_eq!(page.next(), all[(i + 1) % 3]);
            assert_eq!(page.prev(), all[(i + 2) % 3]);
        }
        assert_eq!(Page::Cluster.label(), "Cluster");
        assert_eq!(Page::Node.label(), "Node");
        assert_eq!(Page::Serve.label(), "Serve");
    }

    #[test]
    fn formatting_helpers_match_expected_output() {
        assert_eq!(fmt_latency_ms(None), "—");
        assert_eq!(fmt_latency_ms(Some(f64::NAN)), "—");
        assert_eq!(fmt_latency_ms(Some(-1.0)), "—");
        assert_eq!(fmt_latency_ms(Some(292.0)), "292ms");
        assert_eq!(fmt_latency_ms(Some(1240.0)), "1.24s");

        assert_eq!(fmt_tok_s(0.0), "0/s");
        assert_eq!(fmt_tok_s(-5.0), "0/s");
        assert_eq!(fmt_tok_s(f64::NAN), "0/s");
        assert_eq!(fmt_tok_s(415.0), "415/s");
        assert_eq!(fmt_tok_s(2500.0), "2.5k/s");
        assert_eq!(fmt_tok_s(1_500_000.0), "1.5M/s");

        assert_eq!(fmt_opt_pct(None), "—");
        assert_eq!(fmt_opt_pct(Some(f64::INFINITY)), "—");
        assert_eq!(fmt_opt_pct(Some(42.4)), "42%");
    }

    #[test]
    fn meter_bar_spans_fills_and_tracks() {
        let theme = Theme::for_name(ThemeName::Gruvbox);
        let full = meter_bar_spans(100.0, 5, theme.ok, &theme);
        assert_eq!(full.len(), 5);
        assert!(full.iter().all(|s| s.content == "■"));

        let empty = meter_bar_spans(0.0, 5, theme.ok, &theme);
        assert_eq!(empty.len(), 5);
        assert!(empty.iter().all(|s| s.content == "·"));

        let half = meter_bar_spans(50.0, 4, theme.ok, &theme);
        assert_eq!(half.len(), 4);
        assert_eq!(half[0].content, "■");
        assert_eq!(half[1].content, "■");
        assert_eq!(half[2].content, "·");

        let partial = meter_bar_spans(10.0, 8, theme.ok, &theme);
        assert_eq!(partial.len(), 8);
        assert_eq!(partial[0].content, "▪");

        let nan = meter_bar_spans(f64::NAN, 3, theme.ok, &theme);
        assert_eq!(nan.len(), 3);
        assert!(nan.iter().all(|s| s.content == "·"));

        assert!(meter_bar_spans(50.0, 0, theme.ok, &theme).is_empty());
    }

    #[test]
    fn header_renders_tabs_and_meta() {
        let theme = Theme::for_name(ThemeName::Gruvbox);
        let state = header_state(Page::Node);
        let buf = draw(120, 36, |buf, area| {
            let top = Rect {
                height: 1,
                ..area
            };
            render_header(buf, top, &state, &theme);
        });
        let text = text_of(&buf);
        assert!(text.contains("superalloy pyro"));
        assert!(text.contains("1 cluster"));
        assert!(text.contains("2 node"));
        assert!(text.contains("3 serve"));
        assert!(text.contains("cluster all 1/1 up"));
        assert!(text.contains("poll 1.0s · window 5m · gruvbox"));
    }

    #[test]
    fn header_paused_and_banner_render_in_tiny_area() {
        let theme = Theme::for_name(ThemeName::Nord);
        let state = HeaderState {
            page: Page::Serve,
            cluster_filter: Some("lattice"),
            up_count: 2,
            total_count: 4,
            interval_secs: 2.0,
            window_label: "15m",
            theme_name: ThemeName::Nord,
            paused: true,
            status_banner: Some("connection lost"),
        };
        let tiny = draw(10, 4, |buf, area| {
            render_header(buf, area, &state, &theme);
        });
        let _ = text_of(&tiny);
        let normal = draw(120, 36, |buf, area| {
            render_header(buf, area, &state, &theme);
        });
        let text = text_of(&normal);
        assert!(text.contains("cluster lattice 2/4 up"));
        assert!(text.contains("PAUSED"));
        assert!(text.contains("connection lost"));
    }

    #[test]
    fn node_strip_renders_all_states() {
        let theme = Theme::for_name(ThemeName::Catppuccin);
        let pills = [
            NodePill {
                name: "local",
                color: theme.series[0],
                focused: true,
                live: true,
                stale: false,
                down: false,
            },
            NodePill {
                name: "studio-r0",
                color: theme.series[1],
                focused: false,
                live: true,
                stale: true,
                down: false,
            },
            NodePill {
                name: "studio-r1",
                color: theme.series[2],
                focused: false,
                live: false,
                stale: false,
                down: true,
            },
            NodePill {
                name: "lab-01",
                color: theme.series[3],
                focused: false,
                live: false,
                stale: false,
                down: false,
            },
        ];
        let buf = draw(120, 36, |buf, area| {
            let row = Rect {
                height: 1,
                ..area
            };
            render_node_strip(buf, row, &pills, &theme);
        });
        let text = text_of(&buf);
        assert!(text.contains("● local"));
        assert!(text.contains("◐ studio-r0"));
        assert!(text.contains("✕ studio-r1"));
        assert!(text.contains("○ lab-01"));

        let _tiny = draw(10, 4, |buf, area| {
            render_node_strip(buf, area, &pills, &theme);
        });
    }

    #[test]
    fn hero_bar_renders_values_and_bars() {
        let theme = Theme::for_name(ThemeName::TokyoNight);
        let meters = sample_meters();
        let buf = draw(120, 36, |buf, area| {
            let strip = Rect {
                height: 3,
                ..area
            };
            render_hero_bar(buf, strip, &meters, &theme);
        });
        let text = text_of(&buf);
        assert!(text.contains("GPU"));
        assert!(text.contains("82%"));
        assert!(text.contains("Memory"));
        assert!(text.contains("31.2GB"));
        assert!(text.contains("CPU"));
        assert!(text.contains("■"));
        assert!(text.contains("□"));

        let _tiny = draw(10, 4, |buf, area| {
            render_hero_bar(buf, area, &meters, &theme);
        });
        let _one = draw(10, 1, |buf, area| {
            render_hero_bar(buf, area, &meters, &theme);
        });
    }

    #[test]
    fn footer_renders_bindings() {
        let theme = Theme::for_name(ThemeName::Dracula);
        let bindings: [(&str, &str); 8] = [
            ("tab", "group"),
            ("w", "window"),
            ("1/2/3", "page"),
            ("t", "theme"),
            ("G", "fill"),
            ("space", "pause"),
            ("?", "help"),
            ("q", "quit"),
        ];
        let buf = draw(120, 36, |buf, area| {
            let bottom = Rect {
                y: area.bottom() - 1,
                height: 1,
                ..area
            };
            render_footer(buf, bottom, &bindings, &theme);
        });
        let text = text_of(&buf);
        assert!(text.contains("tab group"));
        assert!(text.contains("w window"));
        assert!(text.contains("1/2/3 page"));
        assert!(text.contains("space pause"));
        assert!(text.contains("q quit"));

        let _tiny = draw(10, 4, |buf, area| {
            render_footer(buf, area, &bindings, &theme);
        });
    }

    #[test]
    fn framed_block_builds_rounded_border() {
        let theme = Theme::for_name(ThemeName::Gruvbox);
        let block = framed_block(
            Line::from(" GPU "),
            Some(Line::from(" bottom ")),
            true,
            &theme,
        );
        let _ = block;
        let unfocused = framed_block(Line::from(" CPU "), None, false, &theme);
        let _ = unfocused;
    }

    #[test]
    fn help_overlay_renders_on_normal_and_tiny_areas() {
        let theme = Theme::for_name(ThemeName::Nord);
        let buf = draw(120, 36, |buf, area| {
            render_help_overlay(buf, area, &theme);
        });
        let text = text_of(&buf);
        assert!(text.contains("help"));
        assert!(text.contains("cycle theme"));
        assert!(text.contains("pause / resume polling"));

        let _tiny = draw(10, 4, |buf, area| {
            render_help_overlay(buf, area, &theme);
        });
        let _zero = draw(1, 1, |buf, area| {
            render_help_overlay(buf, area, &theme);
        });
    }

    #[test]
    fn picker_overlay_renders_items_and_hint() {
        let theme = Theme::for_name(ThemeName::TokyoNight);
        let items = [
            PickerItem {
                label: "GPU",
                detail: "82%",
                selected: true,
                checked: true,
            },
            PickerItem {
                label: "memory",
                detail: "49%",
                selected: false,
                checked: true,
            },
            PickerItem {
                label: "network",
                detail: "1.2MB/s",
                selected: false,
                checked: false,
            },
        ];
        let buf = draw(120, 36, |buf, area| {
            render_picker_overlay(buf, area, "chart picker", &items, "↑↓ move  space toggle  esc close", &theme);
        });
        let text = text_of(&buf);
        assert!(text.contains("chart picker"));
        assert!(text.contains("GPU"));
        assert!(text.contains("memory"));
        assert!(text.contains("network"));
        assert!(text.contains("↑↓ move"));

        let _tiny = draw(10, 4, |buf, area| {
            render_picker_overlay(buf, area, "node picker", &items, "esc close", &theme);
        });
        let _empty = draw(10, 4, |buf, area| {
            render_picker_overlay(buf, area, "node picker", &[], "esc close", &theme);
        });
    }
}
