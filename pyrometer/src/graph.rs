//! High-resolution Unicode braille chart widgets for `superalloy-pyrometer`.
//!
//! Every terminal cell is a 2x4 matrix of braille sub-dots (`U+2800..=U+28FF`),
//! so a 60x10 panel holds a 120x40 dot plot. Widgets paint directly into the
//! ratatui buffer so each cell can carry its own RGB foreground color, which
//! is what makes the vertical gradient fills possible.

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Style},
    widgets::Widget,
};

use crate::theme::Theme;

/// Bit masks for the eight braille sub-dots, indexed by dot column (0..2) and
/// dot row from the top of the cell (0..4).
const DOT_BITS: [[u8; 4]; 2] = [
    [0x01, 0x02, 0x04, 0x40],
    [0x08, 0x10, 0x20, 0x80],
];

const BRAILLE_BASE: u32 = 0x2800;

/// Color source for a graph series.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphPalette {
    /// Three-stop heat ramp from the active theme (`grad_low -> grad_mid -> grad_high`).
    Heat,
    /// Theme prefill gradient (`grad_prefill_low -> grad_prefill_high`).
    Prefill,
    /// Theme decode gradient (`grad_decode_low -> grad_decode_high`).
    Decode,
    /// One flat color for the whole series.
    Solid(Color),
    /// Custom two-stop low -> high gradient.
    Pair((u8, u8, u8), (u8, u8, u8)),
}

impl GraphPalette {
    /// Color for a vertical position `t` in `0.0..=1.0` (0 = baseline, 1 = top).
    fn color_at(&self, theme: &Theme, t: f64) -> Color {
        match *self {
            GraphPalette::Heat => theme.gradient_color(t),
            GraphPalette::Prefill => {
                Theme::gradient_pair(theme.grad_prefill_low, theme.grad_prefill_high, t)
            }
            GraphPalette::Decode => {
                Theme::gradient_pair(theme.grad_decode_low, theme.grad_decode_high, t)
            }
            GraphPalette::Solid(color) => color,
            GraphPalette::Pair(low, high) => Theme::gradient_pair(low, high, t),
        }
    }
}

// ---------------------------------------------------------------------------
// Numeric scale + formatters
// ---------------------------------------------------------------------------

fn nice_mantissa(mantissa: f64) -> f64 {
    if mantissa <= 1.0 + 1e-9 {
        1.0
    } else if mantissa <= 2.0 + 1e-9 {
        2.0
    } else if mantissa <= 2.5 + 1e-9 {
        2.5
    } else if mantissa <= 5.0 + 1e-9 {
        5.0
    } else {
        10.0
    }
}

/// Pick a clean Y-axis ceiling: the smallest value of the form
/// `1, 2, 2.5, or 5` times a power of ten that is `>= max_val`.
///
/// Zero, negative, and non-finite inputs fall back to a floor of `1.0` so
/// flat or empty series still render with a usable scale.
pub fn nice_ceiling(max_val: f64) -> f64 {
    if !max_val.is_finite() || max_val <= 0.0 {
        return 1.0;
    }
    let exp = 10f64.powf(max_val.log10().floor());
    let nice = nice_mantissa(max_val / exp);
    nice * exp
}

/// Largest clean step (`1, 2, 2.5, or 5` times a power of ten) that is `<= raw`.
fn nice_step_floor(raw: f64) -> f64 {
    if !raw.is_finite() || raw <= 0.0 {
        return 1.0;
    }
    let exp = 10f64.powf(raw.log10().floor());
    let mantissa = raw / exp;
    let nice = if mantissa >= 5.0 - 1e-9 {
        5.0
    } else if mantissa >= 2.5 - 1e-9 {
        2.5
    } else if mantissa >= 2.0 - 1e-9 {
        2.0
    } else {
        1.0
    };
    nice * exp
}

/// Horizontal reference levels for a `0..ymax` scale (at least three intervals
/// for any clean ceiling).
fn y_ticks(ymax: f64) -> Vec<f64> {
    if !ymax.is_finite() || ymax <= 0.0 {
        return Vec::new();
    }
    let step = nice_step_floor(ymax / 4.0);
    if !step.is_finite() || step <= 0.0 {
        return Vec::new();
    }
    let mut ticks = Vec::new();
    let mut k = 1u32;
    while k <= 1000 {
        let v = step * k as f64;
        if v > ymax * (1.0 + 1e-9) {
            break;
        }
        let v = if (v - ymax).abs() <= ymax * 1e-9 {
            ymax
        } else {
            v
        };
        ticks.push(v);
        k += 1;
    }
    ticks
}

fn trim_fixed(value: f64, decimals: usize) -> String {
    let mut s = format!("{:.*}", decimals, value);
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

/// Format a percentage: `0%`, `12.5%`, `100%`.
pub fn fmt_pct(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    let v = v.max(0.0);
    let decimals = if v < 10.0 { 2 } else { 1 };
    format!("{}%", trim_fixed(v, decimals))
}

/// Compact rate formatter: `500`, `2.5k`, `1.2M`.
pub fn fmt_rate_short(v: f64) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    let v = v.max(0.0);
    const UNITS: [(f64, &str); 4] = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")];
    for (scale, suffix) in UNITS {
        if v >= scale {
            return format!("{}{}", trim_fixed(v / scale, 1), suffix);
        }
    }
    let decimals = if v < 10.0 { 2 } else { 1 };
    trim_fixed(v, decimals)
}

const BYTE_UNITS: [&str; 7] = ["B", "KB", "MB", "GB", "TB", "PB", "EB"];

fn fmt_bytes_scaled(v: f64, per_sec: bool) -> String {
    if !v.is_finite() {
        return "—".to_string();
    }
    let mut value = v.max(0.0);
    let mut unit = 0usize;
    while value >= 1024.0 && unit + 1 < BYTE_UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    let decimals = if value < 10.0 { 2 } else { 1 };
    let mut out = trim_fixed(value, decimals);
    out.push_str(BYTE_UNITS[unit]);
    if per_sec {
        out.push_str("/s");
    }
    out
}

/// Byte count formatter (binary 1024 units): `512B`, `512MB`, `105.3GB`.
pub fn fmt_bytes(v: f64) -> String {
    fmt_bytes_scaled(v, false)
}

/// Throughput formatter (binary 1024 units): `512B/s`, `19.5KB/s`, `1.06GB/s`.
pub fn fmt_bytes_per_sec(v: f64) -> String {
    fmt_bytes_scaled(v, true)
}

// ---------------------------------------------------------------------------
// Braille canvas
// ---------------------------------------------------------------------------

struct BrailleCanvas {
    cols: usize,
    rows: usize,
    bits: Vec<u8>,
    colors: Vec<Option<Color>>,
}

impl BrailleCanvas {
    fn new(width: u16, height: u16) -> Self {
        let cols = width as usize;
        let rows = height as usize;
        Self {
            cols,
            rows,
            bits: vec![0; cols * rows],
            colors: vec![None; cols * rows],
        }
    }

    fn w_dots(&self) -> usize {
        self.cols * 2
    }

    fn h_dots(&self) -> usize {
        self.rows * 4
    }

    /// Set one sub-dot; `(x, y)` are in dot coordinates with `y = 0` at the bottom.
    fn set_dot(&mut self, x: i64, y: i64, color: Color) {
        if self.cols == 0 || self.rows == 0 || x < 0 || y < 0 {
            return;
        }
        let ux = x as usize;
        let uy = y as usize;
        if ux >= self.w_dots() || uy >= self.h_dots() {
            return;
        }
        let col = ux / 2;
        let row_from_bottom = uy / 4;
        let row = self.rows - 1 - row_from_bottom;
        let local_x = ux % 2;
        let row_in_cell = 3 - (uy % 4);
        let idx = row * self.cols + col;
        self.bits[idx] |= DOT_BITS[local_x][row_in_cell];
        self.colors[idx] = Some(color);
    }

    /// Bresenham line between two dot coordinates, inclusive.
    fn draw_line(&mut self, x0: i64, y0: i64, x1: i64, y1: i64, color: Color) {
        let dx = (x1 - x0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let dy = -(y1 - y0).abs();
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;
        let mut x = x0;
        let mut y = y0;
        loop {
            self.set_dot(x, y, color);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    /// Dotted horizontal guide line every `spacing` dot columns.
    fn draw_dotted_row(&mut self, y: i64, color: Color, spacing: i64) {
        if self.cols == 0 || self.rows == 0 || spacing <= 0 {
            return;
        }
        let w = self.w_dots() as i64;
        let mut x = 0;
        while x < w {
            self.set_dot(x, y, color);
            x += spacing;
        }
    }

    fn flush(&self, buf: &mut Buffer, area: Rect) {
        for row in 0..self.rows {
            for col in 0..self.cols {
                let idx = row * self.cols + col;
                let bits = self.bits[idx];
                if bits == 0 {
                    continue;
                }
                let Some(color) = self.colors[idx] else {
                    continue;
                };
                let x = area.x + col as u16;
                let y = area.y + row as u16;
                if x < buf.area.x || x >= buf.area.right() || y < buf.area.y || y >= buf.area.bottom()
                {
                    continue;
                }
                let ch = char::from_u32(BRAILLE_BASE + bits as u32).unwrap_or(' ');
                if let Some(cell) = buf.cell_mut((x, y)) {
                    cell.set_char(ch);
                    cell.set_fg(color);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Series drawing
// ---------------------------------------------------------------------------

fn valid_value(v: f64) -> Option<f64> {
    if v.is_finite() && v >= 0.0 {
        Some(v)
    } else {
        None
    }
}

/// Linearly interpolate the series at dot column `x` (0..w_dots). Values are
/// spread evenly across the full plot width with the newest sample on the
/// right edge; `NaN`/negative samples act as gaps.
fn sample_series(values: &[f64], x: usize, n: usize, denom: f64) -> Option<f64> {
    if n == 0 {
        return None;
    }
    if n == 1 {
        return valid_value(values[0]);
    }
    let pos = (x as f64 / denom) * (n - 1) as f64;
    let i0 = (pos.floor() as usize).min(n - 1);
    let i1 = (i0 + 1).min(n - 1);
    let frac = pos - i0 as f64;
    let a = valid_value(values[i0])?;
    let b = valid_value(values[i1])?;
    Some(a + (b - a) * frac)
}

fn fill_area(
    canvas: &mut BrailleCanvas,
    values: &[f64],
    ymax: f64,
    palette: GraphPalette,
    theme: &Theme,
) {
    let w_dots = canvas.w_dots();
    let h_dots = canvas.h_dots();
    let rows = canvas.rows;
    if w_dots == 0 || h_dots == 0 || rows == 0 || values.is_empty() {
        return;
    }
    // One color per terminal row: the terminal's true color resolution, so the
    // vertical gradient is smooth without dithering.
    let row_colors: Vec<Color> = (0..rows)
        .map(|row_from_bottom| {
            let t = (row_from_bottom as f64 * 4.0 + 2.0) / (rows as f64 * 4.0);
            palette.color_at(theme, t)
        })
        .collect();
    let n = values.len();
    let denom = w_dots.saturating_sub(1).max(1) as f64;
    for x in 0..w_dots {
        let Some(v) = sample_series(values, x, n, denom) else {
            continue;
        };
        let frac = (v / ymax).clamp(0.0, 1.0);
        let y_top = ((frac * (h_dots - 1) as f64).round() as isize)
            .clamp(0, h_dots as isize - 1);
        for y in 0..=y_top {
            let row_from_bottom = ((y as usize) / 4).min(rows - 1);
            canvas.set_dot(x as i64, y as i64, row_colors[row_from_bottom]);
        }
    }
}

fn draw_series_line(
    canvas: &mut BrailleCanvas,
    values: &[f64],
    ymax: f64,
    palette: GraphPalette,
    theme: &Theme,
) {
    let w_dots = canvas.w_dots();
    let h_dots = canvas.h_dots();
    if w_dots == 0 || h_dots == 0 || values.is_empty() {
        return;
    }
    let n = values.len();
    let denom = w_dots.saturating_sub(1).max(1) as f64;
    let mut prev: Option<(i64, i64)> = None;
    for x in 0..w_dots {
        let Some(v) = sample_series(values, x, n, denom) else {
            prev = None;
            continue;
        };
        let frac = (v / ymax).clamp(0.0, 1.0);
        let y = (frac * (h_dots - 1) as f64).round() as i64;
        let color = palette.color_at(theme, frac);
        let x_i = x as i64;
        match prev {
            Some((px, py)) => canvas.draw_line(px, py, x_i, y, color),
            None => canvas.set_dot(x_i, y, color),
        }
        prev = Some((x_i, y));
    }
}

// ---------------------------------------------------------------------------
// Scale resolution, grid, labels
// ---------------------------------------------------------------------------

fn resolve_max(series: &[&[f64]], max_value: Option<f64>) -> f64 {
    if let Some(m) = max_value {
        if m.is_finite() && m > 0.0 {
            return m;
        }
    }
    let mut observed = 0.0_f64;
    for vals in series {
        for &v in *vals {
            if v.is_finite() && v > observed {
                observed = v;
            }
        }
    }
    nice_ceiling(observed)
}

struct PlotLayout {
    plot: Rect,
    /// `(row from top of widget area, label text)` pairs.
    labels: Vec<(u16, String)>,
}

fn layout_plot(
    area: Rect,
    ymax: f64,
    show_grid: bool,
    formatter: fn(f64) -> String,
) -> PlotLayout {
    let mut labels = Vec::new();
    let mut gutter = 0u16;
    if show_grid && area.height >= 2 && area.width > 0 {
        let ticks = y_ticks(ymax);
        if !ticks.is_empty() {
            let max_w = ticks
                .iter()
                .map(|t| formatter(*t).chars().count())
                .max()
                .unwrap_or(0) as u16;
            let want = max_w + 1;
            // Keep at least six columns for the plot itself.
            if area.width >= want + 6 {
                gutter = want;
                let h_dots = area.height as f64 * 4.0;
                let max_row = area.height.saturating_sub(1) as i64;
                let mut used_rows: Vec<u16> = Vec::new();
                // Walk top-down so the ceiling label always wins a tight row.
                for &tick in ticks.iter().rev() {
                    let y_dot = (tick / ymax * (h_dots - 1.0))
                        .round()
                        .clamp(0.0, h_dots - 1.0);
                    let row_from_bottom = (y_dot / 4.0).floor() as i64;
                    let row_from_top = (max_row - row_from_bottom).clamp(0, max_row) as u16;
                    if used_rows.contains(&row_from_top) {
                        continue;
                    }
                    used_rows.push(row_from_top);
                    labels.push((row_from_top, formatter(tick)));
                }
            }
        }
    }
    let plot = Rect {
        x: area.x + gutter,
        y: area.y,
        width: area.width - gutter,
        height: area.height,
    };
    PlotLayout { plot, labels }
}

fn blend(a: Color, b: Color, t: f64) -> Color {
    let t = if t.is_nan() {
        0.0
    } else {
        t.clamp(0.0, 1.0)
    };
    match (a, b) {
        (Color::Rgb(r1, g1, b1), Color::Rgb(r2, g2, b2)) => {
            let mix = |x: u8, y: u8| -> u8 {
                (x as f64 + (y as f64 - x as f64) * t)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            Color::Rgb(mix(r1, r2), mix(g1, g2), mix(b1, b2))
        }
        _ => {
            if t < 0.5 {
                a
            } else {
                b
            }
        }
    }
}

fn grid_color(theme: &Theme) -> Color {
    blend(theme.bg, theme.dim, 0.55)
}

fn draw_grid(canvas: &mut BrailleCanvas, ymax: f64, color: Color) {
    let h_dots = canvas.h_dots();
    if h_dots == 0 {
        return;
    }
    for tick in y_ticks(ymax) {
        let y = (tick / ymax * (h_dots - 1) as f64)
            .round()
            .clamp(0.0, h_dots as f64 - 1.0) as i64;
        canvas.draw_dotted_row(y, color, 3);
    }
}

fn draw_labels(
    buf: &mut Buffer,
    plot_x: u16,
    area: Rect,
    labels: &[(u16, String)],
    color: Color,
) {
    for (row, text) in labels {
        let y = area.y + *row;
        if y < buf.area.y || y >= buf.area.bottom() {
            continue;
        }
        let width = text.chars().count() as u16;
        let x = plot_x.saturating_sub(width + 1);
        if x < area.x || x < buf.area.x || x >= buf.area.right() {
            continue;
        }
        buf.set_string(x, y, text, Style::new().fg(color));
    }
}

fn draw_legend(
    buf: &mut Buffer,
    area: Rect,
    plot_x: u16,
    series: &[(&str, &[f64], Color)],
    theme: &Theme,
) {
    if area.height < 2 || area.width < 16 {
        return;
    }
    let y = area.y;
    if y < buf.area.y || y >= buf.area.bottom() {
        return;
    }
    let right = area.x + area.width;
    let mut x = plot_x;
    for &(label, _, color) in series {
        let text = format!("● {label}  ");
        let width = text.chars().count() as u16;
        if x < buf.area.x || x >= buf.area.right() || x.saturating_add(width) > right {
            break;
        }
        buf.set_string(x, y, &text, Style::new().fg(color).bg(theme.bg));
        x = x.saturating_add(width);
    }
}

// ---------------------------------------------------------------------------
// Widgets
// ---------------------------------------------------------------------------

/// Single-series braille area chart: vertical RGB gradient fill or a crisp
/// braille outline curve, with optional dotted gridlines and Y-axis labels.
pub struct BrailleAreaChart<'a> {
    /// Samples ordered oldest -> newest. `NaN` or negative values are gaps.
    pub values: &'a [f64],
    /// Fixed Y-axis ceiling; `None` auto-scales to a nice human ceiling.
    pub max_value: Option<f64>,
    pub palette: GraphPalette,
    /// `true`: filled area with a vertical RGB gradient; `false`: crisp outline curve.
    pub gradient_fill: bool,
    /// Formatter for Y-axis tick labels (e.g. [`fmt_pct`], [`fmt_rate_short`]).
    pub unit_formatter: fn(f64) -> String,
    /// Draw subtle dotted horizontal reference lines and left Y-axis labels.
    pub show_grid: bool,
    pub theme: &'a Theme,
}

impl<'a> BrailleAreaChart<'a> {
    pub fn new(values: &'a [f64], palette: GraphPalette, theme: &'a Theme) -> Self {
        Self {
            values,
            max_value: None,
            palette,
            gradient_fill: true,
            unit_formatter: fmt_rate_short,
            show_grid: true,
            theme,
        }
    }

    pub fn max_value(mut self, max_value: Option<f64>) -> Self {
        self.max_value = max_value;
        self
    }

    pub fn gradient_fill(mut self, gradient_fill: bool) -> Self {
        self.gradient_fill = gradient_fill;
        self
    }

    pub fn unit_formatter(mut self, unit_formatter: fn(f64) -> String) -> Self {
        self.unit_formatter = unit_formatter;
        self
    }

    pub fn show_grid(mut self, show_grid: bool) -> Self {
        self.show_grid = show_grid;
        self
    }
}

impl<'a> Widget for BrailleAreaChart<'a> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let theme = self.theme;
        let ymax = resolve_max(&[self.values], self.max_value);
        let layout = layout_plot(area, ymax, self.show_grid, self.unit_formatter);
        let plot = layout.plot;
        if plot.width == 0 || plot.height == 0 {
            return;
        }
        if self.show_grid {
            let mut grid = BrailleCanvas::new(plot.width, plot.height);
            draw_grid(&mut grid, ymax, grid_color(theme));
            grid.flush(buf, plot);
        }
        let mut canvas = BrailleCanvas::new(plot.width, plot.height);
        if self.gradient_fill {
            fill_area(&mut canvas, self.values, ymax, self.palette, theme);
        } else {
            draw_series_line(&mut canvas, self.values, ymax, self.palette, theme);
        }
        canvas.flush(buf, plot);
        draw_labels(buf, plot.x, area, &layout.labels, theme.dim);
    }
}

/// Two-series braille chart: a filled gradient primary series (network `rx`,
/// disk `read`) with a crisp secondary overlay line (network `tx`, disk
/// `write`) in a distinct color, sharing one Y-axis.
pub struct DualBrailleChart<'a> {
    /// Filled primary series, oldest -> newest.
    pub primary: &'a [f64],
    /// Overlaid crisp secondary series, oldest -> newest.
    pub secondary: &'a [f64],
    /// Fixed Y-axis ceiling; `None` auto-scales across both series.
    pub max_value: Option<f64>,
    pub palette: GraphPalette,
    pub secondary_color: Color,
    pub unit_formatter: fn(f64) -> String,
    pub show_grid: bool,
    pub theme: &'a Theme,
}

impl<'a> DualBrailleChart<'a> {
    pub fn new(
        primary: &'a [f64],
        secondary: &'a [f64],
        palette: GraphPalette,
        secondary_color: Color,
        theme: &'a Theme,
    ) -> Self {
        Self {
            primary,
            secondary,
            max_value: None,
            palette,
            secondary_color,
            unit_formatter: fmt_rate_short,
            show_grid: true,
            theme,
        }
    }

    pub fn max_value(mut self, max_value: Option<f64>) -> Self {
        self.max_value = max_value;
        self
    }

    pub fn unit_formatter(mut self, unit_formatter: fn(f64) -> String) -> Self {
        self.unit_formatter = unit_formatter;
        self
    }

    pub fn show_grid(mut self, show_grid: bool) -> Self {
        self.show_grid = show_grid;
        self
    }
}

impl<'a> Widget for DualBrailleChart<'a> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let theme = self.theme;
        let ymax = resolve_max(&[self.primary, self.secondary], self.max_value);
        let layout = layout_plot(area, ymax, self.show_grid, self.unit_formatter);
        let plot = layout.plot;
        if plot.width == 0 || plot.height == 0 {
            return;
        }
        if self.show_grid {
            let mut grid = BrailleCanvas::new(plot.width, plot.height);
            draw_grid(&mut grid, ymax, grid_color(theme));
            grid.flush(buf, plot);
        }
        let mut canvas = BrailleCanvas::new(plot.width, plot.height);
        fill_area(&mut canvas, self.primary, ymax, self.palette, theme);
        draw_series_line(
            &mut canvas,
            self.secondary,
            ymax,
            GraphPalette::Solid(self.secondary_color),
            theme,
        );
        canvas.flush(buf, plot);
        draw_labels(buf, plot.x, area, &layout.labels, theme.dim);
    }
}

/// Multiple named series overlaid as crisp lines on a shared nice Y-axis,
/// used by the cluster compare view. Labels render as a compact top legend.
pub struct MultiSeriesChart<'a> {
    /// `(label, values, color)` lines, each oldest -> newest.
    pub series: &'a [(&'a str, &'a [f64], Color)],
    /// Fixed Y-axis ceiling; `None` auto-scales across all series.
    pub max_value: Option<f64>,
    pub unit_formatter: fn(f64) -> String,
    pub show_grid: bool,
    /// Show a compact `● label` legend on the top row of the plot.
    pub show_legend: bool,
    pub theme: &'a Theme,
}

impl<'a> MultiSeriesChart<'a> {
    pub fn new(series: &'a [(&'a str, &'a [f64], Color)], theme: &'a Theme) -> Self {
        Self {
            series,
            max_value: None,
            unit_formatter: fmt_rate_short,
            show_grid: true,
            show_legend: true,
            theme,
        }
    }

    pub fn max_value(mut self, max_value: Option<f64>) -> Self {
        self.max_value = max_value;
        self
    }

    pub fn unit_formatter(mut self, unit_formatter: fn(f64) -> String) -> Self {
        self.unit_formatter = unit_formatter;
        self
    }

    pub fn show_grid(mut self, show_grid: bool) -> Self {
        self.show_grid = show_grid;
        self
    }

    pub fn show_legend(mut self, show_legend: bool) -> Self {
        self.show_legend = show_legend;
        self
    }
}

impl<'a> Widget for MultiSeriesChart<'a> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        let theme = self.theme;
        let value_lists: Vec<&[f64]> = self.series.iter().map(|&(_, vals, _)| vals).collect();
        let ymax = resolve_max(&value_lists, self.max_value);
        let layout = layout_plot(area, ymax, self.show_grid, self.unit_formatter);
        let plot = layout.plot;
        if plot.width == 0 || plot.height == 0 {
            return;
        }
        if self.show_grid {
            let mut grid = BrailleCanvas::new(plot.width, plot.height);
            draw_grid(&mut grid, ymax, grid_color(theme));
            grid.flush(buf, plot);
        }
        let mut canvas = BrailleCanvas::new(plot.width, plot.height);
        for &(_, vals, color) in self.series {
            draw_series_line(&mut canvas, vals, ymax, GraphPalette::Solid(color), theme);
        }
        canvas.flush(buf, plot);
        draw_labels(buf, plot.x, area, &layout.labels, theme.dim);
        if self.show_legend {
            draw_legend(buf, area, plot.x, self.series, theme);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::ThemeName;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    use std::collections::HashSet;

    fn approx(actual: f64, expected: f64) {
        let tol = expected.abs().max(1.0) * 1e-9;
        assert!(
            (actual - expected).abs() <= tol,
            "expected {expected}, got {actual}"
        );
    }

    fn theme() -> Theme {
        Theme::for_name(ThemeName::Nord)
    }

    fn render<W: Widget>(widget: W, width: u16, height: u16) -> Buffer {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        terminal
            .draw(|frame| frame.render_widget(widget, frame.area()))
            .expect("draw");
        terminal.backend().buffer().clone()
    }

    /// All non-blank braille cells with their foreground color.
    fn braille_cells(buf: &Buffer) -> Vec<(String, Color)> {
        buf.content
            .iter()
            .filter_map(|cell| {
                let sym = cell.symbol();
                let ch = sym.chars().next()?;
                if ('\u{2800}'..='\u{28ff}').contains(&ch) && ch != '\u{2800}' {
                    Some((sym.to_string(), cell.fg))
                } else {
                    None
                }
            })
            .collect()
    }

    fn text_of(buf: &Buffer) -> String {
        buf.content
            .iter()
            .map(|cell| cell.symbol())
            .collect::<String>()
    }

    #[test]
    fn nice_ceiling_picks_clean_steps() {
        approx(nice_ceiling(0.0), 1.0);
        approx(nice_ceiling(-5.0), 1.0);
        approx(nice_ceiling(f64::NAN), 1.0);
        approx(nice_ceiling(f64::INFINITY), 1.0);
        approx(nice_ceiling(0.01), 0.01);
        approx(nice_ceiling(0.7), 1.0);
        approx(nice_ceiling(1.0), 1.0);
        approx(nice_ceiling(1.6), 2.0);
        approx(nice_ceiling(2.2), 2.5);
        approx(nice_ceiling(2.5), 2.5);
        approx(nice_ceiling(3.1), 5.0);
        approx(nice_ceiling(5.0), 5.0);
        approx(nice_ceiling(7.5), 10.0);
        approx(nice_ceiling(87.0), 100.0);
        approx(nice_ceiling(100.0), 100.0);
        approx(nice_ceiling(1200.0), 2000.0);
        approx(nice_ceiling(2500.0), 2500.0);
        approx(nice_ceiling(19_500.0), 20_000.0);
    }

    #[test]
    fn y_ticks_are_readable_for_clean_ceilings() {
        let ticks_100 = y_ticks(100.0);
        assert_eq!(ticks_100, vec![25.0, 50.0, 75.0, 100.0]);

        let ticks_2500 = y_ticks(2500.0);
        assert_eq!(ticks_2500.len(), 5);
        approx(ticks_2500[0], 500.0);
        approx(*ticks_2500.last().unwrap(), 2500.0);

        let ticks_20000 = y_ticks(20_000.0);
        assert_eq!(ticks_20000, vec![5000.0, 10000.0, 15000.0, 20000.0]);

        assert!(y_ticks(0.0).is_empty());
        assert!(y_ticks(f64::NAN).is_empty());
    }

    #[test]
    fn formatters_cover_human_ranges() {
        assert_eq!(fmt_pct(0.0), "0%");
        assert_eq!(fmt_pct(2.5), "2.5%");
        assert_eq!(fmt_pct(12.5), "12.5%");
        assert_eq!(fmt_pct(33.333), "33.3%");
        assert_eq!(fmt_pct(100.0), "100%");
        assert_eq!(fmt_pct(f64::NAN), "—");

        assert_eq!(fmt_rate_short(0.0), "0");
        assert_eq!(fmt_rate_short(0.25), "0.25");
        assert_eq!(fmt_rate_short(42.5), "42.5");
        assert_eq!(fmt_rate_short(500.0), "500");
        assert_eq!(fmt_rate_short(2_000.0), "2k");
        assert_eq!(fmt_rate_short(2_500.0), "2.5k");
        assert_eq!(fmt_rate_short(1_234_567.0), "1.2M");
        assert_eq!(fmt_rate_short(f64::NAN), "—");

        assert_eq!(fmt_bytes(512.0), "512B");
        assert_eq!(fmt_bytes(1024.0), "1KB");
        assert_eq!(fmt_bytes(512.0 * 1024.0 * 1024.0), "512MB");
        assert_eq!(
            fmt_bytes(105.3 * 1024.0 * 1024.0 * 1024.0),
            "105.3GB"
        );

        assert_eq!(fmt_bytes_per_sec(512.0), "512B/s");
        assert_eq!(fmt_bytes_per_sec(19.5 * 1024.0), "19.5KB/s");
        assert_eq!(
            fmt_bytes_per_sec(1.06 * 1024.0 * 1024.0 * 1024.0),
            "1.06GB/s"
        );
    }

    #[test]
    fn braille_canvas_maps_dots_to_unicode() {
        let mut canvas = BrailleCanvas::new(1, 1);
        canvas.set_dot(0, 0, Color::Red); // bottom-left dot (0x40)
        let mut buf = Buffer::empty(Rect::new(0, 0, 1, 1));
        canvas.flush(&mut buf, Rect::new(0, 0, 1, 1));
        assert_eq!(buf.content[0].symbol(), "\u{2840}");
        assert_eq!(buf.content[0].fg, Color::Red);

        let mut canvas = BrailleCanvas::new(1, 1);
        canvas.set_dot(0, 3, Color::Green); // top-left dot (0x01)
        canvas.set_dot(1, 3, Color::Green); // top-right dot (0x08)
        canvas.set_dot(0, 0, Color::Green); // bottom-left dot (0x40)
        canvas.set_dot(1, 0, Color::Green); // bottom-right dot (0x80)
        let mut buf = Buffer::empty(Rect::new(0, 0, 1, 1));
        canvas.flush(&mut buf, Rect::new(0, 0, 1, 1));
        assert_eq!(buf.content[0].symbol(), "\u{28c9}");
        assert_eq!(buf.content[0].fg, Color::Green);
    }

    #[test]
    fn area_chart_gradient_fill_uses_multiple_row_colors() {
        let theme = theme();
        let values = [
            20.0, 40.0, 60.0, 80.0, 100.0, 90.0, 70.0, 50.0, 30.0, 10.0,
        ];
        let widget = BrailleAreaChart::new(&values, GraphPalette::Heat, &theme)
            .show_grid(false);
        let buf = render(widget, 30, 8);
        let cells = braille_cells(&buf);
        assert!(!cells.is_empty(), "fill should paint braille cells");
        let colors: HashSet<String> = cells.iter().map(|(_, c)| format!("{c:?}")).collect();
        assert!(
            colors.len() >= 2,
            "vertical gradient should use several row colors, got {colors:?}"
        );
        assert_eq!(buf.content.len(), 30 * 8);
    }

    #[test]
    fn area_chart_outline_is_sparser_than_fill() {
        let theme = theme();
        let values = [10.0, 50.0, 30.0, 90.0, 40.0, 70.0, 20.0];
        let red = Color::Rgb(255, 0, 0);
        let outline = BrailleAreaChart::new(&values, GraphPalette::Solid(red), &theme)
            .gradient_fill(false)
            .show_grid(false);
        let outline_buf = render(outline, 24, 6);
        let outline_cells = braille_cells(&outline_buf);
        assert!(!outline_cells.is_empty());
        for (_, color) in &outline_cells {
            assert_eq!(*color, red);
        }

        let filled = BrailleAreaChart::new(&values, GraphPalette::Solid(red), &theme)
            .gradient_fill(true)
            .show_grid(false);
        let fill_buf = render(filled, 24, 6);
        let fill_cells = braille_cells(&fill_buf);
        assert!(
            fill_cells.len() > outline_cells.len(),
            "fill ({}) should cover more cells than outline ({})",
            fill_cells.len(),
            outline_cells.len()
        );
        for (_, color) in &fill_cells {
            assert_eq!(*color, red);
        }
    }

    #[test]
    fn area_chart_handles_empty_single_nan_spike_and_zero() {
        let theme = theme();

        // Empty series: clean grid only, no data cells.
        let empty: [f64; 0] = [];
        let widget = BrailleAreaChart::new(&empty, GraphPalette::Heat, &theme)
            .show_grid(false);
        let buf = render(widget, 20, 5);
        assert!(braille_cells(&buf).is_empty());

        // Single point renders a flat level.
        let single = [50.0];
        let widget = BrailleAreaChart::new(&single, GraphPalette::Decode, &theme)
            .show_grid(false);
        let buf = render(widget, 20, 5);
        assert!(!braille_cells(&buf).is_empty());

        // NaN and negative samples are gaps, not crashes or giant spikes.
        let gappy = [10.0, f64::NAN, 60.0, -4.0, 80.0, 25.0];
        let widget = BrailleAreaChart::new(&gappy, GraphPalette::Prefill, &theme);
        let buf = render(widget, 24, 6);
        assert!(!braille_cells(&buf).is_empty());

        // All zeros: baseline renders against the floor scale.
        let zeros = [0.0; 12];
        let widget = BrailleAreaChart::new(&zeros, GraphPalette::Heat, &theme)
            .show_grid(false);
        let buf = render(widget, 20, 5);
        assert!(!braille_cells(&buf).is_empty());

        // A single tall spike auto-scales to a clean ceiling.
        let mut spiky = [0.0; 20];
        spiky[12] = 1000.0;
        let widget = BrailleAreaChart::new(&spiky, GraphPalette::Solid(Color::Green), &theme)
            .show_grid(false);
        let buf = render(widget, 32, 8);
        assert!(!braille_cells(&buf).is_empty());

        // All-negative/NaN series has no valid samples.
        let invalid = [-1.0, -2.5, f64::NAN];
        let widget = BrailleAreaChart::new(&invalid, GraphPalette::Heat, &theme)
            .show_grid(false);
        let buf = render(widget, 20, 5);
        assert!(braille_cells(&buf).is_empty());
    }

    #[test]
    fn area_chart_shows_grid_labels_and_respects_toggle() {
        let theme = theme();
        let values = [50.0];
        let widget = BrailleAreaChart::new(&values, GraphPalette::Solid(Color::White), &theme)
            .max_value(Some(100.0))
            .unit_formatter(fmt_pct);
        let buf = render(widget, 30, 8);
        let text = text_of(&buf);
        assert!(text.contains("100%"), "missing 100% label in {text:?}");
        assert!(text.contains("75%"), "missing 75% label in {text:?}");
        assert!(text.contains("50%"), "missing 50% label in {text:?}");
        assert!(text.contains("25%"), "missing 25% label in {text:?}");

        let widget = BrailleAreaChart::new(&values, GraphPalette::Solid(Color::White), &theme)
            .max_value(Some(100.0))
            .unit_formatter(fmt_pct)
            .show_grid(false);
        let buf = render(widget, 30, 8);
        assert!(!text_of(&buf).contains("100%"));
    }

    #[test]
    fn dual_chart_draws_primary_fill_and_secondary_line() {
        let theme = theme();
        let rx = [20.0, 40.0, 60.0, 80.0, 70.0, 50.0, 30.0];
        let tx = [5.0, 30.0, 10.0, 90.0, 20.0, 60.0, 15.0];
        let gold = Color::Rgb(255, 200, 0);
        let widget = DualBrailleChart::new(&rx, &tx, GraphPalette::Prefill, gold, &theme)
            .show_grid(false);
        let buf = render(widget, 30, 8);
        let cells = braille_cells(&buf);
        assert!(!cells.is_empty());
        assert!(
            cells.iter().any(|(_, c)| *c == gold),
            "secondary line color should appear"
        );
        assert!(
            cells.iter().any(|(_, c)| *c != gold),
            "primary gradient fill should appear"
        );

        // Empty secondary still charts the primary series.
        let empty: [f64; 0] = [];
        let widget = DualBrailleChart::new(&rx, &empty, GraphPalette::Decode, gold, &theme)
            .unit_formatter(fmt_pct);
        let buf = render(widget, 24, 6);
        assert!(!braille_cells(&buf).is_empty());

        // Both empty: only grid, no panic.
        let widget = DualBrailleChart::new(&empty, &empty, GraphPalette::Heat, gold, &theme);
        let buf = render(widget, 24, 6);
        assert!(braille_cells(&buf).iter().all(|(_, c)| *c != gold));
    }

    #[test]
    fn multi_series_chart_overlays_lines_and_legend() {
        let theme = theme();
        let a = [100.0, 100.0, 100.0, 100.0];
        let b = [0.0, 0.0, 0.0, 0.0];
        let c = [50.0, 20.0, 80.0, 40.0];
        let red = Color::Rgb(255, 0, 0);
        let blue = Color::Rgb(0, 0, 255);
        let green = Color::Rgb(0, 255, 0);
        let series = [
            ("node-a", &a[..], red),
            ("node-b", &b[..], blue),
            ("node-c", &c[..], green),
        ];

        let widget = MultiSeriesChart::new(&series, &theme)
            .show_grid(false)
            .show_legend(false);
        let buf = render(widget, 40, 8);
        let cells = braille_cells(&buf);
        for (name, color) in [("red", red), ("blue", blue), ("green", green)] {
            assert!(
                cells.iter().any(|(_, c)| *c == color),
                "{name} series missing from chart"
            );
        }

        let widget = MultiSeriesChart::new(&series, &theme).unit_formatter(fmt_pct);
        let buf = render(widget, 48, 8);
        let row0: String = (0..48).map(|x| buf.content[x as usize].symbol()).collect();
        assert!(row0.contains("node-a"), "legend row was {row0:?}");
        assert!(row0.contains("node-b"), "legend row was {row0:?}");
        assert!(row0.contains("node-c"), "legend row was {row0:?}");
        // Shared nice scale for 0..=100 renders percentage grid labels.
        assert!(text_of(&buf).contains("100%"));

        // Empty list renders without panic.
        let empty_series: [(&str, &[f64], Color); 0] = [];
        let widget = MultiSeriesChart::new(&empty_series, &theme);
        let _ = render(widget, 20, 5);
    }

    #[test]
    fn charts_survive_tiny_and_zero_areas() {
        let theme = theme();
        let values = [10.0, 40.0, 25.0, 70.0];
        let other = [5.0, 20.0, 15.0, 35.0];
        let gold = Color::Rgb(255, 200, 0);
        let single = [("a", &values[..], gold)];

        for (w, h) in [(1u16, 1u16), (2, 1), (1, 4), (3, 3), (6, 2)] {
            let buf = render(
                BrailleAreaChart::new(&values, GraphPalette::Heat, &theme),
                w,
                h,
            );
            assert_eq!(buf.content.len(), (w as usize) * (h as usize));

            let _ = render(
                BrailleAreaChart::new(&values, GraphPalette::Solid(gold), &theme)
                    .gradient_fill(false),
                w,
                h,
            );
            let _ = render(
                DualBrailleChart::new(&values, &other, GraphPalette::Decode, gold, &theme),
                w,
                h,
            );
            let _ = render(MultiSeriesChart::new(&single, &theme), w, h);
        }

        // Zero-sized area returned early by every widget.
        let area = Rect::new(0, 0, 0, 0);
        let mut buf = Buffer::empty(area);
        BrailleAreaChart::new(&values, GraphPalette::Heat, &theme).render(area, &mut buf);
        DualBrailleChart::new(&values, &other, GraphPalette::Decode, gold, &theme)
            .render(area, &mut buf);
        MultiSeriesChart::new(&single, &theme).render(area, &mut buf);
        assert!(buf.content.is_empty());
    }

    #[test]
    fn graph_palette_color_at_maps_to_theme_ramps() {
        let theme = theme();
        assert_eq!(
            GraphPalette::Heat.color_at(&theme, 0.5),
            theme.gradient_color(0.5)
        );
        assert_eq!(
            GraphPalette::Prefill.color_at(&theme, 1.0),
            Theme::gradient_pair(theme.grad_prefill_low, theme.grad_prefill_high, 1.0)
        );
        assert_eq!(
            GraphPalette::Decode.color_at(&theme, 0.0),
            Theme::gradient_pair(theme.grad_decode_low, theme.grad_decode_high, 0.0)
        );
        assert_eq!(
            GraphPalette::Solid(Color::Blue).color_at(&theme, 0.9),
            Color::Blue
        );
        assert_eq!(
            GraphPalette::Pair((0, 0, 0), (100, 0, 0)).color_at(&theme, 0.5),
            Color::Rgb(50, 0, 0)
        );
    }
}
