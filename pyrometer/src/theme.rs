//! Visual theme system for `superalloy-pyrometer` (`superalloy top`).
//!
//! Five switchable palettes with semantic roles (background, surface, borders,
//! text, status colors, multi-node series colors) plus vertical RGB gradient
//! ramps consumed by the braille chart renderer for smooth filled areas.

use ratatui::style::Color;
use std::fmt;

/// Selectable color palette for the telemetry dashboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ThemeName {
    Gruvbox,
    Catppuccin,
    TokyoNight,
    Nord,
    Dracula,
}

impl ThemeName {
    /// Every theme, in cycling order.
    pub const ALL: [ThemeName; 5] = [
        ThemeName::Gruvbox,
        ThemeName::Catppuccin,
        ThemeName::TokyoNight,
        ThemeName::Nord,
        ThemeName::Dracula,
    ];

    /// Parse a theme name, ignoring case and separators (`tokyo-night`,
    /// `tokyo_night`, `TokyoNight` and `tokyonight` all match).
    pub fn from_name(s: &str) -> Option<Self> {
        let norm: String = s
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '-' && *c != '_')
            .collect::<String>()
            .to_lowercase();
        match norm.as_str() {
            "gruvbox" => Some(ThemeName::Gruvbox),
            "catppuccin" => Some(ThemeName::Catppuccin),
            "tokyonight" => Some(ThemeName::TokyoNight),
            "nord" => Some(ThemeName::Nord),
            "dracula" => Some(ThemeName::Dracula),
            _ => None,
        }
    }

    /// Canonical kebab-case name shown in the UI and accepted by [`Self::from_name`].
    pub fn as_str(&self) -> &'static str {
        match self {
            ThemeName::Gruvbox => "gruvbox",
            ThemeName::Catppuccin => "catppuccin",
            ThemeName::TokyoNight => "tokyo-night",
            ThemeName::Nord => "nord",
            ThemeName::Dracula => "dracula",
        }
    }

    /// Next theme in [`ThemeName::ALL`], wrapping around.
    pub fn next(&self) -> Self {
        let i = self.index();
        ThemeName::ALL[(i + 1) % ThemeName::ALL.len()]
    }

    /// Previous theme in [`ThemeName::ALL`], wrapping around.
    pub fn prev(&self) -> Self {
        let i = self.index();
        ThemeName::ALL[(i + ThemeName::ALL.len() - 1) % ThemeName::ALL.len()]
    }

    fn index(&self) -> usize {
        ThemeName::ALL.iter().position(|n| n == self).unwrap_or(0)
    }
}

impl Default for ThemeName {
    fn default() -> Self {
        ThemeName::Gruvbox
    }
}

impl fmt::Display for ThemeName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Resolved palette with semantic roles plus gradient stops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Theme {
    pub name: ThemeName,
    pub bg: Color,
    pub surface: Color,
    pub border: Color,
    pub border_focus: Color,
    pub fg: Color,
    pub muted: Color,
    pub dim: Color,
    pub ok: Color,
    pub warn: Color,
    pub bad: Color,
    pub accent: Color,
    /// Distinct colors for multi-node comparison lines.
    pub series: [Color; 8],
    /// Heat gradient stops: low -> mid -> high.
    pub grad_low: (u8, u8, u8),
    pub grad_mid: (u8, u8, u8),
    pub grad_high: (u8, u8, u8),
    /// Prefill chart fill gradient (cool end -> hot end).
    pub grad_prefill_low: (u8, u8, u8),
    pub grad_prefill_high: (u8, u8, u8),
    /// Decode chart fill gradient (cool end -> hot end).
    pub grad_decode_low: (u8, u8, u8),
    pub grad_decode_high: (u8, u8, u8),
}

impl Theme {
    /// Build the full palette for `name`.
    pub fn for_name(name: ThemeName) -> Self {
        match name {
            ThemeName::Gruvbox => gruvbox(),
            ThemeName::Catppuccin => catppuccin(),
            ThemeName::TokyoNight => tokyo_night(),
            ThemeName::Nord => nord(),
            ThemeName::Dracula => dracula(),
        }
    }

    /// Interpolate the three-stop heat gradient at `t` (clamped to `0.0..=1.0`):
    /// `grad_low -> grad_mid -> grad_high`, piecewise linear in RGB.
    pub fn gradient_color(&self, t: f64) -> Color {
        let t = clamp01(t);
        if t < 0.5 {
            Self::gradient_pair(self.grad_low, self.grad_mid, t * 2.0)
        } else {
            Self::gradient_pair(self.grad_mid, self.grad_high, (t - 0.5) * 2.0)
        }
    }

    /// Interpolate between two RGB stops; `t` is clamped to `0.0..=1.0` and a
    /// non-finite `t` snaps to the low stop.
    pub fn gradient_pair(low: (u8, u8, u8), high: (u8, u8, u8), t: f64) -> Color {
        let t = clamp01(t);
        let mix = |a: u8, b: u8| -> u8 {
            (a as f64 + (b as f64 - a as f64) * t)
                .round()
                .clamp(0.0, 255.0) as u8
        };
        Color::Rgb(mix(low.0, high.0), mix(low.1, high.1), mix(low.2, high.2))
    }

    /// Color for a meter reading on a `0.0..=100.0` percentage scale:
    /// `ok` below `warn`, `warn` from `warn` up to `crit`, `bad` at or above
    /// `crit`. Non-finite readings render dim.
    pub fn meter_color(&self, pct: f64, warn: f64, crit: f64) -> Color {
        if pct.is_nan() {
            return self.dim;
        }
        if pct >= crit {
            self.bad
        } else if pct >= warn {
            self.warn
        } else {
            self.ok
        }
    }
}

impl Default for Theme {
    fn default() -> Self {
        Self::for_name(ThemeName::default())
    }
}

fn clamp01(t: f64) -> f64 {
    if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) }
}

fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::Rgb(r, g, b)
}

fn gruvbox() -> Theme {
    Theme {
        name: ThemeName::Gruvbox,
        bg: rgb(0x28, 0x28, 0x28),
        surface: rgb(0x3c, 0x38, 0x36),
        border: rgb(0x50, 0x49, 0x45),
        border_focus: rgb(0xfa, 0xbd, 0x2f),
        fg: rgb(0xeb, 0xdb, 0xb2),
        muted: rgb(0xbd, 0xae, 0x93),
        dim: rgb(0xa8, 0x99, 0x84),
        ok: rgb(0xb8, 0xbb, 0x26),
        warn: rgb(0xfe, 0x80, 0x19),
        bad: rgb(0xfb, 0x49, 0x34),
        accent: rgb(0xfa, 0xbd, 0x2f),
        series: [
            rgb(0x8e, 0xc0, 0x7c),
            rgb(0xd3, 0x86, 0x9b),
            rgb(0xfa, 0xbd, 0x2f),
            rgb(0x83, 0xa5, 0x98),
            rgb(0xfe, 0x80, 0x19),
            rgb(0xb1, 0x62, 0x86),
            rgb(0xfb, 0x49, 0x34),
            rgb(0xeb, 0xdb, 0xb2),
        ],
        grad_low: (0x4e, 0x9a, 0x89),
        grad_mid: (0xfa, 0xbd, 0x2f),
        grad_high: (0xfb, 0x49, 0x34),
        grad_prefill_low: (0x3c, 0x55, 0x5f),
        grad_prefill_high: (0x83, 0xa5, 0x98),
        grad_decode_low: (0x6b, 0x4a, 0x2a),
        grad_decode_high: (0xfa, 0xbd, 0x2f),
    }
}

fn catppuccin() -> Theme {
    Theme {
        name: ThemeName::Catppuccin,
        bg: rgb(0x1e, 0x1e, 0x2e),
        surface: rgb(0x31, 0x32, 0x44),
        border: rgb(0x45, 0x47, 0x5a),
        border_focus: rgb(0x89, 0xb4, 0xfa),
        fg: rgb(0xcd, 0xd6, 0xf4),
        muted: rgb(0xa6, 0xad, 0xc8),
        dim: rgb(0x7f, 0x85, 0x9e),
        ok: rgb(0xa6, 0xe3, 0xa1),
        warn: rgb(0xfa, 0xb3, 0x87),
        bad: rgb(0xf3, 0x8b, 0xa8),
        accent: rgb(0x89, 0xb4, 0xfa),
        series: [
            rgb(0x94, 0xe2, 0xd5),
            rgb(0xf5, 0xc2, 0xe7),
            rgb(0xf9, 0xe2, 0xaf),
            rgb(0x89, 0xb4, 0xfa),
            rgb(0xa6, 0xe3, 0xa1),
            rgb(0xfa, 0xb3, 0x87),
            rgb(0xcb, 0xa6, 0xf7),
            rgb(0xf3, 0x8b, 0xa8),
        ],
        grad_low: (0x4a, 0x9a, 0x95),
        grad_mid: (0xf9, 0xe2, 0xaf),
        grad_high: (0xf3, 0x8b, 0xa8),
        grad_prefill_low: (0x3d, 0x5a, 0x8a),
        grad_prefill_high: (0x89, 0xb4, 0xfa),
        grad_decode_low: (0x7a, 0x4f, 0x3a),
        grad_decode_high: (0xfa, 0xb3, 0x87),
    }
}

fn tokyo_night() -> Theme {
    Theme {
        name: ThemeName::TokyoNight,
        bg: rgb(0x1a, 0x1b, 0x26),
        surface: rgb(0x24, 0x28, 0x3b),
        border: rgb(0x41, 0x48, 0x68),
        border_focus: rgb(0x7a, 0xa2, 0xf7),
        fg: rgb(0xc0, 0xca, 0xf5),
        muted: rgb(0x9a, 0xa5, 0xce),
        dim: rgb(0x73, 0x7d, 0xa2),
        ok: rgb(0x9e, 0xce, 0x6a),
        warn: rgb(0xe0, 0xaf, 0x68),
        bad: rgb(0xf7, 0x76, 0x8e),
        accent: rgb(0x7a, 0xa2, 0xf7),
        series: [
            rgb(0x73, 0xda, 0xca),
            rgb(0xbb, 0x9a, 0xf7),
            rgb(0xff, 0x9e, 0x64),
            rgb(0x7a, 0xa2, 0xf7),
            rgb(0x9e, 0xce, 0x6a),
            rgb(0xe0, 0xaf, 0x68),
            rgb(0xf7, 0x76, 0x8e),
            rgb(0x2a, 0xc3, 0xde),
        ],
        grad_low: (0x3f, 0x9a, 0x8a),
        grad_mid: (0xe0, 0xaf, 0x68),
        grad_high: (0xf7, 0x76, 0x8e),
        grad_prefill_low: (0x2e, 0x49, 0x7a),
        grad_prefill_high: (0x7a, 0xa2, 0xf7),
        grad_decode_low: (0x7a, 0x54, 0x2e),
        grad_decode_high: (0xff, 0x9e, 0x64),
    }
}

fn nord() -> Theme {
    Theme {
        name: ThemeName::Nord,
        bg: rgb(0x2e, 0x34, 0x40),
        surface: rgb(0x3b, 0x42, 0x52),
        border: rgb(0x4c, 0x56, 0x6a),
        border_focus: rgb(0x88, 0xc0, 0xd0),
        fg: rgb(0xec, 0xef, 0xf4),
        muted: rgb(0xd8, 0xde, 0xe9),
        dim: rgb(0x8f, 0x9b, 0xb3),
        ok: rgb(0xa3, 0xbe, 0x8c),
        warn: rgb(0xeb, 0xcb, 0x8b),
        bad: rgb(0xbf, 0x61, 0x6a),
        accent: rgb(0x88, 0xc0, 0xd0),
        series: [
            rgb(0x8f, 0xbc, 0xbb),
            rgb(0xb4, 0x8e, 0xad),
            rgb(0xd0, 0x87, 0x70),
            rgb(0x88, 0xc0, 0xd0),
            rgb(0xa3, 0xbe, 0x8c),
            rgb(0xeb, 0xcb, 0x8b),
            rgb(0xbf, 0x61, 0x6a),
            rgb(0x81, 0xa1, 0xc1),
        ],
        grad_low: (0x4f, 0x8a, 0x93),
        grad_mid: (0xeb, 0xcb, 0x8b),
        grad_high: (0xbf, 0x61, 0x6a),
        grad_prefill_low: (0x4c, 0x6a, 0x8a),
        grad_prefill_high: (0x88, 0xc0, 0xd0),
        grad_decode_low: (0x7a, 0x52, 0x42),
        grad_decode_high: (0xd0, 0x87, 0x70),
    }
}

fn dracula() -> Theme {
    Theme {
        name: ThemeName::Dracula,
        bg: rgb(0x28, 0x2a, 0x36),
        surface: rgb(0x38, 0x3b, 0x4c),
        border: rgb(0x44, 0x47, 0x5a),
        border_focus: rgb(0xbd, 0x93, 0xf9),
        fg: rgb(0xf8, 0xf8, 0xf2),
        muted: rgb(0xc8, 0xce, 0xe8),
        dim: rgb(0x8b, 0x95, 0xc9),
        ok: rgb(0x50, 0xfa, 0x7b),
        warn: rgb(0xff, 0xb8, 0x6c),
        bad: rgb(0xff, 0x55, 0x55),
        accent: rgb(0xbd, 0x93, 0xf9),
        series: [
            rgb(0x8b, 0xe9, 0xfd),
            rgb(0xff, 0x79, 0xc6),
            rgb(0xf1, 0xfa, 0x8c),
            rgb(0xbd, 0x93, 0xf9),
            rgb(0x50, 0xfa, 0x7b),
            rgb(0xff, 0xb8, 0x6c),
            rgb(0xff, 0x55, 0x55),
            rgb(0xf8, 0xf8, 0xf2),
        ],
        grad_low: (0x3f, 0x9a, 0xa8),
        grad_mid: (0xff, 0xb8, 0x6c),
        grad_high: (0xff, 0x55, 0x55),
        grad_prefill_low: (0x36, 0x5a, 0x7a),
        grad_prefill_high: (0x8b, 0xe9, 0xfd),
        grad_decode_low: (0x7a, 0x55, 0x35),
        grad_decode_high: (0xff, 0xb8, 0x6c),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn all_theme_names_are_unique_and_roundtrip() {
        assert_eq!(ThemeName::ALL.len(), 5);
        let mut seen = HashSet::new();
        for name in ThemeName::ALL {
            assert!(seen.insert(name), "duplicate theme name {name:?}");
            assert_eq!(ThemeName::from_name(name.as_str()), Some(name));
            assert_eq!(name.to_string(), name.as_str());
            assert_eq!(Theme::for_name(name).name, name);
        }
    }

    #[test]
    fn from_name_is_case_and_separator_insensitive() {
        assert_eq!(ThemeName::from_name("Gruvbox"), Some(ThemeName::Gruvbox));
        assert_eq!(
            ThemeName::from_name("CATPPUCCIN"),
            Some(ThemeName::Catppuccin)
        );
        assert_eq!(
            ThemeName::from_name("tokyo-night"),
            Some(ThemeName::TokyoNight)
        );
        assert_eq!(
            ThemeName::from_name("Tokyo_Night"),
            Some(ThemeName::TokyoNight)
        );
        assert_eq!(
            ThemeName::from_name("tokyo night"),
            Some(ThemeName::TokyoNight)
        );
        assert_eq!(
            ThemeName::from_name("tokyonight"),
            Some(ThemeName::TokyoNight)
        );
        assert_eq!(ThemeName::from_name("nord"), Some(ThemeName::Nord));
        assert_eq!(ThemeName::from_name("DRACULA"), Some(ThemeName::Dracula));
        assert_eq!(ThemeName::from_name(""), None);
        assert_eq!(ThemeName::from_name("solarized"), None);
    }

    #[test]
    fn next_and_prev_cycle_through_all_themes() {
        let first = ThemeName::ALL[0];
        assert_eq!(first.next(), ThemeName::ALL[1]);
        assert_eq!(ThemeName::ALL[4].next(), first);
        assert_eq!(first.prev(), ThemeName::ALL[4]);
        assert_eq!(ThemeName::ALL[4].prev(), ThemeName::ALL[3]);

        let mut cur = ThemeName::default();
        for _ in 0..ThemeName::ALL.len() {
            cur = cur.next();
        }
        assert_eq!(cur, ThemeName::default());

        let mut cur = ThemeName::default();
        for _ in 0..ThemeName::ALL.len() {
            cur = cur.prev();
        }
        assert_eq!(cur, ThemeName::default());
    }

    #[test]
    fn all_themes_populate_every_role() {
        for name in ThemeName::ALL {
            let t = Theme::for_name(name);
            // Series colors must be pairwise distinct so overlaid lines can be told apart.
            let mut colors = HashSet::new();
            for c in t.series {
                assert!(colors.insert(format!("{c:?}")), "{name:?} has duplicate series color {c:?}");
            }
            // Gradient stops must actually vary.
            assert_ne!(t.grad_low, t.grad_mid);
            assert_ne!(t.grad_mid, t.grad_high);
            assert_ne!(t.grad_low, t.grad_high);
            assert_ne!(t.grad_prefill_low, t.grad_prefill_high);
            assert_ne!(t.grad_decode_low, t.grad_decode_high);
            // Core roles should not collide.
            assert_ne!(t.bg, t.fg);
            assert_ne!(t.ok, t.bad);
            assert_ne!(t.border_focus, t.bg);
        }
    }

    #[test]
    fn gradient_color_hits_stops_and_clamps() {
        let t = Theme::for_name(ThemeName::Gruvbox);
        let low = Color::Rgb(t.grad_low.0, t.grad_low.1, t.grad_low.2);
        let mid = Color::Rgb(t.grad_mid.0, t.grad_mid.1, t.grad_mid.2);
        let high = Color::Rgb(t.grad_high.0, t.grad_high.1, t.grad_high.2);

        assert_eq!(t.gradient_color(0.0), low);
        assert_eq!(t.gradient_color(0.5), mid);
        assert_eq!(t.gradient_color(1.0), high);

        assert_eq!(t.gradient_color(-3.0), low);
        assert_eq!(t.gradient_color(4.0), high);
        assert_eq!(t.gradient_color(f64::NAN), low);

        assert_eq!(
            t.gradient_color(0.25),
            Theme::gradient_pair(t.grad_low, t.grad_mid, 0.5)
        );
        assert_eq!(
            t.gradient_color(0.75),
            Theme::gradient_pair(t.grad_mid, t.grad_high, 0.5)
        );
    }

    #[test]
    fn gradient_pair_interpolates_and_clamps() {
        assert_eq!(
            Theme::gradient_pair((0, 0, 0), (255, 255, 255), 0.0),
            Color::Rgb(0, 0, 0)
        );
        assert_eq!(
            Theme::gradient_pair((0, 0, 0), (255, 255, 255), 0.5),
            Color::Rgb(128, 128, 128)
        );
        assert_eq!(
            Theme::gradient_pair((0, 0, 0), (255, 255, 255), 1.0),
            Color::Rgb(255, 255, 255)
        );
        assert_eq!(
            Theme::gradient_pair((10, 20, 30), (200, 100, 50), -1.0),
            Color::Rgb(10, 20, 30)
        );
        assert_eq!(
            Theme::gradient_pair((10, 20, 30), (200, 100, 50), 9.0),
            Color::Rgb(200, 100, 50)
        );
        assert_eq!(
            Theme::gradient_pair((10, 20, 30), (10, 20, 30), 0.37),
            Color::Rgb(10, 20, 30)
        );
        assert_eq!(
            Theme::gradient_pair((0, 0, 0), (255, 255, 255), f64::NAN),
            Color::Rgb(0, 0, 0)
        );
    }

    #[test]
    fn meter_color_respects_thresholds() {
        let t = Theme::for_name(ThemeName::Catppuccin);
        assert_eq!(t.meter_color(0.0, 70.0, 90.0), t.ok);
        assert_eq!(t.meter_color(69.9, 70.0, 90.0), t.ok);
        assert_eq!(t.meter_color(70.0, 70.0, 90.0), t.warn);
        assert_eq!(t.meter_color(89.9, 70.0, 90.0), t.warn);
        assert_eq!(t.meter_color(90.0, 70.0, 90.0), t.bad);
        assert_eq!(t.meter_color(150.0, 70.0, 90.0), t.bad);
        assert_eq!(t.meter_color(f64::NAN, 70.0, 90.0), t.dim);
        assert_eq!(t.meter_color(f64::INFINITY, 70.0, 90.0), t.bad);
    }
}
