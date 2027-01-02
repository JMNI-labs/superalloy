//! UI state, input handling, persisted preferences, and the runtime for
//! `superalloy pyro` (`superalloy-pyrometer`).

use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime};

use anyhow::{anyhow, bail};
use crossterm::cursor::Show;
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
};
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::Rect;
use serde::{Deserialize, Serialize};

use crate::config::{
    DEFAULT_INTERVAL_SECS, MAX_INTERVAL_SECS, MIN_INTERVAL_SECS, NodeConfig, THEMES, TopConfig,
};
use crate::graph::fmt_bytes;
use crate::history::{ClusterHistory, Health};
use crate::poller::{PollEvent, PollerPool, poll_node_once};
use crate::sample::Sample;
use crate::serving::{self, GroupSummary};
use crate::theme::{Theme, ThemeName};
use crate::ui::widgets::{fmt_latency_ms, fmt_opt_pct};
use crate::ui::{self, Page};

/// Graph time windows in seconds: 60s, 5m, 15m.
pub const WINDOWS: [u64; 3] = [60, 300, 900];
/// Human labels for [`WINDOWS`].
pub const WINDOW_LABELS: [&str; 3] = ["60s", "5m", "15m"];
/// Selectable poll intervals in seconds.
pub const INTERVALS: [f64; 7] = [0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0];
/// Maximum number of charts in the node page primary row.
pub const MAX_CHARTS: usize = 3;
/// Default graph window in seconds (5 minutes).
pub const DEFAULT_WINDOW_SECS: u64 = 300;

/// Label for a graph window in seconds.
pub fn window_label(secs: u64) -> &'static str {
    WINDOWS
        .iter()
        .position(|w| *w == secs)
        .map(|i| WINDOW_LABELS[i])
        .unwrap_or("?")
}

/// Cluster page presentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ClusterView {
    /// A rounded panel per node with hero meters and charts.
    Panels,
    /// One compact table row per node with the focused node below.
    Table,
    /// One overlaid multi-series chart per metric.
    Compare,
}

impl ClusterView {
    pub const ALL: [ClusterView; 3] = [
        ClusterView::Panels,
        ClusterView::Table,
        ClusterView::Compare,
    ];

    pub fn next(self) -> Self {
        match self {
            ClusterView::Panels => ClusterView::Table,
            ClusterView::Table => ClusterView::Compare,
            ClusterView::Compare => ClusterView::Panels,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            ClusterView::Panels => ClusterView::Compare,
            ClusterView::Table => ClusterView::Panels,
            ClusterView::Compare => ClusterView::Table,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ClusterView::Panels => "panels",
            ClusterView::Table => "table",
            ClusterView::Compare => "compare",
        }
    }
}

/// Node page chart choices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChartKind {
    Cpu,
    Memory,
    Gpu,
    Decode,
    Prefill,
    Kv,
    Net,
    Disk,
}

impl ChartKind {
    /// Every chart kind in picker order.
    pub const ALL: [ChartKind; 8] = [
        ChartKind::Cpu,
        ChartKind::Memory,
        ChartKind::Gpu,
        ChartKind::Decode,
        ChartKind::Prefill,
        ChartKind::Kv,
        ChartKind::Net,
        ChartKind::Disk,
    ];

    /// Default node page chart row.
    pub const DEFAULTS: [ChartKind; 3] = [ChartKind::Cpu, ChartKind::Memory, ChartKind::Gpu];

    pub fn label(self) -> &'static str {
        match self {
            ChartKind::Cpu => "CPU aggregate",
            ChartKind::Memory => "UMA unified pool",
            ChartKind::Gpu => "GPU compute",
            ChartKind::Decode => "decode",
            ChartKind::Prefill => "prefill",
            ChartKind::Kv => "KV cache",
            ChartKind::Net => "network",
            ChartKind::Disk => "disk",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            ChartKind::Cpu => "cpu",
            ChartKind::Memory => "uma",
            ChartKind::Gpu => "gpu",
            ChartKind::Decode => "decode",
            ChartKind::Prefill => "prefill",
            ChartKind::Kv => "kv",
            ChartKind::Net => "net",
            ChartKind::Disk => "disk",
        }
    }

    pub fn gloss(self) -> &'static str {
        match self {
            ChartKind::Cpu => "aggregate",
            ChartKind::Memory => "unified pool",
            ChartKind::Gpu => "compute",
            ChartKind::Decode => "tok/s · 5s mean",
            ChartKind::Prefill => "tok/s · 5s mean",
            ChartKind::Kv => "serve KV pool",
            ChartKind::Net => "rx fill · tx line",
            ChartKind::Disk => "read fill · write line",
        }
    }
}

/// Modal overlay currently shown above the dashboard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Overlay {
    #[default]
    None,
    Help,
    NodePicker,
    ChartPicker,
}

/// Clickable region recorded during the last draw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Hit {
    Page(Page),
    Node(String),
}

/// Complete interactive UI state, independent of the terminal so it can be
/// driven directly from tests.
pub struct AppState {
    pub config: TopConfig,
    pub config_path: Option<PathBuf>,
    pub cluster_history: ClusterHistory,
    pub page: Page,
    pub cluster_view: ClusterView,
    pub theme_name: ThemeName,
    pub gradient_fill: bool,
    pub window_secs: u64,
    pub focused_node_idx: usize,
    pub cluster_filter: Option<String>,
    pub hidden_nodes: BTreeSet<String>,
    pub node_charts: Vec<ChartKind>,
    pub paused: bool,
    pub overlay: Overlay,
    pub status_banner: Option<String>,
    /// Live poll interval in seconds (mirrored into the poller pool).
    pub interval: f64,
    /// Cursor row shared by the node and chart pickers.
    pub picker_cursor: usize,
    /// Clickable regions recorded during the last draw.
    pub hits: Vec<(Rect, Hit)>,
    pub quit: bool,
    status_banner_at: Option<Instant>,
}

impl AppState {
    /// Creates dashboard state for `config` with zero-config defaults.
    pub fn new(config: TopConfig, config_path: Option<PathBuf>) -> Self {
        let page = Self::default_page_for(&config);
        let theme_name = config
            .theme
            .as_deref()
            .and_then(ThemeName::from_name)
            .unwrap_or_default();
        let interval = clamp_interval(config.interval);
        let mut app = Self {
            config,
            config_path,
            cluster_history: ClusterHistory::new(),
            page,
            cluster_view: ClusterView::Panels,
            theme_name,
            gradient_fill: true,
            window_secs: DEFAULT_WINDOW_SECS,
            focused_node_idx: 0,
            cluster_filter: None,
            hidden_nodes: BTreeSet::new(),
            node_charts: ChartKind::DEFAULTS.to_vec(),
            paused: false,
            overlay: Overlay::None,
            status_banner: None,
            interval,
            picker_cursor: 0,
            hits: Vec::new(),
            quit: false,
            status_banner_at: None,
        };
        let names: Vec<String> = app.config.nodes.iter().map(|n| n.name.clone()).collect();
        app.cluster_history.ensure_nodes(&names);
        app
    }

    /// Default page: Serve for single-node zero-config, Cluster for multi-node.
    pub fn default_page_for(config: &TopConfig) -> Page {
        if config.nodes.len() <= 1 {
            Page::Serve
        } else {
            Page::Cluster
        }
    }

    /// Resolved theme palette for the active theme name.
    pub fn theme(&self) -> Theme {
        Theme::for_name(self.theme_name)
    }

    pub fn window_label(&self) -> &'static str {
        window_label(self.window_secs)
    }

    /// Health of `name` at `now_unix`, respecting paused polling.
    pub fn health_of(&self, name: &str, now_unix: u64) -> Health {
        self.cluster_history
            .node(name)
            .map(|h| h.health(now_unix, self.interval, self.paused))
            .unwrap_or(Health::Connecting)
    }

    /// Nodes in config order that are inside the cluster filter and not hidden.
    pub fn visible_nodes(&self) -> Vec<&NodeConfig> {
        self.config
            .nodes
            .iter()
            .filter(|node| {
                self.cluster_filter
                    .as_deref()
                    .is_none_or(|cluster| node.cluster_name() == cluster)
            })
            .filter(|node| !self.hidden_nodes.contains(&node.name))
            .collect()
    }

    /// Distinct cluster names among visible nodes, in config order.
    pub fn visible_clusters(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for node in self.visible_nodes() {
            let cluster = node.cluster_name().to_string();
            if !out.iter().any(|existing| *existing == cluster) {
                out.push(cluster);
            }
        }
        out
    }

    /// Index of the focused node within [`Self::visible_nodes`].
    pub fn focused_visible_index(&self) -> Option<usize> {
        let len = self.visible_nodes().len();
        if len == 0 {
            None
        } else {
            Some(self.focused_node_idx.min(len - 1))
        }
    }

    /// Focused node, falling back to the first visible node.
    pub fn focused_node(&self) -> Option<&NodeConfig> {
        let visible = self.visible_nodes();
        if visible.is_empty() {
            return None;
        }
        let index = self.focused_node_idx.min(visible.len() - 1);
        Some(visible[index])
    }

    /// Focus `name` if it is currently visible.
    pub fn focus_node_by_name(&mut self, name: &str) -> bool {
        let position = self
            .visible_nodes()
            .iter()
            .position(|node| node.name == name);
        if let Some(position) = position {
            self.focused_node_idx = position;
            true
        } else {
            false
        }
    }

    /// Shows a transient status banner for a few seconds.
    pub fn flash(&mut self, msg: impl Into<String>) {
        self.status_banner = Some(msg.into());
        self.status_banner_at = Some(Instant::now());
    }

    /// Clears the status banner immediately.
    pub fn clear_banner(&mut self) {
        self.status_banner = None;
        self.status_banner_at = None;
    }

    /// Banner text while still fresh (or when set directly without a timer).
    pub fn banner_text(&self) -> Option<&str> {
        let text = self.status_banner.as_deref()?;
        if let Some(at) = self.status_banner_at {
            if at.elapsed() > Duration::from_secs(6) {
                return None;
            }
        }
        Some(text)
    }

    /// Applies one poll event to the node histories.
    pub fn on_poll_event(&mut self, event: PollEvent) {
        match event {
            PollEvent::Sample { node, sample } => self.cluster_history.push_sample(node, sample),
            PollEvent::Error { node, error } => self.cluster_history.push_error(node, error),
        }
    }

    /// Applies a hot-reloaded config, returning `(added_nodes, removed_nodes)`.
    pub fn apply_config(
        &mut self,
        new_config: TopConfig,
        interval_overridden: bool,
        cli_cluster: Option<&str>,
    ) -> (usize, usize) {
        let old_names: BTreeSet<String> = self.config.nodes.iter().map(|n| n.name.clone()).collect();
        let new_names: BTreeSet<String> = new_config.nodes.iter().map(|n| n.name.clone()).collect();
        let added = new_names.difference(&old_names).count();
        let removed = old_names.difference(&new_names).count();
        let clusters = new_config.clusters();
        let new_interval = new_config.interval;
        self.config = new_config;

        let names: Vec<String> = new_names.iter().cloned().collect();
        self.cluster_history.ensure_nodes(&names);
        self.cluster_history
            .nodes
            .retain(|name, _| new_names.contains(name));

        if let Some(cluster) = cli_cluster {
            if clusters.iter().any(|c| c == cluster) {
                self.cluster_filter = Some(cluster.to_string());
            } else {
                self.cluster_filter = None;
            }
        } else if let Some(filter) = &self.cluster_filter {
            if !clusters.contains(filter) {
                self.cluster_filter = None;
            }
        }
        if !interval_overridden {
            self.interval = clamp_interval(new_interval);
        }
        let visible_len = self.visible_nodes().len();
        if visible_len == 0 {
            self.focused_node_idx = 0;
        } else if self.focused_node_idx >= visible_len {
            self.focused_node_idx = visible_len - 1;
        }
        (added, removed)
    }

    /// Loads remembered UI preferences from `~/.config/superalloy/top_state.json`.
    /// Errors are ignored so read-only homes never fail.
    pub fn load_saved_prefs(&mut self) {
        if let Some(path) = persisted_state_path() {
            if let Some(state) = load_state_from(&path) {
                state.apply(self);
            }
        }
    }

    /// Persists UI preferences; errors are ignored.
    pub fn save_prefs(&self) {
        if let Some(path) = persisted_state_path() {
            let _ = save_state_to(&path, &PersistedState::capture(self));
        }
    }

    // -- keyboard -----------------------------------------------------------

    /// Handles one key press.
    pub fn on_key(&mut self, key: KeyEvent) {
        use KeyCode::*;
        if key
            .modifiers
            .contains(KeyModifiers::CONTROL)
            && matches!(key.code, Char('c') | Char('q'))
        {
            self.quit = true;
            return;
        }
        match self.overlay {
            Overlay::Help => {
                match key.code {
                    Esc | Char('?') | Enter => self.overlay = Overlay::None,
                    Char('q') => self.quit = true,
                    _ => {}
                }
                return;
            }
            Overlay::NodePicker => {
                self.on_node_picker_key(key.code);
                return;
            }
            Overlay::ChartPicker => {
                self.on_chart_picker_key(key.code);
                return;
            }
            Overlay::None => {}
        }
        match key.code {
            Char('q') => self.quit = true,
            Esc => {
                if self.page != Page::Cluster {
                    self.page = Page::Cluster;
                } else {
                    self.quit = true;
                }
            }
            Char(' ') => {
                self.paused = !self.paused;
                if self.paused {
                    self.flash("paused");
                } else {
                    self.flash("resumed");
                }
            }
            Char('1') => self.page = Page::Cluster,
            Char('2') => self.page = Page::Node,
            Char('3') => self.page = Page::Serve,
            Enter => {
                self.page = match self.page {
                    Page::Cluster => Page::Node,
                    Page::Node => Page::Serve,
                    Page::Serve => Page::Node,
                };
            }
            Tab | Right | Down | Char('j') | Char('l') => self.step_focus(1),
            BackTab | Left | Up | Char('k') | Char('h') => self.step_focus(-1),
            Char('t') => {
                self.theme_name = self.theme_name.next();
                self.flash(format!("theme: {}", self.theme_name.as_str()));
            }
            Char('T') => {
                self.theme_name = self.theme_name.prev();
                self.flash(format!("theme: {}", self.theme_name.as_str()));
            }
            Char('w') => self.step_window(1),
            Char('W') => self.step_window(-1),
            Char('v') => {
                self.cluster_view = self.cluster_view.next();
                self.page = Page::Cluster;
                self.flash(format!("view: {}", self.cluster_view.label()));
            }
            Char('g') => self.cycle_cluster_filter(),
            Char('n') => self.open_node_picker(),
            Char('m') => self.open_chart_picker(),
            Char('e') => self.add_next_chart(),
            Char('r') => self.remove_last_chart(),
            Char('c') => self.reset_charts(),
            Char('+') | Char('=') => self.step_interval(1),
            Char('-') | Char('_') => self.step_interval(-1),
            Char('G') => {
                self.gradient_fill = !self.gradient_fill;
                if self.gradient_fill {
                    self.flash("gradient fill on");
                } else {
                    self.flash("gradient fill off");
                }
            }
            Char('?') => self.overlay = Overlay::Help,
            _ => {}
        }
    }

    fn step_focus(&mut self, dir: isize) {
        if self.page == Page::Serve {
            self.cycle_group(dir);
        } else {
            self.cycle_node(dir);
        }
    }

    fn cycle_node(&mut self, dir: isize) {
        let len = self.visible_nodes().len();
        if len == 0 {
            self.focused_node_idx = 0;
            return;
        }
        let current = self.focused_node_idx.min(len - 1) as isize;
        self.focused_node_idx = (current + dir).rem_euclid(len as isize) as usize;
    }

    fn cycle_group(&mut self, dir: isize) {
        let groups = self.visible_clusters();
        if groups.len() <= 1 {
            self.cycle_node(dir);
            return;
        }
        let current = self
            .focused_node()
            .map(|node| node.cluster_name().to_string())
            .unwrap_or_default();
        let index = groups.iter().position(|g| *g == current).unwrap_or(0) as isize;
        let next = (index + dir).rem_euclid(groups.len() as isize) as usize;
        let target = groups[next].clone();
        let position = self
            .visible_nodes()
            .iter()
            .position(|node| node.cluster_name() == target.as_str());
        if let Some(position) = position {
            self.focused_node_idx = position;
            self.flash(format!("group: {target}"));
        }
    }

    fn step_window(&mut self, dir: isize) {
        let count = WINDOWS.len() as isize;
        let current = WINDOWS
            .iter()
            .position(|w| *w == self.window_secs)
            .unwrap_or(1) as isize;
        let next = (current + dir).rem_euclid(count) as usize;
        self.window_secs = WINDOWS[next];
        self.flash(format!("window {}", window_label(self.window_secs)));
    }

    fn step_interval(&mut self, dir: isize) {
        let current = self.interval;
        let next = if dir > 0 {
            INTERVALS
                .iter()
                .copied()
                .find(|value| *value > current + 1e-9)
                .unwrap_or(INTERVALS[INTERVALS.len() - 1])
        } else {
            INTERVALS
                .iter()
                .rev()
                .copied()
                .find(|value| *value < current - 1e-9)
                .unwrap_or(INTERVALS[0])
        };
        self.interval = clamp_interval(next);
        self.flash(format!("poll interval {:.1}s", self.interval));
    }

    fn cycle_cluster_filter(&mut self) {
        let clusters = self.config.clusters();
        if clusters.is_empty() {
            return;
        }
        let next = match &self.cluster_filter {
            None => Some(clusters[0].clone()),
            Some(current) => match clusters.iter().position(|c| c == current) {
                Some(index) if index + 1 < clusters.len() => Some(clusters[index + 1].clone()),
                _ => None,
            },
        };
        self.cluster_filter = next;
        self.focused_node_idx = 0;
        let message = match &self.cluster_filter {
            Some(cluster) => format!("cluster: {cluster}"),
            None => "cluster: all".to_string(),
        };
        self.flash(message);
    }

    fn open_node_picker(&mut self) {
        let focused = self.focused_node().map(|node| node.name.clone());
        self.picker_cursor = focused
            .and_then(|name| self.config.nodes.iter().position(|node| node.name == name))
            .unwrap_or(0);
        self.overlay = Overlay::NodePicker;
    }

    fn open_chart_picker(&mut self) {
        if self.page == Page::Serve {
            self.flash("chart picker applies to the node and cluster pages");
            return;
        }
        self.picker_cursor = 0;
        self.overlay = Overlay::ChartPicker;
    }

    fn add_next_chart(&mut self) {
        if self.page == Page::Serve {
            self.flash("chart keys apply to the node and cluster pages");
            return;
        }
        if self.node_charts.len() >= MAX_CHARTS {
            self.flash(format!("page full — {MAX_CHARTS}/{MAX_CHARTS} charts"));
            return;
        }
        let seed = self.node_charts.last().copied().unwrap_or(ChartKind::Cpu);
        let start = ChartKind::ALL
            .iter()
            .position(|kind| *kind == seed)
            .unwrap_or(0);
        let mut next = ChartKind::ALL[(start + 1) % ChartKind::ALL.len()];
        let mut tries = 0;
        while self.node_charts.contains(&next) && tries < ChartKind::ALL.len() {
            let index = ChartKind::ALL
                .iter()
                .position(|kind| *kind == next)
                .unwrap_or(0);
            next = ChartKind::ALL[(index + 1) % ChartKind::ALL.len()];
            tries += 1;
        }
        if self.node_charts.contains(&next) {
            self.flash("all charts already shown");
        } else {
            self.node_charts.push(next);
            self.clear_banner();
        }
    }

    fn remove_last_chart(&mut self) {
        if self.page == Page::Serve {
            self.flash("chart keys apply to the node and cluster pages");
            return;
        }
        if self.node_charts.len() <= 1 {
            self.flash("keep at least one chart");
            return;
        }
        self.node_charts.pop();
        self.clear_banner();
    }

    fn reset_charts(&mut self) {
        if self.page == Page::Serve {
            self.flash("chart keys apply to the node and cluster pages");
            return;
        }
        self.node_charts = ChartKind::DEFAULTS.to_vec();
        self.flash("charts reset to defaults");
    }

    fn toggle_chart(&mut self, kind: ChartKind) {
        if let Some(index) = self.node_charts.iter().position(|k| *k == kind) {
            if self.node_charts.len() <= 1 {
                self.flash("keep at least one chart");
                return;
            }
            self.node_charts.remove(index);
            self.clear_banner();
        } else if self.node_charts.len() >= MAX_CHARTS {
            self.flash(format!("page full — {MAX_CHARTS}/{MAX_CHARTS} charts"));
        } else {
            self.node_charts.push(kind);
            self.clear_banner();
        }
    }

    fn on_node_picker_key(&mut self, code: KeyCode) {
        use KeyCode::*;
        let len = self.config.nodes.len();
        match code {
            Esc | Char('n') => self.overlay = Overlay::None,
            Char('q') => self.quit = true,
            Up | Char('k') if len > 0 => {
                self.picker_cursor = (self.picker_cursor.min(len - 1) + len - 1) % len;
            }
            Down | Char('j') if len > 0 => {
                self.picker_cursor = (self.picker_cursor.min(len - 1) + 1) % len;
            }
            Char(' ') | Char('x') => {
                if let Some(node) = self.config.nodes.get(self.picker_cursor) {
                    let name = node.name.clone();
                    if !self.hidden_nodes.remove(&name) {
                        self.hidden_nodes.insert(name);
                    }
                }
            }
            Char('a') => {
                self.hidden_nodes.clear();
            }
            Enter => {
                let node = self.config.nodes.get(self.picker_cursor).cloned();
                if let Some(node) = node {
                    self.hidden_nodes.remove(&node.name);
                    if let Some(filter) = &self.cluster_filter {
                        if filter != node.cluster_name() {
                            self.cluster_filter = None;
                        }
                    }
                    let position = self
                        .visible_nodes()
                        .iter()
                        .position(|candidate| candidate.name == node.name);
                    if let Some(position) = position {
                        self.focused_node_idx = position;
                    }
                }
                self.overlay = Overlay::None;
            }
            _ => {}
        }
    }

    fn on_chart_picker_key(&mut self, code: KeyCode) {
        use KeyCode::*;
        let len = ChartKind::ALL.len();
        match code {
            Esc | Enter | Char('m') => self.overlay = Overlay::None,
            Char('q') => self.quit = true,
            Up | Char('k') => {
                self.picker_cursor = (self.picker_cursor.min(len - 1) + len - 1) % len;
            }
            Down | Char('j') => {
                self.picker_cursor = (self.picker_cursor.min(len - 1) + 1) % len;
            }
            Char(' ') | Char('x') => {
                if let Some(kind) = ChartKind::ALL.get(self.picker_cursor).copied() {
                    self.toggle_chart(kind);
                }
            }
            Char('c') => self.reset_charts(),
            _ => {}
        }
    }

    /// Handles one mouse event using hit regions from the last draw.
    pub fn on_mouse(&mut self, mouse: MouseEvent) {
        if self.overlay != Overlay::None {
            if let MouseEventKind::Down(_) = mouse.kind {
                self.overlay = Overlay::None;
            }
            return;
        }
        match mouse.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                let hit = self
                    .hits
                    .iter()
                    .find(|(rect, _)| {
                        mouse.column >= rect.x
                            && mouse.column < rect.x.saturating_add(rect.width)
                            && mouse.row >= rect.y
                            && mouse.row < rect.y.saturating_add(rect.height)
                    })
                    .map(|(_, hit)| hit.clone());
                match hit {
                    Some(Hit::Page(page)) => self.page = page,
                    Some(Hit::Node(name)) => {
                        let already = self
                            .focused_node()
                            .is_some_and(|node| node.name == name);
                        let position = self
                            .visible_nodes()
                            .iter()
                            .position(|node| node.name == name);
                        if let Some(position) = position {
                            self.focused_node_idx = position;
                        }
                        if already && self.page != Page::Node {
                            self.page = Page::Node;
                        }
                    }
                    None => {}
                }
            }
            MouseEventKind::ScrollDown => self.cycle_node(1),
            MouseEventKind::ScrollUp => self.cycle_node(-1),
            _ => {}
        }
    }
}

fn clamp_interval(secs: f64) -> f64 {
    if secs.is_finite() {
        secs.clamp(MIN_INTERVAL_SECS, MAX_INTERVAL_SECS)
    } else {
        DEFAULT_INTERVAL_SECS
    }
}

fn page_name(page: Page) -> &'static str {
    match page {
        Page::Cluster => "cluster",
        Page::Node => "node",
        Page::Serve => "serve",
    }
}

fn page_from_name(name: &str) -> Option<Page> {
    match name.trim().to_ascii_lowercase().as_str() {
        "cluster" => Some(Page::Cluster),
        "node" => Some(Page::Node),
        "serve" => Some(Page::Serve),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Persisted UI preferences
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(default)]
struct PersistedState {
    theme: Option<String>,
    page: Option<String>,
    cluster_view: Option<ClusterView>,
    window_secs: Option<u64>,
    gradient_fill: Option<bool>,
    cluster_filter: Option<String>,
    hidden_nodes: Vec<String>,
    node_charts: Option<Vec<ChartKind>>,
    focused_node: Option<String>,
    interval: Option<f64>,
}

impl PersistedState {
    fn capture(app: &AppState) -> Self {
        Self {
            theme: Some(app.theme_name.as_str().to_string()),
            page: Some(page_name(app.page).to_string()),
            cluster_view: Some(app.cluster_view),
            window_secs: Some(app.window_secs),
            gradient_fill: Some(app.gradient_fill),
            cluster_filter: app.cluster_filter.clone(),
            hidden_nodes: app.hidden_nodes.iter().cloned().collect(),
            node_charts: Some(app.node_charts.clone()),
            focused_node: app.focused_node().map(|node| node.name.clone()),
            interval: Some(app.interval),
        }
    }

    fn apply(self, app: &mut AppState) {
        if let Some(name) = self.theme.as_deref().and_then(ThemeName::from_name) {
            app.theme_name = name;
        }
        if let Some(page) = self.page.as_deref().and_then(page_from_name) {
            app.page = page;
        }
        if let Some(view) = self.cluster_view {
            app.cluster_view = view;
        }
        if let Some(window) = self.window_secs {
            if WINDOWS.contains(&window) {
                app.window_secs = window;
            }
        }
        if let Some(gradient) = self.gradient_fill {
            app.gradient_fill = gradient;
        }
        let clusters = app.config.clusters();
        app.cluster_filter = self
            .cluster_filter
            .filter(|cluster| clusters.contains(cluster));
        app.hidden_nodes = self.hidden_nodes.into_iter().collect();
        if let Some(mut charts) = self.node_charts {
            charts.truncate(MAX_CHARTS);
            if !charts.is_empty() {
                app.node_charts = charts;
            }
        }
        if let Some(name) = self.focused_node.as_deref() {
            app.focus_node_by_name(name);
        }
        if let Some(interval) = self.interval {
            if interval.is_finite() {
                app.interval = clamp_interval(interval);
            }
        }
    }
}

fn persisted_state_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join(".config")
            .join("superalloy")
            .join("top_state.json"),
    )
}

fn load_state_from(path: &Path) -> Option<PersistedState> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn save_state_to(path: &Path, state: &PersistedState) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(state)?;
    std::fs::write(path, text)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Options for launching the `superalloy pyro` TUI or one-shot snapshot.
#[derive(Debug, Clone)]
pub struct TopOptions {
    pub config_path: Option<PathBuf>,
    /// Serving metrics base URL used for zero-config local polling.
    pub metrics_url: String,
    pub interval: Option<f64>,
    pub cluster: Option<String>,
    pub theme: Option<String>,
    /// Default: Serve for single-node zero-config, Cluster for multi-node.
    pub initial_page: Option<Page>,
    pub once: bool,
    pub json: bool,
    pub fresh: bool,
    pub no_mouse: bool,
}

impl Default for TopOptions {
    fn default() -> Self {
        Self {
            config_path: None,
            metrics_url: crate::config::AUTO_METRICS_URL.to_string(),
            interval: None,
            cluster: None,
            theme: None,
            initial_page: None,
            once: false,
            json: false,
            fresh: false,
            no_mouse: false,
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Poll every configured node once and render a clean text or JSON snapshot.
///
/// The snapshot is returned as a string ready to print; with `opts.json` it is
/// pretty-printed JSON from [`serving::snapshot_json`], otherwise a compact
/// human-readable table of nodes and serving groups.
pub fn run_once(opts: TopOptions) -> anyhow::Result<String> {
    let (mut config, _path) =
        TopConfig::load(opts.config_path.as_deref(), &opts.metrics_url, opts.interval)?;
    if let Some(interval) = opts.interval {
        config.interval = clamp_interval(interval);
    }
    if let Some(cluster) = opts.cluster.as_deref() {
        let clusters = config.clusters();
        if !clusters.iter().any(|c| c == cluster) {
            bail!(
                "no cluster named {cluster:?} (have: {})",
                clusters.join(", ")
            );
        }
        config
            .nodes
            .retain(|node| node.cluster_name() == cluster);
    }
    let start = Instant::now();
    let results = poll_nodes_parallel(&config.nodes, start);
    let mut cluster = ClusterHistory::new();
    let names: Vec<String> = config.nodes.iter().map(|n| n.name.clone()).collect();
    cluster.ensure_nodes(&names);
    for (name, result) in results {
        match result {
            Ok(sample) => cluster.push_sample(name, sample),
            Err(err) => cluster.push_error(name, format!("{err:#}")),
        }
    }
    let now = unix_now();
    if opts.json {
        render_once_json(&cluster, &config.nodes, config.interval, now)
    } else {
        Ok(render_once_text(&cluster, &config.nodes, config.interval, now))
    }
}

fn poll_nodes_parallel(
    nodes: &[NodeConfig],
    start: Instant,
) -> Vec<(String, anyhow::Result<Sample>)> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = nodes
            .iter()
            .cloned()
            .map(|node| scope.spawn(move || poll_node_once(&node, start)))
            .collect();
        nodes
            .iter()
            .zip(handles)
            .map(|(node, handle)| {
                let result = handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow!("poll thread panicked")));
                (node.name.clone(), result)
            })
            .collect()
    })
}

fn render_once_json(
    cluster: &ClusterHistory,
    nodes: &[NodeConfig],
    interval: f64,
    now_unix: u64,
) -> anyhow::Result<String> {
    let snapshot = serving::snapshot_json(cluster, nodes, interval, now_unix);
    let mut text = serde_json::to_string_pretty(&snapshot)?;
    text.push('\n');
    Ok(text)
}

fn health_label(health: &Health) -> String {
    match health {
        Health::Connecting => "connecting".to_string(),
        Health::Ok => "ok".to_string(),
        Health::Stale(age) => format!("stale {age}s"),
        Health::Down(_) => "down".to_string(),
    }
}

fn render_once_text(
    cluster: &ClusterHistory,
    nodes: &[NodeConfig],
    interval: f64,
    now_unix: u64,
) -> String {
    let mut live = 0usize;
    let mut stale = 0usize;
    let mut down = 0usize;
    for node in nodes {
        let health = cluster
            .node(&node.name)
            .map(|h| h.health(now_unix, interval, false))
            .unwrap_or(Health::Connecting);
        match health {
            Health::Ok => live += 1,
            Health::Stale(_) => stale += 1,
            Health::Down(_) => down += 1,
            Health::Connecting => {}
        }
    }
    let mut out = String::new();
    out.push_str(&format!(
        "superalloy pyro · snapshot · {} node{} · {live} live · {stale} stale · {down} down\n\n",
        nodes.len(),
        if nodes.len() == 1 { "" } else { "s" }
    ));

    let name_w = nodes
        .iter()
        .map(|n| n.name.chars().count())
        .max()
        .unwrap_or(4)
        .clamp(4, 18);
    let cluster_w = nodes
        .iter()
        .map(|n| n.cluster_name().chars().count())
        .max()
        .unwrap_or(5)
        .clamp(5, 14);
    let node_header = format!(
        "  {:<name_w$}  {:<cluster_w$}  {:<11} {:>5}  {:>19}  {:>5}  {:>9}  {:>9}  {:>10}  {:>10}",
        "node", "cluster", "health", "gpu", "uma", "cpu", "decode", "prefill", "net ↓", "net ↑"
    );
    out.push_str("nodes:\n");
    out.push_str(&node_header);
    out.push('\n');
    for node in nodes {
        let health = cluster
            .node(&node.name)
            .map(|h| h.health(now_unix, interval, false))
            .unwrap_or(Health::Connecting);
        let latest = cluster.node(&node.name).and_then(|h| h.latest());
        let (gpu, uma, cpu, decode, prefill, rx, tx) = match latest {
            Some((sample, derived)) => (
                fmt_opt_pct(Some(derived.gpu_util_pct)),
                format!(
                    "{} / {}",
                    fmt_bytes(sample.memory.used_bytes as f64),
                    fmt_bytes(sample.memory.total_bytes as f64)
                ),
                fmt_opt_pct(Some(derived.cpu_pct)),
                if derived.serving {
                    format!("{}/s", crate::graph::fmt_rate_short(derived.decode_smooth_5s))
                } else {
                    "—".to_string()
                },
                if derived.serving {
                    format!(
                        "{}/s",
                        crate::graph::fmt_rate_short(derived.prefill_smooth_5s)
                    )
                } else {
                    "—".to_string()
                },
                crate::graph::fmt_bytes_per_sec(derived.net_rx_bps),
                crate::graph::fmt_bytes_per_sec(derived.net_tx_bps),
            ),
            None => (
                "—".to_string(),
                "—".to_string(),
                "—".to_string(),
                "—".to_string(),
                "—".to_string(),
                "—".to_string(),
                "—".to_string(),
            ),
        };
        out.push_str(&format!(
            "  {:<name_w$}  {:<cluster_w$}  {:<11} {:>5}  {:>19}  {:>5}  {:>9}  {:>9}  {:>10}  {:>10}\n",
            node.name,
            node.cluster_name(),
            health_label(&health),
            gpu,
            uma,
            cpu,
            decode,
            prefill,
            rx,
            tx,
        ));
    }

    let groups = serving::summaries(cluster, nodes, interval, now_unix, false);
    out.push('\n');
    out.push_str("groups:\n");
    let group_w = groups
        .iter()
        .map(|g| g.name.chars().count())
        .max()
        .unwrap_or(5)
        .clamp(5, 14);
    let model_w = groups
        .iter()
        .map(|g| {
            g.model
                .as_deref()
                .map(|m| m.rsplit('/').next().unwrap_or(m).chars().count())
                .unwrap_or(1)
        })
        .max()
        .unwrap_or(5)
        .clamp(5, 24);
    out.push_str(&format!(
        "  {:<group_w$}  {:<8}  {:<model_w$}  {:>5}  {:>9}  {:>9}  {:>6}  {:>6}  {:>5}  {:>6}  {:>9}  {:>9}  {:>9}  {:>9}\n",
        "group", "state", "model", "ranks", "prefill", "decode", "active", "queued", "kv",
        "accept", "ttft p50", "ttft p95", "tpot p50", "tpot p95"
    ));
    for group in &groups {
        let state = format!("{} {}", group_state_glyph(group), group.state().text());
        let model = group
            .model
            .as_deref()
            .map(|m| m.rsplit('/').next().unwrap_or(m))
            .unwrap_or("—")
            .to_string();
        let accept = group
            .spec_accept_per_step
            .filter(|v| v.is_finite())
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "—".to_string());
        let poisoned = if group.poisoned { "  ⚠ poisoned" } else { "" };
        out.push_str(&format!(
            "  {:<group_w$}  {:<8}  {:<model_w$}  {:>5}  {:>9}  {:>9}  {:>6}  {:>6}  {:>5}  {:>6}  {:>9}  {:>9}  {:>9}  {:>9}{}\n",
            group.name,
            state,
            model,
            format!("{}/{}", group.live_ranks(), group.total_ranks()),
            format!("{}/s", crate::graph::fmt_rate_short(group.prefill_smooth)),
            format!("{}/s", crate::graph::fmt_rate_short(group.decode_smooth)),
            group.active,
            group.queued,
            fmt_opt_pct(group.kv_pct),
            accept,
            fmt_latency_ms(group.ttft_p50_ms),
            fmt_latency_ms(group.ttft_p95_ms),
            fmt_latency_ms(group.tpot_p50_ms),
            fmt_latency_ms(group.tpot_p95_ms),
            poisoned,
        ));
        if let Some(lat) = group.lattice.as_ref().filter(|l| l.world_size > 1) {
            let avg = lat
                .collective_avg_us
                .map(|v| format!("{v:.0} µs/op"))
                .unwrap_or_else(|| "—".to_string());
            let max = lat
                .collective_max_us
                .map(|v| format!(" (max {v:.0} µs)"))
                .unwrap_or_default();
            out.push_str(&format!(
                "    lattice: TP{} r{} · {} rails · {} QPs · {:.2} Gb/s · {avg}{max} · {} ops · {} Metal MRs\n",
                lat.world_size,
                lat.rank,
                lat.rails_active,
                lat.qps_active,
                lat.collective_gbps,
                lat.collectives_total,
                lat.pinned_metal_regions,
            ));
        }
    }
    out
}

fn group_state_glyph(group: &GroupSummary) -> &'static str {
    match group.state() {
        serving::GroupState::Live if group.serving_ranks() > 0 => "●",
        serving::GroupState::Live => "○",
        serving::GroupState::Partial(..) => "◐",
        serving::GroupState::Down => "✕",
    }
}

// ---------------------------------------------------------------------------
// TUI runner
// ---------------------------------------------------------------------------

fn restore_terminal() {
    let _ = disable_raw_mode();
    let _ = crossterm::execute!(
        io::stdout(),
        DisableMouseCapture,
        LeaveAlternateScreen,
        Show
    );
}

struct TermGuard;

impl Drop for TermGuard {
    fn drop(&mut self) {
        restore_terminal();
    }
}

/// Run the interactive full-screen TUI until quit (`q` / `Ctrl-C`).
pub fn run_tui(opts: TopOptions) -> anyhow::Result<()> {
    let (mut config, config_path) =
        TopConfig::load(opts.config_path.as_deref(), &opts.metrics_url, opts.interval)?;
    if let Some(interval) = opts.interval {
        config.interval = clamp_interval(interval);
    }
    let theme_override = match opts.theme.as_deref() {
        Some(name) => Some(
            ThemeName::from_name(name)
                .ok_or_else(|| anyhow!("unknown theme {name:?}; expected one of {}", THEMES.join(", ")))?,
        ),
        None => None,
    };
    if let Some(cluster) = opts.cluster.as_deref() {
        let clusters = config.clusters();
        if !clusters.iter().any(|c| c == cluster) {
            bail!(
                "no cluster named {cluster:?} (have: {})",
                clusters.join(", ")
            );
        }
    }

    let mut app = AppState::new(config, config_path.clone());
    if !opts.fresh {
        app.load_saved_prefs();
    }
    if let Some(theme) = theme_override {
        app.theme_name = theme;
    }
    if let Some(interval) = opts.interval {
        app.interval = clamp_interval(interval);
        app.config.interval = app.interval;
    }
    if let Some(cluster) = opts.cluster.clone() {
        app.cluster_filter = Some(cluster);
        app.focused_node_idx = 0;
    }
    if let Some(page) = opts.initial_page {
        app.page = page;
    }

    let (tx, rx) = mpsc::channel();
    let mut pool = PollerPool::new(app.config.nodes.clone(), tx, app.interval);

    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore_terminal();
        default_hook(info);
    }));
    enable_raw_mode()?;
    let _guard = TermGuard;
    crossterm::execute!(io::stdout(), EnterAlternateScreen)?;
    if !opts.no_mouse {
        crossterm::execute!(io::stdout(), EnableMouseCapture)?;
    }
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;

    let mut cfg_mtime = config_path.as_deref().and_then(file_mtime);
    let mut last_cfg_check = Instant::now();
    let frame = Duration::from_millis(200);

    while !app.quit {
        while let Ok(event) = rx.try_recv() {
            app.on_poll_event(event);
        }
        pool.set_paused(app.paused);
        pool.set_interval_secs(app.interval);
        let now = unix_now();
        terminal.draw(|frame| {
            let area = frame.area();
            let buf = frame.buffer_mut();
            ui::draw(buf, area, &mut app, now);
        })?;

        let deadline = Instant::now() + frame;
        let mut timeout = frame;
        while event::poll(timeout)? {
            match event::read()? {
                Event::Key(key) if key.kind == KeyEventKind::Press => app.on_key(key),
                Event::Mouse(mouse) => app.on_mouse(mouse),
                Event::Resize(..) => {}
                _ => {}
            }
            if app.quit {
                break;
            }
            timeout = Duration::ZERO;
            if Instant::now() >= deadline {
                break;
            }
        }

        if let Some(path) = config_path.as_deref() {
            if last_cfg_check.elapsed() >= Duration::from_secs(1) {
                last_cfg_check = Instant::now();
                let mtime = file_mtime(path);
                if mtime != cfg_mtime {
                    cfg_mtime = mtime;
                    match TopConfig::load_from(path) {
                        Ok(new_config) => {
                            let (added, removed) = app.apply_config(
                                new_config,
                                opts.interval.is_some(),
                                opts.cluster.as_deref(),
                            );
                            pool.reconfigure(app.config.nodes.clone());
                            app.flash(format!(
                                "config reloaded — {} nodes (+{added} −{removed})",
                                app.config.nodes.len()
                            ));
                        }
                        Err(err) => {
                            app.flash(format!("config error, keeping previous: {err:#}"));
                        }
                    }
                }
            }
        }
    }

    pool.stop();
    if !opts.fresh {
        app.save_prefs();
    }
    drop(terminal);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::{CpuSample, ServeSample, UmaMemory};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};
    use ratatui::layout::Rect;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn node(name: &str, cluster: Option<&str>) -> NodeConfig {
        NodeConfig {
            name: name.to_string(),
            host: None,
            user: None,
            port: None,
            identity: None,
            cluster: cluster.map(str::to_string),
            metrics_url: None,
        }
    }

    fn config(nodes: Vec<NodeConfig>) -> TopConfig {
        TopConfig {
            interval: 1.0,
            theme: None,
            alerts: Default::default(),
            nodes,
        }
    }

    fn three_node_config() -> TopConfig {
        config(vec![
            node("local", Some("local")),
            node("studio-r0", Some("studio")),
            node("studio-r1", Some("studio")),
        ])
    }

    fn serving_sample(unix: u64, mono_ms: u64, tick: u64) -> Sample {
        let mut s = Sample {
            timestamp_unix: unix,
            monotonic_ms: mono_ms,
            cpu: CpuSample {
                aggregate_pct: 25.0,
                load_avg: (1.0, 1.0, 1.0),
                logical_cpus: 8,
                ..CpuSample::default()
            },
            memory: UmaMemory {
                total_bytes: 64 * 1024 * 1024 * 1024,
                used_bytes: 32 * 1024 * 1024 * 1024,
                ..UmaMemory::default()
            },
            ..Sample::default()
        };
        s.serve = Some(ServeSample {
            stack: "superalloy".to_string(),
            model: Some("demo-model".to_string()),
            active_requests: 1,
            queued_requests: tick % 2,
            completed_requests_total: tick * 2,
            prefill_tokens_total: tick * 800,
            decode_tokens_total: tick * 100,
            kv_pages_used: 10,
            kv_pages_total: 100,
            kv_used_bytes: 1024 * 1024 * 1024,
            kv_occupancy_pct: Some(10.0),
            prefix_hits_total: tick * 20,
            prefix_misses_total: tick * 5,
            ttft_buckets: vec![(0.1, tick), (0.5, tick * 2), (f64::INFINITY, tick * 2)],
            tpot_buckets: vec![(0.01, tick), (0.05, tick * 2), (f64::INFINITY, tick * 2)],
            ..ServeSample::default()
        });
        s
    }

    #[test]
    fn public_api_is_reexported_at_crate_root() {
        let _: fn(TopOptions) -> anyhow::Result<()> = crate::run_tui;
        let _: fn(TopOptions) -> anyhow::Result<String> = crate::run_once;
        let page: crate::Page = Page::Serve;
        assert_eq!(page.label(), "Serve");
        let view: crate::ClusterView = ClusterView::Panels;
        assert_eq!(view.label(), "panels");
        let state: crate::AppState = AppState::new(three_node_config(), None);
        assert_eq!(state.page, Page::Cluster);
        let opts: crate::TopOptions = TopOptions::default();
        assert_eq!(opts.initial_page, None);
    }

    #[test]
    fn defaults_follow_zero_config_and_task_defaults() {
        let opts = TopOptions::default();
        assert_eq!(opts.metrics_url, crate::config::AUTO_METRICS_URL);
        assert!(opts.interval.is_none());
        assert!(opts.cluster.is_none());
        assert!(opts.theme.is_none());
        assert!(opts.initial_page.is_none());
        assert!(!opts.once && !opts.json && !opts.fresh && !opts.no_mouse);

        let single = AppState::new(
            TopConfig::local_default("http://127.0.0.1:8080".into(), 1.0),
            None,
        );
        assert_eq!(single.page, Page::Serve);
        assert!(single.gradient_fill);
        assert_eq!(single.window_secs, 300);
        assert_eq!(single.theme_name, ThemeName::default());
        assert_eq!(single.node_charts, ChartKind::DEFAULTS.to_vec());
        assert_eq!(single.overlay, Overlay::None);
        assert_eq!(single.focused_node_idx, 0);
        assert!(!single.paused);
        assert_eq!(
            single.visible_nodes().iter().map(|n| n.name.as_str()).collect::<Vec<_>>(),
            vec!["local"]
        );

        let multi = AppState::new(three_node_config(), None);
        assert_eq!(multi.page, Page::Cluster);
    }

    #[test]
    fn keyboard_navigation_pages_and_overlays() {
        let mut app = AppState::new(three_node_config(), None);
        assert_eq!(app.page, Page::Cluster);

        app.on_key(key(KeyCode::Char('3')));
        assert_eq!(app.page, Page::Serve);
        app.on_key(key(KeyCode::Char('2')));
        assert_eq!(app.page, Page::Node);
        app.on_key(key(KeyCode::Char('1')));
        assert_eq!(app.page, Page::Cluster);

        // Enter drills Cluster -> Node -> Serve -> Node, Esc returns to Cluster.
        app.on_key(key(KeyCode::Enter));
        assert_eq!(app.page, Page::Node);
        app.on_key(key(KeyCode::Enter));
        assert_eq!(app.page, Page::Serve);
        app.on_key(key(KeyCode::Enter));
        assert_eq!(app.page, Page::Node);
        app.on_key(key(KeyCode::Esc));
        assert_eq!(app.page, Page::Cluster);
        app.on_key(key(KeyCode::Esc));
        assert!(app.quit);

        // Ctrl-C quits from anywhere.
        let mut app = AppState::new(three_node_config(), None);
        app.on_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert!(app.quit);

        // q quits.
        let mut app = AppState::new(three_node_config(), None);
        app.on_key(key(KeyCode::Char('q')));
        assert!(app.quit);
    }

    #[test]
    fn keyboard_cycles_nodes_groups_view_windows_themes_and_interval() {
        let mut app = AppState::new(three_node_config(), None);
        // Cluster page: tab cycles nodes.
        assert_eq!(app.focused_node().unwrap().name, "local");
        app.on_key(key(KeyCode::Tab));
        assert_eq!(app.focused_node().unwrap().name, "studio-r0");
        app.on_key(key(KeyCode::Down));
        assert_eq!(app.focused_node().unwrap().name, "studio-r1");
        app.on_key(key(KeyCode::Up));
        assert_eq!(app.focused_node().unwrap().name, "studio-r0");
        app.on_key(key(KeyCode::Char('j')));
        assert_eq!(app.focused_node().unwrap().name, "studio-r1");
        app.on_key(key(KeyCode::BackTab));
        assert_eq!(app.focused_node().unwrap().name, "studio-r0");

        // Serve page: tab cycles groups (local -> studio -> local).
        app.page = Page::Serve;
        app.focused_node_idx = 0;
        assert_eq!(app.focused_node().unwrap().cluster_name(), "local");
        app.on_key(key(KeyCode::Tab));
        assert_eq!(app.focused_node().unwrap().cluster_name(), "studio");
        app.on_key(key(KeyCode::BackTab));
        assert_eq!(app.focused_node().unwrap().cluster_name(), "local");

        // v cycles cluster view and returns to Cluster page.
        app.on_key(key(KeyCode::Char('v')));
        assert_eq!(app.page, Page::Cluster);
        assert_eq!(app.cluster_view, ClusterView::Table);
        app.on_key(key(KeyCode::Char('v')));
        assert_eq!(app.cluster_view, ClusterView::Compare);
        app.on_key(key(KeyCode::Char('v')));
        assert_eq!(app.cluster_view, ClusterView::Panels);

        // w / W cycle windows 60s -> 5m -> 15m.
        assert_eq!(app.window_secs, 300);
        app.on_key(key(KeyCode::Char('w')));
        assert_eq!(app.window_secs, 900);
        app.on_key(key(KeyCode::Char('w')));
        assert_eq!(app.window_secs, 60);
        app.on_key(key(KeyCode::Char('W')));
        assert_eq!(app.window_secs, 900);
        assert_eq!(app.window_label(), "15m");

        // t / T cycle themes.
        let first = app.theme_name;
        app.on_key(key(KeyCode::Char('t')));
        assert_eq!(app.theme_name, first.next());
        app.on_key(key(KeyCode::Char('T')));
        assert_eq!(app.theme_name, first);

        // G toggles gradient fill.
        assert!(app.gradient_fill);
        app.on_key(key(KeyCode::Char('G')));
        assert!(!app.gradient_fill);
        app.on_key(key(KeyCode::Char('G')));
        assert!(app.gradient_fill);

        // space pauses and resumes.
        app.on_key(key(KeyCode::Char(' ')));
        assert!(app.paused);
        app.on_key(key(KeyCode::Char(' ')));
        assert!(!app.paused);

        // + / - step the poll interval within 0.5..=10.
        app.on_key(key(KeyCode::Char('+')));
        assert_eq!(app.interval, 2.0);
        app.on_key(key(KeyCode::Char('+')));
        assert_eq!(app.interval, 3.0);
        app.on_key(key(KeyCode::Char('+')));
        assert_eq!(app.interval, 5.0);
        for _ in 0..5 {
            app.on_key(key(KeyCode::Char('+')));
        }
        assert_eq!(app.interval, 10.0);
        for _ in 0..10 {
            app.on_key(key(KeyCode::Char('-')));
        }
        assert_eq!(app.interval, 0.5);
        app.on_key(key(KeyCode::Char('+')));
        assert_eq!(app.interval, 1.0);
        app.on_key(key(KeyCode::Char('=')));
        assert_eq!(app.interval, 2.0);
        app.on_key(key(KeyCode::Char('_')));
        assert_eq!(app.interval, 1.0);
    }

    #[test]
    fn keyboard_cycles_cluster_filter_and_hidden_nodes() {
        let mut app = AppState::new(three_node_config(), None);
        assert!(app.cluster_filter.is_none());
        app.on_key(key(KeyCode::Char('g')));
        assert_eq!(app.cluster_filter.as_deref(), Some("local"));
        assert_eq!(app.visible_nodes().len(), 1);
        app.on_key(key(KeyCode::Char('g')));
        assert_eq!(app.cluster_filter.as_deref(), Some("studio"));
        assert_eq!(app.visible_nodes().len(), 2);
        app.on_key(key(KeyCode::Char('g')));
        assert!(app.cluster_filter.is_none());
        assert_eq!(app.visible_nodes().len(), 3);

        // Node picker: toggle hidden, show all, focus on enter.
        app.on_key(key(KeyCode::Char('n')));
        assert_eq!(app.overlay, Overlay::NodePicker);
        assert_eq!(app.picker_cursor, 0);
        app.on_key(key(KeyCode::Down));
        assert_eq!(app.picker_cursor, 1);
        app.on_key(key(KeyCode::Char(' ')));
        assert!(app.hidden_nodes.contains("studio-r0"));
        app.on_key(key(KeyCode::Char(' ')));
        assert!(!app.hidden_nodes.contains("studio-r0"));
        app.on_key(key(KeyCode::Char(' ')));
        assert!(app.hidden_nodes.contains("studio-r0"));
        assert_eq!(app.visible_nodes().len(), 2);
        app.on_key(key(KeyCode::Char('a')));
        assert!(app.hidden_nodes.is_empty());
        app.on_key(key(KeyCode::Down));
        app.on_key(key(KeyCode::Enter));
        assert_eq!(app.overlay, Overlay::None);
        assert_eq!(app.focused_node().unwrap().name, "studio-r1");

        // Esc closes the picker without changing focus.
        app.on_key(key(KeyCode::Char('n')));
        app.on_key(key(KeyCode::Esc));
        assert_eq!(app.overlay, Overlay::None);

        // Enter from picker clears a conflicting cluster filter.
        app.cluster_filter = Some("local".to_string());
        app.on_key(key(KeyCode::Char('n')));
        app.on_key(key(KeyCode::Down));
        app.on_key(key(KeyCode::Down));
        app.on_key(key(KeyCode::Enter));
        assert!(app.cluster_filter.is_none());
        assert_eq!(app.focused_node().unwrap().name, "studio-r1");
    }

    #[test]
    fn chart_picker_add_remove_reset_and_help_overlay() {
        let mut app = AppState::new(three_node_config(), None);
        app.page = Page::Node;
        assert_eq!(app.node_charts, ChartKind::DEFAULTS.to_vec());

        // r refuses to leave zero charts, e adds the next kind, c resets.
        app.on_key(key(KeyCode::Char('r')));
        assert_eq!(app.node_charts.len(), 2);
        app.on_key(key(KeyCode::Char('r')));
        assert_eq!(app.node_charts.len(), 1);
        app.on_key(key(KeyCode::Char('r')));
        assert_eq!(app.node_charts.len(), 1);
        app.on_key(key(KeyCode::Char('c')));
        assert_eq!(app.node_charts, ChartKind::DEFAULTS.to_vec());
        app.on_key(key(KeyCode::Char('e')));
        assert_eq!(app.node_charts.len(), 3);
        app.on_key(key(KeyCode::Char('e')));
        assert_eq!(app.node_charts.len(), 3);
        // Remaining choices are not duplicated.
        assert_eq!(
            app.node_charts.iter().collect::<BTreeSet<_>>().len(),
            app.node_charts.len()
        );

        // m opens chart picker on node page, toggles with space, c resets.
        app.on_key(key(KeyCode::Char('m')));
        assert_eq!(app.overlay, Overlay::ChartPicker);
        app.on_key(key(KeyCode::Down));
        app.on_key(key(KeyCode::Char(' ')));
        assert_eq!(app.overlay, Overlay::ChartPicker);
        app.on_key(key(KeyCode::Char('c')));
        assert_eq!(app.node_charts, ChartKind::DEFAULTS.to_vec());
        app.on_key(key(KeyCode::Enter));
        assert_eq!(app.overlay, Overlay::None);

        // Serve page refuses chart keys.
        app.page = Page::Serve;
        app.on_key(key(KeyCode::Char('m')));
        assert_eq!(app.overlay, Overlay::None);
        app.on_key(key(KeyCode::Char('e')));
        app.on_key(key(KeyCode::Char('r')));
        app.on_key(key(KeyCode::Char('c')));
        assert_eq!(app.node_charts, ChartKind::DEFAULTS.to_vec());

        // Help opens with ?, closes with ?, Esc, or Enter.
        app.on_key(key(KeyCode::Char('?')));
        assert_eq!(app.overlay, Overlay::Help);
        app.on_key(key(KeyCode::Char('?')));
        assert_eq!(app.overlay, Overlay::None);
        app.on_key(key(KeyCode::Char('?')));
        app.on_key(key(KeyCode::Esc));
        assert_eq!(app.overlay, Overlay::None);
        app.on_key(key(KeyCode::Char('?')));
        app.on_key(key(KeyCode::Enter));
        assert_eq!(app.overlay, Overlay::None);

        // Toggle in chart picker removes existing kind and can hit the cap.
        app.page = Page::Node;
        app.on_key(key(KeyCode::Char('m')));
        app.picker_cursor = 0;
        app.on_key(key(KeyCode::Char(' '))); // removes CPU -> 2 charts
        assert!(!app.node_charts.contains(&ChartKind::Cpu));
        app.picker_cursor = 5; // KV
        app.on_key(key(KeyCode::Char(' ')));
        assert!(app.node_charts.contains(&ChartKind::Kv));
        assert_eq!(app.node_charts.len(), 3);
        app.picker_cursor = 6; // NET, capped
        app.on_key(key(KeyCode::Char(' ')));
        assert!(!app.node_charts.contains(&ChartKind::Net));
        assert_eq!(app.node_charts.len(), 3);
    }

    #[test]
    fn mouse_clicks_tabs_and_scrolls_focus() {
        let mut app = AppState::new(three_node_config(), None);
        app.hits = vec![
            (
                Rect {
                    x: 0,
                    y: 0,
                    width: 10,
                    height: 1,
                },
                Hit::Page(Page::Serve),
            ),
            (
                Rect {
                    x: 10,
                    y: 0,
                    width: 10,
                    height: 1,
                },
                Hit::Page(Page::Node),
            ),
            (
                Rect {
                    x: 2,
                    y: 5,
                    width: 20,
                    height: 1,
                },
                Hit::Node("studio-r1".to_string()),
            ),
        ];
        let click = |column: u16, row: u16| MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column,
            row,
            modifiers: KeyModifiers::NONE,
        };
        app.on_mouse(click(3, 0));
        assert_eq!(app.page, Page::Serve);
        app.on_mouse(click(12, 0));
        assert_eq!(app.page, Page::Node);

        // Clicking a node focuses it; clicking again opens the Node page.
        app.page = Page::Cluster;
        app.on_mouse(click(4, 5));
        assert_eq!(app.page, Page::Cluster);
        assert_eq!(app.focused_node().unwrap().name, "studio-r1");
        app.on_mouse(click(4, 5));
        assert_eq!(app.page, Page::Node);

        // Scroll wheel cycles focused node.
        let scroll = |kind| MouseEvent {
            kind,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        };
        app.page = Page::Cluster;
        app.focused_node_idx = 0;
        app.on_mouse(scroll(MouseEventKind::ScrollDown));
        assert_eq!(app.focused_node().unwrap().name, "studio-r0");
        app.on_mouse(scroll(MouseEventKind::ScrollUp));
        assert_eq!(app.focused_node().unwrap().name, "local");

        // Clicking dismisses an open overlay first.
        app.overlay = Overlay::Help;
        app.on_mouse(click(3, 0));
        assert_eq!(app.overlay, Overlay::None);
        assert_eq!(app.page, Page::Cluster);
    }

    #[test]
    fn poll_events_update_history_and_health() {
        let mut app = AppState::new(three_node_config(), None);
        app.on_poll_event(PollEvent::Sample {
            node: "local".to_string(),
            sample: serving_sample(1000, 0, 0),
        });
        app.on_poll_event(PollEvent::Sample {
            node: "local".to_string(),
            sample: serving_sample(1001, 1000, 1),
        });
        app.on_poll_event(PollEvent::Error {
            node: "studio-r0".to_string(),
            error: "ssh timeout".to_string(),
        });
        assert_eq!(app.health_of("local", 1001), Health::Ok);
        assert_eq!(
            app.health_of("studio-r0", 1001),
            Health::Down("ssh timeout".to_string())
        );
        assert_eq!(app.health_of("studio-r1", 1001), Health::Connecting);
        let derived = app.cluster_history.node("local").unwrap().latest().unwrap().1;
        assert_eq!(derived.prefill_raw, 800.0);
        assert_eq!(derived.decode_raw, 100.0);

        // Paused keeps good data live past the stale threshold.
        assert!(matches!(app.health_of("local", 50_000), Health::Stale(_)));
        app.paused = true;
        assert_eq!(app.health_of("local", 50_000), Health::Ok);
    }

    #[test]
    fn persisted_state_roundtrips_and_applies() {
        let mut app = AppState::new(three_node_config(), None);
        app.page = Page::Node;
        app.cluster_view = ClusterView::Compare;
        app.theme_name = ThemeName::Nord;
        app.gradient_fill = false;
        app.window_secs = 900;
        app.cluster_filter = Some("studio".to_string());
        app.hidden_nodes.insert("studio-r0".to_string());
        app.node_charts = vec![ChartKind::Decode, ChartKind::Net];
        app.focused_node_idx = 0;
        app.interval = 2.5;

        let persisted = PersistedState::capture(&app);
        let path = std::env::temp_dir().join(format!(
            "pyrometer-top-state-{}-{}.json",
            std::process::id(),
            unix_now()
        ));
        save_state_to(&path, &persisted).expect("save state");
        let loaded = load_state_from(&path).expect("load state");
        let _ = std::fs::remove_file(&path);

        let mut restored = AppState::new(three_node_config(), None);
        restored.page = Page::Cluster;
        loaded.apply(&mut restored);
        assert_eq!(restored.page, Page::Node);
        assert_eq!(restored.cluster_view, ClusterView::Compare);
        assert_eq!(restored.theme_name, ThemeName::Nord);
        assert!(!restored.gradient_fill);
        assert_eq!(restored.window_secs, 900);
        assert_eq!(restored.cluster_filter.as_deref(), Some("studio"));
        assert!(restored.hidden_nodes.contains("studio-r0"));
        assert_eq!(restored.interval, 2.5);
        // Focused node was under a filter where it became hidden, so it falls
        // back gracefully instead of panicking.
        assert!(restored.focused_node().is_some());

        // Corrupt or missing files return None without error.
        let missing = std::env::temp_dir().join("pyrometer-top-state-missing.json");
        assert!(load_state_from(&missing).is_none());
        let corrupt = std::env::temp_dir().join(format!(
            "pyrometer-top-state-corrupt-{}.json",
            std::process::id()
        ));
        std::fs::write(&corrupt, "not json").unwrap();
        assert!(load_state_from(&corrupt).is_none());
        let _ = std::fs::remove_file(&corrupt);

        // Invalid values in a state file are ignored.
        let bad: PersistedState = serde_json::from_str(
            r#"{"window_secs": 123, "page": "bogus", "theme": "nope", "interval": 999.0, "node_charts": []}"#,
        )
        .unwrap();
        let mut fallback = AppState::new(three_node_config(), None);
        bad.apply(&mut fallback);
        assert_eq!(fallback.window_secs, 300);
        assert_eq!(fallback.page, Page::Cluster);
        assert_eq!(fallback.interval, 10.0);
        assert_eq!(fallback.node_charts, ChartKind::DEFAULTS.to_vec());
    }

    #[test]
    fn config_reload_applies_nodes_filters_and_interval() {
        let mut app = AppState::new(three_node_config(), None);
        app.cluster_filter = Some("local".to_string());
        app.interval = 1.0;
        app.on_poll_event(PollEvent::Sample {
            node: "studio-r0".to_string(),
            sample: serving_sample(1000, 0, 0),
        });
        let new_config = config(vec![
            node("local", Some("local")),
            node("studio-r1", Some("studio")),
            node("lab-01", Some("lab")),
        ]);
        let (added, removed) = app.apply_config(new_config, false, None);
        assert_eq!(added, 1);
        assert_eq!(removed, 1);
        assert_eq!(app.config.nodes.len(), 3);
        assert!(app.cluster_history.node("studio-r0").is_none());
        assert!(app.cluster_history.node("studio-r1").is_some());
        assert!(app.cluster_history.node("lab-01").is_some());
        assert_eq!(app.cluster_filter.as_deref(), Some("local"));
        assert_eq!(app.interval, 1.0);

        // Removing the filtered cluster clears the filter; CLI interval wins.
        let mut shrunk = config(vec![node("solo", Some("solo"))]);
        shrunk.interval = 5.0;
        let (added, removed) = app.apply_config(shrunk, true, None);
        assert_eq!(added, 1);
        assert_eq!(removed, 3);
        assert!(app.cluster_filter.is_none());
        assert_eq!(app.interval, 1.0);
        assert!(app.focused_node().is_some());
    }

    #[test]
    fn run_once_text_and_json_format_without_panicking() {
        let nodes = vec![
            node("local", Some("local")),
            node("studio-r0", Some("studio")),
        ];
        let mut cluster = ClusterHistory::new();
        cluster.ensure_nodes(&["local".to_string(), "studio-r0".to_string()]);
        cluster.push_sample("local", serving_sample(100, 0, 0));
        cluster.push_sample("local", serving_sample(101, 1000, 1));
        cluster.push_error("studio-r0", "ssh timeout");

        let text = render_once_text(&cluster, &nodes, 1.0, 101);
        assert!(text.contains("superalloy pyro · snapshot"), "{text}");
        assert!(text.contains("2 nodes"));
        assert!(text.contains("1 live"));
        assert!(text.contains("1 down"));
        assert!(text.contains("nodes:"));
        assert!(text.contains("groups:"));
        assert!(text.contains("local"));
        assert!(text.contains("studio-r0"));
        assert!(text.contains("demo-model"));
        assert!(text.contains("800/s"));
        assert!(text.contains("100/s"));
        assert!(text.contains("TTFT p50") || text.contains("ttft p50"));

        let json = render_once_json(&cluster, &nodes, 1.0, 101).expect("json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        assert_eq!(parsed["nodes"][0]["name"], "local");
        assert_eq!(parsed["nodes"][0]["health"], "ok");
        assert_eq!(parsed["nodes"][0]["decode_raw"], 100.0);
        assert_eq!(parsed["nodes"][1]["name"], "studio-r0");
        assert_eq!(parsed["nodes"][1]["health"], "down");
        assert_eq!(parsed["groups"].as_array().unwrap().len(), 2);

        // Empty history still formats cleanly.
        let empty = ClusterHistory::new();
        let text = render_once_text(&empty, &nodes, 1.0, 101);
        assert!(text.contains("0 live"));
        assert!(text.contains("studio-r0"));
        let json = render_once_json(&empty, &nodes, 1.0, 101).expect("json");
        assert!(json.contains("\"groups\""));
    }

    #[test]
    fn once_with_missing_explicit_config_errors_cleanly() {
        let missing = std::env::temp_dir().join("pyrometer-once-missing-config.toml");
        let opts = TopOptions {
            config_path: Some(missing),
            ..TopOptions::default()
        };
        let err = run_once(opts).expect_err("missing config must error");
        assert!(err.to_string().contains("cannot read"));
    }

    #[test]
    fn once_rejects_unknown_cluster() {
        let path = std::env::temp_dir().join(format!(
            "pyrometer-once-cluster-{}.toml",
            std::process::id()
        ));
        std::fs::write(
            &path,
            "[[nodes]]\nname = \"local\"\ncluster = \"alpha\"\n",
        )
        .unwrap();
        let opts = TopOptions {
            config_path: Some(path.clone()),
            cluster: Some("missing".to_string()),
            ..TopOptions::default()
        };
        let err = run_once(opts).expect_err("unknown cluster must error");
        assert!(err.to_string().contains("no cluster named"));
        let _ = std::fs::remove_file(&path);
    }
}
