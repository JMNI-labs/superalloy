//! `superalloy-pyrometer`: pure-Rust, Apple Silicon-first terminal telemetry monitor.
//!
//! The crate core models node configuration, rich Apple Silicon + serving samples,
//! and the probe scripts/parsers shared by local and remote macOS nodes. The
//! `app` and `ui` modules add the interactive dashboard (`superalloy pyro`).

pub mod app;
pub mod config;
pub mod graph;
pub mod history;
pub mod parse;
pub mod poller;
pub mod sample;
pub mod serving;
pub mod theme;
pub mod ui;

pub use app::{AppState, ClusterView, TopOptions, run_once, run_tui};
/// Backwards-compatible alias for [`TopOptions`].
pub type PyroOptions = TopOptions;
pub use config::{AUTO_METRICS_URL, AlertThresholds, NodeConfig, TopConfig};
pub use graph::{
    BrailleAreaChart, DualBrailleChart, GraphPalette, MultiSeriesChart, fmt_bytes,
    fmt_bytes_per_sec, fmt_pct, fmt_rate_short, nice_ceiling,
};
pub use history::{
    ClusterHistory, Derived, Health, LatticeTelemetry, MAX_HISTORY_SECS, NodeHistory,
};
pub use parse::{
    MACOS_PROBE_DELIM_PREFIX, build_macos_probe_script, parse_macos_probe_output,
    parse_models_json, parse_prometheus_metrics,
};
pub use poller::{PollEvent, PollerPool, poll_node_once};
pub use sample::{
    CpuSample, DiskCounters, GpuProcess, GpuSample, NetIface, Sample, ServeSample, UmaMemory,
};
pub use serving::{GpuCell, GroupState, GroupSummary, RankRow, snapshot_json, summaries};
pub use theme::{Theme, ThemeName};
pub use ui::Page;
