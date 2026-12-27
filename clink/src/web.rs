//! Lightweight Orbit-style live browser telemetry dashboard (`clink web`).
//!
//! Serves a self-contained single-page HTML/CSS/Canvas dashboard at `GET /` and
//! live rolling telemetry JSON at `GET /api/live` over pure `tokio::net::TcpListener`
//! (zero external crates, zero external CDN requests).

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use crate::cli::Cli;
use crate::client::ForgeClient;
use crate::discovery::{DiscoveryOptions, discover_instances, normalize_url, read_hostname};
use crate::live::{HostTelemetry, LiveSample, LiveSummary, LiveTelemetryRing};
use crate::models::{ClusterTopology, HostTopology, ModelInfo};

/// Embedded self-contained single-page Superalloy Observatory HTML/CSS/Canvas dashboard.
pub const DASHBOARD_HTML: &str = include_str!("web_dashboard.html");

const MAX_HTTP_REQ_BYTES: usize = 8192;

/// JSON payload returned by `GET /api/live`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveApiPayload {
    pub version: String,
    pub server_time_ms: i64,
    pub uptime_s: f64,
    pub poll_ms: u64,
    pub target_url: String,
    /// `"HEALTHY"`, `"POISONED"`, or `"DISCONNECTED"`
    pub status: String,
    pub model: Option<ModelInfo>,
    pub host: Option<HostTelemetry>,
    pub summary: LiveSummary,
    pub latest: Option<LiveSample>,
    pub samples: Vec<LiveSample>,
}

/// Shared mutable telemetry state served by `clink web`.
#[derive(Clone, Debug)]
pub struct WebState {
    pub started_at: Instant,
    pub poll_ms: u64,
    pub target_url: String,
    pub model: Option<ModelInfo>,
    pub host: Option<HostTelemetry>,
    pub ring: LiveTelemetryRing,
    pub connected: bool,
    pub poisoned: bool,
}

impl WebState {
    pub fn new(target_url: String, poll_ms: u64, history_capacity: usize) -> Self {
        Self {
            started_at: Instant::now(),
            poll_ms,
            target_url,
            model: None,
            host: None,
            ring: LiveTelemetryRing::new(history_capacity),
            connected: false,
            poisoned: false,
        }
    }

    pub fn to_api_payload(&self) -> LiveApiPayload {
        let status = if self.poisoned {
            "POISONED"
        } else if self.connected {
            "HEALTHY"
        } else {
            "DISCONNECTED"
        };
        LiveApiPayload {
            version: env!("CARGO_PKG_VERSION").to_string(),
            server_time_ms: Utc::now().timestamp_millis(),
            uptime_s: self.started_at.elapsed().as_secs_f64(),
            poll_ms: self.poll_ms,
            target_url: self.target_url.clone(),
            status: status.to_string(),
            model: self.model.clone(),
            host: self.host.clone(),
            summary: self.ring.summary(),
            latest: self.ring.latest().cloned(),
            samples: self.ring.samples().iter().cloned().collect(),
        }
    }
}

/// Pure HTTP response structure returned by [`handle_http_request`].
#[derive(Clone, Debug)]
pub struct HttpResponse {
    pub status_code: u16,
    pub reason: &'static str,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl HttpResponse {
    fn ok(content_type: &'static str, body: Vec<u8>) -> Self {
        Self {
            status_code: 200,
            reason: "OK",
            content_type,
            body,
        }
    }

    fn err(status_code: u16, reason: &'static str, message: &str) -> Self {
        Self {
            status_code,
            reason,
            content_type: "text/plain; charset=utf-8",
            body: message.as_bytes().to_vec(),
        }
    }

    /// Formats a valid HTTP/1.1 wire response (`HEAD` omits body while preserving `Content-Length`).
    pub fn to_wire_bytes(&self, head_only: bool) -> Vec<u8> {
        let header = format!(
            "HTTP/1.1 {} {}\r\n\
             Content-Type: {}\r\n\
             Content-Length: {}\r\n\
             Cache-Control: no-store, max-age=0\r\n\
             X-Content-Type-Options: nosniff\r\n\
             Connection: close\r\n\r\n",
            self.status_code,
            self.reason,
            self.content_type,
            self.body.len()
        );
        let mut out = Vec::with_capacity(header.len() + if head_only { 0 } else { self.body.len() });
        out.extend_from_slice(header.as_bytes());
        if !head_only {
            out.extend_from_slice(&self.body);
        }
        out
    }
}

/// Pure route dispatcher for `clink web`.
pub fn handle_http_request(method: &str, raw_target: &str, state: &WebState) -> HttpResponse {
    if method != "GET" && method != "HEAD" {
        return HttpResponse::err(405, "Method Not Allowed", "Only GET and HEAD are supported\n");
    }
    let path = raw_target.split('?').next().unwrap_or(raw_target);
    match path {
        "/" | "/index.html" => {
            HttpResponse::ok("text/html; charset=utf-8", DASHBOARD_HTML.as_bytes().to_vec())
        }
        "/api/live" => {
            let payload = state.to_api_payload();
            match serde_json::to_vec(&payload) {
                Ok(json) => HttpResponse::ok("application/json; charset=utf-8", json),
                Err(e) => HttpResponse::err(
                    500,
                    "Internal Server Error",
                    &format!("serialization error: {e}\n"),
                ),
            }
        }
        "/healthz" => HttpResponse::ok("application/json; charset=utf-8", b"{\"ok\":true}".to_vec()),
        _ => HttpResponse::err(404, "Not Found", "Not Found\n"),
    }
}

/// Runs the `clink web` dashboard server until `Ctrl-C`.
pub async fn run_web(cli: Cli, bind: String, poll_ms: u64, history: usize) -> Result<()> {
    let poll_ms = poll_ms.clamp(100, 10_000);
    let history = history.clamp(16, 3600);

    let opts = DiscoveryOptions {
        manual_urls: cli.url.clone(),
        api_key: cli.api_key.clone(),
        model_override: cli.model.clone(),
        superalloy_bin: cli.superalloy_bin.clone(),
        lattice_config: cli.lattice_config.clone(),
        config_dir: cli.config_dir.clone(),
        cluster: cli.cluster.clone(),
        group: cli.group.clone(),
        ssh_host: cli.ssh_host.clone(),
        ssh_user: cli.ssh_user.clone(),
        ssh_telemetry: !cli.no_ssh_telemetry,
        mdns_timeout_ms: 900,
    };

    let instances = discover_instances(&opts).await;
    let discovered = instances.into_iter().next();

    let (target_url, initial_model, initial_metrics, initial_topo, ssh_target) =
        if let Some(inst) = discovered {
            (
                inst.base_url,
                inst.model,
                inst.initial_metrics,
                Some(inst.topology),
                inst.ssh_target,
            )
        } else if let Some(first_url) = cli.url.first() {
            let norm = normalize_url(first_url);
            let explicit_ssh = cli.ssh_host.clone();
            let topo = if let Some(ref ssh_t) = explicit_ssh {
                let s = ssh_t.clone();
                tokio::task::spawn_blocking(move || {
                    crate::discovery::ssh::sample_remote_macos_ssh(&s).ok()
                })
                .await
                .ok()
                .flatten()
            } else {
                None
            };
            (norm, None, None, topo, explicit_ssh)
        } else {
            bail!(
                "No reachable `forge` instance found. Start `superalloy run` or pass `--url http://127.0.0.1:8000`."
            );
        };

    let initial_host = initial_topo.as_ref().and_then(HostTelemetry::from_topology);
    let mut initial_state = WebState::new(target_url.clone(), poll_ms, history);
    initial_state.model = initial_model.clone();
    initial_state.host = initial_host.clone();
    if let Some(ref m) = initial_metrics {
        initial_state.connected = true;
        initial_state.poisoned = m.executor_poisoned;
    }
    if initial_metrics.is_some() || initial_host.is_some() {
        initial_state
            .ring
            .push_now(initial_metrics.as_ref(), initial_host.as_ref());
    }

    let listener = TcpListener::bind(&bind)
        .await
        .with_context(|| format!("failed to bind `clink web` on {bind}"))?;
    let local_addr = listener.local_addr()?;

    let model_label = initial_model
        .as_ref()
        .map(|m| m.id.as_str())
        .unwrap_or("<discovering>");
    let topo_mode = initial_topo
        .as_ref()
        .map(|t| t.mode.as_str())
        .unwrap_or("remote-http-only");
    println!(
        "CLINK v{} — Superalloy Observatory Web Dashboard\n  Dashboard:  http://{local_addr}/\n  Live JSON:  http://{local_addr}/api/live\n  Target:     {target_url} (model={model_label}, telemetry={topo_mode})\n  Cadence:    {poll_ms}ms · rolling window {history} samples (Ctrl-C to stop)",
        env!("CARGO_PKG_VERSION")
    );

    let state = Arc::new(RwLock::new(initial_state));
    let cancel = CancellationToken::new();

    let cancel_sig = cancel.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            eprintln!("\nStopping Superalloy Observatory...");
            cancel_sig.cancel();
        }
    });

    // Background polling task (metrics at `poll_ms`, host hardware telemetry decoupled at 1s/2s)
    let poll_state = Arc::clone(&state);
    let poll_cancel = cancel.clone();
    let api_key = cli.api_key.clone();
    let model_override = cli.model.clone();
    let sa_bin = cli.superalloy_bin.clone();
    let is_local_apple = initial_topo
        .as_ref()
        .is_some_and(|t| t.mode == "apple-silicon");
    let ssh_target_bg = ssh_target.or_else(|| cli.ssh_host.clone());
    let poll_url = target_url.clone();

    // Decoupled background host hardware telemetry task (1s local Apple Silicon / 2s remote SSH)
    // so slow SSH/sysctl/ioreg probes never delay `/metrics` scrape deltas.
    let host_poller = if is_local_apple || ssh_target_bg.is_some() {
        let host_state = Arc::clone(&state);
        let host_cancel = cancel.clone();
        let sa_bin_bg = sa_bin.clone();
        let ssh_bg = ssh_target_bg.clone();
        let host_interval = if ssh_bg.is_some() {
            Duration::from_secs(2)
        } else {
            Duration::from_secs(1)
        };
        Some(tokio::spawn(async move {
            let mut ticker = tokio::time::interval(host_interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = host_cancel.cancelled() => break,
                    _ = ticker.tick() => {
                        let refreshed_host = if is_local_apple {
                            let host = read_hostname();
                            let sb = sa_bin_bg.clone();
                            tokio::task::spawn_blocking(move || {
                                crate::discovery::apple_silicon::sample_local_apple_silicon(&host, sb.as_deref())
                                    .ok()
                                    .and_then(|gpus| {
                                        let topo = ClusterTopology {
                                            mode: "apple-silicon".into(),
                                            hosts: vec![HostTopology {
                                                host,
                                                address: Some("127.0.0.1".into()),
                                                source: "apple-silicon".into(),
                                                reachable: true,
                                                error: None,
                                                gpus,
                                            }],
                                            ..Default::default()
                                        };
                                        HostTelemetry::from_topology(&topo)
                                    })
                            })
                            .await
                            .ok()
                            .flatten()
                        } else if let Some(ref ssh_t) = ssh_bg {
                            let target = ssh_t.clone();
                            tokio::task::spawn_blocking(move || {
                                crate::discovery::ssh::sample_remote_macos_ssh(&target)
                                    .ok()
                                    .and_then(|topo| HostTelemetry::from_topology(&topo))
                            })
                            .await
                            .ok()
                            .flatten()
                        } else {
                            None
                        };

                        if let Some(h) = refreshed_host {
                            let mut st = host_state.write().await;
                            st.host = Some(h);
                        }
                    }
                }
            }
        }))
    } else {
        None
    };

    // Fast `/metrics` scraping loop at `poll_ms` cadence
    let poller = tokio::spawn(async move {
        let Ok(client) = ForgeClient::new(&poll_url, api_key) else {
            return;
        };
        let mut ticker = tokio::time::interval(Duration::from_millis(poll_ms));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut last_model_poll = Instant::now() - Duration::from_secs(20);

        loop {
            tokio::select! {
                _ = poll_cancel.cancelled() => break,
                _ = ticker.tick() => {
                    // Scrape `/metrics`
                    let metrics_opt = client.fetch_metrics().await.ok();

                    // Periodically refresh `/v1/models` if missing or every 15s when connected
                    let need_model = {
                        let st = poll_state.read().await;
                        st.model.is_none() || last_model_poll.elapsed() >= Duration::from_secs(15)
                    };
                    let mut refreshed_model: Option<ModelInfo> = None;
                    if need_model && metrics_opt.is_some() {
                        last_model_poll = Instant::now();
                        if let Ok((models, _)) = client.fetch_models().await {
                            refreshed_model = if let Some(ref wanted) = model_override {
                                models.iter().find(|m| m.id == *wanted).cloned().or_else(|| models.into_iter().next())
                            } else {
                                models.into_iter().next()
                            };
                        }
                    }

                    let mut st = poll_state.write().await;
                    if let Some(m) = refreshed_model {
                        st.model = Some(m);
                    }
                    st.connected = metrics_opt.is_some();
                    st.poisoned = metrics_opt.as_ref().is_some_and(|m| m.executor_poisoned);
                    let host_snapshot = st.host.clone();
                    st.ring.push_now(metrics_opt.as_ref(), host_snapshot.as_ref());
                }
            }
        }
    });

    let serve_res = serve_on_listener(listener, Arc::clone(&state), cancel.clone()).await;
    cancel.cancel();
    let _ = poller.await;
    if let Some(hp) = host_poller {
        let _ = hp.await;
    }
    serve_res
}

/// Accepts and handles HTTP/1.1 connections on `listener` until `cancel` is triggered.
pub async fn serve_on_listener(
    listener: TcpListener,
    state: Arc<RwLock<WebState>>,
    cancel: CancellationToken,
) -> Result<()> {
    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            accept_res = listener.accept() => {
                let (stream, _) = match accept_res {
                    Ok(pair) => pair,
                    Err(_) => continue,
                };
                let st = Arc::clone(&state);
                tokio::spawn(async move {
                    let _ = handle_tcp_connection(stream, st).await;
                });
            }
        }
    }
    Ok(())
}

async fn handle_tcp_connection(mut stream: TcpStream, state: Arc<RwLock<WebState>>) -> Result<()> {
    let mut buf = vec![0u8; MAX_HTTP_REQ_BYTES];
    let n = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf))
        .await
        .ok()
        .and_then(|r| r.ok())
        .unwrap_or(0);
    if n == 0 {
        return Ok(());
    }

    let req_text = String::from_utf8_lossy(&buf[..n]);
    let first_line = req_text.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
        let resp = HttpResponse::err(400, "Bad Request", "Malformed HTTP request line\n");
        let _ = stream.write_all(&resp.to_wire_bytes(false)).await;
        return Ok(());
    };

    let head_only = method == "HEAD";
    let resp = {
        let guard = state.read().await;
        handle_http_request(method, target, &guard)
    };
    let wire = resp.to_wire_bytes(head_only);
    let _ = tokio::time::timeout(Duration::from_secs(5), stream.write_all(&wire)).await;
    let _ = stream.shutdown().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ForgeMetrics;

    fn sample_state() -> WebState {
        let mut st = WebState::new("http://127.0.0.1:8000".into(), 500, 64);
        st.connected = true;
        st.model = Some(ModelInfo {
            id: "test-model-35b".into(),
            max_model_len: Some(131_072),
            ..Default::default()
        });
        st.host = Some(HostTelemetry {
            host: "m5-pro".into(),
            chip_name: "Apple M5 Pro".into(),
            hardware_model: "Mac17,9".into(),
            gpu_core_count: Some(20),
            gpu_util_pct: Some(68.0),
            uma_used_gib: Some(42.0),
            uma_total_gib: Some(64.0),
            uma_used_pct: Some(65.625),
            swap_used_mib: Some(0.0),
            thermal_state: "NOMINAL".into(),
            throttled: false,
            host_count: 1,
            ..Default::default()
        });
        let m0 = ForgeMetrics {
            prefill_tokens: 1000,
            generated_tokens: 200,
            speculative_steps: 50,
            speculative_accepted_tokens: 125,
            kv_pages_used: 10,
            total_pages: 100,
            active: 2,
            max_inflight: 2,
            ..Default::default()
        };
        let m1 = ForgeMetrics {
            prefill_tokens: 3000,
            generated_tokens: 450,
            speculative_steps: 150,
            speculative_accepted_tokens: 405,
            kv_pages_used: 18,
            total_pages: 100,
            active: 2,
            max_inflight: 2,
            ..Default::default()
        };
        let host = st.host.clone();
        st.ring.push_at(10_000, Some(&m0), host.as_ref());
        st.ring.push_at(11_000, Some(&m1), host.as_ref());
        st
    }

    #[test]
    fn http_handler_serves_html_json_and_404() {
        let st = sample_state();

        let root = handle_http_request("GET", "/", &st);
        assert_eq!(root.status_code, 200);
        assert!(root.content_type.contains("text/html"));
        let html = String::from_utf8(root.body).unwrap();
        assert!(html.contains("Superalloy Observatory"));
        assert!(html.contains("/api/live"));
        // Must have zero external CDN requests
        assert!(!html.contains("https://"));
        assert!(!html.contains("http://"));

        let api = handle_http_request("GET", "/api/live?ts=123", &st);
        assert_eq!(api.status_code, 200);
        assert!(api.content_type.contains("application/json"));
        let payload: LiveApiPayload = serde_json::from_slice(&api.body).expect("valid live json");
        assert_eq!(payload.status, "HEALTHY");
        assert_eq!(payload.samples.len(), 2);
        let latest = payload.latest.expect("latest sample");
        assert!((latest.inst_decode_tok_s - 250.0).abs() < 1e-6);
        assert!((latest.inst_prefill_tok_s - 2000.0).abs() < 1e-6);
        assert!((latest.inst_spec_alpha.unwrap() - 2.8).abs() < 1e-6);
        assert!((latest.kv_used_pct.unwrap() - 18.0).abs() < 1e-6);

        let missing = handle_http_request("GET", "/does-not-exist", &st);
        assert_eq!(missing.status_code, 404);

        let bad_method = handle_http_request("POST", "/api/live", &st);
        assert_eq!(bad_method.status_code, 405);
    }

    #[tokio::test]
    async fn tcp_server_serves_root_html_and_live_json_over_loopback() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(RwLock::new(sample_state()));
        let cancel = CancellationToken::new();

        let srv_cancel = cancel.clone();
        let srv_handle = tokio::spawn(async move {
            let _ = serve_on_listener(listener, state, srv_cancel).await;
        });

        let client = reqwest::Client::new();

        let resp_html = client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .expect("GET /");
        assert_eq!(resp_html.status(), 200);
        assert!(
            resp_html
                .headers()
                .get("content-type")
                .unwrap()
                .to_str()
                .unwrap()
                .contains("text/html")
        );
        let body = resp_html.text().await.unwrap();
        assert!(body.contains("Superalloy Observatory"));

        let resp_api = client
            .get(format!("http://{addr}/api/live"))
            .send()
            .await
            .expect("GET /api/live");
        assert_eq!(resp_api.status(), 200);
        let payload: LiveApiPayload = resp_api.json().await.expect("parse LiveApiPayload");
        assert_eq!(payload.status, "HEALTHY");
        assert_eq!(payload.model.unwrap().id, "test-model-35b");
        assert_eq!(payload.summary.sample_count, 2);

        cancel.cancel();
        let _ = srv_handle.await;
    }
}
