//! Axum HTTP / SSE / WebSocket frontend server (`PLAN.md §4.C`, Gate G6).
//!
//! Routes:
//! - `GET /health` (`200` healthy, `503` if `Poisoned` or draining)
//! - `GET /metrics` (cardinal-safe Prometheus exposition + vLLM-parity histograms `#548`)
//! - `GET /v1/models`, `GET /v1/models/{model}`, `GET /api/tags`, `POST /api/show`
//! - `POST /tokenize` (`#1037`)
//! - `POST /v1/chat/completions` (JSON + SSE with 15 s keepalive, delayed role delta until
//!   first visible token resolves, `return_token_ids`, `return_token_timestamps`, `tool_choice`
//!   `#1281`, `Cache-Control: no-store` `#1198`, `cache_salt` `#1141`, `thinking_token_budget` `#1264`)
//! - `POST /v1/completions` (JSON + SSE)
//! - `POST /v1/responses` (JSON + SSE) & `GET /v1/responses` (WebSocket `#899`)
//! - `POST /v1/messages` & `POST /v1/messages/count_tokens`

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::convert::Infallible;
use std::future::IntoFuture;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Extension, Path, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::watch;
use tokio::net::TcpListener;
use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};

pub use crate::server_transport::ServerTransportConfig;

use crate::server_transport as transport;
use crate::server_transport::{ServerState, TrackedListener, generate_csprng_id, generated_id};

use crate::error::ForgeError;
use crate::frontend::{
    compile_dsml_tool_choice_grammar, decode_base64_bounded, detect_output_start,
    detect_recipient_start_name, expand_vision_placeholder_tokens_with_cuts, pack_image_data_uris,
    parse_image_data_uri, resolve_registered_tool_name, ChatMessage, CompiledGrammar,
    DsmlToolChoiceMode, OutputStart, ParsedToolCall, StopConfig,
};
use crate::runtime::{
    snap_media_bucket, snap_video_media_bucket, DiffusionEvent, DiffusionImageRequest,
    EngineHandle, InferenceRequest, StreamEvent,
};
use crate::scheduler::FinishReason;
use superalloy_ingot::proto::{
    DiffusionContract, FrontendContract, ImageLayoutKind, ImagePreprocessorKind, MediaModality,
    ReasoningParserKind, ToolParserKind,
};

/// Default HTTP request body limit (64 MiB, M4) for text-only and small-vision cores.
const DEFAULT_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Upper bound on HTTP request body size (256 MiB) for large multi-image vision cores
/// (e.g. 64 images / 65,536 patches encoded as base64 data URIs).
const MAX_VISION_HTTP_BODY_BYTES: usize = 256 * 1024 * 1024;
/// Upper bound on HTTP request body size (512 MiB) for diffusion reference-media uploads.
const MAX_DIFFUSION_HTTP_BODY_BYTES: usize = 512 * 1024 * 1024;

/// Derive the Axum request body limit from the loaded core's `VisionCapacity` so text-only and
/// small-vision cores remain bounded at 64 MiB while large multi-image cores admit up to 256 MiB.
#[cfg(test)]
fn resolve_http_body_limit(vision_capacity: &superalloy_ingot::proto::VisionCapacity) -> usize {
    resolve_http_body_limit_for_core(vision_capacity, None)
}

/// Derive the Axum request body limit from `VisionCapacity` and optional `DiffusionContract`.
fn resolve_http_body_limit_for_core(
    vision_capacity: &superalloy_ingot::proto::VisionCapacity,
    diffusion: Option<&DiffusionContract>,
) -> usize {
    let patch_bytes = crate::runtime::vision_patch_bytes_for_capacity(vision_capacity);
    let max_total_patches = crate::runtime::vision_max_total_patches_for_capacity(vision_capacity);
    let vision_limit = if patch_bytes == 0 || max_total_patches == 0 {
        DEFAULT_HTTP_BODY_BYTES
    } else {
        let tensor_bytes = usize::try_from(max_total_patches)
            .unwrap_or(usize::MAX)
            .saturating_mul(patch_bytes);
        // Allow base64 (~4/3) expansion + 16 MiB JSON/text headroom, bounded to [64 MiB, 256 MiB].
        let scaled = tensor_bytes
            .saturating_div(3)
            .saturating_mul(4)
            .saturating_add(16 * 1024 * 1024);
        scaled.clamp(DEFAULT_HTTP_BODY_BYTES, MAX_VISION_HTTP_BODY_BYTES)
    };
    let diff_limit = diffusion
        .map(|d| {
            if d.max_reference_media_bytes == 0 {
                DEFAULT_HTTP_BODY_BYTES
            } else {
                let raw = usize::try_from(d.max_reference_media_bytes).unwrap_or(usize::MAX);
                // Allow base64/multipart overhead (~4/3) + 16 MiB JSON/boundary headroom.
                raw.saturating_div(3)
                    .saturating_mul(4)
                    .saturating_add(16 * 1024 * 1024)
                    .clamp(DEFAULT_HTTP_BODY_BYTES, MAX_DIFFUSION_HTTP_BODY_BYTES)
            }
        })
        .unwrap_or(DEFAULT_HTTP_BODY_BYTES);
    vision_limit.max(diff_limit)
}

/// Build the complete Axum [`Router`] backed by [`EngineHandle`].
pub fn build_router(engine: EngineHandle) -> Router {
    let state = Arc::new(ServerState::new(ServerTransportConfig::default()));
    build_router_with_state(engine, state)
}

/// Build the router with shared transport state (origin policy, WS cap, shutdown watch).
fn build_router_with_state(engine: EngineHandle, state: Arc<ServerState>) -> Router {
    let body_limit =
        resolve_http_body_limit_for_core(&engine.info.vision_capacity, engine.info.diffusion.as_ref());
    Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/{model}", get(get_model_handler))
        .route("/api/tags", get(ollama_tags_handler))
        .route("/api/show", post(ollama_show_handler))
        .route("/tokenize", post(tokenize_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route(
            "/v1/responses",
            post(responses_http_handler).get(responses_ws_handler),
        )
        .route("/v1/messages", post(messages_handler))
        .route("/v1/messages/count_tokens", post(messages_count_tokens_handler))
        .route("/v1/images/generations", post(images_generations_handler))
        .route("/v1/images/edits", post(images_edits_handler))
        .route("/v1/videos/generations", post(videos_generations_handler))
        .layer(DefaultBodyLimit::max(body_limit))
        .layer(Extension(Arc::clone(&state)))
        .layer(middleware::from_fn_with_state(state, browser_origin_guard))
        .layer(middleware::from_fn(request_id_and_access_log_middleware))
        .with_state(engine)
}

// ============================================================================
// `x-request-id` correlation + structured HTTP access log
// ============================================================================

const REQUEST_ID_HEADER: &str = "x-request-id";
const MAX_REQUEST_ID_LEN: usize = 128;

/// Sanitized `x-request-id` stored in request extensions so streaming handlers can
/// correlate terminal `http_stream_end` events with the outer access log.
#[derive(Debug, Clone)]
struct RequestId(String);

/// Read the sanitized request ID from handler extractors, defaulting to `"-"` when the
/// middleware was not installed for this route.
fn request_id_from_extension(ext: Option<Extension<RequestId>>) -> String {
    ext.map(|Extension(id)| id.0)
        .unwrap_or_else(|| "-".to_string())
}

/// True when a caller-supplied `x-request-id` is a bounded ASCII token safe to echo/log.
fn valid_request_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_REQUEST_ID_LEN
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

/// Reuse a valid caller `x-request-id`, otherwise mint a fresh CSPRNG `req-...` ID.
fn resolve_request_id(headers: &HeaderMap) -> String {
    headers
        .get(REQUEST_ID_HEADER)
        .and_then(|value| value.to_str().ok())
        .filter(|value| valid_request_id(value))
        .map(str::to_string)
        .unwrap_or_else(|| generate_csprng_id("req"))
}

/// Attach `x-request-id` to every response and emit a structured HTTP access log event.
async fn request_id_and_access_log_middleware(mut request: Request, next: Next) -> Response {
    let request_id = resolve_request_id(request.headers());
    request
        .extensions_mut()
        .insert(RequestId(request_id.clone()));
    let method = request.method().as_str().to_string();
    let path = request.uri().path().to_string();
    let started = Instant::now();
    let mut response = next.run(request).await;
    if let Ok(header_value) = HeaderValue::from_str(&request_id) {
        response
            .headers_mut()
            .insert(HeaderName::from_static(REQUEST_ID_HEADER), header_value);
    }
    let status = response.status();
    let status_code = status.as_u16();
    let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    if status_code >= 500 {
        tracing::error!(
            target: "superalloy::http",
            request_id = %request_id,
            method = %method,
            path = %path,
            status = status_code,
            latency_ms = latency_ms,
            "http_request"
        );
    } else if status_code >= 400 {
        tracing::warn!(
            target: "superalloy::http",
            request_id = %request_id,
            method = %method,
            path = %path,
            status = status_code,
            latency_ms = latency_ms,
            "http_request"
        );
    } else {
        tracing::info!(
            target: "superalloy::http",
            request_id = %request_id,
            method = %method,
            path = %path,
            status = status_code,
            latency_ms = latency_ms,
            "http_request"
        );
    }
    response
}

/// Bind and serve the Axum HTTP/SSE/WS server until `SIGTERM` or `SIGINT`, draining active
/// GPU fences and `temper` disk writes cleanly before returning.
pub async fn serve(engine: EngineHandle, addr: SocketAddr) -> Result<(), ForgeError> {
    serve_with_config(engine, addr, ServerTransportConfig::default()).await
}

/// Bind and serve with explicit [`ServerTransportConfig`]: connection caps, TCP keepalive,
/// write-progress timeouts, WebSocket caps/idle timeout, and bounded shutdown drain.
pub async fn serve_with_config(
    engine: EngineHandle,
    addr: SocketAddr,
    config: ServerTransportConfig,
) -> Result<(), ForgeError> {
    let state = Arc::new(ServerState::new(config));
    let router = build_router_with_state(engine.clone(), Arc::clone(&state));
    let listener = TcpListener::bind(addr).await?;
    serve_router_with_listener(router, listener, state, Some(engine)).await
}

/// Serve a pre-built router over a bound listener with the shared transport state.
///
/// On shutdown (OS signal or programmatic `ServerState::trigger_shutdown`):
/// 1. the shutdown `watch` broadcasts `true` and the listener stops accepting,
/// 2. `axum::serve` drops/closes the listening socket before waiting for the in-flight drain,
/// 3. the drain is bounded by `config.shutdown_grace`,
/// 4. `engine.shutdown_drain()` runs.
pub(crate) async fn serve_router_with_listener(
    router: Router,
    listener: TcpListener,
    state: Arc<ServerState>,
    engine_for_drain: Option<EngineHandle>,
) -> Result<(), ForgeError> {
    let tracked = TrackedListener::new(
        listener,
        state.connection_semaphore(),
        state.config.clone(),
    );
    let mut signal_watch = state.subscribe_shutdown();
    let signal_state = Arc::clone(&state);
    let (shutdown_started_tx, mut shutdown_started_rx) = tokio::sync::oneshot::channel::<()>();

    let serve = axum::serve(tracked, router)
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = wait_for_shutdown_signal() => {},
                _ = wait_for_shutdown_watch(&mut signal_watch) => {},
            }
            signal_state.trigger_shutdown();
            if let Some(engine) = engine_for_drain {
                engine.shutdown_drain();
            }
            let _ = shutdown_started_tx.send(());
        })
        .into_future();
    tokio::pin!(serve);

    tokio::select! {
        res = &mut serve => {
            res?;
            return Ok(());
        }
        _ = &mut shutdown_started_rx => {}
    }

    // Bounded drain: axum has stopped accepting, dropped the listening socket, and is waiting
    // for in-flight connections; cap that wait so open SSE/WS streams cannot hang exit.
    let grace = state.config.shutdown_grace;
    match tokio::time::timeout(grace, &mut serve).await {
        Ok(res) => {
            res?;
        }
        Err(_) => {
            // Grace expired: drop the serve future (listener already closed) so open
            // SSE/WS connections cannot extend shutdown indefinitely.
        }
    }
    Ok(())
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

// ============================================================================
// Browser Origin Guard (#1326, fail-closed CSRF / DNS-rebinding defense)
// ============================================================================

/// Returns `Some(reason)` when a browser-origin request must be rejected with `403 Forbidden`.
///
/// - Non-browser API clients (no `Origin` and no cross-site `Sec-Fetch-Site`) pass untouched.
/// - `Sec-Fetch-Site: cross-site` is always rejected (fail closed).
/// - A present `Origin` must be a loopback same-origin origin (`http(s)://127.0.0.1[:port]`,
///   `http(s)://localhost[:port]`, `http(s)://[::1][:port]`) or an explicit allowlist entry.
fn browser_origin_rejection(headers: &HeaderMap, allowed_origins: &[String]) -> Option<&'static str> {
    if let Some(site) = headers.get("sec-fetch-site") {
        let Ok(site) = site.to_str() else {
            return Some("invalid Sec-Fetch-Site header");
        };
        let site = site.trim();
        if site.eq_ignore_ascii_case("cross-site") {
            return Some("cross-site browser requests are forbidden");
        }
    }
    let Some(origin_val) = headers.get(header::ORIGIN) else {
        return None;
    };
    let Ok(origin) = origin_val.to_str() else {
        return Some("invalid Origin header");
    };
    let origin = origin.trim();
    if is_loopback_origin(origin) || is_allowlisted_origin(origin, allowed_origins) {
        return None;
    }
    Some("cross-origin browser requests are forbidden")
}

fn is_allowlisted_origin(origin: &str, allowed_origins: &[String]) -> bool {
    allowed_origins.iter().any(|allowed| {
        let allowed = allowed.trim().trim_end_matches('/');
        !allowed.is_empty() && origin.trim_end_matches('/').eq_ignore_ascii_case(allowed)
    })
}

/// True for `http(s)://127.0.0.1[:port]`, `http(s)://localhost[:port]`, and
/// `http(s)://[::1][:port]` (no path, credentials, query, or fragment).
fn is_loopback_origin(origin: &str) -> bool {
    let Some((scheme, rest)) = origin.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    if rest.is_empty()
        || rest.contains('/')
        || rest.contains('?')
        || rest.contains('#')
        || rest.contains('@')
        || rest.contains('\\')
    {
        return false;
    }
    let (host, port) = if let Some(after_bracket) = rest.strip_prefix('[') {
        let Some((ipv6, tail)) = after_bracket.split_once(']') else {
            return false;
        };
        let host = format!("[{ipv6}]");
        let port = match tail {
            "" => None,
            _ => match tail.strip_prefix(':') {
                Some(p) => Some(p),
                None => return false,
            },
        };
        (host, port)
    } else {
        match rest.split_once(':') {
            Some((host, port)) => (host.to_string(), Some(port)),
            None => (rest.to_string(), None),
        }
    };
    if let Some(port) = port {
        if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
            return false;
        }
    }
    matches!(
        host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "[::1]"
    )
}

async fn browser_origin_guard(
    State(state): State<Arc<ServerState>>,
    request: Request,
    next: Next,
) -> Response {
    if let Some(reason) = browser_origin_rejection(request.headers(), &state.config.allowed_origins)
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "error": {
                    "message": reason,
                    "type": "forbidden",
                }
            })),
        )
            .into_response();
    }
    next.run(request).await
}

// ============================================================================
// Auth, Cancellation Guard, Cache-Control, Seed Entropy & Typed Error Mapping
// ============================================================================

/// Shared drop guard attached to EVERY HTTP / SSE / WebSocket generation route (H8) so
/// client disconnects immediately cancel the in-flight worker request.
struct CancelGuard {
    req_id: u64,
    engine: EngineHandle,
    completed: bool,
}

impl CancelGuard {
    fn new(req_id: u64, engine: EngineHandle) -> Self {
        Self {
            req_id,
            engine,
            completed: false,
        }
    }

    fn disarm(&mut self) {
        self.completed = true;
    }

    /// Cancel the in-flight engine request immediately (idempotent with `Drop`).
    fn cancel_now(&mut self) {
        if !self.completed {
            self.completed = true;
            self.engine.cancel(self.req_id);
        }
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.engine.cancel(self.req_id);
        }
    }
}

/// RAII completion guard held inside every SSE stream. The outer middleware logs when
/// response headers are produced (time-to-headers); this guard logs the terminal stream
/// outcome and full duration when the stream finishes or the client disconnects.
struct StreamLogGuard {
    request_id: String,
    method: &'static str,
    path: &'static str,
    started: Instant,
    outcome: &'static str,
}

impl StreamLogGuard {
    fn new(
        request_id: String,
        method: &'static str,
        path: &'static str,
        started: Instant,
    ) -> Self {
        Self {
            request_id,
            method,
            path,
            started,
            outcome: "client_disconnect",
        }
    }

    fn set_outcome(&mut self, outcome: &'static str) {
        self.outcome = outcome;
    }
}

impl Drop for StreamLogGuard {
    fn drop(&mut self) {
        let latency_ms = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        if self.outcome == "completed" {
            tracing::info!(
                target: "superalloy::http",
                request_id = %self.request_id,
                method = self.method,
                path = self.path,
                outcome = self.outcome,
                latency_ms = latency_ms,
                "http_stream_end"
            );
        } else {
            tracing::warn!(
                target: "superalloy::http",
                request_id = %self.request_id,
                method = self.method,
                path = self.path,
                outcome = self.outcome,
                latency_ms = latency_ms,
                "http_stream_end"
            );
        }
    }
}

// ============================================================================
// Queue / request timeouts (`queue_timeout`, `request_timeout`)
// ============================================================================

/// Which deadline expired for a timed-out generation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TimeoutKind {
    Queue,
    Request,
}

impl TimeoutKind {
    fn code(self) -> &'static str {
        match self {
            TimeoutKind::Queue => "queue_timeout",
            TimeoutKind::Request => "request_timeout",
        }
    }

    fn message(self) -> &'static str {
        match self {
            TimeoutKind::Queue => "request timed out waiting for admission / first token",
            TimeoutKind::Request => "request timed out before completion",
        }
    }
}

/// OpenAI-style `504 Gateway Timeout` response for an expired queue/request deadline.
fn timeout_error_response(kind: TimeoutKind) -> Response {
    (
        StatusCode::GATEWAY_TIMEOUT,
        Json(json!({
            "error": {
                "message": kind.message(),
                "type": "timeout_error",
                "code": kind.code(),
            }
        })),
    )
        .into_response()
}

/// Terminal SSE error event emitted when a streaming response exceeds `request_timeout`.
fn timeout_sse_error_event(kind: TimeoutKind) -> Event {
    Event::default().event("error").data(
        json!({
            "error": {
                "message": kind.message(),
                "type": "timeout_error",
                "code": kind.code(),
            }
        })
        .to_string(),
    )
}

/// Anthropic-shaped terminal SSE error event emitted when `/v1/messages` exceeds `request_timeout`.
fn anthropic_timeout_sse_error_event(kind: TimeoutKind) -> Event {
    Event::default().event("error").data(
        json!({
            "type": "error",
            "error": {
                "type": "timeout_error",
                "message": kind.message(),
            }
        })
        .to_string(),
    )
}

/// Per-request timeout deadlines derived from [`ServerTransportConfig`].
#[derive(Debug, Clone, Copy)]
struct RequestDeadlines {
    queue_deadline: Option<Instant>,
    request_deadline: Option<Instant>,
    first_token_seen: bool,
}

impl RequestDeadlines {
    fn new(started: Instant, config: &ServerTransportConfig) -> Self {
        Self {
            queue_deadline: config.queue_timeout.map(|d| started + d),
            request_deadline: config.request_timeout.map(|d| started + d),
            first_token_seen: false,
        }
    }

    /// True when either `queue_timeout` or `request_timeout` is configured.
    fn has_any_timeout(&self) -> bool {
        self.queue_deadline.is_some() || self.request_deadline.is_some()
    }

    /// The first token delta ends the queue-wait phase.
    fn note_event(&mut self, event: &StreamEvent) {
        if matches!(event, StreamEvent::Delta { .. }) {
            self.first_token_seen = true;
        }
    }

    /// Earliest active deadline, with `queue_timeout` winning ties.
    fn active_deadline(&self) -> Option<(Instant, TimeoutKind)> {
        let queue = if self.first_token_seen {
            None
        } else {
            self.queue_deadline
        };
        match (queue, self.request_deadline) {
            (Some(q), Some(r)) => {
                if q <= r {
                    Some((q, TimeoutKind::Queue))
                } else {
                    Some((r, TimeoutKind::Request))
                }
            }
            (Some(q), None) => Some((q, TimeoutKind::Queue)),
            (None, Some(r)) => Some((r, TimeoutKind::Request)),
            (None, None) => None,
        }
    }
}

/// Outcome of awaiting the next engine event under active request deadlines.
enum StreamRecv {
    Event(StreamEvent),
    Timeout(TimeoutKind),
    Closed,
}

async fn recv_stream_event(
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
    deadlines: &mut RequestDeadlines,
) -> StreamRecv {
    let outcome = match deadlines.active_deadline() {
        Some((deadline, kind)) => {
            match tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), rx.recv()).await
            {
                Ok(Some(event)) => StreamRecv::Event(event),
                Ok(None) => StreamRecv::Closed,
                Err(_) => StreamRecv::Timeout(kind),
            }
        }
        None => match rx.recv().await {
            Some(event) => StreamRecv::Event(event),
            None => StreamRecv::Closed,
        },
    };
    if let StreamRecv::Event(event) = &outcome {
        deadlines.note_event(event);
    }
    outcome
}

/// Await the first engine event before committing to an SSE response so an expired
/// `queue_timeout` / `request_timeout` can still return `504 Gateway Timeout`.
async fn await_first_stream_event(
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
    deadlines: &mut RequestDeadlines,
) -> Result<Option<StreamEvent>, TimeoutKind> {
    match recv_stream_event(rx, deadlines).await {
        StreamRecv::Event(event) => Ok(Some(event)),
        StreamRecv::Closed => Ok(None),
        StreamRecv::Timeout(kind) => Err(kind),
    }
}

/// Constant-time byte slice equality to prevent API key timing side-channels (M4).
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff = a.len() ^ b.len();
    for i in 0..max_len {
        let ab = *a.get(i).unwrap_or(&0);
        let bb = *b.get(i).unwrap_or(&0);
        diff |= usize::from(ab ^ bb);
    }
    diff == 0
}

/// Per-request CSPRNG entropy seed when `seed` is omitted (`M4`, replaces hardcoded `42`).
fn default_request_seed() -> u64 {
    transport::random_u64()
}

/// RFC 9111 `Cache-Control: no-store` header check (`#1198`): suppresses writing new prefix
/// checkpoints for batch/eval traffic without preventing reads.
fn has_cache_control_no_store(headers: &HeaderMap) -> bool {
    for val in headers.get_all(header::CACHE_CONTROL) {
        if let Ok(s) = val.to_str() {
            for directive in s.split(',') {
                if directive.trim().eq_ignore_ascii_case("no-store") {
                    return true;
                }
            }
        }
    }
    false
}

fn check_auth(engine: &EngineHandle, headers: &HeaderMap) -> Result<(), ForgeError> {
    let Some(expected) = engine.api_key() else {
        return Ok(());
    };
    if let Some(val) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        if let Some(token) = val.strip_prefix("Bearer ") {
            if constant_time_eq(token.as_bytes(), expected.as_bytes()) {
                return Ok(());
            }
        }
    }
    if let Some(val) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        if constant_time_eq(val.as_bytes(), expected.as_bytes()) {
            return Ok(());
        }
    }
    Err(ForgeError::Unauthorized)
}

fn error_response(err: ForgeError) -> Response {
    let (status, err_type) = match &err {
        ForgeError::InvalidRequest(_) | ForgeError::Admission(_) => {
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        }
        ForgeError::NotImplemented(_) => (StatusCode::NOT_IMPLEMENTED, "not_implemented"),
        ForgeError::Unauthorized => (StatusCode::UNAUTHORIZED, "authentication_error"),
        ForgeError::Overloaded => (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
        ForgeError::Draining => (StatusCode::SERVICE_UNAVAILABLE, "service_unavailable"),
        ForgeError::Poisoned(_) => (StatusCode::INTERNAL_SERVER_ERROR, "executor_poisoned"),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "internal_error"),
    };
    let body = json!({
        "error": {
            "message": err.to_string(),
            "type": err_type,
        }
    });
    (status, Json(body)).into_response()
}

fn unsupported_feature_response(message: impl Into<String>) -> Response {
    let message = message.into();
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": {
                "message": message,
                "type": "unsupported_feature",
                "code": "unsupported_feature",
            }
        })),
    )
        .into_response()
}

fn not_implemented_response(message: impl Into<String>) -> Response {
    let message = message.into();
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(json!({
            "error": {
                "message": message,
                "type": "not_implemented",
                "code": "not_implemented",
            }
        })),
    )
        .into_response()
}

/// Typed rejection reason for OpenAI-compatible `logit_bias` validation.
#[derive(Debug, Clone, PartialEq, Eq)]
enum LogitBiasError {
    InvalidFormat(String),
    UnsupportedFeature(String),
}

/// Validate OpenAI-compatible `logit_bias`: only an absent/null or empty object `{}` is accepted.
fn validate_logit_bias(logit_bias: Option<&Value>) -> Result<(), LogitBiasError> {
    match logit_bias {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Object(map)) if map.is_empty() => Ok(()),
        Some(Value::Object(_)) => Err(LogitBiasError::UnsupportedFeature(
            "logit_bias is not supported; only an empty object `{}` is accepted".to_string(),
        )),
        Some(_) => Err(LogitBiasError::InvalidFormat(
            "logit_bias must be a JSON object or null".to_string(),
        )),
    }
}

fn logit_bias_rejection(logit_bias: Option<&Value>) -> Option<Response> {
    match validate_logit_bias(logit_bias) {
        Ok(()) => None,
        Err(LogitBiasError::UnsupportedFeature(msg)) => Some(unsupported_feature_response(msg)),
        Err(LogitBiasError::InvalidFormat(msg)) => {
            Some(error_response(ForgeError::InvalidRequest(msg)))
        }
    }
}

fn resolve_requested_model(
    engine: &EngineHandle,
    requested: Option<&str>,
) -> Result<String, ForgeError> {
    match requested {
        None | Some("") => Ok(engine.info.primary_model_id().to_string()),
        Some(name) if engine.info.matches_model_name(name) => Ok(name.to_string()),
        Some(name) => Err(ForgeError::InvalidRequest(format!(
            "model `{name}` not found (serving `{}` / canonical `{}`)",
            engine.info.primary_model_id(),
            engine.info.model_id
        ))),
    }
}

// ============================================================================
// Health, Metrics, Models, Ollama Tags/Show
// ============================================================================

async fn health_handler(State(engine): State<EngineHandle>) -> Response {
    if engine.is_healthy() {
        (
            StatusCode::OK,
            Json(json!({
                "status": "ok",
                "model": engine.info.primary_model_id(),
                "poisoned": false,
                "draining": false,
            })),
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "unhealthy",
                "model": engine.info.primary_model_id(),
                "poisoned": engine.is_poisoned(),
                "draining": engine.is_draining(),
                "reason": engine.poison_reason(),
            })),
        )
            .into_response()
    }
}

async fn metrics_handler(State(engine): State<EngineHandle>) -> Response {
    let body = engine.metrics.render_prometheus(&engine.poison);
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
        .into_response()
}

fn superalloy_model_metadata_for_info(info: &crate::runtime::ModelInfo) -> Value {
    let input_modalities: &[&str] = if info.vision_capacity.is_vision_enabled() {
        &["text", "image"]
    } else {
        &["text"]
    };
    let mut map = serde_json::Map::new();
    map.insert("max_model_len".to_string(), json!(info.effective_max_context));
    map.insert("max_concurrency".to_string(), json!(info.max_active));
    map.insert("prefill_chunk_size".to_string(), json!(info.prefill_chunk_size));
    map.insert("input_modalities".to_string(), json!(input_modalities));
    if let Some(ref diff) = info.diffusion {
        let modality = MediaModality::try_from(diff.modality);
        let image_generation = modality == Ok(MediaModality::Image);
        let image_editing = image_generation && diff.supports_edits;
        let video_generation = matches!(
            modality,
            Ok(MediaModality::Video | MediaModality::AudioVideo)
        );
        let audio_video_generation = modality == Ok(MediaModality::AudioVideo);
        let resolutions: Vec<&str> = diff.buckets.iter().map(|b| b.label.as_str()).collect();
        map.insert("image_generation".to_string(), json!(image_generation));
        map.insert("image_editing".to_string(), json!(image_editing));
        map.insert("video_generation".to_string(), json!(video_generation));
        map.insert(
            "audio_video_generation".to_string(),
            json!(audio_video_generation),
        );
        map.insert("resolutions".to_string(), json!(resolutions));
        if let Some(it) = diff.iterations {
            map.insert(
                "iteration_bounds".to_string(),
                json!({
                    "min_steps": it.min_steps,
                    "default_steps": it.default_steps,
                    "max_steps": it.max_steps,
                }),
            );
        }
        map.insert(
            "supported_output_formats".to_string(),
            json!(diff.supported_output_formats),
        );
        map.insert(
            "default_output_format".to_string(),
            json!(diff.default_output_format),
        );
    }
    Value::Object(map)
}

fn superalloy_model_metadata(engine: &EngineHandle) -> Value {
    superalloy_model_metadata_for_info(&engine.info)
}

async fn list_models_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    Json(json!({
        "object": "list",
        "data": [{
            "id": engine.info.primary_model_id(),
            "canonical_model_id": engine.info.model_id,
            "object": "model",
            "created": 0,
            "owned_by": "superalloy",
            "max_model_len": engine.info.effective_max_context,
            "max_concurrency": engine.info.max_active,
            "prefill_chunk_size": engine.info.prefill_chunk_size,
            "page_tokens": engine.info.page_tokens,
            "speculative_method": engine.info.speculative_method,
            "draft_tokens": engine.info.draft_tokens,
            "superalloy": superalloy_model_metadata(&engine),
        }]
    }))
    .into_response()
}

async fn get_model_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Path(model): Path<String>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    if !engine.info.matches_model_name(&model) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": {"message": format!("model `{model}` not found")}})),
        )
            .into_response();
    }
    let (supported_reasoning_efforts, default_reasoning_effort) =
        reasoning_effort_metadata(engine.info.frontend_contract.as_ref());
    Json(json!({
        "id": engine.info.primary_model_id(),
        "canonical_model_id": engine.info.model_id,
        "object": "model",
        "created": 0,
        "owned_by": "superalloy",
        "max_model_len": engine.info.effective_max_context,
        "max_concurrency": engine.info.max_active,
        "prefill_chunk_size": engine.info.prefill_chunk_size,
        "page_tokens": engine.info.page_tokens,
        "speculative_method": engine.info.speculative_method,
        "draft_tokens": engine.info.draft_tokens,
        "superalloy": superalloy_model_metadata(&engine),
        "supported_reasoning_efforts": supported_reasoning_efforts,
        "default_reasoning_effort": default_reasoning_effort,
    }))
    .into_response()
}

async fn ollama_tags_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let primary = engine.info.primary_model_id();
    Json(json!({
        "models": [{
            "name": primary,
            "model": primary,
            "details": {
                "format": "superalloy-ingot",
                "family": engine.info.identity,
            }
        }]
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct OllamaShowRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

async fn ollama_show_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<OllamaShowRequest>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let requested = req.model.or(req.name).unwrap_or_default();
    if !requested.is_empty() && !engine.info.matches_model_name(&requested) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": format!("model `{requested}` not found")})),
        )
            .into_response();
    }
    let (supported_reasoning_efforts, default_reasoning_effort) =
        reasoning_effort_metadata(engine.info.frontend_contract.as_ref());
    Json(json!({
        "modelfile": format!("FROM {}", engine.info.primary_model_id()),
        "details": {
            "format": "superalloy-ingot",
            "family": engine.info.identity,
            "deployment_id": engine.info.deployment_id,
        },
        "model_info": {
            "context_length": engine.info.effective_max_context,
            "vocab_size": engine.info.vocab_size,
            "page_tokens": engine.info.page_tokens,
            "supported_reasoning_efforts": supported_reasoning_efforts,
            "default_reasoning_effort": default_reasoning_effort,
        }
    }))
    .into_response()
}

// ============================================================================
// POST /v1/chat/completions (JSON + SSE)
// ============================================================================

#[derive(Debug, Deserialize)]
struct ChatMessageInput {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default, alias = "reasoning")]
    reasoning_content: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Value>,
}

/// Canonicalize `tool_calls[].function.arguments` from JSON string to parsed object so
/// Jinja chat templates render assistant tool-call turns cleanly.
fn canonicalize_tool_calls(raw: Option<&Value>) -> Option<Value> {
    let mut cloned = raw?.clone();
    if let Some(arr) = cloned.as_array_mut() {
        for tc in arr {
            if let Some(fn_obj) = tc.get_mut("function").and_then(Value::as_object_mut) {
                if let Some(arg_str) = fn_obj.get("arguments").and_then(Value::as_str) {
                    if let Ok(parsed) = serde_json::from_str::<Value>(arg_str) {
                        fn_obj.insert("arguments".to_string(), parsed);
                    }
                }
            }
        }
    }
    Some(cloned)
}

/// Normalize OpenAI chat messages (supporting both plain string `content` and multimodal
/// content-part arrays containing `text` and `image_url` data URIs), taking ownership to avoid
/// cloning multi-100 KiB prompt strings on 8K–128K requests.
fn normalize_chat_messages(
    inputs: Vec<ChatMessageInput>,
) -> Result<(Vec<ChatMessage>, Vec<String>), ForgeError> {
    let mut messages = Vec::with_capacity(inputs.len());
    let mut image_urls = Vec::new();
    for m in inputs {
        let mut content_parts: Option<Vec<Value>> = None;
        let text = match m.content {
            Value::Null => String::new(),
            Value::String(s) => s,
            Value::Array(parts) => {
                let mut buf = String::new();
                let mut structured = Vec::with_capacity(parts.len());
                let mut has_image = false;
                for part in parts {
                    let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                    match ptype {
                        "text" | "input_text" => {
                            if let Some(t) = part.get("text").and_then(Value::as_str) {
                                buf.push_str(t);
                                structured.push(json!({"type": "text", "text": t}));
                            }
                        }
                        "image_url" | "input_image" => {
                            let url = part
                                .get("image_url")
                                .and_then(|iu| {
                                    iu.as_str()
                                        .or_else(|| iu.get("url").and_then(Value::as_str))
                                })
                                .ok_or_else(|| {
                                    ForgeError::InvalidRequest(
                                        "image_url content part missing `image_url.url` string"
                                            .to_string(),
                                    )
                                })?;
                            let img_idx = image_urls.len();
                            image_urls.push(url.to_string());
                            buf.push_str("<image>");
                            structured.push(json!({
                                "type": "image",
                                "image_index": img_idx,
                            }));
                            has_image = true;
                        }
                        other => {
                            return Err(ForgeError::InvalidRequest(format!(
                                "unsupported chat message content part type `{other}`"
                            )));
                        }
                    }
                }
                if has_image {
                    content_parts = Some(structured);
                }
                buf
            }
            _ => {
                return Err(ForgeError::InvalidRequest(
                    "message `content` must be a string or array of content parts".to_string(),
                ));
            }
        };
        messages.push(ChatMessage {
            role: m.role,
            content: text,
            content_parts,
            reasoning_content: m.reasoning_content,
            name: m.name,
            tool_call_id: m.tool_call_id,
            tool_calls: canonicalize_tool_calls(m.tool_calls.as_ref()),
        });
    }
    Ok((messages, image_urls))
}

#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    #[allow(dead_code)]
    include_usage: bool,
    #[serde(default)]
    continuous_usage_stats: bool,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessageInput>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    stop_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    return_token_ids: bool,
    #[serde(default)]
    return_token_timestamps: bool,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    preserve_thinking: Option<bool>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    thinking_token_budget: Option<usize>,
    #[serde(default)]
    chat_template_kwargs: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    logit_bias: Option<Value>,
}

/// Normalized `tool_choice` parsed across OpenAI, Responses, and Anthropic formats (`C4 + #1281`).
#[derive(Debug, Clone, PartialEq, Eq)]
enum ParsedToolChoice {
    None,
    Auto,
    Required,
    Named(String),
}

fn tool_name_from_def(tool: &Value) -> Option<&str> {
    tool.get("function")
        .and_then(|f| f.get("name"))
        .and_then(Value::as_str)
        .or_else(|| tool.get("name").and_then(Value::as_str))
}

fn extract_registered_tool_names(tools: Option<&Value>) -> Vec<String> {
    tools
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(tool_name_from_def)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Extract the parameter JSON schema from an OpenAI-compatible, Responses, or Anthropic tool
/// definition.
fn tool_parameter_schema(tool: &Value) -> Option<&Value> {
    tool.get("function")
        .and_then(|f| f.get("parameters"))
        .or_else(|| tool.get("parameters"))
        .or_else(|| tool.get("input_schema"))
        .or_else(|| tool.get("schema"))
}

/// Build a tool-name -> parameter-schema map for grammar compilation.
fn build_tool_schema_map(tools: Option<&Value>) -> serde_json::Map<String, Value> {
    let mut map = serde_json::Map::new();
    if let Some(arr) = tools.and_then(Value::as_array) {
        for tool in arr {
            if let Some(name) = tool_name_from_def(tool) {
                if let Some(schema) = tool_parameter_schema(tool) {
                    map.insert(name.to_string(), schema.clone());
                }
            }
        }
    }
    map
}

/// Resolve a possibly bare tool name against registered names and look up its parameter schema
/// (`#1384`). Exact matches win; a unique namespaced suffix match resolves cleanly.
fn lookup_tool_schema<'a>(
    schemas: &'a serde_json::Map<String, Value>,
    requested: &str,
    registered_tools: &[String],
) -> Option<&'a Value> {
    if let Some(schema) = schemas.get(requested) {
        return Some(schema);
    }
    let resolved = resolve_registered_tool_name(requested, registered_tools)?;
    schemas.get(&resolved)
}

fn parse_and_resolve_tool_choice(
    tool_choice: Option<&Value>,
    tools: Option<&Value>,
) -> Result<(ParsedToolChoice, Option<Value>), ForgeError> {
    let parsed = match tool_choice {
        None | Some(Value::Null) => ParsedToolChoice::Auto,
        Some(Value::String(s)) => match s.as_str() {
            "none" => ParsedToolChoice::None,
            "auto" => ParsedToolChoice::Auto,
            "required" | "any" => ParsedToolChoice::Required,
            other => {
                return Err(ForgeError::InvalidRequest(format!(
                    "unsupported tool_choice `{other}` (expected `none`, `auto`, `required`, or function object)"
                )));
            }
        },
        Some(Value::Object(obj)) => {
            let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
            match ty {
                "none" => ParsedToolChoice::None,
                "auto" => ParsedToolChoice::Auto,
                "any" | "required" => ParsedToolChoice::Required,
                "function" => {
                    let name = obj
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .or_else(|| obj.get("name").and_then(Value::as_str))
                        .ok_or_else(|| {
                            ForgeError::InvalidRequest(
                                "tool_choice function object missing `function.name`".to_string(),
                            )
                        })?;
                    ParsedToolChoice::Named(name.to_string())
                }
                "tool" => {
                    let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
                        ForgeError::InvalidRequest(
                            "tool_choice tool object missing `name`".to_string(),
                        )
                    })?;
                    ParsedToolChoice::Named(name.to_string())
                }
                other => {
                    return Err(ForgeError::InvalidRequest(format!(
                        "unsupported tool_choice object type `{other}`"
                    )));
                }
            }
        }
        Some(_) => {
            return Err(ForgeError::InvalidRequest(
                "tool_choice must be a string or object".to_string(),
            ));
        }
    };

    match &parsed {
        ParsedToolChoice::None => Ok((parsed, None)),
        ParsedToolChoice::Auto => Ok((parsed, tools.cloned())),
        ParsedToolChoice::Required => {
            let has_tools = tools
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty());
            if !has_tools {
                return Err(ForgeError::InvalidRequest(
                    "tool_choice `required` requires a non-empty `tools` list".to_string(),
                ));
            }
            Ok((parsed, tools.cloned()))
        }
        ParsedToolChoice::Named(target) => {
            let arr = tools
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ForgeError::InvalidRequest(format!(
                        "tool_choice requested tool `{target}` but `tools` is missing or empty"
                    ))
                })?;
            let registered = extract_registered_tool_names(tools);
            let canonical = if registered.iter().any(|name| name == target) {
                target.clone()
            } else {
                resolve_registered_tool_name(target, &registered).ok_or_else(|| {
                    ForgeError::InvalidRequest(format!(
                        "tool_choice requested unknown tool `{target}`"
                    ))
                })?
            };
            let matched: Vec<Value> = arr
                .iter()
                .filter(|t| tool_name_from_def(t) == Some(canonical.as_str()))
                .cloned()
                .collect();
            if matched.is_empty() {
                return Err(ForgeError::InvalidRequest(format!(
                    "tool_choice requested unknown tool `{target}`"
                )));
            }
            Ok((
                ParsedToolChoice::Named(canonical),
                Some(Value::Array(matched)),
            ))
        }
    }
}

/// If `tool_choice` required a named tool and the model emitted raw JSON arguments without
/// wrapping in `<tool_call>` tags, recover the structured tool call cleanly without breaking
/// `<think>`/`<tool_call>` envelopes (`C4 + #1281`).
fn enforce_tool_choice_compliance(
    choice: &ParsedToolChoice,
    content: &mut String,
    tool_calls: &mut Vec<ParsedToolCall>,
) {
    if !tool_calls.is_empty() {
        return;
    }
    if let ParsedToolChoice::Named(target) = choice {
        let trimmed = content.trim();
        if trimmed.starts_with('{') && trimmed.ends_with('}') {
            if serde_json::from_str::<Value>(trimmed).is_ok() {
                tool_calls.push(ParsedToolCall {
                    index: 0,
                    id: generated_id("call_"),
                    name: target.clone(),
                    arguments: trimmed.to_string(),
                });
                content.clear();
            }
        }
    }
}

fn extract_thinking_budget(
    explicit_budget: Option<usize>,
    thinking: Option<&Value>,
) -> Option<usize> {
    if explicit_budget.is_some() {
        return explicit_budget;
    }
    thinking
        .and_then(|t| t.get("budget_tokens"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
}

/// Supported `reasoning_effort` levels (`#1336`).
pub const REASONING_EFFORT_VALUES: [&str; 7] = [
    "none", "minimal", "low", "medium", "high", "xhigh", "max",
];

fn validate_reasoning_effort(effort: Option<String>) -> Result<Option<String>, ForgeError> {
    let Some(raw) = effort else {
        return Ok(None);
    };
    let norm = raw.trim().to_ascii_lowercase();
    if REASONING_EFFORT_VALUES.contains(&norm.as_str()) {
        Ok(Some(norm))
    } else {
        Err(ForgeError::InvalidRequest(format!(
            "unsupported reasoning_effort `{raw}` (expected one of: none, minimal, low, medium, high, xhigh, max)"
        )))
    }
}

/// Resolve `reasoning_effort` using the loaded contract's declared vocabulary when present,
/// falling back to the legacy `none..max` vocabulary for pre-declaration contracts (`#1336`).
fn resolve_reasoning_effort(
    contract: Option<&FrontendContract>,
    effort: Option<String>,
) -> Result<Option<String>, ForgeError> {
    if let Some(fc) = contract {
        if !fc.supported_reasoning_efforts.is_empty() {
            let normalized = effort
                .as_deref()
                .map(|raw| raw.trim().to_ascii_lowercase())
                .filter(|raw| !raw.is_empty());
            return fc
                .resolve_reasoning_effort(normalized.as_deref())
                .map_err(ForgeError::InvalidRequest);
        }
    }
    validate_reasoning_effort(effort)
}

/// Declared reasoning-effort metadata for `/v1/models/{model}` and `/api/show`.
fn reasoning_effort_metadata(contract: Option<&FrontendContract>) -> (Vec<String>, String) {
    match contract {
        Some(fc) if !fc.supported_reasoning_efforts.is_empty() => (
            fc.supported_reasoning_efforts.clone(),
            fc.default_reasoning_effort.clone(),
        ),
        _ => (Vec::new(), String::new()),
    }
}

/// Extract the contract's configured reasoning close marker (empty string means "default").
///
/// Mirrors `detect_output_start` in the frontend parser: an enabled reasoning parser with an
/// empty `close` resolves to the default `</think>` marker rather than no marker at all, so a
/// DSML tool-choice grammar still accepts thinking text terminated by `</think>`.
fn contract_reasoning_close_marker(contract: Option<&FrontendContract>) -> Option<&str> {
    let reasoning = contract.and_then(|fc| fc.reasoning.as_ref())?;
    let kind =
        ReasoningParserKind::try_from(reasoning.kind).unwrap_or(ReasoningParserKind::Unspecified);
    if kind == ReasoningParserKind::Unspecified {
        return None;
    }
    Some(if reasoning.close.is_empty() {
        "</think>"
    } else {
        reasoning.close.as_str()
    })
}

/// Expand selected canonical tool names with unambiguous bare suffixes accepted by
/// `resolve_registered_tool_name`, mirroring the streaming parser's bare-name resolution so
/// constrained DSML sampling never rejects a name the parser would accept, while ambiguous
/// suffixes (two tools sharing a suffix) remain excluded. Also mirrors each canonical tool's
/// parameter schema under its unique bare alias so schema validation is identical either way.
fn expand_dsml_allowed_tool_names(
    selected: &[String],
    registered: &[String],
    schemas: &mut serde_json::Map<String, Value>,
) -> Vec<String> {
    let mut expanded: Vec<String> = Vec::new();
    for canonical in selected {
        if !expanded.iter().any(|existing| existing == canonical) {
            expanded.push(canonical.clone());
        }
        if let Some((_, bare)) = canonical.rsplit_once('.') {
            if !bare.is_empty()
                && !bare.contains(':')
                && resolve_registered_tool_name(bare, registered).as_deref()
                    == Some(canonical.as_str())
            {
                if !expanded.iter().any(|existing| existing == bare) {
                    expanded.push(bare.to_string());
                }
                if let Some(schema) = schemas.get(canonical).cloned() {
                    schemas.entry(bare.to_string()).or_insert(schema);
                }
            }
        }
    }
    expanded
}

/// Compile a DSML tool-choice grammar when the loaded contract declares
/// `ToolParserKind::Dsml` and the request asks for `required` or named tool choice (`#1164`).
fn resolve_dsml_tool_choice_grammar(
    contract: Option<&FrontendContract>,
    choice: &ParsedToolChoice,
    effective_tools: Option<&Value>,
) -> Result<Option<CompiledGrammar>, ForgeError> {
    let Some(fc) = contract else {
        return Ok(None);
    };
    let is_dsml = fc
        .tools
        .as_ref()
        .and_then(|t| ToolParserKind::try_from(t.kind).ok())
        == Some(ToolParserKind::Dsml);
    if !is_dsml {
        return Ok(None);
    }
    let close_marker = contract_reasoning_close_marker(contract);
    let mut schemas = build_tool_schema_map(effective_tools);
    match choice {
        ParsedToolChoice::None | ParsedToolChoice::Auto => Ok(None),
        ParsedToolChoice::Required => {
            let names = extract_registered_tool_names(effective_tools);
            if names.is_empty() {
                return Ok(None);
            }
            let expanded = expand_dsml_allowed_tool_names(&names, &names, &mut schemas);
            let grammar = compile_dsml_tool_choice_grammar(
                DsmlToolChoiceMode::Required(&expanded),
                close_marker,
                Some(&schemas),
            )?;
            Ok(Some(grammar))
        }
        ParsedToolChoice::Named(target) => {
            let names = extract_registered_tool_names(effective_tools);
            let resolved =
                resolve_registered_tool_name(target, &names).unwrap_or_else(|| target.clone());
            if let Some(schema) = lookup_tool_schema(&schemas, &resolved, &names).cloned() {
                schemas.entry(resolved.clone()).or_insert(schema);
            }
            let expanded = expand_dsml_allowed_tool_names(
                std::slice::from_ref(&resolved),
                &names,
                &mut schemas,
            );
            let mode = if expanded.len() == 1 {
                DsmlToolChoiceMode::Named(&expanded[0])
            } else {
                DsmlToolChoiceMode::Required(&expanded)
            };
            let grammar = compile_dsml_tool_choice_grammar(mode, close_marker, Some(&schemas))?;
            Ok(Some(grammar))
        }
    }
}

/// Normalize `/v1/responses` `text.format` into standard `response_format` shape so templates
/// reading either `json_schema` or `response_format.json_schema.schema` receive the schema.
fn normalize_responses_text_format(text: Option<&Value>) -> Option<Value> {
    let fmt = text?.get("format")?;
    if fmt.is_null() {
        return None;
    }
    if fmt.get("type").and_then(Value::as_str) == Some("json_schema") {
        if fmt.get("json_schema").is_some() {
            return Some(fmt.clone());
        }
        if let Some(schema) = fmt.get("schema") {
            let mut inner = serde_json::Map::new();
            inner.insert("schema".to_string(), schema.clone());
            for key in ["name", "strict", "description"] {
                if let Some(v) = fmt.get(key) {
                    inner.insert(key.to_string(), v.clone());
                }
            }
            return Some(json!({
                "type": "json_schema",
                "json_schema": Value::Object(inner),
            }));
        }
    }
    Some(fmt.clone())
}

fn build_template_kwargs(
    reasoning_effort: Option<String>,
    enable_thinking: Option<bool>,
    preserve_thinking: Option<bool>,
    thinking: Option<Value>,
    tool_choice: Option<&Value>,
    response_format: Option<&Value>,
    chat_template_kwargs: Option<BTreeMap<String, Value>>,
) -> Option<BTreeMap<String, Value>> {
    let mut map = chat_template_kwargs.unwrap_or_default();
    if let Some(tc) = tool_choice {
        if !tc.is_null() {
            map.insert("tool_choice".to_string(), tc.clone());
        }
    }
    if let Some(rf) = response_format {
        if !rf.is_null() {
            if !map.contains_key("response_format") {
                map.insert("response_format".to_string(), rf.clone());
            }
            if !map.contains_key("json_schema")
                && rf.get("type").and_then(Value::as_str) == Some("json_schema")
            {
                if let Some(schema) = rf
                    .get("json_schema")
                    .and_then(|j| j.get("schema"))
                    .or_else(|| rf.get("schema"))
                {
                    map.insert("json_schema".to_string(), schema.clone());
                }
            }
        }
    }
    if let Some(t) = thinking {
        if !map.contains_key("enable_thinking") {
            if let Some(b) = t.as_bool() {
                map.insert("enable_thinking".to_string(), json!(b));
            } else if let Some(ty) = t.get("type").and_then(Value::as_str) {
                if ty == "disabled" {
                    map.insert("enable_thinking".to_string(), json!(false));
                } else if ty == "enabled" {
                    map.insert("enable_thinking".to_string(), json!(true));
                }
            }
        }
        map.insert("thinking".to_string(), t);
    }
    if let Some(et) = enable_thinking {
        map.insert("enable_thinking".to_string(), json!(et));
    }
    if let Some(pt) = preserve_thinking {
        map.insert("preserve_thinking".to_string(), json!(pt));
    }
    if let Some(re) = reasoning_effort {
        map.insert("reasoning_effort".to_string(), json!(re));
    }
    if map.is_empty() {
        None
    } else {
        Some(map)
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopField {
    Single(String),
    Multiple(Vec<String>),
}

impl StopField {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopField::Single(s) => vec![s],
            StopField::Multiple(v) => v,
        }
    }
}

/// Compile a root JSON grammar ONLY for explicit `response_format` (`json_schema` / `json_object`).
///
/// C4 + `#1281`: NEVER compile `tools[].function.strict == true` as a raw-JSON root grammar,
/// which would block `<think>` and `<tool_call>` envelopes!
fn extract_grammar(response_format: Option<&Value>) -> Result<Option<CompiledGrammar>, ForgeError> {
    if let Some(rf) = response_format {
        if let Some(js) = rf.get("json_schema").and_then(|j| j.get("schema")) {
            return Ok(Some(CompiledGrammar::from_json_schema(js.clone())?));
        }
        if rf.get("type").and_then(Value::as_str) == Some("json_object") {
            return Ok(Some(CompiledGrammar::from_json_schema(
                json!({"type": "object"}),
            )?));
        }
    }
    Ok(None)
}

// ============================================================================
// POST /tokenize (`#1037`)
// ============================================================================

#[derive(Debug, Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    messages: Option<Vec<ChatMessageInput>>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default = "default_true")]
    add_generation_prompt: bool,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    preserve_thinking: Option<bool>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    chat_template_kwargs: Option<BTreeMap<String, Value>>,
}

fn default_true() -> bool {
    true
}

async fn tokenize_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<TokenizeRequest>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    if let Err(e) = resolve_requested_model(&engine, req.model.as_deref()) {
        return error_response(e);
    }
    let tokens = match (req.prompt, req.messages) {
        (Some(prompt), None) => engine.tokenizer.encode(&prompt),
        (None, Some(msgs)) => {
            let (normalized, _images) = match normalize_chat_messages(msgs) {
                Ok(p) => p,
                Err(e) => return error_response(e),
            };
            let (_tc, effective_tools) =
                match parse_and_resolve_tool_choice(req.tool_choice.as_ref(), req.tools.as_ref()) {
                    Ok(p) => p,
                    Err(e) => return error_response(e),
                };
            let validated_effort = match resolve_reasoning_effort(
                engine.info.frontend_contract.as_ref(),
                req.reasoning_effort,
            ) {
                Ok(e) => e,
                Err(e) => return error_response(e),
            };
            let kwargs = build_template_kwargs(
                validated_effort,
                req.enable_thinking,
                req.preserve_thinking,
                req.thinking,
                req.tool_choice.as_ref(),
                req.response_format.as_ref(),
                req.chat_template_kwargs,
            );
            let rendered = match engine.chat_template.render_with_cuts_and_kwargs(
                &normalized,
                effective_tools.as_ref(),
                req.add_generation_prompt,
                kwargs.as_ref(),
                &engine.tokenizer,
            ) {
                Ok(r) => r,
                Err(e) => return error_response(e),
            };
            rendered.tokens
        }
        (Some(_), Some(_)) => {
            return error_response(ForgeError::InvalidRequest(
                "specify either `prompt` or `messages`, not both".to_string(),
            ));
        }
        (None, None) => {
            return error_response(ForgeError::InvalidRequest(
                "missing `prompt` or `messages` field".to_string(),
            ));
        }
    };

    Json(json!({
        "count": tokens.len(),
        "max_model_len": engine.info.effective_max_context,
        "tokens": tokens,
    }))
    .into_response()
}

async fn chat_completions_handler(
    State(engine): State<EngineHandle>,
    Extension(state): Extension<Arc<ServerState>>,
    request_id_ext: Option<Extension<RequestId>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionsRequest>,
) -> Response {
    let request_started = Instant::now();
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    if engine.info.is_diffusion_only {
        return execute_diffusion_chat_completion(
            engine,
            request_id_from_extension(request_id_ext),
            request_started,
            req,
        )
        .await;
    }
    if let Some(resp) = logit_bias_rejection(req.logit_bias.as_ref()) {
        return resp;
    }
    let skip_prefix_cache_write = has_cache_control_no_store(&headers);
    let sampling = match engine.resolve_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        req.min_p,
        req.repetition_penalty,
        req.presence_penalty,
        req.frequency_penalty,
    ) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let core_parameters = match engine.resolve_core_parameters(req.core_parameters.as_ref()) {
        Ok(cp) => cp,
        Err(e) => return error_response(e),
    };
    let (parsed_tool_choice, effective_tools) =
        match parse_and_resolve_tool_choice(req.tool_choice.as_ref(), req.tools.as_ref()) {
            Ok(pair) => pair,
            Err(e) => return error_response(e),
        };
    let (normalized_messages, image_urls) = match normalize_chat_messages(req.messages) {
        Ok(pair) => pair,
        Err(e) => return error_response(e),
    };
    let packed_vision = if image_urls.is_empty() {
        None
    } else {
        let prep = engine
            .info
            .frontend_contract
            .as_ref()
            .and_then(|fc| fc.image_preprocessor)
            .and_then(|raw| ImagePreprocessorKind::try_from(raw).ok())
            .unwrap_or(ImagePreprocessorKind::Unspecified);
        let layout = engine
            .info
            .frontend_contract
            .as_ref()
            .and_then(|fc| fc.image_layout)
            .and_then(|raw| ImageLayoutKind::try_from(raw).ok())
            .unwrap_or(ImageLayoutKind::Unspecified);
        match pack_image_data_uris(&image_urls, &engine.info.vision_capacity, prep, layout) {
            Ok(packed) => Some(packed),
            Err(e) => return error_response(e),
        }
    };
    let response_format_grammar = match extract_grammar(req.response_format.as_ref()) {
        Ok(g) => g,
        Err(e) => return error_response(e),
    };
    let has_response_format_grammar = response_format_grammar.is_some();
    let tool_choice_grammar = match resolve_dsml_tool_choice_grammar(
        engine.info.frontend_contract.as_ref(),
        &parsed_tool_choice,
        effective_tools.as_ref(),
    ) {
        Ok(g) => g,
        Err(e) => return error_response(e),
    };
    let grammar = response_format_grammar.or(tool_choice_grammar);
    let thinking_token_budget =
        extract_thinking_budget(req.thinking_token_budget, req.thinking.as_ref());
    let effective_enable_thinking =
        if has_response_format_grammar && req.enable_thinking.is_none() {
            Some(false)
        } else {
            req.enable_thinking
        };
    let validated_effort = match resolve_reasoning_effort(
        engine.info.frontend_contract.as_ref(),
        req.reasoning_effort,
    ) {
        Ok(e) => e,
        Err(e) => return error_response(e),
    };
    let template_kwargs = build_template_kwargs(
        validated_effort,
        effective_enable_thinking,
        req.preserve_thinking,
        req.thinking,
        req.tool_choice.as_ref(),
        req.response_format.as_ref(),
        req.chat_template_kwargs,
    );
    let rendered = match engine.chat_template.render_with_cuts_and_kwargs(
        &normalized_messages,
        effective_tools.as_ref(),
        true,
        template_kwargs.as_ref(),
        &engine.tokenizer,
    ) {
        Ok(r) => r,
        Err(e) => return error_response(e),
    };
    let (prompt_tokens, message_cuts, image_tensor_bytes, vision_grid_thw) =
        if let Some(packed) = packed_vision {
            let (tokens, cuts) = match expand_vision_placeholder_tokens_with_cuts(
                &rendered.tokens,
                &rendered.message_cuts,
                &packed,
                &engine.info.vision_capacity,
            ) {
                Ok(v) => v,
                Err(e) => return error_response(e),
            };
            let grid_thw: Vec<[u32; 4]> = packed
                .grid_thw
                .iter()
                .zip(packed.patch_counts.iter())
                .map(|(&[t, gh, gw], &pc)| [t, gh, gw, pc as u32])
                .collect();
            (tokens, cuts, Some(packed.packed_bytes), Some(grid_thw))
        } else {
            (rendered.tokens, rendered.message_cuts, None, None)
        };
    let initial_start = if grammar.is_some() {
        OutputStart::Content
    } else {
        detect_output_start(
            engine.info.frontend_contract.as_ref(),
            &rendered.text,
            &prompt_tokens,
            &engine.tokenizer,
        )
    };
    let token_stops = req
        .stop_token_ids
        .map(|ids| ids.into_iter().map(|id| vec![id]).collect())
        .unwrap_or_default();
    let string_stops = req.stop.map(StopField::into_vec).unwrap_or_default();
    let stops = match StopConfig::new(token_stops, string_stops) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };

    let max_output = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(256)
        .max(1);
    let model_name = match resolve_requested_model(&engine, req.model.as_deref()) {
        Ok(m) => m,
        Err(e) => return error_response(e),
    };
    let initial_recipient = if grammar.is_some() {
        None
    } else {
        detect_recipient_start_name(engine.info.frontend_contract.as_ref(), &rendered.text)
    };
    let registered_tool_names = extract_registered_tool_names(effective_tools.as_ref());
    let prompt_token_count = prompt_tokens.len();
    let continuous_usage_stats = req
        .stream_options
        .as_ref()
        .map(|s| s.continuous_usage_stats)
        .unwrap_or(false);
    let infer = InferenceRequest {
        prompt_tokens,
        message_cuts,
        initial_start,
        max_output_tokens: max_output,
        sampling,
        core_parameters,
        cache_salt: req.cache_salt,
        skip_prefix_cache_write,
        thinking_token_budget,
        disable_tool_parsing: parsed_tool_choice == ParsedToolChoice::None,
        registered_tool_names,
        initial_recipient,
        seed: req.seed.unwrap_or_else(default_request_seed),
        verbatim: false,
        stops,
        grammar,
        image_tensor_bytes,
        vision_grid_thw,
    };

    let (req_id, mut rx) = match engine.submit(infer) {
        Ok(pair) => pair,
        Err(e) => return error_response(e),
    };
    let mut deadlines = RequestDeadlines::new(request_started, &state.config);
    let id = generated_id("chatcmpl-");
    let created = unix_timestamp_s();
    let return_ids = req.return_token_ids;
    let return_ts = req.return_token_timestamps;

    if req.stream {
        let guard = CancelGuard::new(req_id, engine.clone());
        // Only prefetch the first event when a deadline is configured (so an expired
        // queue/request timeout can still return `504`). Without timeouts, construct the
        // SSE response immediately so headers flush and the 15 s keepalive stays active
        // during long prefills.
        let first_event = if deadlines.has_any_timeout() {
            match await_first_stream_event(&mut rx, &mut deadlines).await {
                Ok(event) => event,
                Err(kind) => return timeout_error_response(kind),
            }
        } else {
            None
        };
        let stream_log = StreamLogGuard::new(
            request_id_from_extension(request_id_ext),
            "POST",
            "/v1/chat/completions",
            request_started,
        );
        let stream = build_chat_sse_stream(
            id,
            created,
            model_name,
            return_ids,
            return_ts,
            continuous_usage_stats,
            prompt_token_count,
            rx,
            guard,
            deadlines,
            first_event,
            stream_log,
        );
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("keepalive"))
            .into_response();
    }

    // Non-streaming JSON accumulation (with CancelGuard for client disconnects, H8).
    let mut guard = CancelGuard::new(req_id, engine.clone());
    let mut full_content = String::new();
    let mut full_reasoning = String::new();
    let mut full_tools: Vec<ParsedToolCall> = Vec::new();
    let mut all_ids: Vec<u32> = Vec::new();
    let mut all_ts: Vec<u64> = Vec::new();
    let mut finish_reason = FinishReason::Stop;
    let mut prompt_tokens = 0usize;
    let mut cached_prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;

    loop {
        let ev = match recv_stream_event(&mut rx, &mut deadlines).await {
            StreamRecv::Event(ev) => ev,
            StreamRecv::Timeout(kind) => return timeout_error_response(kind),
            StreamRecv::Closed => break,
        };
        match ev {
            StreamEvent::Delta {
                content,
                reasoning,
                tool_calls,
                token_ids,
                token_timestamps_ms,
            } => {
                full_content.push_str(&content);
                full_reasoning.push_str(&reasoning);
                full_tools.extend(tool_calls);
                if return_ids {
                    all_ids.extend(token_ids);
                }
                if return_ts {
                    all_ts.extend(token_timestamps_ms);
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_prompt_tokens: cpt,
                completion_tokens: ct,
            } => {
                guard.disarm();
                finish_reason = fr;
                prompt_tokens = pt;
                cached_prompt_tokens = cpt;
                completion_tokens = ct;
                break;
            }
            StreamEvent::Error { message, poisoned } => {
                guard.disarm();
                return error_response(if poisoned {
                    ForgeError::Poisoned(message)
                } else {
                    ForgeError::Frontend(message)
                });
            }
        }
    }

    enforce_tool_choice_compliance(&parsed_tool_choice, &mut full_content, &mut full_tools);

    let mut message = json!({
        "role": "assistant",
        "content": full_content,
    });
    if !full_reasoning.is_empty() {
        message["reasoning_content"] = json!(full_reasoning);
    }
    if !full_tools.is_empty() {
        message["tool_calls"] = format_tool_calls_json(&full_tools);
    }

    let mut choice = json!({
        "index": 0,
        "message": message,
        "finish_reason": finish_reason_str(finish_reason, !full_tools.is_empty()),
    });
    if return_ids {
        choice["token_ids"] = json!(all_ids);
    }
    if return_ts {
        choice["token_timestamps"] = json!(all_ts);
    }

    Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [choice],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": cached_prompt_tokens,
            }
        }
    }))
    .into_response()
}

#[derive(Serialize)]
struct SseChatDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAiToolCall<'a>>>,
}

#[derive(Serialize)]
struct SseChatChoice<'a> {
    index: usize,
    delta: SseChatDelta<'a>,
    finish_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    token_ids: Option<&'a [u32]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    token_timestamps: Option<&'a [u64]>,
}

#[derive(Serialize)]
struct SseUsagePromptDetails {
    cached_tokens: usize,
}

#[derive(Serialize)]
struct SseChatUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_tokens_details: Option<SseUsagePromptDetails>,
}

#[derive(Serialize)]
struct SseChatChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [SseChatChoice<'a>; 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<SseChatUsage>,
}

struct ChatSseState {
    id: String,
    model_name: String,
    rx: tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
    role_sent: bool,
    had_tool_calls: bool,
    cum_completion_tokens: usize,
    done_stage: u8,
    guard: CancelGuard,
    deadlines: RequestDeadlines,
    pending: Option<StreamEvent>,
    stream_log: StreamLogGuard,
}

#[allow(clippy::too_many_arguments)]
fn build_chat_sse_stream(
    id: String,
    created: u64,
    model_name: String,
    return_ids: bool,
    return_ts: bool,
    continuous_usage_stats: bool,
    prompt_tokens: usize,
    rx: tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
    guard: CancelGuard,
    deadlines: RequestDeadlines,
    first_event: Option<StreamEvent>,
    stream_log: StreamLogGuard,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let state = ChatSseState {
        id,
        model_name,
        rx,
        role_sent: false,
        had_tool_calls: false,
        cum_completion_tokens: 0,
        done_stage: 0,
        guard,
        deadlines,
        pending: first_event,
        stream_log,
    };

    futures_util::stream::unfold(state, move |mut st| async move {
        if st.done_stage == 2 {
            return None;
        }
        if st.done_stage == 1 {
            st.done_stage = 2;
            return Some((Ok(Event::default().data("[DONE]")), st));
        }
        let ev = if let Some(ev) = st.pending.take() {
            ev
        } else {
            match recv_stream_event(&mut st.rx, &mut st.deadlines).await {
                StreamRecv::Event(ev) => ev,
                StreamRecv::Timeout(kind) => {
                    st.guard.cancel_now();
                    st.stream_log.set_outcome("timeout");
                    st.done_stage = 2;
                    return Some((Ok(timeout_sse_error_event(kind)), st));
                }
                StreamRecv::Closed => return None,
            }
        };
        match ev {
            StreamEvent::Delta {
                content,
                reasoning,
                tool_calls,
                token_ids,
                token_timestamps_ms,
            } => {
                st.cum_completion_tokens += token_ids.len();
                // Delayed role delta: attach `"role": "assistant"` only on the FIRST
                // resolved visible token chunk!
                let role = if !st.role_sent {
                    st.role_sent = true;
                    Some("assistant")
                } else {
                    None
                };
                let tool_calls_out = if !tool_calls.is_empty() {
                    st.had_tool_calls = true;
                    Some(
                        tool_calls
                            .iter()
                            .map(|c| OpenAiToolCall {
                                index: c.index,
                                id: &c.id,
                                kind: "function",
                                function: OpenAiToolFunction {
                                    name: &c.name,
                                    arguments: &c.arguments,
                                },
                            })
                            .collect(),
                    )
                } else {
                    None
                };
                let chunk = SseChatChunk {
                    id: &st.id,
                    object: "chat.completion.chunk",
                    created,
                    model: &st.model_name,
                    choices: [SseChatChoice {
                        index: 0,
                        delta: SseChatDelta {
                            role,
                            content: if content.is_empty() {
                                None
                            } else {
                                Some(content.as_str())
                            },
                            reasoning_content: if reasoning.is_empty() {
                                None
                            } else {
                                Some(reasoning.as_str())
                            },
                            tool_calls: tool_calls_out,
                        },
                        finish_reason: None,
                        token_ids: if return_ids {
                            Some(token_ids.as_slice())
                        } else {
                            None
                        },
                        token_timestamps: if return_ts {
                            Some(token_timestamps_ms.as_slice())
                        } else {
                            None
                        },
                    }],
                    usage: if continuous_usage_stats {
                        Some(SseChatUsage {
                            prompt_tokens,
                            completion_tokens: st.cum_completion_tokens,
                            total_tokens: prompt_tokens + st.cum_completion_tokens,
                            prompt_tokens_details: None,
                        })
                    } else {
                        None
                    },
                };
                let data = serde_json::to_string(&chunk).unwrap_or_else(|_| "{}".to_string());
                Some((Ok(Event::default().data(data)), st))
            }
            StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
            } => {
                st.guard.completed = true;
                st.stream_log.set_outcome("completed");
                st.done_stage = 1;
                let chunk = SseChatChunk {
                    id: &st.id,
                    object: "chat.completion.chunk",
                    created,
                    model: &st.model_name,
                    choices: [SseChatChoice {
                        index: 0,
                        delta: SseChatDelta {
                            role: None,
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: Some(finish_reason_str(finish_reason, st.had_tool_calls)),
                        token_ids: None,
                        token_timestamps: None,
                    }],
                    usage: Some(SseChatUsage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                        prompt_tokens_details: Some(SseUsagePromptDetails {
                            cached_tokens: cached_prompt_tokens,
                        }),
                    }),
                };
                let data = serde_json::to_string(&chunk).unwrap_or_else(|_| "{}".to_string());
                Some((Ok(Event::default().data(data)), st))
            }
            StreamEvent::Error { message, poisoned } => {
                // Gate G7: terminal SSE `error` event WITHOUT `[DONE]`!
                st.guard.completed = true;
                st.stream_log.set_outcome("error");
                st.done_stage = 2;
                let payload = json!({
                    "error": {
                        "message": message,
                        "type": if poisoned { "executor_poisoned" } else { "server_error" },
                    }
                });
                let ev = Event::default().event("error").data(payload.to_string());
                Some((Ok(ev), st))
            }
        }
    })
}

// ============================================================================
// POST /v1/completions (JSON + SSE)
// ============================================================================

#[derive(Debug, Deserialize)]
struct CompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    return_token_ids: bool,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    logit_bias: Option<Value>,
}

async fn completions_handler(
    State(engine): State<EngineHandle>,
    Extension(state): Extension<Arc<ServerState>>,
    request_id_ext: Option<Extension<RequestId>>,
    headers: HeaderMap,
    Json(req): Json<CompletionsRequest>,
) -> Response {
    let request_started = Instant::now();
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    if engine.info.is_diffusion_only {
        return unsupported_feature_response(
            "/v1/completions is not supported on a diffusion-only core",
        );
    }
    if let Some(resp) = logit_bias_rejection(req.logit_bias.as_ref()) {
        return resp;
    }
    let skip_prefix_cache_write = has_cache_control_no_store(&headers);
    let sampling = match engine.resolve_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        req.min_p,
        None,
        None,
        None,
    ) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let core_parameters = match engine.resolve_core_parameters(req.core_parameters.as_ref()) {
        Ok(cp) => cp,
        Err(e) => return error_response(e),
    };
    let stops = match StopConfig::new(vec![], req.stop.map(StopField::into_vec).unwrap_or_default())
    {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let tokens = engine.tokenizer.encode(&req.prompt);
    let model_name = match resolve_requested_model(&engine, req.model.as_deref()) {
        Ok(m) => m,
        Err(e) => return error_response(e),
    };
    let infer = InferenceRequest {
        prompt_tokens: tokens,
        message_cuts: Vec::new(),
        initial_start: OutputStart::Content,
        max_output_tokens: req.max_tokens.unwrap_or(128).max(1),
        sampling,
        core_parameters,
        cache_salt: req.cache_salt,
        skip_prefix_cache_write,
        thinking_token_budget: None,
        disable_tool_parsing: true,
        registered_tool_names: Vec::new(),
        initial_recipient: None,
        seed: req.seed.unwrap_or_else(default_request_seed),
        verbatim: true,
        stops,
        grammar: None,
        image_tensor_bytes: None,
        vision_grid_thw: None,
    };
    let (req_id, mut rx) = match engine.submit(infer) {
        Ok(pair) => pair,
        Err(e) => return error_response(e),
    };
    let mut deadlines = RequestDeadlines::new(request_started, &state.config);
    let id = generated_id("cmpl-");
    let created = unix_timestamp_s();

    if req.stream {
        #[derive(Serialize)]
        struct SseTextChoice<'a> {
            index: usize,
            text: &'a str,
            finish_reason: Option<&'static str>,
        }
        #[derive(Serialize)]
        struct SseTextChunk<'a> {
            id: &'a str,
            object: &'static str,
            created: u64,
            model: &'a str,
            choices: [SseTextChoice<'a>; 1],
        }
        let guard = CancelGuard::new(req_id, engine.clone());
        // Without configured timeouts, return SSE headers immediately (no first-event
        // prefetch) so the 15 s keepalive stays active during long prefills.
        let first_event = if deadlines.has_any_timeout() {
            match await_first_stream_event(&mut rx, &mut deadlines).await {
                Ok(event) => event,
                Err(kind) => return timeout_error_response(kind),
            }
        } else {
            None
        };
        let stream_log = StreamLogGuard::new(
            request_id_from_extension(request_id_ext),
            "POST",
            "/v1/completions",
            request_started,
        );
        let stream = futures_util::stream::unfold(
            (
                id,
                model_name,
                rx,
                0u8,
                guard,
                deadlines,
                first_event,
                stream_log,
            ),
            move |(
                id,
                model_name,
                mut rx,
                mut done_stage,
                mut guard,
                mut deadlines,
                mut pending,
                mut stream_log,
            )| async move {
                if done_stage == 2 {
                    return None;
                }
                if done_stage == 1 {
                    done_stage = 2;
                    return Some((
                        Ok::<Event, Infallible>(Event::default().data("[DONE]")),
                        (
                            id,
                            model_name,
                            rx,
                            done_stage,
                            guard,
                            deadlines,
                            pending,
                            stream_log,
                        ),
                    ));
                }
                let ev = if let Some(ev) = pending.take() {
                    ev
                } else {
                    match recv_stream_event(&mut rx, &mut deadlines).await {
                        StreamRecv::Event(ev) => ev,
                        StreamRecv::Timeout(kind) => {
                            guard.cancel_now();
                            stream_log.set_outcome("timeout");
                            done_stage = 2;
                            return Some((
                                Ok(timeout_sse_error_event(kind)),
                                (
                                    id,
                                    model_name,
                                    rx,
                                    done_stage,
                                    guard,
                                    deadlines,
                                    pending,
                                    stream_log,
                                ),
                            ));
                        }
                        StreamRecv::Closed => return None,
                    }
                };
                match ev {
                    StreamEvent::Delta { content, .. } => {
                        let chunk = SseTextChunk {
                            id: &id,
                            object: "text_completion",
                            created,
                            model: &model_name,
                            choices: [SseTextChoice {
                                index: 0,
                                text: &content,
                                finish_reason: None,
                            }],
                        };
                        let data =
                            serde_json::to_string(&chunk).unwrap_or_else(|_| "{}".to_string());
                        Some((
                            Ok(Event::default().data(data)),
                            (
                                id,
                                model_name,
                                rx,
                                done_stage,
                                guard,
                                deadlines,
                                pending,
                                stream_log,
                            ),
                        ))
                    }
                    StreamEvent::Done { finish_reason, .. } => {
                        guard.disarm();
                        stream_log.set_outcome("completed");
                        done_stage = 1;
                        let chunk = SseTextChunk {
                            id: &id,
                            object: "text_completion",
                            created,
                            model: &model_name,
                            choices: [SseTextChoice {
                                index: 0,
                                text: "",
                                finish_reason: Some(finish_reason_str(finish_reason, false)),
                            }],
                        };
                        let data =
                            serde_json::to_string(&chunk).unwrap_or_else(|_| "{}".to_string());
                        Some((
                            Ok(Event::default().data(data)),
                            (
                                id,
                                model_name,
                                rx,
                                done_stage,
                                guard,
                                deadlines,
                                pending,
                                stream_log,
                            ),
                        ))
                    }
                    StreamEvent::Error { message, .. } => {
                        guard.disarm();
                        stream_log.set_outcome("error");
                        done_stage = 2;
                        Some((
                            Ok(Event::default()
                                .event("error")
                                .data(json!({"error": {"message": message}}).to_string())),
                            (
                                id,
                                model_name,
                                rx,
                                done_stage,
                                guard,
                                deadlines,
                                pending,
                                stream_log,
                            ),
                        ))
                    }
                }
            },
        );
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
    }

    let mut guard = CancelGuard::new(req_id, engine.clone());
    let mut text = String::new();
    let mut token_ids = Vec::new();
    let mut finish_reason = FinishReason::Stop;
    let mut pt = 0;
    let mut cached_pt = 0;
    let mut ct = 0;
    loop {
        let ev = match recv_stream_event(&mut rx, &mut deadlines).await {
            StreamRecv::Event(ev) => ev,
            StreamRecv::Timeout(kind) => return timeout_error_response(kind),
            StreamRecv::Closed => break,
        };
        match ev {
            StreamEvent::Delta {
                content,
                token_ids: ids,
                ..
            } => {
                text.push_str(&content);
                if req.return_token_ids {
                    token_ids.extend(ids);
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
            } => {
                guard.disarm();
                finish_reason = fr;
                pt = prompt_tokens;
                cached_pt = cached_prompt_tokens;
                ct = completion_tokens;
                break;
            }
            StreamEvent::Error { message, poisoned } => {
                guard.disarm();
                return error_response(if poisoned {
                    ForgeError::Poisoned(message)
                } else {
                    ForgeError::Frontend(message)
                });
            }
        }
    }

    let mut choice = json!({
        "index": 0,
        "text": text,
        "finish_reason": finish_reason_str(finish_reason, false),
    });
    if req.return_token_ids {
        choice["token_ids"] = json!(token_ids);
    }

    Json(json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [choice],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "prompt_tokens_details": {
                "cached_tokens": cached_pt,
            }
        }
    }))
    .into_response()
}

// ============================================================================
// POST /v1/responses (JSON + SSE) & GET /v1/responses (WebSocket `#899`)
// ============================================================================

#[derive(Debug, Deserialize)]
struct ResponsesRequest {
    #[serde(default)]
    model: Option<String>,
    input: Value,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    text: Option<Value>,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    thinking_token_budget: Option<usize>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
}

// ============================================================================
// Responses Remote Compaction V2 codec & input resolution (#1518)
// ============================================================================

const COMPACTION_BLOB_PREFIX: &str = "cmp1:";

/// Encode a compacted continuation payload as `cmp1:<base64(payload_json || blake2b128_tag)>`.
fn encode_compaction_blob(payload: &Value) -> Result<String, ForgeError> {
    let payload_bytes = serde_json::to_vec(payload).map_err(|e| {
        ForgeError::InvalidRequest(format!("failed to serialize compaction payload: {e}"))
    })?;
    let tag = compaction_integrity_tag(&payload_bytes);
    let mut combined = Vec::with_capacity(payload_bytes.len() + tag.len());
    combined.extend_from_slice(&payload_bytes);
    combined.extend_from_slice(&tag);
    Ok(format!(
        "{COMPACTION_BLOB_PREFIX}{}",
        base64_encode(&combined)
    ))
}

/// Decode and integrity-verify a compacted continuation blob. Fails closed on malformed input.
fn decode_compaction_blob(blob: &str) -> Result<Value, ForgeError> {
    let encoded = blob.strip_prefix(COMPACTION_BLOB_PREFIX).ok_or_else(|| {
        ForgeError::InvalidRequest(
            "malformed compaction `encrypted_content` (missing `cmp1:` prefix)".to_string(),
        )
    })?;
    let combined = base64_decode(encoded)?;
    if combined.len() <= 16 {
        return Err(ForgeError::InvalidRequest(
            "malformed compaction `encrypted_content` (truncated payload)".to_string(),
        ));
    }
    let split = combined.len() - 16;
    let (payload_bytes, tag) = combined.split_at(split);
    let expected = compaction_integrity_tag(payload_bytes);
    if !constant_time_eq(tag, &expected) {
        return Err(ForgeError::InvalidRequest(
            "compaction `encrypted_content` integrity check failed".to_string(),
        ));
    }
    serde_json::from_slice(payload_bytes).map_err(|e| {
        ForgeError::InvalidRequest(format!(
            "malformed compaction `encrypted_content` payload: {e}"
        ))
    })
}

fn compaction_integrity_tag(payload: &[u8]) -> [u8; 16] {
    let mut hasher = Blake2b::<U16>::new();
    hasher.update(b"superalloy-compaction-v2\0");
    hasher.update(payload);
    let digest = hasher.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest);
    out
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn base64_decode(input: &str) -> Result<Vec<u8>, ForgeError> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if bytes.len() % 4 != 0 {
        return Err(ForgeError::InvalidRequest(
            "malformed compaction `encrypted_content` base64 length".to_string(),
        ));
    }
    let chunk_count = bytes.len() / 4;
    let mut out = Vec::with_capacity(chunk_count * 3);
    for (ci, chunk) in bytes.chunks(4).enumerate() {
        let is_last = ci + 1 == chunk_count;
        let mut vals = [0u32; 4];
        let mut pad = 0usize;
        for (i, &b) in chunk.iter().enumerate() {
            if b == b'=' {
                if !is_last || i < 2 {
                    return Err(ForgeError::InvalidRequest(
                        "malformed compaction `encrypted_content` base64 padding".to_string(),
                    ));
                }
                pad += 1;
                vals[i] = 0;
                continue;
            }
            if pad > 0 {
                return Err(ForgeError::InvalidRequest(
                    "malformed compaction `encrypted_content` base64 padding".to_string(),
                ));
            }
            vals[i] = match b {
                b'A'..=b'Z' => u32::from(b - b'A'),
                b'a'..=b'z' => u32::from(b - b'a') + 26,
                b'0'..=b'9' => u32::from(b - b'0') + 52,
                b'+' => 62,
                b'/' => 63,
                _ => {
                    return Err(ForgeError::InvalidRequest(
                        "malformed compaction `encrypted_content` base64 alphabet".to_string(),
                    ));
                }
            };
        }
        if pad > 2 {
            return Err(ForgeError::InvalidRequest(
                "malformed compaction `encrypted_content` base64 padding".to_string(),
            ));
        }
        let triple = (vals[0] << 18) | (vals[1] << 12) | (vals[2] << 6) | vals[3];
        out.push((triple >> 16) as u8);
        if pad < 2 {
            out.push((triple >> 8) as u8);
        }
        if pad < 1 {
            out.push(triple as u8);
        }
    }
    Ok(out)
}

fn merge_tool_definitions(out: &mut Vec<Value>, additions: &[Value]) {
    for tool in additions {
        if let Some(name) = tool_name_from_def(tool) {
            if let Some(existing) = out
                .iter_mut()
                .find(|candidate| tool_name_from_def(candidate) == Some(name))
            {
                *existing = tool.clone();
            } else {
                out.push(tool.clone());
            }
        } else {
            out.push(tool.clone());
        }
    }
}

fn collect_tool_definitions(value: Option<&Value>, out: &mut Vec<Value>) -> Result<(), ForgeError> {
    let Some(value) = value else {
        return Ok(());
    };
    if value.is_null() {
        return Ok(());
    }
    let arr = value.as_array().ok_or_else(|| {
        ForgeError::InvalidRequest("`tools` must be an array of tool definitions".to_string())
    })?;
    merge_tool_definitions(out, arr);
    Ok(())
}

#[derive(Debug, Clone)]
struct ResponsesInputResolution {
    input: Value,
    tools: Option<Value>,
    compaction_trigger: bool,
}

/// Resolve Responses `input` items: replay prior `compaction` blobs, merge
/// `additional_tools`, and detect a terminal `compaction_trigger`.
///
/// Tool definition precedence is compacted base < `additional_tools` < current request
/// top-level `tools`, so a replayed compaction blob can never clobber a newer schema
/// supplied by the caller's current request.
fn resolve_responses_input(
    input: &Value,
    request_tools: Option<&Value>,
) -> Result<ResponsesInputResolution, ForgeError> {
    let Some(arr) = input.as_array() else {
        let mut tools_vec: Vec<Value> = Vec::new();
        collect_tool_definitions(request_tools, &mut tools_vec)?;
        let tools = if tools_vec.is_empty() {
            request_tools.cloned()
        } else {
            Some(Value::Array(tools_vec))
        };
        return Ok(ResponsesInputResolution {
            input: input.clone(),
            tools,
            compaction_trigger: false,
        });
    };

    let mut compacted_tools: Vec<Value> = Vec::new();
    let mut additional_tools: Vec<Value> = Vec::new();
    let mut items: Vec<Value> = Vec::with_capacity(arr.len());
    let mut compaction_trigger = false;
    for (idx, item) in arr.iter().enumerate() {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
        match item_type {
            "compaction_trigger" => {
                if idx + 1 != arr.len() {
                    return Err(ForgeError::InvalidRequest(
                        "`compaction_trigger` must be the final input item".to_string(),
                    ));
                }
                compaction_trigger = true;
            }
            "compaction" => {
                let blob = item
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ForgeError::InvalidRequest(
                            "compaction input item missing string `encrypted_content`".to_string(),
                        )
                    })?;
                let payload = decode_compaction_blob(blob)?;
                let payload_obj = payload.as_object().ok_or_else(|| {
                    ForgeError::InvalidRequest(
                        "compaction payload must be a JSON object".to_string(),
                    )
                })?;
                if payload_obj.get("version").and_then(Value::as_u64) != Some(1) {
                    return Err(ForgeError::InvalidRequest(
                        "unsupported compaction payload version".to_string(),
                    ));
                }
                let stored_input = payload_obj
                    .get("input")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        ForgeError::InvalidRequest(
                            "compaction payload missing `input` array".to_string(),
                        )
                    })?;
                items.extend(stored_input.iter().cloned());
                if let Some(stored_tools) = payload_obj.get("tools") {
                    collect_tool_definitions(Some(stored_tools), &mut compacted_tools)?;
                }
            }
            "additional_tools" => {
                let additional = item.get("tools").ok_or_else(|| {
                    ForgeError::InvalidRequest(
                        "`additional_tools` input item missing `tools` array".to_string(),
                    )
                })?;
                collect_tool_definitions(Some(additional), &mut additional_tools)?;
            }
            _ => items.push(item.clone()),
        }
    }

    let mut tools_vec: Vec<Value> = Vec::new();
    merge_tool_definitions(&mut tools_vec, &compacted_tools);
    merge_tool_definitions(&mut tools_vec, &additional_tools);
    collect_tool_definitions(request_tools, &mut tools_vec)?;
    let tools = if tools_vec.is_empty() {
        None
    } else {
        Some(Value::Array(tools_vec))
    };
    Ok(ResponsesInputResolution {
        input: Value::Array(items),
        tools,
        compaction_trigger,
    })
}

fn build_compaction_payload(input: &Value, tools: Option<&Value>) -> Value {
    let mut payload = json!({
        "version": 1,
        "input": input.clone(),
    });
    if let Some(tools) = tools {
        if !tools.is_null() {
            payload["tools"] = tools.clone();
        }
    }
    payload
}

fn build_compaction_output_item(payload: &Value) -> Result<Value, ForgeError> {
    let encrypted_content = encode_compaction_blob(payload)?;
    Ok(json!({
        "type": "compaction",
        "id": generated_id("cmp_"),
        "encrypted_content": encrypted_content,
    }))
}

fn compaction_response_events(resp_id: &str, model_name: &str, item: &Value) -> Vec<Event> {
    let usage = json!({
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "input_tokens_details": { "cached_tokens": 0 }
    });
    vec![
        Event::default().event("response.created").data(
            json!({
                "type": "response.created",
                "response": {"id": resp_id, "model": model_name, "status": "in_progress"}
            })
            .to_string(),
        ),
        Event::default().event("response.output_item.added").data(
            json!({
                "type": "response.output_item.added",
                "response_id": resp_id,
                "output_index": 0,
                "item": item,
            })
            .to_string(),
        ),
        Event::default().event("response.output_item.done").data(
            json!({
                "type": "response.output_item.done",
                "response_id": resp_id,
                "output_index": 0,
                "item": item,
            })
            .to_string(),
        ),
        Event::default().event("response.completed").data(
            json!({
                "type": "response.completed",
                "response": {
                    "id": resp_id,
                    "model": model_name,
                    "status": "completed",
                    "output_text": "",
                    "output": [item],
                    "usage": usage,
                }
            })
            .to_string(),
        ),
    ]
}

fn compaction_json_response(resp_id: &str, model_name: &str, item: &Value) -> Response {
    Json(json!({
        "id": resp_id,
        "object": "response",
        "status": "completed",
        "model": model_name,
        "output_text": "",
        "output": [item],
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "input_tokens_details": { "cached_tokens": 0 }
        }
    }))
    .into_response()
}

fn compaction_sse_response(resp_id: String, model_name: String, item: Value) -> Response {
    let events = compaction_response_events(&resp_id, &model_name, &item);
    let stream = futures_util::stream::iter(events.into_iter().map(Ok::<Event, Infallible>));
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

fn extract_responses_content(
    content_val: &Value,
    next_image_index: &mut usize,
) -> (String, Option<Vec<Value>>) {
    match content_val {
        Value::String(s) => (s.clone(), None),
        Value::Array(parts) => {
            let mut buf = String::new();
            let mut structured = Vec::with_capacity(parts.len());
            let mut has_image = false;
            for part in parts {
                if let Some(s) = part.as_str() {
                    buf.push_str(s);
                    structured.push(json!({"type": "text", "text": s}));
                } else {
                    let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                    match ptype {
                        "input_text" | "text" | "output_text" | "" => {
                            if let Some(t) = part.get("text").and_then(Value::as_str) {
                                buf.push_str(t);
                                structured.push(json!({"type": "text", "text": t}));
                            }
                        }
                        "input_image" | "image_url" => {
                            let img_idx = *next_image_index;
                            *next_image_index += 1;
                            buf.push_str("<image>");
                            structured.push(json!({
                                "type": "image",
                                "image_index": img_idx,
                            }));
                            has_image = true;
                        }
                        _ => {}
                    }
                }
            }
            (buf, has_image.then_some(structured))
        }
        Value::Null => (String::new(), None),
        other => (other.to_string(), None),
    }
}

fn input_value_to_messages(input: &Value) -> Vec<ChatMessage> {
    if let Some(s) = input.as_str() {
        return vec![ChatMessage {
            role: "user".to_string(),
            content: s.to_string(),
            content_parts: None,
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
    }
    if let Some(arr) = input.as_array() {
        let mut msgs = Vec::with_capacity(arr.len());
        let mut next_image_index = 0usize;
        for item in arr {
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            if matches!(
                item_type,
                "compaction_trigger" | "compaction" | "additional_tools"
            ) {
                continue;
            }
            let role = item
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user")
                .to_string();
            let (content, content_parts) = match item.get("content") {
                Some(c) => extract_responses_content(c, &mut next_image_index),
                None => (
                    item.get("text")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| item.to_string()),
                    None,
                ),
            };
            let reasoning_content = item
                .get("reasoning_content")
                .or_else(|| item.get("reasoning"))
                .and_then(Value::as_str)
                .map(str::to_string);
            msgs.push(ChatMessage {
                role,
                content,
                content_parts,
                reasoning_content,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            });
        }
        if !msgs.is_empty() {
            return msgs;
        }
    }
    vec![ChatMessage {
        role: "user".to_string(),
        content: input.to_string(),
        content_parts: None,
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: None,
    }]
}

async fn responses_http_handler(
    State(engine): State<EngineHandle>,
    Extension(state): Extension<Arc<ServerState>>,
    request_id_ext: Option<Extension<RequestId>>,
    headers: HeaderMap,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    let request_started = Instant::now();
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    if engine.info.is_diffusion_only {
        return unsupported_feature_response(
            "/v1/responses is not supported on a diffusion-only core",
        );
    }
    let resolved_input = match resolve_responses_input(&req.input, req.tools.as_ref()) {
        Ok(r) => r,
        Err(e) => return error_response(e),
    };
    if resolved_input.compaction_trigger {
        let model_name = match resolve_requested_model(&engine, req.model.as_deref()) {
            Ok(m) => m,
            Err(e) => return error_response(e),
        };
        let payload = build_compaction_payload(&resolved_input.input, resolved_input.tools.as_ref());
        let item = match build_compaction_output_item(&payload) {
            Ok(item) => item,
            Err(e) => return error_response(e),
        };
        let resp_id = generated_id("resp_");
        if req.stream {
            return compaction_sse_response(resp_id, model_name, item);
        }
        return compaction_json_response(&resp_id, &model_name, &item);
    }
    let skip_prefix_cache_write = has_cache_control_no_store(&headers);
    let sampling = match engine.resolve_sampling(
        req.temperature,
        None,
        req.top_p,
        None,
        None,
        None,
        None,
    ) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let core_parameters = match engine.resolve_core_parameters(req.core_parameters.as_ref()) {
        Ok(cp) => cp,
        Err(e) => return error_response(e),
    };
    let (parsed_tc, effective_tools) =
        match parse_and_resolve_tool_choice(req.tool_choice.as_ref(), resolved_input.tools.as_ref())
        {
            Ok(pair) => pair,
            Err(e) => return error_response(e),
        };
    // H8: compile grammar BEFORE template rendering so structured `text.format.schema` disables
    // thinking and forces `OutputStart::Content`!
    let normalized_response_format = normalize_responses_text_format(req.text.as_ref());
    let response_format_grammar = match normalized_response_format.as_ref() {
        Some(fmt) => {
            if let Some(schema) = fmt
                .get("json_schema")
                .and_then(|j| j.get("schema"))
                .or_else(|| fmt.get("schema"))
            {
                match CompiledGrammar::from_json_schema(schema.clone()) {
                    Ok(g) => Some(g),
                    Err(e) => return error_response(e),
                }
            } else if fmt.get("type").and_then(Value::as_str) == Some("json_object") {
                match CompiledGrammar::from_json_schema(json!({"type": "object"})) {
                    Ok(g) => Some(g),
                    Err(e) => return error_response(e),
                }
            } else {
                None
            }
        }
        None => None,
    };
    let has_response_format_grammar = response_format_grammar.is_some();
    let tool_choice_grammar = match resolve_dsml_tool_choice_grammar(
        engine.info.frontend_contract.as_ref(),
        &parsed_tc,
        effective_tools.as_ref(),
    ) {
        Ok(g) => g,
        Err(e) => return error_response(e),
    };
    let grammar = response_format_grammar.or(tool_choice_grammar);
    let thinking_token_budget =
        extract_thinking_budget(req.thinking_token_budget, req.thinking.as_ref());
    let raw_effort = req.reasoning_effort.or_else(|| {
        req.reasoning
            .as_ref()
            .and_then(|r| r.get("effort"))
            .and_then(Value::as_str)
            .map(str::to_string)
    });
    let validated_effort =
        match resolve_reasoning_effort(engine.info.frontend_contract.as_ref(), raw_effort) {
            Ok(e) => e,
            Err(e) => return error_response(e),
        };
    let enable_thinking = if has_response_format_grammar {
        Some(false)
    } else {
        None
    };
    let template_kwargs = build_template_kwargs(
        validated_effort,
        enable_thinking,
        None,
        req.thinking,
        req.tool_choice.as_ref(),
        normalized_response_format.as_ref(),
        None,
    );
    let msgs = input_value_to_messages(&resolved_input.input);
    let rendered = match engine.chat_template.render_with_cuts_and_kwargs(
        &msgs,
        effective_tools.as_ref(),
        true,
        template_kwargs.as_ref(),
        &engine.tokenizer,
    ) {
        Ok(r) => r,
        Err(e) => return error_response(e),
    };

    let model_name = match resolve_requested_model(&engine, req.model.as_deref()) {
        Ok(m) => m,
        Err(e) => return error_response(e),
    };
    let initial_start = if grammar.is_some() {
        OutputStart::Content
    } else {
        detect_output_start(
            engine.info.frontend_contract.as_ref(),
            &rendered.text,
            &rendered.tokens,
            &engine.tokenizer,
        )
    };
    let initial_recipient = if grammar.is_some() {
        None
    } else {
        detect_recipient_start_name(engine.info.frontend_contract.as_ref(), &rendered.text)
    };
    let registered_tool_names = extract_registered_tool_names(effective_tools.as_ref());
    let infer = InferenceRequest {
        prompt_tokens: rendered.tokens,
        message_cuts: rendered.message_cuts,
        initial_start,
        max_output_tokens: req.max_output_tokens.unwrap_or(256).max(1),
        sampling,
        core_parameters,
        cache_salt: req.cache_salt,
        skip_prefix_cache_write,
        thinking_token_budget,
        disable_tool_parsing: parsed_tc == ParsedToolChoice::None,
        registered_tool_names,
        initial_recipient,
        seed: req.seed.unwrap_or_else(default_request_seed),
        verbatim: false,
        stops: StopConfig::default(),
        grammar,
        image_tensor_bytes: None,
        vision_grid_thw: None,
    };

    let (req_id, mut rx) = match engine.submit(infer) {
        Ok(pair) => pair,
        Err(e) => return error_response(e),
    };
    let mut deadlines = RequestDeadlines::new(request_started, &state.config);
    let resp_id = generated_id("resp_");

    if req.stream {
        let guard = CancelGuard::new(req_id, engine.clone());
        // Without configured timeouts, return SSE headers immediately (no first-event
        // prefetch) so the 15 s keepalive stays active during long prefills.
        let first_event = if deadlines.has_any_timeout() {
            match await_first_stream_event(&mut rx, &mut deadlines).await {
                Ok(event) => event,
                Err(kind) => return timeout_error_response(kind),
            }
        } else {
            None
        };
        let stream_log = StreamLogGuard::new(
            request_id_from_extension(request_id_ext),
            "POST",
            "/v1/responses",
            request_started,
        );
        let stream = futures_util::stream::unfold(
            (
                rx,
                false,
                false,
                String::new(),
                VecDeque::<Event>::new(),
                guard,
                deadlines,
                first_event,
                stream_log,
            ),
            move |(
                mut rx,
                mut created_sent,
                mut done,
                mut acc,
                mut pending,
                mut guard,
                mut deadlines,
                mut prefetched,
                mut stream_log,
            )| {
                let resp_id = resp_id.clone();
                let model_name = model_name.clone();
                async move {
                    if let Some(ev) = pending.pop_front() {
                        return Some((
                            Ok::<Event, Infallible>(ev),
                            (
                                rx,
                                created_sent,
                                done,
                                acc,
                                pending,
                                guard,
                                deadlines,
                                prefetched,
                                stream_log,
                            ),
                        ));
                    }
                    if done {
                        return None;
                    }
                    if !created_sent {
                        created_sent = true;
                        let ev = Event::default()
                            .event("response.created")
                            .data(
                                json!({
                                    "type": "response.created",
                                    "response": {"id": resp_id, "model": model_name, "status": "in_progress"}
                                })
                                .to_string(),
                            );
                        return Some((
                            Ok::<Event, Infallible>(ev),
                            (
                                rx,
                                created_sent,
                                done,
                                acc,
                                pending,
                                guard,
                                deadlines,
                                prefetched,
                                stream_log,
                            ),
                        ));
                    }
                    loop {
                        let ev = if let Some(ev) = prefetched.take() {
                            ev
                        } else {
                            match recv_stream_event(&mut rx, &mut deadlines).await {
                                StreamRecv::Event(ev) => ev,
                                StreamRecv::Timeout(kind) => {
                                    guard.cancel_now();
                                    stream_log.set_outcome("timeout");
                                    done = true;
                                    return Some((
                                        Ok(timeout_sse_error_event(kind)),
                                        (
                                            rx,
                                            created_sent,
                                            done,
                                            acc,
                                            pending,
                                            guard,
                                            deadlines,
                                            prefetched,
                                            stream_log,
                                        ),
                                    ));
                                }
                                StreamRecv::Closed => return None,
                            }
                        };
                        match ev {
                            StreamEvent::Delta {
                                content,
                                reasoning,
                                tool_calls,
                                ..
                            } => {
                                if !reasoning.is_empty() {
                                    pending.push_back(
                                        Event::default()
                                            .event("response.reasoning_text.delta")
                                            .data(
                                                json!({
                                                    "type": "response.reasoning_text.delta",
                                                    "response_id": resp_id,
                                                    "delta": reasoning,
                                                })
                                                .to_string(),
                                            ),
                                    );
                                }
                                if !content.is_empty() {
                                    acc.push_str(&content);
                                    pending.push_back(
                                        Event::default()
                                            .event("response.output_text.delta")
                                            .data(
                                                json!({
                                                    "type": "response.output_text.delta",
                                                    "response_id": resp_id,
                                                    "delta": content,
                                                })
                                                .to_string(),
                                            ),
                                    );
                                }
                                for tc in tool_calls {
                                    pending.push_back(
                                        Event::default()
                                            .event("response.output_item.done")
                                            .data(
                                                json!({
                                                    "type": "response.output_item.done",
                                                    "response_id": resp_id,
                                                    "item": {
                                                        "type": "function_call",
                                                        "call_id": tc.id,
                                                        "name": tc.name,
                                                        "arguments": tc.arguments,
                                                    },
                                                })
                                                .to_string(),
                                            ),
                                    );
                                }
                                if let Some(ev) = pending.pop_front() {
                                    return Some((
                                        Ok(ev),
                                        (
                                            rx,
                                            created_sent,
                                            done,
                                            acc,
                                            pending,
                                            guard,
                                            deadlines,
                                            prefetched,
                                            stream_log,
                                        ),
                                    ));
                                }
                            }
                            StreamEvent::Done {
                                prompt_tokens,
                                cached_prompt_tokens,
                                completion_tokens,
                                ..
                            } => {
                                guard.disarm();
                                stream_log.set_outcome("completed");
                                done = true;
                                let ev = Event::default()
                                    .event("response.completed")
                                    .data(
                                        json!({
                                            "type": "response.completed",
                                            "response": {
                                                "id": resp_id,
                                                "model": model_name,
                                                "status": "completed",
                                                "output_text": acc,
                                                "usage": {
                                                    "input_tokens": prompt_tokens,
                                                    "output_tokens": completion_tokens,
                                                    "input_tokens_details": {
                                                        "cached_tokens": cached_prompt_tokens,
                                                    }
                                                }
                                            }
                                        })
                                        .to_string(),
                                    );
                                return Some((
                                    Ok(ev),
                                    (
                                        rx,
                                        created_sent,
                                        done,
                                        acc,
                                        pending,
                                        guard,
                                        deadlines,
                                        prefetched,
                                        stream_log,
                                    ),
                                ));
                            }
                            StreamEvent::Error { message, .. } => {
                                guard.disarm();
                                stream_log.set_outcome("error");
                                done = true;
                                let ev = Event::default()
                                    .event("error")
                                    .data(json!({"type": "error", "message": message}).to_string());
                                return Some((
                                    Ok(ev),
                                    (
                                        rx,
                                        created_sent,
                                        done,
                                        acc,
                                        pending,
                                        guard,
                                        deadlines,
                                        prefetched,
                                        stream_log,
                                    ),
                                ));
                            }
                        }
                    }
                }
            },
        );
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
    }

    let mut guard = CancelGuard::new(req_id, engine.clone());
    let mut text = String::new();
    let mut reasoning_acc = String::new();
    let mut full_tools: Vec<ParsedToolCall> = Vec::new();
    let mut pt = 0;
    let mut cached_pt = 0;
    let mut ct = 0;
    loop {
        let ev = match recv_stream_event(&mut rx, &mut deadlines).await {
            StreamRecv::Event(ev) => ev,
            StreamRecv::Timeout(kind) => return timeout_error_response(kind),
            StreamRecv::Closed => break,
        };
        match ev {
            StreamEvent::Delta {
                content,
                reasoning,
                tool_calls,
                ..
            } => {
                text.push_str(&content);
                reasoning_acc.push_str(&reasoning);
                full_tools.extend(tool_calls);
            }
            StreamEvent::Done {
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                ..
            } => {
                guard.disarm();
                pt = prompt_tokens;
                cached_pt = cached_prompt_tokens;
                ct = completion_tokens;
                break;
            }
            StreamEvent::Error { message, poisoned } => {
                guard.disarm();
                return error_response(if poisoned {
                    ForgeError::Poisoned(message)
                } else {
                    ForgeError::Frontend(message)
                });
            }
        }
    }

    enforce_tool_choice_compliance(&parsed_tc, &mut text, &mut full_tools);

    let mut output_items = Vec::new();
    if !reasoning_acc.is_empty() {
        output_items.push(json!({
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": reasoning_acc}],
        }));
    }
    if !text.is_empty() || full_tools.is_empty() {
        output_items.push(json!({
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }));
    }
    for tc in &full_tools {
        output_items.push(json!({
            "type": "function_call",
            "call_id": tc.id,
            "name": tc.name,
            "arguments": tc.arguments,
        }));
    }

    Json(json!({
        "id": resp_id,
        "object": "response",
        "status": "completed",
        "model": model_name,
        "output_text": text,
        "output": output_items,
        "usage": {
            "input_tokens": pt,
            "output_tokens": ct,
            "total_tokens": pt + ct,
            "input_tokens_details": {
                "cached_tokens": cached_pt,
            }
        }
    }))
    .into_response()
}

async fn responses_ws_handler(
    State(engine): State<EngineHandle>,
    Extension(state): Extension<Arc<ServerState>>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    if state.is_shutdown() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": {"message": "server shutting down", "type": "service_unavailable"}})),
        )
            .into_response();
    }
    let Ok(permit) = state.try_acquire_ws() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "error": {
                    "message": "WebSocket connection limit reached",
                    "type": "service_unavailable",
                }
            })),
        )
            .into_response();
    };
    let idle_timeout = state.config.ws_idle_timeout;
    let shutdown_rx = state.subscribe_shutdown();
    ws.on_upgrade(move |socket| async move {
        let _permit = permit;
        handle_responses_websocket(socket, engine, idle_timeout, shutdown_rx).await;
    })
}

async fn wait_for_shutdown_watch(rx: &mut watch::Receiver<bool>) {
    let _ = rx.wait_for(|v| *v).await;
}

enum WsRecvOutcome {
    Message(WsMessage),
    Closed,
    IdleTimeout,
    Shutdown,
}

async fn ws_recv_with_guards(
    socket: &mut WebSocket,
    idle_timeout: Duration,
    shutdown: &mut watch::Receiver<bool>,
) -> WsRecvOutcome {
    tokio::select! {
        biased;
        _ = wait_for_shutdown_watch(shutdown) => WsRecvOutcome::Shutdown,
        res = tokio::time::timeout(idle_timeout, socket.recv()) => match res {
            Ok(Some(Ok(msg))) => WsRecvOutcome::Message(msg),
            Ok(Some(Err(_))) | Ok(None) => WsRecvOutcome::Closed,
            Err(_) => WsRecvOutcome::IdleTimeout,
        },
    }
}

async fn handle_responses_websocket(
    mut socket: WebSocket,
    engine: EngineHandle,
    idle_timeout: Duration,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        let msg = match ws_recv_with_guards(&mut socket, idle_timeout, &mut shutdown_rx).await {
            WsRecvOutcome::Message(msg) => msg,
            WsRecvOutcome::Closed | WsRecvOutcome::IdleTimeout | WsRecvOutcome::Shutdown => {
                let _ = socket.send(WsMessage::Close(None)).await;
                break;
            }
        };
        let text = match msg {
            WsMessage::Text(t) => t.to_string(),
            WsMessage::Close(_) => break,
            _ => continue,
        };
        let parsed: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": format!("invalid JSON: {e}")})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let payload = parsed.get("response").unwrap_or(&parsed);
        let input = payload.get("input").cloned().unwrap_or(json!(""));
        let ws_resolution = match resolve_responses_input(&input, payload.get("tools")) {
            Ok(r) => r,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        if ws_resolution.compaction_trigger {
            let ws_model_name = match resolve_requested_model(
                &engine,
                payload.get("model").and_then(Value::as_str),
            ) {
                Ok(m) => m,
                Err(e) => {
                    let _ = socket
                        .send(WsMessage::Text(
                            json!({"type": "error", "message": e.to_string()})
                                .to_string()
                                .into(),
                        ))
                        .await;
                    continue;
                }
            };
            let payload_json =
                build_compaction_payload(&ws_resolution.input, ws_resolution.tools.as_ref());
            let item = match build_compaction_output_item(&payload_json) {
                Ok(item) => item,
                Err(e) => {
                    let _ = socket
                        .send(WsMessage::Text(
                            json!({"type": "error", "message": e.to_string()})
                                .to_string()
                                .into(),
                        ))
                        .await;
                    continue;
                }
            };
            let resp_id = generated_id("resp_ws_");
            for msg in [
                json!({
                    "type": "response.created",
                    "response": {"id": resp_id, "model": ws_model_name, "status": "in_progress"}
                }),
                json!({
                    "type": "response.output_item.added",
                    "response_id": resp_id,
                    "output_index": 0,
                    "item": item,
                }),
                json!({
                    "type": "response.output_item.done",
                    "response_id": resp_id,
                    "output_index": 0,
                    "item": item,
                }),
                json!({
                    "type": "response.completed",
                    "response": {
                        "id": resp_id,
                        "model": ws_model_name,
                        "status": "completed",
                        "output_text": "",
                        "output": [item],
                        "usage": {
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "total_tokens": 0,
                            "input_tokens_details": { "cached_tokens": 0 }
                        }
                    }
                }),
            ] {
                if socket
                    .send(WsMessage::Text(msg.to_string().into()))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            continue;
        }
        let temp = payload
            .get("temperature")
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let sampling = match engine.resolve_sampling(temp, None, None, None, None, None, None) {
            Ok(s) => s,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let requested_cp: Option<BTreeMap<String, f32>> = match payload.get("core_parameters") {
            None | Some(Value::Null) => None,
            Some(v) => match serde_json::from_value(v.clone()) {
                Ok(m) => Some(m),
                Err(e) => {
                    let _ = socket
                        .send(WsMessage::Text(
                            json!({"type": "error", "message": format!("invalid core_parameters: {e}")})
                                .to_string()
                                .into(),
                        ))
                        .await;
                    continue;
                }
            },
        };
        let core_parameters = match engine.resolve_core_parameters(requested_cp.as_ref()) {
            Ok(cp) => cp,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let (ws_parsed_tc, ws_effective_tools) = match parse_and_resolve_tool_choice(
            payload.get("tool_choice"),
            ws_resolution.tools.as_ref(),
        ) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let raw_ws_effort = payload
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| {
                payload
                    .get("reasoning")
                    .and_then(|r| r.get("effort"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            });
        let ws_effort =
            match resolve_reasoning_effort(engine.info.frontend_contract.as_ref(), raw_ws_effort) {
                Ok(e) => e,
                Err(e) => {
                    let _ = socket
                        .send(WsMessage::Text(
                            json!({"type": "error", "message": e.to_string()})
                                .to_string()
                                .into(),
                        ))
                        .await;
                    continue;
                }
            };
        let ws_template_kwargs = build_template_kwargs(
            ws_effort,
            None,
            None,
            payload.get("thinking").cloned(),
            payload.get("tool_choice"),
            None,
            None,
        );
        let ws_grammar = match resolve_dsml_tool_choice_grammar(
            engine.info.frontend_contract.as_ref(),
            &ws_parsed_tc,
            ws_effective_tools.as_ref(),
        ) {
            Ok(g) => g,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let msgs = input_value_to_messages(&ws_resolution.input);
        let rendered = match engine.chat_template.render_with_cuts_and_kwargs(
            &msgs,
            ws_effective_tools.as_ref(),
            true,
            ws_template_kwargs.as_ref(),
            &engine.tokenizer,
        ) {
            Ok(r) => r,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let initial_start = if ws_grammar.is_some() {
            OutputStart::Content
        } else {
            detect_output_start(
                engine.info.frontend_contract.as_ref(),
                &rendered.text,
                &rendered.tokens,
                &engine.tokenizer,
            )
        };
        let max_out = payload
            .get("max_output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(128) as usize;
        let initial_recipient = if ws_grammar.is_some() {
            None
        } else {
            detect_recipient_start_name(engine.info.frontend_contract.as_ref(), &rendered.text)
        };
        let registered_tool_names = extract_registered_tool_names(ws_effective_tools.as_ref());
        let infer = InferenceRequest {
            prompt_tokens: rendered.tokens,
            message_cuts: rendered.message_cuts,
            initial_start,
            max_output_tokens: max_out.max(1),
            sampling,
            core_parameters,
            cache_salt: payload
                .get("cache_salt")
                .and_then(Value::as_str)
                .map(str::to_string),
            skip_prefix_cache_write: false,
            thinking_token_budget: payload
                .get("thinking_token_budget")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
            disable_tool_parsing: ws_parsed_tc == ParsedToolChoice::None,
            registered_tool_names,
            initial_recipient,
            seed: payload
                .get("seed")
                .and_then(Value::as_u64)
                .unwrap_or_else(default_request_seed),
            verbatim: false,
            stops: StopConfig::default(),
            grammar: ws_grammar,
            image_tensor_bytes: None,
            vision_grid_thw: None,
        };
        let ws_model_name = match resolve_requested_model(
            &engine,
            payload.get("model").and_then(Value::as_str),
        ) {
            Ok(m) => m,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let (req_id, mut rx) = match engine.submit(infer) {
            Ok(p) => p,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let resp_id = generated_id("resp_ws_");
        let _ = socket
            .send(WsMessage::Text(
                json!({
                    "type": "response.created",
                    "response": {"id": resp_id, "model": ws_model_name, "status": "in_progress"}
                })
                .to_string()
                .into(),
            ))
            .await;

        let mut ws_guard = CancelGuard::new(req_id, engine.clone());
        let mut acc = String::new();
        loop {
            let ev = tokio::select! {
                biased;
                _ = wait_for_shutdown_watch(&mut shutdown_rx) => {
                    let _ = socket.send(WsMessage::Close(None)).await;
                    return;
                }
                ev = rx.recv() => ev,
            };
            let Some(ev) = ev else { break };
            match ev {
                StreamEvent::Delta {
                    content, reasoning, ..
                } => {
                    if !reasoning.is_empty() {
                        if socket
                            .send(WsMessage::Text(
                                json!({
                                    "type": "response.reasoning_text.delta",
                                    "response_id": resp_id,
                                    "delta": reasoning,
                                })
                                .to_string()
                                .into(),
                            ))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    if !content.is_empty() {
                        acc.push_str(&content);
                        if socket
                            .send(WsMessage::Text(
                                json!({
                                    "type": "response.output_text.delta",
                                    "response_id": resp_id,
                                    "delta": content,
                                })
                                .to_string()
                                .into(),
                            ))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                }
                StreamEvent::Done {
                    prompt_tokens,
                    cached_prompt_tokens,
                    completion_tokens,
                    ..
                } => {
                    ws_guard.disarm();
                    let _ = socket
                        .send(WsMessage::Text(
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": resp_id,
                                    "model": ws_model_name,
                                    "status": "completed",
                                    "output_text": acc,
                                    "usage": {
                                        "input_tokens": prompt_tokens,
                                        "output_tokens": completion_tokens,
                                        "input_tokens_details": {
                                            "cached_tokens": cached_prompt_tokens,
                                        }
                                    }
                                }
                            })
                            .to_string()
                            .into(),
                        ))
                        .await;
                    break;
                }
                StreamEvent::Error { message, .. } => {
                    ws_guard.disarm();
                    let _ = socket
                        .send(WsMessage::Text(
                            json!({"type": "error", "message": message})
                                .to_string()
                                .into(),
                        ))
                        .await;
                    break;
                }
            }
        }
    }
}

// ============================================================================
// POST /v1/messages & POST /v1/messages/count_tokens (Anthropic Messages API)
// ============================================================================

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessagesRequest {
    #[serde(default)]
    model: Option<String>,
    /// Accepts both plain string and array of Anthropic text blocks (H8).
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    thinking_token_budget: Option<usize>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
}

/// Deferred tool loading state for Anthropic Messages requests (`#1363`).
#[derive(Default)]
struct AnthropicToolActivation {
    /// Tools declared with `defer_loading: true`, withheld until referenced by history.
    deferred: HashMap<String, Value>,
    /// Deferred tool names activated by `tool_reference` / `tool_addition` blocks.
    activated: HashSet<String>,
    /// Tools injected via `tool_addition` blocks that were not declared in `tools`.
    injected: Vec<Value>,
}

fn anthropic_tool_name(def: &Value) -> Option<&str> {
    def.get("name")
        .and_then(Value::as_str)
        .or_else(|| def.get("tool_name").and_then(Value::as_str))
        .or_else(|| {
            def.get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
        })
}

fn anthropic_reference_name(block: &Value) -> Option<&str> {
    block
        .get("tool_name")
        .and_then(Value::as_str)
        .or_else(|| block.get("name").and_then(Value::as_str))
}

fn anthropic_addition_tool_def(block: &Value) -> Option<&Value> {
    for key in ["tool", "tool_definition", "definition"] {
        if let Some(def) = block.get(key) {
            if def.is_object() && anthropic_tool_name(def).is_some() {
                return Some(def);
            }
        }
    }
    let has_schema = block.get("input_schema").is_some()
        || block.get("parameters").is_some()
        || block.get("schema").is_some()
        || block
            .get("function")
            .is_some_and(|f| f.get("parameters").is_some());
    (has_schema && anthropic_tool_name(block).is_some()).then_some(block)
}

fn anthropic_addition_name(block: &Value) -> Option<&str> {
    anthropic_addition_tool_def(block)
        .and_then(anthropic_tool_name)
        .or_else(|| block.get("tool_name").and_then(Value::as_str))
        .or_else(|| block.get("name").and_then(Value::as_str))
}

impl AnthropicToolActivation {
    fn from_tools(tools: Option<&Value>) -> Self {
        let mut deferred = HashMap::new();
        if let Some(arr) = tools.and_then(Value::as_array) {
            for tool in arr {
                if tool
                    .get("defer_loading")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    if let Some(name) = anthropic_tool_name(tool) {
                        deferred.insert(name.to_string(), tool.clone());
                    }
                }
            }
        }
        Self {
            deferred,
            activated: HashSet::new(),
            injected: Vec::new(),
        }
    }

    fn resolve_deferred_name(&self, name: &str) -> Option<String> {
        if self.deferred.contains_key(name) {
            return Some(name.to_string());
        }
        let names: Vec<String> = self.deferred.keys().cloned().collect();
        resolve_registered_tool_name(name, &names)
    }

    fn note_reference(&mut self, name: &str) {
        if let Some(resolved) = self.resolve_deferred_name(name) {
            self.activated.insert(resolved);
        }
    }

    fn inject_tool(&mut self, def: Value) {
        if let Some(name) = anthropic_tool_name(&def).map(str::to_string) {
            if let Some(existing) = self
                .injected
                .iter_mut()
                .find(|candidate| anthropic_tool_name(candidate) == Some(name.as_str()))
            {
                *existing = def;
                return;
            }
        }
        self.injected.push(def);
    }

    fn note_addition_block(&mut self, block: &Value) {
        if let Some(def) = anthropic_addition_tool_def(block) {
            if let Some(name) = anthropic_tool_name(def) {
                if self.resolve_deferred_name(name).is_some() {
                    self.note_reference(name);
                } else {
                    self.inject_tool(def.clone());
                }
            }
        } else if let Some(name) = anthropic_reference_name(block) {
            self.note_reference(name);
        }
    }

    fn is_active_deferred(&self, tool: &Value) -> bool {
        let Some(name) = anthropic_tool_name(tool) else {
            return false;
        };
        self.activated.contains(name)
            || self
                .injected
                .iter()
                .any(|injected| anthropic_tool_name(injected) == Some(name))
    }

    fn effective_tools(&self, tools: Option<&Value>) -> Option<Value> {
        match tools {
            None | Some(Value::Null) => {
                if self.injected.is_empty() {
                    None
                } else {
                    Some(Value::Array(self.injected.clone()))
                }
            }
            Some(tools) => {
                let Some(arr) = tools.as_array() else {
                    return Some(tools.clone());
                };
                let mut out = Vec::with_capacity(arr.len() + self.injected.len());
                let mut seen: HashSet<String> = HashSet::new();
                for tool in arr {
                    let deferred = tool
                        .get("defer_loading")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if deferred && !self.is_active_deferred(tool) {
                        continue;
                    }
                    if let Some(name) = anthropic_tool_name(tool) {
                        seen.insert(name.to_string());
                    }
                    out.push(tool.clone());
                }
                for injected in &self.injected {
                    if let Some(name) = anthropic_tool_name(injected) {
                        if !seen.insert(name.to_string()) {
                            continue;
                        }
                    }
                    out.push(injected.clone());
                }
                Some(Value::Array(out))
            }
        }
    }
}

fn extract_anthropic_system_with_activation(
    system: Option<&Value>,
    activation: &mut AnthropicToolActivation,
) -> Result<Option<String>, ForgeError> {
    match system {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Array(blocks)) => {
            let mut buf = String::new();
            for b in blocks {
                if let Some(s) = b.as_str() {
                    buf.push_str(s);
                    continue;
                }
                let btype = b.get("type").and_then(Value::as_str).unwrap_or("");
                if btype == "tool_addition" {
                    activation.note_addition_block(b);
                    if let Some(name) = anthropic_addition_name(b) {
                        buf.push_str(&format!("[tool_addition: {name}]"));
                    } else if let Some(t) = b.get("text").and_then(Value::as_str) {
                        buf.push_str(t);
                    }
                    continue;
                }
                if btype == "tool_reference" {
                    if let Some(name) = anthropic_reference_name(b) {
                        activation.note_reference(name);
                        buf.push_str(&format!("[tool_reference: {name}]"));
                    }
                    continue;
                }
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    buf.push_str(t);
                }
            }
            Ok(Some(buf))
        }
        Some(_) => Err(ForgeError::InvalidRequest(
            "Anthropic `system` field must be a string or array of content blocks".to_string(),
        )),
    }
}

fn append_anthropic_block_text(
    block: &Value,
    activation: &mut AnthropicToolActivation,
    text_buf: &mut String,
    reasoning_buf: &mut String,
) {
    if let Some(s) = block.as_str() {
        text_buf.push_str(s);
        return;
    }
    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
    match btype {
        "thinking" => {
            if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                reasoning_buf.push_str(t);
            }
        }
        "tool_reference" => {
            if let Some(name) = anthropic_reference_name(block) {
                activation.note_reference(name);
                text_buf.push_str(&format!("[tool_reference: {name}]"));
            }
        }
        "tool_result" => match block.get("content") {
            Some(Value::String(s)) => text_buf.push_str(s),
            Some(Value::Array(inner)) => {
                for b in inner {
                    append_anthropic_block_text(b, activation, text_buf, reasoning_buf);
                }
            }
            Some(Value::Null) | None => {}
            Some(other) => {
                if let Some(t) = other.get("text").and_then(Value::as_str) {
                    text_buf.push_str(t);
                } else {
                    text_buf.push_str(&other.to_string());
                }
            }
        },
        "tool_addition" => {
            activation.note_addition_block(block);
            if let Some(name) = anthropic_addition_name(block) {
                text_buf.push_str(&format!("[tool_addition: {name}]"));
            }
        }
        _ => {
            if let Some(t) = block.get("text").and_then(Value::as_str) {
                text_buf.push_str(t);
            }
        }
    }
}

fn canonicalize_anthropic_tool_input(raw: Option<&Value>) -> Value {
    match raw {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone())),
        Some(other) => other.clone(),
    }
}

fn format_anthropic_tool_result_content(
    block: &Value,
    activation: &mut AnthropicToolActivation,
) -> String {
    let mut text_buf = String::new();
    let mut ignored_reasoning = String::new();
    match block.get("content") {
        Some(Value::String(s)) => text_buf.push_str(s),
        Some(Value::Array(inner)) => {
            for b in inner {
                append_anthropic_block_text(b, activation, &mut text_buf, &mut ignored_reasoning);
            }
        }
        Some(Value::Null) | None => {}
        Some(other) => {
            if let Some(t) = other.get("text").and_then(Value::as_str) {
                text_buf.push_str(t);
            } else {
                text_buf.push_str(&other.to_string());
            }
        }
    }
    if block.get("is_error").and_then(Value::as_bool) == Some(true) {
        if text_buf.is_empty() {
            "[tool_error]".to_string()
        } else {
            format!("[tool_error] {text_buf}")
        }
    } else {
        text_buf
    }
}

fn anthropic_to_chat_messages_with_activation(
    system: Option<&str>,
    messages: &[AnthropicMessage],
    activation: &mut AnthropicToolActivation,
) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len() + usize::from(system.is_some()));
    if let Some(sys) = system {
        out.push(ChatMessage {
            role: "system".to_string(),
            content: sys.to_string(),
            content_parts: None,
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }
    let mut call_names: HashMap<String, String> = HashMap::new();
    let mut fallback_call_seq = 0usize;

    for m in messages {
        match &m.content {
            Value::String(s) => {
                out.push(ChatMessage {
                    role: m.role.clone(),
                    content: s.clone(),
                    content_parts: None,
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                });
            }
            Value::Array(blocks) => {
                let mut text_buf = String::new();
                let mut reasoning_parts = String::new();
                let mut tool_calls: Vec<Value> = Vec::new();
                let mut emitted_any = false;

                let flush_pending = |out: &mut Vec<ChatMessage>,
                                     role: &str,
                                     text_buf: &mut String,
                                     reasoning_parts: &mut String,
                                     tool_calls: &mut Vec<Value>,
                                     emitted_any: &mut bool| {
                    if text_buf.is_empty() && reasoning_parts.is_empty() && tool_calls.is_empty() {
                        return;
                    }
                    let rc = (!reasoning_parts.is_empty())
                        .then(|| std::mem::take(reasoning_parts));
                    let tcs = (!tool_calls.is_empty())
                        .then(|| Value::Array(std::mem::take(tool_calls)));
                    out.push(ChatMessage {
                        role: role.to_string(),
                        content: std::mem::take(text_buf),
                        content_parts: None,
                        reasoning_content: rc,
                        name: None,
                        tool_call_id: None,
                        tool_calls: tcs,
                    });
                    *emitted_any = true;
                };

                for b in blocks {
                    let btype = b.get("type").and_then(Value::as_str).unwrap_or("");
                    match btype {
                        "tool_use" => {
                            let id = b
                                .get("id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string)
                                .unwrap_or_else(|| {
                                    let seq = fallback_call_seq;
                                    fallback_call_seq += 1;
                                    format!("call_{seq}")
                                });
                            let name = b
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let arguments = canonicalize_anthropic_tool_input(b.get("input"));
                            if !name.is_empty() {
                                call_names.insert(id.clone(), name.clone());
                            }
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments,
                                }
                            }));
                        }
                        "tool_result" => {
                            flush_pending(
                                &mut out,
                                &m.role,
                                &mut text_buf,
                                &mut reasoning_parts,
                                &mut tool_calls,
                                &mut emitted_any,
                            );
                            let tool_call_id = b
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string);
                            let name = tool_call_id
                                .as_deref()
                                .and_then(|id| call_names.get(id))
                                .cloned();
                            let content = format_anthropic_tool_result_content(b, activation);
                            out.push(ChatMessage {
                                role: "tool".to_string(),
                                content,
                                content_parts: None,
                                reasoning_content: None,
                                name,
                                tool_call_id,
                                tool_calls: None,
                            });
                            emitted_any = true;
                        }
                        _ => {
                            append_anthropic_block_text(
                                b,
                                activation,
                                &mut text_buf,
                                &mut reasoning_parts,
                            );
                        }
                    }
                }

                flush_pending(
                    &mut out,
                    &m.role,
                    &mut text_buf,
                    &mut reasoning_parts,
                    &mut tool_calls,
                    &mut emitted_any,
                );
                if !emitted_any {
                    out.push(ChatMessage {
                        role: m.role.clone(),
                        content: String::new(),
                        content_parts: None,
                        reasoning_content: None,
                        name: None,
                        tool_call_id: None,
                        tool_calls: None,
                    });
                }
            }
            other => {
                out.push(ChatMessage {
                    role: m.role.clone(),
                    content: other.to_string(),
                    content_parts: None,
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                });
            }
        }
    }
    out
}

/// Resolve deferred tool activation and convert an Anthropic Messages request into chat messages
/// plus the effective active tool list, shared by `/v1/messages` and `/v1/messages/count_tokens`.
fn prepare_anthropic_input(
    system: Option<&Value>,
    messages: &[AnthropicMessage],
    tools: Option<&Value>,
) -> Result<(Option<String>, Vec<ChatMessage>, Option<Value>), ForgeError> {
    let mut activation = AnthropicToolActivation::from_tools(tools);
    let system_text = extract_anthropic_system_with_activation(system, &mut activation)?;
    let chat =
        anthropic_to_chat_messages_with_activation(system_text.as_deref(), messages, &mut activation);
    let effective_tools = activation.effective_tools(tools);
    Ok((system_text, chat, effective_tools))
}

/// Build template kwargs for Anthropic Messages requests, applying the contract's declared
/// `default_reasoning_effort` identically to `/v1/chat/completions`.
fn resolve_anthropic_template_kwargs(
    contract: Option<&FrontendContract>,
    thinking: Option<Value>,
    tool_choice: Option<&Value>,
) -> Result<Option<BTreeMap<String, Value>>, ForgeError> {
    let reasoning_effort = resolve_reasoning_effort(contract, None)?;
    Ok(build_template_kwargs(
        reasoning_effort,
        None,
        None,
        thinking,
        tool_choice,
        None,
        None,
    ))
}

async fn messages_count_tokens_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let (_system_text, chat, filtered_tools) =
        match prepare_anthropic_input(req.system.as_ref(), &req.messages, req.tools.as_ref()) {
            Ok(v) => v,
            Err(e) => return error_response(e),
        };
    let (_parsed_tc, effective_tools) =
        match parse_and_resolve_tool_choice(req.tool_choice.as_ref(), filtered_tools.as_ref()) {
            Ok(pair) => pair,
            Err(e) => return error_response(e),
        };
    let template_kwargs = match resolve_anthropic_template_kwargs(
        engine.info.frontend_contract.as_ref(),
        req.thinking,
        req.tool_choice.as_ref(),
    ) {
        Ok(k) => k,
        Err(e) => return error_response(e),
    };
    let rendered = match engine.chat_template.render_with_cuts_and_kwargs(
        &chat,
        effective_tools.as_ref(),
        true,
        template_kwargs.as_ref(),
        &engine.tokenizer,
    ) {
        Ok(r) => r,
        Err(e) => return error_response(e),
    };
    Json(json!({
        "input_tokens": rendered.tokens.len(),
    }))
    .into_response()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnthropicOpenBlock {
    None,
    Thinking(usize),
    Text(usize),
}

async fn messages_handler(
    State(engine): State<EngineHandle>,
    Extension(state): Extension<Arc<ServerState>>,
    request_id_ext: Option<Extension<RequestId>>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    let request_started = Instant::now();
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    if engine.info.is_diffusion_only {
        return unsupported_feature_response(
            "/v1/messages is not supported on a diffusion-only core",
        );
    }
    let skip_prefix_cache_write = has_cache_control_no_store(&headers);
    let sampling = match engine.resolve_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        None,
        None,
        None,
        None,
    ) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let core_parameters = match engine.resolve_core_parameters(req.core_parameters.as_ref()) {
        Ok(cp) => cp,
        Err(e) => return error_response(e),
    };
    let (_system_text, chat, filtered_tools) =
        match prepare_anthropic_input(req.system.as_ref(), &req.messages, req.tools.as_ref()) {
            Ok(v) => v,
            Err(e) => return error_response(e),
        };
    let (parsed_tc, effective_tools) =
        match parse_and_resolve_tool_choice(req.tool_choice.as_ref(), filtered_tools.as_ref()) {
            Ok(pair) => pair,
            Err(e) => return error_response(e),
        };
    let stops = match StopConfig::new(vec![], req.stop_sequences.unwrap_or_default()) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let thinking_token_budget =
        extract_thinking_budget(req.thinking_token_budget, req.thinking.as_ref());
    let template_kwargs = match resolve_anthropic_template_kwargs(
        engine.info.frontend_contract.as_ref(),
        req.thinking,
        req.tool_choice.as_ref(),
    ) {
        Ok(k) => k,
        Err(e) => return error_response(e),
    };
    let grammar = match resolve_dsml_tool_choice_grammar(
        engine.info.frontend_contract.as_ref(),
        &parsed_tc,
        effective_tools.as_ref(),
    ) {
        Ok(g) => g,
        Err(e) => return error_response(e),
    };
    let rendered = match engine.chat_template.render_with_cuts_and_kwargs(
        &chat,
        effective_tools.as_ref(),
        true,
        template_kwargs.as_ref(),
        &engine.tokenizer,
    ) {
        Ok(r) => r,
        Err(e) => return error_response(e),
    };
    let model_name = match resolve_requested_model(&engine, req.model.as_deref()) {
        Ok(m) => m,
        Err(e) => return error_response(e),
    };
    let initial_start = if grammar.is_some() {
        OutputStart::Content
    } else {
        detect_output_start(
            engine.info.frontend_contract.as_ref(),
            &rendered.text,
            &rendered.tokens,
            &engine.tokenizer,
        )
    };
    let input_token_count = rendered.tokens.len();
    let initial_recipient = if grammar.is_some() {
        None
    } else {
        detect_recipient_start_name(engine.info.frontend_contract.as_ref(), &rendered.text)
    };
    let registered_tool_names = extract_registered_tool_names(effective_tools.as_ref());
    let infer = InferenceRequest {
        prompt_tokens: rendered.tokens,
        message_cuts: rendered.message_cuts,
        initial_start,
        max_output_tokens: req.max_tokens.unwrap_or(256).max(1),
        sampling,
        core_parameters,
        cache_salt: req.cache_salt,
        skip_prefix_cache_write,
        thinking_token_budget,
        disable_tool_parsing: parsed_tc == ParsedToolChoice::None,
        registered_tool_names,
        initial_recipient,
        seed: req.seed.unwrap_or_else(default_request_seed),
        verbatim: false,
        stops,
        grammar,
        image_tensor_bytes: None,
        vision_grid_thw: None,
    };
    let (req_id, mut rx) = match engine.submit(infer) {
        Ok(p) => p,
        Err(e) => return error_response(e),
    };
    let mut deadlines = RequestDeadlines::new(request_started, &state.config);
    let msg_id = generated_id("msg_");

    if req.stream {
        let guard = CancelGuard::new(req_id, engine.clone());
        // Without configured timeouts, return SSE headers immediately (no first-event
        // prefetch) so the 15 s keepalive stays active during long prefills.
        let first_event = if deadlines.has_any_timeout() {
            match await_first_stream_event(&mut rx, &mut deadlines).await {
                Ok(event) => event,
                Err(kind) => return timeout_error_response(kind),
            }
        } else {
            None
        };
        let stream_log = StreamLogGuard::new(
            request_id_from_extension(request_id_ext),
            "POST",
            "/v1/messages",
            request_started,
        );
        let stream = futures_util::stream::unfold(
            (
                rx,
                false,
                AnthropicOpenBlock::None,
                0usize,
                false,
                false,
                VecDeque::<Event>::new(),
                guard,
                deadlines,
                first_event,
                stream_log,
            ),
            move |(
                mut rx,
                mut started,
                mut open_block,
                mut next_idx,
                mut had_tools,
                mut done,
                mut pending,
                mut guard,
                mut deadlines,
                mut prefetched,
                mut stream_log,
            )| {
                let msg_id = msg_id.clone();
                let model_name = model_name.clone();
                async move {
                    if let Some(ev) = pending.pop_front() {
                        return Some((
                            Ok::<Event, Infallible>(ev),
                            (
                                rx,
                                started,
                                open_block,
                                next_idx,
                                had_tools,
                                done,
                                pending,
                                guard,
                                deadlines,
                                prefetched,
                                stream_log,
                            ),
                        ));
                    }
                    if done {
                        return None;
                    }
                    if !started {
                        started = true;
                        let ev = Event::default().event("message_start").data(
                            json!({
                                "type": "message_start",
                                "message": {
                                    "id": msg_id,
                                    "type": "message",
                                    "role": "assistant",
                                    "model": model_name,
                                    "content": [],
                                    "stop_reason": Value::Null,
                                    "usage": {
                                        "input_tokens": input_token_count,
                                        "output_tokens": 0,
                                    }
                                }
                            })
                            .to_string(),
                        );
                        return Some((
                            Ok::<Event, Infallible>(ev),
                            (
                                rx,
                                started,
                                open_block,
                                next_idx,
                                had_tools,
                                done,
                                pending,
                                guard,
                                deadlines,
                                prefetched,
                                stream_log,
                            ),
                        ));
                    }
                    loop {
                        let ev = if let Some(ev) = prefetched.take() {
                            ev
                        } else {
                            match recv_stream_event(&mut rx, &mut deadlines).await {
                                StreamRecv::Event(ev) => ev,
                                StreamRecv::Timeout(kind) => {
                                    guard.cancel_now();
                                    stream_log.set_outcome("timeout");
                                    done = true;
                                    return Some((
                                        Ok(anthropic_timeout_sse_error_event(kind)),
                                        (
                                            rx,
                                            started,
                                            open_block,
                                            next_idx,
                                            had_tools,
                                            done,
                                            pending,
                                            guard,
                                            deadlines,
                                            prefetched,
                                            stream_log,
                                        ),
                                    ));
                                }
                                StreamRecv::Closed => return None,
                            }
                        };
                        match ev {
                            StreamEvent::Delta {
                                content,
                                reasoning,
                                tool_calls,
                                ..
                            } => {
                                if !reasoning.is_empty() {
                                    let idx = match open_block {
                                        AnthropicOpenBlock::Thinking(i) => i,
                                        other => {
                                            if let AnthropicOpenBlock::Text(prev) = other {
                                                pending.push_back(
                                                    Event::default()
                                                        .event("content_block_stop")
                                                        .data(
                                                            json!({
                                                                "type": "content_block_stop",
                                                                "index": prev,
                                                            })
                                                            .to_string(),
                                                        ),
                                                );
                                            }
                                            let i = next_idx;
                                            next_idx += 1;
                                            open_block = AnthropicOpenBlock::Thinking(i);
                                            pending.push_back(
                                                Event::default()
                                                    .event("content_block_start")
                                                    .data(
                                                        json!({
                                                            "type": "content_block_start",
                                                            "index": i,
                                                            "content_block": {"type": "thinking", "thinking": ""},
                                                        })
                                                        .to_string(),
                                                    ),
                                            );
                                            i
                                        }
                                    };
                                    pending.push_back(
                                        Event::default().event("content_block_delta").data(
                                            json!({
                                                "type": "content_block_delta",
                                                "index": idx,
                                                "delta": {"type": "thinking_delta", "thinking": reasoning}
                                            })
                                            .to_string(),
                                        ),
                                    );
                                }
                                if !content.is_empty() {
                                    let idx = match open_block {
                                        AnthropicOpenBlock::Text(i) => i,
                                        other => {
                                            if let AnthropicOpenBlock::Thinking(prev) = other {
                                                pending.push_back(
                                                    Event::default()
                                                        .event("content_block_stop")
                                                        .data(
                                                            json!({
                                                                "type": "content_block_stop",
                                                                "index": prev,
                                                            })
                                                            .to_string(),
                                                        ),
                                                );
                                            }
                                            let i = next_idx;
                                            next_idx += 1;
                                            open_block = AnthropicOpenBlock::Text(i);
                                            pending.push_back(
                                                Event::default()
                                                    .event("content_block_start")
                                                    .data(
                                                        json!({
                                                            "type": "content_block_start",
                                                            "index": i,
                                                            "content_block": {"type": "text", "text": ""},
                                                        })
                                                        .to_string(),
                                                    ),
                                            );
                                            i
                                        }
                                    };
                                    pending.push_back(
                                        Event::default().event("content_block_delta").data(
                                            json!({
                                                "type": "content_block_delta",
                                                "index": idx,
                                                "delta": {"type": "text_delta", "text": content}
                                            })
                                            .to_string(),
                                        ),
                                    );
                                }
                                if !tool_calls.is_empty() {
                                    had_tools = true;
                                    match open_block {
                                        AnthropicOpenBlock::Thinking(prev)
                                        | AnthropicOpenBlock::Text(prev) => {
                                            pending.push_back(
                                                Event::default().event("content_block_stop").data(
                                                    json!({
                                                        "type": "content_block_stop",
                                                        "index": prev,
                                                    })
                                                    .to_string(),
                                                ),
                                            );
                                            open_block = AnthropicOpenBlock::None;
                                        }
                                        AnthropicOpenBlock::None => {}
                                    }
                                    for tc in tool_calls {
                                        let i = next_idx;
                                        next_idx += 1;
                                        pending.push_back(
                                            Event::default().event("content_block_start").data(
                                                json!({
                                                    "type": "content_block_start",
                                                    "index": i,
                                                    "content_block": {
                                                        "type": "tool_use",
                                                        "id": tc.id,
                                                        "name": tc.name,
                                                        "input": {},
                                                    }
                                                })
                                                .to_string(),
                                            ),
                                        );
                                        pending.push_back(
                                            Event::default().event("content_block_delta").data(
                                                json!({
                                                    "type": "content_block_delta",
                                                    "index": i,
                                                    "delta": {
                                                        "type": "input_json_delta",
                                                        "partial_json": tc.arguments,
                                                    }
                                                })
                                                .to_string(),
                                            ),
                                        );
                                        pending.push_back(
                                            Event::default().event("content_block_stop").data(
                                                json!({
                                                    "type": "content_block_stop",
                                                    "index": i,
                                                })
                                                .to_string(),
                                            ),
                                        );
                                    }
                                }
                                if let Some(ev) = pending.pop_front() {
                                    return Some((
                                        Ok(ev),
                                        (
                                            rx,
                                            started,
                                            open_block,
                                            next_idx,
                                            had_tools,
                                            done,
                                            pending,
                                            guard,
                                            deadlines,
                                            prefetched,
                                            stream_log,
                                        ),
                                    ));
                                }
                            }
                            StreamEvent::Done {
                                cached_prompt_tokens,
                                completion_tokens,
                                finish_reason,
                                ..
                            } => {
                                guard.disarm();
                                stream_log.set_outcome("completed");
                                done = true;
                                match open_block {
                                    AnthropicOpenBlock::Thinking(prev)
                                    | AnthropicOpenBlock::Text(prev) => {
                                        pending.push_back(
                                            Event::default().event("content_block_stop").data(
                                                json!({
                                                    "type": "content_block_stop",
                                                    "index": prev,
                                                })
                                                .to_string(),
                                            ),
                                        );
                                        open_block = AnthropicOpenBlock::None;
                                    }
                                    AnthropicOpenBlock::None => {}
                                }
                                pending.push_back(
                                    Event::default().event("message_delta").data(
                                        json!({
                                            "type": "message_delta",
                                            "delta": {
                                                "stop_reason": anthropic_stop_reason(finish_reason, had_tools),
                                                "stop_sequence": Value::Null,
                                            },
                                            "usage": {
                                                "output_tokens": completion_tokens,
                                                "cache_read_input_tokens": cached_prompt_tokens,
                                            },
                                        })
                                        .to_string(),
                                    ),
                                );
                                pending.push_back(
                                    Event::default().event("message_stop").data(
                                        json!({
                                            "type": "message_stop",
                                        })
                                        .to_string(),
                                    ),
                                );
                                let ev = pending.pop_front().expect("message_delta/stop queued");
                                return Some((
                                    Ok(ev),
                                    (
                                        rx,
                                        started,
                                        open_block,
                                        next_idx,
                                        had_tools,
                                        done,
                                        pending,
                                        guard,
                                        deadlines,
                                        prefetched,
                                        stream_log,
                                    ),
                                ));
                            }
                            StreamEvent::Error { message, .. } => {
                                guard.disarm();
                                stream_log.set_outcome("error");
                                done = true;
                                let ev = Event::default().event("error").data(
                                    json!({"type": "error", "error": {"message": message}})
                                        .to_string(),
                                );
                                return Some((
                                    Ok(ev),
                                    (
                                        rx,
                                        started,
                                        open_block,
                                        next_idx,
                                        had_tools,
                                        done,
                                        pending,
                                        guard,
                                        deadlines,
                                        prefetched,
                                        stream_log,
                                    ),
                                ));
                            }
                        }
                    }
                }
            },
        );
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
    }

    let mut guard = CancelGuard::new(req_id, engine.clone());
    let mut content = String::new();
    let mut thinking = String::new();
    let mut full_tools: Vec<ParsedToolCall> = Vec::new();
    let mut pt = 0;
    let mut cached_pt = 0;
    let mut ct = 0;
    let mut fr = FinishReason::Stop;
    loop {
        let ev = match recv_stream_event(&mut rx, &mut deadlines).await {
            StreamRecv::Event(ev) => ev,
            StreamRecv::Timeout(kind) => return timeout_error_response(kind),
            StreamRecv::Closed => break,
        };
        match ev {
            StreamEvent::Delta {
                content: c,
                reasoning: r,
                tool_calls,
                ..
            } => {
                content.push_str(&c);
                thinking.push_str(&r);
                full_tools.extend(tool_calls);
            }
            StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
            } => {
                guard.disarm();
                fr = finish_reason;
                pt = prompt_tokens;
                cached_pt = cached_prompt_tokens;
                ct = completion_tokens;
                break;
            }
            StreamEvent::Error { message, poisoned } => {
                guard.disarm();
                return error_response(if poisoned {
                    ForgeError::Poisoned(message)
                } else {
                    ForgeError::Frontend(message)
                });
            }
        }
    }

    enforce_tool_choice_compliance(&parsed_tc, &mut content, &mut full_tools);

    let mut content_blocks = Vec::new();
    if !thinking.is_empty() {
        content_blocks.push(json!({"type": "thinking", "thinking": thinking}));
    }
    if !content.is_empty() || full_tools.is_empty() {
        content_blocks.push(json!({"type": "text", "text": content}));
    }
    for tc in &full_tools {
        let input_val: Value =
            serde_json::from_str(&tc.arguments).unwrap_or_else(|_| json!({"raw": tc.arguments}));
        content_blocks.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": input_val,
        }));
    }

    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": content_blocks,
        "stop_reason": anthropic_stop_reason(fr, !full_tools.is_empty()),
        "usage": {
            "input_tokens": pt,
            "output_tokens": ct,
            "cache_read_input_tokens": cached_pt,
        }
    }))
    .into_response()
}

// ============================================================================
// Helpers
// ============================================================================

#[derive(Serialize)]
struct OpenAiToolCall<'a> {
    index: usize,
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiToolFunction<'a>,
}

#[derive(Serialize)]
struct OpenAiToolFunction<'a> {
    name: &'a str,
    arguments: &'a str,
}

fn format_tool_calls_json(calls: &[ParsedToolCall]) -> Value {
    let items: Vec<OpenAiToolCall<'_>> = calls
        .iter()
        .map(|c| OpenAiToolCall {
            index: c.index,
            id: &c.id,
            kind: "function",
            function: OpenAiToolFunction {
                name: &c.name,
                arguments: &c.arguments,
            },
        })
        .collect();
    serde_json::to_value(items).unwrap_or_else(|_| json!([]))
}

fn finish_reason_str(fr: FinishReason, has_tool_calls: bool) -> &'static str {
    if has_tool_calls && fr == FinishReason::Stop {
        return "tool_calls";
    }
    match fr {
        FinishReason::Stop | FinishReason::Cancelled => "stop",
        FinishReason::Length => "length",
    }
}

fn anthropic_stop_reason(fr: FinishReason, has_tool_calls: bool) -> &'static str {
    if has_tool_calls && fr == FinishReason::Stop {
        return "tool_use";
    }
    match fr {
        FinishReason::Stop | FinishReason::Cancelled => "end_turn",
        FinishReason::Length => "max_tokens",
    }
}

fn unix_timestamp_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ============================================================================
// POST /v1/images/generations & POST /v1/images/edits (JSON + Multipart + SSE)
// ============================================================================

#[derive(Debug, Clone, Default, Deserialize)]
struct ImageGenerationRequestBody {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    output_format: Option<String>,
    #[serde(default)]
    steps: Option<u32>,
    #[serde(default)]
    num_inference_steps: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    guidance_scale: Option<f32>,
    #[serde(default)]
    negative_prompt: Option<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
    // Explicitly captured OpenAI fields rejected with HTTP 400 `unsupported_feature`.
    #[serde(default)]
    quality: Option<Value>,
    #[serde(default)]
    style: Option<Value>,
    #[serde(default)]
    background: Option<Value>,
    #[serde(default)]
    moderation: Option<Value>,
    #[serde(default)]
    partial_images: Option<Value>,
    #[serde(default)]
    input_fidelity: Option<Value>,
    #[serde(default)]
    mask: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct ImageEditJsonBody {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    output_format: Option<String>,
    #[serde(default)]
    steps: Option<u32>,
    #[serde(default)]
    num_inference_steps: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    guidance_scale: Option<f32>,
    #[serde(default)]
    negative_prompt: Option<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    image: Option<Value>,
    #[serde(default)]
    images: Option<Vec<Value>>,
    #[serde(default)]
    mask: Option<Value>,
    #[serde(default)]
    quality: Option<Value>,
    #[serde(default)]
    style: Option<Value>,
    #[serde(default)]
    background: Option<Value>,
    #[serde(default)]
    moderation: Option<Value>,
    #[serde(default)]
    partial_images: Option<Value>,
    #[serde(default)]
    input_fidelity: Option<Value>,
}

#[derive(Debug, Clone)]
struct ParsedImageRequest {
    prompt: String,
    model: Option<String>,
    n: u32,
    size: Option<String>,
    response_format: Option<String>,
    output_format: Option<String>,
    steps: Option<u32>,
    seed: Option<u64>,
    guidance_scale: Option<f32>,
    negative_prompt: Option<String>,
    stream: bool,
    core_parameters: Option<BTreeMap<String, f32>>,
    reference_images: Vec<Vec<u8>>,
    has_non_empty_mask: bool,
    quality: Option<Value>,
    style: Option<Value>,
    background: Option<Value>,
    moderation: Option<Value>,
    partial_images: Option<Value>,
    input_fidelity: Option<Value>,
}

fn value_is_non_empty(val: Option<&Value>) -> bool {
    match val {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.trim().is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
        Some(_) => true,
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ValidatedImagePlan {
    bucket_index: u32,
    width: u32,
    height: u32,
    steps: u32,
    seed: u64,
    output_format: String,
    n: u32,
    core_parameters: Vec<(String, f32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ImageValidationError {
    UnsupportedFeature(String),
    InvalidRequest(String),
}

impl ImageValidationError {
    fn into_response(self) -> Response {
        match self {
            ImageValidationError::UnsupportedFeature(msg) => unsupported_feature_response(msg),
            ImageValidationError::InvalidRequest(msg) => {
                error_response(ForgeError::InvalidRequest(msg))
            }
        }
    }
}

fn validate_and_resolve_image_request(
    info: &crate::runtime::ModelInfo,
    req: &ParsedImageRequest,
    is_edit: bool,
) -> Result<ValidatedImagePlan, ImageValidationError> {
    let Some(ref diff) = info.diffusion else {
        return Err(ImageValidationError::UnsupportedFeature(
            "loaded core does not support image diffusion endpoints".to_string(),
        ));
    };
    if MediaModality::try_from(diff.modality) != Ok(MediaModality::Image) {
        return Err(ImageValidationError::UnsupportedFeature(
            "loaded diffusion core does not support still-image generation".to_string(),
        ));
    }
    if is_edit && !diff.supports_edits {
        return Err(ImageValidationError::UnsupportedFeature(
            "/v1/images/edits is not supported by this core".to_string(),
        ));
    }
    if req.prompt.trim().is_empty() && diff.requires_text_encoder {
        return Err(ImageValidationError::InvalidRequest(
            "prompt must be non-empty".to_string(),
        ));
    }

    // Strict fail-closed rejection for unsupported OpenAI fields.
    for (field_name, val) in [
        ("quality", req.quality.as_ref()),
        ("style", req.style.as_ref()),
        ("background", req.background.as_ref()),
        ("moderation", req.moderation.as_ref()),
        ("partial_images", req.partial_images.as_ref()),
        ("input_fidelity", req.input_fidelity.as_ref()),
    ] {
        if value_is_non_empty(val) {
            return Err(ImageValidationError::UnsupportedFeature(format!(
                "parameter `{field_name}` is not supported"
            )));
        }
    }
    if req.has_non_empty_mask && !diff.supports_mask {
        return Err(ImageValidationError::UnsupportedFeature(
            "parameter `mask` is not supported by this core".to_string(),
        ));
    }
    if req
        .negative_prompt
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        && !diff.supports_negative_prompt
    {
        return Err(ImageValidationError::UnsupportedFeature(
            "parameter `negative_prompt` is not supported by this core".to_string(),
        ));
    }
    if let Some(ref rf) = req.response_format {
        let rf_trim = rf.trim();
        if !rf_trim.is_empty() && !rf_trim.eq_ignore_ascii_case("b64_json") {
            return Err(ImageValidationError::UnsupportedFeature(format!(
                "response_format `{rf_trim}` is not supported (only `b64_json` is supported)"
            )));
        }
    }
    if req.n == 0 || req.n > diff.max_batch_outputs {
        return Err(ImageValidationError::UnsupportedFeature(format!(
            "n={} exceeds core max_batch_outputs ({})",
            req.n, diff.max_batch_outputs
        )));
    }
    if is_edit && req.reference_images.is_empty() {
        return Err(ImageValidationError::InvalidRequest(
            "/v1/images/edits requires at least one reference image".to_string(),
        ));
    }
    if req.reference_images.len() > diff.max_reference_media as usize {
        return Err(ImageValidationError::UnsupportedFeature(format!(
            "received {} reference images, exceeding core max_reference_media ({})",
            req.reference_images.len(),
            diff.max_reference_media
        )));
    }

    // Resolve output format against declared supported_output_formats.
    let output_format = match req
        .output_format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(fmt) => {
            let lower = fmt.to_ascii_lowercase();
            let normalized = if lower == "jpg" {
                "jpeg".to_string()
            } else {
                lower
            };
            if !diff
                .supported_output_formats
                .iter()
                .any(|f| f.eq_ignore_ascii_case(&normalized))
            {
                return Err(ImageValidationError::UnsupportedFeature(format!(
                    "output_format `{fmt}` is not supported (supported: {})",
                    diff.supported_output_formats.join(", ")
                )));
            }
            normalized
        }
        None => diff.default_output_format.clone(),
    };

    // Resolve step count against declared IterationBounds.
    let it = diff.iterations.ok_or_else(|| {
        ImageValidationError::InvalidRequest("core missing IterationBounds".to_string())
    })?;
    let steps = req.steps.unwrap_or(it.default_steps);
    if steps < it.min_steps || steps > it.max_steps {
        return Err(ImageValidationError::UnsupportedFeature(format!(
            "steps={steps} outside core iteration_bounds [{}..={}]",
            it.min_steps, it.max_steps
        )));
    }

    // Resolve optional guidance_scale -> declared `CoreParameterSpec` named "guidance_scale".
    let mut merged_cp = req.core_parameters.clone().unwrap_or_default();
    if let Some(gs) = req.guidance_scale {
        if !gs.is_finite() {
            return Err(ImageValidationError::InvalidRequest(
                "guidance_scale must be finite".to_string(),
            ));
        }
        if !info
            .core_parameters
            .iter()
            .any(|spec| spec.name == "guidance_scale")
        {
            return Err(ImageValidationError::UnsupportedFeature(
                "parameter `guidance_scale` is not supported by this core".to_string(),
            ));
        }
        merged_cp.insert("guidance_scale".to_string(), gs);
    }
    let resolved_cp = crate::runtime::resolve_core_parameters_with_defaults(
        &info.core_parameters,
        &info.default_core_parameters,
        (!merged_cp.is_empty()).then_some(&merged_cp),
    )
    .map_err(|e| ImageValidationError::UnsupportedFeature(e.to_string()))?;

    // For edits with "auto" / omitted size, probe first reference image dimensions for bucket snap.
    let ref_dims = if is_edit {
        req.reference_images
            .first()
            .and_then(|bytes| image::load_from_memory(bytes).ok())
            .map(|img| (img.width(), img.height()))
    } else {
        None
    };
    let bucket = snap_media_bucket(diff, req.size.as_deref(), ref_dims)
        .map_err(|e| ImageValidationError::InvalidRequest(e.to_string()))?;

    Ok(ValidatedImagePlan {
        bucket_index: bucket.bucket_index,
        width: bucket.width,
        height: bucket.height,
        steps,
        seed: req.seed.unwrap_or_else(default_request_seed),
        output_format,
        n: req.n,
        core_parameters: resolved_cp,
    })
}

/// One parsed field from an RFC 7578 `multipart/form-data` request body.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MultipartField {
    name: String,
    filename: Option<String>,
    content_type: Option<String>,
    data: Vec<u8>,
}

/// Extract the `boundary` parameter from a `multipart/form-data; boundary=...` header.
fn extract_multipart_boundary(content_type: &str) -> Result<String, ForgeError> {
    let mut parts = content_type.split(';');
    let media_type = parts.next().unwrap_or("").trim();
    if !media_type.eq_ignore_ascii_case("multipart/form-data") {
        return Err(ForgeError::InvalidRequest(format!(
            "expected multipart/form-data Content-Type, got `{content_type}`"
        )));
    }
    for param in parts {
        let trimmed = param.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let raw = v.trim();
                let unquoted = raw
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .unwrap_or(raw);
                if unquoted.is_empty() || unquoted.len() > 128 {
                    return Err(ForgeError::InvalidRequest(
                        "invalid multipart boundary length".to_string(),
                    ));
                }
                return Ok(unquoted.to_string());
            }
        }
    }
    Err(ForgeError::InvalidRequest(
        "multipart/form-data Content-Type missing boundary parameter".to_string(),
    ))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_disposition_param(header_val: &str, key: &str) -> Option<String> {
    for seg in header_val.split(';').skip(1) {
        let trimmed = seg.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim().eq_ignore_ascii_case(key) {
                let raw = v.trim();
                let val = raw
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .unwrap_or(raw);
                return Some(val.to_string());
            }
        }
    }
    None
}

/// Pure-Rust RFC 7578 `multipart/form-data` parser over raw `Bytes` (zero extra crates).
fn parse_multipart_form_data(
    content_type: &str,
    body: &[u8],
) -> Result<Vec<MultipartField>, ForgeError> {
    let boundary = extract_multipart_boundary(content_type)?;
    let delim = format!("--{boundary}").into_bytes();
    let mut fields = Vec::new();

    let Some(first_pos) = find_bytes(body, &delim) else {
        return Err(ForgeError::InvalidRequest(
            "multipart body missing initial boundary".to_string(),
        ));
    };
    let mut cursor = first_pos + delim.len();

    while cursor < body.len() {
        // Check closing delimiter `--`.
        if body[cursor..].starts_with(b"--") {
            break;
        }
        // Skip CRLF or LF after boundary.
        if body[cursor..].starts_with(b"\r\n") {
            cursor += 2;
        } else if body[cursor..].starts_with(b"\n") {
            cursor += 1;
        } else {
            return Err(ForgeError::InvalidRequest(
                "malformed multipart boundary line ending".to_string(),
            ));
        }

        // Find header/body separator (`\r\n\r\n` or `\n\n`).
        let (hdr_end, body_start) = if let Some(rel) = find_bytes(&body[cursor..], b"\r\n\r\n") {
            (cursor + rel, cursor + rel + 4)
        } else if let Some(rel) = find_bytes(&body[cursor..], b"\n\n") {
            (cursor + rel, cursor + rel + 2)
        } else {
            return Err(ForgeError::InvalidRequest(
                "multipart part missing header terminator".to_string(),
            ));
        };
        let hdr_str = std::str::from_utf8(&body[cursor..hdr_end]).map_err(|_| {
            ForgeError::InvalidRequest("multipart part headers must be valid UTF-8".to_string())
        })?;
        let mut field_name: Option<String> = None;
        let mut filename: Option<String> = None;
        let mut part_ct: Option<String> = None;
        for line in hdr_str.lines() {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-disposition") {
                    field_name = parse_disposition_param(v.trim(), "name");
                    filename = parse_disposition_param(v.trim(), "filename");
                } else if k.trim().eq_ignore_ascii_case("content-type") {
                    part_ct = Some(v.trim().to_string());
                }
            }
        }
        let Some(next_rel) = find_bytes(&body[body_start..], &delim) else {
            return Err(ForgeError::InvalidRequest(
                "multipart part missing closing boundary".to_string(),
            ));
        };
        let mut part_end = body_start + next_rel;
        // Strip single trailing CRLF or LF belonging to the boundary delimiter.
        if part_end >= body_start + 2 && &body[part_end - 2..part_end] == b"\r\n" {
            part_end -= 2;
        } else if part_end >= body_start + 1 && body[part_end - 1] == b'\n' {
            part_end -= 1;
        }
        if let Some(name) = field_name {
            fields.push(MultipartField {
                name,
                filename,
                content_type: part_ct,
                data: body[body_start..part_end].to_vec(),
            });
        }
        cursor = body_start + next_rel + delim.len();
    }

    Ok(fields)
}

fn decode_edit_image_string(raw: &str, max_bytes: usize) -> Result<Vec<u8>, ForgeError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ForgeError::InvalidRequest(
            "reference image string must not be empty".to_string(),
        ));
    }
    if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("data:") {
        let (_mime, bytes) = parse_image_data_uri(trimmed)?;
        if bytes.len() > max_bytes {
            return Err(ForgeError::InvalidRequest(format!(
                "reference image size {} B exceeds limit {max_bytes} B",
                bytes.len()
            )));
        }
        return Ok(bytes);
    }
    decode_base64_bounded(trimmed, max_bytes)
}

fn extract_json_edit_images(val: &Value, max_bytes: usize) -> Result<Vec<Vec<u8>>, ForgeError> {
    match val {
        Value::String(s) => Ok(vec![decode_edit_image_string(s, max_bytes)?]),
        Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                match item {
                    Value::String(s) => out.push(decode_edit_image_string(s, max_bytes)?),
                    Value::Object(obj) => {
                        let s = obj
                            .get("image_url")
                            .or_else(|| obj.get("url"))
                            .or_else(|| obj.get("b64_json"))
                            .and_then(Value::as_str)
                            .ok_or_else(|| {
                                ForgeError::InvalidRequest(
                                    "image object must contain `image_url`, `url`, or `b64_json` string"
                                        .to_string(),
                                )
                            })?;
                        out.push(decode_edit_image_string(s, max_bytes)?);
                    }
                    _ => {
                        return Err(ForgeError::InvalidRequest(
                            "image array entries must be base64/data-URI strings or objects"
                                .to_string(),
                        ))
                    }
                }
            }
            Ok(out)
        }
        Value::Null => Ok(Vec::new()),
        _ => Err(ForgeError::InvalidRequest(
            "`image` field must be a base64/data-URI string or array".to_string(),
        )),
    }
}

fn parse_edit_request_from_json(
    body: &[u8],
    max_ref_bytes: usize,
) -> Result<ParsedImageRequest, ForgeError> {
    let parsed: ImageEditJsonBody = serde_json::from_slice(body).map_err(|e| {
        ForgeError::InvalidRequest(format!("invalid JSON body for /v1/images/edits: {e}"))
    })?;
    let mut reference_images = Vec::new();
    if let Some(ref img_val) = parsed.image {
        reference_images.extend(extract_json_edit_images(img_val, max_ref_bytes)?);
    }
    if let Some(ref imgs) = parsed.images {
        for item in imgs {
            reference_images.extend(extract_json_edit_images(item, max_ref_bytes)?);
        }
    }
    Ok(ParsedImageRequest {
        prompt: parsed.prompt,
        model: parsed.model,
        n: parsed.n.unwrap_or(1),
        size: parsed.size,
        response_format: parsed.response_format,
        output_format: parsed.output_format,
        steps: parsed.steps.or(parsed.num_inference_steps),
        seed: parsed.seed,
        guidance_scale: parsed.guidance_scale,
        negative_prompt: parsed.negative_prompt,
        stream: parsed.stream,
        core_parameters: parsed.core_parameters,
        reference_images,
        has_non_empty_mask: value_is_non_empty(parsed.mask.as_ref()),
        quality: parsed.quality,
        style: parsed.style,
        background: parsed.background,
        moderation: parsed.moderation,
        partial_images: parsed.partial_images,
        input_fidelity: parsed.input_fidelity,
    })
}

fn parse_edit_request_from_multipart(
    content_type: &str,
    body: &[u8],
    max_ref_bytes: usize,
) -> Result<ParsedImageRequest, ForgeError> {
    let fields = parse_multipart_form_data(content_type, body)?;
    let mut req = ParsedImageRequest {
        prompt: String::new(),
        model: None,
        n: 1,
        size: None,
        response_format: None,
        output_format: None,
        steps: None,
        seed: None,
        guidance_scale: None,
        negative_prompt: None,
        stream: false,
        core_parameters: None,
        reference_images: Vec::new(),
        has_non_empty_mask: false,
        quality: None,
        style: None,
        background: None,
        moderation: None,
        partial_images: None,
        input_fidelity: None,
    };
    let mut total_ref_bytes: usize = 0;

    for f in fields {
        let name = f.name.as_str();
        match name {
            "image" | "image[]" => {
                if !f.data.is_empty() {
                    total_ref_bytes = total_ref_bytes.saturating_add(f.data.len());
                    if total_ref_bytes > max_ref_bytes {
                        return Err(ForgeError::InvalidRequest(format!(
                            "total reference image bytes ({total_ref_bytes}) exceed limit ({max_ref_bytes})"
                        )));
                    }
                    req.reference_images.push(f.data);
                }
            }
            "mask" => {
                if !f.data.is_empty() {
                    req.has_non_empty_mask = true;
                }
            }
            _ => {
                let text = String::from_utf8(f.data).map_err(|_| {
                    ForgeError::InvalidRequest(format!(
                        "multipart field `{name}` must be valid UTF-8"
                    ))
                })?;
                let trimmed = text.trim();
                match name {
                    "prompt" => req.prompt = text,
                    "model" if !trimmed.is_empty() => req.model = Some(trimmed.to_string()),
                    "n" if !trimmed.is_empty() => {
                        req.n = trimmed.parse::<u32>().map_err(|_| {
                            ForgeError::InvalidRequest(format!("invalid integer for `n`: `{trimmed}`"))
                        })?;
                    }
                    "size" if !trimmed.is_empty() => req.size = Some(trimmed.to_string()),
                    "response_format" if !trimmed.is_empty() => {
                        req.response_format = Some(trimmed.to_string())
                    }
                    "output_format" if !trimmed.is_empty() => {
                        req.output_format = Some(trimmed.to_string())
                    }
                    "steps" | "num_inference_steps" if !trimmed.is_empty() => {
                        req.steps = Some(trimmed.parse::<u32>().map_err(|_| {
                            ForgeError::InvalidRequest(format!(
                                "invalid integer for `{name}`: `{trimmed}`"
                            ))
                        })?);
                    }
                    "seed" if !trimmed.is_empty() => {
                        req.seed = Some(trimmed.parse::<u64>().map_err(|_| {
                            ForgeError::InvalidRequest(format!(
                                "invalid integer for `seed`: `{trimmed}`"
                            ))
                        })?);
                    }
                    "guidance_scale" if !trimmed.is_empty() => {
                        req.guidance_scale = Some(trimmed.parse::<f32>().map_err(|_| {
                            ForgeError::InvalidRequest(format!(
                                "invalid float for `guidance_scale`: `{trimmed}`"
                            ))
                        })?);
                    }
                    "negative_prompt" if !trimmed.is_empty() => {
                        req.negative_prompt = Some(text)
                    }
                    "stream" if !trimmed.is_empty() => {
                        req.stream = trimmed.eq_ignore_ascii_case("true") || trimmed == "1";
                    }
                    "core_parameters" if !trimmed.is_empty() => {
                        let map: BTreeMap<String, f32> =
                            serde_json::from_str(trimmed).map_err(|e| {
                                ForgeError::InvalidRequest(format!(
                                    "invalid JSON for `core_parameters`: {e}"
                                ))
                            })?;
                        req.core_parameters = Some(map);
                    }
                    "quality" if !trimmed.is_empty() => {
                        req.quality = Some(Value::String(trimmed.to_string()))
                    }
                    "style" if !trimmed.is_empty() => {
                        req.style = Some(Value::String(trimmed.to_string()))
                    }
                    "background" if !trimmed.is_empty() => {
                        req.background = Some(Value::String(trimmed.to_string()))
                    }
                    "moderation" if !trimmed.is_empty() => {
                        req.moderation = Some(Value::String(trimmed.to_string()))
                    }
                    "partial_images" if !trimmed.is_empty() => {
                        req.partial_images = Some(Value::String(trimmed.to_string()))
                    }
                    "input_fidelity" if !trimmed.is_empty() => {
                        req.input_fidelity = Some(Value::String(trimmed.to_string()))
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(req)
}

fn prepare_diffusion_submission(
    engine: &EngineHandle,
    parsed: ParsedImageRequest,
    is_edit: bool,
) -> Result<(String, ValidatedImagePlan, DiffusionImageRequest), Response> {
    let model_name = match resolve_requested_model(engine, parsed.model.as_deref()) {
        Ok(m) => m,
        Err(e) => return Err(error_response(e)),
    };
    let plan = match validate_and_resolve_image_request(&engine.info, &parsed, is_edit) {
        Ok(p) => p,
        Err(e) => return Err(e.into_response()),
    };

    let prompt_tokens = if engine
        .info
        .diffusion
        .as_ref()
        .is_some_and(|d| d.requires_text_encoder)
    {
        engine.tokenizer.encode(&parsed.prompt)
    } else {
        Vec::new()
    };
    let negative_prompt_tokens = parsed
        .negative_prompt
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| engine.tokenizer.encode(s))
        .unwrap_or_default();

    // Pack reference images into Vision tensor bytes if editing with a Vision-enabled core.
    let (ref_tensor_bytes, ref_grid_thw, ref_meta) =
        if !parsed.reference_images.is_empty() && engine.info.vision_capacity.is_vision_enabled() {
            let mut data_uris = Vec::with_capacity(parsed.reference_images.len());
            let mut meta = Vec::with_capacity(parsed.reference_images.len());
            for (idx, raw) in parsed.reference_images.iter().enumerate() {
                let (w, h) = image::load_from_memory(raw)
                    .map(|img| (img.width(), img.height()))
                    .unwrap_or((plan.width, plan.height));
                meta.push([1u32, w, h, 1u32, 0u32, idx as u32, 0u32, 0u32]);
                data_uris.push(format!("data:image/png;base64,{}", base64_encode(raw)));
            }
            let prep = engine
                .info
                .frontend_contract
                .as_ref()
                .and_then(|fc| fc.image_preprocessor)
                .and_then(|raw| ImagePreprocessorKind::try_from(raw).ok())
                .unwrap_or(ImagePreprocessorKind::Unspecified);
            let layout = engine
                .info
                .frontend_contract
                .as_ref()
                .and_then(|fc| fc.image_layout)
                .and_then(|raw| ImageLayoutKind::try_from(raw).ok())
                .unwrap_or(ImageLayoutKind::Unspecified);
            let packed = match pack_image_data_uris(
                &data_uris,
                &engine.info.vision_capacity,
                prep,
                layout,
            ) {
                Ok(p) => p,
                Err(e) => return Err(error_response(e)),
            };
            let grid_rows: Vec<[u32; 4]> = packed
                .grid_thw
                .iter()
                .zip(packed.patch_counts.iter())
                .map(|(g, &p)| [g[0], g[1], g[2], p as u32])
                .collect();
            (Some(packed.packed_bytes), Some(grid_rows), meta)
        } else {
            (None, None, Vec::new())
        };

    let diff_req = DiffusionImageRequest {
        prompt: parsed.prompt,
        prompt_tokens,
        negative_prompt_tokens,
        size: parsed.size,
        bucket_index: plan.bucket_index,
        steps: plan.steps,
        seed: plan.seed,
        output_format: plan.output_format.clone(),
        reference_images: parsed.reference_images,
        reference_image_tensor_bytes: ref_tensor_bytes,
        reference_vision_grid_thw: ref_grid_thw,
        reference_media_meta: ref_meta,
        stream: parsed.stream,
        core_parameters: plan.core_parameters.clone(),
    };
    Ok((model_name, plan, diff_req))
}

/// Extract the last embedded `data:image/...;base64,...` URI from markdown or plain text.
fn extract_last_markdown_image_data_uri(text: &str) -> Option<&str> {
    let start = text.rfind("data:image/")?;
    let tail = &text[start..];
    let end = tail
        .find(|c: char| c == ')' || c == '"' || c == '\'' || c.is_whitespace())
        .unwrap_or(tail.len());
    let candidate = &tail[..end];
    if candidate.contains(";base64,") {
        Some(candidate)
    } else {
        None
    }
}

/// Direct-in-chat ("Nano Banana") `/v1/chat/completions` handler for image diffusion cores.
///
/// Accepts standard OpenAI chat messages (both JSON and SSE streaming), extracts the last user
/// turn's prompt plus any attached images (or carries forward the most recent conversation image
/// for multi-turn conversational edits when `supports_edits` is enabled), and responds with an
/// inline markdown image `![Generated image](data:<mime>;base64,<b64>)`.
async fn execute_diffusion_chat_completion(
    engine: EngineHandle,
    request_id_str: String,
    request_started: Instant,
    req: ChatCompletionsRequest,
) -> Response {
    let Some(ref diff) = engine.info.diffusion else {
        return unsupported_feature_response(
            "/v1/chat/completions is not supported on this diffusion-only core",
        );
    };
    if MediaModality::try_from(diff.modality) != Ok(MediaModality::Image) {
        return unsupported_feature_response(
            "/v1/chat/completions is only supported on image diffusion cores",
        );
    }

    let (messages, image_urls) = match normalize_chat_messages(req.messages) {
        Ok(pair) => pair,
        Err(e) => return error_response(e),
    };
    let Some((last_user_idx, last_user)) = messages
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| m.role.eq_ignore_ascii_case("user"))
    else {
        return error_response(ForgeError::InvalidRequest(
            "/v1/chat/completions requires at least one `user` message".to_string(),
        ));
    };

    let prompt = last_user.content.replace("<image>", " ").trim().to_string();
    if prompt.is_empty() {
        return error_response(ForgeError::InvalidRequest(
            "last `user` message must contain non-empty text prompt".to_string(),
        ));
    }

    let max_ref_bytes = usize::try_from(diff.max_reference_media_bytes)
        .ok()
        .filter(|&v| v > 0)
        .unwrap_or(64 * 1024 * 1024);
    let max_ref_count = usize::try_from(diff.max_reference_media).unwrap_or(0);

    let mut reference_images: Vec<Vec<u8>> = Vec::new();
    let mut last_user_img_indices: Vec<usize> = Vec::new();
    if let Some(parts) = last_user.content_parts.as_ref() {
        for part in parts {
            if part.get("type").and_then(Value::as_str) == Some("image") {
                if let Some(idx) = part.get("image_index").and_then(Value::as_u64) {
                    last_user_img_indices.push(idx as usize);
                }
            }
        }
    }

    if !last_user_img_indices.is_empty() {
        if !diff.supports_edits {
            return unsupported_feature_response(
                "image edits are not supported by this diffusion core",
            );
        }
        for idx in last_user_img_indices {
            if let Some(url) = image_urls.get(idx) {
                match decode_edit_image_string(url, max_ref_bytes) {
                    Ok(bytes) => reference_images.push(bytes),
                    Err(e) => return error_response(e),
                }
            }
        }
    } else if diff.supports_edits && max_ref_count > 0 {
        // Multi-turn conversational edit carry-over: reuse the most recent generated or
        // attached image in the conversation history when the user sends a follow-up prompt.
        for prev in messages[..last_user_idx].iter().rev() {
            if let Some(uri) = extract_last_markdown_image_data_uri(&prev.content) {
                if let Ok(bytes) = decode_edit_image_string(uri, max_ref_bytes) {
                    reference_images.push(bytes);
                    break;
                }
            }
            if let Some(parts) = prev.content_parts.as_ref() {
                if let Some(idx) = parts
                    .iter()
                    .rev()
                    .filter(|p| p.get("type").and_then(Value::as_str) == Some("image"))
                    .find_map(|p| p.get("image_index").and_then(Value::as_u64))
                {
                    if let Some(url) = image_urls.get(idx as usize) {
                        if let Ok(bytes) = decode_edit_image_string(url, max_ref_bytes) {
                            reference_images.push(bytes);
                            break;
                        }
                    }
                }
            }
        }
    }

    let is_edit = !reference_images.is_empty();
    let parsed = ParsedImageRequest {
        prompt,
        model: req.model.clone(),
        n: 1,
        size: None,
        response_format: Some("b64_json".to_string()),
        output_format: None,
        steps: None,
        seed: req.seed,
        guidance_scale: None,
        negative_prompt: None,
        stream: req.stream,
        core_parameters: req.core_parameters,
        reference_images,
        has_non_empty_mask: false,
        quality: None,
        style: None,
        background: None,
        moderation: None,
        partial_images: None,
        input_fidelity: None,
    };

    let (model_name, _plan, diff_req) = match prepare_diffusion_submission(&engine, parsed, is_edit) {
        Ok(triple) => triple,
        Err(resp) => return resp,
    };
    let prompt_tok_count = diff_req.prompt_tokens.len();
    let (req_id, mut rx) = match engine.submit_diffusion(diff_req) {
        Ok(pair) => pair,
        Err(e) => return error_response(e),
    };

    let cmpl_id = format!("chatcmpl-{request_id_str}");

    if req.stream {
        let guard = CancelGuard::new(req_id, engine.clone());
        let log_guard = StreamLogGuard::new(
            request_id_str,
            "POST",
            "/v1/chat/completions",
            request_started,
        );
        let initial_state = Some((rx, guard, log_guard, cmpl_id, model_name, prompt_tok_count, 0u8));
        let stream: std::pin::Pin<Box<dyn Stream<Item = Result<Event, Infallible>> + Send>> =
            Box::pin(async_stream_unfold(
                |state: Option<(
                    tokio::sync::mpsc::UnboundedReceiver<DiffusionEvent>,
                    CancelGuard,
                    StreamLogGuard,
                    String,
                    String,
                    usize,
                    u8,
                )>| async move {
                    let Some((
                        mut receiver,
                        mut guard,
                        mut log_guard,
                        cmpl_id,
                        model_name,
                        prompt_tok_count,
                        phase,
                    )) = state
                    else {
                        return None;
                    };
                    if phase == 1 {
                        let stop_chunk = json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": unix_timestamp_s(),
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop",
                            }],
                            "usage": {
                                "prompt_tokens": prompt_tok_count,
                                "completion_tokens": 1,
                                "total_tokens": prompt_tok_count + 1,
                            },
                        });
                        return Some((
                            Ok(Event::default().data(stop_chunk.to_string())),
                            Some((receiver, guard, log_guard, cmpl_id, model_name, prompt_tok_count, 2)),
                        ));
                    }
                    if phase == 2 {
                        return Some((Ok(Event::default().data("[DONE]")), None));
                    }

                    loop {
                        match receiver.recv().await {
                            Some(DiffusionEvent::Progress { .. }) => continue,
                            Some(DiffusionEvent::Completed {
                                mime_type,
                                bytes,
                                ..
                            }) => {
                                guard.disarm();
                                log_guard.set_outcome("completed");
                                let content = format!(
                                    "![Generated image](data:{mime_type};base64,{})",
                                    base64_encode(&bytes)
                                );
                                let chunk = json!({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": unix_timestamp_s(),
                                    "model": model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "role": "assistant",
                                            "content": content,
                                        },
                                        "finish_reason": Value::Null,
                                    }],
                                });
                                return Some((
                                    Ok(Event::default().data(chunk.to_string())),
                                    Some((
                                        receiver,
                                        guard,
                                        log_guard,
                                        cmpl_id,
                                        model_name,
                                        prompt_tok_count,
                                        1,
                                    )),
                                ));
                            }
                            Some(DiffusionEvent::Error { message, .. }) => {
                                guard.disarm();
                                log_guard.set_outcome("error");
                                let ev = Event::default().data(
                                    json!({
                                        "error": {
                                            "message": message,
                                            "type": "server_error",
                                        }
                                    })
                                    .to_string(),
                                );
                                return Some((Ok(ev), None));
                            }
                            None => return None,
                        }
                    }
                },
                initial_state,
            ));
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
    }

    let mut guard = CancelGuard::new(req_id, engine);
    while let Some(ev) = rx.recv().await {
        match ev {
            DiffusionEvent::Progress { .. } => {}
            DiffusionEvent::Completed {
                mime_type,
                bytes,
                ..
            } => {
                guard.disarm();
                let content = format!(
                    "![Generated image](data:{mime_type};base64,{})",
                    base64_encode(&bytes)
                );
                return Json(json!({
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": unix_timestamp_s(),
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": content,
                        },
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tok_count,
                        "completion_tokens": 1,
                        "total_tokens": prompt_tok_count + 1,
                    },
                }))
                .into_response();
            }
            DiffusionEvent::Error { message, poisoned } => {
                guard.disarm();
                let err = if poisoned {
                    ForgeError::Poisoned(message)
                } else {
                    ForgeError::InvalidRequest(message)
                };
                return error_response(err);
            }
        }
    }
    error_response(ForgeError::Contract(
        "diffusion stream closed before completion".to_string(),
    ))
}

async fn execute_image_request(
    engine: EngineHandle,
    request_id_str: String,
    request_started: Instant,
    path: &'static str,
    parsed: ParsedImageRequest,
    is_edit: bool,
) -> Response {
    let stream = parsed.stream;
    let (_model_name, plan, diff_req) = match prepare_diffusion_submission(&engine, parsed, is_edit) {
        Ok(triple) => triple,
        Err(resp) => return resp,
    };

    if stream {
        if plan.n > 1 {
            return unsupported_feature_response(
                "SSE streaming currently supports n=1; omit `stream` or set `n=1`",
            );
        }
        let (req_id, rx) = match engine.submit_diffusion(diff_req) {
            Ok(pair) => pair,
            Err(e) => return error_response(e),
        };
        let guard = CancelGuard::new(req_id, engine.clone());
        let log_guard = StreamLogGuard::new(request_id_str, "POST", path, request_started);
        let output_format = plan.output_format.clone();
        let initial_state = Some((rx, guard, log_guard, output_format));
        let stream: std::pin::Pin<Box<dyn Stream<Item = Result<Event, Infallible>> + Send>> =
            Box::pin(async_stream_unfold(
                |state: Option<(
                    tokio::sync::mpsc::UnboundedReceiver<DiffusionEvent>,
                    CancelGuard,
                    StreamLogGuard,
                    String,
                )>| async move {
                    let Some((mut receiver, mut guard, mut log_guard, output_format)) = state
                    else {
                        return None;
                    };
                    match receiver.recv().await {
                        Some(DiffusionEvent::Progress {
                            stage,
                            step,
                            total_steps,
                            elapsed_ms,
                        }) => {
                            let ev = Event::default().event("image_generation.progress").data(
                                json!({
                                    "type": "image_generation.progress",
                                    "stage": stage,
                                    "step": step,
                                    "total_steps": total_steps,
                                    "elapsed_ms": elapsed_ms,
                                })
                                .to_string(),
                            );
                            Some((Ok(ev), Some((receiver, guard, log_guard, output_format))))
                        }
                        Some(DiffusionEvent::Completed {
                            mime_type,
                            bytes,
                            width,
                            height,
                            steps,
                            seed,
                            encode_ms,
                            denoise_ms,
                            decode_ms,
                            ..
                        }) => {
                            guard.disarm();
                            log_guard.set_outcome("completed");
                            let b64 = base64_encode(&bytes);
                            let ev = Event::default().event("image_generation.completed").data(
                                json!({
                                    "type": "image_generation.completed",
                                    "created_at": unix_timestamp_s(),
                                    "b64_json": b64,
                                    "output_format": output_format,
                                    "mime_type": mime_type,
                                    "size": format!("{width}x{height}"),
                                    "width": width,
                                    "height": height,
                                    "steps": steps,
                                    "seed": seed,
                                    "usage": {
                                        "encode_ms": encode_ms,
                                        "denoise_ms": denoise_ms,
                                        "decode_ms": decode_ms,
                                    },
                                })
                                .to_string(),
                            );
                            Some((Ok(ev), None))
                        }
                        Some(DiffusionEvent::Error { message, .. }) => {
                            guard.disarm();
                            log_guard.set_outcome("error");
                            let ev = Event::default().event("error").data(
                                json!({
                                    "error": {
                                        "message": message,
                                        "type": "server_error",
                                    }
                                })
                                .to_string(),
                            );
                            Some((Ok(ev), None))
                        }
                        None => None,
                    }
                },
                initial_state,
            ));
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
    }

    let mut data_items: Vec<Value> = Vec::with_capacity(plan.n as usize);
    let mut total_encode_ms: u64 = 0;
    let mut total_denoise_ms: u64 = 0;
    let mut total_decode_ms: u64 = 0;
    let mut last_mime = String::new();
    let mut last_width = plan.width;
    let mut last_height = plan.height;
    let mut last_steps = plan.steps;

    for idx in 0..plan.n {
        let mut item_req = diff_req.clone();
        item_req.seed = plan.seed.wrapping_add(u64::from(idx));
        let (req_id, mut rx) = match engine.submit_diffusion(item_req) {
            Ok(pair) => pair,
            Err(e) => return error_response(e),
        };
        let mut guard = CancelGuard::new(req_id, engine.clone());
        let mut completed = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                DiffusionEvent::Progress { .. } => {}
                DiffusionEvent::Completed {
                    mime_type,
                    bytes,
                    width,
                    height,
                    steps,
                    seed: _,
                    encode_ms,
                    denoise_ms,
                    decode_ms,
                    ..
                } => {
                    guard.disarm();
                    last_mime = mime_type;
                    last_width = width;
                    last_height = height;
                    last_steps = steps;
                    total_encode_ms = total_encode_ms.saturating_add(encode_ms);
                    total_denoise_ms = total_denoise_ms.saturating_add(denoise_ms);
                    total_decode_ms = total_decode_ms.saturating_add(decode_ms);
                    data_items.push(json!({
                        "b64_json": base64_encode(&bytes),
                    }));
                    completed = true;
                    break;
                }
                DiffusionEvent::Error { message, poisoned } => {
                    guard.disarm();
                    let err = if poisoned {
                        ForgeError::Poisoned(message)
                    } else {
                        ForgeError::InvalidRequest(message)
                    };
                    return error_response(err);
                }
            }
        }
        if !completed {
            return error_response(ForgeError::Contract(
                "diffusion stream closed before completion".to_string(),
            ));
        }
    }

    Json(json!({
        "created": unix_timestamp_s(),
        "data": data_items,
        "output_format": plan.output_format,
        "mime_type": last_mime,
        "size": format!("{last_width}x{last_height}"),
        "usage": {
            "encode_ms": total_encode_ms,
            "denoise_ms": total_denoise_ms,
            "decode_ms": total_decode_ms,
            "steps": last_steps,
            "seed": plan.seed,
            "n": plan.n,
        }
    }))
    .into_response()
}

fn async_stream_unfold<S, F, Fut, T>(
    f: F,
    seed: S,
) -> impl Stream<Item = T>
where
    F: FnMut(S) -> Fut,
    Fut: std::future::Future<Output = Option<(T, S)>>,
{
    futures_util::stream::unfold(seed, f)
}

async fn images_generations_handler(
    State(engine): State<EngineHandle>,
    request_id_ext: Option<Extension<RequestId>>,
    headers: HeaderMap,
    Json(req): Json<ImageGenerationRequestBody>,
) -> Response {
    let request_started = Instant::now();
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let request_id = request_id_from_extension(request_id_ext);
    let parsed = ParsedImageRequest {
        prompt: req.prompt,
        model: req.model,
        n: req.n.unwrap_or(1),
        size: req.size,
        response_format: req.response_format,
        output_format: req.output_format,
        steps: req.steps.or(req.num_inference_steps),
        seed: req.seed,
        guidance_scale: req.guidance_scale,
        negative_prompt: req.negative_prompt,
        stream: req.stream,
        core_parameters: req.core_parameters,
        reference_images: Vec::new(),
        has_non_empty_mask: value_is_non_empty(req.mask.as_ref()),
        quality: req.quality,
        style: req.style,
        background: req.background,
        moderation: req.moderation,
        partial_images: req.partial_images,
        input_fidelity: req.input_fidelity,
    };
    execute_image_request(
        engine,
        request_id,
        request_started,
        "/v1/images/generations",
        parsed,
        false,
    )
    .await
}

async fn images_edits_handler(
    State(engine): State<EngineHandle>,
    request_id_ext: Option<Extension<RequestId>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let request_started = Instant::now();
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let Some(ref diff) = engine.info.diffusion else {
        return unsupported_feature_response(
            "/v1/images/edits is not supported by this core",
        );
    };
    if MediaModality::try_from(diff.modality) != Ok(MediaModality::Image) || !diff.supports_edits {
        return unsupported_feature_response(
            "/v1/images/edits is not supported by this core",
        );
    }
    let max_ref_bytes = usize::try_from(diff.max_reference_media_bytes)
        .ok()
        .filter(|&b| b > 0)
        .unwrap_or(DEFAULT_HTTP_BODY_BYTES);
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json");
    let parsed = if content_type
        .trim_start()
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        match parse_edit_request_from_multipart(content_type, &body, max_ref_bytes) {
            Ok(p) => p,
            Err(e) => return error_response(e),
        }
    } else {
        match parse_edit_request_from_json(&body, max_ref_bytes) {
            Ok(p) => p,
            Err(e) => return error_response(e),
        }
    };
    let request_id = request_id_from_extension(request_id_ext);
    execute_image_request(
        engine,
        request_id,
        request_started,
        "/v1/images/edits",
        parsed,
        true,
    )
    .await
}

// ============================================================================
// POST /v1/videos/generations (`MediaModality::Video` & `MediaModality::AudioVideo`)
// ============================================================================

#[derive(Debug, Clone, Default, Deserialize)]
struct VideoGenerationRequestBody {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    seconds: Option<f64>,
    #[serde(default)]
    frames: Option<u32>,
    #[serde(default)]
    fps: Option<f64>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    output_format: Option<String>,
    #[serde(default)]
    steps: Option<u32>,
    #[serde(default)]
    num_inference_steps: Option<u32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    guidance_scale: Option<f32>,
    #[serde(default)]
    negative_prompt: Option<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
}

#[derive(Debug, Clone)]
struct ParsedVideoRequest {
    prompt: String,
    model: Option<String>,
    n: u32,
    size: Option<String>,
    seconds: Option<f64>,
    frames: Option<u32>,
    fps: Option<f64>,
    response_format: Option<String>,
    output_format: Option<String>,
    steps: Option<u32>,
    seed: Option<u64>,
    guidance_scale: Option<f32>,
    negative_prompt: Option<String>,
    stream: bool,
    core_parameters: Option<BTreeMap<String, f32>>,
}

impl From<VideoGenerationRequestBody> for ParsedVideoRequest {
    fn from(req: VideoGenerationRequestBody) -> Self {
        Self {
            prompt: req.prompt,
            model: req.model,
            n: req.n.unwrap_or(1),
            size: req.size,
            seconds: req.seconds,
            frames: req.frames,
            fps: req.fps,
            response_format: req.response_format,
            output_format: req.output_format,
            steps: req.steps.or(req.num_inference_steps),
            seed: req.seed,
            guidance_scale: req.guidance_scale,
            negative_prompt: req.negative_prompt,
            stream: req.stream,
            core_parameters: req.core_parameters,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoResponseFormat {
    B64Json,
    Mp4Binary,
}

#[derive(Debug, Clone, PartialEq)]
struct ValidatedVideoPlan {
    bucket_index: u32,
    width: u32,
    height: u32,
    frames: u32,
    fps: f64,
    has_audio: bool,
    steps: u32,
    seed: u64,
    output_format: String,
    response_format: VideoResponseFormat,
    n: u32,
    core_parameters: Vec<(String, f32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum VideoValidationError {
    UnsupportedFeature(String),
    InvalidRequest(String),
    NotImplemented(String),
}

impl VideoValidationError {
    fn into_response(self) -> Response {
        match self {
            VideoValidationError::UnsupportedFeature(msg) => unsupported_feature_response(msg),
            VideoValidationError::InvalidRequest(msg) => {
                error_response(ForgeError::InvalidRequest(msg))
            }
            VideoValidationError::NotImplemented(msg) => not_implemented_response(msg),
        }
    }
}

fn validate_and_resolve_video_request(
    info: &crate::runtime::ModelInfo,
    req: &ParsedVideoRequest,
) -> Result<ValidatedVideoPlan, VideoValidationError> {
    validate_and_resolve_video_request_with_media_io(info, req, cfg!(feature = "media-io"))
}

fn validate_and_resolve_video_request_with_media_io(
    info: &crate::runtime::ModelInfo,
    req: &ParsedVideoRequest,
    media_io_enabled: bool,
) -> Result<ValidatedVideoPlan, VideoValidationError> {
    let Some(ref diff) = info.diffusion else {
        return Err(VideoValidationError::UnsupportedFeature(
            "loaded core does not support video diffusion endpoints".to_string(),
        ));
    };
    let modality = MediaModality::try_from(diff.modality);
    if !matches!(
        modality,
        Ok(MediaModality::Video | MediaModality::AudioVideo)
    ) {
        return Err(VideoValidationError::UnsupportedFeature(
            "loaded diffusion core does not support video or audio-video generation".to_string(),
        ));
    }
    if req.prompt.trim().is_empty() && diff.requires_text_encoder {
        return Err(VideoValidationError::InvalidRequest(
            "prompt must be non-empty".to_string(),
        ));
    }
    if req
        .negative_prompt
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        && !diff.supports_negative_prompt
    {
        return Err(VideoValidationError::UnsupportedFeature(
            "parameter `negative_prompt` is not supported by this core".to_string(),
        ));
    }

    let response_format = match req
        .response_format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => VideoResponseFormat::B64Json,
        Some(rf) if rf.eq_ignore_ascii_case("b64_json") => VideoResponseFormat::B64Json,
        Some(rf) if rf.eq_ignore_ascii_case("mp4") || rf.eq_ignore_ascii_case("binary") => {
            VideoResponseFormat::Mp4Binary
        }
        Some(other) => {
            return Err(VideoValidationError::UnsupportedFeature(format!(
                "response_format `{other}` is not supported (supported: b64_json, mp4)"
            )));
        }
    };

    if req.n == 0 || req.n > diff.max_batch_outputs {
        return Err(VideoValidationError::UnsupportedFeature(format!(
            "n={} exceeds core max_batch_outputs ({})",
            req.n, diff.max_batch_outputs
        )));
    }
    if response_format == VideoResponseFormat::Mp4Binary && (req.n > 1 || req.stream) {
        return Err(VideoValidationError::UnsupportedFeature(
            "response_format `mp4` requires n=1 and stream=false".to_string(),
        ));
    }
    if req.stream && req.n > 1 {
        return Err(VideoValidationError::UnsupportedFeature(
            "SSE streaming currently supports n=1; omit `stream` or set `n=1`".to_string(),
        ));
    }

    let output_format = match req
        .output_format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(fmt) => {
            let lower = fmt.to_ascii_lowercase();
            if !diff
                .supported_output_formats
                .iter()
                .any(|f| f.eq_ignore_ascii_case(&lower))
            {
                return Err(VideoValidationError::UnsupportedFeature(format!(
                    "output_format `{fmt}` is not supported (supported: {})",
                    diff.supported_output_formats.join(", ")
                )));
            }
            lower
        }
        None => diff.default_output_format.to_ascii_lowercase(),
    };
    if output_format != "mp4" {
        return Err(VideoValidationError::UnsupportedFeature(format!(
            "video output_format `{output_format}` is not supported (only `mp4` is supported)"
        )));
    }

    let it = diff.iterations.ok_or_else(|| {
        VideoValidationError::InvalidRequest("core missing IterationBounds".to_string())
    })?;
    let steps = req.steps.unwrap_or(it.default_steps);
    if steps < it.min_steps || steps > it.max_steps {
        return Err(VideoValidationError::UnsupportedFeature(format!(
            "steps={steps} outside core iteration_bounds [{}..={}]",
            it.min_steps, it.max_steps
        )));
    }

    let mut merged_cp = req.core_parameters.clone().unwrap_or_default();
    if let Some(gs) = req.guidance_scale {
        if !gs.is_finite() {
            return Err(VideoValidationError::InvalidRequest(
                "guidance_scale must be finite".to_string(),
            ));
        }
        if !info
            .core_parameters
            .iter()
            .any(|spec| spec.name == "guidance_scale")
        {
            return Err(VideoValidationError::UnsupportedFeature(
                "parameter `guidance_scale` is not supported by this core".to_string(),
            ));
        }
        merged_cp.insert("guidance_scale".to_string(), gs);
    }
    let resolved_cp = crate::runtime::resolve_core_parameters_with_defaults(
        &info.core_parameters,
        &info.default_core_parameters,
        (!merged_cp.is_empty()).then_some(&merged_cp),
    )
    .map_err(|e| VideoValidationError::UnsupportedFeature(e.to_string()))?;

    let bucket = snap_video_media_bucket(diff, req.size.as_deref(), req.frames, req.seconds, req.fps)
        .map_err(|e| VideoValidationError::InvalidRequest(e.to_string()))?;
    if bucket.fps_numerator == 0 || bucket.fps_denominator == 0 {
        return Err(VideoValidationError::InvalidRequest(format!(
            "video bucket `{}` is missing positive fps_numerator/fps_denominator",
            bucket.label
        )));
    }
    if bucket.width < 16 || bucket.width % 2 != 0 || bucket.height < 16 || bucket.height % 2 != 0 {
        return Err(VideoValidationError::InvalidRequest(format!(
            "video bucket `{}` dimensions {}x{} must be even and >= 16 for H.264 MP4 muxing",
            bucket.label, bucket.width, bucket.height
        )));
    }
    let fps = f64::from(bucket.fps_numerator) / f64::from(bucket.fps_denominator);

    if !media_io_enabled {
        return Err(VideoValidationError::NotImplemented(
            "MP4 video muxing is disabled in this build; rebuild superalloy with `--features media-io` to enable POST /v1/videos/generations"
                .to_string(),
        ));
    }

    Ok(ValidatedVideoPlan {
        bucket_index: bucket.bucket_index,
        width: bucket.width,
        height: bucket.height,
        frames: bucket.frames,
        fps,
        has_audio: bucket.audio_output_bytes > 0,
        steps,
        seed: req.seed.unwrap_or_else(default_request_seed),
        output_format,
        response_format,
        n: req.n,
        core_parameters: resolved_cp,
    })
}

fn prepare_video_diffusion_submission(
    engine: &EngineHandle,
    parsed: ParsedVideoRequest,
) -> Result<(String, ValidatedVideoPlan, DiffusionImageRequest), Response> {
    let model_name = match resolve_requested_model(engine, parsed.model.as_deref()) {
        Ok(m) => m,
        Err(e) => return Err(error_response(e)),
    };
    let plan = match validate_and_resolve_video_request(&engine.info, &parsed) {
        Ok(p) => p,
        Err(e) => return Err(e.into_response()),
    };

    let prompt_tokens = if engine
        .info
        .diffusion
        .as_ref()
        .is_some_and(|d| d.requires_text_encoder)
    {
        engine.tokenizer.encode(&parsed.prompt)
    } else {
        Vec::new()
    };
    let negative_prompt_tokens = parsed
        .negative_prompt
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| engine.tokenizer.encode(s))
        .unwrap_or_default();

    let diff_req = DiffusionImageRequest {
        prompt: parsed.prompt,
        prompt_tokens,
        negative_prompt_tokens,
        size: parsed.size,
        bucket_index: plan.bucket_index,
        steps: plan.steps,
        seed: plan.seed,
        output_format: plan.output_format.clone(),
        reference_images: Vec::new(),
        reference_image_tensor_bytes: None,
        reference_vision_grid_thw: None,
        reference_media_meta: Vec::new(),
        stream: parsed.stream,
        core_parameters: plan.core_parameters.clone(),
    };
    Ok((model_name, plan, diff_req))
}

#[allow(clippy::too_many_arguments)]
fn build_video_generation_response(
    plan: &ValidatedVideoPlan,
    items: Vec<Vec<u8>>,
    mime_type: &str,
    width: u32,
    height: u32,
    frames: u32,
    fps: f64,
    has_audio: bool,
    steps: u32,
    encode_ms: u64,
    denoise_ms: u64,
    decode_ms: u64,
) -> Response {
    if plan.response_format == VideoResponseFormat::Mp4Binary {
        let body = items.into_iter().next().unwrap_or_default();
        return (
            StatusCode::OK,
            [(header::CONTENT_TYPE, mime_type.to_string())],
            body,
        )
            .into_response();
    }

    let data_items: Vec<Value> = items
        .into_iter()
        .map(|bytes| json!({ "b64_json": base64_encode(&bytes) }))
        .collect();
    Json(json!({
        "created": unix_timestamp_s(),
        "data": data_items,
        "output_format": plan.output_format,
        "mime_type": mime_type,
        "size": format!("{width}x{height}"),
        "width": width,
        "height": height,
        "frames": frames,
        "fps": fps,
        "has_audio": has_audio,
        "usage": {
            "encode_ms": encode_ms,
            "denoise_ms": denoise_ms,
            "decode_ms": decode_ms,
            "steps": steps,
            "seed": plan.seed,
            "n": plan.n,
        }
    }))
    .into_response()
}

async fn execute_video_request(
    engine: EngineHandle,
    request_id_str: String,
    request_started: Instant,
    parsed: ParsedVideoRequest,
) -> Response {
    let stream = parsed.stream;
    let (_model_name, plan, diff_req) = match prepare_video_diffusion_submission(&engine, parsed) {
        Ok(triple) => triple,
        Err(resp) => return resp,
    };

    if stream {
        let (req_id, rx) = match engine.submit_diffusion(diff_req) {
            Ok(pair) => pair,
            Err(e) => return error_response(e),
        };
        let guard = CancelGuard::new(req_id, engine.clone());
        let log_guard = StreamLogGuard::new(
            request_id_str,
            "POST",
            "/v1/videos/generations",
            request_started,
        );
        let output_format = plan.output_format.clone();
        let initial_state = Some((rx, guard, log_guard, output_format));
        let sse_stream: std::pin::Pin<Box<dyn Stream<Item = Result<Event, Infallible>> + Send>> =
            Box::pin(async_stream_unfold(
                |state: Option<(
                    tokio::sync::mpsc::UnboundedReceiver<DiffusionEvent>,
                    CancelGuard,
                    StreamLogGuard,
                    String,
                )>| async move {
                    let Some((mut receiver, mut guard, mut log_guard, output_format)) = state
                    else {
                        return None;
                    };
                    match receiver.recv().await {
                        Some(DiffusionEvent::Progress {
                            stage,
                            step,
                            total_steps,
                            elapsed_ms,
                        }) => {
                            let ev = Event::default().event("video_generation.progress").data(
                                json!({
                                    "type": "video_generation.progress",
                                    "stage": stage,
                                    "step": step,
                                    "total_steps": total_steps,
                                    "elapsed_ms": elapsed_ms,
                                })
                                .to_string(),
                            );
                            Some((Ok(ev), Some((receiver, guard, log_guard, output_format))))
                        }
                        Some(DiffusionEvent::Completed {
                            mime_type,
                            bytes,
                            width,
                            height,
                            frames,
                            fps,
                            has_audio,
                            steps,
                            seed,
                            encode_ms,
                            denoise_ms,
                            decode_ms,
                        }) => {
                            guard.disarm();
                            log_guard.set_outcome("completed");
                            let b64 = base64_encode(&bytes);
                            let ev = Event::default().event("video_generation.completed").data(
                                json!({
                                    "type": "video_generation.completed",
                                    "created_at": unix_timestamp_s(),
                                    "b64_json": b64,
                                    "output_format": output_format,
                                    "mime_type": mime_type,
                                    "size": format!("{width}x{height}"),
                                    "width": width,
                                    "height": height,
                                    "frames": frames,
                                    "fps": fps,
                                    "has_audio": has_audio,
                                    "steps": steps,
                                    "seed": seed,
                                    "usage": {
                                        "encode_ms": encode_ms,
                                        "denoise_ms": denoise_ms,
                                        "decode_ms": decode_ms,
                                    },
                                })
                                .to_string(),
                            );
                            Some((Ok(ev), None))
                        }
                        Some(DiffusionEvent::Error { message, .. }) => {
                            guard.disarm();
                            log_guard.set_outcome("error");
                            let ev = Event::default().event("error").data(
                                json!({
                                    "error": {
                                        "message": message,
                                        "type": "server_error",
                                    }
                                })
                                .to_string(),
                            );
                            Some((Ok(ev), None))
                        }
                        None => None,
                    }
                },
                initial_state,
            ));
        return Sse::new(sse_stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
    }

    let mut raw_items: Vec<Vec<u8>> = Vec::with_capacity(plan.n as usize);
    let mut total_encode_ms: u64 = 0;
    let mut total_denoise_ms: u64 = 0;
    let mut total_decode_ms: u64 = 0;
    let mut last_mime = "video/mp4".to_string();
    let mut last_width = plan.width;
    let mut last_height = plan.height;
    let mut last_frames = plan.frames;
    let mut last_fps = plan.fps;
    let mut last_has_audio = plan.has_audio;
    let mut last_steps = plan.steps;

    for idx in 0..plan.n {
        let mut item_req = diff_req.clone();
        item_req.seed = plan.seed.wrapping_add(u64::from(idx));
        let (req_id, mut rx) = match engine.submit_diffusion(item_req) {
            Ok(pair) => pair,
            Err(e) => return error_response(e),
        };
        let mut guard = CancelGuard::new(req_id, engine.clone());
        let mut completed = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                DiffusionEvent::Progress { .. } => {}
                DiffusionEvent::Completed {
                    mime_type,
                    bytes,
                    width,
                    height,
                    frames,
                    fps,
                    has_audio,
                    steps,
                    seed: _,
                    encode_ms,
                    denoise_ms,
                    decode_ms,
                } => {
                    guard.disarm();
                    last_mime = mime_type;
                    last_width = width;
                    last_height = height;
                    last_frames = frames;
                    last_fps = fps;
                    last_has_audio = has_audio;
                    last_steps = steps;
                    total_encode_ms = total_encode_ms.saturating_add(encode_ms);
                    total_denoise_ms = total_denoise_ms.saturating_add(denoise_ms);
                    total_decode_ms = total_decode_ms.saturating_add(decode_ms);
                    raw_items.push(bytes);
                    completed = true;
                    break;
                }
                DiffusionEvent::Error { message, poisoned } => {
                    guard.disarm();
                    let err = if poisoned {
                        ForgeError::Poisoned(message)
                    } else {
                        ForgeError::InvalidRequest(message)
                    };
                    return error_response(err);
                }
            }
        }
        if !completed {
            return error_response(ForgeError::Contract(
                "diffusion stream closed before completion".to_string(),
            ));
        }
    }

    build_video_generation_response(
        &plan,
        raw_items,
        &last_mime,
        last_width,
        last_height,
        last_frames,
        last_fps,
        last_has_audio,
        last_steps,
        total_encode_ms,
        total_denoise_ms,
        total_decode_ms,
    )
}

async fn videos_generations_handler(
    State(engine): State<EngineHandle>,
    request_id_ext: Option<Extension<RequestId>>,
    headers: HeaderMap,
    Json(req): Json<VideoGenerationRequestBody>,
) -> Response {
    let request_started = Instant::now();
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let request_id = request_id_from_extension(request_id_ext);
    execute_video_request(engine, request_id, request_started, ParsedVideoRequest::from(req)).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::{ChatTemplate, NativeTokenizer};
    use tower::ServiceExt as _;

    #[test]
    fn c4_strict_tools_do_not_compile_raw_json_root_grammar_and_tool_choice_parses() {
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }]);
        // C4: strict tool without response_format MUST NOT compile a root JSON grammar.
        assert!(extract_grammar(None).unwrap().is_none());
        // Explicit response_format compiles grammar.
        let rf = json!({"type": "json_object"});
        assert!(extract_grammar(Some(&rf)).unwrap().is_some());

        // tool_choice parsing: none, auto, required, named, and invalid rejections.
        assert_eq!(
            parse_and_resolve_tool_choice(Some(&json!("none")), Some(&tools)).unwrap(),
            (ParsedToolChoice::None, None)
        );
        assert_eq!(
            parse_and_resolve_tool_choice(Some(&json!("required")), Some(&tools))
                .unwrap()
                .0,
            ParsedToolChoice::Required
        );
        assert!(parse_and_resolve_tool_choice(Some(&json!("required")), None).is_err());
        let (tc_named, filtered) = parse_and_resolve_tool_choice(
            Some(&json!({"type": "function", "function": {"name": "get_weather"}})),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(tc_named, ParsedToolChoice::Named("get_weather".to_string()));
        assert_eq!(filtered.unwrap().as_array().unwrap().len(), 1);
        assert!(parse_and_resolve_tool_choice(
            Some(&json!({"type": "function", "function": {"name": "unknown"}})),
            Some(&tools)
        )
        .is_err());
    }

    #[test]
    fn h8_cache_control_anthropic_system_responses_input_text_and_constant_time_auth() {
        // RFC 9111 Cache-Control: no-store
        let mut h = HeaderMap::new();
        assert!(!has_cache_control_no_store(&h));
        h.insert(
            header::CACHE_CONTROL,
            "private, No-Store, max-age=0".parse().unwrap(),
        );
        assert!(has_cache_control_no_store(&h));

        // Anthropic system string and array-of-blocks
        let mut system_activation = AnthropicToolActivation::default();
        assert_eq!(
            extract_anthropic_system_with_activation(
                Some(&json!("Be concise.")),
                &mut system_activation
            )
            .unwrap(),
            Some("Be concise.".to_string())
        );
        assert_eq!(
            extract_anthropic_system_with_activation(
                Some(&json!([
                    {"type": "text", "text": "Part 1. "},
                    {"type": "text", "text": "Part 2."}
                ])),
                &mut system_activation
            )
            .unwrap(),
            Some("Part 1. Part 2.".to_string())
        );

        // Responses structured input_text array parts
        let msgs = input_value_to_messages(&json!([{
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Hello "},
                {"type": "input_text", "text": "world!"}
            ]
        }]));
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].content, "Hello world!");

        // Constant-time comparison + distinct entropy default seeds
        assert!(constant_time_eq(b"secret-123", b"secret-123"));
        assert!(!constant_time_eq(b"secret-123", b"secret-124"));
        assert!(!constant_time_eq(b"secret", b"secret-123"));
        let s1 = default_request_seed();
        let s2 = default_request_seed();
        assert_ne!(s1, s2);
    }

    #[test]
    fn reasoning_effort_vocabulary_and_template_kwargs_forwarding() {
        for effort in REASONING_EFFORT_VALUES {
            assert_eq!(
                validate_reasoning_effort(Some(effort.to_string())).unwrap(),
                Some(effort.to_string())
            );
            assert_eq!(
                validate_reasoning_effort(Some(format!(" {} ", effort.to_uppercase()))).unwrap(),
                Some(effort.to_string())
            );
        }
        assert_eq!(validate_reasoning_effort(None).unwrap(), None);
        assert!(validate_reasoning_effort(Some("turbo".to_string())).is_err());

        let rf = json!({
            "type": "json_schema",
            "json_schema": { "schema": { "type": "object" } }
        });
        let kw = build_template_kwargs(
            Some("xhigh".to_string()),
            Some(false),
            None,
            None,
            None,
            Some(&rf),
            None,
        )
        .unwrap();
        assert_eq!(kw.get("reasoning_effort"), Some(&json!("xhigh")));
        assert_eq!(kw.get("enable_thinking"), Some(&json!(false)));
        assert_eq!(kw.get("response_format"), Some(&rf));
        assert_eq!(kw.get("json_schema"), Some(&json!({ "type": "object" })));
    }

    #[test]
    fn responses_json_schema_normalization_and_multimodal_parts_preservation() {
        // `/v1/responses` `text.format` with top-level `schema` normalizes into
        // `{"type": "json_schema", "json_schema": {"schema": ...}}` and forwards `json_schema`.
        let responses_text = json!({
            "format": {
                "type": "json_schema",
                "name": "answer_schema",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"]
                }
            }
        });
        let normalized_rf = normalize_responses_text_format(Some(&responses_text)).unwrap();
        assert_eq!(normalized_rf["type"], json!("json_schema"));
        assert_eq!(normalized_rf["json_schema"]["name"], json!("answer_schema"));
        assert_eq!(
            normalized_rf["json_schema"]["schema"]["required"],
            json!(["answer"])
        );

        let kw = build_template_kwargs(
            Some("low".to_string()),
            Some(false),
            None,
            None,
            None,
            Some(&normalized_rf),
            None,
        )
        .unwrap();
        assert_eq!(
            kw.get("response_format").and_then(|v| v.get("json_schema")).and_then(|v| v.get("schema")),
            Some(&responses_text["format"]["schema"])
        );
        assert_eq!(kw.get("json_schema"), Some(&responses_text["format"]["schema"]));

        // Multimodal `normalize_chat_messages` preserves structured `content_parts` with `image_index`
        // while keeping plain-text messages `content_parts: None`.
        let inputs = vec![
            ChatMessageInput {
                role: "user".to_string(),
                content: json!("plain text"),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessageInput {
                role: "user".to_string(),
                content: json!([
                    {"type": "text", "text": "Inspect"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB=="}}
                ]),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];
        let (msgs, urls) = normalize_chat_messages(inputs).unwrap();
        assert_eq!(urls.len(), 2);
        assert!(msgs[0].content_parts.is_none());
        let parts = msgs[1].content_parts.as_ref().expect("structured parts preserved");
        assert_eq!(
            parts,
            &vec![
                json!({"type": "text", "text": "Inspect"}),
                json!({"type": "image", "image_index": 0}),
                json!({"type": "image", "image_index": 1}),
            ]
        );
    }

    async fn test_ws_capped_handler(
        Extension(state): Extension<Arc<ServerState>>,
        ws: WebSocketUpgrade,
    ) -> Response {
        let Ok(permit) = state.try_acquire_ws() else {
            return StatusCode::SERVICE_UNAVAILABLE.into_response();
        };
        ws.on_upgrade(move |mut socket| async move {
            let _permit = permit;
            while let Some(Ok(msg)) = socket.recv().await {
                if matches!(msg, WsMessage::Close(_)) {
                    break;
                }
            }
        })
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn server_websocket_concurrency_cap_returns_503_and_releases_on_disconnect() {
        let state = Arc::new(ServerState::new(ServerTransportConfig {
            max_ws_connections: 1,
            ..Default::default()
        }));
        let app = Router::new()
            .route("/ws", get(test_ws_capped_handler))
            .layer(Extension(Arc::clone(&state)));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let url = format!("ws://{addr}/ws");
        let first =
            tokio::time::timeout(Duration::from_secs(3), tokio_tungstenite::connect_async(&url))
                .await
                .expect("connect timeout")
                .expect("first websocket connects");
        assert_eq!(state.ws_available_permits(), 0);

        let second =
            tokio::time::timeout(Duration::from_secs(3), tokio_tungstenite::connect_async(&url))
                .await
                .expect("second connect timeout");
        match second {
            Err(tokio_tungstenite::tungstenite::Error::Http(resp)) => {
                assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            }
            _ => panic!("expected 503 handshake rejection"),
        }

        drop(first);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        loop {
            if state.ws_available_permits() == 1 {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "WS permit not released after disconnect"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let third =
            tokio::time::timeout(Duration::from_secs(3), tokio_tungstenite::connect_async(&url))
                .await
                .expect("third connect timeout");
        assert!(third.is_ok(), "slot should be reusable after disconnect");
        server.abort();
    }

    #[tokio::test]
    async fn server_browser_origin_guard_allows_api_clients_and_rejects_cross_origin() {
        let state = Arc::new(ServerState::new(ServerTransportConfig {
            allowed_origins: vec!["https://trusted.example".to_string()],
            ..Default::default()
        }));
        let app = Router::new()
            .route("/", get(|| async { "ok" }))
            .layer(middleware::from_fn_with_state(
                Arc::clone(&state),
                browser_origin_guard,
            ));

        async fn status(
            app: &Router,
            origin: Option<&str>,
            sec_fetch_site: Option<&str>,
        ) -> StatusCode {
            let mut builder = axum::http::Request::builder().uri("/");
            if let Some(o) = origin {
                builder = builder.header(header::ORIGIN, o);
            }
            if let Some(s) = sec_fetch_site {
                builder = builder.header("sec-fetch-site", s);
            }
            let req = builder.body(axum::body::Body::empty()).unwrap();
            app.clone().oneshot(req).await.unwrap().status()
        }

        // Non-browser API clients (curl/SDKs) pass through untouched.
        assert_eq!(status(&app, None, None).await, StatusCode::OK);
        assert_eq!(status(&app, None, Some("same-origin")).await, StatusCode::OK);
        // Same-origin loopback origins are allowed.
        assert_eq!(status(&app, Some("http://localhost:3000"), None).await, StatusCode::OK);
        assert_eq!(status(&app, Some("http://127.0.0.1:8080"), None).await, StatusCode::OK);
        assert_eq!(status(&app, Some("http://[::1]:8080"), None).await, StatusCode::OK);
        assert_eq!(status(&app, Some("http://localhost"), None).await, StatusCode::OK);
        // Explicit allowlist entry is honored.
        assert_eq!(status(&app, Some("https://trusted.example"), None).await, StatusCode::OK);
        // Cross-site browser requests fail closed.
        assert_eq!(
            status(&app, None, Some("cross-site")).await,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            status(&app, Some("https://evil.example"), None).await,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            status(&app, Some("http://127.0.0.1.evil.example"), None).await,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            status(&app, Some("https://evil.example"), Some("same-origin")).await,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            status(&app, Some("http://localhost:3000/path"), None).await,
            StatusCode::FORBIDDEN
        );
        assert_eq!(status(&app, Some("null"), None).await, StatusCode::FORBIDDEN);
    }

    #[test]
    fn server_csprng_ids_and_fallback_tool_call_ids_are_opaque() {
        let mut ids = std::collections::HashSet::new();
        for _ in 0..256 {
            let id = generated_id("chatcmpl-");
            assert!(id.starts_with("chatcmpl-"));
            assert!(ids.insert(id));
        }
        let mut content = r#"{"x":1}"#.to_string();
        let mut calls: Vec<ParsedToolCall> = Vec::new();
        enforce_tool_choice_compliance(
            &ParsedToolChoice::Named("tool".to_string()),
            &mut content,
            &mut calls,
        );
        assert_eq!(calls.len(), 1);
        assert!(calls[0].id.starts_with("call_"));
        assert_ne!(calls[0].id, "call_0");
        assert_eq!(calls[0].id.len(), "call_".len() + 32);
        assert!(content.is_empty());
        assert_ne!(default_request_seed(), default_request_seed());
    }

    #[tokio::test]
    async fn server_retained_shutdown_watch_notifies_late_subscribers() {
        let state = ServerState::new(ServerTransportConfig::default());
        assert!(!state.is_shutdown());
        let mut early = state.subscribe_shutdown();
        state.trigger_shutdown();
        assert!(state.is_shutdown());
        assert!(
            tokio::time::timeout(Duration::from_millis(100), wait_for_shutdown_watch(&mut early))
                .await
                .is_ok()
        );
        // A subscriber created after shutdown still observes the retained `true` value.
        let mut late = state.subscribe_shutdown();
        assert!(*late.borrow());
        assert!(
            tokio::time::timeout(Duration::from_millis(100), wait_for_shutdown_watch(&mut late))
                .await
                .is_ok()
        );
        state.trigger_shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn server_shutdown_closes_listener_before_drain_and_bounds_grace() {
        use futures_util::StreamExt as _;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let grace = Duration::from_millis(600);
        let state = Arc::new(ServerState::new(ServerTransportConfig {
            shutdown_grace: grace,
            ..Default::default()
        }));
        let app = Router::new().route(
            "/sse",
            get(|| async {
                let first = futures_util::stream::iter(vec![Ok::<_, Infallible>(
                    Event::default().data("hello"),
                )]);
                let pending = futures_util::stream::pending::<Result<Event, Infallible>>();
                Sse::new(first.chain(pending)).into_response()
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task_state = Arc::clone(&state);
        let server_task =
            tokio::spawn(async move { serve_router_with_listener(app, listener, task_state, None).await });

        // Open a streaming SSE connection that will keep the drain busy.
        let mut client =
            tokio::time::timeout(Duration::from_secs(3), tokio::net::TcpStream::connect(addr))
                .await
                .unwrap()
                .unwrap();
        client
            .write_all(
                b"GET /sse HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\n\r\n",
            )
            .await
            .unwrap();
        let mut seen = Vec::new();
        let mut chunk = [0u8; 1024];
        let head_deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while !String::from_utf8_lossy(&seen).contains("\r\n\r\n") {
            let n = tokio::time::timeout_at(head_deadline, client.read(&mut chunk))
                .await
                .expect("SSE headers timeout")
                .unwrap();
            assert!(n > 0, "SSE connection closed before headers");
            seen.extend_from_slice(&chunk[..n]);
        }
        assert!(
            String::from_utf8_lossy(&seen).contains("200"),
            "unexpected SSE head: {}",
            String::from_utf8_lossy(&seen)
        );

        let start = std::time::Instant::now();
        state.trigger_shutdown();

        // The listening socket closes before the drain completes.
        let mut closed_at = None;
        while start.elapsed() < Duration::from_millis(450) {
            match tokio::time::timeout(
                Duration::from_millis(50),
                tokio::net::TcpStream::connect(addr),
            )
            .await
            {
                Ok(Err(_)) | Err(_) => {
                    closed_at = Some(start.elapsed());
                    break;
                }
                Ok(Ok(stream)) => {
                    drop(stream);
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            }
        }
        let closed_at = closed_at.expect("listener did not stop accepting after shutdown");
        assert!(
            closed_at < grace,
            "listener closed only after {closed_at:?}"
        );
        assert!(
            !server_task.is_finished(),
            "drain finished before grace with an open SSE connection"
        );

        let result = tokio::time::timeout(Duration::from_secs(5), server_task)
            .await
            .expect("server did not exit within bounded drain");
        let elapsed = start.elapsed();
        assert!(
            result.expect("server task panicked").is_ok(),
            "serve returned error"
        );
        assert!(
            elapsed >= grace - Duration::from_millis(100),
            "bounded drain returned early at {elapsed:?}"
        );
        assert!(
            elapsed <= grace + Duration::from_secs(2),
            "bounded drain exceeded grace: {elapsed:?}"
        );
        drop(client);
    }

    fn anthropic_tools_with_deferred() -> Value {
        json!([
            {
                "name": "get_time",
                "description": "Return current time",
                "input_schema": {"type": "object", "properties": {}}
            },
            {
                "name": "fetch_doc",
                "description": "Fetch a deferred document",
                "defer_loading": true,
                "input_schema": {
                    "type": "object",
                    "properties": {"doc_id": {"type": "string"}},
                    "required": ["doc_id"]
                }
            }
        ])
    }

    fn test_anthropic_messages(content: Value) -> Vec<AnthropicMessage> {
        vec![AnthropicMessage {
            role: "user".to_string(),
            content,
        }]
    }

    #[test]
    fn anthropic_deferred_tools_activate_via_tool_reference_and_tool_addition_and_match_count_tokens()
    {
        let tools = anthropic_tools_with_deferred();
        let tokenizer = NativeTokenizer::byte_fallback(300, vec![256]);
        let tmpl = ChatTemplate::new(
            "{% if tools %}TOOLS={{ tools | tojson }}{% endif %}{% for m in messages %}|{{ m.role }}:{{ m.content }}{% endfor %}"
                .to_string(),
        )
        .unwrap();

        // Unreferenced deferred tool is withheld from the active tool list and rendered prompt.
        let system = json!([{"type": "text", "text": "System prompt."}]);
        let messages = test_anthropic_messages(json!("hello"));
        let (_sys, chat, effective_tools) =
            prepare_anthropic_input(Some(&system), &messages, Some(&tools)).unwrap();
        let effective = effective_tools.as_ref().unwrap().as_array().unwrap().clone();
        assert_eq!(effective.len(), 1);
        assert_eq!(effective[0]["name"], json!("get_time"));
        let rendered_inactive = tmpl
            .render_with_cuts(&chat, effective_tools.as_ref(), true, &tokenizer)
            .unwrap();
        assert!(!rendered_inactive.text.contains("fetch_doc"));

        // `tool_reference` nested inside a `tool_result` activates the deferred tool.
        let messages_ref = test_anthropic_messages(json!([
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": [
                    {"type": "text", "text": "loaded "},
                    {"type": "tool_reference", "tool_name": "fetch_doc"}
                ]
            }
        ]));
        let (_sys_ref, chat_ref, tools_ref) =
            prepare_anthropic_input(Some(&system), &messages_ref, Some(&tools)).unwrap();
        let effective_ref = tools_ref.as_ref().unwrap().as_array().unwrap().clone();
        assert_eq!(effective_ref.len(), 2);
        assert!(effective_ref.iter().any(|t| t["name"] == json!("fetch_doc")));
        assert_eq!(chat_ref[1].role, "tool");
        assert_eq!(chat_ref[1].tool_call_id.as_deref(), Some("toolu_1"));
        assert!(chat_ref[1].content.contains("[tool_reference: fetch_doc]"));
        let rendered_active = tmpl
            .render_with_cuts(&chat_ref, tools_ref.as_ref(), true, &tokenizer)
            .unwrap();
        assert!(rendered_active.text.contains("fetch_doc"));

        // Both `/v1/messages` and `/v1/messages/count_tokens` share `prepare_anthropic_input`,
        // so re-running the same request produces byte-identical rendered prompts/token counts.
        let (_sys2, chat2, tools2) =
            prepare_anthropic_input(Some(&system), &messages_ref, Some(&tools)).unwrap();
        assert_eq!(chat2, chat_ref);
        assert_eq!(tools2, tools_ref);
        let rendered_count = tmpl
            .render_with_cuts(&chat2, tools2.as_ref(), true, &tokenizer)
            .unwrap();
        assert_eq!(rendered_count.tokens, rendered_active.tokens);

        // `tool_addition` in a system block activates a deferred tool (or injects a declared schema).
        let system_addition = json!([
            {"type": "text", "text": "System prompt."},
            {"type": "tool_addition", "tool_name": "fetch_doc"}
        ]);
        let messages_plain = test_anthropic_messages(json!("hello"));
        let (_sys_add, chat_add, tools_add) =
            prepare_anthropic_input(Some(&system_addition), &messages_plain, Some(&tools)).unwrap();
        assert_eq!(tools_add.as_ref().unwrap().as_array().unwrap().len(), 2);
        assert!(chat_add[0].content.contains("[tool_addition: fetch_doc]"));

        // Injected schema not declared in `tools` is appended cleanly.
        let system_inject = json!([
            {"type": "tool_addition", "tool": {
                "name": "added_tool",
                "description": "Injected schema",
                "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}}
            }}
        ]);
        let (_sys_inj, _chat_inj, tools_inj) =
            prepare_anthropic_input(Some(&system_inject), &messages_plain, Some(&tools)).unwrap();
        let inj_arr = tools_inj.as_ref().unwrap().as_array().unwrap();
        assert_eq!(inj_arr.len(), 2);
        assert!(inj_arr.iter().any(|t| t["name"] == json!("added_tool")));
    }

    #[test]
    fn anthropic_system_tool_addition_without_tools_activates_injected_tool_for_messages_and_count_tokens()
    {
        let tokenizer = NativeTokenizer::byte_fallback(300, vec![256]);
        let tmpl = ChatTemplate::new(
            "{% if tools %}TOOLS={{ tools | tojson }}{% endif %}{% for m in messages %}|{{ m.role }}:{{ m.content }}{% endfor %}"
                .to_string(),
        )
        .unwrap();
        let system = json!([
            {"type": "tool_addition", "tool": {
                "name": "added_tool",
                "description": "Injected schema",
                "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}}
            }}
        ]);
        let messages = test_anthropic_messages(json!("hello"));

        // Both `/v1/messages` and `/v1/messages/count_tokens` call `prepare_anthropic_input`
        // with the request's optional `tools`; an absent `tools` must not drop injected schemas.
        let (_system_text, chat, tools) =
            prepare_anthropic_input(Some(&system), &messages, None).unwrap();
        let tools = tools.expect("injected tool must survive absent `tools`");
        let arr = tools.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["name"], json!("added_tool"));
        assert!(chat[0].content.contains("[tool_addition: added_tool]"));

        let rendered = tmpl
            .render_with_cuts(&chat, Some(&tools), true, &tokenizer)
            .unwrap();
        assert!(rendered.text.contains("added_tool"));

        // Absent tools with no injected schemas still yields no tools.
        let (_sys, _chat, none_tools) =
            prepare_anthropic_input(Some(&json!([{"type": "text", "text": "x"}])), &messages, None)
                .unwrap();
        assert!(none_tools.is_none());
    }

    #[test]
    fn responses_compaction_blob_roundtrip_trigger_replay_and_tamper_rejection() {
        let conversations = json!([
            {"role": "user", "content": "summarize the thread"},
            {"role": "assistant", "content": "working summary"}
        ]);
        let tools = json!([{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        }]);
        let trigger_input = json!([
            {"role": "user", "content": "summarize the thread"},
            {"role": "assistant", "content": "working summary"},
            {"type": "compaction_trigger"}
        ]);
        let resolved = resolve_responses_input(&trigger_input, Some(&tools)).unwrap();
        assert!(resolved.compaction_trigger);
        assert_eq!(resolved.input, conversations);
        let payload = build_compaction_payload(&resolved.input, resolved.tools.as_ref());
        let item = build_compaction_output_item(&payload).unwrap();
        assert_eq!(item["type"], json!("compaction"));
        assert!(item["id"].as_str().unwrap().starts_with("cmp_"));
        let blob = item["encrypted_content"].as_str().unwrap();
        assert!(blob.starts_with("cmp1:"));
        let decoded = decode_compaction_blob(blob).unwrap();
        assert_eq!(decoded, payload);

        // Replay the compaction item with a new user turn: prefix is reconstructed and stored
        // tool definitions are preserved alongside newly supplied tools.
        let replay_input = json!([
            {"type": "compaction", "encrypted_content": blob},
            {"role": "user", "content": "next question"},
            {"type": "additional_tools", "tools": [{
                "type": "function",
                "function": {"name": "extra", "parameters": {"type": "object"}}
            }]}
        ]);
        let replay = resolve_responses_input(&replay_input, None).unwrap();
        assert!(!replay.compaction_trigger);
        assert_eq!(replay.input.as_array().unwrap().len(), 3);
        assert_eq!(replay.input[0]["content"], json!("summarize the thread"));
        assert_eq!(replay.input[2]["content"], json!("next question"));
        let replay_tools = replay.tools.unwrap();
        let replay_names: Vec<&str> = replay_tools
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str))
            .collect();
        assert_eq!(replay_names, vec!["lookup", "extra"]);

        // Tampering with the encrypted blob fails closed.
        let mut tampered = blob.to_string();
        let last = tampered.pop().unwrap();
        tampered.push(if last == 'A' { 'B' } else { 'A' });
        assert!(decode_compaction_blob(&tampered).is_err());
        let tamper_input = json!([{"type": "compaction", "encrypted_content": tampered}]);
        assert!(resolve_responses_input(&tamper_input, None).is_err());
        assert!(decode_compaction_blob("not-a-compaction-blob").is_err());
        assert!(resolve_responses_input(
            &json!([{"type": "compaction"}, {"role": "user", "content": "x"}]),
            None
        )
        .is_err());

        // `compaction_trigger` must be terminal.
        assert!(resolve_responses_input(
            &json!([{"type": "compaction_trigger"}, {"role": "user", "content": "x"}]),
            None
        )
        .is_err());

        // SSE event set contains added/done/completed events for the compaction item.
        let events = compaction_response_events("resp_test", "model-a", &item);
        assert_eq!(events.len(), 4);
    }

    #[test]
    fn logit_bias_empty_accepted_and_non_empty_rejected_unsupported_feature() {
        assert!(validate_logit_bias(None).is_ok());
        assert!(validate_logit_bias(Some(&Value::Null)).is_ok());
        assert!(validate_logit_bias(Some(&json!({}))).is_ok());
        let err = validate_logit_bias(Some(&json!({"1": 1.0}))).unwrap_err();
        assert!(matches!(err, LogitBiasError::UnsupportedFeature(_)));
        assert!(matches!(
            validate_logit_bias(Some(&json!([1.0]))).unwrap_err(),
            LogitBiasError::InvalidFormat(_)
        ));

        let resp = logit_bias_rejection(Some(&json!({"1": 1.0}))).unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let resp_empty = logit_bias_rejection(Some(&json!({})));
        assert!(resp_empty.is_none());
    }

    #[tokio::test]
    async fn logit_bias_rejection_response_has_unsupported_feature_type() {
        let resp = logit_bias_rejection(Some(&json!({"7": -100.0}))).unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["type"], json!("unsupported_feature"));
        assert_eq!(body["error"]["code"], json!("unsupported_feature"));
    }

    #[test]
    fn responses_additional_tools_input_item_merges_into_effective_tools() {
        let request_tools = json!([{
            "type": "function",
            "function": {
                "name": "base_tool",
                "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}
            }
        }]);
        let input = json!([
            {"role": "user", "content": "hi"},
            {"type": "additional_tools", "tools": [{
                "type": "function",
                "function": {"name": "base_tool", "parameters": {"type": "object"}}
            }, {
                "type": "function",
                "function": {"name": "added_tool", "parameters": {"type": "object"}}
            }]}
        ]);
        let resolved = resolve_responses_input(&input, Some(&request_tools)).unwrap();
        assert_eq!(resolved.input.as_array().unwrap().len(), 1);
        let names: Vec<&str> = resolved
            .tools
            .as_ref()
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str))
            .collect();
        assert_eq!(names, vec!["base_tool", "added_tool"]);
        // Request top-level tool definition takes precedence over the older additional_tools schema.
        assert!(resolved.tools.as_ref().unwrap()[0]["function"]["parameters"]
            .get("properties")
            .is_some());
        assert!(resolve_responses_input(
            &json!([{"type": "additional_tools"}]),
            None
        )
        .is_err());
    }

    #[test]
    fn contract_declared_reasoning_effort_enforces_subset_and_legacy_falls_back() {
        let contract = FrontendContract {
            supported_reasoning_efforts: vec!["low".to_string(), "high".to_string()],
            default_reasoning_effort: "low".to_string(),
            ..Default::default()
        };
        assert_eq!(
            resolve_reasoning_effort(Some(&contract), None).unwrap(),
            Some("low".to_string())
        );
        assert_eq!(
            resolve_reasoning_effort(Some(&contract), Some(" HIGH ".to_string())).unwrap(),
            Some("high".to_string())
        );
        assert!(resolve_reasoning_effort(Some(&contract), Some("medium".to_string())).is_err());
        assert!(resolve_reasoning_effort(Some(&contract), Some("max".to_string())).is_err());

        let (supported, default) = reasoning_effort_metadata(Some(&contract));
        assert_eq!(supported, vec!["low".to_string(), "high".to_string()]);
        assert_eq!(default, "low");

        let legacy = FrontendContract::default();
        assert_eq!(resolve_reasoning_effort(Some(&legacy), None).unwrap(), None);
        assert_eq!(
            resolve_reasoning_effort(Some(&legacy), Some("xhigh".to_string())).unwrap(),
            Some("xhigh".to_string())
        );
        assert!(resolve_reasoning_effort(Some(&legacy), Some("turbo".to_string())).is_err());
        assert_eq!(
            validate_reasoning_effort(Some("max".to_string())).unwrap(),
            Some("max".to_string())
        );
        let (legacy_supported, legacy_default) = reasoning_effort_metadata(None);
        assert!(legacy_supported.is_empty());
        assert!(legacy_default.is_empty());
    }

    fn dsml_contract() -> FrontendContract {
        FrontendContract {
            tools: Some(superalloy_ingot::proto::ToolParser {
                kind: ToolParserKind::Dsml as i32,
                ..Default::default()
            }),
            reasoning: Some(superalloy_ingot::proto::ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                close: "</think>".to_string(),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn weather_tools() -> Value {
        json!([
            {
                "type": "function",
                "function": {
                    "name": "functions.get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": false
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "functions.search",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "additionalProperties": false
                    }
                }
            }
        ])
    }

    #[test]
    fn dsml_required_and_named_helper_builds_grammar_with_contract_close_marker() {
        let contract = dsml_contract();
        let tools = weather_tools();

        let mut required = resolve_dsml_tool_choice_grammar(
            Some(&contract),
            &ParsedToolChoice::Required,
            Some(&tools),
        )
        .unwrap()
        .expect("DSML required grammar");
        let good_required = r#"<think>choose</think><dsml:invoke name="functions.get_weather"><dsml:parameter name="city" string="true">Paris</dsml:parameter></dsml:invoke>"#;
        assert!(required.advance_bytes(good_required.as_bytes()).is_ok());
        assert!(required.is_complete());

        let mut named = resolve_dsml_tool_choice_grammar(
            Some(&contract),
            &ParsedToolChoice::Named("functions.get_weather".to_string()),
            Some(&tools),
        )
        .unwrap()
        .expect("DSML named grammar");
        let good_named = r#"<dsml:invoke name="functions.get_weather"><dsml:parameter name="city" string="true">Paris</dsml:parameter></dsml:invoke>"#;
        assert!(named.advance_bytes(good_named.as_bytes()).is_ok());
        assert!(named.is_complete());
        assert!(!named.can_extend_with(
            r#"<dsml:invoke name="functions.search"></dsml:invoke>"#.as_bytes()
        ));

        // Non-DSML contracts do not attach a wire grammar.
        let mut other = dsml_contract();
        other.tools.as_mut().unwrap().kind = ToolParserKind::XmlFunctionCall as i32;
        assert!(resolve_dsml_tool_choice_grammar(
            Some(&other),
            &ParsedToolChoice::Required,
            Some(&tools)
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn bare_tool_name_resolves_to_unique_namespaced_tool_for_choice_and_schema() {
        let tools = weather_tools();
        let (choice, filtered) = parse_and_resolve_tool_choice(
            Some(&json!({"type": "function", "function": {"name": "search"}})),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            choice,
            ParsedToolChoice::Named("functions.search".to_string())
        );
        let filtered = filtered.unwrap();
        assert_eq!(filtered.as_array().unwrap().len(), 1);
        assert_eq!(
            filtered[0]["function"]["name"],
            json!("functions.search")
        );

        let registered = extract_registered_tool_names(Some(&tools));
        let schemas = build_tool_schema_map(Some(&tools));
        let schema = lookup_tool_schema(&schemas, "get_weather", &registered).unwrap();
        assert_eq!(
            schema,
            &tools[0]["function"]["parameters"]
        );

        // Ambiguous bare names still reject cleanly.
        let ambiguous = json!([
            {"type": "function", "function": {"name": "a.tool"}},
            {"type": "function", "function": {"name": "b.tool"}}
        ]);
        assert!(parse_and_resolve_tool_choice(
            Some(&json!({"type": "function", "function": {"name": "tool"}})),
            Some(&ambiguous)
        )
        .is_err());
    }

    fn search_tool_with_required_query() -> Value {
        json!([{
            "type": "function",
            "function": {
                "name": "functions.search",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": false
                }
            }
        }])
    }

    fn assert_dsml_accepts(grammar: &mut CompiledGrammar, wire: &str) {
        assert!(grammar.can_extend_with(wire.as_bytes()), "expected accept: {wire}");
        assert!(grammar.advance_bytes(wire.as_bytes()).is_ok());
        assert!(grammar.is_complete());
    }

    fn assert_dsml_rejects(grammar: &mut CompiledGrammar, wire: &str) {
        assert!(
            !grammar.can_extend_with(wire.as_bytes()),
            "expected reject: {wire}"
        );
        assert!(grammar.advance_bytes(wire.as_bytes()).is_err());
    }

    #[test]
    fn dsml_required_accepts_unique_bare_suffix_and_validates_schema() {
        let contract = dsml_contract();
        let tools = search_tool_with_required_query();
        let build = || {
            resolve_dsml_tool_choice_grammar(
                Some(&contract),
                &ParsedToolChoice::Required,
                Some(&tools),
            )
            .unwrap()
            .expect("DSML required grammar")
        };

        let canonical = r#"<dsml:invoke name="functions.search"><dsml:parameter name="query" string="true">metal</dsml:parameter></dsml:invoke>"#;
        let bare = r#"<dsml:invoke name="search"><dsml:parameter name="query" string="true">metal</dsml:parameter></dsml:invoke>"#;
        let bare_missing = r#"<dsml:invoke name="search"></dsml:invoke>"#;
        let bare_wrong_type = r#"<dsml:invoke name="search"><dsml:parameter name="query" string="false">123</dsml:parameter></dsml:invoke>"#;
        let bare_unknown_param = r#"<dsml:invoke name="search"><dsml:parameter name="query" string="true">metal</dsml:parameter><dsml:parameter name="extra" string="true">x</dsml:parameter></dsml:invoke>"#;

        assert_dsml_accepts(&mut build(), canonical);
        assert_dsml_accepts(&mut build(), bare);
        assert_dsml_rejects(&mut build(), bare_missing);
        assert_dsml_rejects(&mut build(), bare_wrong_type);
        assert_dsml_rejects(&mut build(), bare_unknown_param);
    }

    #[test]
    fn dsml_named_accepts_canonical_and_unique_bare_suffix() {
        let contract = dsml_contract();
        let tools = search_tool_with_required_query();
        let canonical = r#"<dsml:invoke name="functions.search"><dsml:parameter name="query" string="true">metal</dsml:parameter></dsml:invoke>"#;
        let bare = r#"<dsml:invoke name="search"><dsml:parameter name="query" string="true">metal</dsml:parameter></dsml:invoke>"#;
        let bare_missing = r#"<dsml:invoke name="search"></dsml:invoke>"#;

        for requested in ["functions.search", "search"] {
            let build = || {
                resolve_dsml_tool_choice_grammar(
                    Some(&contract),
                    &ParsedToolChoice::Named(requested.to_string()),
                    Some(&tools),
                )
                .unwrap()
                .expect("DSML named grammar")
            };
            assert_dsml_accepts(&mut build(), canonical);
            assert_dsml_accepts(&mut build(), bare);
            assert_dsml_rejects(&mut build(), bare_missing);
        }
    }

    #[test]
    fn dsml_ambiguous_bare_suffix_is_rejected() {
        let contract = dsml_contract();
        let tools = json!([
            {
                "type": "function",
                "function": {
                    "name": "functions.search",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                        "additionalProperties": false
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "mcp.search",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                        "additionalProperties": false
                    }
                }
            }
        ]);

        let canonical = r#"<dsml:invoke name="functions.search"><dsml:parameter name="query" string="true">metal</dsml:parameter></dsml:invoke>"#;
        let bare = r#"<dsml:invoke name="search"><dsml:parameter name="query" string="true">metal</dsml:parameter></dsml:invoke>"#;

        let mut required = resolve_dsml_tool_choice_grammar(
            Some(&contract),
            &ParsedToolChoice::Required,
            Some(&tools),
        )
        .unwrap()
        .expect("DSML required grammar");
        assert_dsml_accepts(&mut required, canonical);
        let mut required_bare = resolve_dsml_tool_choice_grammar(
            Some(&contract),
            &ParsedToolChoice::Required,
            Some(&tools),
        )
        .unwrap()
        .expect("DSML required grammar");
        assert_dsml_rejects(&mut required_bare, bare);

        let mut named = resolve_dsml_tool_choice_grammar(
            Some(&contract),
            &ParsedToolChoice::Named("functions.search".to_string()),
            Some(&tools),
        )
        .unwrap()
        .expect("DSML named grammar");
        assert_dsml_accepts(&mut named, canonical);
        let mut named_bare = resolve_dsml_tool_choice_grammar(
            Some(&contract),
            &ParsedToolChoice::Named("functions.search".to_string()),
            Some(&tools),
        )
        .unwrap()
        .expect("DSML named grammar");
        assert_dsml_rejects(&mut named_bare, bare);
    }

    #[test]
    fn empty_reasoning_close_marker_resolves_to_default_think_close_for_dsml_grammar() {
        let contract = FrontendContract {
            tools: Some(superalloy_ingot::proto::ToolParser {
                kind: ToolParserKind::Dsml as i32,
                ..Default::default()
            }),
            reasoning: Some(superalloy_ingot::proto::ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                close: String::new(),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            contract_reasoning_close_marker(Some(&contract)),
            Some("</think>")
        );

        let tools = weather_tools();
        let mut grammar = resolve_dsml_tool_choice_grammar(
            Some(&contract),
            &ParsedToolChoice::Required,
            Some(&tools),
        )
        .unwrap()
        .expect("DSML required grammar");
        let good_required = r#"<think>choose</think><dsml:invoke name="functions.get_weather"><dsml:parameter name="city" string="true">Paris</dsml:parameter></dsml:invoke>"#;
        assert!(grammar.advance_bytes(good_required.as_bytes()).is_ok());
        assert!(grammar.is_complete());

        // Disabled or absent reasoning parsers contribute no close marker.
        let mut unspecified = contract.clone();
        unspecified.reasoning.as_mut().unwrap().kind = ReasoningParserKind::Unspecified as i32;
        assert_eq!(contract_reasoning_close_marker(Some(&unspecified)), None);
        let mut no_reasoning = contract.clone();
        no_reasoning.reasoning = None;
        assert_eq!(contract_reasoning_close_marker(Some(&no_reasoning)), None);
        assert_eq!(contract_reasoning_close_marker(None), None);
    }

    #[test]
    fn responses_request_tools_override_stale_compacted_tool_schemas() {
        let conversations = json!([{"role": "user", "content": "weather?"}]);
        let stale_tools = json!([
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string", "description": "stale"}}
                    }
                }
            },
            {
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object"}}
            }
        ]);
        let payload = build_compaction_payload(&conversations, Some(&stale_tools));
        let item = build_compaction_output_item(&payload).unwrap();
        let blob = item["encrypted_content"].as_str().unwrap();

        let additional_schema = json!({
            "type": "object",
            "properties": {"city": {"type": "string", "description": "additional"}}
        });
        let request_schema = json!({
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "current"},
                "units": {"type": "string", "enum": ["c", "f"]}
            },
            "required": ["city"]
        });
        let request_tools = json!([{
            "type": "function",
            "function": {"name": "get_weather", "parameters": request_schema.clone()}
        }]);
        let input = json!([
            {"type": "compaction", "encrypted_content": blob},
            {"role": "user", "content": "next"},
            {"type": "additional_tools", "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": additional_schema}
                },
                {
                    "type": "function",
                    "function": {"name": "added_tool", "parameters": {"type": "object"}}
                }
            ]}
        ]);
        let resolved = resolve_responses_input(&input, Some(&request_tools)).unwrap();
        let tools = resolved.tools.expect("effective tools");
        let arr = tools.as_array().unwrap();
        let weather = arr
            .iter()
            .find(|t| t["function"]["name"] == json!("get_weather"))
            .expect("get_weather tool");
        assert_eq!(weather["function"]["parameters"], request_schema);
        assert_eq!(
            weather["function"]["parameters"]["properties"]["units"]["enum"],
            json!(["c", "f"])
        );
        let names: Vec<&str> = arr
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        assert!(names.contains(&"lookup"));
        assert!(names.contains(&"added_tool"));
    }

    #[test]
    fn anthropic_messages_resolve_contract_default_reasoning_effort_like_chat_completions() {
        let contract = FrontendContract {
            supported_reasoning_efforts: vec!["low".to_string(), "high".to_string()],
            default_reasoning_effort: "low".to_string(),
            ..Default::default()
        };
        let chat_kwargs = build_template_kwargs(
            resolve_reasoning_effort(Some(&contract), None).unwrap(),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let messages_kwargs =
            resolve_anthropic_template_kwargs(Some(&contract), None, None).unwrap();
        let count_tokens_kwargs =
            resolve_anthropic_template_kwargs(Some(&contract), None, None).unwrap();
        assert_eq!(messages_kwargs, count_tokens_kwargs);
        assert_eq!(messages_kwargs, Some(chat_kwargs.clone()));
        assert_eq!(
            messages_kwargs
                .as_ref()
                .and_then(|kw| kw.get("reasoning_effort")),
            Some(&json!("low"))
        );

        let legacy = FrontendContract::default();
        let legacy_messages =
            resolve_anthropic_template_kwargs(Some(&legacy), None, None).unwrap();
        let legacy_chat = build_template_kwargs(
            resolve_reasoning_effort(Some(&legacy), None).unwrap(),
            None,
            None,
            None,
            None,
            None,
            None,
        );
        assert_eq!(legacy_messages, legacy_chat);
        assert!(legacy_messages
            .as_ref()
            .map_or(true, |kw| !kw.contains_key("reasoning_effort")));
    }

    #[test]
    fn superalloy_model_metadata_reports_input_modalities_for_text_and_vision_cores() {
        use crate::limits::KvCacheLimit;
        use crate::runtime::ModelInfo;
        use superalloy_ingot::proto::{DefaultSamplingParameters, VisionCapacity};

        let make_info = |vision_capacity: VisionCapacity| ModelInfo {
            model_id: "org/test-model".to_string(),
            served_model_name: None,
            identity: "test-model-v1".to_string(),
            deployment_id: "apple10-tp1".to_string(),
            max_active: 4,
            max_sequence_tokens: 8192,
            effective_max_context: 8192,
            total_kv_pages: 128,
            kv_cache_limit: KvCacheLimit::Context,
            memory_limit: None,
            prefill_chunk_size: 512,
            page_tokens: 64,
            vocab_size: 32_000,
            speculative_method: "none".to_string(),
            draft_tokens: 0,
            mtp_adaptive_verification: false,
            vision_capacity,
            sampling_defaults: DefaultSamplingParameters::default(),
            frontend_contract: None,
            core_parameters: Vec::new(),
            default_core_parameters: BTreeMap::new(),
            diffusion: None,
            is_diffusion_only: false,
        };

        let text_meta = superalloy_model_metadata_for_info(&make_info(VisionCapacity::text_only()));
        assert_eq!(text_meta["input_modalities"], json!(["text"]));
        assert_eq!(text_meta["max_model_len"], json!(8192));
        assert_eq!(text_meta["max_concurrency"], json!(4));
        assert_eq!(text_meta["prefill_chunk_size"], json!(512));

        let vision_meta = superalloy_model_metadata_for_info(&make_info(VisionCapacity {
            feature_slots: 64,
            features_per_request: 64,
            max_images: 4,
            patches_per_feature: 4,
            patch_capacities: vec![16, 64],
            patch_size: 16,
            image_token_id: 10,
            image_newline_token_id: 12,
            image_end_token_id: 13,
        }));
        assert_eq!(vision_meta["input_modalities"], json!(["text", "image"]));
        assert_eq!(vision_meta["max_model_len"], json!(8192));
        assert_eq!(vision_meta["max_concurrency"], json!(4));
        assert_eq!(vision_meta["prefill_chunk_size"], json!(512));

        assert_eq!(
            resolve_http_body_limit(&VisionCapacity::text_only()),
            DEFAULT_HTTP_BODY_BYTES
        );
        assert_eq!(
            resolve_http_body_limit(&VisionCapacity {
                feature_slots: 1024,
                features_per_request: 1024,
                max_images: 4,
                patches_per_feature: 4,
                patch_capacities: vec![4096],
                patch_size: 16,
                image_token_id: 10,
                image_newline_token_id: 12,
                image_end_token_id: 0,
            }),
            DEFAULT_HTTP_BODY_BYTES
        );
        assert_eq!(
            resolve_http_body_limit(&VisionCapacity {
                feature_slots: 16384,
                features_per_request: 16384,
                max_images: 64,
                patches_per_feature: 4,
                patch_capacities: vec![512, 1024, 2048, 4096],
                patch_size: 16,
                image_token_id: 10,
                image_newline_token_id: 12,
                image_end_token_id: 0,
            }),
            MAX_VISION_HTTP_BODY_BYTES
        );
    }

    #[test]
    fn server_transport_config_defaults_timeouts_to_none() {
        let cfg = ServerTransportConfig::default();
        assert_eq!(cfg.queue_timeout, None);
        assert_eq!(cfg.request_timeout, None);
    }

    #[test]
    fn request_id_validation_accepts_safe_tokens_and_rejects_unsafe_values() {
        assert!(valid_request_id("client-trace-42"));
        assert!(valid_request_id("abc_DEF.123:xyz"));
        assert!(!valid_request_id(""));
        assert!(!valid_request_id("has space"));
        assert!(!valid_request_id("bad/value"));
        assert!(!valid_request_id("nön-ascii"));
        assert!(!valid_request_id(&"a".repeat(MAX_REQUEST_ID_LEN + 1)));
        assert!(valid_request_id(&"a".repeat(MAX_REQUEST_ID_LEN)));
    }

    #[tokio::test]
    async fn request_id_middleware_mints_echoes_and_replaces_unsafe_ids() {
        async fn response_id(value: Option<String>) -> (StatusCode, String) {
            let app = Router::new()
                .route("/", get(|| async { "ok" }))
                .layer(middleware::from_fn(request_id_and_access_log_middleware));
            let mut builder = axum::http::Request::builder().uri("/");
            if let Some(v) = value {
                builder = builder.header("x-request-id", v);
            }
            let req = builder.body(axum::body::Body::empty()).unwrap();
            let resp = app.oneshot(req).await.unwrap();
            let status = resp.status();
            let id = resp
                .headers()
                .get("x-request-id")
                .expect("x-request-id response header")
                .to_str()
                .unwrap()
                .to_string();
            (status, id)
        }

        // Missing header: mint a fresh CSPRNG `req-...` ID.
        let (status, minted) = response_id(None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(minted.starts_with("req-"), "unexpected id: {minted}");
        let suffix = &minted["req-".len()..];
        assert_eq!(suffix.len(), 32);
        assert!(suffix.chars().all(|c| c.is_ascii_hexdigit()));
        let (_, minted_again) = response_id(None).await;
        assert_ne!(minted, minted_again);

        // Valid caller header is echoed verbatim.
        let (_, echoed) = response_id(Some("client-trace-42".to_string())).await;
        assert_eq!(echoed, "client-trace-42");

        // Unsafe headers (spaces, disallowed punctuation, or >128 chars) are replaced.
        for unsafe_id in [
            "bad value".to_string(),
            "bad\"quote".to_string(),
            "a".repeat(MAX_REQUEST_ID_LEN + 1),
        ] {
            let (_, replaced) = response_id(Some(unsafe_id.clone())).await;
            assert_ne!(replaced, unsafe_id);
            assert!(replaced.starts_with("req-"), "unexpected id: {replaced}");
            let suffix = &replaced["req-".len()..];
            assert_eq!(suffix.len(), 32);
            assert!(suffix.chars().all(|c| c.is_ascii_hexdigit()));
        }
    }

    #[derive(Debug, Clone)]
    struct CapturedTracingEvent {
        level: tracing::Level,
        target: String,
        fields: HashMap<String, String>,
    }

    #[derive(Default)]
    struct CapturedFields {
        fields: HashMap<String, String>,
    }

    impl tracing::field::Visit for CapturedFields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            self.fields
                .insert(field.name().to_string(), format!("{value:?}"));
        }

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            self.fields
                .insert(field.name().to_string(), value.to_string());
        }

        fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
            self.fields
                .insert(field.name().to_string(), value.to_string());
        }

        fn record_u128(&mut self, field: &tracing::field::Field, value: u128) {
            self.fields
                .insert(field.name().to_string(), value.to_string());
        }
    }

    struct CapturingTracingSubscriber {
        events: Arc<std::sync::Mutex<Vec<CapturedTracingEvent>>>,
    }

    impl tracing::Subscriber for CapturingTracingSubscriber {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let metadata = event.metadata();
            let mut recorder = CapturedFields::default();
            event.record(&mut recorder);
            self.events
                .lock()
                .expect("capture mutex")
                .push(CapturedTracingEvent {
                    level: *metadata.level(),
                    target: metadata.target().to_string(),
                    fields: recorder.fields,
                });
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    #[test]
    fn http_access_log_and_stream_log_emit_real_tracing_events() {
        let events: Arc<std::sync::Mutex<Vec<CapturedTracingEvent>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let subscriber = CapturingTracingSubscriber {
            events: Arc::clone(&events),
        };

        tracing::subscriber::with_default(subscriber, || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("tokio runtime");
            rt.block_on(async {
                let app = Router::new()
                    .route("/ok", get(|| async { "ok" }))
                    .route("/bad", get(|| async { StatusCode::BAD_REQUEST }))
                    .route("/boom", get(|| async { StatusCode::INTERNAL_SERVER_ERROR }))
                    .layer(middleware::from_fn(request_id_and_access_log_middleware));

                for (path, expected_status, expected_id) in [
                    ("/ok", StatusCode::OK, "client-trace-ok"),
                    ("/bad", StatusCode::BAD_REQUEST, "client-trace-bad"),
                    (
                        "/boom",
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "client-trace-boom",
                    ),
                ] {
                    let req = axum::http::Request::builder()
                        .uri(path)
                        .header("x-request-id", expected_id)
                        .body(axum::body::Body::empty())
                        .unwrap();
                    let resp = app.clone().oneshot(req).await.unwrap();
                    assert_eq!(resp.status(), expected_status);
                    assert_eq!(
                        resp.headers()
                            .get("x-request-id")
                            .unwrap()
                            .to_str()
                            .unwrap(),
                        expected_id
                    );
                }

                // Completed stream -> info.
                let mut completed = StreamLogGuard::new(
                    "stream-completed".to_string(),
                    "POST",
                    "/v1/chat/completions",
                    Instant::now(),
                );
                completed.set_outcome("completed");
                drop(completed);

                // Dropped without terminal event -> client_disconnect warn.
                let disconnected = StreamLogGuard::new(
                    "stream-disconnect".to_string(),
                    "POST",
                    "/v1/completions",
                    Instant::now(),
                );
                drop(disconnected);

                // Timeout and error outcomes -> warn.
                let mut timed_out = StreamLogGuard::new(
                    "stream-timeout".to_string(),
                    "POST",
                    "/v1/messages",
                    Instant::now(),
                );
                timed_out.set_outcome("timeout");
                drop(timed_out);

                let mut errored = StreamLogGuard::new(
                    "stream-error".to_string(),
                    "POST",
                    "/v1/responses",
                    Instant::now(),
                );
                errored.set_outcome("error");
                drop(errored);
            });
        });

        let captured = events.lock().expect("capture mutex");
        let http_events: Vec<&CapturedTracingEvent> = captured
            .iter()
            .filter(|event| event.target == "superalloy::http")
            .collect();
        assert_eq!(http_events.len(), 7, "captured: {http_events:?}");

        let assert_access = |event: &CapturedTracingEvent,
                             level: tracing::Level,
                             request_id: &str,
                             path: &str,
                             status: &str| {
            assert_eq!(event.level, level);
            assert_eq!(event.fields.get("message").map(String::as_str), Some("http_request"));
            assert_eq!(
                event.fields.get("request_id").map(String::as_str),
                Some(request_id)
            );
            assert_eq!(event.fields.get("method").map(String::as_str), Some("GET"));
            assert_eq!(event.fields.get("path").map(String::as_str), Some(path));
            assert_eq!(event.fields.get("status").map(String::as_str), Some(status));
            assert!(event.fields.contains_key("latency_ms"));
        };

        assert_access(
            http_events[0],
            tracing::Level::INFO,
            "client-trace-ok",
            "/ok",
            "200",
        );
        assert_access(
            http_events[1],
            tracing::Level::WARN,
            "client-trace-bad",
            "/bad",
            "400",
        );
        assert_access(
            http_events[2],
            tracing::Level::ERROR,
            "client-trace-boom",
            "/boom",
            "500",
        );

        let assert_stream = |event: &CapturedTracingEvent,
                             level: tracing::Level,
                             request_id: &str,
                             method: &str,
                             path: &str,
                             outcome: &str| {
            assert_eq!(event.level, level);
            assert_eq!(
                event.fields.get("message").map(String::as_str),
                Some("http_stream_end")
            );
            assert_eq!(
                event.fields.get("request_id").map(String::as_str),
                Some(request_id)
            );
            assert_eq!(event.fields.get("method").map(String::as_str), Some(method));
            assert_eq!(event.fields.get("path").map(String::as_str), Some(path));
            assert_eq!(
                event.fields.get("outcome").map(String::as_str),
                Some(outcome)
            );
            assert!(event.fields.contains_key("latency_ms"));
        };

        assert_stream(
            http_events[3],
            tracing::Level::INFO,
            "stream-completed",
            "POST",
            "/v1/chat/completions",
            "completed",
        );
        assert_stream(
            http_events[4],
            tracing::Level::WARN,
            "stream-disconnect",
            "POST",
            "/v1/completions",
            "client_disconnect",
        );
        assert_stream(
            http_events[5],
            tracing::Level::WARN,
            "stream-timeout",
            "POST",
            "/v1/messages",
            "timeout",
        );
        assert_stream(
            http_events[6],
            tracing::Level::WARN,
            "stream-error",
            "POST",
            "/v1/responses",
            "error",
        );
    }

    #[test]
    fn request_deadlines_has_any_timeout_tracks_configured_deadlines() {
        let started = Instant::now();
        assert!(!RequestDeadlines::new(started, &ServerTransportConfig::default()).has_any_timeout());
        assert!(
            RequestDeadlines::new(
                started,
                &ServerTransportConfig {
                    queue_timeout: Some(Duration::from_millis(10)),
                    ..Default::default()
                },
            )
            .has_any_timeout()
        );
        assert!(
            RequestDeadlines::new(
                started,
                &ServerTransportConfig {
                    request_timeout: Some(Duration::from_millis(10)),
                    ..Default::default()
                },
            )
            .has_any_timeout()
        );
        assert!(
            RequestDeadlines::new(
                started,
                &ServerTransportConfig {
                    queue_timeout: Some(Duration::from_millis(10)),
                    request_timeout: Some(Duration::from_millis(20)),
                    ..Default::default()
                },
            )
            .has_any_timeout()
        );
    }

    #[test]
    fn request_deadlines_select_earliest_active_timeout() {
        let started = Instant::now();
        let none = RequestDeadlines::new(started, &ServerTransportConfig::default());
        assert_eq!(none.active_deadline(), None);

        let mut queue_only = RequestDeadlines::new(
            started,
            &ServerTransportConfig {
                queue_timeout: Some(Duration::from_millis(10)),
                ..Default::default()
            },
        );
        assert_eq!(
            queue_only.active_deadline(),
            Some((started + Duration::from_millis(10), TimeoutKind::Queue))
        );
        queue_only.note_event(&StreamEvent::Delta {
            content: "tok".to_string(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            token_ids: Vec::new(),
            token_timestamps_ms: Vec::new(),
        });
        assert_eq!(queue_only.active_deadline(), None);

        let both = RequestDeadlines::new(
            started,
            &ServerTransportConfig {
                queue_timeout: Some(Duration::from_millis(10)),
                request_timeout: Some(Duration::from_millis(50)),
                ..Default::default()
            },
        );
        assert_eq!(
            both.active_deadline(),
            Some((started + Duration::from_millis(10), TimeoutKind::Queue))
        );

        let mut request_first = RequestDeadlines::new(
            started,
            &ServerTransportConfig {
                queue_timeout: Some(Duration::from_millis(50)),
                request_timeout: Some(Duration::from_millis(10)),
                ..Default::default()
            },
        );
        assert_eq!(
            request_first.active_deadline(),
            Some((started + Duration::from_millis(10), TimeoutKind::Request))
        );
        request_first.note_event(&StreamEvent::Delta {
            content: "tok".to_string(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            token_ids: Vec::new(),
            token_timestamps_ms: Vec::new(),
        });
        assert_eq!(
            request_first.active_deadline(),
            Some((started + Duration::from_millis(10), TimeoutKind::Request))
        );
    }

    #[tokio::test]
    async fn stream_recv_enforces_queue_and_request_timeouts() {
        // Queue timeout before first token.
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<StreamEvent>();
        let mut deadlines = RequestDeadlines::new(
            Instant::now(),
            &ServerTransportConfig {
                queue_timeout: Some(Duration::from_millis(20)),
                ..Default::default()
            },
        );
        let outcome = recv_stream_event(&mut rx, &mut deadlines).await;
        assert!(matches!(outcome, StreamRecv::Timeout(TimeoutKind::Queue)));
        // Keep sender alive until after the timeout assertion.
        drop(tx);

        // First token clears queue_timeout but request_timeout still applies.
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<StreamEvent>();
        let mut deadlines = RequestDeadlines::new(
            Instant::now(),
            &ServerTransportConfig {
                queue_timeout: Some(Duration::from_millis(25)),
                request_timeout: Some(Duration::from_millis(40)),
                ..Default::default()
            },
        );
        tx.send(StreamEvent::Delta {
            content: "hi".to_string(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            token_ids: Vec::new(),
            token_timestamps_ms: Vec::new(),
        })
        .unwrap();
        assert!(matches!(
            await_first_stream_event(&mut rx, &mut deadlines).await,
            Ok(Some(StreamEvent::Delta { .. }))
        ));
        let outcome = recv_stream_event(&mut rx, &mut deadlines).await;
        assert!(matches!(outcome, StreamRecv::Timeout(TimeoutKind::Request)));
        drop(tx);
    }

    #[tokio::test]
    async fn timeout_responses_are_openai_style_504_errors() {
        for (kind, code) in [
            (TimeoutKind::Queue, "queue_timeout"),
            (TimeoutKind::Request, "request_timeout"),
        ] {
            let resp = timeout_error_response(kind);
            assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
            let body = http_body_util::BodyExt::collect(resp.into_body())
                .await
                .unwrap()
                .to_bytes();
            let value: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(value["error"]["type"], json!("timeout_error"));
            assert_eq!(value["error"]["code"], json!(code));
        }
    }

    #[tokio::test]
    async fn anthropic_timeout_sse_error_event_is_anthropic_shaped() {
        for kind in [TimeoutKind::Queue, TimeoutKind::Request] {
            let resp = Sse::new(futures_util::stream::iter(vec![Ok::<_, Infallible>(
                anthropic_timeout_sse_error_event(kind),
            )]))
            .into_response();
            let body = http_body_util::BodyExt::collect(resp.into_body())
                .await
                .unwrap()
                .to_bytes();
            let text = String::from_utf8(body.to_vec()).unwrap();
            assert!(text.contains("event: error"), "unexpected SSE body: {text}");
            let data = text
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .expect("SSE data line present");
            let value: Value = serde_json::from_str(data).expect("valid JSON error payload");
            assert_eq!(value["type"], json!("error"));
            assert_eq!(value["error"]["type"], json!("timeout_error"));
            let message = value["error"]["message"].as_str().unwrap_or_default();
            assert!(!message.is_empty(), "error message must be non-empty");
        }
    }

    fn test_diffusion_model_info(supports_edits: bool) -> crate::runtime::ModelInfo {
        use superalloy_ingot::proto::{
            AudioPcmFormat, CoreParameterSpec, DefaultSamplingParameters, IterationBounds,
            MediaBucketSpec, MediaPixelFormat, VisionCapacity,
        };
        crate::runtime::ModelInfo {
            model_id: "org/test-diff-image".to_string(),
            served_model_name: None,
            identity: "test-diff-image-v1".to_string(),
            deployment_id: "apple10-tp1".to_string(),
            max_active: 2,
            max_sequence_tokens: 512,
            effective_max_context: 512,
            total_kv_pages: 0,
            kv_cache_limit: crate::limits::KvCacheLimit::Memory,
            memory_limit: None,
            prefill_chunk_size: 512,
            page_tokens: 0,
            vocab_size: 32_000,
            speculative_method: "none".to_string(),
            draft_tokens: 0,
            mtp_adaptive_verification: false,
            vision_capacity: VisionCapacity::text_only(),
            sampling_defaults: DefaultSamplingParameters::default(),
            frontend_contract: None,
            core_parameters: vec![CoreParameterSpec {
                name: "guidance_scale".to_string(),
                default_value: 3.5,
                min_value: 1.0,
                max_value: 10.0,
                affects_prefix_cache: false,
                parameter_index: 0,
            }],
            default_core_parameters: BTreeMap::new(),
            diffusion: Some(DiffusionContract {
                modality: MediaModality::Image as i32,
                iterations: Some(IterationBounds {
                    min_steps: 1,
                    default_steps: 8,
                    max_steps: 24,
                }),
                pixel_format: MediaPixelFormat::Rgb8 as i32,
                audio_format: AudioPcmFormat::Unspecified as i32,
                default_bucket_index: 0,
                buckets: vec![
                    MediaBucketSpec {
                        bucket_index: 0,
                        label: "512x512".to_string(),
                        width: 512,
                        height: 512,
                        frames: 1,
                        fps_numerator: 0,
                        fps_denominator: 0,
                        audio_sample_rate_hz: 0,
                        audio_channels: 0,
                        audio_samples: 0,
                        visual_output_bytes: 512 * 512 * 3,
                        audio_output_bytes: 0,
                        required_state_row_bytes: 4096,
                    },
                    MediaBucketSpec {
                        bucket_index: 1,
                        label: "1024x1024".to_string(),
                        width: 1024,
                        height: 1024,
                        frames: 1,
                        fps_numerator: 0,
                        fps_denominator: 0,
                        audio_sample_rate_hz: 0,
                        audio_channels: 0,
                        audio_samples: 0,
                        visual_output_bytes: 1024 * 1024 * 3,
                        audio_output_bytes: 0,
                        required_state_row_bytes: 4096,
                    },
                ],
                max_batch_outputs: 2,
                supports_edits,
                supports_mask: false,
                supports_negative_prompt: false,
                max_reference_media: if supports_edits { 2 } else { 0 },
                max_reference_media_bytes: if supports_edits { 128 * 1024 * 1024 } else { 0 },
                requires_text_encoder: true,
                supported_output_formats: vec![
                    "png".to_string(),
                    "jpeg".to_string(),
                    "webp".to_string(),
                ],
                default_output_format: "png".to_string(),
            }),
            is_diffusion_only: true,
        }
    }

    #[test]
    fn diffusion_models_metadata_and_body_limit_report_capabilities() {
        let info = test_diffusion_model_info(true);
        let meta = superalloy_model_metadata_for_info(&info);
        assert_eq!(meta["image_generation"], json!(true));
        assert_eq!(meta["image_editing"], json!(true));
        assert_eq!(meta["resolutions"], json!(["512x512", "1024x1024"]));
        assert_eq!(
            meta["iteration_bounds"],
            json!({"min_steps": 1, "default_steps": 8, "max_steps": 24})
        );
        assert_eq!(meta["default_output_format"], json!("png"));

        let limit =
            resolve_http_body_limit_for_core(&info.vision_capacity, info.diffusion.as_ref());
        assert!(
            limit > DEFAULT_HTTP_BODY_BYTES && limit <= MAX_DIFFUSION_HTTP_BODY_BYTES,
            "diffusion max_reference_media_bytes must raise body limit cleanly (got {limit})"
        );
    }

    #[test]
    fn diffusion_image_validation_rejects_unsupported_openai_features_with_400() {
        let info = test_diffusion_model_info(false);
        let base_req = || ParsedImageRequest {
            prompt: "a red apple on a table".to_string(),
            model: None,
            n: 1,
            size: Some("1024x1024".to_string()),
            response_format: Some("b64_json".to_string()),
            output_format: Some("webp".to_string()),
            steps: Some(8),
            seed: Some(42),
            guidance_scale: Some(4.0),
            negative_prompt: None,
            stream: false,
            core_parameters: None,
            reference_images: Vec::new(),
            has_non_empty_mask: false,
            quality: None,
            style: None,
            background: None,
            moderation: None,
            partial_images: None,
            input_fidelity: None,
        };

        let ok = validate_and_resolve_image_request(&info, &base_req(), false)
            .expect("valid image generation request must pass");
        assert_eq!(ok.bucket_index, 1);
        assert_eq!(ok.steps, 8);
        assert_eq!(ok.output_format, "webp");

        // Every unsupported OpenAI field must fail closed with UnsupportedFeature (HTTP 400).
        let cases: Vec<(&str, Box<dyn Fn(&mut ParsedImageRequest)>)> = vec![
            ("quality", Box::new(|r| r.quality = Some(json!("hd")))),
            ("style", Box::new(|r| r.style = Some(json!("vivid")))),
            ("background", Box::new(|r| r.background = Some(json!("transparent")))),
            ("moderation", Box::new(|r| r.moderation = Some(json!("low")))),
            ("partial_images", Box::new(|r| r.partial_images = Some(json!(2)))),
            ("input_fidelity", Box::new(|r| r.input_fidelity = Some(json!("high")))),
            ("mask", Box::new(|r| r.has_non_empty_mask = true)),
            ("negative_prompt", Box::new(|r| r.negative_prompt = Some("blurry".to_string()))),
            ("response_format url", Box::new(|r| r.response_format = Some("url".to_string()))),
            ("output_format gif", Box::new(|r| r.output_format = Some("gif".to_string()))),
            ("steps > max", Box::new(|r| r.steps = Some(99))),
            ("n > max_batch_outputs", Box::new(|r| r.n = 4)),
        ];
        for (label, mutate) in cases {
            let mut r = base_req();
            mutate(&mut r);
            let err = validate_and_resolve_image_request(&info, &r, false)
                .expect_err(&format!("{label} must be rejected"));
            assert!(
                matches!(err, ImageValidationError::UnsupportedFeature(_)),
                "expected UnsupportedFeature for {label}, got {err:?}"
            );
            let resp = err.into_response();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        }

        // Edits on non-edit core rejected with UnsupportedFeature.
        let edit_err = validate_and_resolve_image_request(&info, &base_req(), true)
            .expect_err("edits on non-edit core must fail");
        assert!(matches!(edit_err, ImageValidationError::UnsupportedFeature(_)));

        // guidance_scale on core without declared "guidance_scale" CoreParameterSpec rejected.
        let mut cfg_free_info = test_diffusion_model_info(false);
        cfg_free_info.core_parameters.clear();
        let gs_err = validate_and_resolve_image_request(&cfg_free_info, &base_req(), false)
            .expect_err("guidance_scale on CFG-free core must fail");
        assert!(matches!(gs_err, ImageValidationError::UnsupportedFeature(_)));
    }

    #[test]
    fn diffusion_edit_parses_multipart_and_json_payloads() {
        let img1 = vec![0x89, b'P', b'N', b'G', 1, 2, 3, 4];
        let img2 = vec![0xFF, 0xD8, 0xFF, 0xE0, 5, 6, 7, 8];

        // 1. RFC 7578 multipart/form-data with `image` and `image[]` plus form parameters.
        let boundary = "----SuperalloyBoundary7MA4YWxkTrZu0gW";
        let ct = format!("multipart/form-data; boundary=\"{boundary}\"");
        let mut mp = Vec::new();
        mp.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        mp.extend_from_slice(
            b"Content-Disposition: form-data; name=\"prompt\"\r\n\r\nMake it sunset\r\n",
        );
        mp.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        mp.extend_from_slice(b"Content-Disposition: form-data; name=\"steps\"\r\n\r\n12\r\n");
        mp.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        mp.extend_from_slice(b"Content-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n");
        mp.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        mp.extend_from_slice(
            b"Content-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n",
        );
        mp.extend_from_slice(&img1);
        mp.extend_from_slice(b"\r\n");
        mp.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        mp.extend_from_slice(
            b"Content-Disposition: form-data; name=\"image[]\"; filename=\"b.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n",
        );
        mp.extend_from_slice(&img2);
        mp.extend_from_slice(b"\r\n");
        mp.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());

        let parsed_mp = parse_edit_request_from_multipart(&ct, &mp, 1024 * 1024)
            .expect("multipart edit parse");
        assert_eq!(parsed_mp.prompt, "Make it sunset");
        assert_eq!(parsed_mp.steps, Some(12));
        assert!(parsed_mp.stream);
        assert_eq!(parsed_mp.reference_images, vec![img1.clone(), img2.clone()]);
        assert!(!parsed_mp.has_non_empty_mask);

        // 2. application/json with raw base64 and data URI.
        let json_body = serde_json::to_vec(&json!({
            "prompt": "Swap background",
            "image": [
                base64_encode(&img1),
                format!("data:image/jpeg;base64,{}", base64_encode(&img2)),
            ],
            "output_format": "jpeg",
            "num_inference_steps": 10,
        }))
        .unwrap();
        let parsed_json = parse_edit_request_from_json(&json_body, 1024 * 1024)
            .expect("JSON edit parse");
        assert_eq!(parsed_json.prompt, "Swap background");
        assert_eq!(parsed_json.steps, Some(10));
        assert_eq!(parsed_json.output_format.as_deref(), Some("jpeg"));
        assert_eq!(parsed_json.reference_images, vec![img1, img2]);
    }

    fn test_audio_video_model_info() -> crate::runtime::ModelInfo {
        use superalloy_ingot::proto::{
            AudioPcmFormat, CoreParameterSpec, DefaultSamplingParameters, IterationBounds,
            MediaBucketSpec, MediaPixelFormat, VisionCapacity,
        };
        crate::runtime::ModelInfo {
            model_id: "org/test-diff-av".to_string(),
            served_model_name: None,
            identity: "test-diff-av-v1".to_string(),
            deployment_id: "apple10-tp1".to_string(),
            max_active: 1,
            max_sequence_tokens: 512,
            effective_max_context: 512,
            total_kv_pages: 0,
            kv_cache_limit: crate::limits::KvCacheLimit::Memory,
            memory_limit: None,
            prefill_chunk_size: 512,
            page_tokens: 0,
            vocab_size: 32_000,
            speculative_method: "none".to_string(),
            draft_tokens: 0,
            mtp_adaptive_verification: false,
            vision_capacity: VisionCapacity::text_only(),
            sampling_defaults: DefaultSamplingParameters::default(),
            frontend_contract: None,
            core_parameters: vec![CoreParameterSpec {
                name: "guidance_scale".to_string(),
                default_value: 5.0,
                min_value: 1.0,
                max_value: 15.0,
                affects_prefix_cache: false,
                parameter_index: 0,
            }],
            default_core_parameters: BTreeMap::new(),
            diffusion: Some(DiffusionContract {
                modality: MediaModality::AudioVideo as i32,
                iterations: Some(IterationBounds {
                    min_steps: 1,
                    default_steps: 8,
                    max_steps: 50,
                }),
                pixel_format: MediaPixelFormat::Rgb8 as i32,
                audio_format: AudioPcmFormat::PcmF32le as i32,
                default_bucket_index: 0,
                buckets: vec![
                    MediaBucketSpec {
                        bucket_index: 0,
                        label: "768x432x24f@24fps".to_string(),
                        width: 768,
                        height: 432,
                        frames: 24,
                        fps_numerator: 24,
                        fps_denominator: 1,
                        audio_sample_rate_hz: 44_100,
                        audio_channels: 2,
                        audio_samples: 44_100,
                        visual_output_bytes: 768 * 432 * 24 * 3,
                        audio_output_bytes: 44_100 * 2 * 4,
                        required_state_row_bytes: 4096,
                    },
                    MediaBucketSpec {
                        bucket_index: 1,
                        label: "1280x720x120f@24fps".to_string(),
                        width: 1280,
                        height: 720,
                        frames: 120,
                        fps_numerator: 24,
                        fps_denominator: 1,
                        audio_sample_rate_hz: 44_100,
                        audio_channels: 2,
                        audio_samples: 44_100 * 5,
                        visual_output_bytes: 1280 * 720 * 120 * 3,
                        audio_output_bytes: 44_100 * 5 * 2 * 4,
                        required_state_row_bytes: 4096,
                    },
                ],
                max_batch_outputs: 1,
                supports_edits: false,
                supports_mask: false,
                supports_negative_prompt: true,
                max_reference_media: 0,
                max_reference_media_bytes: 0,
                requires_text_encoder: true,
                supported_output_formats: vec!["mp4".to_string()],
                default_output_format: "mp4".to_string(),
            }),
            is_diffusion_only: true,
        }
    }

    #[test]
    fn video_generations_request_parsing_contract_gating_bucket_selection_and_media_io_gate() {
        let av_info = test_audio_video_model_info();
        let meta = superalloy_model_metadata_for_info(&av_info);
        assert_eq!(meta["image_generation"], json!(false));
        assert_eq!(meta["video_generation"], json!(true));
        assert_eq!(meta["audio_video_generation"], json!(true));
        assert_eq!(meta["default_output_format"], json!("mp4"));

        // 1. JSON request parsing with aliases (`num_inference_steps`, `seconds`, `response_format`).
        let body: VideoGenerationRequestBody = serde_json::from_value(json!({
            "prompt": "ocean waves crashing at sunrise with stereo surf audio",
            "size": "1280x720",
            "seconds": 5.0,
            "fps": 24.0,
            "num_inference_steps": 16,
            "seed": 12345,
            "guidance_scale": 6.5,
            "negative_prompt": "blurry",
            "output_format": "mp4",
            "response_format": "b64_json",
        }))
        .expect("parse VideoGenerationRequestBody");
        let parsed = ParsedVideoRequest::from(body);
        assert_eq!(parsed.n, 1);
        assert_eq!(parsed.steps, Some(16));
        assert_eq!(parsed.seconds, Some(5.0));

        // 2. Contract gating rejects non-diffusion cores and image-only diffusion cores cleanly.
        let image_info = test_diffusion_model_info(false);
        let img_err = validate_and_resolve_video_request_with_media_io(&image_info, &parsed, true)
            .expect_err("image-only core must be rejected by /v1/videos/generations");
        assert!(matches!(img_err, VideoValidationError::UnsupportedFeature(_)));
        assert_eq!(img_err.into_response().status(), StatusCode::BAD_REQUEST);

        let mut llm_info = test_diffusion_model_info(false);
        llm_info.diffusion = None;
        let llm_err = validate_and_resolve_video_request_with_media_io(&llm_info, &parsed, true)
            .expect_err("non-diffusion core must be rejected by /v1/videos/generations");
        assert!(matches!(llm_err, VideoValidationError::UnsupportedFeature(_)));
        assert_eq!(llm_err.into_response().status(), StatusCode::BAD_REQUEST);

        // 3. Bucket selection picks bucket 1 (1280x720x120f@24fps) when enabled.
        let plan = validate_and_resolve_video_request_with_media_io(&av_info, &parsed, true)
            .expect("valid AudioVideo request must resolve");
        assert_eq!(plan.bucket_index, 1);
        assert_eq!((plan.width, plan.height, plan.frames), (1280, 720, 120));
        assert!((plan.fps - 24.0).abs() < 1e-6);
        assert!(plan.has_audio);
        assert_eq!(plan.steps, 16);
        assert_eq!(plan.output_format, "mp4");
        assert_eq!(plan.response_format, VideoResponseFormat::B64Json);

        // 4. Without `media-io`, valid AudioVideo requests fail closed with HTTP 501 Not Implemented.
        let disabled_err =
            validate_and_resolve_video_request_with_media_io(&av_info, &parsed, false)
                .expect_err("disabled media-io must fail closed");
        assert!(matches!(
            disabled_err,
            VideoValidationError::NotImplemented(ref m) if m.contains("media-io")
        ));
        assert_eq!(
            disabled_err.into_response().status(),
            StatusCode::NOT_IMPLEMENTED
        );

        // 5. Compile-time gate matches cfg!(feature = "media-io").
        let compile_res = validate_and_resolve_video_request(&av_info, &parsed);
        #[cfg(feature = "media-io")]
        assert!(compile_res.is_ok());
        #[cfg(not(feature = "media-io"))]
        assert!(matches!(
            compile_res,
            Err(VideoValidationError::NotImplemented(_))
        ));

        // 6. Invalid / unsupported video request fields fail closed.
        let mut bad_rf = parsed.clone();
        bad_rf.response_format = Some("url".to_string());
        assert!(matches!(
            validate_and_resolve_video_request_with_media_io(&av_info, &bad_rf, true),
            Err(VideoValidationError::UnsupportedFeature(_))
        ));

        let mut bad_mp4_stream = parsed.clone();
        bad_mp4_stream.response_format = Some("mp4".to_string());
        bad_mp4_stream.stream = true;
        assert!(matches!(
            validate_and_resolve_video_request_with_media_io(&av_info, &bad_mp4_stream, true),
            Err(VideoValidationError::UnsupportedFeature(_))
        ));

        let mut bad_steps = parsed.clone();
        bad_steps.steps = Some(999);
        assert!(matches!(
            validate_and_resolve_video_request_with_media_io(&av_info, &bad_steps, true),
            Err(VideoValidationError::UnsupportedFeature(_))
        ));
    }

    #[tokio::test]
    async fn video_generations_mp4_mux_and_response_encoding_roundtrip() {
        use superalloy_ingot::proto::{AudioPcmFormat, MediaPixelFormat};

        let av_info = test_audio_video_model_info();
        let req_b64 = ParsedVideoRequest::from(VideoGenerationRequestBody {
            prompt: "a glowing crystal spinning".to_string(),
            response_format: Some("b64_json".to_string()),
            seed: Some(77),
            ..Default::default()
        });
        let plan_b64 = validate_and_resolve_video_request_with_media_io(&av_info, &req_b64, true)
            .expect("resolve b64 plan");

        let req_bin = ParsedVideoRequest::from(VideoGenerationRequestBody {
            prompt: "a glowing crystal spinning".to_string(),
            response_format: Some("mp4".to_string()),
            seed: Some(77),
            ..Default::default()
        });
        let plan_bin = validate_and_resolve_video_request_with_media_io(&av_info, &req_bin, true)
            .expect("resolve binary plan");

        // Exercise actual MP4 muxing path (produces real ISO BMFF under `media-io`, 501 without).
        let w = 32u32;
        let h = 32u32;
        let frames = 4u32;
        let rgb = vec![0x42u8; (w * h * frames * 3) as usize];
        let mux_res = crate::runtime::encode_video_mp4(
            MediaPixelFormat::Rgb8,
            &rgb,
            w,
            h,
            frames,
            24,
            1,
            AudioPcmFormat::Unspecified,
            None,
            0,
            0,
            "mp4",
        );

        #[cfg(not(feature = "media-io"))]
        {
            let err = mux_res.expect_err("default build without media-io must return NotImplemented");
            let resp = error_response(err);
            assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
            let body = http_body_util::BodyExt::collect(resp.into_body())
                .await
                .unwrap()
                .to_bytes();
            let val: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(val["error"]["type"], json!("not_implemented"));
            let sample_mp4 = b"\x00\x00\x00\x18ftypmp42synthetic".to_vec();
            let json_resp = build_video_generation_response(
                &plan_b64,
                vec![sample_mp4.clone()],
                "video/mp4",
                w,
                h,
                frames,
                24.0,
                true,
                8,
                10,
                20,
                5,
            );
            assert_eq!(json_resp.status(), StatusCode::OK);
            let jbytes = http_body_util::BodyExt::collect(json_resp.into_body())
                .await
                .unwrap()
                .to_bytes();
            let jval: Value = serde_json::from_slice(&jbytes).unwrap();
            assert_eq!(jval["mime_type"], json!("video/mp4"));
            assert_eq!(jval["frames"], json!(frames));
            assert_eq!(jval["has_audio"], json!(true));
            assert_eq!(jval["data"][0]["b64_json"], json!(base64_encode(&sample_mp4)));

            let bin_resp = build_video_generation_response(
                &plan_bin,
                vec![sample_mp4.clone()],
                "video/mp4",
                w,
                h,
                frames,
                24.0,
                true,
                8,
                10,
                20,
                5,
            );
            assert_eq!(bin_resp.status(), StatusCode::OK);
            assert_eq!(
                bin_resp.headers().get(header::CONTENT_TYPE).unwrap(),
                "video/mp4"
            );
            let bbytes = http_body_util::BodyExt::collect(bin_resp.into_body())
                .await
                .unwrap()
                .to_bytes();
            assert_eq!(bbytes.as_ref(), sample_mp4.as_slice());
        }

        #[cfg(feature = "media-io")]
        {
            let (mp4_bytes, mime) = mux_res.expect("media-io build must mux valid H.264 MP4");
            assert_eq!(mime, "video/mp4");
            assert_eq!(&mp4_bytes[4..8], b"ftyp");

            let json_resp = build_video_generation_response(
                &plan_b64,
                vec![mp4_bytes.clone()],
                mime,
                w,
                h,
                frames,
                24.0,
                false,
                8,
                10,
                20,
                5,
            );
            assert_eq!(json_resp.status(), StatusCode::OK);
            let jbytes = http_body_util::BodyExt::collect(json_resp.into_body())
                .await
                .unwrap()
                .to_bytes();
            let jval: Value = serde_json::from_slice(&jbytes).unwrap();
            assert_eq!(jval["mime_type"], json!("video/mp4"));
            assert_eq!(jval["output_format"], json!("mp4"));
            assert_eq!(jval["frames"], json!(frames));
            assert_eq!(jval["data"][0]["b64_json"], json!(base64_encode(&mp4_bytes)));

            let bin_resp = build_video_generation_response(
                &plan_bin,
                vec![mp4_bytes.clone()],
                mime,
                w,
                h,
                frames,
                24.0,
                false,
                8,
                10,
                20,
                5,
            );
            assert_eq!(bin_resp.status(), StatusCode::OK);
            assert_eq!(
                bin_resp.headers().get(header::CONTENT_TYPE).unwrap(),
                "video/mp4"
            );
            let bbytes = http_body_util::BodyExt::collect(bin_resp.into_body())
                .await
                .unwrap()
                .to_bytes();
            assert_eq!(bbytes.as_ref(), mp4_bytes.as_slice());
        }
    }

    #[tokio::test]
    async fn videos_generations_router_enforces_modality_gating_validation_and_media_io_501() {
        let post_videos = |info: crate::runtime::ModelInfo, payload: Value| async move {
            let app = build_router(EngineHandle::for_http_test(info));
            let req = Request::builder()
                .method("POST")
                .uri("/v1/videos/generations")
                .header(header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(payload.to_string()))
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            let status = resp.status();
            let bytes = http_body_util::BodyExt::collect(resp.into_body())
                .await
                .unwrap()
                .to_bytes();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            (status, body)
        };

        let valid_payload = json!({
            "prompt": "a train crossing a misty mountain bridge",
            "size": "768x432",
            "steps": 8,
            "output_format": "mp4",
            "response_format": "b64_json",
        });

        // 1. Modality gating: non-diffusion, Image-only, and Audio-only cores all fail closed with HTTP 400.
        let mut non_diff = test_diffusion_model_info(false);
        non_diff.diffusion = None;
        let (st, body) = post_videos(non_diff, valid_payload.clone()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], json!("unsupported_feature"));

        let (st, body) = post_videos(test_diffusion_model_info(false), valid_payload.clone()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], json!("unsupported_feature"));

        let mut audio_only = test_audio_video_model_info();
        audio_only.diffusion.as_mut().unwrap().modality = MediaModality::Audio as i32;
        let (st, body) = post_videos(audio_only, valid_payload.clone()).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], json!("unsupported_feature"));

        // 2. response_format / n / stream validation rejections on AudioVideo core (HTTP 400).
        let mut batch2_av = test_audio_video_model_info();
        batch2_av.diffusion.as_mut().unwrap().max_batch_outputs = 2;

        for bad_payload in [
            json!({ "prompt": "waves", "response_format": "url" }),
            json!({ "prompt": "waves", "response_format": "mp4", "stream": true }),
            json!({ "prompt": "waves", "response_format": "mp4", "n": 2 }),
            json!({ "prompt": "waves", "stream": true, "n": 2 }),
            json!({ "prompt": "waves", "n": 3 }),
            json!({ "prompt": "waves", "n": 0 }),
        ] {
            let (st, body) = post_videos(batch2_av.clone(), bad_payload).await;
            assert_eq!(st, StatusCode::BAD_REQUEST);
            assert_eq!(body["error"]["type"], json!("unsupported_feature"));
        }

        // 3. Without `--features media-io`, a valid AudioVideo request fails closed at the router
        //    with HTTP 501 Not Implemented before touching the worker channel.
        #[cfg(not(feature = "media-io"))]
        {
            let (st, body) = post_videos(test_audio_video_model_info(), valid_payload).await;
            assert_eq!(st, StatusCode::NOT_IMPLEMENTED);
            assert_eq!(body["error"]["type"], json!("not_implemented"));
            assert_eq!(body["error"]["code"], json!("not_implemented"));
            assert!(
                body["error"]["message"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("media-io")
            );
        }
    }

    #[test]
    fn anthropic_tool_use_and_tool_result_preserve_ids_args_names_errors_and_order() {
        let messages = vec![
            AnthropicMessage {
                role: "user".to_string(),
                content: json!("Compare a.txt and b.txt."),
            },
            AnthropicMessage {
                role: "assistant".to_string(),
                content: json!([
                    {"type": "thinking", "thinking": "Need both files."},
                    {"type": "text", "text": "Reading both files."},
                    {"type": "tool_use", "id": "toolu_a", "name": "read_file", "input": {"path": "a.txt"}},
                    {"type": "tool_use", "id": "toolu_b", "name": "read_file", "input": "{\"path\":\"b.txt\"}"}
                ]),
            },
            AnthropicMessage {
                role: "user".to_string(),
                content: json!([
                    {"type": "tool_result", "tool_use_id": "toolu_b", "is_error": true, "content": [{"type": "text", "text": "ENOENT"}]},
                    {"type": "tool_result", "tool_use_id": "toolu_a", "content": "alpha"},
                    {"type": "text", "text": "Summarize what happened."}
                ]),
            },
        ];

        let (_sys, chat, _tools) = prepare_anthropic_input(None, &messages, None).unwrap();
        assert_eq!(chat.len(), 5);

        assert_eq!(chat[0].role, "user");
        assert_eq!(chat[0].content, "Compare a.txt and b.txt.");

        // Assistant turn keeps thinking, text, and both structured tool_calls.
        assert_eq!(chat[1].role, "assistant");
        assert_eq!(chat[1].content, "Reading both files.");
        assert_eq!(chat[1].reasoning_content.as_deref(), Some("Need both files."));
        let tcs = chat[1]
            .tool_calls
            .as_ref()
            .and_then(Value::as_array)
            .expect("assistant tool_calls");
        assert_eq!(tcs.len(), 2);
        assert_eq!(tcs[0]["id"], json!("toolu_a"));
        assert_eq!(tcs[0]["type"], json!("function"));
        assert_eq!(tcs[0]["function"]["name"], json!("read_file"));
        assert_eq!(tcs[0]["function"]["arguments"], json!({"path": "a.txt"}));
        assert_eq!(tcs[1]["id"], json!("toolu_b"));
        assert_eq!(tcs[1]["function"]["arguments"], json!({"path": "b.txt"}));

        // Out-of-order parallel tool_results emit separate `tool` messages preserving IDs, names, and error flag.
        assert_eq!(chat[2].role, "tool");
        assert_eq!(chat[2].tool_call_id.as_deref(), Some("toolu_b"));
        assert_eq!(chat[2].name.as_deref(), Some("read_file"));
        assert_eq!(chat[2].content, "[tool_error] ENOENT");

        assert_eq!(chat[3].role, "tool");
        assert_eq!(chat[3].tool_call_id.as_deref(), Some("toolu_a"));
        assert_eq!(chat[3].name.as_deref(), Some("read_file"));
        assert_eq!(chat[3].content, "alpha");

        // Follow-up user text stays a separate `user` turn.
        assert_eq!(chat[4].role, "user");
        assert_eq!(chat[4].content, "Summarize what happened.");
        assert!(chat[4].tool_call_id.is_none());
    }

    #[test]
    fn anthropic_tool_use_args_change_rendered_prompt_and_count_tokens_equally() {
        let tokenizer = NativeTokenizer::byte_fallback(512, vec![256]);
        let tmpl = ChatTemplate::new(
            concat!(
                "{% for m in messages %}{{ m.role }}:{{ m.content }}",
                "{% for tc in m.tool_calls %}[{{ tc.id }}:{{ tc.function.name }}({{ tc.function.arguments.path }})]{% endfor %}",
                "{% if m.tool_call_id %}<{{ m.tool_call_id }}>{% endif %}|",
                "{% endfor %}"
            )
            .to_string(),
        )
        .unwrap();

        let mk_msgs = |path: &str| {
            vec![
                AnthropicMessage {
                    role: "user".to_string(),
                    content: json!("Read it."),
                },
                AnthropicMessage {
                    role: "assistant".to_string(),
                    content: json!([
                        {"type": "tool_use", "id": "call_1", "name": "read", "input": {"path": path}}
                    ]),
                },
                AnthropicMessage {
                    role: "user".to_string(),
                    content: json!([
                        {"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}
                    ]),
                },
            ]
        };

        let (_, chat_short, _) = prepare_anthropic_input(None, &mk_msgs("a.txt"), None).unwrap();
        let (_, chat_long, _) =
            prepare_anthropic_input(None, &mk_msgs("nested/deep/folder/a.txt"), None).unwrap();

        let r_short = tmpl.render_with_cuts(&chat_short, None, true, &tokenizer).unwrap();
        let r_long = tmpl.render_with_cuts(&chat_long, None, true, &tokenizer).unwrap();
        assert_eq!(
            r_short.text,
            "user:Read it.|assistant:[call_1:read(a.txt)]|tool:ok<call_1>|"
        );
        assert_eq!(
            r_long.text,
            "user:Read it.|assistant:[call_1:read(nested/deep/folder/a.txt)]|tool:ok<call_1>|"
        );
        assert_eq!(
            r_long.tokens.len() - r_short.tokens.len(),
            "nested/deep/folder/".len()
        );
    }

    #[test]
    fn anthropic_tool_result_interleaved_text_and_empty_blocks_handled_cleanly() {
        let messages = vec![
            AnthropicMessage {
                role: "user".to_string(),
                content: json!([
                    {"type": "text", "text": "Before"},
                    {"type": "tool_result", "tool_use_id": "t1", "is_error": true},
                    {"type": "text", "text": "After"}
                ]),
            },
            AnthropicMessage {
                role: "assistant".to_string(),
                content: json!([]),
            },
        ];

        let (_, chat, _) = prepare_anthropic_input(None, &messages, None).unwrap();
        assert_eq!(chat.len(), 4);
        assert_eq!(chat[0].role, "user");
        assert_eq!(chat[0].content, "Before");
        assert_eq!(chat[1].role, "tool");
        assert_eq!(chat[1].tool_call_id.as_deref(), Some("t1"));
        assert_eq!(chat[1].content, "[tool_error]");
        assert_eq!(chat[2].role, "user");
        assert_eq!(chat[2].content, "After");
        assert_eq!(chat[3].role, "assistant");
        assert_eq!(chat[3].content, "");
    }
}
