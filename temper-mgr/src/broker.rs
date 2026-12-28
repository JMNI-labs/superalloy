//! Multi-client Unix-domain-socket `TemperBroker` managing `flock`-protected `DiskStore`
//! namespaces with clean shutdown drain.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::net::Shutdown;
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use superalloy_flux::{FileLock, FlockMode};
use superalloy_temper::{
    CacheGeometry, CheckpointPayload, DiskEvent, DiskLookupHit, DiskStore, DiskStoreConfig,
    OffloadIdentity, PrefixHistory, PrefixKey, DEFAULT_MAX_WAVE_PAGES,
};

use crate::error::BrokerError;
use crate::protocol::{
    geometry_byte_sizes, read_blob, read_control, write_blob, write_control, BrokerHit,
    BrokerRequest, BrokerResponse, BROKER_PROTOCOL_VERSION, MAX_BLOB_FRAME_BYTES, MAX_PAGE_COUNT,
};

/// Maximum number of concurrent client connections handled by one broker process.
pub const MAX_ACTIVE_CLIENTS: usize = 64;
/// Read/write timeout applied to every accepted client stream.
pub const CLIENT_IO_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum time a client waits for a disk write/read completion before giving up.
const CLIENT_OP_TIMEOUT: Duration = Duration::from_secs(10);
/// Poll interval for the non-blocking accept loop.
const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(10);
/// Interval at which finished client worker handles are reaped.
const WORKER_REAP_INTERVAL: Duration = Duration::from_millis(100);

/// Configuration for [`TemperBroker`].
#[derive(Debug, Clone)]
pub struct BrokerConfig {
    pub pool_name: String,
    pub root_dir: PathBuf,
    pub socket_path: PathBuf,
    pub disk_limit_bytes: u64,
    pub shutdown_drain_timeout: Duration,
}

type NamespaceKey = (OffloadIdentity, [u8; 16]);

/// Monotonic unique request ID counter for concurrent broker `Get` reads.
static NEXT_READ_REQ_ID: AtomicU64 = AtomicU64::new(1);

struct NamespaceState {
    store: DiskStore,
    write_waiters: HashSet<PrefixKey>,
    completed_writes: HashMap<PrefixKey, Result<(bool, u64), String>>,
    read_waiters: HashSet<u64>,
    completed_reads: HashMap<u64, Result<CheckpointPayload, String>>,
}

impl NamespaceState {
    fn new(store: DiskStore) -> Self {
        Self {
            store,
            write_waiters: HashSet::new(),
            completed_writes: HashMap::new(),
            read_waiters: HashSet::new(),
            completed_reads: HashMap::new(),
        }
    }

    /// Drain all pending `DiskEvent`s from `self.store` and route every event to its
    /// registered waiter without ever dropping unrelated clients' completions.
    fn pump_events(&mut self) -> Result<(), String> {
        let mut events = Vec::new();
        self.store.poll(&mut events).map_err(|e| e.to_string())?;
        for ev in events {
            match ev {
                DiskEvent::Stored { key, file_len, .. } => {
                    if self.write_waiters.contains(&key) {
                        self.completed_writes.insert(key, Ok((true, file_len)));
                    }
                }
                DiskEvent::StoreFailed { key, error } => {
                    if self.write_waiters.contains(&key) {
                        self.completed_writes.insert(key, Err(error));
                    }
                }
                DiskEvent::Fetched {
                    req_id, payload, ..
                } => {
                    if self.read_waiters.contains(&req_id) {
                        self.completed_reads.insert(req_id, Ok(payload));
                    }
                }
                DiskEvent::FetchFailed { req_id, error, .. } => {
                    if self.read_waiters.contains(&req_id) {
                        self.completed_reads.insert(req_id, Err(error));
                    }
                }
                DiskEvent::Unlinked { .. } => {}
            }
        }
        Ok(())
    }
}

struct BrokerState {
    config: BrokerConfig,
    namespaces: HashMap<NamespaceKey, NamespaceState>,
}

impl BrokerState {
    fn get_or_open_namespace(
        &mut self,
        identity: OffloadIdentity,
        geometry: &CacheGeometry,
    ) -> Result<&mut NamespaceState, BrokerError> {
        let key = (identity, geometry.layout_fingerprint());
        if !self.namespaces.contains_key(&key) {
            let store = DiskStore::open(
                DiskStoreConfig {
                    base_dir: self.config.root_dir.clone(),
                    disk_limit_bytes: self.config.disk_limit_bytes,
                    max_wave_pages: DEFAULT_MAX_WAVE_PAGES,
                    max_inflight_writes: 16,
                },
                identity,
                geometry.clone(),
            )?;
            self.namespaces.insert(key, NamespaceState::new(store));
        }
        Ok(self.namespaces.get_mut(&key).unwrap())
    }

    fn drain_all(&mut self, timeout: Duration) {
        for ns in self.namespaces.values_mut() {
            let _ = ns.store.close_with_drain(timeout);
        }
    }
}

/// Removes a socket path owned by this process unless explicitly disarmed.
struct SocketPathCleanup {
    path: PathBuf,
    armed: bool,
}

impl Drop for SocketPathCleanup {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Tracks cloned client streams so shutdown can wake blocked handlers immediately.
#[derive(Default)]
struct ClientRegistry {
    streams: Mutex<HashMap<u64, UnixStream>>,
}

impl ClientRegistry {
    fn insert(&self, id: u64, stream: UnixStream) {
        if let Ok(mut guard) = self.streams.lock() {
            guard.insert(id, stream);
        }
    }

    fn remove(&self, id: u64) {
        if let Ok(mut guard) = self.streams.lock() {
            guard.remove(&id);
        }
    }

    fn shutdown_all(&self) {
        let drained: Vec<UnixStream> = match self.streams.lock() {
            Ok(mut guard) => guard.drain().map(|(_, stream)| stream).collect(),
            Err(poisoned) => poisoned
                .into_inner()
                .drain()
                .map(|(_, stream)| stream)
                .collect(),
        };
        for stream in drained {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }
}

struct RegistryGuard {
    registry: Arc<ClientRegistry>,
    id: u64,
}

impl RegistryGuard {
    fn new(registry: Arc<ClientRegistry>, id: u64) -> Self {
        Self { registry, id }
    }
}

impl Drop for RegistryGuard {
    fn drop(&mut self) {
        self.registry.remove(self.id);
    }
}

/// RAII reservation against [`MAX_ACTIVE_CLIENTS`].
struct ClientSlotGuard {
    active: Arc<AtomicUsize>,
}

impl ClientSlotGuard {
    fn try_acquire(active: &Arc<AtomicUsize>) -> Option<Self> {
        let mut current = active.load(Ordering::Acquire);
        loop {
            if current >= MAX_ACTIVE_CLIENTS {
                return None;
            }
            match active.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(Self {
                        active: Arc::clone(active),
                    });
                }
                Err(observed) => current = observed,
            }
        }
    }
}

impl Drop for ClientSlotGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Running `temper` Unix-domain-socket record broker handle.
pub struct TemperBroker {
    socket_path: PathBuf,
    socket_owned: bool,
    shutdown_flag: Arc<AtomicBool>,
    state: Arc<Mutex<BrokerState>>,
    #[cfg(test)]
    active_clients: Arc<AtomicUsize>,
    #[cfg(test)]
    pending_workers: Arc<AtomicUsize>,
    accept_thread: Option<JoinHandle<()>>,
    /// Exclusive hardened advisory `flock` on `<root_dir>/broker.lock` held for broker lifetime.
    _broker_lock: FileLock,
}

impl TemperBroker {
    /// Start the `temper` record broker on `config.socket_path`, acquiring an exclusive `flock`
    /// on `<root_dir>/broker.lock`.
    pub fn start(config: BrokerConfig) -> Result<Self, BrokerError> {
        if config.pool_name.is_empty() {
            return Err(BrokerError::Broker(
                "pool_name must be non-empty".to_string(),
            ));
        }
        if config.disk_limit_bytes == 0 {
            return Err(BrokerError::Broker(
                "disk_limit_bytes must be > 0".to_string(),
            ));
        }
        fs::create_dir_all(&config.root_dir)
            .map_err(|e| BrokerError::io("create broker root_dir", e))?;
        if let Some(parent) = config.socket_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| BrokerError::io("create socket parent dir", e))?;
            }
        }

        // Acquire exclusive non-blocking hardened flock on `<root_dir>/broker.lock`.
        // `FileLock::try_lock_path` rejects symlinks, directories, FIFOs, and inode replacements.
        let lock_path = config.root_dir.join("broker.lock");
        let lock = FileLock::try_lock_path(&lock_path, FlockMode::Exclusive)
            .map_err(|e| {
                BrokerError::Broker(format!(
                    "failed to acquire lock on `{}`: {e}",
                    lock_path.display()
                ))
            })?
            .ok_or_else(|| {
                BrokerError::Broker(format!(
                    "broker root `{}` is already exclusively locked by another temper process",
                    config.root_dir.display()
                ))
            })?;

        // Refuse symlinks before unlinking anything; only unlink a stale socket file.
        match fs::symlink_metadata(&config.socket_path) {
            Ok(meta) => {
                let file_type = meta.file_type();
                if file_type.is_symlink() {
                    return Err(BrokerError::Broker(format!(
                        "refusing to bind unix socket over symlink `{}`",
                        config.socket_path.display()
                    )));
                }
                if !file_type.is_socket() {
                    return Err(BrokerError::Broker(format!(
                        "refusing to replace non-socket path `{}`",
                        config.socket_path.display()
                    )));
                }
                fs::remove_file(&config.socket_path)
                    .map_err(|e| BrokerError::io("remove stale unix socket", e))?;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(BrokerError::io("inspect unix socket path", e)),
        }

        let listener = UnixListener::bind(&config.socket_path)
            .map_err(|e| BrokerError::io("bind unix socket", e))?;
        // Armed only after bind succeeds: early failures never remove an unrelated path.
        let mut socket_cleanup = SocketPathCleanup {
            path: config.socket_path.clone(),
            armed: true,
        };
        fs::set_permissions(&config.socket_path, fs::Permissions::from_mode(0o600))
            .map_err(|e| BrokerError::io("set unix socket permissions", e))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| BrokerError::io("set_nonblocking listener", e))?;

        let socket_path = config.socket_path.clone();
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let active_clients = Arc::new(AtomicUsize::new(0));
        let pending_workers = Arc::new(AtomicUsize::new(0));
        let state = Arc::new(Mutex::new(BrokerState {
            config,
            namespaces: HashMap::new(),
        }));

        let accept_shutdown = Arc::clone(&shutdown_flag);
        let accept_state = Arc::clone(&state);
        let accept_active = Arc::clone(&active_clients);
        let accept_pending = Arc::clone(&pending_workers);

        let accept_thread = thread::Builder::new()
            .name("temper-mgr-accept".to_string())
            .spawn(move || {
                accept_loop(
                    listener,
                    accept_state,
                    accept_shutdown,
                    accept_active,
                    accept_pending,
                );
            })
            .map_err(|e| BrokerError::io("spawn accept thread", e))?;

        socket_cleanup.armed = false;

        Ok(Self {
            socket_path,
            socket_owned: true,
            shutdown_flag,
            state,
            #[cfg(test)]
            active_clients,
            #[cfg(test)]
            pending_workers,
            accept_thread: Some(accept_thread),
            _broker_lock: lock,
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutdown_flag.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn active_client_count(&self) -> usize {
        self.active_clients.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn pending_worker_handles(&self) -> usize {
        self.pending_workers.load(Ordering::Acquire)
    }

    /// Trigger clean shutdown, join listener & client threads, drain every `DiskStore` namespace
    /// (writing compact startup catalogs), and remove the Unix socket file.
    pub fn shutdown(&mut self) -> Result<(), BrokerError> {
        self.shutdown_flag.store(true, Ordering::Release);
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
        let timeout = {
            let guard = self.state.lock().unwrap();
            guard.config.shutdown_drain_timeout
        };
        {
            let mut guard = self.state.lock().unwrap();
            guard.drain_all(timeout);
        }
        if self.socket_owned {
            let _ = fs::remove_file(&self.socket_path);
            self.socket_owned = false;
        }
        Ok(())
    }
}

impl Drop for TemperBroker {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn reap_finished(workers: &mut Vec<JoinHandle<()>>) {
    let mut index = 0;
    while index < workers.len() {
        if workers[index].is_finished() {
            let handle = workers.swap_remove(index);
            let _ = handle.join();
        } else {
            index += 1;
        }
    }
}

fn accept_loop(
    listener: UnixListener,
    state: Arc<Mutex<BrokerState>>,
    shutdown: Arc<AtomicBool>,
    active_clients: Arc<AtomicUsize>,
    pending_workers: Arc<AtomicUsize>,
) {
    let registry = Arc::new(ClientRegistry::default());
    let mut workers: Vec<JoinHandle<()>> = Vec::new();
    let mut client_seq: u64 = 0;
    let mut last_reap = Instant::now();

    while !shutdown.load(Ordering::Acquire) {
        let mut accepted = false;
        match listener.accept() {
            Ok((stream, _addr)) => {
                accepted = true;
                if let Some(slot) = ClientSlotGuard::try_acquire(&active_clients) {
                    let _ = stream.set_read_timeout(Some(CLIENT_IO_TIMEOUT));
                    let _ = stream.set_write_timeout(Some(CLIENT_IO_TIMEOUT));
                    let _ = stream.set_nonblocking(false);
                    client_seq = client_seq.wrapping_add(1);
                    let conn_id = client_seq;
                    if let Ok(clone) = stream.try_clone() {
                        registry.insert(conn_id, clone);
                    }
                    let st = Arc::clone(&state);
                    let sd = Arc::clone(&shutdown);
                    let reg = Arc::clone(&registry);
                    match thread::Builder::new()
                        .name("temper-mgr-conn".to_string())
                        .spawn(move || {
                            let _slot = slot;
                            let _registry_guard = RegistryGuard::new(reg, conn_id);
                            handle_client(stream, st, sd);
                        })
                    {
                        Ok(handle) => workers.push(handle),
                        Err(_) => {
                            // `slot` was dropped with the failed closure; drop the stream clone too.
                            registry.remove(conn_id);
                        }
                    }
                } else {
                    // Over cap: close immediately instead of spawning an unbounded thread.
                    let _ = stream.shutdown(Shutdown::Both);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }

        if accepted || last_reap.elapsed() >= WORKER_REAP_INTERVAL {
            reap_finished(&mut workers);
            pending_workers.store(workers.len(), Ordering::Release);
            last_reap = Instant::now();
        }
        if !accepted {
            thread::sleep(ACCEPT_POLL_INTERVAL);
        }
    }

    // Wake any blocked client handlers so shutdown never waits on a stalled client timeout.
    registry.shutdown_all();
    reap_finished(&mut workers);
    for handle in workers.drain(..) {
        let _ = handle.join();
    }
    pending_workers.store(0, Ordering::Release);
}

fn handle_client(
    mut stream: UnixStream,
    state: Arc<Mutex<BrokerState>>,
    shutdown: Arc<AtomicBool>,
) {
    let mut session_ns: Option<(OffloadIdentity, CacheGeometry)> = None;

    while !shutdown.load(Ordering::Acquire) {
        let req = match read_control::<BrokerRequest, _>(&mut stream) {
            Ok(Some(req)) => req,
            Ok(None) => break,
            Err(e) => {
                let _ = write_control(
                    &mut stream,
                    &BrokerResponse::Error {
                        message: e.to_string(),
                    },
                );
                break;
            }
        };
        if let Err(e) = req.validate() {
            let _ = write_control(
                &mut stream,
                &BrokerResponse::Error {
                    message: e.to_string(),
                },
            );
            return;
        }

        match req {
            BrokerRequest::Hello {
                protocol_version,
                client_id: _,
                identity,
                geometry,
            } => {
                if protocol_version != BROKER_PROTOCOL_VERSION {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: format!(
                                "protocol version mismatch: client {protocol_version} != broker {BROKER_PROTOCOL_VERSION}"
                            ),
                        },
                    );
                    return;
                }
                let mut guard = state.lock().unwrap();
                let pool_name = guard.config.pool_name.clone();
                match guard.get_or_open_namespace(identity, &geometry) {
                    Ok(ns) => {
                        let st = ns.store.stats();
                        session_ns = Some((identity, geometry));
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::HelloAck {
                                protocol_version: BROKER_PROTOCOL_VERSION,
                                pool_name,
                                committed_records: st.committed_records,
                                loaded_from_compact_catalog: st.loaded_from_compact_catalog,
                            },
                        );
                    }
                    Err(e) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::Error {
                                message: e.to_string(),
                            },
                        );
                        return;
                    }
                }
            }
            BrokerRequest::Lookup {
                tokens,
                resident_consumed,
                core_parameters,
                cache_salt,
            } => {
                let Some((identity, ref geometry)) = session_ns else {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: "Hello handshake required before Lookup".to_string(),
                        },
                    );
                    return;
                };
                let param_refs: Vec<(&str, f32)> = core_parameters
                    .iter()
                    .map(|(k, v)| (k.as_str(), *v))
                    .collect();
                let hist = PrefixHistory::with_core_parameters_and_salt(
                    identity,
                    &tokens,
                    &param_refs,
                    cache_salt.as_deref(),
                );
                let key = (identity, geometry.layout_fingerprint());
                let lookup_result = {
                    let mut guard = state.lock().unwrap();
                    match guard.namespaces.get_mut(&key) {
                        Some(ns) => match ns.pump_events() {
                            Ok(()) => Ok(ns.store.lookup(&hist, resident_consumed).map(|h| {
                                BrokerHit {
                                    key: h.key,
                                    consumed_tokens: h.consumed_tokens,
                                    chain: h.chain,
                                    skip_leading_pages: h.skip_leading_pages,
                                    restore_pages: h.restore_pages,
                                    transfer_bytes: h.transfer_bytes,
                                }
                            })),
                            Err(e) => Err(e),
                        },
                        None => Err("session namespace is not open".to_string()),
                    }
                };
                match lookup_result {
                    Ok(hit) => {
                        let _ = write_control(&mut stream, &BrokerResponse::LookupResult { hit });
                    }
                    Err(message) => {
                        let _ = write_control(&mut stream, &BrokerResponse::Error { message });
                        return;
                    }
                }
            }
            BrokerRequest::Put {
                key,
                offered_ancestors,
                bucket_digest,
                page_count,
                page_bytes,
                row_bytes,
            } => {
                let Some((identity, ref geometry)) = session_ns else {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: "Hello handshake required before Put".to_string(),
                        },
                    );
                    return;
                };
                let (geo_page_bytes, geo_row_bytes) = match geometry_byte_sizes(geometry) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::Error {
                                message: e.to_string(),
                            },
                        );
                        return;
                    }
                };
                let expected_page_bytes = match usize::try_from(geo_page_bytes) {
                    Ok(v) => v,
                    Err(_) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::Error {
                                message: "geometry page size overflows usize".to_string(),
                            },
                        );
                        return;
                    }
                };
                let expected_row_bytes = match usize::try_from(geo_row_bytes) {
                    Ok(v) => v,
                    Err(_) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::Error {
                                message: "geometry row size overflows usize".to_string(),
                            },
                        );
                        return;
                    }
                };
                if page_bytes != expected_page_bytes || row_bytes != expected_row_bytes {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: format!(
                                "Put geometry mismatch: page_bytes {page_bytes} != {expected_page_bytes} or row_bytes {row_bytes} != {expected_row_bytes}"
                            ),
                        },
                    );
                    return;
                }
                let expected_pages = match usize::try_from(
                    key.consumed_tokens / geometry.page_tokens.max(1),
                ) {
                    Ok(v) => v,
                    Err(_) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::Error {
                                message: "Put page count overflows usize".to_string(),
                            },
                        );
                        return;
                    }
                };
                if page_count != expected_pages {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: format!(
                                "Put page_count {page_count} != expected {expected_pages} for key consumed_tokens {}",
                                key.consumed_tokens
                            ),
                        },
                    );
                    return;
                }
                let expected_len = match page_count
                    .checked_mul(page_bytes)
                    .and_then(|pages| pages.checked_add(row_bytes))
                {
                    Some(v) if v <= MAX_BLOB_FRAME_BYTES => v,
                    Some(v) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::Error {
                                message: format!(
                                    "Put payload {v} bytes exceeds blob frame limit {MAX_BLOB_FRAME_BYTES}"
                                ),
                            },
                        );
                        return;
                    }
                    None => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::Error {
                                message: "Put payload byte size overflow".to_string(),
                            },
                        );
                        return;
                    }
                };

                let blob = match read_blob(&mut stream) {
                    Ok(b) => b,
                    Err(e) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::Error {
                                message: e.to_string(),
                            },
                        );
                        return;
                    }
                };
                if blob.len() != expected_len {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: format!(
                                "Put blob size {} != expected {expected_len}",
                                blob.len()
                            ),
                        },
                    );
                    continue;
                }
                let mut full_pages: Vec<Vec<u8>> = Vec::new();
                if full_pages.try_reserve_exact(page_count).is_err() {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: format!("failed to allocate {page_count} pages"),
                        },
                    );
                    return;
                }
                for i in 0..page_count {
                    let start = i * page_bytes;
                    let end = start + page_bytes;
                    full_pages.push(blob[start..end].to_vec());
                }
                let row = blob[page_count * page_bytes..].to_vec();

                let ns_key = (identity, geometry.layout_fingerprint());
                let submitted = {
                    let mut guard = state.lock().unwrap();
                    match guard.namespaces.get_mut(&ns_key) {
                        Some(ns) => match ns.pump_events() {
                            Ok(()) => match ns.store.submit_write(
                                key,
                                &offered_ancestors,
                                bucket_digest,
                                &full_pages,
                                row,
                            ) {
                                Ok(false) => Ok(false),
                                Ok(true) => {
                                    ns.write_waiters.insert(key);
                                    Ok(true)
                                }
                                Err(e) => Err(e.to_string()),
                            },
                            Err(e) => Err(e),
                        },
                        None => Err("session namespace is not open".to_string()),
                    }
                };
                let res = match submitted {
                    Ok(false) => Ok((false, 0u64)),
                    Ok(true) => wait_for_write_commit(
                        &state,
                        ns_key,
                        key,
                        CLIENT_OP_TIMEOUT,
                        &shutdown,
                    ),
                    Err(e) => Err(e),
                };

                match res {
                    Ok((stored, file_len)) => {
                        let _ = write_control(
                            &mut stream,
                            &BrokerResponse::PutAck { stored, file_len },
                        );
                    }
                    Err(message) => {
                        let _ = write_control(&mut stream, &BrokerResponse::Error { message });
                    }
                }
            }
            BrokerRequest::Get {
                chain,
                endpoint_key,
                skip_leading_pages,
            } => {
                let Some((identity, ref geometry)) = session_ns else {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: "Hello handshake required before Get".to_string(),
                        },
                    );
                    return;
                };
                let ns_key = (identity, geometry.layout_fingerprint());
                let req_id = NEXT_READ_REQ_ID.fetch_add(1, Ordering::Relaxed);
                let submitted = {
                    let mut guard = state.lock().unwrap();
                    match guard.namespaces.get_mut(&ns_key) {
                        Some(ns) => match ns.pump_events() {
                            Ok(()) => {
                                let hit = DiskLookupHit {
                                    key: endpoint_key,
                                    consumed_tokens: endpoint_key.consumed_tokens,
                                    chain: chain.clone(),
                                    skip_leading_pages,
                                    restore_pages: 0,
                                    transfer_bytes: 0,
                                };
                                match ns.store.submit_read(req_id, &hit) {
                                    Ok(()) => {
                                        ns.read_waiters.insert(req_id);
                                        Ok(())
                                    }
                                    Err(e) => Err(e.to_string()),
                                }
                            }
                            Err(e) => Err(e),
                        },
                        None => Err("session namespace is not open".to_string()),
                    }
                };
                let fetch_res = match submitted {
                    Ok(()) => {
                        let r = wait_for_read_complete(
                            &state,
                            ns_key,
                            req_id,
                            CLIENT_OP_TIMEOUT,
                            &shutdown,
                        );
                        let mut guard = state.lock().unwrap();
                        if let Some(ns) = guard.namespaces.get_mut(&ns_key) {
                            ns.store.release_chain_pins(&chain);
                        }
                        r
                    }
                    Err(e) => Err(e),
                };

                match fetch_res {
                    Ok(payload) => {
                        let page_count = payload.pages.len();
                        let page_bytes = payload.pages.first().map(Vec::len).unwrap_or(0);
                        let row = payload.row.unwrap_or_default();
                        let row_bytes = row.len();
                        if page_count > MAX_PAGE_COUNT
                            || (page_count > 0 && page_bytes == 0)
                            || payload.pages.iter().any(|p| p.len() != page_bytes)
                        {
                            let _ = write_control(
                                &mut stream,
                                &BrokerResponse::Error {
                                    message: "broker assembled an inconsistent page payload"
                                        .to_string(),
                                },
                            );
                            continue;
                        }
                        let total = match page_count
                            .checked_mul(page_bytes)
                            .and_then(|pages| pages.checked_add(row_bytes))
                        {
                            Some(v) if v <= MAX_BLOB_FRAME_BYTES => v,
                            Some(v) => {
                                let _ = write_control(
                                    &mut stream,
                                    &BrokerResponse::Error {
                                        message: format!(
                                            "Get payload {v} bytes exceeds blob frame limit {MAX_BLOB_FRAME_BYTES}"
                                        ),
                                    },
                                );
                                continue;
                            }
                            None => {
                                let _ = write_control(
                                    &mut stream,
                                    &BrokerResponse::Error {
                                        message: "Get payload byte size overflow".to_string(),
                                    },
                                );
                                continue;
                            }
                        };
                        let mut flat: Vec<u8> = Vec::new();
                        if flat.try_reserve_exact(total).is_err() {
                            let _ = write_control(
                                &mut stream,
                                &BrokerResponse::Error {
                                    message: format!("failed to allocate {total} payload bytes"),
                                },
                            );
                            continue;
                        }
                        for p in &payload.pages {
                            flat.extend_from_slice(p);
                        }
                        flat.extend_from_slice(&row);
                        if write_control(
                            &mut stream,
                            &BrokerResponse::GetAck {
                                page_count,
                                page_bytes,
                                row_bytes,
                            },
                        )
                        .is_ok()
                        {
                            let _ = write_blob(&mut stream, &flat);
                        }
                    }
                    Err(message) => {
                        let _ = write_control(&mut stream, &BrokerResponse::Error { message });
                    }
                }
            }
            BrokerRequest::Stats => {
                let guard = state.lock().unwrap();
                let mut committed_records = 0usize;
                let mut used_bytes = 0u64;
                let mut overflow = false;
                for ns in guard.namespaces.values() {
                    let st = ns.store.stats();
                    match (
                        committed_records.checked_add(st.committed_records),
                        used_bytes.checked_add(st.used_bytes),
                    ) {
                        (Some(records), Some(bytes)) => {
                            committed_records = records;
                            used_bytes = bytes;
                        }
                        _ => {
                            overflow = true;
                            break;
                        }
                    }
                }
                if overflow {
                    let _ = write_control(
                        &mut stream,
                        &BrokerResponse::Error {
                            message: "broker stats overflow".to_string(),
                        },
                    );
                    continue;
                }
                let _ = write_control(
                    &mut stream,
                    &BrokerResponse::StatsResult {
                        pool_name: guard.config.pool_name.clone(),
                        namespaces: guard.namespaces.len(),
                        committed_records,
                        used_bytes,
                        limit_bytes: guard.config.disk_limit_bytes,
                    },
                );
            }
            BrokerRequest::Shutdown => {
                let _ = write_control(&mut stream, &BrokerResponse::ShutdownAck);
                shutdown.store(true, Ordering::Release);
                return;
            }
        }
    }
}

fn wait_for_write_commit(
    state: &Arc<Mutex<BrokerState>>,
    ns_key: NamespaceKey,
    target: PrefixKey,
    timeout: Duration,
    shutdown: &AtomicBool,
) -> Result<(bool, u64), String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if shutdown.load(Ordering::Acquire) {
            let mut guard = state.lock().unwrap();
            if let Some(ns) = guard.namespaces.get_mut(&ns_key) {
                ns.write_waiters.remove(&target);
                ns.completed_writes.remove(&target);
            }
            return Err("broker is shutting down".to_string());
        }
        {
            let mut guard = state.lock().unwrap();
            let Some(ns) = guard.namespaces.get_mut(&ns_key) else {
                return Err("namespace closed while waiting for write commit".to_string());
            };
            ns.pump_events()?;
            if let Some(res) = ns.completed_writes.remove(&target) {
                ns.write_waiters.remove(&target);
                return res;
            }
        }
        // Mutex is released before sleeping so concurrent clients never serialize behind disk I/O.
        thread::sleep(Duration::from_millis(2));
    }
    let mut guard = state.lock().unwrap();
    if let Some(ns) = guard.namespaces.get_mut(&ns_key) {
        ns.write_waiters.remove(&target);
        ns.completed_writes.remove(&target);
    }
    Err("timed out waiting for disk write commit".to_string())
}

fn wait_for_read_complete(
    state: &Arc<Mutex<BrokerState>>,
    ns_key: NamespaceKey,
    req_id: u64,
    timeout: Duration,
    shutdown: &AtomicBool,
) -> Result<CheckpointPayload, String> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if shutdown.load(Ordering::Acquire) {
            let mut guard = state.lock().unwrap();
            if let Some(ns) = guard.namespaces.get_mut(&ns_key) {
                ns.read_waiters.remove(&req_id);
                ns.completed_reads.remove(&req_id);
            }
            return Err("broker is shutting down".to_string());
        }
        {
            let mut guard = state.lock().unwrap();
            let Some(ns) = guard.namespaces.get_mut(&ns_key) else {
                return Err("namespace closed while waiting for read completion".to_string());
            };
            ns.pump_events()?;
            if let Some(res) = ns.completed_reads.remove(&req_id) {
                ns.read_waiters.remove(&req_id);
                return res;
            }
        }
        // Mutex is released before sleeping so concurrent clients never serialize behind disk I/O.
        thread::sleep(Duration::from_millis(2));
    }
    let mut guard = state.lock().unwrap();
    if let Some(ns) = guard.namespaces.get_mut(&ns_key) {
        ns.read_waiters.remove(&req_id);
        ns.completed_reads.remove(&req_id);
    }
    Err("timed out waiting for disk read completion".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_temper_mgr_broker_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn start_rejects_symlink_at_broker_lock_path() {
        let dir = temp_dir("lock_symlink");
        let _cleanup = Cleanup(dir.clone());
        let root_dir = dir.join("root");
        fs::create_dir_all(&root_dir).expect("create root dir");
        let target = dir.join("symlink_target");
        fs::write(&target, b"sentinel").expect("write target");
        symlink(&target, root_dir.join("broker.lock")).expect("symlink broker.lock");

        let result = TemperBroker::start(BrokerConfig {
            pool_name: "symlink-lock-pool".to_string(),
            root_dir: root_dir.clone(),
            socket_path: dir.join("broker.sock"),
            disk_limit_bytes: 64 * 1024 * 1024,
            shutdown_drain_timeout: Duration::from_secs(5),
        });
        let err = match result {
            Ok(_) => panic!("symlink at broker.lock must be rejected"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("failed to acquire lock"),
            "unexpected error: {err}"
        );
        assert!(fs::symlink_metadata(root_dir.join("broker.lock"))
            .expect("lstat broker.lock")
            .file_type()
            .is_symlink());
        assert_eq!(fs::read(&target).expect("read target"), b"sentinel");
        assert!(!dir.join("broker.sock").exists());
    }
}
