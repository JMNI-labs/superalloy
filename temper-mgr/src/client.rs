//! Unix-domain-socket client connecting a `superalloy` instance to a `temper` record broker.

use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::mpsc;
use std::time::Duration;

use superalloy_temper::{CacheGeometry, CheckpointPayload, OffloadIdentity, PrefixKey};

use crate::error::BrokerError;
use crate::protocol::{
    read_blob, read_control, write_blob, write_control, BrokerHit, BrokerRequest, BrokerResponse,
    BROKER_PROTOCOL_VERSION, MAX_BLOB_FRAME_BYTES, MAX_PAGE_COUNT,
};

/// Upper bound for establishing the Unix-domain-socket connection itself.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Read/write timeout applied to every broker request/response exchange.
const IO_TIMEOUT: Duration = Duration::from_secs(30);

/// Handshake result returned by [`TemperClient::connect`].
#[derive(Debug, Clone)]
pub struct ClientHandshake {
    pub pool_name: String,
    pub committed_records: usize,
    pub loaded_from_compact_catalog: bool,
}

/// Client connection to a running [`crate::TemperBroker`].
pub struct TemperClient {
    stream: UnixStream,
    handshake: ClientHandshake,
}

fn connect_with_timeout(path: &Path) -> Result<UnixStream, BrokerError> {
    let (tx, rx) = mpsc::sync_channel(1);
    let path_buf = path.to_path_buf();
    let handle = std::thread::Builder::new()
        .name("temper-client-connect".to_string())
        .spawn(move || {
            let result = UnixStream::connect(&path_buf);
            let _ = tx.send(result);
        })
        .map_err(|e| BrokerError::io("spawn connect helper", e))?;
    match rx.recv_timeout(CONNECT_TIMEOUT) {
        Ok(Ok(stream)) => {
            let _ = handle.join();
            Ok(stream)
        }
        Ok(Err(e)) => {
            let _ = handle.join();
            Err(BrokerError::io("connect unix socket", e))
        }
        Err(_) => Err(BrokerError::io(
            "connect unix socket",
            std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "timed out connecting to broker socket",
            ),
        )),
    }
}

impl TemperClient {
    /// Connect to `socket_path` and complete the version-checked `Hello` handshake.
    pub fn connect(
        socket_path: impl AsRef<Path>,
        client_id: impl Into<String>,
        identity: OffloadIdentity,
        geometry: CacheGeometry,
    ) -> Result<Self, BrokerError> {
        Self::connect_with_protocol_version(
            socket_path,
            BROKER_PROTOCOL_VERSION,
            client_id,
            identity,
            geometry,
        )
    }

    /// Connect using an explicit protocol version (useful for negative protocol-version tests).
    pub fn connect_with_protocol_version(
        socket_path: impl AsRef<Path>,
        protocol_version: u32,
        client_id: impl Into<String>,
        identity: OffloadIdentity,
        geometry: CacheGeometry,
    ) -> Result<Self, BrokerError> {
        let mut stream = connect_with_timeout(socket_path.as_ref())?;
        stream
            .set_read_timeout(Some(IO_TIMEOUT))
            .map_err(|e| BrokerError::io("set client read timeout", e))?;
        stream
            .set_write_timeout(Some(IO_TIMEOUT))
            .map_err(|e| BrokerError::io("set client write timeout", e))?;
        write_control(
            &mut stream,
            &BrokerRequest::Hello {
                protocol_version,
                client_id: client_id.into(),
                identity,
                geometry,
            },
        )?;
        match read_control::<BrokerResponse, _>(&mut stream)? {
            Some(BrokerResponse::HelloAck {
                protocol_version: srv_ver,
                pool_name,
                committed_records,
                loaded_from_compact_catalog,
            }) => {
                if srv_ver != BROKER_PROTOCOL_VERSION {
                    return Err(BrokerError::Protocol(format!(
                        "unexpected broker protocol version {srv_ver}"
                    )));
                }
                if pool_name.is_empty() {
                    return Err(BrokerError::Protocol(
                        "broker HelloAck carried empty pool_name".to_string(),
                    ));
                }
                Ok(Self {
                    stream,
                    handshake: ClientHandshake {
                        pool_name,
                        committed_records,
                        loaded_from_compact_catalog,
                    },
                })
            }
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Protocol(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Hello response: {other:?}"
            ))),
        }
    }

    pub fn handshake(&self) -> &ClientHandshake {
        &self.handshake
    }

    /// Look up the deepest committed prefix in the broker for `tokens` beyond `resident_consumed`.
    pub fn lookup(
        &mut self,
        tokens: &[u32],
        resident_consumed: u64,
    ) -> Result<Option<BrokerHit>, BrokerError> {
        self.lookup_with_options(tokens, resident_consumed, &[], None)
    }

    /// Look up the deepest committed prefix in the broker for `tokens` beyond `resident_consumed`,
    /// scoped by optional `core_parameters` (`#505`) and `cache_salt` (`#1141`).
    pub fn lookup_with_options(
        &mut self,
        tokens: &[u32],
        resident_consumed: u64,
        core_parameters: &[(&str, f32)],
        cache_salt: Option<&str>,
    ) -> Result<Option<BrokerHit>, BrokerError> {
        write_control(
            &mut self.stream,
            &BrokerRequest::Lookup {
                tokens: tokens.to_vec(),
                resident_consumed,
                core_parameters: core_parameters
                    .iter()
                    .map(|&(k, v)| (k.to_string(), v))
                    .collect(),
                cache_salt: cache_salt.map(ToString::to_string),
            },
        )?;
        match read_control::<BrokerResponse, _>(&mut self.stream)? {
            Some(BrokerResponse::LookupResult { hit }) => {
                if let Some(ref hit) = hit {
                    hit.validate()?;
                }
                Ok(hit)
            }
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Broker(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Lookup response: {other:?}"
            ))),
        }
    }

    /// Commit a checkpoint record into the broker's shared `F_NOCACHE` `DiskStore`.
    pub fn put(
        &mut self,
        key: PrefixKey,
        offered_ancestors: &[PrefixKey],
        bucket_digest: [u8; 16],
        full_pages: &[Vec<u8>],
        row: &[u8],
    ) -> Result<(bool, u64), BrokerError> {
        let page_count = full_pages.len();
        let page_bytes = full_pages.first().map(Vec::len).unwrap_or(0);
        let row_bytes = row.len();
        if page_count == 0 || page_bytes == 0 || row_bytes == 0 {
            return Err(BrokerError::Protocol(
                "Put requires non-empty pages and row".to_string(),
            ));
        }
        if page_count > MAX_PAGE_COUNT {
            return Err(BrokerError::Protocol(format!(
                "Put page_count {page_count} exceeds limit {MAX_PAGE_COUNT}"
            )));
        }
        if full_pages.iter().any(|p| p.len() != page_bytes) {
            return Err(BrokerError::Protocol(
                "Put pages must all have identical byte length".to_string(),
            ));
        }
        let page_total = page_count
            .checked_mul(page_bytes)
            .ok_or_else(|| BrokerError::Protocol("Put page byte total overflow".to_string()))?;
        let total = page_total
            .checked_add(row_bytes)
            .ok_or_else(|| BrokerError::Protocol("Put blob byte total overflow".to_string()))?;
        if total > MAX_BLOB_FRAME_BYTES {
            return Err(BrokerError::Protocol(format!(
                "Put payload {total} bytes exceeds limit {MAX_BLOB_FRAME_BYTES}"
            )));
        }
        let mut flat: Vec<u8> = Vec::new();
        flat.try_reserve_exact(total).map_err(|_| {
            BrokerError::Protocol(format!("failed to allocate {total} Put payload bytes"))
        })?;
        for p in full_pages {
            flat.extend_from_slice(p);
        }
        flat.extend_from_slice(row);

        write_control(
            &mut self.stream,
            &BrokerRequest::Put {
                key,
                offered_ancestors: offered_ancestors.to_vec(),
                bucket_digest,
                page_count,
                page_bytes,
                row_bytes,
            },
        )?;
        write_blob(&mut self.stream, &flat)?;

        match read_control::<BrokerResponse, _>(&mut self.stream)? {
            Some(BrokerResponse::PutAck { stored, file_len }) => Ok((stored, file_len)),
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Broker(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Put response: {other:?}"
            ))),
        }
    }

    /// Restore a committed prefix chain from the broker.
    pub fn get(&mut self, hit: &BrokerHit) -> Result<CheckpointPayload, BrokerError> {
        hit.validate()?;
        write_control(
            &mut self.stream,
            &BrokerRequest::Get {
                chain: hit.chain.clone(),
                endpoint_key: hit.key,
                skip_leading_pages: hit.skip_leading_pages,
            },
        )?;
        match read_control::<BrokerResponse, _>(&mut self.stream)? {
            Some(BrokerResponse::GetAck {
                page_count,
                page_bytes,
                row_bytes,
            }) => {
                if page_count > MAX_PAGE_COUNT
                    || (page_count == 0 && page_bytes != 0)
                    || (page_count > 0 && page_bytes == 0)
                    || row_bytes > MAX_BLOB_FRAME_BYTES
                {
                    return Err(BrokerError::Protocol(format!(
                        "invalid GetAck geometry: page_count={page_count} page_bytes={page_bytes} row_bytes={row_bytes}"
                    )));
                }
                let pages_bytes = page_count.checked_mul(page_bytes).ok_or_else(|| {
                    BrokerError::Protocol("Get page byte total overflow".to_string())
                })?;
                let expected = pages_bytes.checked_add(row_bytes).ok_or_else(|| {
                    BrokerError::Protocol("Get blob byte total overflow".to_string())
                })?;
                if expected > MAX_BLOB_FRAME_BYTES {
                    return Err(BrokerError::Protocol(format!(
                        "Get blob {expected} bytes exceeds limit {MAX_BLOB_FRAME_BYTES}"
                    )));
                }
                let blob = read_blob(&mut self.stream)?;
                if blob.len() != expected {
                    return Err(BrokerError::Protocol(format!(
                        "Get blob len {} != expected {expected}",
                        blob.len()
                    )));
                }
                let mut pages = Vec::new();
                pages.try_reserve_exact(page_count).map_err(|_| {
                    BrokerError::Protocol(format!(
                        "failed to allocate {page_count} Get page handles"
                    ))
                })?;
                for i in 0..page_count {
                    let start = i * page_bytes;
                    let end = start + page_bytes;
                    pages.push(blob[start..end].to_vec());
                }
                let row = if row_bytes > 0 {
                    Some(blob[pages_bytes..].to_vec())
                } else {
                    None
                };
                Ok(CheckpointPayload { pages, row })
            }
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Broker(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Get response: {other:?}"
            ))),
        }
    }

    /// Query broker-wide stats.
    pub fn stats(&mut self) -> Result<(String, usize, usize, u64, u64), BrokerError> {
        write_control(&mut self.stream, &BrokerRequest::Stats)?;
        match read_control::<BrokerResponse, _>(&mut self.stream)? {
            Some(BrokerResponse::StatsResult {
                pool_name,
                namespaces,
                committed_records,
                used_bytes,
                limit_bytes,
            }) => Ok((pool_name, namespaces, committed_records, used_bytes, limit_bytes)),
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Broker(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Stats response: {other:?}"
            ))),
        }
    }

    /// Request graceful shutdown drain on the broker.
    pub fn request_shutdown(&mut self) -> Result<(), BrokerError> {
        write_control(&mut self.stream, &BrokerRequest::Shutdown)?;
        match read_control::<BrokerResponse, _>(&mut self.stream)? {
            Some(BrokerResponse::ShutdownAck) => Ok(()),
            Some(BrokerResponse::Error { message }) => Err(BrokerError::Broker(message)),
            other => Err(BrokerError::Protocol(format!(
                "unexpected Shutdown response: {other:?}"
            ))),
        }
    }
}
