//! Length-prefixed binary-framed Unix-domain-socket protocol between `superalloy` instances
//! and the `temper` record broker.

use std::io::{self, Read, Write};

use serde::{Deserialize, Serialize};
use superalloy_temper::{CacheGeometry, OffloadIdentity, PrefixKey};

use crate::error::BrokerError;

/// Wire protocol version checked strictly during `Hello`.
pub const BROKER_PROTOCOL_VERSION: u32 = 1;
/// Maximum JSON control frame size (16 MiB).
pub const MAX_CONTROL_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Maximum binary payload/blob frame size (256 MiB).
pub const MAX_BLOB_FRAME_BYTES: usize = 256 * 1024 * 1024;
/// Backward-compatible alias for [`MAX_BLOB_FRAME_BYTES`].
pub const MAX_PAYLOAD_FRAME_BYTES: usize = MAX_BLOB_FRAME_BYTES;
/// Maximum number of prefix keys in a restore chain or offered ancestor list.
pub const MAX_PREFIX_KEY_CHAIN_LEN: usize = 4096;
/// Maximum number of offered ancestors in a single `Put`.
pub const MAX_OFFERED_ANCESTORS: usize = MAX_PREFIX_KEY_CHAIN_LEN;
/// Maximum number of tokens accepted in a single `Lookup`.
pub const MAX_LOOKUP_TOKENS: usize = 4 * 1024 * 1024;
/// Maximum byte length of a client identifier in `Hello`.
pub const MAX_CLIENT_ID_BYTES: usize = 4096;
/// Maximum number of core parameters accepted in a `Lookup`.
pub const MAX_CORE_PARAMETERS: usize = 4096;
/// Maximum byte length of a `cache_salt`.
pub const MAX_CACHE_SALT_BYTES: usize = 4096;
/// Maximum page/row geometry count or skip count accepted over the wire.
pub const MAX_PAGE_COUNT: usize = 1_048_576;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BrokerRequest {
    Hello {
        protocol_version: u32,
        client_id: String,
        identity: OffloadIdentity,
        geometry: CacheGeometry,
    },
    Lookup {
        tokens: Vec<u32>,
        resident_consumed: u64,
        #[serde(default)]
        core_parameters: Vec<(String, f32)>,
        #[serde(default)]
        cache_salt: Option<String>,
    },
    Put {
        key: PrefixKey,
        offered_ancestors: Vec<PrefixKey>,
        bucket_digest: [u8; 16],
        page_count: usize,
        page_bytes: usize,
        row_bytes: usize,
    },
    Get {
        chain: Vec<PrefixKey>,
        endpoint_key: PrefixKey,
        skip_leading_pages: usize,
    },
    Stats,
    Shutdown,
}

impl BrokerRequest {
    /// Validate request-local field bounds before acting on it or reading any payload blob.
    pub fn validate(&self) -> Result<(), BrokerError> {
        match self {
            BrokerRequest::Hello {
                protocol_version,
                client_id,
                geometry,
                ..
            } => {
                if *protocol_version != BROKER_PROTOCOL_VERSION {
                    return Err(BrokerError::Protocol(format!(
                        "protocol version mismatch: client {protocol_version} != broker {BROKER_PROTOCOL_VERSION}"
                    )));
                }
                if client_id.is_empty() || client_id.len() > MAX_CLIENT_ID_BYTES {
                    return Err(BrokerError::Protocol(format!(
                        "client_id length {} is outside 1..={MAX_CLIENT_ID_BYTES}",
                        client_id.len()
                    )));
                }
                geometry.validate()?;
                geometry_byte_sizes(geometry)?;
            }
            BrokerRequest::Lookup {
                tokens,
                core_parameters,
                cache_salt,
                ..
            } => {
                if tokens.is_empty() || tokens.len() > MAX_LOOKUP_TOKENS {
                    return Err(BrokerError::Protocol(format!(
                        "lookup token count {} is outside 1..={MAX_LOOKUP_TOKENS}",
                        tokens.len()
                    )));
                }
                if core_parameters.len() > MAX_CORE_PARAMETERS {
                    return Err(BrokerError::Protocol(format!(
                        "core_parameters count {} exceeds limit {MAX_CORE_PARAMETERS}",
                        core_parameters.len()
                    )));
                }
                for (k, _) in core_parameters {
                    if k.is_empty() || k.len() > MAX_CLIENT_ID_BYTES {
                        return Err(BrokerError::Protocol(
                            "core parameter key must be non-empty and bounded".to_string(),
                        ));
                    }
                }
                if let Some(salt) = cache_salt {
                    if salt.len() > MAX_CACHE_SALT_BYTES {
                        return Err(BrokerError::Protocol(format!(
                            "cache_salt length {} exceeds limit {MAX_CACHE_SALT_BYTES}",
                            salt.len()
                        )));
                    }
                }
            }
            BrokerRequest::Put {
                key,
                offered_ancestors,
                page_count,
                page_bytes,
                row_bytes,
                ..
            } => {
                if key.consumed_tokens == 0 {
                    return Err(BrokerError::Protocol(
                        "Put key must have non-zero consumed_tokens".to_string(),
                    ));
                }
                if offered_ancestors.len() > MAX_OFFERED_ANCESTORS {
                    return Err(BrokerError::Protocol(format!(
                        "offered_ancestors count {} exceeds limit {MAX_OFFERED_ANCESTORS}",
                        offered_ancestors.len()
                    )));
                }
                for anc in offered_ancestors {
                    if anc.consumed_tokens == 0 {
                        return Err(BrokerError::Protocol(
                            "offered ancestor key must have non-zero consumed_tokens".to_string(),
                        ));
                    }
                }
                if *page_count == 0 || *page_count > MAX_PAGE_COUNT {
                    return Err(BrokerError::Protocol(format!(
                        "Put page_count {page_count} is outside 1..={MAX_PAGE_COUNT}"
                    )));
                }
                if *page_bytes == 0 || *row_bytes == 0 {
                    return Err(BrokerError::Protocol(
                        "Put page_bytes and row_bytes must be non-zero".to_string(),
                    ));
                }
                if *page_bytes > MAX_BLOB_FRAME_BYTES || *row_bytes > MAX_BLOB_FRAME_BYTES {
                    return Err(BrokerError::Protocol(format!(
                        "Put page_bytes {page_bytes} or row_bytes {row_bytes} exceeds blob frame limit {MAX_BLOB_FRAME_BYTES}"
                    )));
                }
                let total = page_count
                    .checked_mul(*page_bytes)
                    .and_then(|pages| pages.checked_add(*row_bytes))
                    .ok_or_else(|| {
                        BrokerError::Protocol("Put payload byte size overflow".to_string())
                    })?;
                if total > MAX_BLOB_FRAME_BYTES {
                    return Err(BrokerError::Protocol(format!(
                        "Put payload {total} bytes exceeds blob frame limit {MAX_BLOB_FRAME_BYTES}"
                    )));
                }
            }
            BrokerRequest::Get {
                chain,
                endpoint_key,
                skip_leading_pages,
            } => {
                if chain.is_empty() || chain.len() > MAX_PREFIX_KEY_CHAIN_LEN {
                    return Err(BrokerError::Protocol(format!(
                        "Get chain length {} is outside 1..={MAX_PREFIX_KEY_CHAIN_LEN}",
                        chain.len()
                    )));
                }
                if endpoint_key.consumed_tokens == 0 {
                    return Err(BrokerError::Protocol(
                        "Get endpoint_key must have non-zero consumed_tokens".to_string(),
                    ));
                }
                if chain.iter().any(|k| k.consumed_tokens == 0) {
                    return Err(BrokerError::Protocol(
                        "Get chain key must have non-zero consumed_tokens".to_string(),
                    ));
                }
                if *skip_leading_pages > MAX_PAGE_COUNT {
                    return Err(BrokerError::Protocol(format!(
                        "Get skip_leading_pages {skip_leading_pages} exceeds limit {MAX_PAGE_COUNT}"
                    )));
                }
            }
            BrokerRequest::Stats | BrokerRequest::Shutdown => {}
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrokerHit {
    pub key: PrefixKey,
    pub consumed_tokens: u64,
    pub chain: Vec<PrefixKey>,
    pub skip_leading_pages: usize,
    pub restore_pages: usize,
    pub transfer_bytes: u64,
}

impl BrokerHit {
    /// Validate broker-returned hit bounds before acting on them.
    pub fn validate(&self) -> Result<(), BrokerError> {
        if self.key.consumed_tokens == 0 {
            return Err(BrokerError::Protocol(
                "hit key must have non-zero consumed_tokens".to_string(),
            ));
        }
        if self.consumed_tokens != self.key.consumed_tokens {
            return Err(BrokerError::Protocol(format!(
                "hit consumed_tokens {} != key.consumed_tokens {}",
                self.consumed_tokens, self.key.consumed_tokens
            )));
        }
        if self.chain.is_empty() || self.chain.len() > MAX_PREFIX_KEY_CHAIN_LEN {
            return Err(BrokerError::Protocol(format!(
                "hit chain length {} is outside 1..={MAX_PREFIX_KEY_CHAIN_LEN}",
                self.chain.len()
            )));
        }
        if self.chain.iter().any(|k| k.consumed_tokens == 0) {
            return Err(BrokerError::Protocol(
                "hit chain key must have non-zero consumed_tokens".to_string(),
            ));
        }
        if self.skip_leading_pages > MAX_PAGE_COUNT || self.restore_pages > MAX_PAGE_COUNT {
            return Err(BrokerError::Protocol(format!(
                "hit skip/restore pages ({}, {}) exceed limit {MAX_PAGE_COUNT}",
                self.skip_leading_pages, self.restore_pages
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BrokerResponse {
    HelloAck {
        protocol_version: u32,
        pool_name: String,
        committed_records: usize,
        loaded_from_compact_catalog: bool,
    },
    LookupResult {
        hit: Option<BrokerHit>,
    },
    PutAck {
        stored: bool,
        file_len: u64,
    },
    GetAck {
        page_count: usize,
        page_bytes: usize,
        row_bytes: usize,
    },
    StatsResult {
        pool_name: String,
        namespaces: usize,
        committed_records: usize,
        used_bytes: u64,
        limit_bytes: u64,
    },
    ShutdownAck,
    Error {
        message: String,
    },
}

/// Checked geometry byte totals, bounded to a single wire frame.
pub(crate) fn geometry_byte_sizes(geometry: &CacheGeometry) -> Result<(u64, u64), BrokerError> {
    let mut per_rank_page = 0u64;
    for plane in &geometry.planes {
        per_rank_page = per_rank_page
            .checked_add(plane.unit_bytes)
            .ok_or_else(|| BrokerError::Protocol("geometry page byte size overflow".to_string()))?;
    }
    let page_bytes = per_rank_page
        .checked_mul(u64::from(geometry.ranks))
        .ok_or_else(|| BrokerError::Protocol("geometry page byte size overflow".to_string()))?;
    let row_bytes = geometry
        .row_bytes
        .checked_mul(u64::from(geometry.ranks))
        .ok_or_else(|| BrokerError::Protocol("geometry row byte size overflow".to_string()))?;
    let limit = MAX_BLOB_FRAME_BYTES as u64;
    if page_bytes == 0 || page_bytes > limit {
        return Err(BrokerError::Protocol(format!(
            "geometry page size {page_bytes} is outside 1..={limit}"
        )));
    }
    if row_bytes == 0 || row_bytes > limit {
        return Err(BrokerError::Protocol(format!(
            "geometry row size {row_bytes} is outside 1..={limit}"
        )));
    }
    Ok((page_bytes, row_bytes))
}

fn allocate_frame(len: usize, kind: &str) -> Result<Vec<u8>, BrokerError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| {
        BrokerError::Protocol(format!("{kind} frame allocation of {len} bytes failed"))
    })?;
    buf.resize(len, 0);
    Ok(buf)
}

/// Read exactly `buf.len()` bytes, transparently retrying `EINTR` and short reads.
/// Returns `Ok(false)` only on a clean EOF before any byte was read.
fn read_exact_or_eof<R: Read>(
    r: &mut R,
    buf: &mut [u8],
    op: &'static str,
) -> Result<bool, BrokerError> {
    let mut filled = 0usize;
    while filled < buf.len() {
        match r.read(&mut buf[filled..]) {
            Ok(0) => {
                if filled == 0 {
                    return Ok(false);
                }
                return Err(BrokerError::io(
                    op,
                    io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("short read: {filled} of {} bytes", buf.len()),
                    ),
                ));
            }
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(BrokerError::io(op, e)),
        }
    }
    Ok(true)
}

fn read_exact_required<R: Read>(
    r: &mut R,
    buf: &mut [u8],
    op: &'static str,
) -> Result<(), BrokerError> {
    if read_exact_or_eof(r, buf, op)? {
        Ok(())
    } else {
        Err(BrokerError::io(
            op,
            io::Error::new(io::ErrorKind::UnexpectedEof, "unexpected EOF"),
        ))
    }
}

fn write_all_retry<W: Write>(
    w: &mut W,
    mut buf: &[u8],
    op: &'static str,
) -> Result<(), BrokerError> {
    while !buf.is_empty() {
        match w.write(buf) {
            Ok(0) => {
                return Err(BrokerError::io(
                    op,
                    io::Error::new(io::ErrorKind::WriteZero, "failed to write whole frame"),
                ));
            }
            Ok(n) => buf = &buf[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(BrokerError::io(op, e)),
        }
    }
    Ok(())
}

fn flush_retry<W: Write>(w: &mut W, op: &'static str) -> Result<(), BrokerError> {
    loop {
        match w.flush() {
            Ok(()) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(BrokerError::io(op, e)),
        }
    }
}

/// Write a length-prefixed JSON control message.
pub fn write_control<T: Serialize, W: Write>(w: &mut W, msg: &T) -> Result<(), BrokerError> {
    let json = serde_json::to_vec(msg)?;
    if json.is_empty() || json.len() > MAX_CONTROL_FRAME_BYTES {
        return Err(BrokerError::Protocol(format!(
            "control frame {} bytes is outside 1..={MAX_CONTROL_FRAME_BYTES}",
            json.len()
        )));
    }
    let len_u32 = u32::try_from(json.len()).map_err(|_| {
        BrokerError::Protocol(format!("control frame length {} exceeds u32", json.len()))
    })?;
    write_all_retry(w, &len_u32.to_le_bytes(), "write control len")?;
    write_all_retry(w, &json, "write control body")?;
    flush_retry(w, "flush control")?;
    Ok(())
}

/// Read a length-prefixed JSON control message. Returns `Ok(None)` on clean EOF.
pub fn read_control<T: for<'de> Deserialize<'de>, R: Read>(
    r: &mut R,
) -> Result<Option<T>, BrokerError> {
    let mut len_buf = [0u8; 4];
    if !read_exact_or_eof(r, &mut len_buf, "read control len")? {
        return Ok(None);
    }
    let len_u32 = u32::from_le_bytes(len_buf);
    let len = usize::try_from(len_u32)
        .map_err(|_| BrokerError::Protocol(format!("control frame length {len_u32} overflows usize")))?;
    if len == 0 || len > MAX_CONTROL_FRAME_BYTES {
        return Err(BrokerError::Protocol(format!(
            "invalid control frame length {len}"
        )));
    }
    // Bounds were validated before any allocation occurs.
    let mut buf = allocate_frame(len, "control")?;
    read_exact_required(r, &mut buf, "read control body")?;
    let val = serde_json::from_slice(&buf)?;
    Ok(Some(val))
}

/// Write a raw length-prefixed binary payload block.
pub fn write_blob<W: Write>(w: &mut W, bytes: &[u8]) -> Result<(), BrokerError> {
    if bytes.len() > MAX_BLOB_FRAME_BYTES {
        return Err(BrokerError::Protocol(format!(
            "blob frame {} bytes exceeds limit {MAX_BLOB_FRAME_BYTES}",
            bytes.len()
        )));
    }
    let len_u32 = u32::try_from(bytes.len())
        .map_err(|_| BrokerError::Protocol(format!("blob frame length {} exceeds u32", bytes.len())))?;
    write_all_retry(w, &len_u32.to_le_bytes(), "write blob len")?;
    write_all_retry(w, bytes, "write blob body")?;
    flush_retry(w, "flush blob")?;
    Ok(())
}

/// Read a raw length-prefixed binary payload block, rejecting oversized lengths before allocation.
pub fn read_blob<R: Read>(r: &mut R) -> Result<Vec<u8>, BrokerError> {
    let mut len_buf = [0u8; 4];
    read_exact_required(r, &mut len_buf, "read blob len")?;
    let len_u32 = u32::from_le_bytes(len_buf);
    let len = usize::try_from(len_u32)
        .map_err(|_| BrokerError::Protocol(format!("blob frame length {len_u32} overflows usize")))?;
    if len > MAX_BLOB_FRAME_BYTES {
        return Err(BrokerError::Protocol(format!(
            "payload frame length {len} exceeds limit {MAX_BLOB_FRAME_BYTES}"
        )));
    }
    let mut buf = allocate_frame(len, "blob")?;
    read_exact_required(r, &mut buf, "read blob body")?;
    Ok(buf)
}
