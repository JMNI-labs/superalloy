//! `superalloy-crucible`: PyO3 preparation bridge (`superalloy_crucible` Python module).
//!
//! Bridges Python `smelt` preparation with native Rust `quench` (Metal 4 MSL 4.1 compiler &
//! `CaptureBinaries`-only `MTL4Archive`), `ingot` (16 KiB-aligned `.safetensors`, Protobuf
//! `PreparedContract`, Ed25519 `ProtectedCore`), and `flux` (`F_NOCACHE` + `msync` page-cache
//! release), plus `qualification`-gated zero-JIT native replay diagnostics (`ReplaySession`).

pub mod archive;
pub mod arena;
pub mod error;
pub mod export;
#[cfg(feature = "qualification")]
pub mod qualification;
pub mod rebuild;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::PathBuf;

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyList};
use serde_json::Value;

use crate::archive::{compile_mtl4_archive_native, KernelSourceSpec};
use crate::arena::{
    align_up_u64, compute_blockwise_stride, lcm_u64, release_page_cache_paths, ArenaStorageClass,
    PreparationArenaState, PAGE_ALIGN_BYTES, STATE_ALIGN_BYTES, STRIDE_ALIGN_BYTES,
};
use crate::error::CrucibleError;
use crate::export::{
    compute_base_span_metadata_commitment_native, export_ingot_native_slices,
    export_multi_rank_ingot_native_slices, generate_ed25519_keypair_native, verify_ingot_native,
    RankExportInput,
};
use crate::rebuild::inspect_authenticated_weights;
#[cfg(test)]
use crate::export::{export_ingot_native, export_ingot_native_with_speculative};
#[cfg(feature = "qualification")]
use crate::qualification::{
    ReplayArgBindingSpec, ReplayOpSpec, ReplaySession, DEFAULT_POISON_PATTERN_U32,
};

// ============================================================================
// JSON <-> Python conversion helpers
// ============================================================================

fn json_to_py(py: Python<'_>, val: &Value) -> PyResult<Py<PyAny>> {
    match val {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any().unbind())
            } else {
                Ok(py.None())
            }
        }
        Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(Value::Bool(b));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(Value::Number(i.into()));
    }
    if let Ok(u) = obj.extract::<u64>() {
        return Ok(Value::Number(u.into()));
    }
    if let Ok(f) = obj.extract::<f64>() {
        let num = serde_json::Number::from_f64(f).ok_or_else(|| {
            CrucibleError::InvalidArg("non-finite float in speculative parameter".to_string())
        })?;
        return Ok(Value::Number(num));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(Value::String(s));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut map = serde_json::Map::new();
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            map.insert(key, py_to_json(&v)?);
        }
        return Ok(Value::Object(map));
    }
    if let Ok(list) = obj.cast::<PyList>() {
        let mut arr = Vec::with_capacity(list.len());
        for item in list.iter() {
            arr.push(py_to_json(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    if let Ok(seq) = obj.extract::<Vec<u64>>() {
        return Ok(Value::Array(
            seq.into_iter().map(|n| Value::Number(n.into())).collect(),
        ));
    }
    Err(CrucibleError::InvalidArg(
        "unsupported Python value type for JSON conversion".to_string(),
    )
    .into())
}

fn serialize_to_py<T: serde::Serialize>(py: Python<'_>, value: &T) -> PyResult<Py<PyAny>> {
    let json_val = serde_json::to_value(value).map_err(CrucibleError::from)?;
    json_to_py(py, &json_val)
}

fn extract_kernel_source(obj: &Bound<'_, PyDict>) -> PyResult<KernelSourceSpec> {
    let name: String = obj
        .get_item("name")?
        .ok_or_else(|| CrucibleError::InvalidArg("kernel source dict missing `name`".to_string()))?
        .extract()?;
    let label: String = match obj.get_item("label")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => name.clone(),
    };
    let source_utf8: String = obj
        .get_item("source_utf8")?
        .ok_or_else(|| {
            CrucibleError::InvalidArg(format!("kernel `{name}` missing `source_utf8`"))
        })?
        .extract()?;
    let include_dir: Option<PathBuf> = match obj.get_item("include_dir")? {
        Some(v) if !v.is_none() => {
            let s: String = v.extract()?;
            if s.is_empty() {
                None
            } else {
                Some(PathBuf::from(s))
            }
        }
        _ => None,
    };
    let req_threads_x: u32 = match obj.get_item("req_threads_x")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let support_icb: bool = match obj.get_item("support_icb")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => false,
    };
    Ok(KernelSourceSpec {
        name,
        label,
        source_utf8,
        include_dir,
        req_threads_x,
        support_icb,
    })
}

#[cfg(feature = "qualification")]
fn extract_replay_op(obj: &Bound<'_, PyDict>) -> PyResult<ReplayOpSpec> {
    let op_type: String = match obj.get_item("op_type")? {
        Some(v) if !v.is_none() => {
            if let Ok(s) = v.extract::<String>() {
                s
            } else if let Ok(n) = v.extract::<u32>() {
                n.to_string()
            } else {
                return Err(CrucibleError::InvalidArg("invalid `op_type`".to_string()).into());
            }
        }
        _ => "compute_dispatch".to_string(),
    };
    let pipeline_idx: Option<u32> = match obj.get_item("pipeline_idx")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let pipeline_label: Option<String> = match obj.get_item("pipeline_label")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => match obj.get_item("label")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        },
    };
    let grid: [u32; 3] = match obj.get_item("grid")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => [1, 1, 1],
    };
    let tg: [u32; 3] = match obj.get_item("tg")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => [1, 1, 1],
    };
    let tg_mem_bytes: u32 = match obj.get_item("tg_mem_bytes")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let barrier_before: String = match obj.get_item("barrier_before")? {
        Some(v) if !v.is_none() => {
            if let Ok(s) = v.extract::<String>() {
                s
            } else if let Ok(n) = v.extract::<u32>() {
                n.to_string()
            } else {
                "none".to_string()
            }
        }
        _ => "none".to_string(),
    };
    let mut bindings = Vec::new();
    if let Some(b_any) = obj.get_item("bindings")? {
        if !b_any.is_none() {
            let b_list = b_any.cast::<PyList>()?;
            for item in b_list.iter() {
                let bd = item.cast::<PyDict>()?;
                let slot: u8 = bd
                    .get_item("slot")?
                    .ok_or_else(|| CrucibleError::InvalidArg("binding missing `slot`".to_string()))?
                    .extract()?;
                let allocation_id: u32 = bd
                    .get_item("allocation_id")?
                    .ok_or_else(|| {
                        CrucibleError::InvalidArg("binding missing `allocation_id`".to_string())
                    })?
                    .extract()?;
                let byte_offset: u64 = match bd.get_item("byte_offset")? {
                    Some(v) if !v.is_none() => v.extract()?,
                    _ => 0,
                };
                bindings.push(ReplayArgBindingSpec {
                    slot,
                    allocation_id,
                    byte_offset,
                });
            }
        }
    }
    let indirect_allocation_id: Option<u32> = match obj.get_item("indirect_allocation_id")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let indirect_offset: u64 = match obj.get_item("indirect_offset")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let src_allocation_id: Option<u32> = match obj.get_item("src_allocation_id")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let src_offset: u32 = match obj.get_item("src_offset")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let dst_allocation_id: Option<u32> = match obj.get_item("dst_allocation_id")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let dst_offset: u32 = match obj.get_item("dst_offset")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let nbytes: u32 = match obj.get_item("nbytes")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let fill_value: u8 = match obj.get_item("fill_value")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    Ok(ReplayOpSpec {
        op_type,
        pipeline_idx,
        pipeline_label,
        grid,
        tg,
        tg_mem_bytes,
        barrier_before,
        bindings,
        indirect_allocation_id,
        indirect_offset,
        src_allocation_id,
        src_offset,
        dst_allocation_id,
        dst_offset,
        nbytes,
        fill_value,
    })
}

// ============================================================================
// Exposed Python functions & classes
// ============================================================================

/// Compile preprocessed MSL 4.1 kernel sources into a fat `[air64 + applegpu]`
/// `.mtl4archive` via `QuenchCompiler` (`CaptureBinaries = 2` ONLY) and return
/// byte sizes, 4 MiB zstd chunk SHA-256 digests, and per-PSO compile timings.
#[pyfunction]
fn compile_mtl4_archive(
    py: Python<'_>,
    sources: Vec<Bound<'_, PyDict>>,
    output_archive_path: String,
) -> PyResult<Py<PyAny>> {
    let mut specs = Vec::with_capacity(sources.len());
    for dict in &sources {
        specs.push(extract_kernel_source(dict)?);
    }
    let out_path = PathBuf::from(output_archive_path);
    let report = py.detach(|| compile_mtl4_archive_native(&specs, &out_path))?;
    serialize_to_py(py, &report)
}

/// Convert `smelt`'s contract JSON into `superalloy-ingot`'s Protobuf `PreparedContract`,
/// validate all structural invariants, write 16 KiB-aligned `.safetensors` (`directory` or
/// `packed` form) with embedded zstd-chunked `MTL4Archive`, optional `SerializedProgramBundle`
/// (`ExecutableKind::Program`), and optional SHA-256 authenticated `FrontendAsset`s, sign with
/// Ed25519 `ProtectedCore`, and return exact digest & path metadata.
/// Raw read-only slice backed by a pinned `PyBuffer<u8>` or owned `Vec<u8>` that outlives
/// `py.detach(...)` during `export_ingot`.
/// Read-only kernel-enforced `PROT_READ | MAP_PRIVATE` file mapping (`munmap` on drop).
/// Backed by a spill file opened `O_RDONLY` with `F_NOCACHE` and immediately closed after `mmap`.
struct ReadOnlyFileMmap {
    ptr: *const u8,
    len: usize,
}

impl ReadOnlyFileMmap {
    fn open(path: &std::path::Path) -> PyResult<Self> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path).map_err(|source| CrucibleError::Io {
            op: "open payload file",
            source,
        })?;
        let meta = file.metadata().map_err(|source| CrucibleError::Io {
            op: "stat payload file",
            source,
        })?;
        let len = usize::try_from(meta.len()).map_err(|_| {
            CrucibleError::InvalidArg(format!("payload file `{}` exceeds usize", path.display()))
        })?;
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
            });
        }
        let fd = file.as_raw_fd();
        #[cfg(target_os = "macos")]
        unsafe {
            let _ = libc::fcntl(fd, libc::F_NOCACHE, 1);
        }
        let mapped = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            let source = std::io::Error::last_os_error();
            return Err(CrucibleError::Io {
                op: "mmap payload file",
                source,
            }
            .into());
        }
        unsafe {
            let _ = libc::madvise(mapped, len, libc::MADV_SEQUENTIAL);
        }
        // `file` closes here; POSIX guarantees the mapping remains valid until `munmap`.
        Ok(Self {
            ptr: mapped as *const u8,
            len,
        })
    }
}

impl Drop for ReadOnlyFileMmap {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe {
                let _ = libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Payload byte backing while the GIL is released via `py.detach`:
/// - Strictly immutable `PyBytes` objects are borrowed zero-copy behind a pinned `PyBuffer<u8>`.
/// - `os.PathLike` (e.g. `pathlib.Path`) spill files are mapped read-only via `ReadOnlyFileMmap`
///   (`PROT_READ | MAP_PRIVATE`, `F_NOCACHE`, `MADV_SEQUENTIAL`) so multi-10 GiB exports stay
///   zero-copy and 0-swap without borrowing any mutable Python buffer across `py.detach`.
/// - All other Python buffers (including `bytearray`, `memoryview`, `numpy.ndarray`) are safely
///   copied into `PinnedBytes::Owned` BEFORE releasing the GIL.
enum PinnedBytes {
    Borrowed { ptr: *const u8, len: usize },
    Mapped(ReadOnlyFileMmap),
    Owned(Vec<u8>),
}

// SAFETY: `Borrowed` points exclusively into an immutable `PyBytes` buffer pinned on the caller's
// stack for the entire duration of `py.detach(...)`; `Mapped` is a kernel `PROT_READ` mapping
// owned by `ReadOnlyFileMmap`; `Owned` is uniquely owned.
unsafe impl Send for PinnedBytes {}
unsafe impl Sync for PinnedBytes {}

impl PinnedBytes {
    #[inline]
    unsafe fn as_cow(&self) -> Cow<'_, [u8]> {
        match self {
            PinnedBytes::Borrowed { ptr, len } => {
                if *len == 0 {
                    Cow::Borrowed(&[])
                } else {
                    // SAFETY: Backing immutable `PyBytes` `PyBuffer<u8>` stays pinned & unmodified.
                    Cow::Borrowed(unsafe { std::slice::from_raw_parts(*ptr, *len) })
                }
            }
            PinnedBytes::Mapped(m) => {
                if m.len == 0 {
                    Cow::Borrowed(&[])
                } else {
                    // SAFETY: `ReadOnlyFileMmap` owns a valid `PROT_READ` mapping for `&self`.
                    Cow::Borrowed(unsafe { std::slice::from_raw_parts(m.ptr, m.len) })
                }
            }
            PinnedBytes::Owned(v) => Cow::Borrowed(v.as_slice()),
        }
    }
}

fn pin_py_bytes_dict(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    pinned_bufs: &mut Vec<PyBuffer<u8>>,
) -> PyResult<BTreeMap<String, PinnedBytes>> {
    let mut map: BTreeMap<String, PinnedBytes> = BTreeMap::new();
    for (k, v) in dict.iter() {
        let name: String = k.extract()?;
        let mut pinned_one: Option<PyBuffer<u8>> = None;
        let pinned_bytes = pin_single_py_bytes(py, &v, &mut pinned_one)?;
        if let Some(buf) = pinned_one {
            pinned_bufs.push(buf);
        }
        map.insert(name, pinned_bytes);
    }
    Ok(map)
}

#[pyfunction]
#[pyo3(signature = (contract_json, payloads, archive_path, output_path, output_format, signing_key_hex=None, publisher_id=None, program_bundle_json=None, frontend_assets=None, speculative=None))]
#[allow(clippy::too_many_arguments)]
fn export_ingot(
    py: Python<'_>,
    contract_json: String,
    payloads: &Bound<'_, PyDict>,
    archive_path: Option<String>,
    output_path: String,
    output_format: String,
    signing_key_hex: Option<String>,
    publisher_id: Option<String>,
    program_bundle_json: Option<String>,
    frontend_assets: Option<&Bound<'_, PyDict>>,
    speculative: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    // Pin read-only Python buffers zero-copy (`bytes` / read-only `memoryview`) and copy writable
    // buffers (`bytearray` / writable `memoryview`) before releasing the GIL.
    let mut pinned_bufs: Vec<PyBuffer<u8>> = Vec::with_capacity(payloads.len());
    let payload_entries = pin_py_bytes_dict(py, payloads, &mut pinned_bufs)?;

    let asset_entries: Option<BTreeMap<String, PinnedBytes>> = match frontend_assets {
        Some(adict) => {
            let m = pin_py_bytes_dict(py, adict, &mut pinned_bufs)?;
            if m.is_empty() { None } else { Some(m) }
        }
        None => None,
    };
    let speculative_json: Option<String> = match speculative {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if let Ok(s) = obj.extract::<String>() {
                Some(s)
            } else {
                let val = py_to_json(obj)?;
                Some(serde_json::to_string(&val).map_err(CrucibleError::from)?)
            }
        }
    };
    let arch_path = archive_path.map(PathBuf::from);
    let out_path = PathBuf::from(output_path);
    let report = py.detach(|| {
        // SAFETY: `pinned_bufs` and `payload_entries`/`asset_entries` remain alive and unmodified
        // until after `py.detach` returns.
        let payload_cows: BTreeMap<String, Cow<'_, [u8]>> = payload_entries
            .iter()
            .map(|(k, pb)| (k.clone(), unsafe { pb.as_cow() }))
            .collect();
        let payload_slices: BTreeMap<String, &[u8]> = payload_cows
            .iter()
            .map(|(k, c)| (k.clone(), c.as_ref()))
            .collect();
        let asset_cows: Option<BTreeMap<String, Cow<'_, [u8]>>> = asset_entries.as_ref().map(|m| {
            m.iter()
                .map(|(k, pb)| (k.clone(), unsafe { pb.as_cow() }))
                .collect()
        });
        let asset_slices: Option<BTreeMap<String, &[u8]>> = asset_cows.as_ref().map(|m| {
            m.iter()
                .map(|(k, c)| (k.clone(), c.as_ref()))
                .collect()
        });
        export_ingot_native_slices(
            &contract_json,
            &payload_slices,
            arch_path.as_deref(),
            &out_path,
            &output_format,
            signing_key_hex.as_deref(),
            publisher_id.as_deref(),
            program_bundle_json.as_deref(),
            asset_slices.as_ref(),
            speculative_json.as_deref(),
        )
    })?;
    drop(pinned_bufs);
    serialize_to_py(py, &report)
}

/// Export a multi-rank TP (`tensor_parallel = N`) signed `ingot` container with per-rank
/// sharded payloads, shared/deduplicated replicated payloads, per-rank archives, and
/// `SerializedProgramBundle`s containing `SymbolicOp::Collective` boundaries.
#[pyfunction]
#[pyo3(signature = (contract_json, ranks, output_path, output_format, signing_key_hex=None, publisher_id=None, frontend_assets=None, speculative=None))]
#[allow(clippy::too_many_arguments)]
fn export_multi_rank_ingot(
    py: Python<'_>,
    contract_json: String,
    ranks: &Bound<'_, PyList>,
    output_path: String,
    output_format: String,
    signing_key_hex: Option<String>,
    publisher_id: Option<String>,
    frontend_assets: Option<&Bound<'_, PyDict>>,
    speculative: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    struct OwnedRankSpec {
        rank: u32,
        contract_json: Option<String>,
        payloads: BTreeMap<String, PinnedBytes>,
        archive_path: Option<PathBuf>,
        program_bundle_json: Option<String>,
    }

    let mut pinned_bufs: Vec<PyBuffer<u8>> = Vec::new();
    let mut owned_ranks: Vec<OwnedRankSpec> = Vec::with_capacity(ranks.len());

    for (idx, item) in ranks.iter().enumerate() {
        let rdict = item.cast::<PyDict>().map_err(|_| {
            CrucibleError::InvalidArg(format!("ranks[{idx}] must be a dict"))
        })?;
        let rank: u32 = match rdict.get_item("rank")? {
            Some(v) => v.extract()?,
            None => idx as u32,
        };
        let rank_contract_json: Option<String> = match rdict.get_item("contract_json")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        let payload_obj = rdict.get_item("payloads")?.ok_or_else(|| {
            CrucibleError::InvalidArg(format!("ranks[{idx}] missing `payloads` dict"))
        })?;
        let payload_dict = payload_obj.cast::<PyDict>().map_err(|_| {
            CrucibleError::InvalidArg(format!("ranks[{idx}].payloads must be a dict"))
        })?;
        let payloads = pin_py_bytes_dict(py, payload_dict, &mut pinned_bufs)?;
        let archive_path: Option<PathBuf> = match rdict.get_item("archive_path")? {
            Some(v) if !v.is_none() => Some(PathBuf::from(v.extract::<String>()?)),
            _ => None,
        };
        let program_bundle_json: Option<String> = match rdict.get_item("program_bundle_json")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        };
        owned_ranks.push(OwnedRankSpec {
            rank,
            contract_json: rank_contract_json,
            payloads,
            archive_path,
            program_bundle_json,
        });
    }

    let asset_entries: Option<BTreeMap<String, PinnedBytes>> = match frontend_assets {
        Some(adict) => {
            let m = pin_py_bytes_dict(py, adict, &mut pinned_bufs)?;
            if m.is_empty() { None } else { Some(m) }
        }
        None => None,
    };
    let speculative_json: Option<String> = match speculative {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if let Ok(s) = obj.extract::<String>() {
                Some(s)
            } else {
                let val = py_to_json(obj)?;
                Some(serde_json::to_string(&val).map_err(CrucibleError::from)?)
            }
        }
    };

    let out_path = PathBuf::from(output_path);
    let report = py.detach(|| {
        let rank_cows: Vec<BTreeMap<String, Cow<'_, [u8]>>> = owned_ranks
            .iter()
            .map(|r| {
                r.payloads
                    .iter()
                    .map(|(k, pb)| (k.clone(), unsafe { pb.as_cow() }))
                    .collect()
            })
            .collect();
        let rank_inputs: Vec<RankExportInput<'_>> = owned_ranks
            .iter()
            .zip(rank_cows.iter())
            .map(|(r, cows)| RankExportInput {
                rank: r.rank,
                contract_json: r.contract_json.as_deref(),
                payloads: cows.iter().map(|(k, c)| (k.clone(), c.as_ref())).collect(),
                archive_path: r.archive_path.as_deref(),
                program_bundle_json: r.program_bundle_json.as_deref(),
            })
            .collect();
        let asset_cows: Option<BTreeMap<String, Cow<'_, [u8]>>> = asset_entries.as_ref().map(|m| {
            m.iter()
                .map(|(k, pb)| (k.clone(), unsafe { pb.as_cow() }))
                .collect()
        });
        let asset_slices: Option<BTreeMap<String, &[u8]>> = asset_cows.as_ref().map(|m| {
            m.iter()
                .map(|(k, c)| (k.clone(), c.as_ref()))
                .collect()
        });
        export_multi_rank_ingot_native_slices(
            &contract_json,
            &rank_inputs,
            &out_path,
            &output_format,
            signing_key_hex.as_deref(),
            publisher_id.as_deref(),
            asset_slices.as_ref(),
            speculative_json.as_deref(),
        )
    })?;
    drop(pinned_bufs);
    serialize_to_py(py, &report)
}

/// Open and strictly validate an exported `ingot` via `superalloy-ingot` (16 KiB alignment,
/// `PreparedContract::validate()`, payload SHA-256 digests, executable chunk authentication,
/// optional Ed25519 signature verification, and `inspect_json` report).
#[pyfunction]
#[pyo3(signature = (ingot_path, public_key_hex=None))]
fn verify_ingot(
    py: Python<'_>,
    ingot_path: String,
    public_key_hex: Option<String>,
) -> PyResult<Py<PyAny>> {
    let path = PathBuf::from(ingot_path);
    let report = py.detach(|| verify_ingot_native(&path, public_key_hex.as_deref()))?;
    json_to_py(py, &report)
}

/// Authenticated `PreparedWeightCatalog` inspection: verify an exported `ingot` against an
/// offline `publisher.json` trust store (or explicit dev mode), verify payload SHA-256
/// digests, and return lazy weight-slice descriptors for every `PersistentWeights` allocation.
#[pyfunction]
#[pyo3(signature = (ingot_dir, trust_store_path=None, verify_payload_hashes=true, allow_untrusted_dev=false))]
fn inspect_ingot_weights(
    py: Python<'_>,
    ingot_dir: String,
    trust_store_path: Option<String>,
    verify_payload_hashes: bool,
    allow_untrusted_dev: bool,
) -> PyResult<Py<PyAny>> {
    let path = PathBuf::from(ingot_dir);
    let trust_path = trust_store_path.map(PathBuf::from);
    let catalog = py.detach(|| {
        inspect_authenticated_weights(
            &path,
            trust_path.as_deref(),
            verify_payload_hashes,
            allow_untrusted_dev,
        )
    })?;
    let mut val = serde_json::to_value(&catalog).map_err(CrucibleError::from)?;
    if let Some(map) = val.as_object_mut() {
        map.insert(
            "signature_verified".to_string(),
            Value::Bool(catalog.signer_fingerprint_hex.is_some()),
        );
        map.insert(
            "payload_hashes_verified".to_string(),
            Value::Bool(verify_payload_hashes),
        );
    }
    json_to_py(py, &val)
}

/// Generate a fresh Ed25519 keypair returning `(signing_key_hex, verifying_key_hex)`.
#[pyfunction]
fn generate_ed25519_keypair() -> PyResult<(String, String)> {
    Ok(generate_ed25519_keypair_native()?)
}

/// Release clean OS file-backed page cache for all specified paths via `superalloy-flux`.
#[pyfunction]
fn release_page_cache(py: Python<'_>, paths: Vec<String>) -> PyResult<Py<PyAny>> {
    let path_bufs: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    let report = py.detach(|| release_page_cache_paths(&path_bufs))?;
    serialize_to_py(py, &report)
}

fn ple_header_to_py(
    py: Python<'_>,
    hdr: &superalloy_ingot::PleHeader,
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("version", hdr.version)?;
    dict.set_item("rows", hdr.rows)?;
    dict.set_item("row_bytes", hdr.row_bytes)?;
    dict.set_item("data_offset", hdr.data_offset)?;
    dict.set_item("sha256", hex::encode(hdr.sha256))?;
    Ok(dict.into_any().unbind())
}

fn suple002_header_to_py(
    py: Python<'_>,
    hdr: &superalloy_ingot::Suple002Header,
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("version", hdr.version)?;
    dict.set_item("codec_id", hdr.codec as u32)?;
    dict.set_item("codec", hdr.codec.as_str())?;
    dict.set_item("num_rows", hdr.num_rows)?;
    dict.set_item("row_elems", hdr.row_elems)?;
    dict.set_item("rows_per_block", hdr.rows_per_block)?;
    dict.set_item("row_bytes", hdr.row_bytes)?;
    dict.set_item("num_blocks", hdr.num_blocks)?;
    dict.set_item("lut_offset", hdr.lut_offset)?;
    dict.set_item("lut_bytes", hdr.lut_bytes)?;
    dict.set_item("offsets_offset", hdr.offsets_offset)?;
    dict.set_item("data_offset", hdr.data_offset)?;
    dict.set_item("payload_bytes", hdr.payload_bytes)?;
    dict.set_item("flags", hdr.flags)?;
    dict.set_item("max_block_bytes", hdr.max_block_bytes)?;
    dict.set_item("sha256", hex::encode(hdr.sha256))?;
    Ok(dict.into_any().unbind())
}

fn parse_suple002_codec_arg(codec: &Bound<'_, PyAny>) -> PyResult<superalloy_ingot::Suple002Codec> {
    if let Ok(raw_id) = codec.extract::<u32>() {
        return superalloy_ingot::Suple002Codec::from_u32(raw_id)
            .map_err(|e| CrucibleError::from(e).into());
    }
    if let Ok(name) = codec.extract::<String>() {
        return superalloy_ingot::Suple002Codec::from_name(&name)
            .map_err(|e| CrucibleError::from(e).into());
    }
    Err(CrucibleError::InvalidArg(
        "SUPLE002 codec must be an integer codec_id (0..=8) or codec name string".to_string(),
    )
    .into())
}

fn pin_single_py_bytes(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    pinned: &mut Option<PyBuffer<u8>>,
) -> PyResult<PinnedBytes> {
    if let Ok(py_bytes) = obj.cast::<PyBytes>() {
        let buf = PyBuffer::<u8>::get(py_bytes.as_any())?;
        let len = buf.len_bytes();
        let ptr = if len == 0 {
            std::ptr::NonNull::<u8>::dangling().as_ptr()
        } else {
            buf.buf_ptr() as *const u8
        };
        *pinned = Some(buf);
        return Ok(PinnedBytes::Borrowed { ptr, len });
    }
    if obj.hasattr("__fspath__")? {
        let fspath_obj = obj.call_method0("__fspath__")?;
        let path_str: String = fspath_obj.extract()?;
        let mapped = ReadOnlyFileMmap::open(std::path::Path::new(&path_str))?;
        return Ok(PinnedBytes::Mapped(mapped));
    }
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        if buf.is_c_contiguous() && buf.item_size() == 1 {
            let copied = buf.to_vec(py)?;
            return Ok(PinnedBytes::Owned(copied));
        }
    }
    let bytes: Vec<u8> = obj.extract()?;
    Ok(PinnedBytes::Owned(bytes))
}

/// Write a 16 KiB-aligned `SUPLE001` `.ple` shard directly via `F_NOCACHE` (`DirectFile`)
/// with zero-copy read-only Python buffer borrowing and SHA-256 commitment.
#[pyfunction]
fn write_ple_shard(
    py: Python<'_>,
    path: String,
    rows: u64,
    row_bytes: usize,
    payload: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let mut pinned: Option<PyBuffer<u8>> = None;
    let data = pin_single_py_bytes(py, payload, &mut pinned)?;
    let path_buf = PathBuf::from(path);
    let hdr = py.detach(|| {
        // SAFETY: `pinned` stays alive until after `py.detach` returns.
        let cow = unsafe { data.as_cow() };
        superalloy_ingot::write_ple_shard(&path_buf, rows, row_bytes, cow.as_ref())
            .map_err(CrucibleError::from)
    })?;
    drop(pinned);
    ple_header_to_py(py, &hdr)
}

/// Chunked O(1)-RAM streaming writer for multi-100 GiB 16 KiB-aligned `SUPLE001` `.ple` shards.
#[pyclass(name = "PleShardWriter")]
pub struct PyPleShardWriter {
    inner: Option<superalloy_ingot::PleShardWriter>,
}

#[pymethods]
impl PyPleShardWriter {
    #[new]
    fn new(path: String, rows: u64, row_bytes: u64) -> PyResult<Self> {
        let writer = superalloy_ingot::PleShardWriter::create(path, rows, row_bytes)
            .map_err(CrucibleError::from)?;
        Ok(Self {
            inner: Some(writer),
        })
    }

    fn write_chunk(&mut self, py: Python<'_>, chunk: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut pinned: Option<PyBuffer<u8>> = None;
        let data = pin_single_py_bytes(py, chunk, &mut pinned)?;
        let writer = self.inner.as_mut().ok_or_else(|| {
            CrucibleError::InvalidArg("PleShardWriter already finished".to_string())
        })?;
        py.detach(|| {
            // SAFETY: `pinned` stays alive until after `py.detach` returns.
            let cow = unsafe { data.as_cow() };
            writer.write_chunk(cow.as_ref()).map_err(CrucibleError::from)
        })?;
        drop(pinned);
        Ok(())
    }

    fn bytes_written(&self) -> PyResult<u64> {
        let writer = self.inner.as_ref().ok_or_else(|| {
            CrucibleError::InvalidArg("PleShardWriter already finished".to_string())
        })?;
        Ok(writer.bytes_written())
    }

    fn expected_bytes(&self) -> PyResult<u64> {
        let writer = self.inner.as_ref().ok_or_else(|| {
            CrucibleError::InvalidArg("PleShardWriter already finished".to_string())
        })?;
        Ok(writer.expected_bytes())
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let writer = self.inner.take().ok_or_else(|| {
            CrucibleError::InvalidArg("PleShardWriter already finished".to_string())
        })?;
        let hdr = py.detach(|| writer.finish().map_err(CrucibleError::from))?;
        ple_header_to_py(py, &hdr)
    }
}

/// Write a 16 KiB-aligned `SUPLE002` compressed `.ple` shard directly via `F_NOCACHE`
/// (`DirectFile`) from pre-encoded LUT, `u64` little-endian `block_offsets`, and compressed slab.
/// Parse `block_offsets` from either a bytes-like buffer (`bytes`, `bytearray`, `memoryview` of
/// little-endian `u64` entries) or a Python sequence of integers (`list[int]`, `tuple[int, ...]`).
///
/// Buffer-protocol objects MUST be checked before `extract::<Vec<u64>>()`, because PyO3 iterates
/// `bytes`/`bytearray`/`memoryview` as sequences of single-byte `u8` integers.
fn parse_u64_offsets(py: Python<'_>, block_offsets: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    if let Ok(buf) = PyBuffer::<u8>::get(block_offsets) {
        let len = buf.len_bytes();
        if len % 8 != 0 {
            return Err(CrucibleError::InvalidArg(
                "block_offsets bytes length must be a multiple of 8".to_string(),
            )
            .into());
        }
        let mut raw = vec![0u8; len];
        buf.copy_to_slice(py, &mut raw).map_err(|e| {
            CrucibleError::InvalidArg(format!("failed to read block_offsets buffer: {e}"))
        })?;
        let v: Vec<u64> = raw
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        return Ok(v);
    }
    block_offsets.extract::<Vec<u64>>().map_err(|_| {
        CrucibleError::InvalidArg(
            "block_offsets must be a bytes-like LE u64 buffer or a sequence of u64 integers"
                .to_string(),
        )
        .into()
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn write_suple002_shard(
    py: Python<'_>,
    path: String,
    codec: &Bound<'_, PyAny>,
    num_rows: u64,
    row_elems: u32,
    rows_per_block: u32,
    row_bytes: u64,
    lut: &Bound<'_, PyAny>,
    block_offsets: &Bound<'_, PyAny>,
    payload: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let codec_enum = parse_suple002_codec_arg(codec)?;
    let mut pinned_lut: Option<PyBuffer<u8>> = None;
    let mut pinned_pay: Option<PyBuffer<u8>> = None;
    let lut_data = pin_single_py_bytes(py, lut, &mut pinned_lut)?;
    let pay_data = pin_single_py_bytes(py, payload, &mut pinned_pay)?;
    let offsets_vec = parse_u64_offsets(py, block_offsets)?;
    let path_buf = PathBuf::from(path);
    let hdr = py.detach(|| {
        // SAFETY: `pinned_lut` and `pinned_pay` stay alive until after `py.detach` returns.
        let lut_cow = unsafe { lut_data.as_cow() };
        let pay_cow = unsafe { pay_data.as_cow() };
        superalloy_ingot::write_suple002_from_encoded(
            &path_buf,
            codec_enum,
            num_rows,
            row_elems,
            rows_per_block,
            row_bytes,
            lut_cow.as_ref(),
            &offsets_vec,
            pay_cow.as_ref(),
        )
        .map_err(CrucibleError::from)
    })?;
    drop(pinned_lut);
    drop(pinned_pay);
    suple002_header_to_py(py, &hdr)
}

/// Encode raw logical rows (`num_rows * row_bytes`) using a `SUPLE002` lossless codec and write
/// a 16 KiB-aligned `SUPLE002` `.ple` shard directly via `F_NOCACHE`.
#[pyfunction]
fn write_suple002_compressed_shard(
    py: Python<'_>,
    path: String,
    codec: &Bound<'_, PyAny>,
    num_rows: u64,
    row_elems: u32,
    rows_per_block: u32,
    row_bytes: usize,
    raw_rows: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let codec_enum = parse_suple002_codec_arg(codec)?;
    let mut pinned: Option<PyBuffer<u8>> = None;
    let data = pin_single_py_bytes(py, raw_rows, &mut pinned)?;
    let path_buf = PathBuf::from(path);
    let hdr = py.detach(|| {
        // SAFETY: `pinned` stays alive until after `py.detach` returns.
        let cow = unsafe { data.as_cow() };
        superalloy_ingot::write_suple002_compressed(
            &path_buf,
            codec_enum,
            num_rows,
            row_elems,
            rows_per_block,
            row_bytes,
            cow.as_ref(),
        )
        .map_err(CrucibleError::from)
    })?;
    drop(pinned);
    suple002_header_to_py(py, &hdr)
}

/// Streaming O(1)-RAM block-by-block writer for 16 KiB-aligned `SUPLE002` `.ple` shards.
#[pyclass(name = "Suple002ShardWriter")]
pub struct PySuple002ShardWriter {
    inner: Option<superalloy_ingot::Suple002Writer>,
}

#[pymethods]
impl PySuple002ShardWriter {
    #[new]
    fn new(
        py: Python<'_>,
        path: String,
        codec: &Bound<'_, PyAny>,
        num_rows: u64,
        row_elems: u32,
        rows_per_block: u32,
        row_bytes: u64,
        lut: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let codec_enum = parse_suple002_codec_arg(codec)?;
        let mut pinned_lut: Option<PyBuffer<u8>> = None;
        let lut_data = pin_single_py_bytes(py, lut, &mut pinned_lut)?;
        let writer = py.detach(|| {
            // SAFETY: `pinned_lut` stays alive until after `py.detach` returns.
            let cow = unsafe { lut_data.as_cow() };
            superalloy_ingot::Suple002Writer::create(
                path,
                codec_enum,
                num_rows,
                row_elems,
                rows_per_block,
                row_bytes,
                cow.as_ref(),
            )
            .map_err(CrucibleError::from)
        })?;
        drop(pinned_lut);
        Ok(Self {
            inner: Some(writer),
        })
    }

    fn write_block(&mut self, py: Python<'_>, block_bytes: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut pinned: Option<PyBuffer<u8>> = None;
        let data = pin_single_py_bytes(py, block_bytes, &mut pinned)?;
        let writer = self.inner.as_mut().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002ShardWriter already finished".to_string())
        })?;
        py.detach(|| {
            // SAFETY: `pinned` stays alive until after `py.detach` returns.
            let cow = unsafe { data.as_cow() };
            writer.write_block(cow.as_ref()).map_err(CrucibleError::from)
        })?;
        drop(pinned);
        Ok(())
    }

    fn write_encoded_chunk(
        &mut self,
        py: Python<'_>,
        payload: &Bound<'_, PyAny>,
        rel_offsets: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let mut pinned_pay: Option<PyBuffer<u8>> = None;
        let pay_data = pin_single_py_bytes(py, payload, &mut pinned_pay)?;
        let offsets_vec = parse_u64_offsets(py, rel_offsets)?;
        let writer = self.inner.as_mut().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002ShardWriter already finished".to_string())
        })?;
        py.detach(|| {
            // SAFETY: `pinned_pay` stays alive until after `py.detach` returns.
            let cow = unsafe { pay_data.as_cow() };
            writer
                .write_encoded_chunk(cow.as_ref(), &offsets_vec)
                .map_err(CrucibleError::from)
        })?;
        drop(pinned_pay);
        Ok(())
    }

    fn blocks_written(&self) -> PyResult<u64> {
        let writer = self.inner.as_ref().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002ShardWriter already finished".to_string())
        })?;
        Ok(writer.blocks_written())
    }

    fn num_blocks(&self) -> PyResult<u64> {
        let writer = self.inner.as_ref().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002ShardWriter already finished".to_string())
        })?;
        Ok(writer.num_blocks())
    }

    fn payload_bytes_written(&self) -> PyResult<u64> {
        let writer = self.inner.as_ref().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002ShardWriter already finished".to_string())
        })?;
        Ok(writer.payload_bytes_written())
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let writer = self.inner.take().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002ShardWriter already finished".to_string())
        })?;
        let hdr = py.detach(|| writer.finish().map_err(CrucibleError::from))?;
        suple002_header_to_py(py, &hdr)
    }
}

/// Two-pass O(1)-RAM multi-threaded streaming encoder for 16 KiB-aligned `SUPLE002` `.ple` shards.
#[pyclass(name = "Suple002StreamingEncoder")]
pub struct PySuple002StreamingEncoder {
    inner: Option<superalloy_ingot::Suple002StreamingEncoder>,
}

#[pymethods]
impl PySuple002StreamingEncoder {
    #[new]
    #[pyo3(signature = (codec, num_rows, row_elems, rows_per_block, row_bytes, num_threads=0))]
    fn new(
        codec: &Bound<'_, PyAny>,
        num_rows: u64,
        row_elems: u32,
        rows_per_block: u32,
        row_bytes: usize,
        num_threads: usize,
    ) -> PyResult<Self> {
        let codec_enum = parse_suple002_codec_arg(codec)?;
        let enc = superalloy_ingot::Suple002StreamingEncoder::new(
            codec_enum,
            num_rows,
            row_elems,
            rows_per_block,
            row_bytes,
            num_threads,
        )
        .map_err(CrucibleError::from)?;
        Ok(Self { inner: Some(enc) })
    }

    fn observe_rows(&mut self, py: Python<'_>, raw_rows: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut pinned: Option<PyBuffer<u8>> = None;
        let data = pin_single_py_bytes(py, raw_rows, &mut pinned)?;
        let enc = self.inner.as_mut().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002StreamingEncoder already finished".to_string())
        })?;
        py.detach(|| {
            // SAFETY: `pinned` stays alive until after `py.detach` returns.
            let cow = unsafe { data.as_cow() };
            enc.observe_rows(cow.as_ref()).map_err(CrucibleError::from)
        })?;
        drop(pinned);
        Ok(())
    }

    fn begin_writing(&mut self, py: Python<'_>, path: String) -> PyResult<()> {
        let enc = self.inner.as_mut().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002StreamingEncoder already finished".to_string())
        })?;
        py.detach(|| enc.begin_writing(&path).map_err(CrucibleError::from))?;
        Ok(())
    }

    fn write_rows(&mut self, py: Python<'_>, raw_rows: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut pinned: Option<PyBuffer<u8>> = None;
        let data = pin_single_py_bytes(py, raw_rows, &mut pinned)?;
        let enc = self.inner.as_mut().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002StreamingEncoder already finished".to_string())
        })?;
        py.detach(|| {
            // SAFETY: `pinned` stays alive until after `py.detach` returns.
            let cow = unsafe { data.as_cow() };
            enc.write_rows(cow.as_ref()).map_err(CrucibleError::from)
        })?;
        drop(pinned);
        Ok(())
    }

    fn rows_observed(&self) -> PyResult<u64> {
        let enc = self.inner.as_ref().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002StreamingEncoder already finished".to_string())
        })?;
        Ok(enc.rows_observed())
    }

    fn rows_written(&self) -> PyResult<u64> {
        let enc = self.inner.as_ref().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002StreamingEncoder already finished".to_string())
        })?;
        Ok(enc.rows_written())
    }

    fn finish(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let enc = self.inner.take().ok_or_else(|| {
            CrucibleError::InvalidArg("Suple002StreamingEncoder already finished".to_string())
        })?;
        let hdr = py.detach(|| enc.finish().map_err(CrucibleError::from))?;
        suple002_header_to_py(py, &hdr)
    }
}

/// Stream-transcode an existing `SUPLE001` `.ple` shard directly into a bit-exact `SUPLE002`
/// `.ple` shard in bounded `O(chunk_bytes)` host RAM (`F_NOCACHE` direct I/O + multi-threaded).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (src_path, dst_path, codec, rows_per_block, row_elems=None, chunk_bytes=67_108_864, num_threads=0))]
fn transcode_suple001_to_suple002(
    py: Python<'_>,
    src_path: String,
    dst_path: String,
    codec: &Bound<'_, PyAny>,
    rows_per_block: u32,
    row_elems: Option<u32>,
    chunk_bytes: usize,
    num_threads: usize,
) -> PyResult<Py<PyAny>> {
    let codec_enum = parse_suple002_codec_arg(codec)?;
    let hdr = py.detach(|| {
        superalloy_ingot::transcode_suple001_to_suple002(
            &src_path,
            &dst_path,
            codec_enum,
            rows_per_block,
            row_elems,
            chunk_bytes,
            num_threads,
        )
        .map_err(CrucibleError::from)
    })?;
    suple002_header_to_py(py, &hdr)
}

/// Deterministic preparation arena enforcing 16 KiB / 256 B / 128 B alignment laws
/// and reporting host UMA memory & per-class byte accounting.
#[pyclass]
pub struct PreparationArena {
    inner: PreparationArenaState,
}

#[pymethods]
impl PreparationArena {
    #[new]
    fn new() -> Self {
        Self {
            inner: PreparationArenaState::new(),
        }
    }

    #[pyo3(signature = (name, nbytes, storage_class="persistent_weights", alignment=None))]
    fn allocate(
        &mut self,
        py: Python<'_>,
        name: &str,
        nbytes: u64,
        storage_class: &str,
        alignment: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let class = ArenaStorageClass::parse(storage_class)?;
        let rec = self.inner.allocate(name, nbytes, class, alignment)?;
        serialize_to_py(py, &rec)
    }

    fn retire_transients(&mut self) -> u64 {
        self.inner.retire_transients()
    }

    fn total_bytes(&self) -> u64 {
        self.inner.current_active_bytes()
    }

    fn peak_bytes(&self) -> u64 {
        self.inner.report().peak_total_bytes
    }

    fn report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let rep = self.inner.report();
        serialize_to_py(py, &rep)
    }

    #[staticmethod]
    fn align_up(value: u64, alignment: u64) -> PyResult<u64> {
        Ok(align_up_u64(value, alignment)?)
    }

    #[staticmethod]
    fn lcm_alignment(values: Vec<u64>) -> PyResult<u64> {
        Ok(lcm_u64(&values)?)
    }

    #[staticmethod]
    fn blockwise_stride(py: Python<'_>, k_dim: u64, bits: u32) -> PyResult<Py<PyAny>> {
        let geo = compute_blockwise_stride(k_dim, bits)?;
        serialize_to_py(py, &geo)
    }
}

/// `qualification`-gated native Metal 4 zero-JIT replay diagnostic session.
#[cfg(feature = "qualification")]
#[pyclass]
pub struct QualificationReplay {
    session: std::sync::Mutex<ReplaySession>,
}

#[cfg(feature = "qualification")]
impl QualificationReplay {
    fn lock_session(&self) -> Result<std::sync::MutexGuard<'_, ReplaySession>, CrucibleError> {
        self.session
            .lock()
            .map_err(|_| CrucibleError::Replay("QualificationReplay mutex poisoned".to_string()))
    }
}

#[cfg(feature = "qualification")]
#[pymethods]
impl QualificationReplay {
    /// Open an exported `ingot` (directory or packed), verify & materialize its fat
    /// `.mtl4archive` strictly via `quench_archive_open` (zero `QuenchCompiler`), and
    /// materialize static rank allocations into Metal 4 shared buffers.
    #[staticmethod]
    #[pyo3(signature = (ingot_path, public_key_hex=None, deployment_id=None, rank=0))]
    fn from_ingot(
        py: Python<'_>,
        ingot_path: String,
        public_key_hex: Option<String>,
        deployment_id: Option<String>,
        rank: u32,
    ) -> PyResult<Self> {
        let path = PathBuf::from(ingot_path);
        let session = py.detach(|| {
            ReplaySession::from_ingot(
                &path,
                public_key_hex.as_deref(),
                deployment_id.as_deref(),
                rank,
            )
        })?;
        Ok(Self {
            session: std::sync::Mutex::new(session),
        })
    }

    /// Open a precompiled `.mtl4archive` file directly via `quench_archive_open` (zero JIT).
    #[staticmethod]
    fn from_archive(py: Python<'_>, archive_path: String) -> PyResult<Self> {
        let path = PathBuf::from(archive_path);
        let session = py.detach(|| ReplaySession::from_archive(&path))?;
        Ok(Self {
            session: std::sync::Mutex::new(session),
        })
    }

    #[pyo3(signature = (fn_name, archive_label="", req_threads_x=0, support_icb=false))]
    fn load_pipeline(
        &self,
        py: Python<'_>,
        fn_name: &str,
        archive_label: &str,
        req_threads_x: u32,
        support_icb: bool,
    ) -> PyResult<Py<PyAny>> {
        let rep = self
            .lock_session()?
            .load_pipeline(fn_name, archive_label, req_threads_x, support_icb)?;
        serialize_to_py(py, &rep)
    }

    #[pyo3(signature = (allocation_id, nbytes, is_scratch=false))]
    fn allocate_buffer(
        &self,
        allocation_id: u32,
        nbytes: usize,
        is_scratch: bool,
    ) -> PyResult<u64> {
        Ok(self
            .lock_session()?
            .allocate_buffer(allocation_id, nbytes, is_scratch)?)
    }

    fn set_scratch(&self, allocation_id: u32, is_scratch: bool) -> PyResult<()> {
        Ok(self.lock_session()?.set_scratch(allocation_id, is_scratch)?)
    }

    #[pyo3(signature = (allocation_id, data, offset=0))]
    fn write_buffer(&self, allocation_id: u32, data: &[u8], offset: usize) -> PyResult<()> {
        Ok(self.lock_session()?.write_buffer(allocation_id, data, offset)?)
    }

    #[pyo3(signature = (allocation_id, offset=0, length=None))]
    fn read_buffer<'py>(
        &self,
        py: Python<'py>,
        allocation_id: u32,
        offset: usize,
        length: Option<usize>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.lock_session()?.read_buffer(allocation_id, offset, length)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (pattern_u32=DEFAULT_POISON_PATTERN_U32))]
    fn poison_scratch(&self, pattern_u32: u32) -> PyResult<Vec<u32>> {
        Ok(self.lock_session()?.poison_scratch(pattern_u32))
    }

    fn program_bundle_json(&self) -> PyResult<Option<String>> {
        Ok(self.lock_session()?.program_bundle_json().map(ToString::to_string))
    }

    fn register_program(&self, name: &str, ops: Vec<Bound<'_, PyDict>>) -> PyResult<usize> {
        let mut parsed_ops = Vec::with_capacity(ops.len());
        for d in &ops {
            parsed_ops.push(extract_replay_op(d)?);
        }
        Ok(self.lock_session()?.register_program(name, &parsed_ops)?)
    }

    #[pyo3(signature = (name, ops_per_cb_split=250, warmup_iters=5, timed_iters=30, poison_scratch=false, poison_pattern=DEFAULT_POISON_PATTERN_U32, timeout_ms=30_000))]
    #[allow(clippy::too_many_arguments)]
    fn benchmark_registered_program(
        &self,
        py: Python<'_>,
        name: &str,
        ops_per_cb_split: u32,
        warmup_iters: u32,
        timed_iters: u32,
        poison_scratch: bool,
        poison_pattern: u32,
        timeout_ms: u64,
    ) -> PyResult<Py<PyAny>> {
        let rep = self.lock_session()?.benchmark_registered_program(
            name,
            ops_per_cb_split,
            warmup_iters,
            timed_iters,
            poison_scratch,
            poison_pattern,
            timeout_ms,
        )?;
        serialize_to_py(py, &rep)
    }

    #[pyo3(signature = (ops, poison_scratch=true, poison_pattern=DEFAULT_POISON_PATTERN_U32, timeout_ms=10_000, readback_allocations=None, ops_per_cb_split=0))]
    #[allow(clippy::too_many_arguments)]
    fn replay_program(
        &self,
        py: Python<'_>,
        ops: Vec<Bound<'_, PyDict>>,
        poison_scratch: bool,
        poison_pattern: u32,
        timeout_ms: u64,
        readback_allocations: Option<Vec<u32>>,
        ops_per_cb_split: u32,
    ) -> PyResult<Py<PyAny>> {
        let mut parsed_ops = Vec::with_capacity(ops.len());
        for d in &ops {
            parsed_ops.push(extract_replay_op(d)?);
        }
        let mut guard = self.lock_session()?;
        let report = guard.replay_program(
            &parsed_ops,
            poison_scratch,
            poison_pattern,
            timeout_ms,
            ops_per_cb_split,
        )?;
        let out_dict = PyDict::new(py);
        out_dict.set_item("fence_value", report.fence_value)?;
        out_dict.set_item("op_count", report.op_count)?;
        out_dict.set_item("gpu_elapsed_us", report.gpu_elapsed_us)?;
        out_dict.set_item("host_encode_us", report.host_encode_us)?;
        out_dict.set_item("scratch_poisoned", report.scratch_poisoned)?;
        out_dict.set_item("poisoned_allocations", report.poisoned_allocations)?;
        out_dict.set_item("zero_jit_archive", report.zero_jit_archive)?;
        if let Some(read_ids) = readback_allocations {
            let rb_dict = PyDict::new(py);
            for aid in read_ids {
                let raw = guard.read_buffer(aid, 0, None)?;
                rb_dict.set_item(aid, PyBytes::new(py, &raw))?;
            }
            out_dict.set_item("readbacks", rb_dict)?;
        }
        Ok(out_dict.into_any().unbind())
    }

    fn buffer_ids(&self) -> PyResult<Vec<u32>> {
        Ok(self.lock_session()?.buffer_ids())
    }

    fn scratch_ids(&self) -> PyResult<Vec<u32>> {
        Ok(self.lock_session()?.scratch_ids())
    }

    fn pipeline_labels(&self) -> PyResult<Vec<String>> {
        Ok(self.lock_session()?.pipeline_labels())
    }

    fn residency_allocated_bytes(&self) -> PyResult<u64> {
        Ok(self.lock_session()?.residency_allocated_bytes())
    }
}

#[pyfunction]
#[pyo3(signature = (base_ingot_path, base_allocation_id, byte_offset, byte_length, deployment_id=None, rank=0))]
fn compute_base_span_metadata_commitment(
    py: Python<'_>,
    base_ingot_path: String,
    base_allocation_id: u32,
    byte_offset: u64,
    byte_length: u64,
    deployment_id: Option<String>,
    rank: u32,
) -> PyResult<String> {
    let path = PathBuf::from(base_ingot_path);
    py.detach(|| {
        compute_base_span_metadata_commitment_native(
            &path,
            base_allocation_id,
            byte_offset,
            byte_length,
            deployment_id.as_deref(),
            rank,
        )
    })
    .map_err(Into::into)
}

/// Python extension module `superalloy_crucible`.
#[pymodule]
fn superalloy_crucible(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("INGOT_PAGE_ALIGN_BYTES", PAGE_ALIGN_BYTES)?;
    m.add("STATE_ALIGN_BYTES", STATE_ALIGN_BYTES)?;
    m.add("STRIDE_ALIGN_BYTES", STRIDE_ALIGN_BYTES)?;
    m.add("QUALIFICATION_ENABLED", cfg!(feature = "qualification"))?;
    #[cfg(feature = "qualification")]
    m.add("POISON_PATTERN_U32", DEFAULT_POISON_PATTERN_U32)?;

    m.add_function(wrap_pyfunction!(compile_mtl4_archive, m)?)?;
    m.add_function(wrap_pyfunction!(export_ingot, m)?)?;
    m.add_function(wrap_pyfunction!(export_multi_rank_ingot, m)?)?;
    m.add_function(wrap_pyfunction!(verify_ingot, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_ingot_weights, m)?)?;
    m.add_function(wrap_pyfunction!(compute_base_span_metadata_commitment, m)?)?;
    m.add_function(wrap_pyfunction!(generate_ed25519_keypair, m)?)?;
    m.add_function(wrap_pyfunction!(release_page_cache, m)?)?;
    m.add_function(wrap_pyfunction!(write_ple_shard, m)?)?;
    m.add_function(wrap_pyfunction!(write_suple002_shard, m)?)?;
    m.add_function(wrap_pyfunction!(write_suple002_compressed_shard, m)?)?;
    m.add_function(wrap_pyfunction!(transcode_suple001_to_suple002, m)?)?;
    m.add_class::<PyPleShardWriter>()?;
    m.add_class::<PySuple002ShardWriter>()?;
    m.add_class::<PySuple002StreamingEncoder>()?;
    m.add_class::<PreparationArena>()?;
    #[cfg(feature = "qualification")]
    m.add_class::<QualificationReplay>()?;
    Ok(())
}

// ============================================================================
// Native Rust unit & Metal 4 integration tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_crucible_test_{}_{}_{}",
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

    fn sample_contract_json() -> String {
        json!({
            "model_id": "org/test-dense-unit",
            "identity": "test-dense-unit-v1",
            "execution_abi": 6,
            "model_contract_version": 3,
            "payload_format_version": 2,
            "vocab": {
                "vocabulary": 1024,
                "input_vocabulary": 1024,
                "eos_token_ids": [2],
                "rejected_tokens": []
            },
            "sampling_defaults": {
                "temperature": 0.7,
                "top_k": 40,
                "top_p": 0.95,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "temperature_bounds": {"min": 0.1, "max": 2.0}
            },
            "vision": {
                "feature_slots": 0,
                "features_per_request": 0,
                "max_images": 0,
                "patches_per_feature": 0,
                "patch_capacities": []
            },
            "frontend": {
                "tools": {"kind": 1, "wrapping_newlines": 1, "tag_separator": "\n"},
                "reasoning": {"kind": 1, "open": "<think>", "close": "</think>", "wrapping_newlines": 0, "terminal_markers": []},
                "position_dimensions": 1,
                "assistant_marker": "<|assistant|>",
                "message_end_markers": ["<|im_end|>"]
            },
            "cache_geometry": {
                "page_tokens": 64,
                "planes": [
                    {"name": "kv.layer0.k", "unit_bytes": 4096},
                    {"name": "kv.layer0.v", "unit_bytes": 4096}
                ],
                "row_plane_name": "state.continuation_pool",
                "row_bytes": 512
            },
            "continuation": {
                "row_bytes": 512,
                "state_rows_per_request": 1,
                "regions": [
                    {"name": "final_hidden", "offset_bytes": 0, "size_bytes": 256}
                ]
            },
            "max_active": 4,
            "max_sequence_tokens": 8192,
            "prefill_chunk_size": 128,
            "page_tokens": 64,
            "completion_token_capacity": 0,
            "allocations": [
                {
                    "id": 1,
                    "name": "w.scale",
                    "storage_class": "persistent_weights",
                    "nbytes": 16384,
                    "alignment": 16384,
                    "payload_name": "w.scale"
                },
                {
                    "id": 2,
                    "name": "retained.input",
                    "storage_class": "retained_storage",
                    "nbytes": 4096,
                    "alignment": 256
                },
                {
                    "id": 3,
                    "name": "scratch.arena",
                    "storage_class": "scratch_arena",
                    "nbytes": 4096,
                    "alignment": 256
                },
                {
                    "id": 4,
                    "name": "retained.output",
                    "storage_class": "retained_storage",
                    "nbytes": 4096,
                    "alignment": 256
                },
                {
                    "id": 5,
                    "name": "state.continuation_pool",
                    "storage_class": "retained_storage",
                    "nbytes": 0,
                    "alignment": 256,
                    "sizing": {"group": "state_rows", "unit_bytes": 512, "maximum": 32}
                },
                {
                    "id": 6,
                    "name": "kv.layer0.k",
                    "storage_class": "retained_storage",
                    "nbytes": 0,
                    "alignment": 16384,
                    "sizing": {"group": "kv_pages", "unit_bytes": 4096, "maximum": 64}
                }
            ],
            "graphs": [
                {
                    "name": "decode_b1",
                    "kind": "decode",
                    "batch_capacity": 1,
                    "token_capacity": 1,
                    "prefill_capacity": 0,
                    "state_rows_per_request": 1,
                    "arg_bindings": [
                        {"slot": 0, "allocation_id": 1, "byte_offset": 0},
                        {"slot": 1, "allocation_id": 2, "byte_offset": 0},
                        {"slot": 2, "allocation_id": 3, "byte_offset": 0},
                        {"slot": 3, "allocation_id": 4, "byte_offset": 0}
                    ]
                }
            ]
        })
        .to_string()
    }

    #[test]
    fn arena_alignment_lcm_stride_and_page_cache_release() {
        let mut arena = PreparationArenaState::new();
        let w = arena
            .allocate("weights.0", 5000, ArenaStorageClass::PersistentWeights, None)
            .expect("persistent alloc");
        assert_eq!(w.alignment, 16_384);
        assert_eq!(w.aligned_nbytes, 16_384);

        // Reject under-aligned persistent weights
        assert!(arena
            .allocate("bad_w", 1024, ArenaStorageClass::PersistentWeights, Some(256))
            .is_err());

        let r = arena
            .allocate("retained.0", 300, ArenaStorageClass::RetainedStorage, None)
            .expect("retained alloc");
        assert_eq!(r.alignment, 256);
        assert_eq!(r.aligned_nbytes, 512);

        let t = arena
            .allocate("tmp.0", 100, ArenaStorageClass::Transient, None)
            .expect("transient alloc");
        assert_eq!(t.alignment, 128);
        assert_eq!(t.aligned_nbytes, 128);
        assert_eq!(arena.report().active_transient_bytes, 128);

        let freed = arena.retire_transients();
        assert_eq!(freed, 128);
        assert_eq!(arena.report().active_transient_bytes, 0);
        assert_eq!(arena.report().peak_transient_bytes, 128);

        // Constructive LCM & blockwise K=2880 -> S=3072 -> scale stride 96 B
        assert_eq!(lcm_u64(&[16_384, 256, 128]).unwrap(), 16_384);
        let geo = compute_blockwise_stride(2880, 4).unwrap();
        assert_eq!(geo.stride_elems, 3072);
        assert_eq!(geo.row_bytes, 1536);
        assert_eq!(geo.scale_row_stride_bytes, 96);

        // Page-cache release via superalloy-flux on a 32 KiB file
        let dir = temp_dir("page_cache");
        let _cleanup = Cleanup(dir.clone());
        let file = dir.join("blob.bin");
        fs::write(&file, vec![0x3Cu8; 32_768]).unwrap();
        let rel = release_page_cache_paths(&[file]).expect("release_page_cache");
        assert_eq!(rel.files_processed, 1);
        assert_eq!(rel.bytes_released, 32_768);
    }

    #[test]
    fn compile_export_verify_and_zero_jit_poisoned_replay() {
        let dir = temp_dir("e2e_metal4");
        let _cleanup = Cleanup(dir.clone());

        let msl = r#"
            #include <metal_stdlib>
            using namespace metal;

            kernel void stage1_scale_to_scratch(
                device const float* weights [[buffer(0)]],
                device const float* input [[buffer(1)]],
                device float* scratch [[buffer(2)]],
                uint tid [[thread_position_in_grid]])
            {
                scratch[tid] = input[tid] * weights[tid] + 1.5f;
            }

            kernel void stage2_scratch_to_out(
                device const float* scratch [[buffer(0)]],
                device float* output [[buffer(1)]],
                uint tid [[thread_position_in_grid]])
            {
                output[tid] = scratch[tid] * 2.0f;
            }
        "#;

        let arch_path = dir.join("kernels.mtl4archive");
        let arch_report = compile_mtl4_archive_native(
            &[
                KernelSourceSpec {
                    name: "stage1_scale_to_scratch".to_string(),
                    label: "stage1_scale_to_scratch".to_string(),
                    source_utf8: msl.to_string(),
                    include_dir: None,
                    req_threads_x: 0,
                    support_icb: false,
                },
                KernelSourceSpec {
                    name: "stage2_scratch_to_out".to_string(),
                    label: "stage2_scratch_to_out".to_string(),
                    source_utf8: msl.to_string(),
                    include_dir: None,
                    req_threads_x: 0,
                    support_icb: false,
                },
            ],
            &arch_path,
        )
        .expect("compile_mtl4_archive_native");
        assert!(arch_report.capture_binaries_only);
        assert_eq!(arch_report.msl_version, "4.1");
        assert!(arch_report.raw_nbytes > 0);
        assert!(arch_report.compressed_nbytes > 0);
        assert!(!arch_report.chunk_sha256.is_empty());
        assert_eq!(arch_report.pipelines.len(), 2);

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().expect("keypair");
        let (_other_sk, other_pk) = generate_ed25519_keypair_native().expect("other keypair");

        // Build 1024-float weight tensor (4096 B, padded to 16 KiB payload)
        let n = 256usize;
        let mut weight_bytes = vec![0u8; 16_384];
        for i in 0..n {
            let w = (i as f32) * 0.25 + 1.0;
            weight_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), weight_bytes);

        let bundle_json = json!({
            "version": 1,
            "pipelines": [
                {"fn_name": "stage1_scale_to_scratch", "archive_label": "stage1_scale_to_scratch", "req_threads_x": 0, "support_icb": false},
                {"fn_name": "stage2_scratch_to_out", "archive_label": "stage2_scratch_to_out", "req_threads_x": 0, "support_icb": false}
            ],
            "programs": [
                {
                    "name": "decode_b1",
                    "ops": [
                        {
                            "op": "compute_dispatch",
                            "pipeline_idx": 0,
                            "grid": [4, 1, 1],
                            "tg": [64, 1, 1],
                            "tg_mem_bytes": 0,
                            "barrier_before": 0,
                            "bindings": [
                                {"kind": "buffer_offset", "slot": 0, "allocation_id": 1, "byte_offset": 0},
                                {"kind": "buffer_offset", "slot": 1, "allocation_id": 2, "byte_offset": 0},
                                {"kind": "buffer_offset", "slot": 2, "allocation_id": 3, "byte_offset": 0}
                            ]
                        },
                        {
                            "op": "compute_dispatch",
                            "pipeline_idx": 1,
                            "grid": [4, 1, 1],
                            "tg": [64, 1, 1],
                            "tg_mem_bytes": 0,
                            "barrier_before": 2,
                            "bindings": [
                                {"kind": "buffer_offset", "slot": 0, "allocation_id": 3, "byte_offset": 0},
                                {"kind": "buffer_offset", "slot": 1, "allocation_id": 4, "byte_offset": 0}
                            ]
                        }
                    ]
                }
            ]
        })
        .to_string();
        let mut assets = BTreeMap::new();
        assets.insert(
            "chat_template.jinja".to_string(),
            b"{% for m in messages %}{{ m.content }}{% endfor %}".to_vec(),
        );

        let contract_json = sample_contract_json();
        let packed_path = dir.join("unit_packed.safetensors");
        let exp_packed = export_ingot_native(
            &contract_json,
            &payloads,
            Some(&arch_path),
            &packed_path,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            Some(&bundle_json),
            Some(&assets),
        )
        .expect("export packed ingot");
        assert!(exp_packed.has_mtl4_archive);
        assert!(exp_packed.has_program_bundle);
        assert_eq!(exp_packed.asset_count, 1);
        assert_eq!(exp_packed.public_key_hex, pk_hex);
        assert_eq!(exp_packed.alignment_bytes, 16_384);

        let dir_path = dir.join("unit_dir");
        let exp_dir = export_ingot_native(
            &contract_json,
            &payloads,
            Some(&arch_path),
            &dir_path,
            "directory",
            Some(&sk_hex),
            Some("superalloy-test"),
            Some(&bundle_json),
            Some(&assets),
        )
        .expect("export directory ingot");
        assert_eq!(exp_dir.output_format, "directory");
        assert!(exp_dir.has_program_bundle);
        assert_eq!(exp_dir.asset_count, 1);

        // Verify both forms with the real public key and reject wrong public key
        let ver_packed =
            verify_ingot_native(&packed_path, Some(&pk_hex)).expect("verify packed ingot");
        assert_eq!(ver_packed["signature_verified"], true);
        assert_eq!(ver_packed["alignment_verified"], true);
        assert_eq!(ver_packed["deployments"][0]["resolved_completion_token_capacity"], 8);

        let ver_dir = verify_ingot_native(&dir_path, Some(&pk_hex)).expect("verify dir ingot");
        assert_eq!(ver_dir["signature_verified"], true);
        assert_eq!(ver_dir["container_form"], "directory");

        assert!(verify_ingot_native(&packed_path, Some(&other_pk)).is_err());

        // Zero-JIT replay from exported ingot with poisoned scratch (0x7FC0_DEAD)
        #[cfg(feature = "qualification")]
        {
            let mut replay =
                ReplaySession::from_ingot(&packed_path, Some(&pk_hex), None, 0)
                    .expect("ReplaySession::from_ingot");
            assert_eq!(replay.scratch_ids(), vec![3]);
            assert!(replay.program_bundle_json().is_some());
            let p0 = replay
                .load_pipeline("stage1_scale_to_scratch", "stage1_scale_to_scratch", 0, false)
                .expect("load p0 zero-JIT");
            let p1 = replay
                .load_pipeline("stage2_scratch_to_out", "stage2_scratch_to_out", 0, false)
                .expect("load p1 zero-JIT");
            assert!(p0.zero_jit_archive && p1.zero_jit_archive);

            let mut input_bytes = vec![0u8; n * 4];
            for i in 0..n {
                let x = (i as f32) - 50.0;
                input_bytes[i * 4..(i + 1) * 4].copy_from_slice(&x.to_le_bytes());
            }
            replay.write_buffer(2, &input_bytes, 0).expect("write input");

            let ops = vec![
                ReplayOpSpec {
                    op_type: "compute_dispatch".to_string(),
                    pipeline_idx: Some(p0.pipeline_idx),
                    pipeline_label: None,
                    grid: [(n / 64) as u32, 1, 1],
                    tg: [64, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: "none".to_string(),
                    bindings: vec![
                        ReplayArgBindingSpec { slot: 0, allocation_id: 1, byte_offset: 0 },
                        ReplayArgBindingSpec { slot: 1, allocation_id: 2, byte_offset: 0 },
                        ReplayArgBindingSpec { slot: 2, allocation_id: 3, byte_offset: 0 },
                    ],
                    indirect_allocation_id: None,
                    indirect_offset: 0,
                    src_allocation_id: None,
                    src_offset: 0,
                    dst_allocation_id: None,
                    dst_offset: 0,
                    nbytes: 0,
                    fill_value: 0,
                },
                ReplayOpSpec {
                    op_type: "compute_dispatch".to_string(),
                    pipeline_idx: Some(p1.pipeline_idx),
                    pipeline_label: None,
                    grid: [(n / 64) as u32, 1, 1],
                    tg: [64, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: "device_flush".to_string(),
                    bindings: vec![
                        ReplayArgBindingSpec { slot: 0, allocation_id: 3, byte_offset: 0 },
                        ReplayArgBindingSpec { slot: 1, allocation_id: 4, byte_offset: 0 },
                    ],
                    indirect_allocation_id: None,
                    indirect_offset: 0,
                    src_allocation_id: None,
                    src_offset: 0,
                    dst_allocation_id: None,
                    dst_offset: 0,
                    nbytes: 0,
                    fill_value: 0,
                },
            ];

            let step = replay
                .replay_program(&ops, true, DEFAULT_POISON_PATTERN_U32, 5_000, 0)
                .expect("replay_program");
            assert!(step.scratch_poisoned);
            assert_eq!(step.poisoned_allocations, vec![3]);
            assert!(step.zero_jit_archive);
            assert!(step.host_encode_us >= 0.0);

            replay.register_program("decode_b1", &ops).expect("register_program");
            let bench = replay
                .benchmark_registered_program("decode_b1", 250, 2, 5, true, DEFAULT_POISON_PATTERN_U32, 5_000)
                .expect("benchmark_registered_program");
            assert_eq!(bench.op_count, 2);
            assert_eq!(bench.timed_iters, 5);

            let out_bytes = replay.read_buffer(4, 0, Some(n * 4)).expect("read output");
            for i in 0..n {
                let got = f32::from_le_bytes(out_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
                let w = (i as f32) * 0.25 + 1.0;
                let x = (i as f32) - 50.0;
                let expected = (x * w + 1.5) * 2.0;
                assert_eq!(got.to_bits(), expected.to_bits(), "mismatch at lane {i}");
            }

            // Confirm untouched tail of scratch buffer [n*4..4096) still contains 0x7FC0_DEAD poison!
            let scratch_tail = replay
                .read_buffer(3, n * 4, Some(16))
                .expect("read scratch tail");
            let expected_pat = DEFAULT_POISON_PATTERN_U32.to_le_bytes();
            for chunk in scratch_tail.chunks_exact(4) {
                assert_eq!(chunk, expected_pat);
            }
        }
    }

    #[test]
    fn rejects_null_vision_dedupes_payloads_and_catches_tampering() {
        let dir = temp_dir("validation_tamper");
        let _cleanup = Cleanup(dir.clone());

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().unwrap();

        // 1. Null VisionCapacity must be strictly rejected by PreparedContract::validate()
        let mut bad_val: Value = serde_json::from_str(&sample_contract_json()).unwrap();
        bad_val.as_object_mut().unwrap().insert("vision".to_string(), Value::Null);
        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), vec![0x11u8; 16_384]);
        let err = export_ingot_native(
            &bad_val.to_string(),
            &payloads,
            None,
            &dir.join("bad.safetensors"),
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("VisionCapacity"), "got: {err}");

        // 2. Identical bytes across two payload keys deduplicate cleanly by SHA-256 payload_id
        payloads.insert("w.duplicate".to_string(), vec![0x11u8; 16_384]);
        let packed = dir.join("dedup.safetensors");
        let rep = export_ingot_native(
            &sample_contract_json(),
            &payloads,
            None,
            &packed,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .expect("export with duplicate payload bytes");
        assert_eq!(rep.payload_count, 1);
        assert_eq!(rep.payload_ids["w.scale"], rep.payload_ids["w.duplicate"]);

        let ver = verify_ingot_native(&packed, Some(&pk_hex)).expect("verify clean");
        assert_eq!(ver["signature_verified"], true);
        let ver_structural = verify_ingot_native(&packed, None).expect("verify structural");
        assert_eq!(ver_structural["signature_verified"], false);
        assert_eq!(ver_structural["payloads_verified"], true);

        // 3. Flip a byte in the stored weight payload -> both verified & structural checks fail!
        let mut raw = fs::read(&packed).unwrap();
        let last_non_pad = raw.len() - 16_384;
        raw[last_non_pad] ^= 0xFF;
        fs::write(&packed, &raw).unwrap();
        assert!(verify_ingot_native(&packed, Some(&pk_hex)).is_err());
        assert!(verify_ingot_native(&packed, None).is_err());
    }

    #[test]
    fn export_and_verify_ingot_with_core_parameters() {
        let dir = temp_dir("core_parameters");
        let _cleanup = Cleanup(dir.clone());

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().unwrap();
        let mut val: Value = serde_json::from_str(&sample_contract_json()).unwrap();
        val.as_object_mut().unwrap().insert(
            "core_parameters".to_string(),
            serde_json::json!([
                {
                    "name": "steering_scale",
                    "default_value": 0.0,
                    "min_value": 0.0,
                    "max_value": 1.0,
                    "affects_prefix_cache": true,
                    "parameter_index": 0
                }
            ]),
        );
        // Attach a ValueSource::CoreParameter (43) binding to the first graph using allocation 1.
        if let Some(graphs) = val.get_mut("graphs").and_then(Value::as_array_mut) {
            if let Some(g0) = graphs.first_mut().and_then(Value::as_object_mut) {
                g0.insert(
                    "inputs".to_string(),
                    serde_json::json!([
                        {
                            "allocation_id": 1,
                            "byte_offset": 0,
                            "source": 43,
                            "indexing": 5,
                            "value_offset": 0,
                            "padding": 0,
                            "core_parameter_index": 0
                        }
                    ]),
                );
            }
        }

        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), vec![0x22u8; 16_384]);
        let packed = dir.join("core_params.safetensors");
        let rep = export_ingot_native(
            &val.to_string(),
            &payloads,
            None,
            &packed,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .expect("export with core_parameters");
        assert_eq!(rep.payload_count, 1);

        let ver = verify_ingot_native(&packed, Some(&pk_hex)).expect("verify core_parameters ingot");
        assert_eq!(ver["signature_verified"], true);
        let cp = ver["deployments"][0]["core_parameters"]
            .as_array()
            .expect("core_parameters present in inspect report");
        assert_eq!(cp.len(), 1);
        assert_eq!(cp[0]["name"], "steering_scale");
        assert_eq!(cp[0]["affects_prefix_cache"], true);
        assert_eq!(cp[0]["parameter_index"], 0);

        // Invalid range (min_value > default_value) rejected at export time.
        let mut bad = val.clone();
        bad["core_parameters"][0]["min_value"] = serde_json::json!(0.5);
        assert!(export_ingot_native(
            &bad.to_string(),
            &payloads,
            None,
            &dir.join("bad_cp.safetensors"),
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .is_err());
    }

    #[test]
    fn export_and_verify_ingot_with_speculative_contract() {
        let dir = temp_dir("speculative_contract");
        let _cleanup = Cleanup(dir.clone());

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().unwrap();
        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), vec![0x33u8; 16_384]);

        // 1. Export via explicit speculative_json override.
        let spec_json = serde_json::json!({
            "method": "dflash2",
            "draft_tokens": 3,
            "ring_entries": 10,
            "target_layer_ids": [2, 6, 10],
            "ple_storage": "ssd",
            "valid_vocabulary": 1000
        })
        .to_string();
        let packed = dir.join("spec_dflash2.safetensors");
        export_ingot_native_with_speculative(
            &sample_contract_json(),
            &payloads,
            None,
            &packed,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
            Some(&spec_json),
        )
        .expect("export with speculative contract");

        let ver = verify_ingot_native(&packed, Some(&pk_hex)).expect("verify speculative ingot");
        assert_eq!(ver["deployments"][0]["speculative"]["method"], "dflash2");
        assert_eq!(ver["deployments"][0]["speculative"]["draft_tokens"], 3);
        assert_eq!(ver["deployments"][0]["speculative"]["ring_entries"], 10);
        assert_eq!(ver["deployments"][0]["speculative"]["ple_storage"], "ssd");
        assert_eq!(ver["deployments"][0]["speculative"]["valid_vocabulary"], 1000);

        // 2. Invalid ring_entries < draft_tokens + 2 rejected at export time.
        let bad_spec = serde_json::json!({
            "method": "dflash2",
            "draft_tokens": 3,
            "ring_entries": 4,
            "ple_storage": "none"
        })
        .to_string();
        assert!(export_ingot_native_with_speculative(
            &sample_contract_json(),
            &payloads,
            None,
            &dir.join("bad_spec.safetensors"),
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
            Some(&bad_spec),
        )
        .is_err());
    }

    #[test]
    fn export_deduplicates_arg_bindings_across_all_ops() {
        let dir = temp_dir("multi_op_bindings");
        let _cleanup = Cleanup(dir.clone());

        let mut val: serde_json::Value = serde_json::from_str(&sample_contract_json()).unwrap();
        // Remove top-level arg_bindings and place overlapping bindings across ops[0] and ops[1].
        val["graphs"][0].as_object_mut().unwrap().remove("arg_bindings");
        val["graphs"][0]["ops"] = serde_json::json!([
            {
                "bindings": [
                    { "slot": 0, "allocation_id": 1, "byte_offset": 0 },
                    { "slot": 1, "allocation_id": 2, "byte_offset": 0 }
                ]
            },
            {
                "bindings": [
                    { "slot": 1, "allocation_id": 2, "byte_offset": 0 },
                    { "slot": 2, "allocation_id": 3, "byte_offset": 0 }
                ]
            }
        ]);

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().unwrap();
        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), vec![0x44u8; 16_384]);
        let packed = dir.join("multi_op.safetensors");
        export_ingot_native(
            &val.to_string(),
            &payloads,
            None,
            &packed,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .expect("export multi-op bindings");

        let mut trust = superalloy_ingot::PublisherTrustStore::new();
        let pk_bytes: [u8; 32] = hex::decode(&pk_hex).unwrap().try_into().unwrap();
        trust
            .add_profile(superalloy_ingot::PublisherProfile {
                name: "test".to_string(),
                namespace: "superalloy-test".to_string(),
                public_key: pk_bytes,
                development: false,
            })
            .unwrap();
        let verified = superalloy_ingot::VerifiedCore::open(&packed, &trust).unwrap();
        let contract = verified.deployments[0].deployment.contract.as_ref().unwrap();
        let bindings = &contract.graphs[0].arg_bindings;
        // Deduplicated across ops[0] and ops[1]: slots 0, 1, 2 (3 unique bindings, not 2 or 4).
        assert_eq!(bindings.len(), 3);
        assert_eq!(bindings[0].slot, 0);
        assert_eq!(bindings[1].slot, 1);
        assert_eq!(bindings[2].slot, 2);
    }

    #[test]
    fn export_roundtrips_extended_embedding_tables_and_tool_parser_tags() {
        let dir = temp_dir("engram_tool_tags");
        let _cleanup = Cleanup(dir.clone());

        let mut val: serde_json::Value = serde_json::from_str(&sample_contract_json()).unwrap();
        let sha_hex = "ab".repeat(32);
        val["embedding_tables"] = serde_json::json!([
            {
                "id": 0,
                "name": "ngram.layer1",
                "rows": 4096,
                "embedding_width": 96,
                "scale_block": 0,
                "row_bytes": 192,
                "scale_row_bytes": 0,
                "ngram_max_order": 3,
                "hash_multipliers": [101, 211, 307],
                "head_vocab_sizes": [1000, 1000, 1000, 1000],
                "head_offsets": [0, 1000, 2000, 3000],
                "canonical_map_asset": "canonical.i32",
                "shard_filename": "embeddings/ngram.layer1.ple",
                "shard_sha256": sha_hex
            }
        ]);
        val["graphs"][0]["embedding_tables"] = serde_json::json!([0]);
        val["graphs"][0]["inputs"] = serde_json::json!([
            {
                "allocation_id": 2,
                "byte_offset": 64,
                "source": "embedding_rows",
                "indexing": "packed_token",
                "value_offset": 0,
                "padding": 0,
                "core_parameter_index": 0,
                "embedding_table_id": 0
            }
        ]);
        val["frontend"]["tools"] = serde_json::json!({
            "kind": "argument_tags",
            "wrapping_newlines": 0,
            "tag_separator": "",
            "call_open": "<tool_call:custom>",
            "call_close": "</tool_call:custom>",
            "block_open": "<tool_calls:custom>",
            "block_close": "</tool_calls:custom>",
            "key_open": "<arg_key:custom>",
            "key_close": "</arg_key:custom>",
            "value_open": "<arg_value:custom>",
            "value_close": "</arg_value:custom>"
        });

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().unwrap();
        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), vec![0x44u8; 16_384]);
        let packed = dir.join("engram_tags.safetensors");
        export_ingot_native(
            &val.to_string(),
            &payloads,
            None,
            &packed,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .expect("export extended embedding + tool tags");

        let mut trust = superalloy_ingot::PublisherTrustStore::new();
        let pk_bytes: [u8; 32] = hex::decode(&pk_hex).unwrap().try_into().unwrap();
        trust
            .add_profile(superalloy_ingot::PublisherProfile {
                name: "test".to_string(),
                namespace: "superalloy-test".to_string(),
                public_key: pk_bytes,
                development: false,
            })
            .unwrap();
        let verified = superalloy_ingot::VerifiedCore::open(&packed, &trust).unwrap();
        let contract = verified.deployments[0].deployment.contract.as_ref().unwrap();
        assert_eq!(contract.embedding_tables.len(), 1);
        let et = &contract.embedding_tables[0];
        assert_eq!(et.row_bytes, 192);
        assert_eq!(et.ngram_max_order, 3);
        assert_eq!(et.hash_multipliers, vec![101, 211, 307]);
        assert_eq!(et.head_vocab_sizes, vec![1000, 1000, 1000, 1000]);
        assert_eq!(et.head_offsets, vec![0, 1000, 2000, 3000]);
        assert_eq!(et.canonical_map_asset, "canonical.i32");
        assert_eq!(et.shard_filename, "embeddings/ngram.layer1.ple");
        assert_eq!(et.shard_sha256, vec![0xAB; 32]);

        let tools = contract.frontend.as_ref().unwrap().tools.as_ref().unwrap();
        assert_eq!(tools.call_open, "<tool_call:custom>");
        assert_eq!(tools.call_close, "</tool_call:custom>");
        assert_eq!(tools.block_open, "<tool_calls:custom>");
        assert_eq!(tools.block_close, "</tool_calls:custom>");
        assert_eq!(tools.key_open, "<arg_key:custom>");
        assert_eq!(tools.key_close, "</arg_key:custom>");
        assert_eq!(tools.value_open, "<arg_value:custom>");
        assert_eq!(tools.value_close, "</arg_value:custom>");

        let emb_inp = contract.graphs[0]
            .inputs
            .iter()
            .find(|i| i.source == superalloy_ingot::proto::ValueSource::EmbeddingRows as i32)
            .expect("EmbeddingRows binding");
        assert_eq!(emb_inp.embedding_table_id, 0);
    }

    #[test]
    fn export_and_verify_vision_capacity_and_grid_thw_binding() {
        let dir = temp_dir("vision_grid_thw");
        let _cleanup = Cleanup(dir.clone());

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().unwrap();
        let mut val: Value = serde_json::from_str(&sample_contract_json()).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.insert(
            "vision".to_string(),
            serde_json::json!({
                "feature_slots": 64,
                "features_per_request": 64,
                "max_images": 4,
                "patches_per_feature": 4,
                "patch_capacities": [16, 64, 256],
                "patch_size": 16,
                "image_token_id": 10,
                "image_newline_token_id": 12,
                "image_end_token_id": 13
            }),
        );
        if let Some(fe) = obj.get_mut("frontend").and_then(Value::as_object_mut) {
            fe.insert(
                "image_preprocessor".to_string(),
                serde_json::json!("patch_merge"),
            );
            fe.insert(
                "image_layout".to_string(),
                serde_json::json!("merged_spatial_2x2"),
            );
        }
        if let Some(graphs) = obj.get_mut("graphs").and_then(Value::as_array_mut) {
            graphs.push(serde_json::json!({
                "name": "vision_encode",
                "kind": "vision",
                "batch_capacity": 1,
                "token_capacity": 64,
                "prefill_capacity": 0,
                "packed_token_capacity": 64,
                "state_rows_per_request": 1,
                "inputs": [
                    {
                        "allocation_id": 1,
                        "byte_offset": 0,
                        "source": "image_tensor",
                        "indexing": "scalar"
                    },
                    {
                        "allocation_id": 1,
                        "byte_offset": 0,
                        "source": "vision_grid_thw",
                        "indexing": "scalar"
                    }
                ]
            }));
        }

        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), vec![0x22u8; 16_384]);
        let packed = dir.join("vision_grid.safetensors");
        export_ingot_native(
            &val.to_string(),
            &payloads,
            None,
            &packed,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .expect("export vision contract with patch_size=16 and vision_grid_thw");

        let mut trust = superalloy_ingot::PublisherTrustStore::new();
        let pk_bytes: [u8; 32] = hex::decode(&pk_hex).unwrap().try_into().unwrap();
        trust
            .add_profile(superalloy_ingot::PublisherProfile {
                name: "test".to_string(),
                namespace: "superalloy-test".to_string(),
                public_key: pk_bytes,
                development: false,
            })
            .unwrap();
        let verified = superalloy_ingot::VerifiedCore::open(&packed, &trust).unwrap();
        let contract = verified.deployments[0].deployment.contract.as_ref().unwrap();
        let vision = contract.vision.as_ref().unwrap();
        assert_eq!(vision.patch_size, 16);
        assert_eq!(vision.image_token_id, 10);
        assert_eq!(vision.image_newline_token_id, 12);
        assert_eq!(vision.image_end_token_id, 13);

        let vgraph = contract
            .graphs
            .iter()
            .find(|g| g.name == "vision_encode")
            .expect("vision_encode graph");
        assert!(vgraph.inputs.iter().any(|i| {
            i.source == superalloy_ingot::proto::ValueSource::VisionGridThw as i32
        }));
    }

    #[test]
    fn export_multi_rank_tp2_with_collectives_and_payload_dedup() {
        let dir = temp_dir("multi_rank_tp2");
        let _cleanup = Cleanup(dir.clone());

        let mut val: serde_json::Value = serde_json::from_str(&sample_contract_json()).unwrap();
        val["tensor_parallel"] = serde_json::json!(2);
        val["deployment_id"] = serde_json::json!("apple10-metal4-tp2");
        if let Some(arr) = val["allocations"].as_array_mut() {
            arr.push(serde_json::json!({
                "id": 99,
                "name": "w.sharded",
                "storage_class": "persistent_weights",
                "nbytes": 16384,
                "alignment": 16384
            }));
        }

        let shared_bytes = vec![0x33u8; 16_384];
        let shard0_bytes = vec![0xA0u8; 16_384];
        let shard1_bytes = vec![0xB1u8; 16_384];

        let bundle_json = serde_json::json!({
            "version": 1,
            "pipelines": [{"fn_name": "noop", "archive_label": "noop", "req_threads_x": 32}],
            "programs": [{
                "name": "prefill_1",
                "ops": [
                    {
                        "op": "compute_dispatch",
                        "pipeline_idx": 0,
                        "grid": [1, 1, 1],
                        "tg": [32, 1, 1],
                        "barrier_before": 0,
                        "bindings": []
                    },
                    {
                        "op": "collective",
                        "kind": "all_reduce_sum",
                        "dtype": "bf16",
                        "src_allocation_id": 2,
                        "src_offset": 0,
                        "dst_allocation_id": 2,
                        "dst_offset": 4096,
                        "byte_len": 4096,
                        "dst_byte_len": 4096,
                        "barrier_before": 0
                    }
                ]
            }]
        })
        .to_string();

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().unwrap();
        let mut p0 = BTreeMap::new();
        p0.insert("w.scale".to_string(), shared_bytes.as_slice());
        p0.insert("w.sharded".to_string(), shard0_bytes.as_slice());
        let mut p1 = BTreeMap::new();
        p1.insert("w.scale".to_string(), shared_bytes.as_slice());
        p1.insert("w.sharded".to_string(), shard1_bytes.as_slice());

        let rank_inputs = [
            RankExportInput {
                rank: 0,
                contract_json: None,
                payloads: p0,
                archive_path: None,
                program_bundle_json: Some(&bundle_json),
            },
            RankExportInput {
                rank: 1,
                contract_json: None,
                payloads: p1,
                archive_path: None,
                program_bundle_json: Some(&bundle_json),
            },
        ];

        let out_dir = dir.join("tp2_ingot");
        let report = export_multi_rank_ingot_native_slices(
            &val.to_string(),
            &rank_inputs,
            &out_dir,
            "directory",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .expect("export TP=2 ingot");

        assert_eq!(report.deployment_id, "apple10-metal4-tp2");
        // Replicated `w.scale` deduplicates to 1 file; sharded `w.sharded` lands in rank-0 & rank-1;
        // identical program_bundle deduplicates to 1 file -> 4 total unique payloads.
        assert_eq!(report.payload_count, 4);
        assert!(out_dir.join("weights/w.scale.safetensors").is_file());
        assert!(out_dir.join("weights/rank-0/w.sharded.safetensors").is_file());
        assert!(out_dir.join("weights/rank-1/w.sharded.safetensors").is_file());

        let vrep = verify_ingot_native(&out_dir, Some(&pk_hex)).expect("verify TP=2 ingot");
        let dep = &vrep["deployments"][0];
        assert_eq!(dep["tensor_parallel"].as_u64(), Some(2));
        assert_eq!(dep["ranks"].as_array().unwrap().len(), 2);
        assert_eq!(dep["ranks"][0]["rank"].as_u64(), Some(0));
        assert_eq!(dep["ranks"][1]["rank"].as_u64(), Some(1));

        // R1-SF3: non-zero collective barrier_before must be rejected at export time (matching forge).
        let bad_bundle = serde_json::json!({
            "version": 1,
            "pipelines": [],
            "programs": [{
                "name": "decode_b1",
                "ops": [{
                    "op": "collective",
                    "kind": "all_reduce_sum",
                    "dtype": "bf16",
                    "src_allocation_id": 1,
                    "src_offset": 0,
                    "dst_allocation_id": 2,
                    "dst_offset": 0,
                    "byte_len": 4096,
                    "dst_byte_len": 4096,
                    "barrier_before": 2
                }]
            }]
        })
        .to_string();
        let bad_ranks = [
            RankExportInput {
                rank: 0,
                contract_json: None,
                payloads: rank_inputs[0].payloads.clone(),
                archive_path: None,
                program_bundle_json: Some(&bad_bundle),
            },
            RankExportInput {
                rank: 1,
                contract_json: None,
                payloads: rank_inputs[1].payloads.clone(),
                archive_path: None,
                program_bundle_json: Some(&bad_bundle),
            },
        ];
        let err_b = export_multi_rank_ingot_native_slices(
            &val.to_string(),
            &bad_ranks,
            &dir.join("bad_barrier"),
            "directory",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .unwrap_err();
        assert!(err_b.to_string().contains("barrier_before=0"), "unexpected error: {err_b}");

        // R1-SF2: explicit deployment_id ending in `-tp1` must NOT be silently rewritten.
        let mut custom_dep_val = val.clone();
        custom_dep_val["deployment_id"] = serde_json::json!("CustomName-tp1");
        custom_dep_val.as_object_mut().unwrap().remove("tensor_parallel");
        let rep_custom = export_multi_rank_ingot_native_slices(
            &custom_dep_val.to_string(),
            &rank_inputs,
            &dir.join("custom_dep"),
            "directory",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .expect("explicit deployment_id preserved");
        assert_eq!(rep_custom.deployment_id, "CustomName-tp1");

        // R1-SF1: divergent ServingContract on rank 1 must be rejected explicitly.
        let mut div_val = val.clone();
        div_val["max_active"] = serde_json::json!(64);
        let div_str = div_val.to_string();
        let div_ranks = [
            RankExportInput {
                rank: 0,
                contract_json: None,
                payloads: rank_inputs[0].payloads.clone(),
                archive_path: None,
                program_bundle_json: Some(&bundle_json),
            },
            RankExportInput {
                rank: 1,
                contract_json: Some(&div_str),
                payloads: rank_inputs[1].payloads.clone(),
                archive_path: None,
                program_bundle_json: Some(&bundle_json),
            },
        ];
        let err_div = export_multi_rank_ingot_native_slices(
            &val.to_string(),
            &div_ranks,
            &dir.join("divergent_rank"),
            "directory",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .unwrap_err();
        assert!(err_div.to_string().contains("diverges from rank 0"), "unexpected error: {err_div}");
    }
}
