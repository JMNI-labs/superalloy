//! Serializable symbolic Metal 4 program bundle stored inside `ExecutableKind::Program`
//! resources in an `ingot`.
//!
//! All buffer bindings are encoded symbolically as `(allocation_id, byte_offset)` and tensor
//! bindings as `tensor_desc_id`. `NativeModel::load` rebases every binding once onto live
//! `MTLGPUAddress` / `MTLResourceID` handles, performing zero steady-state allocations or
//! relocations during serving.

use serde::{Deserialize, Serialize};

/// Format version for `SerializedProgramBundle`.
pub const PROGRAM_BUNDLE_VERSION: u32 = 1;

/// Pipeline entry resolved from the authenticated `.mtl4archive` via `Archive::load_pipeline`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineSpec {
    /// Entry point function name inside the archive's `air64` MetalLib.
    pub fn_name: String,
    /// Archive label recorded at preparation time.
    pub archive_label: String,
    /// Optional `requiredThreadsPerThreadgroup.width` (0 = unconstrained).
    #[serde(default)]
    pub req_threads_x: u32,
    /// Whether the pipeline supports `MTLIndirectCommandBuffer`.
    #[serde(default)]
    pub support_icb: bool,
}

/// Symbolic argument binding for a compute dispatch op (`slot` in `0..=30`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SymbolicArg {
    BufferOffset {
        slot: u8,
        allocation_id: u32,
        byte_offset: u64,
    },
    TensorDesc {
        slot: u8,
        tensor_desc_id: u32,
    },
}

/// Collective operation kind embedded inside a prepared multi-rank [`SerializedProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectiveOpKind {
    AllReduceSum,
    ReduceScatterSum,
    AllGather,
    AllToAll,
}

impl CollectiveOpKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AllReduceSum => "all_reduce_sum",
            Self::ReduceScatterSum => "reduce_scatter_sum",
            Self::AllGather => "all_gather",
            Self::AllToAll => "all_to_all",
        }
    }
}

/// Element dtype for [`SymbolicOp::Collective`] reductions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectiveOpDtype {
    Bf16,
    F16,
    F32,
    U8,
}

impl CollectiveOpDtype {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::U8 => "u8",
        }
    }

    #[inline]
    pub const fn element_bytes(self) -> usize {
        match superalloy_ingot::collective_dtype_element_bytes(self.as_str()) {
            Some(n) => n,
            None => unreachable!(),
        }
    }

    #[inline]
    pub const fn to_lattice(self) -> superalloy_lattice::CollectiveDtype {
        match self {
            Self::Bf16 => superalloy_lattice::CollectiveDtype::Bf16,
            Self::F16 => superalloy_lattice::CollectiveDtype::F16,
            Self::F32 => superalloy_lattice::CollectiveDtype::F32,
            Self::U8 => superalloy_lattice::CollectiveDtype::U8,
        }
    }
}

/// Symbolic GPU or multi-rank collective operation inside a prepared `Program`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SymbolicOp {
    ComputeDispatch {
        pipeline_idx: u32,
        grid: [u32; 3],
        tg: [u32; 3],
        #[serde(default)]
        tg_mem_bytes: u32,
        /// 0 = None, 1 = ExecOnly, 2 = DeviceFlush.
        #[serde(default)]
        barrier_before: u16,
        bindings: Vec<SymbolicArg>,
    },
    ComputeDispatchIndirect {
        pipeline_idx: u32,
        indirect_allocation_id: u32,
        #[serde(default)]
        indirect_offset: u64,
        tg: [u32; 3],
        #[serde(default)]
        tg_mem_bytes: u32,
        /// 0 = None, 1 = ExecOnly, 2 = DeviceFlush.
        #[serde(default)]
        barrier_before: u16,
        bindings: Vec<SymbolicArg>,
    },
    BufferCopy {
        src_allocation_id: u32,
        src_offset: u32,
        dst_allocation_id: u32,
        dst_offset: u32,
        size: u32,
        #[serde(default)]
        barrier_before: u16,
    },
    BufferFill {
        dst_allocation_id: u32,
        dst_offset: u32,
        size: u32,
        byte_value: u8,
        #[serde(default)]
        barrier_before: u16,
    },
    /// Multi-rank TB5 RDMA / TCP collective synchronization point executed on shared UMA buffers
    /// between `MTLSharedEvent`-gated Metal GPU segments.
    Collective {
        kind: CollectiveOpKind,
        dtype: CollectiveOpDtype,
        src_allocation_id: u32,
        #[serde(default)]
        src_offset: u64,
        dst_allocation_id: u32,
        #[serde(default)]
        dst_offset: u64,
        /// Input slice byte length (`src`).
        byte_len: u64,
        /// Output slice byte length (`dst`; `0` defaults to `byte_len` for AllReduce).
        #[serde(default)]
        dst_byte_len: u64,
        #[serde(default)]
        barrier_before: u16,
    },
}

/// One prepared named program (matching either a `GraphContract.name` or `StartupTuningProgram.name`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerializedProgram {
    pub name: String,
    pub ops: Vec<SymbolicOp>,
}

/// Complete rank-local serialized program bundle decoded from an `ExecutableKind::Program` resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerializedProgramBundle {
    pub version: u32,
    #[serde(default)]
    pub pipelines: Vec<PipelineSpec>,
    #[serde(default)]
    pub programs: Vec<SerializedProgram>,
}

impl SerializedProgramBundle {
    pub fn to_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        serde_json::to_vec(self)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        serde_json::from_slice(bytes)
    }

    /// Validate that `version == PROGRAM_BUNDLE_VERSION`.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != PROGRAM_BUNDLE_VERSION {
            return Err(format!(
                "unsupported SerializedProgramBundle version {} (expected {PROGRAM_BUNDLE_VERSION})",
                self.version
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_forward_compat_defaults_and_version_check() {
        // Minimal v1 JSON omitting optional/defaulted fields deserializes cleanly.
        let minimal = br#"{"version":1,"pipelines":[{"fn_name":"k","archive_label":"lbl"}]}"#;
        let bundle = SerializedProgramBundle::from_bytes(minimal).expect("minimal v1 bundle");
        assert!(bundle.validate().is_ok());
        assert_eq!(bundle.pipelines[0].req_threads_x, 0);
        assert!(!bundle.pipelines[0].support_icb);
        assert!(bundle.programs.is_empty());

        // Unknown future fields are ignored for forward-compat.
        let with_extra = br#"{"version":1,"future_field":true,"pipelines":[],"programs":[]}"#;
        let bundle2 = SerializedProgramBundle::from_bytes(with_extra).expect("extra field bundle");
        assert!(bundle2.validate().is_ok());

        // Version mismatch produces a clear error.
        let bad_ver = br#"{"version":99,"pipelines":[],"programs":[]}"#;
        let bundle3 = SerializedProgramBundle::from_bytes(bad_ver).expect("bad version json");
        let err = bundle3.validate().expect_err("version 99 must fail");
        assert!(err.contains("99") && err.contains("expected 1"));

        // ComputeDispatchIndirect round-trips cleanly with exact snake_case tag.
        let indirect_bundle = SerializedProgramBundle {
            version: PROGRAM_BUNDLE_VERSION,
            pipelines: vec![PipelineSpec {
                fn_name: "k_ind".to_string(),
                archive_label: "k_ind".to_string(),
                req_threads_x: 0,
                support_icb: false,
            }],
            programs: vec![SerializedProgram {
                name: "p_ind".to_string(),
                ops: vec![SymbolicOp::ComputeDispatchIndirect {
                    pipeline_idx: 0,
                    indirect_allocation_id: 7,
                    indirect_offset: 16,
                    tg: [64, 1, 1],
                    tg_mem_bytes: 256,
                    barrier_before: 2,
                    bindings: vec![SymbolicArg::BufferOffset {
                        slot: 0,
                        allocation_id: 3,
                        byte_offset: 0,
                    }],
                }],
            }],
        };
        let bytes = indirect_bundle.to_bytes().expect("serialize indirect");
        let json_str = std::str::from_utf8(&bytes).unwrap();
        assert!(json_str.contains(r#""op":"compute_dispatch_indirect""#));
        let decoded = SerializedProgramBundle::from_bytes(&bytes).expect("decode indirect");
        assert_eq!(decoded, indirect_bundle);
    }
}
