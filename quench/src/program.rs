use crate::ffi::{QuenchArgBinding, QuenchIcbBufferBinding, QuenchIcbOpDesc, QuenchOpDesc};
use crate::{Buffer, Pipeline, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArgKind {
    GpuAddress = 0,
    ResourceId = 1,
    BufferHandle = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum OpType {
    ComputeDispatch = 0,
    BufferCopy = 1,
    BufferFill = 2,
    ComputeDispatchIndirect = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum BarrierMode {
    None = 0,
    ExecOnly = 1,
    DeviceFlush = 2,
}

/// Safe Rust wrapper around the flat `(QuenchOpDesc, QuenchArgBinding)` program buffers
/// consumed in a single FFI call by `quench_submit_program`.
#[derive(Debug, Default, Clone)]
pub struct Program {
    ops: Vec<QuenchOpDesc>,
    bindings: Vec<QuenchArgBinding>,
}

impl Program {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(n_ops: usize, n_bindings: usize) -> Self {
        Self {
            ops: Vec::with_capacity(n_ops),
            bindings: Vec::with_capacity(n_bindings),
        }
    }

    pub fn clear(&mut self) {
        self.ops.clear();
        self.bindings.clear();
    }

    /// Replace `self`'s ops and bindings with an exact copy of `base`, reusing existing `Vec`
    /// capacity (zero steady-state heap allocation).
    pub fn copy_from(&mut self, base: &Program) {
        self.ops.clear();
        self.bindings.clear();
        self.ops.extend_from_slice(&base.ops);
        self.bindings.extend_from_slice(&base.bindings);
    }

    /// Remap every `ArgKind::GpuAddress` binding (and any `ComputeDispatchIndirect` indirect
    /// argument buffer GPU address) falling in `[old_base, old_base + old_len)` to
    /// `new_base + (addr - old_base)`.
    ///
    /// Returns the total number of remapped addresses. Used to bind pinned resident tiered weight
    /// slabs zero-copy without touching staging buffers.
    pub fn remap_gpu_address_range(&mut self, old_base: u64, old_len: u64, new_base: u64) -> usize {
        if old_len == 0 || old_base == new_base {
            return 0;
        }
        let old_end = old_base.saturating_add(old_len);
        let mut count = 0usize;
        for b in &mut self.bindings {
            if b.kind == ArgKind::GpuAddress as u8 && b.value >= old_base && b.value < old_end {
                let offset = b.value - old_base;
                b.value = new_base.wrapping_add(offset);
                count += 1;
            }
        }
        for op in &mut self.ops {
            if op.op_type == OpType::ComputeDispatchIndirect as u32 {
                let addr = u64::from(op.grid[0]) | (u64::from(op.grid[1]) << 32);
                if addr >= old_base && addr < old_end {
                    let remapped = new_base.wrapping_add(addr - old_base);
                    op.grid[0] = remapped as u32;
                    op.grid[1] = (remapped >> 32) as u32;
                    count += 1;
                }
            }
        }
        count
    }

    pub fn ops(&self) -> &[QuenchOpDesc] {
        &self.ops
    }

    pub fn bindings(&self) -> &[QuenchArgBinding] {
        &self.bindings
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Append all ops and bindings from `base` into `self` with zero per-op allocations,
    /// overriding `barrier_before` on the first appended op so preceding staged copies flush
    /// before `base` executes.
    pub fn append_program_with_first_barrier(
        &mut self,
        base: &Program,
        first_barrier: BarrierMode,
    ) {
        if base.ops.is_empty() {
            return;
        }
        let base_binding_offset = self.bindings.len() as u32;
        self.bindings.extend_from_slice(&base.bindings);
        self.ops.reserve(base.ops.len());
        for (i, op) in base.ops.iter().enumerate() {
            let mut shifted = *op;
            shifted.arg_offset = shifted.arg_offset.wrapping_add(base_binding_offset);
            if i == 0 {
                shifted.barrier_before = first_barrier as u16;
            }
            self.ops.push(shifted);
        }
    }

    /// Append a compute dispatch op with explicit bindings.
    pub fn push_dispatch(
        &mut self,
        pipeline_idx: u32,
        grid: [u32; 3],
        tg: [u32; 3],
        tg_mem_bytes: u32,
        barrier_before: BarrierMode,
        args: &[ArgBinding],
    ) {
        let arg_offset = self.bindings.len() as u32;
        for a in args {
            self.bindings.push(a.raw);
        }
        self.ops.push(QuenchOpDesc {
            op_type: OpType::ComputeDispatch as u32,
            pipeline_idx,
            grid,
            tg,
            tg_mem_bytes,
            arg_offset,
            arg_count: args.len() as u16,
            barrier_before: barrier_before as u16,
        });
    }

    /// Append an indirect compute dispatch op (`dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:`).
    ///
    /// `indirect_buf` at `indirect_byte_offset` must be 4-byte aligned and contain a 12-byte
    /// `MTLDispatchThreadgroupsIndirectArguments` (`[u32; 3]`) populated on GPU or host.
    #[allow(clippy::too_many_arguments)]
    pub fn push_compute_dispatch_indirect(
        &mut self,
        pipeline_idx: u32,
        indirect_buf: &Buffer,
        indirect_byte_offset: u64,
        tg: [u32; 3],
        tg_mem_bytes: u32,
        barrier_before: BarrierMode,
        args: &[ArgBinding],
    ) {
        let arg_offset = self.bindings.len() as u32;
        for a in args {
            self.bindings.push(a.raw);
        }
        let indirect_gpu_addr = indirect_buf.gpu_address().wrapping_add(indirect_byte_offset);
        self.ops.push(QuenchOpDesc {
            op_type: OpType::ComputeDispatchIndirect as u32,
            pipeline_idx,
            grid: [
                indirect_gpu_addr as u32,
                (indirect_gpu_addr >> 32) as u32,
                0,
            ],
            tg,
            tg_mem_bytes,
            arg_offset,
            arg_count: args.len() as u16,
            barrier_before: barrier_before as u16,
        });
    }

    /// Append a unified-encoder buffer copy op (`copyFromBuffer:toBuffer:`).
    pub fn push_buffer_copy(
        &mut self,
        src: &Buffer,
        src_offset: u32,
        dst: &Buffer,
        dst_offset: u32,
        size: u32,
        barrier_before: BarrierMode,
    ) {
        let arg_offset = self.bindings.len() as u32;
        self.bindings.push(QuenchArgBinding {
            slot: 0,
            kind: ArgKind::BufferHandle as u8,
            _pad: 0,
            value: src.raw_ptr() as usize as u64,
        });
        self.bindings.push(QuenchArgBinding {
            slot: 1,
            kind: ArgKind::BufferHandle as u8,
            _pad: 0,
            value: dst.raw_ptr() as usize as u64,
        });
        self.ops.push(QuenchOpDesc {
            op_type: OpType::BufferCopy as u32,
            pipeline_idx: 0,
            grid: [size, src_offset, dst_offset],
            tg: [1, 1, 1],
            tg_mem_bytes: 0,
            arg_offset,
            arg_count: 2,
            barrier_before: barrier_before as u16,
        });
    }

    /// Append a unified-encoder buffer fill op (`fillBuffer:range:value:`).
    pub fn push_buffer_fill(
        &mut self,
        dst: &Buffer,
        dst_offset: u32,
        size: u32,
        byte_value: u8,
        barrier_before: BarrierMode,
    ) {
        let arg_offset = self.bindings.len() as u32;
        self.bindings.push(QuenchArgBinding {
            slot: 0,
            kind: ArgKind::BufferHandle as u8,
            _pad: 0,
            value: dst.raw_ptr() as usize as u64,
        });
        self.ops.push(QuenchOpDesc {
            op_type: OpType::BufferFill as u32,
            pipeline_idx: 0,
            grid: [size, dst_offset, byte_value as u32],
            tg: [1, 1, 1],
            tg_mem_bytes: 0,
            arg_offset,
            arg_count: 1,
            barrier_before: barrier_before as u16,
        });
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ArgBinding {
    raw: QuenchArgBinding,
}

impl ArgBinding {
    #[inline]
    pub fn gpu_address(slot: u8, gpu_address: u64) -> Self {
        Self {
            raw: QuenchArgBinding {
                slot,
                kind: ArgKind::GpuAddress as u8,
                _pad: 0,
                value: gpu_address,
            },
        }
    }

    #[inline]
    pub fn buffer(slot: u8, buf: &Buffer, byte_offset: u64) -> Self {
        Self::gpu_address(slot, buf.gpu_address() + byte_offset)
    }

    #[inline]
    pub fn tensor(slot: u8, tensor: &Tensor) -> Self {
        Self {
            raw: QuenchArgBinding {
                slot,
                kind: ArgKind::ResourceId as u8,
                _pad: 0,
                value: tensor.resource_id(),
            },
        }
    }
}

/// Builder for encoding compute commands into an `MTLIndirectCommandBuffer`.
#[derive(Debug, Default)]
pub struct IcbBatch {
    ops: Vec<QuenchIcbOpDesc>,
    bindings: Vec<QuenchIcbBufferBinding>,
}

impl IcbBatch {
    pub fn with_capacity(n_ops: usize, n_bindings: usize) -> Self {
        Self {
            ops: Vec::with_capacity(n_ops),
            bindings: Vec::with_capacity(n_bindings),
        }
    }

    pub fn push_dispatch(
        &mut self,
        cmd_index: u32,
        pipeline: &Pipeline,
        grid: [u32; 3],
        tg: [u32; 3],
        tg_mem_bytes: u32,
        barrier_before: BarrierMode,
        buffers: &[(u32, &Buffer, u64)],
    ) {
        let binding_offset = self.bindings.len() as u32;
        for &(slot, buf, offset) in buffers {
            self.bindings.push(QuenchIcbBufferBinding {
                slot,
                _pad: 0,
                buffer: buf.raw_ptr(),
                offset,
            });
        }
        self.ops.push(QuenchIcbOpDesc {
            cmd_index,
            tg_mem_bytes,
            pipeline: pipeline.raw_ptr(),
            grid,
            tg,
            binding_offset,
            binding_count: buffers.len() as u16,
            barrier_before: barrier_before as u16,
        });
    }

    pub(crate) fn ops(&self) -> &[QuenchIcbOpDesc] {
        &self.ops
    }

    pub(crate) fn bindings(&self) -> &[QuenchIcbBufferBinding] {
        &self.bindings
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remap_gpu_address_range_rewrites_matching_offsets_only() {
        let mut prog = Program::new();
        prog.push_dispatch(
            0,
            [1, 1, 1],
            [32, 1, 1],
            0,
            BarrierMode::None,
            &[
                ArgBinding::gpu_address(0, 0x1000_0000),
                ArgBinding::gpu_address(1, 0x1000_0400),
                ArgBinding::gpu_address(2, 0x2000_0000),
                ArgBinding::gpu_address(3, 0x1001_0000), // exact end (exclusive)
            ],
        );

        let mut copy = Program::with_capacity(4, 8);
        copy.copy_from(&prog);
        let remapped = copy.remap_gpu_address_range(0x1000_0000, 0x1_0000, 0x5000_0000);
        assert_eq!(remapped, 2);
        assert_eq!(copy.bindings()[0].value, 0x5000_0000);
        assert_eq!(copy.bindings()[1].value, 0x5000_0400);
        assert_eq!(copy.bindings()[2].value, 0x2000_0000);
        assert_eq!(copy.bindings()[3].value, 0x1001_0000);
        // Zero-length or identical base is a no-op.
        assert_eq!(copy.remap_gpu_address_range(0x5000_0000, 0, 0x6000_0000), 0);
        assert_eq!(
            copy.remap_gpu_address_range(0x5000_0000, 0x1_0000, 0x5000_0000),
            0
        );
    }
}
