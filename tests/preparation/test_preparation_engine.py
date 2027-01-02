"""Comprehensive unit tests for the recipe-free M1 ``smelt`` preparation engine."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from smelt.cli import main as smelt_cli_main
from smelt.components.capacity import ProgramKind, VisionCapacity
from smelt.components.completion import COMPLETION_HEADER_WORDS, CompletionFieldIndex
from smelt.components.sampling import DefaultSamplingParameters
from smelt.components.state import ContinuationPoolLayout, StateRegion
from smelt.direct import DirectRequest, DirectRunner, philox4x32_10
from smelt.preparation import (
    EXECUTION_ABI_VERSION,
    INGOT_PAGE_ALIGN_BYTES,
    METAL4_STRIDE_ALIGN_BYTES,
    MODEL_CONTRACT_VERSION,
    ORDERED_STAGES,
    PAYLOAD_FORMAT_VERSION,
    POISON_PATTERN_BYTES,
    STATE_ALIGN_BYTES,
    ArgBindingKind,
    BarrierKind,
    CacheGeometryContract,
    CheckpointContractError,
    CoreStorage,
    DeviceProfile,
    DirectWeightLoader,
    DynamicCapacityGroup,
    FrontendContract,
    ImageLayoutKind,
    ImagePreprocessorKind,
    IngotOutputFormat,
    InputIndexingKind,
    KernelTacticSelector,
    M5_PRO_ROOFLINE_PROFILE,
    OpType,
    PagePlaneContract,
    PreparationStage,
    PreparedBuildArtifacts,
    ProgramCatalog,
    ProgramRecorder,
    ProgramSignature,
    ReasoningParserContract,
    ReasoningParserKind,
    RebuildManifest,
    RelocationKind,
    RuntimeCoreExporter,
    ScalePlaneDescRecord,
    ScratchArenaPlanner,
    ScratchTensorRequest,
    ServingContractSpec,
    Sizing,
    StateAccessKind,
    StorageClass,
    SymbolicArgBinding,
    TensorDescRecord,
    ToolParserContract,
    ToolParserKind,
    TuningCache,
    TypedRelocation,
    ValueSourceKind,
    VocabContract,
    WeightTensorHandle,
    compute_compile_cache_key,
    iter_weight_handles,
    make_poison_buffer,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
    plan_catalog_scratch,
    total_weight_bytes,
    validate_program_kind,
    validate_quant_contract_shapes,
    weight_container,
    write_aligned_ingot_safetensors,
)


def test_core_storage_four_classes_and_transient_retirement() -> None:
    storage = CoreStorage(rank=0)
    w = storage.allocate_persistent("w0", 4096)
    assert w.alignment == INGOT_PAGE_ALIGN_BYTES
    assert w.aligned_nbytes == INGOT_PAGE_ALIGN_BYTES

    r = storage.allocate_retained("r0", 512)
    assert r.alignment == STATE_ALIGN_BYTES

    s = storage.allocate_scratch_arena("scratch_arena", 1024)
    assert s.storage_class is StorageClass.SCRATCH_ARENA
    assert s.nbytes == 1024

    # Alignment enforcement per class
    with pytest.raises(ValueError, match="16384"):
        storage.allocate_persistent("bad_w", 1024, alignment=256)
    with pytest.raises(ValueError, match="256"):
        storage.allocate_retained("bad_r", 1024, alignment=128)

    # Dynamic groups: 1 STATE_ROWS per rank, 1+ KV_PAGES planes
    state_alloc = storage.allocate_dynamic(
        "state.pool",
        Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=512, maximum=32),
        planned_units=16,
    )
    assert state_alloc.nbytes == 16 * 512
    with pytest.raises(ValueError, match="Only one STATE_ROWS"):
        storage.allocate_dynamic(
            "state.pool2",
            Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=512, maximum=32),
        )

    kv0 = storage.allocate_dynamic(
        "kv.k", Sizing(DynamicCapacityGroup.KV_PAGES, unit_bytes=4096, maximum=64), planned_units=8
    )
    kv1 = storage.allocate_dynamic(
        "kv.v", Sizing(DynamicCapacityGroup.KV_PAGES, unit_bytes=4096, maximum=64), planned_units=8
    )
    assert len(storage.kv_plane_allocations) == 2
    assert (kv0.id, kv1.id) == tuple(a.id for a in storage.kv_plane_allocations)

    # Transient allocations only inside context manager and retired on exit.
    with pytest.raises(RuntimeError, match="transient_scope"):
        storage._allocate_transient_internal(
            name="leaked", nbytes=256, alignment=128, dtype="u8", shape=()
        )

    with storage.transient_scope("load_weights") as scope:
        t1 = scope.allocate("tmp_buf", 8192, alignment=METAL4_STRIDE_ALIGN_BYTES)
        assert t1.storage_class is StorageClass.TRANSIENT
        assert not t1.retired
        assert storage.summary().active_transient_bytes == 8192
        with pytest.raises(RuntimeError, match="Unretired TRANSIENT"):
            storage.exportable_allocations()

    assert t1.retired
    assert storage.summary().active_transient_bytes == 0
    assert storage.summary().peak_transient_bytes == 8192
    assert storage.summary().retired_transient_count == 1
    exportable = storage.exportable_allocations()
    assert all(a.storage_class is not StorageClass.TRANSIENT for a in exportable)

    # Typed relocation validation
    storage.add_relocation(r.id, TypedRelocation(0, w.id, 0, RelocationKind.GPU_ADDRESS_64))
    assert len(storage.get(r.id).relocations) == 1
    with pytest.raises(ValueError, match="transient/retired"):
        storage.add_relocation(r.id, TypedRelocation(8, t1.id, 0))


def test_scratch_arena_strip_packing_and_poison_guards() -> None:
    planner = ScratchArenaPlanner("test_prog")
    planner.add("residual", 4096, first_op=0, last_op=10)
    # Disjoint per-layer temporaries should reuse the exact same offsets.
    for layer in range(6):
        op_base = 1 + layer
        planner.add(f"L{layer}.q", 2048, first_op=op_base, last_op=op_base)
        planner.add(f"L{layer}.k", 1024, first_op=op_base, last_op=op_base)

    plan = planner.plan(allocation_id=7)
    plan.verify_non_overlapping()
    assert plan.peak_bytes == 4096 + 2048 + 1024
    assert plan.naive_sum_bytes == 4096 + 6 * (2048 + 1024)
    assert plan.compression_ratio > 2.5
    for b in plan.bindings:
        assert b.allocation_id == 7
        assert b.byte_offset % STATE_ALIGN_BYTES == 0

    # Poison guard redzones for qualification
    guarded = planner.plan(allocation_id=7, poison_guard_bytes=256)
    guarded.verify_non_overlapping()
    assert guarded.peak_bytes > plan.peak_bytes
    for b in guarded.bindings:
        assert b.poison_before_offset == b.byte_offset - 256
        assert b.poison_after_offset == b.byte_offset + b.aligned_nbytes

    # Poison pattern buffer
    pbuf = make_poison_buffer(16)
    assert bytes(pbuf[:4]) == POISON_PATTERN_BYTES
    assert bytes(pbuf[12:16]) == POISON_PATTERN_BYTES

    # Multi-program catalog strip-packing
    cat = plan_catalog_scratch(
        {
            "small": [ScratchTensorRequest("a", 1024, 0, 1)],
            "large": [
                ScratchTensorRequest("x", 8192, 0, 2),
                ScratchTensorRequest("y", 4096, 1, 1),
            ],
        },
        allocation_id=7,
    )
    cat.verify_all()
    assert cat.peak_bytes == 12_288
    assert cat.peak_program_name == "large"


def test_persistent_weight_container_and_direct_weight_loader(tmp_path: Path) -> None:
    @weight_container
    @dataclass
    class ToyWeights:
        embed: WeightTensorHandle
        proj: WeightTensorHandle
        bias: WeightTensorHandle

    storage = CoreStorage()
    tw = ToyWeights(
        embed=persistent_empty(storage, "embed", (16, 32), "bf16"),
        proj=persistent_zeros(storage, "proj", (32, 32), "fp32"),
        bias=persistent_copy(storage, "bias", np.arange(32, dtype=np.float32)),
    )
    handles = list(iter_weight_handles(tw))
    assert [h.name for h in handles] == ["embed", "proj", "bias"]
    assert total_weight_bytes(tw, aligned=True) == 3 * INGOT_PAGE_ALIGN_BYTES
    assert total_weight_bytes(tw, aligned=False) == (16 * 32 * 2) + (32 * 32 * 4) + (32 * 4)

    # Write a 16 KiB aligned ingot safetensors file + config.json and test lazy DirectWeightLoader.
    w_arr = np.zeros((16, 32), dtype=np.uint32)  # 4-bit packed for K=256 -> w_cols=32
    s_arr = np.ones((16, 4), dtype=np.float32)   # group_size=64 -> scales_cols=4
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({"quantization": {"bits": 4, "group_size": 64}}),
        encoding="utf-8",
    )
    st_path = write_aligned_ingot_safetensors(
        ckpt_dir / "model.safetensors",
        {
            "layer0.weight": ("U32", w_arr.shape, w_arr.tobytes()),
            "layer0.scales": ("F32", s_arr.shape, s_arr.tobytes()),
        },
        metadata={"format": "test-ingot"},
    )

    with DirectWeightLoader(st_path, is_ingot_core=True, require_16k_alignment=True) as loader:
        qinfo = loader.validate_config_quant_contract()
        assert qinfo["quantized"] is True
        assert qinfo["validated_pairs"] == 1
        loaded_s = loader.get_tensor("layer0.scales")
        np.testing.assert_array_equal(loaded_s, s_arr)

    # Shape refutation catches bits*group mismatch and .g_idx rejection
    validate_quant_contract_shapes(
        bits=4, group_size=64, weight_shape=(16, 32), scales_shape=(16, 4), in_features=256
    )
    with pytest.raises(CheckpointContractError, match="Quant contract mismatch"):
        validate_quant_contract_shapes(
            bits=4, group_size=64, weight_shape=(16, 32), scales_shape=(16, 2)
        )
    with pytest.raises(CheckpointContractError, match="g_idx"):
        validate_quant_contract_shapes(
            bits=4,
            group_size=64,
            weight_shape=(16, 32),
            scales_shape=(16, 4),
            tensor_names=("layer0.g_idx",),
        )


def test_programs_recorder_catalog_validation_and_banned_kinds() -> None:
    for banned in ("proposal", "verification", "packed_speculative"):
        with pytest.raises(ValueError, match="Banned program kind"):
            validate_program_kind(banned)

    # All 11 serving kinds + StartupTuning + SpeculativeDraft + ENCODE + 3 DIFFUSION_* kinds
    # + 3 dynamic weight-patching adapter kinds (PATCH_BEGIN / PATCH_ACCUMULATE / PATCH_COMMIT).
    assert len(list(ProgramKind)) == 20
    for kind in ProgramKind:
        assert validate_program_kind(kind.value) is kind

    # 31-slot MTL4ArgumentTable cap enforced.
    with pytest.raises(ValueError, match="out of range"):
        SymbolicArgBinding.buffer(31, allocation_id=1)

    # Coupled UE8M0 scale-stride check on TensorDescRecord (K=2880 -> S_elems=3072 -> 96 B, not 90 B).
    with pytest.raises(ValueError, match="Coupled UE8M0 scale-stride mismatch"):
        TensorDescRecord(
            id=1,
            name="bad_mxfp4",
            dtype="fp4_e2m1",
            dimensions=(2880, 128),
            strides=(1, 3072),
            data_allocation_id=1,
            scale_plane=ScalePlaneDescRecord(
                scale_allocation_id=2, scale_byte_offset=0, scale_row_stride_bytes=90
            ),
        )

    storage = CoreStorage()
    buf_a = storage.allocate_retained("buf_a", 4096)
    buf_b = storage.allocate_retained("buf_b", 4096)
    frame_a = storage.allocate_retained("frame_idx", 256)
    seq_a = storage.allocate_retained("sub_seq", 256)

    sig = ProgramSignature(
        name="decode_b1",
        kind=ProgramKind.DECODE,
        batch_capacity=1,
        token_capacity=1,
        allows_dual_frame_pipeline=True,
    )
    rec = ProgramRecorder(sig)
    rec.bind_input(frame_a.id, ValueSourceKind.FRAME_INDEX)
    rec.bind_input(seq_a.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    rec.dispatch(
        "gemm_bf16",
        "gemm_bf16_32x32",
        grid=(4, 1, 1),
        tg=(128, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, buf_a.id, 0),
            SymbolicArgBinding.buffer(1, buf_b.id, 0),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
    )
    rec.buffer_copy(
        SymbolicArgBinding.buffer(0, buf_b.id, 0),
        SymbolicArgBinding.buffer(1, buf_a.id, 0),
        nbytes=512,
        barrier_before=BarrierKind.EXEC_ONLY,
    )
    rec.buffer_fill(SymbolicArgBinding.buffer(0, buf_a.id, 0), nbytes=256, value=0)
    prog = rec.finalize()
    assert [op.op_type for op in prog.ops] == [
        OpType.COMPUTE_DISPATCH,
        OpType.BUFFER_COPY,
        OpType.BUFFER_FILL,
    ]

    catalog = ProgramCatalog()
    catalog.add_program(prog)
    catalog.validate(storage)


def _make_minimal_artifacts(
    *,
    bind_core_param_index: int | None = None,
    include_resume: bool = False,
    bind_core_param_on_resume: bool = True,
) -> PreparedBuildArtifacts:
    from smelt.preparation.contract import TEXT_FORWARD_PROGRAM_KINDS

    storage = CoreStorage(rank=0)
    w = storage.allocate_persistent("w.embed", 16_384, dtype="bf16")
    frame_a = storage.allocate_retained("abi.frame_index", 256, dtype="i32")
    seq_a = storage.allocate_retained("abi.submission_sequence", 256, dtype="i64")
    prefill_row = storage.allocate_retained("abi.prefill_row", 256, dtype="i32")
    cp_alloc = (
        storage.allocate_retained("abi.core_param_steering", 256, dtype="fp32")
        if bind_core_param_index is not None
        else None
    )
    cont_alloc = storage.allocate_dynamic(
        "state.continuation_pool",
        Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=512, maximum=16),
        planned_units=16,
    )
    storage.allocate_dynamic(
        "kv.k",
        Sizing(DynamicCapacityGroup.KV_PAGES, unit_bytes=4096, maximum=64),
        planned_units=16,
    )
    arena = storage.allocate_scratch_arena("scratch_arena", 4096)

    catalog = ProgramCatalog()
    specs = [
        ProgramSignature("init_b1", ProgramKind.INIT, batch_capacity=1),
        ProgramSignature("snapshot_b1", ProgramKind.SNAPSHOT, batch_capacity=1),
        ProgramSignature("restore_b1", ProgramKind.RESTORE, batch_capacity=1),
        ProgramSignature(
            "prefill_128",
            ProgramKind.PREFILL,
            batch_capacity=1,
            prefill_capacity=128,
            skips_lm_head=True,
        ),
        ProgramSignature(
            "terminal_prefill_128",
            ProgramKind.TERMINAL_PREFILL,
            batch_capacity=1,
            prefill_capacity=128,
            skips_lm_head=False,
        ),
        ProgramSignature(
            "decode_b1",
            ProgramKind.DECODE,
            batch_capacity=1,
            token_capacity=1,
            allows_dual_frame_pipeline=True,
        ),
        ProgramSignature(
            "decode_b4",
            ProgramKind.DECODE,
            batch_capacity=4,
            token_capacity=4,
            allows_dual_frame_pipeline=True,
        ),
        ProgramSignature(
            "mixed_b2_p128",
            ProgramKind.MIXED,
            batch_capacity=2,
            prefill_capacity=128,
            binds_prefill_row=True,
        ),
        ProgramSignature(
            "mixed_b4_p128",
            ProgramKind.MIXED,
            batch_capacity=4,
            prefill_capacity=128,
            binds_prefill_row=True,
        ),
    ]
    if include_resume:
        specs.append(
            ProgramSignature(
                "resume_b1",
                ProgramKind.RESUME,
                batch_capacity=1,
                token_capacity=1,
            )
        )
    for sig in specs:
        rec = ProgramRecorder(sig)
        rec.bind_input(frame_a.id, ValueSourceKind.FRAME_INDEX)
        rec.bind_input(seq_a.id, ValueSourceKind.SUBMISSION_SEQUENCE)
        if sig.binds_prefill_row:
            rec.bind_input(prefill_row.id, ValueSourceKind.PREFILL_ROW)
        if cp_alloc is not None and sig.kind in TEXT_FORWARD_PROGRAM_KINDS:
            if sig.kind is not ProgramKind.RESUME or bind_core_param_on_resume:
                rec.bind_input(
                    cp_alloc.id,
                    ValueSourceKind.CORE_PARAMETER,
                    byte_offset=0,
                    indexing=InputIndexingKind.SCALAR,
                    core_parameter_index=bind_core_param_index,
                )
        rec.dispatch(
            "gemm_bf16",
            "gemm_bf16_32x32",
            grid=(1, 1, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, w.id, 0),
                SymbolicArgBinding.buffer(1, arena.id, 0),
            ),
        )
        rec.register_scratch_interval("tmp", 2048, 0, 0)
        rec.record_state_access(cont_alloc.id, 0, 512, 512, StateAccessKind.READ_WRITE)
        catalog.add_program(rec.finalize())

    contract = ServingContractSpec(
        model_id="toy/model",
        identity="toy-v1",
        vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
        sampling_defaults=DefaultSamplingParameters(temperature=0.6, top_p=0.95, top_k=20),
        vision=VisionCapacity(),
        frontend=FrontendContract(
            tools=ToolParserContract(kind=ToolParserKind.XML_FUNCTION_CALL),
            reasoning=ReasoningParserContract(kind=ReasoningParserKind.THINK_TAGS),
        ),
        cache_geometry=CacheGeometryContract(
            page_tokens=64,
            planes=(PagePlaneContract("k_bf16", 4096),),
            row_plane_name="state.continuation_pool",
            row_bytes=512,
        ),
        continuation=ContinuationPoolLayout(
            total_rows=16,
            execution_rows=4,
            row_bytes=512,
            regions=(StateRegion("final_hidden", 0, 256),),
        ),
        max_active=4,
        max_sequence_tokens=8192,
        prefill_chunk_size=128,
        page_tokens=64,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=("export", "--recipe", "toy"),
            recipe_name="toy",
            arm_name="bf16",
            model_id="toy/model",
            hardware_identity=M5_PRO_ROOFLINE_PROFILE.hardware_identity,
        ),
        completion_token_capacity=0,  # verifies default resolution -> 8
    )
    return PreparedBuildArtifacts(
        storage=storage,
        catalog=catalog,
        contract=contract,
        weight_payloads={"w.embed": bytes(16_384)},
        inspection_summary={"serving_residency_limit_bytes": 1024**3},
    )


def test_serving_contract_validation_and_protobuf_wire_encoding() -> None:
    artifacts = _make_minimal_artifacts()
    c = artifacts.contract
    c.validate(artifacts.storage)
    assert c.execution_abi == EXECUTION_ABI_VERSION
    assert c.model_contract_version == MODEL_CONTRACT_VERSION
    assert c.payload_format_version == PAYLOAD_FORMAT_VERSION
    assert c.resolved_completion_token_capacity() == 8

    pb1 = c.to_protobuf_bytes()
    pb2 = c.to_protobuf_bytes()
    assert len(pb1) > 100
    assert pb1 == pb2  # deterministic wire bytes

    # Frontend enum 0 strictly rejected
    with pytest.raises(ValueError, match="UNSPECIFIED"):
        FrontendContract(tools=ToolParserContract(kind=ToolParserKind.UNSPECIFIED)).validate()
    with pytest.raises(ValueError, match="UNSPECIFIED"):
        FrontendContract(reasoning=ReasoningParserContract(kind=ReasoningParserKind.UNSPECIFIED)).validate()
    with pytest.raises(ValueError, match="UNSPECIFIED"):
        FrontendContract(image_preprocessor=ImagePreprocessorKind.UNSPECIFIED).validate()
    with pytest.raises(ValueError, match="UNSPECIFIED"):
        FrontendContract(image_layout=ImageLayoutKind.UNSPECIFIED).validate()


def test_tuning_selector_m0_roofline_and_compile_cache_keys(tmp_path: Path) -> None:
    selector = KernelTacticSelector(M5_PRO_ROOFLINE_PROFILE)
    assert selector.profile.submission.mode == "direct_cb_split_250"
    assert selector.profile.submission.ops_per_cb_split == 250

    # MXFP4: qmv4_mxfp4 at M <= M_cross; act_prescale_half + gemm_mxfp4_a16_inline at prefill
    dec_mx = selector.select_linear(precision="mxfp4", m=1, n=4096, k=2560)
    assert dec_mx.kernel_name == "qmv4_mxfp4"
    assert dec_mx.entry_point == "qmv4_mxfp4_bm1"
    assert dec_mx.prepass_kernel is None

    pref_mx = selector.select_linear(precision="mxfp4", m=512, n=9728, k=2560)
    assert pref_mx.kernel_name == "gemm_mxfp4_a16"
    assert pref_mx.entry_point == "gemm_mxfp4_a16_inline_64x64"
    assert pref_mx.prepass_kernel == "act_prescale_half"

    # QA8: qmv4_qa8 at M <= M_cross; bf16_int4_tgdequant at prefill
    dec_qa = selector.select_linear(precision="int4_qa8", m=4, n=4096, k=2560)
    assert dec_qa.kernel_name == "qmv4_qa8"
    assert dec_qa.entry_point == "qmv4_qa8_bm4"

    pref_qa = selector.select_linear(precision="int4_qa8", m=512, n=9728, k=2560)
    assert pref_qa.kernel_name == "gemm_bf16_int4"
    assert pref_qa.entry_point == "gemm_bf16_int4_tgdequant_128x64"

    # Compile cache key sensitivity: source, options, device identity
    k1 = compute_compile_cache_key(
        kernel_name="gemm_bf16", entry_point="gemm_bf16_128x64", required_threads_per_threadgroup=128
    )
    k2 = compute_compile_cache_key(
        kernel_name="gemm_bf16",
        entry_point="gemm_bf16_128x64",
        required_threads_per_threadgroup=128,
        compiler_options=("-ffast-math",),
    )
    k3 = compute_compile_cache_key(
        kernel_name="gemm_bf16",
        entry_point="gemm_bf16_128x64",
        required_threads_per_threadgroup=128,
        device=DeviceProfile(name="Apple M5 Ultra"),
    )
    assert len({k1, k2, k3}) == 3

    cache = TuningCache(tmp_path / "cache")
    cache.put(k1, {"tile": "128x64"})
    assert TuningCache(tmp_path / "cache").get(k1) == {"tile": "128x64"}


def test_nine_stage_runtime_core_exporter_directory_and_packed(tmp_path: Path) -> None:
    exporter = RuntimeCoreExporter(device=M5_PRO_ROOFLINE_PROFILE)

    # Directory export
    dir_res = exporter.export(
        recipe_name="toy",
        arm_name="bf16",
        build_fn=lambda _loader, _dev: _make_minimal_artifacts(),
        output_path=tmp_path / "out_dir",
        output_format=IngotOutputFormat.DIRECTORY,
    )
    assert tuple(s.stage for s in dir_res.stages) == ORDERED_STAGES
    assert (tmp_path / "out_dir" / "contract.pb").is_file()
    assert (tmp_path / "out_dir" / "weights.safetensors").is_file()
    # Verify emitted weights.safetensors strictly satisfies 16 KiB ingot alignment!
    with DirectWeightLoader(
        tmp_path / "out_dir" / "weights.safetensors",
        is_ingot_core=True,
        require_16k_alignment=True,
    ) as loader:
        assert loader.has_tensor("w.embed")

    # Packed single-file .safetensors export
    packed_res = exporter.export(
        recipe_name="toy",
        arm_name="bf16",
        build_fn=lambda _loader, _dev: _make_minimal_artifacts(),
        output_path=tmp_path / "toy_packed.safetensors",
        output_format=IngotOutputFormat.PACKED,
    )
    assert packed_res.output_path.is_file()
    with DirectWeightLoader(
        packed_res.output_path, is_ingot_core=True, require_16k_alignment=True
    ) as loader:
        assert loader.has_tensor("ingot.contract.pb")
        assert loader.has_tensor("ingot.archive.mtl4")
        assert loader.has_tensor("weights.w.embed")


def test_direct_runner_poison_scratch_and_philox_batch_invariance() -> None:
    # Philox subsequence=0 guard
    assert philox4x32_10(0, 42, subsequence=0) == philox4x32_10(0, 42, subsequence=0)
    with pytest.raises(ValueError, match="subsequence"):
        philox4x32_10(0, 42, subsequence=1)

    # Run target request solo (B=1)
    art1 = _make_minimal_artifacts()
    r1 = DirectRunner(
        contract=art1.contract,
        storage=art1.storage,
        catalog=art1.catalog,
        eager=True,
        poison_scratch=True,
    )
    req_solo = DirectRequest(
        request_id="target",
        prompt_tokens=tuple(range(10, 150)),  # forces chunked Prefill -> TerminalPrefill -> Decode
        max_new_tokens=5,
        seed=1337,
    )
    r1.admit(req_solo)
    steps1 = r1.run_until_complete()
    assert len(req_solo.emitted_tokens) == 5
    assert all(s.null_row_intact and s.inactive_lanes_intact for s in steps1)
    assert all(s.plan.scratch_poisoned for s in steps1)
    assert any(s.plan.program_kind is ProgramKind.PREFILL for s in steps1)
    assert any(s.plan.program_kind is ProgramKind.TERMINAL_PREFILL for s in steps1)
    assert any(s.plan.program_kind is ProgramKind.DECODE and s.plan.inflight_frames == 2 for s in steps1)

    # Snapshot + Restore check
    snap_step = r1.snapshot_request(req_solo, "ckpt0")
    rest_step = r1.restore_request(req_solo, "ckpt0")
    assert snap_step.plan.program_kind is ProgramKind.SNAPSHOT and snap_step.null_row_intact
    assert rest_step.plan.program_kind is ProgramKind.RESTORE and rest_step.null_row_intact

    # Verify Execution ABI 6 (2, C, 16 + T) completion record shape
    assert r1.completion_records.shape == (2, 4, COMPLETION_HEADER_WORDS + 8)
    last_step = steps1[-1]
    lane0_rec = last_step.completion_record_slice[0]
    assert lane0_rec[CompletionFieldIndex.GENERATED_TOKENS] == 5

    # Run identical seeded request co-scheduled with 3 noisy peers (B=4): MUST produce bit-identical tokens!
    art4 = _make_minimal_artifacts()
    r4 = DirectRunner(
        contract=art4.contract,
        storage=art4.storage,
        catalog=art4.catalog,
        eager=True,
        poison_scratch=True,
    )
    req_target_b4 = DirectRequest(
        request_id="target",
        prompt_tokens=tuple(range(10, 150)),
        max_new_tokens=5,
        seed=1337,
    )
    r4.admit(req_target_b4)
    for peer_idx in range(3):
        r4.admit(
            DirectRequest(
                request_id=f"noise-{peer_idx}",
                prompt_tokens=tuple(range(200 + peer_idx * 5, 250 + peer_idx * 5)),
                max_new_tokens=5,
                seed=9000 + peer_idx,
            )
        )
    steps4 = r4.run_until_complete()
    assert all(s.null_row_intact for s in steps4)
    assert req_target_b4.emitted_tokens == req_solo.emitted_tokens


def test_smelt_cli_plan_export_debug_serve_with_explicit_recipe(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class ExplicitToyRecipe:
        name = "toy"
        is_implemented = True

        def build_prepared_artifacts(self, **_kwargs: Any) -> PreparedBuildArtifacts:
            return _make_minimal_artifacts()

    recipes = (ExplicitToyRecipe(),)

    assert smelt_cli_main(["plan", "--recipe", "toy", "--arm", "bf16", "--json"], recipes=recipes) == 0
    plan_data = json.loads(capsys.readouterr().out)
    assert plan_data["program_count"] == 9

    out_dir = tmp_path / "cli_ingot"
    assert (
        smelt_cli_main(
            ["export", "--recipe", "toy", "--arm", "bf16", "--output", str(out_dir), "--json"],
            recipes=recipes,
        )
        == 0
    )
    exp_data = json.loads(capsys.readouterr().out)
    assert len(exp_data["stages"]) == 9
    assert (out_dir / "contract.pb").is_file()

    assert (
        smelt_cli_main(
            [
                "debug-serve",
                "--recipe",
                "toy",
                "--arm",
                "bf16",
                "--direct",
                "--eager",
                "--prompt-tokens",
                "64",
                "--decode-steps",
                "3",
                "--json",
            ],
            recipes=recipes,
        )
        == 0
    )
    dbg_data = json.loads(capsys.readouterr().out)
    assert dbg_data["all_null_rows_intact"] is True
    assert len(dbg_data["requests"]["diag-0"]) == 3


def test_h4_core_parameter_and_deduplicated_arg_bindings_pb() -> None:
    """H4 & M5: CoreParameterSpec tag 22, ValueSourceKind.CORE_PARAMETER=43, all-op arg_bindings, vision enums."""
    from smelt.components.vision_delivery import (
        ImageLayoutSelector,
        ImagePreprocessorSelector,
        VisionDeliveryContract,
    )
    from smelt.preparation.contract import CoreParameterSpec

    # M5: all 5 preprocessors and 4 layouts synced with runtime_core.proto
    assert [int(x) for x in ImagePreprocessorSelector] == [0, 1, 2, 3, 4, 5]
    assert [int(x) for x in ImageLayoutSelector] == [0, 1, 2, 3, 4]
    VisionDeliveryContract(
        preprocessor=ImagePreprocessorSelector.PADDED_GRID,
        layout=ImageLayoutSelector.CLASS_TOKEN,
        max_image_pixels=512 * 512,
    ).validate()

    # H4: CoreParameterSpec + CORE_PARAMETER=43 + core_parameter_index + multi-op arg_bindings
    art = _make_minimal_artifacts(bind_core_param_index=0)
    extra_alloc = art.storage.allocate_retained("abi.core_param_steering_extra", 256, dtype="fp32")
    second_w = art.storage.allocate_persistent("w.second", 16_384, dtype="bf16")
    rec = ProgramRecorder(
        ProgramSignature(name="decode_b1_steered", kind=ProgramKind.DECODE, batch_capacity=1, token_capacity=1)
    )
    rec.bind_input(
        extra_alloc.id,
        ValueSourceKind.CORE_PARAMETER,
        byte_offset=0,
        indexing=InputIndexingKind.SCALAR,
        core_parameter_index=0,
    )
    rec.dispatch(
        "op_a",
        "op_a_entry",
        grid=(1, 1, 1),
        tg=(32, 1, 1),
        bindings=(SymbolicArgBinding.buffer(0, extra_alloc.id, 0),),
    )
    rec.dispatch(
        "op_b",
        "op_b_entry",
        grid=(1, 1, 1),
        tg=(32, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, extra_alloc.id, 0),  # duplicate of op 0
            SymbolicArgBinding.buffer(1, second_w.id, 256),  # unique to op 1!
        ),
    )
    art.catalog.add_program(rec.finalize())
    art.contract.core_parameters = (
        CoreParameterSpec(
            name="steering_scale",
            default_value=0.0,
            min_value=0.0,
            max_value=1.0,
            affects_prefix_cache=True,
            parameter_index=0,
        ),
    )
    pb = art.contract.to_protobuf_bytes()
    assert b"steering_scale" in pb
    assert art.contract.to_dict()["core_parameters"][0]["name"] == "steering_scale"

    # Decode tag 15 (arg_bindings) inside the decode_b1_steered graph message to verify op 1's binding is emitted
    from smelt.preparation.contract import _encode_graph_pb

    g_pb = _encode_graph_pb(art.catalog.get("decode_b1_steered"))
    # Parse top-level fields of GraphContract protobuf
    idx = 0
    arg_binding_payloads: list[bytes] = []
    value_binding_payloads: list[bytes] = []
    while idx < len(g_pb):
        tag = 0
        shift = 0
        while True:
            b = g_pb[idx]
            idx += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        field_no, wire = tag >> 3, tag & 0x7
        if wire == 0:
            while g_pb[idx] & 0x80:
                idx += 1
            idx += 1
        elif wire == 2:
            ln = 0
            shift = 0
            while True:
                b = g_pb[idx]
                idx += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            chunk = g_pb[idx : idx + ln]
            idx += ln
            if field_no == 15:
                arg_binding_payloads.append(chunk)
            elif field_no == 10:
                value_binding_payloads.append(chunk)
    # Exactly 2 deduplicated arg_bindings across both ops (slot 0 extra_alloc + slot 1 second_w)!
    assert len(arg_binding_payloads) == 2
    assert len(value_binding_payloads) == 1
    # Tag 3 = source 43 (0x18 0x2b), Tag 7 = core_parameter_index 0 (0x38 0x00)
    assert b"\x18\x2b" in value_binding_payloads[0]
    assert b"\x38\x00" in value_binding_payloads[0]

    # CRITICAL #2: ToolParserKind includes DELIMITED_ARGS_JSON=9 & TAGGED_CALL_BRACE=10
    assert int(ToolParserKind.DELIMITED_ARGS_JSON) == 9
    assert int(ToolParserKind.TAGGED_CALL_BRACE) == 10
    FrontendContract(tools=ToolParserContract(kind=ToolParserKind.DELIMITED_ARGS_JSON)).validate()
    FrontendContract(tools=ToolParserContract(kind=ToolParserKind.TAGGED_CALL_BRACE)).validate()

    # MEDIUM #8: Undeclared CORE_PARAMETER index MUST fail ServingContractSpec.validate()
    bad_art = _make_minimal_artifacts()
    bad_alloc = bad_art.storage.allocate_retained("abi.bad_cp", 256, dtype="fp32")
    bad_rec = ProgramRecorder(
        ProgramSignature(name="decode_b1_bad_cp", kind=ProgramKind.DECODE, batch_capacity=1, token_capacity=1)
    )
    bad_rec.bind_input(
        bad_alloc.id,
        ValueSourceKind.CORE_PARAMETER,
        byte_offset=0,
        indexing=InputIndexingKind.SCALAR,
        core_parameter_index=7,
    )
    bad_rec.dispatch(
        "op_x",
        "op_x_entry",
        grid=(1, 1, 1),
        tg=(32, 1, 1),
        bindings=(SymbolicArgBinding.buffer(0, bad_alloc.id, 0),),
    )
    bad_art.catalog.add_program(bad_rec.finalize())
    with pytest.raises(ValueError, match="CORE_PARAMETER index 7"):
        bad_art.contract.validate(bad_art.storage)


def test_resume_program_missing_core_parameter_binding_fails_validation() -> None:
    """Muse-Glimmer v4 §1.3 #8 guard: EVERY text forward program INCLUDING RESUME must bind all CoreParameters."""
    from smelt.preparation.contract import CoreParameterSpec

    cp = CoreParameterSpec(
        name="steering_scale",
        default_value=0.0,
        min_value=0.0,
        max_value=2.0,
        affects_prefix_cache=True,
        parameter_index=0,
    )

    # RESUME missing declared CoreParameter index 0 MUST fail ServingContractSpec.validate()!
    bad_art = _make_minimal_artifacts(
        bind_core_param_index=0,
        include_resume=True,
        bind_core_param_on_resume=False,
    )
    bad_art.contract.core_parameters = (cp,)
    with pytest.raises(ValueError, match=r"resume_b1.*resume.*CORE_PARAMETER.*\[0\]"):
        bad_art.contract.validate(bad_art.storage)

    # Once RESUME binds CORE_PARAMETER index 0 (while INIT/SNAPSHOT/RESTORE omit it), validate() passes!
    good_art = _make_minimal_artifacts(
        bind_core_param_index=0,
        include_resume=True,
        bind_core_param_on_resume=True,
    )
    good_art.contract.core_parameters = (cp,)
    good_art.contract.validate(good_art.storage)


def test_compute_dispatch_indirect_record_serialize_and_validate() -> None:
    """OpType.COMPUTE_DISPATCH_INDIRECT = 3 records, validates alignment/bounds, and matches forge JSON schema."""
    from smelt.preparation.programs import ProgramBuilder

    assert int(OpType.COMPUTE_DISPATCH_INDIRECT) == 3

    storage = CoreStorage(rank=0)
    frame_a = storage.allocate_retained("executor.frame_index", 256, dtype="int32")
    seq_a = storage.allocate_retained("executor.submission_sequence", 256, dtype="int64")
    ind_a = storage.allocate_retained("retained.indirect_args", 64, dtype="uint32")
    out_a = storage.allocate_retained("retained.out", 256, dtype="uint32")

    builder = ProgramBuilder(
        ProgramSignature(
            name="decode_indirect_b1",
            kind=ProgramKind.DECODE,
            batch_capacity=1,
            token_capacity=1,
        )
    )
    builder.bind_input(frame_a.id, ValueSourceKind.FRAME_INDEX)
    builder.bind_input(seq_a.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    builder.dispatch(
        "write_grid",
        "write_grid_entry",
        grid=(1, 1, 1),
        tg=(1, 1, 1),
        bindings=(SymbolicArgBinding.buffer(0, ind_a.id, 16),),
    )
    builder.dispatch_indirect(
        "indirect_worker",
        "indirect_worker_entry",
        ind_a.id,
        16,
        tg=(64, 1, 1),
        bindings=(SymbolicArgBinding.buffer(0, out_a.id, 0),),
        tg_mem_bytes=256,
        barrier_before=BarrierKind.DEVICE_FLUSH,
    )
    prog = builder.finalize()
    assert prog.op_count == 2
    assert prog.unique_entry_points() == ("write_grid_entry", "indirect_worker_entry")
    assert prog.dispatch_counts() == {"write_grid_entry": 1, "indirect_worker_entry": 1}

    ind_op = prog.ops[1]
    assert ind_op.op_type is OpType.COMPUTE_DISPATCH_INDIRECT
    assert ind_op.indirect_allocation_id == ind_a.id
    assert ind_op.indirect_offset == 16
    bundle_op = ind_op.to_bundle_op(pipeline_idx=1)
    assert bundle_op == {
        "op": "compute_dispatch_indirect",
        "pipeline_idx": 1,
        "indirect_allocation_id": ind_a.id,
        "indirect_offset": 16,
        "tg": [64, 1, 1],
        "tg_mem_bytes": 256,
        "barrier_before": 2,
        "bindings": [
            {
                "slot": 0,
                "kind": "buffer_offset",
                "allocation_id": out_a.id,
                "byte_offset": 0,
            }
        ],
    }

    catalog = ProgramCatalog()
    catalog.add_program(prog)
    assert catalog.unique_kernels() == (
        ("write_grid", "write_grid_entry"),
        ("indirect_worker", "indirect_worker_entry"),
    )
    catalog.validate(storage)

    # Unaligned indirect_offset MUST fail immediately.
    bad_align = ProgramBuilder(
        ProgramSignature(name="bad_align", kind=ProgramKind.DECODE, batch_capacity=1, token_capacity=1)
    )
    with pytest.raises(ValueError, match="4-byte aligned"):
        bad_align.dispatch_indirect(
            "indirect_worker",
            "indirect_worker_entry",
            ind_a.id,
            2,
            tg=(32, 1, 1),
            bindings=(),
        )

    # Out-of-bounds indirect_offset + 12 > nbytes (56 + 12 = 68 > 64) MUST fail catalog.validate().
    oob_builder = ProgramBuilder(
        ProgramSignature(name="oob_ind", kind=ProgramKind.DECODE, batch_capacity=1, token_capacity=1)
    )
    oob_builder.bind_input(frame_a.id, ValueSourceKind.FRAME_INDEX)
    oob_builder.bind_input(seq_a.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    oob_builder.dispatch_indirect(
        "indirect_worker",
        "indirect_worker_entry",
        ind_a.id,
        56,
        tg=(32, 1, 1),
        bindings=(),
    )
    bad_cat = ProgramCatalog()
    bad_cat.add_program(oob_builder.finalize())
    with pytest.raises(ValueError, match="exceeds allocation"):
        bad_cat.validate(storage)

    # SymbolicArgBinding as indirect_buf adds byte_offset + indirect_offset cleanly.
    ref_builder = ProgramBuilder(
        ProgramSignature(name="ref_ind", kind=ProgramKind.DECODE, batch_capacity=1, token_capacity=1)
    )
    ref_builder.bind_input(frame_a.id, ValueSourceKind.FRAME_INDEX)
    ref_builder.bind_input(seq_a.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    ref_builder.dispatch_indirect(
        "indirect_worker",
        "indirect_worker_entry",
        SymbolicArgBinding.buffer(0, ind_a.id, 40),
        12,  # 40 + 12 = 52; 52 + 12 == 64 -> exact boundary OK!
        tg=(32, 1, 1),
        bindings=(),
    )
    ref_prog = ref_builder.finalize()
    assert ref_prog.ops[0].indirect_offset == 52
    ok_cat = ProgramCatalog()
    ok_cat.add_program(ref_prog)
    ok_cat.validate(storage)


def test_speculative_draft_and_draft_tokens_contract() -> None:
    """2-Phase split-speculative ProgramKind.SPECULATIVE_DRAFT (13) + ValueSourceKind.DRAFT_TOKENS (46)."""
    from smelt.preparation.contract import EmbeddingTableDesc

    assert ProgramKind.SPECULATIVE_DRAFT.value == "speculative_draft"
    assert int(ValueSourceKind.DRAFT_TOKENS) == 46

    storage = CoreStorage()
    buf_a = storage.allocate_retained("buf_a", 4096)
    frame_a = storage.allocate_retained("frame_idx", 256)
    seq_a = storage.allocate_retained("sub_seq", 256)
    draft_tok_buf = storage.allocate_retained("abi.draft_tokens", 64)
    emb_rows_buf = storage.allocate_retained("abi.emb_rows", 4096)

    def _build_contract(
        *,
        draft_name: str = "spec_b1_d3__draft",
        draft_batch: int = 1,
        bind_draft_tokens: bool = True,
        draft_tok_offset: int = 0,
        bind_emb_on_draft: bool = False,
    ) -> ServingContractSpec:
        verify_rec = ProgramRecorder(
            ProgramSignature(
                name="spec_b1_d3",
                kind=ProgramKind.SPECULATIVE,
                batch_capacity=1,
                token_capacity=4,
                draft_tokens=3,
                verify_tokens=4,
                packed_token_capacity=4,
            )
        )
        verify_rec.bind_input(frame_a.id, ValueSourceKind.FRAME_INDEX)
        verify_rec.bind_input(seq_a.id, ValueSourceKind.SUBMISSION_SEQUENCE)
        verify_rec.bind_input(
            emb_rows_buf.id,
            ValueSourceKind.EMBEDDING_ROWS,
            indexing=InputIndexingKind.PACKED_TOKEN,
            embedding_table_id=0,
        )
        verify_rec.add_embedding_table(0)
        verify_rec.dispatch(
            "verify_k",
            "verify_entry",
            (1, 1, 1),
            (32, 1, 1),
            [SymbolicArgBinding.buffer(0, buf_a.id)],
        )

        draft_rec = ProgramRecorder(
            ProgramSignature(
                name=draft_name,
                kind=ProgramKind.SPECULATIVE_DRAFT,
                batch_capacity=draft_batch,
                token_capacity=3,
                draft_tokens=3,
                packed_token_capacity=draft_batch * 3,
            )
        )
        if bind_draft_tokens:
            draft_rec.bind_input(
                draft_tok_buf.id,
                ValueSourceKind.DRAFT_TOKENS,
                byte_offset=draft_tok_offset,
                indexing=InputIndexingKind.SUBMISSION_ROW,
            )
        if bind_emb_on_draft:
            draft_rec.bind_input(
                emb_rows_buf.id,
                ValueSourceKind.EMBEDDING_ROWS,
                indexing=InputIndexingKind.PACKED_TOKEN,
                embedding_table_id=0,
            )
        draft_rec.dispatch(
            "draft_k",
            "draft_entry",
            (1, 1, 1),
            (32, 1, 1),
            [SymbolicArgBinding.buffer(0, draft_tok_buf.id)],
        )

        cat = ProgramCatalog()
        cat.add_program(verify_rec.finalize())
        cat.add_program(draft_rec.finalize())
        return ServingContractSpec(
            model_id="test/split-spec",
            identity="test-split-spec-v1",
            vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
            sampling_defaults=DefaultSamplingParameters(temperature=0.7),
            vision=VisionCapacity(),
            frontend=FrontendContract(),
            cache_geometry=CacheGeometryContract(
                page_tokens=64,
                planes=(PagePlaneContract("kv", 1024),),
                row_bytes=256,
            ),
            continuation=ContinuationPoolLayout(
                total_rows=4,
                execution_rows=1,
                regions=(StateRegion("r0", 0, 256),),
                row_bytes=256,
            ),
            max_active=1,
            max_sequence_tokens=8192,
            prefill_chunk_size=256,
            page_tokens=64,
            catalog=cat,
            embedding_tables=(
                EmbeddingTableDesc(
                    id=0,
                    name="emb0",
                    rows=1024,
                    embedding_width=64,
                    row_bytes=128,
                    scale_row_bytes=16,
                    ngram_max_order=1,
                ),
            ),
            rebuild_manifest=RebuildManifest(
                reproduction_args=("--split-spec",),
                recipe_name="synthetic",
                arm_name="base",
                model_id="test/split-spec",
                hardware_identity="apple10",
            ),
        )

    valid_contract = _build_contract()
    valid_contract.validate(storage)
    pb_bytes = valid_contract.to_protobuf_bytes()
    assert len(pb_bytes) > 0

    with pytest.raises(ValueError, match="no matching SPECULATIVE"):
        _build_contract(draft_name="other__draft").validate(storage)

    with pytest.raises(ValueError, match="batch_capacity"):
        _build_contract(draft_batch=2).validate(storage)

    with pytest.raises(ValueError, match="EMBEDDING_ROWS"):
        _build_contract(bind_emb_on_draft=True).validate(storage)

    with pytest.raises(ValueError, match="DRAFT_TOKENS"):
        _build_contract(bind_draft_tokens=False).validate(storage)

    with pytest.raises(ValueError, match="available bytes"):
        _build_contract(draft_tok_offset=60).validate(storage)


def test_vision_auxiliary_program_exempt_from_frame_sync_and_core_params() -> None:
    """Auxiliary ProgramKind.VISION (11) validates cleanly without FRAME_INDEX/SUBMISSION_SEQUENCE or CORE_PARAMETER."""
    from smelt.preparation.contract import (
        CoreParameterSpec,
        ImageLayoutKind,
        ImagePreprocessorKind,
    )

    storage = CoreStorage()
    img_buf = storage.allocate_retained("abi.image_tensor", 65_536)
    slot_buf = storage.allocate_retained("abi.request_slots", 256)
    qlen_buf = storage.allocate_retained("abi.query_lengths", 256)
    feat_buf = storage.allocate_retained("retained.vision_features", 4096)
    frame_buf = storage.allocate_retained("executor.frame_index", 256)
    seq_buf = storage.allocate_retained("executor.submission_sequence", 256)
    param_buf = storage.allocate_retained("abi.core_param0", 256)

    vision_rec = ProgramRecorder(
        ProgramSignature(
            name="vision_encode",
            kind=ProgramKind.VISION,
            batch_capacity=1,
            token_capacity=64,
            packed_token_capacity=64,
        )
    )
    vision_rec.bind_input(img_buf.id, ValueSourceKind.IMAGE_TENSOR, indexing=InputIndexingKind.SCALAR)
    vision_rec.bind_input(slot_buf.id, ValueSourceKind.REQUEST_SLOT, indexing=InputIndexingKind.SUBMISSION_ROW)
    vision_rec.bind_input(qlen_buf.id, ValueSourceKind.QUERY_LENGTH, indexing=InputIndexingKind.SUBMISSION_ROW)
    vision_rec.dispatch(
        "vision_k",
        "vision_entry",
        (1, 1, 1),
        (32, 1, 1),
        [
            SymbolicArgBinding.buffer(0, img_buf.id),
            SymbolicArgBinding.buffer(1, feat_buf.id),
        ],
    )

    decode_rec = ProgramRecorder(
        ProgramSignature(
            name="decode_b1",
            kind=ProgramKind.DECODE,
            batch_capacity=1,
            token_capacity=1,
        )
    )
    decode_rec.bind_input(frame_buf.id, ValueSourceKind.FRAME_INDEX)
    decode_rec.bind_input(seq_buf.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    decode_rec.bind_input(
        param_buf.id,
        ValueSourceKind.CORE_PARAMETER,
        indexing=InputIndexingKind.SUBMISSION_ROW,
        core_parameter_index=0,
    )
    decode_rec.dispatch(
        "decode_k",
        "decode_entry",
        (1, 1, 1),
        (32, 1, 1),
        [SymbolicArgBinding.buffer(0, feat_buf.id)],
    )

    cat = ProgramCatalog()
    cat.add_program(vision_rec.finalize())
    cat.add_program(decode_rec.finalize())
    cat.validate(storage)

    spec = ServingContractSpec(
        model_id="test/vision-aux",
        identity="test-vision-aux-v1",
        vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
        sampling_defaults=DefaultSamplingParameters(temperature=0.7),
        vision=VisionCapacity(
            max_images_per_request=2,
            patches_per_feature=4,
            patch_capacities=(4, 16, 64),
            patch_size=16,
            image_token_id=10,
            image_newline_token_id=12,
        ),
        frontend=FrontendContract(
            image_preprocessor=ImagePreprocessorKind.PATCH_MERGE,
            image_layout=ImageLayoutKind.MERGED_SPATIAL_2X2,
            position_dimensions=2,
        ),
        cache_geometry=CacheGeometryContract(
            page_tokens=64,
            planes=(PagePlaneContract("kv", 1024),),
            row_bytes=256,
        ),
        continuation=ContinuationPoolLayout(
            total_rows=4,
            execution_rows=1,
            regions=(StateRegion("r0", 0, 256),),
            row_bytes=256,
        ),
        max_active=1,
        max_sequence_tokens=8192,
        prefill_chunk_size=256,
        page_tokens=64,
        catalog=cat,
        core_parameters=(
            CoreParameterSpec(
                name="steer_scale",
                parameter_index=0,
                default_value=0.0,
                min_value=-1.0,
                max_value=1.0,
            ),
        ),
        rebuild_manifest=RebuildManifest(
            reproduction_args=("--vision-aux",),
            recipe_name="synthetic",
            arm_name="base",
            model_id="test/vision-aux",
            hardware_identity="apple10",
        ),
    )
    spec.validate(storage)
    assert spec.to_dict()["vision"]["patch_size"] == 16
    assert spec.to_dict()["vision"]["image_token_id"] == 10
    assert spec.to_dict()["vision"]["image_newline_token_id"] == 12
    assert len(spec.to_protobuf_bytes()) > 0


def test_vision_capacity_patch_size_tokens_and_grid_thw_source() -> None:
    """VisionCapacity patch_size/image_token_id/image_newline_token_id + ValueSourceKind.VISION_GRID_THW=47."""
    from smelt.preparation.contract import ImageLayoutKind, ImagePreprocessorKind

    assert int(ValueSourceKind.VISION_GRID_THW) == 47

    # Default text-only VisionCapacity encodes all zeros.
    text_only = VisionCapacity()
    text_only.validate()
    assert text_only.patch_size == 0
    assert text_only.image_token_id == 0
    assert text_only.image_newline_token_id == 0
    assert text_only.image_end_token_id == 0

    # Non-zero new fields rejected on text-only VisionCapacity.
    for kwargs in (
        {"patch_size": 16},
        {"image_token_id": 10},
        {"image_newline_token_id": 12},
        {"image_end_token_id": 13},
    ):
        with pytest.raises(ValueError, match="text-only VisionCapacity"):
            VisionCapacity(**kwargs).validate()

    # Valid patch_size (0 default, 8..=64) passes; out-of-range rejected.
    for ok_ps in (0, 8, 14, 16, 64):
        VisionCapacity(
            max_images_per_request=2,
            patches_per_feature=4,
            patch_capacities=(16, 64),
            patch_size=ok_ps,
            image_token_id=10,
            image_newline_token_id=12,
            image_end_token_id=13,
        ).validate()

    for bad_ps in (1, 7, 65, 128):
        with pytest.raises(ValueError, match="patch_size"):
            VisionCapacity(
                max_images_per_request=2,
                patches_per_feature=4,
                patch_capacities=(16, 64),
                patch_size=bad_ps,
            ).validate()

    # image_end_token_id != 0 requires image_newline_token_id != 0 and patches_per_feature == 4.
    with pytest.raises(ValueError, match="image_end_token_id"):
        VisionCapacity(
            max_images_per_request=2,
            patches_per_feature=4,
            patch_capacities=(16, 64),
            patch_size=16,
            image_token_id=10,
            image_newline_token_id=0,
            image_end_token_id=13,
        ).validate()
    with pytest.raises(ValueError, match="image_end_token_id"):
        VisionCapacity(
            max_images_per_request=2,
            patches_per_feature=2,
            patch_capacities=(16, 64),
            patch_size=16,
            image_token_id=10,
            image_newline_token_id=12,
            image_end_token_id=13,
        ).validate()

    # Bind ValueSourceKind.VISION_GRID_THW on ProgramKind.VISION and serialize to protobuf.
    storage = CoreStorage()
    img_buf = storage.allocate_retained("abi.image_tensor", 65_536)
    grid_buf = storage.allocate_retained("abi.vision_grid_thw", 256)
    feat_buf = storage.allocate_retained("retained.vision_features", 4096)

    vrec = ProgramRecorder(
        ProgramSignature(
            name="vision_encode",
            kind=ProgramKind.VISION,
            batch_capacity=1,
            token_capacity=64,
            packed_token_capacity=64,
        )
    )
    vrec.bind_input(img_buf.id, ValueSourceKind.IMAGE_TENSOR, indexing=InputIndexingKind.SCALAR)
    vrec.bind_input(grid_buf.id, ValueSourceKind.VISION_GRID_THW, indexing=InputIndexingKind.SCALAR)
    vrec.dispatch(
        "vision_k",
        "vision_entry",
        (1, 1, 1),
        (32, 1, 1),
        [
            SymbolicArgBinding.buffer(0, img_buf.id),
            SymbolicArgBinding.buffer(1, grid_buf.id),
            SymbolicArgBinding.buffer(2, feat_buf.id),
        ],
    )

    cat = ProgramCatalog()
    cat.add_program(vrec.finalize())
    cat.validate(storage)

    spec = ServingContractSpec(
        model_id="test/vision-grid-thw",
        identity="test-vision-grid-thw-v1",
        vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
        sampling_defaults=DefaultSamplingParameters(temperature=0.7),
        vision=VisionCapacity(
            max_images_per_request=4,
            patches_per_feature=4,
            patch_capacities=(16, 64),
            patch_size=16,
            image_token_id=10,
            image_newline_token_id=12,
            image_end_token_id=13,
        ),
        frontend=FrontendContract(
            image_preprocessor=ImagePreprocessorKind.PATCH_MERGE,
            image_layout=ImageLayoutKind.MERGED_SPATIAL_2X2,
            position_dimensions=2,
        ),
        cache_geometry=CacheGeometryContract(
            page_tokens=64,
            planes=(PagePlaneContract("kv", 1024),),
            row_bytes=256,
        ),
        continuation=ContinuationPoolLayout(
            total_rows=4,
            execution_rows=1,
            regions=(StateRegion("r0", 0, 256),),
            row_bytes=256,
        ),
        max_active=1,
        max_sequence_tokens=8192,
        prefill_chunk_size=256,
        page_tokens=64,
        catalog=cat,
        rebuild_manifest=RebuildManifest(
            reproduction_args=("--vision-grid-thw",),
            recipe_name="synthetic",
            arm_name="base",
            model_id="test/vision-grid-thw",
            hardware_identity="apple10",
        ),
    )
    spec.validate(storage)
    d = spec.to_dict()
    assert d["vision"] == {
        "feature_slots": 0,
        "features_per_request": 0,
        "max_images": 4,
        "patches_per_feature": 4,
        "patch_capacities": [16, 64],
        "patch_size": 16,
        "image_token_id": 10,
        "image_newline_token_id": 12,
        "image_end_token_id": 13,
    }
    assert any(inp["source"] == 47 for inp in d["graphs"][0]["inputs"])
    assert len(spec.to_protobuf_bytes()) > 0

# ---------------------------------------------------------------------------
# Wave 1 parity: #1529 planner page rounding, #1336 reasoning_effort wire,
# #1525 ProgramKind.ENCODE + ValueSource 48..50
# ---------------------------------------------------------------------------


def test_planner_minimum_pages_for_request_ceiling_and_prefill_chunk_guard() -> None:
    from dataclasses import replace

    from smelt.preparation.contract import minimum_pages_for_request

    # Canonical ceiling rounding matching forge's div_ceil.
    assert minimum_pages_for_request(16) == 512
    assert minimum_pages_for_request(32) == 256
    assert minimum_pages_for_request(64) == 128
    assert minimum_pages_for_request(128) == 64
    assert minimum_pages_for_request(256) == 32
    assert minimum_pages_for_request(64, 1) == 1
    assert minimum_pages_for_request(64, 8193) == 129
    assert minimum_pages_for_request(256, 8193) == 33
    assert minimum_pages_for_request(64, 0) == 0
    for bad_page_tokens in (0, -16):
        with pytest.raises(ValueError, match="page_tokens"):
            minimum_pages_for_request(bad_page_tokens)
    with pytest.raises(ValueError, match="min_request_tokens"):
        minimum_pages_for_request(64, -1)

    artifacts = _make_minimal_artifacts()
    contract = artifacts.contract
    # prefill_chunk_size == max_sequence_tokens remains valid.
    replace(contract, prefill_chunk_size=contract.max_sequence_tokens).validate()
    with pytest.raises(ValueError, match="prefill_chunk_size"):
        replace(contract, prefill_chunk_size=contract.max_sequence_tokens + 1).validate()
    with pytest.raises(ValueError, match="prefill_chunk_size"):
        replace(contract, prefill_chunk_size=0).validate()


def test_frontend_reasoning_effort_wire_parity_1336() -> None:
    from smelt.preparation.contract import _encode_frontend_pb

    frontend = FrontendContract(
        supported_reasoning_efforts=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="low",
    )
    frontend.validate()
    assert frontend.to_dict()["supported_reasoning_efforts"] == [
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ]
    assert frontend.to_dict()["default_reasoning_effort"] == "low"

    pb = _encode_frontend_pb(frontend)
    # repeated string supported_reasoning_efforts = 8 (tag 0x42)
    # string default_reasoning_effort = 9 (tag 0x4a)
    assert b"\x42\x04none" in pb
    assert b"\x42\x03low" in pb
    assert b"\x4a\x03low" in pb

    # Empty lists/default encode no fields 8 or 9.
    empty_pb = _encode_frontend_pb(FrontendContract())
    assert b"\x42" not in empty_pb
    assert b"\x4a" not in empty_pb

    # Validation: non-empty lowercase unique, default must be supported when set.
    for bad_supported in (
        ("",),
        ("HIGH",),
        ("low", "low"),
        (" low",),
        ("low ",),
        ("low effort",),
        ("lowé",),
    ):
        with pytest.raises(ValueError, match="supported_reasoning_efforts|Duplicate"):
            FrontendContract(supported_reasoning_efforts=bad_supported).validate()
    with pytest.raises(ValueError, match="default_reasoning_effort"):
        FrontendContract(
            supported_reasoning_efforts=("none", "low"),
            default_reasoning_effort="high",
        ).validate()
    with pytest.raises(ValueError, match="default_reasoning_effort"):
        FrontendContract(default_reasoning_effort="low").validate()
    with pytest.raises(ValueError, match="default_reasoning_effort"):
        FrontendContract(
            supported_reasoning_efforts=("none", "low"),
            default_reasoning_effort="LOW",
        ).validate()


def _make_encode_only_contract() -> ServingContractSpec:
    storage = CoreStorage()
    state_buf = storage.allocate_retained("abi.encode_state", 4096)
    frame_buf = storage.allocate_retained("executor.frame_index", 256)
    seq_buf = storage.allocate_retained("executor.submission_sequence", 256)
    prefix_buf = storage.allocate_retained("abi.shared_prefix_length", 256)
    emb_buf = storage.allocate_retained("abi.embedding_f32", 4096)
    score_buf = storage.allocate_retained("abi.score_f32", 256)

    rec = ProgramRecorder(
        ProgramSignature(
            name="encode_b1",
            kind=ProgramKind.ENCODE,
            batch_capacity=1,
            token_capacity=128,
            prefill_capacity=128,
        )
    )
    rec.bind_input(frame_buf.id, ValueSourceKind.FRAME_INDEX)
    rec.bind_input(seq_buf.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    rec.bind_input(prefix_buf.id, ValueSourceKind.SHARED_PREFIX_LENGTH)
    rec.bind_input(emb_buf.id, ValueSourceKind.EMBEDDING_F32)
    rec.bind_input(score_buf.id, ValueSourceKind.SCORE_F32)
    rec.dispatch(
        "encode_k",
        "encode_entry",
        (1, 1, 1),
        (32, 1, 1),
        [SymbolicArgBinding.buffer(0, state_buf.id)],
    )
    catalog = ProgramCatalog()
    catalog.add_program(rec.finalize())

    spec = ServingContractSpec(
        model_id="test/encode-only",
        identity="test-encode-only-v1",
        vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
        sampling_defaults=DefaultSamplingParameters(temperature=0.7),
        vision=VisionCapacity(),
        frontend=FrontendContract(
            supported_reasoning_efforts=("none", "low", "high"),
            default_reasoning_effort="none",
        ),
        cache_geometry=CacheGeometryContract(
            page_tokens=0,
            planes=(),
            row_plane_name="",
            row_bytes=0,
        ),
        continuation=ContinuationPoolLayout(
            total_rows=0,
            execution_rows=0,
            regions=(),
            row_bytes=0,
        ),
        max_active=4,
        max_sequence_tokens=4096,
        prefill_chunk_size=0,
        page_tokens=0,
        state_rows_per_request=0,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=("--encode-only",),
            recipe_name="synthetic",
            arm_name="base",
            model_id="test/encode-only",
            hardware_identity="apple10",
        ),
    )
    spec.validate(storage)
    return spec


def test_encode_only_serving_contract_and_wire_enum_parity_1525() -> None:
    from dataclasses import replace

    from smelt.preparation.contract import ValueSource, _PROGRAM_KIND_TO_PROTO

    assert ProgramKind.ENCODE.value == "encode"
    assert ProgramKind("encode") is ProgramKind.ENCODE
    assert _PROGRAM_KIND_TO_PROTO[ProgramKind.ENCODE] == 16
    assert ValueSource is ValueSourceKind
    assert int(ValueSourceKind.SHARED_PREFIX_LENGTH) == 48
    assert int(ValueSourceKind.EMBEDDING_F32) == 49
    assert int(ValueSourceKind.SCORE_F32) == 50

    spec = _make_encode_only_contract()
    assert spec.is_encode_only()
    pb = spec.to_protobuf_bytes()
    assert len(pb) > 0
    d = spec.to_dict()
    assert d["page_tokens"] == 0
    assert d["continuation"]["state_rows_per_request"] == 0
    assert d["graphs"][0]["kind"] == ProgramKind.ENCODE.value == "encode"
    assert b"\x10\x10" in pb  # GraphContract.kind = 16 (ProgramKind.ENCODE)
    sources = {inp["source"] for inp in d["graphs"][0]["inputs"]}
    assert {48, 49, 50}.issubset(sources)
    assert d["frontend"]["supported_reasoning_efforts"] == ["none", "low", "high"]
    assert d["frontend"]["default_reasoning_effort"] == "none"

    # Empty program catalogs are not encode-only.
    assert not replace(spec, catalog=ProgramCatalog()).is_encode_only()

    # Mixing a DECODE graph makes the contract autoregressive and restores strict rules.
    storage = CoreStorage()
    frame_buf = storage.allocate_retained("executor.frame_index", 256)
    seq_buf = storage.allocate_retained("executor.submission_sequence", 256)
    out_buf = storage.allocate_retained("abi.decode_out", 256)
    decode_rec = ProgramRecorder(
        ProgramSignature(
            name="decode_b1",
            kind=ProgramKind.DECODE,
            batch_capacity=1,
            token_capacity=1,
        )
    )
    decode_rec.bind_input(frame_buf.id, ValueSourceKind.FRAME_INDEX)
    decode_rec.bind_input(seq_buf.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    decode_rec.dispatch(
        "decode_k",
        "decode_entry",
        (1, 1, 1),
        (32, 1, 1),
        [SymbolicArgBinding.buffer(0, out_buf.id)],
    )
    mixed_catalog = ProgramCatalog()
    mixed_catalog.add_program(spec.catalog.get("encode_b1"))
    mixed_catalog.add_program(decode_rec.finalize())
    mixed = replace(spec, catalog=mixed_catalog)
    assert not mixed.is_encode_only()
    with pytest.raises(ValueError, match="8192|page_tokens"):
        mixed.validate(storage)

    # Direct cache geometry still rejects zero page tokens without encode-only context.
    with pytest.raises(ValueError, match="page_tokens"):
        CacheGeometryContract(
            page_tokens=0,
            planes=(),
            row_bytes=256,
        ).validate()

    # Autoregressive strictness preserved: valid page_tokens and max context floor enforced.
    artifacts = _make_minimal_artifacts()
    with pytest.raises(ValueError, match="8192"):
        replace(artifacts.contract, max_sequence_tokens=1024).validate()


def test_build_hub_config_json_fields_and_publisher(tmp_path: Path) -> None:
    from smelt.preparation.runtime_core import build_hub_config_json

    artifacts = _make_minimal_artifacts()
    contract = artifacts.contract
    base = build_hub_config_json(contract, hardware_identity="apple-silicon-test")
    assert base == {
        "architectures": ["SuperalloyIngot"],
        "execution_abi": int(contract.execution_abi),
        "hardware_identity": "apple-silicon-test",
        "identity": str(contract.identity),
        "max_sequence_tokens": int(contract.max_sequence_tokens),
        "model_contract_version": int(contract.model_contract_version),
        "model_id": str(contract.model_id),
        "model_type": "superalloy_ingot",
        "output_format": "directory",
        "payload_format_version": int(contract.payload_format_version),
        "target_platform": "apple-silicon-metal4",
    }
    assert "publisher" not in base

    with_publisher = build_hub_config_json(
        contract,
        hardware_identity="apple-silicon-test",
        publisher_id="pub-org",
        output_format=IngotOutputFormat.PACKED,
    )
    assert with_publisher["publisher"] == "pub-org"
    assert with_publisher["output_format"] == "packed"

    # Directory export writes config.json alongside contract.pb / weights.safetensors.
    exporter = RuntimeCoreExporter(device=M5_PRO_ROOFLINE_PROFILE)
    result = exporter.export(
        recipe_name="toy",
        arm_name="bf16",
        build_fn=lambda _loader, _dev: _make_minimal_artifacts(),
        output_path=tmp_path / "hf_dir",
        output_format=IngotOutputFormat.DIRECTORY,
    )
    config_path = tmp_path / "hf_dir" / "config.json"
    assert config_path.is_file()
    raw_text = config_path.read_text(encoding="utf-8")
    assert raw_text.endswith("\n")
    assert raw_text == (
        json.dumps(
            build_hub_config_json(
                _make_minimal_artifacts().contract,
                hardware_identity=M5_PRO_ROOFLINE_PROFILE.hardware_identity,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    parsed = json.loads(raw_text)
    assert parsed["architectures"] == ["SuperalloyIngot"]
    assert parsed["model_type"] == "superalloy_ingot"
    assert parsed["target_platform"] == "apple-silicon-metal4"
    assert parsed["output_format"] == "directory"
    assert "config.json" in result.emitted_files
    assert (tmp_path / "hf_dir" / "contract.pb").is_file()
    assert (tmp_path / "hf_dir" / "weights.safetensors").is_file()


def test_directory_export_via_crucible_writes_hub_config_json(tmp_path: Path) -> None:
    from smelt.preparation.runtime_core import build_hub_config_json

    crossings: list[dict[str, Any]] = []

    class _FakeCrucible:
        def export_ingot(
            self,
            contract_payload_json: str,
            weight_payloads: dict[str, bytes],
            compiled_archive_path: str | None,
            out_path: str,
            output_format: str,
            signing_key: str | None,
            publisher_id: str | None,
            program_bundle_json: str | None,
            frontend_assets: dict[str, bytes] | None,
            speculative_arg: dict[str, Any] | None,
        ) -> dict[str, Any]:
            out = Path(out_path)
            out.mkdir(parents=True, exist_ok=True)
            (out / "contract.pb").write_bytes(b"crucible-contract")
            (out / "weights.safetensors").write_bytes(b"crucible-weights")
            crossings.append(
                {
                    "output_format": output_format,
                    "publisher_id": publisher_id,
                    "compiled_archive_path": compiled_archive_path,
                }
            )
            return {
                "output_path": str(out),
                "contract_sha256": "a" * 64,
            }

    exporter = RuntimeCoreExporter(device=M5_PRO_ROOFLINE_PROFILE)
    exporter._crucible = _FakeCrucible()  # type: ignore[assignment]
    result = exporter.export(
        recipe_name="toy",
        arm_name="bf16",
        build_fn=lambda _loader, _dev: _make_minimal_artifacts(),
        output_path=tmp_path / "crucible_dir",
        output_format=IngotOutputFormat.DIRECTORY,
        publisher_id="pub-crucible",
        use_crucible=True,
    )

    assert crossings == [
        {
            "output_format": "directory",
            "publisher_id": "pub-crucible",
            "compiled_archive_path": None,
        }
    ]
    assert result.used_crucible is True
    config_path = tmp_path / "crucible_dir" / "config.json"
    assert config_path.is_file()
    raw_text = config_path.read_text(encoding="utf-8")
    assert raw_text.endswith("\n")
    assert raw_text == (
        json.dumps(
            build_hub_config_json(
                _make_minimal_artifacts().contract,
                hardware_identity=M5_PRO_ROOFLINE_PROFILE.hardware_identity,
                publisher_id="pub-crucible",
                output_format=IngotOutputFormat.DIRECTORY,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    parsed = json.loads(raw_text)
    assert parsed["architectures"] == ["SuperalloyIngot"]
    assert parsed["model_type"] == "superalloy_ingot"
    assert parsed["target_platform"] == "apple-silicon-metal4"
    assert parsed["output_format"] == "directory"
    assert parsed["publisher"] == "pub-crucible"
    assert "config.json" in result.emitted_files
    assert "contract.json" not in result.emitted_files


def _assert_ingot_valid_hardware_identity(raw: str) -> None:
    """Mirror ``ingot/src/contract.rs::validate_hardware_identity`` contract."""
    trimmed = raw.strip()
    assert trimmed, "hardware_identity must be non-empty"
    if trimmed in ("apple10", "apple10-metal4"):
        return
    parts = trimmed.split(":")
    assert len(parts) == 3, f"malformed hardware_identity {raw!r}"
    family, chip, os_build = parts
    assert family == "apple10", f"unsupported hardware_identity family {family!r} in {raw!r}"
    assert chip and os_build, f"empty chip/os_build in {raw!r}"


def test_device_profile_hardware_identity_canonical_ingot_schema(tmp_path: Path) -> None:
    default_hw = M5_PRO_ROOFLINE_PROFILE.hardware_identity
    assert default_hw == "apple10:m5-pro:27.2.1"
    assert "|" not in default_hw
    _assert_ingot_valid_hardware_identity(default_hw)

    ultra_hw = DeviceProfile(name="Apple M5 Ultra", macos_version="25D2128").hardware_identity
    assert ultra_hw == "apple10:m5-ultra:25D2128"
    _assert_ingot_valid_hardware_identity(ultra_hw)
    assert ultra_hw != default_hw

    legacy_family_hw = DeviceProfile(gpu_family="apple10-metal4").hardware_identity
    assert legacy_family_hw == "apple10:m5-pro:27.2.1"
    _assert_ingot_valid_hardware_identity(legacy_family_hw)

    minimal_hw = DeviceProfile(name="", hw_model="", macos_version="").hardware_identity
    assert minimal_hw == "apple10"
    _assert_ingot_valid_hardware_identity(minimal_hw)

    sanitized_hw = DeviceProfile(
        name="Apple M5:Pro|Custom", macos_version="27.2.1:beta"
    ).hardware_identity
    assert sanitized_hw == "apple10:m5-pro-custom:27.2.1-beta"
    _assert_ingot_valid_hardware_identity(sanitized_hw)

    # Verify RuntimeCoreExporter emits the canonical identity into crucible_payload and config.json.
    captured_payloads: list[dict[str, Any]] = []

    class _CapturingCrucible:
        def export_ingot(
            self,
            contract_payload_json: str,
            weight_payloads: dict[str, bytes],
            compiled_archive_path: str | None,
            out_path: str,
            output_format: str,
            signing_key: str | None,
            publisher_id: str | None,
            program_bundle_json: str | None,
            frontend_assets: dict[str, bytes] | None,
            speculative_arg: dict[str, Any] | None,
        ) -> dict[str, Any]:
            captured_payloads.append(json.loads(contract_payload_json))
            out = Path(out_path)
            out.mkdir(parents=True, exist_ok=True)
            (out / "model.safetensors").write_bytes(b"stub")
            return {"output_path": str(out), "contract_sha256": "b" * 64}

    exporter = RuntimeCoreExporter(device=M5_PRO_ROOFLINE_PROFILE)
    exporter._crucible = _CapturingCrucible()  # type: ignore[assignment]
    exporter.export(
        recipe_name="toy",
        arm_name="bf16",
        build_fn=lambda _loader, _dev: _make_minimal_artifacts(),
        output_path=tmp_path / "canonical_hw_dir",
        output_format=IngotOutputFormat.DIRECTORY,
        use_crucible=True,
    )
    assert len(captured_payloads) == 1
    _assert_ingot_valid_hardware_identity(captured_payloads[0]["hardware_identity"])
    assert captured_payloads[0]["hardware_identity"] == "apple10:m5-pro:27.2.1"
    cfg = json.loads((tmp_path / "canonical_hw_dir" / "config.json").read_text(encoding="utf-8"))
    assert cfg["hardware_identity"] == "apple10:m5-pro:27.2.1"


def test_runtime_core_exporter_preserves_custom_named_scratch_arena(tmp_path: Path) -> None:
    def _build_with_custom_scratch(*, with_requests: bool) -> PreparedBuildArtifacts:
        storage = CoreStorage(rank=0)
        w = storage.allocate_persistent("w.embed", 16_384, dtype="bf16", shape=(64, 128))
        frame = storage.allocate_retained("abi.frame_index", 256, dtype="i32")
        seq = storage.allocate_retained("abi.submission_sequence", 256, dtype="i64")
        cont = storage.allocate_dynamic(
            "state.continuation_pool",
            Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=512, maximum=16),
            planned_units=16,
        )
        storage.allocate_dynamic(
            "kv.layer0.k",
            Sizing(DynamicCapacityGroup.KV_PAGES, unit_bytes=4096, maximum=64),
            planned_units=8,
        )
        custom_arena = storage.allocate_scratch_arena("scratch.custom_recipe", 4096)

        # Explicit conflicting-name allocation still raises ValueError.
        with pytest.raises(ValueError, match="already registered"):
            storage.allocate_scratch_arena("scratch_arena", 4096)

        rec = ProgramRecorder(
            ProgramSignature(
                name="decode_b1",
                kind=ProgramKind.DECODE,
                batch_capacity=1,
                token_capacity=1,
                state_rows_per_request=1,
            ),
        )
        rec.bind_input(frame.id, ValueSourceKind.FRAME_INDEX)
        rec.bind_input(seq.id, ValueSourceKind.SUBMISSION_SEQUENCE)
        rec.dispatch(
            "gemm_bf16",
            "gemm_bf16_128x64",
            grid=(1, 1, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, w.id, 0),
                SymbolicArgBinding.buffer(1, custom_arena.id, 0),
            ),
        )
        if with_requests:
            rec.register_scratch_interval("act_tmp", 20_000, first_op=0, last_op=0)
        rec.record_state_access(cont.id, 0, 512, 512, StateAccessKind.READ_WRITE)
        catalog = ProgramCatalog()
        catalog.add_program(rec.finalize())

        contract = ServingContractSpec(
            model_id="toy/custom-scratch",
            identity="toy-custom-scratch-v1",
            vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
            sampling_defaults=DefaultSamplingParameters(temperature=0.7, top_p=0.95),
            vision=VisionCapacity(),
            frontend=FrontendContract(position_dimensions=1),
            cache_geometry=CacheGeometryContract(
                page_tokens=64,
                planes=(PagePlaneContract("kv.layer0.k", 4096),),
                row_plane_name="state.continuation_pool",
                row_bytes=512,
            ),
            continuation=ContinuationPoolLayout(
                total_rows=16,
                execution_rows=4,
                row_bytes=512,
                regions=(StateRegion("final_hidden", 0, 256),),
            ),
            max_active=4,
            max_sequence_tokens=8192,
            prefill_chunk_size=128,
            page_tokens=64,
            catalog=catalog,
            rebuild_manifest=RebuildManifest(
                reproduction_args=("export", "--recipe", "toy"),
                recipe_name="toy",
                arm_name="bf16",
                model_id="toy/custom-scratch",
                hardware_identity=M5_PRO_ROOFLINE_PROFILE.hardware_identity,
            ),
        )
        return PreparedBuildArtifacts(
            storage=storage,
            catalog=catalog,
            contract=contract,
            weight_payloads={"w.embed": bytes(16_384)},
        )

    exporter = RuntimeCoreExporter(device=M5_PRO_ROOFLINE_PROFILE)

    # Case 1: custom-named SCRATCH_ARENA with no scratch_requests preserves pre-allocated size & name.
    res_static = exporter.export(
        recipe_name="toy",
        arm_name="bf16",
        build_fn=lambda _loader, _dev: _build_with_custom_scratch(with_requests=False),
        output_path=tmp_path / "custom_scratch_static",
        output_format=IngotOutputFormat.DIRECTORY,
    )
    assert res_static.scratch_peak_bytes == 4096
    allocs_static = json.loads(
        (tmp_path / "custom_scratch_static" / "allocations.json").read_text(encoding="utf-8")
    )["allocations"]
    scratch_allocs_static = [a for a in allocs_static if a["storage_class"] == "scratch_arena"]
    assert len(scratch_allocs_static) == 1
    assert scratch_allocs_static[0]["name"] == "scratch.custom_recipe"
    assert scratch_allocs_static[0]["nbytes"] == 4096

    # Case 2: custom-named SCRATCH_ARENA with scratch_requests grows via Stage 7 strip-packing.
    res_packed = exporter.export(
        recipe_name="toy",
        arm_name="bf16",
        build_fn=lambda _loader, _dev: _build_with_custom_scratch(with_requests=True),
        output_path=tmp_path / "custom_scratch_packed",
        output_format=IngotOutputFormat.DIRECTORY,
    )
    assert res_packed.scratch_peak_bytes >= 32_768
    stage7 = next(s for s in res_packed.stages if s.stage is PreparationStage.STRIP_PACK_SCRATCH)
    assert stage7.details["scratch_peak_bytes"] == res_packed.scratch_peak_bytes
    allocs_packed = json.loads(
        (tmp_path / "custom_scratch_packed" / "allocations.json").read_text(encoding="utf-8")
    )["allocations"]
    scratch_allocs_packed = [a for a in allocs_packed if a["storage_class"] == "scratch_arena"]
    assert len(scratch_allocs_packed) == 1
    assert scratch_allocs_packed[0]["name"] == "scratch.custom_recipe"
    assert scratch_allocs_packed[0]["nbytes"] == res_packed.scratch_peak_bytes
    assert stage7.details["scratch_allocation_id"] == scratch_allocs_packed[0]["id"]

