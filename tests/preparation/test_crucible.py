"""End-to-end tests for the M1 PyO3 ``superalloy_crucible`` preparation bridge.

Verifies:
1. ``PreparationArena`` (16 KiB / 256 B / 128 B alignment, LCM, blockwise K=2880->3072 stride,
   transient retirement, host UMA memory reporting) and ``release_page_cache`` via ``flux``.
2. ``compile_mtl4_archive`` (MSL 4.1, ``CaptureBinaries = 2`` ONLY, 4 MiB zstd chunks).
3. ``export_ingot`` & ``verify_ingot`` (16 KiB-aligned directory & packed ``.safetensors``,
   Protobuf ``PreparedContract`` validation, Ed25519 ``ProtectedCore`` signing, tamper rejection).
4. ``QualificationReplay`` (zero-JIT ``quench_archive_open`` from exported ``ingot``,
   ``0x7FC0_DEAD`` poisoned-scratch replay, bitwise Python-vs-Metal-4 parity).
5. Full 9-stage ``RuntimeCoreExporter`` integration in ``smelt/preparation/runtime_core.py``.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

import superalloy_crucible
from smelt.components.capacity import ProgramKind, VisionCapacity
from smelt.components.sampling import DefaultSamplingParameters
from smelt.components.state import ContinuationPoolLayout, StateRegion
from smelt.preparation import (
    ORDERED_STAGES,
    CacheGeometryContract,
    CoreStorage,
    DynamicCapacityGroup,
    FrontendContract,
    IngotOutputFormat,
    M5_PRO_ROOFLINE_PROFILE,
    PagePlaneContract,
    PreparedBuildArtifacts,
    ProgramCatalog,
    ProgramRecorder,
    ProgramSignature,
    ReasoningParserContract,
    ReasoningParserKind,
    RebuildManifest,
    RuntimeCoreExporter,
    ServingContractSpec,
    Sizing,
    StateAccessKind,
    SymbolicArgBinding,
    ToolParserContract,
    ToolParserKind,
    ValueSourceKind,
    VocabContract,
)

TWO_STAGE_MSL_4_1 = """
#include <metal_stdlib>
using namespace metal;

kernel void stage1_affine_to_scratch(
    device const float* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* scratch [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    scratch[tid] = input[tid] * weights[tid] + 1.5f;
}

kernel void stage2_scratch_to_output(
    device const float* scratch [[buffer(0)]],
    device float* output [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    output[tid] = scratch[tid] * 2.0f - 0.5f;
}
"""


def _build_crucible_artifacts(
    *,
    weights_f32: np.ndarray,
    signing_key_hex: str | None = None,
    publisher_id: str | None = None,
) -> PreparedBuildArtifacts:
    storage = CoreStorage(rank=0)
    # Pad weights payload to 16 KiB page alignment for persistent allocation
    raw_weights = weights_f32.astype(np.float32).tobytes()
    padded_weights = raw_weights + bytes(max(0, 16_384 - len(raw_weights)))

    w_alloc = storage.allocate_persistent("w.scale", len(padded_weights), dtype="fp32")
    in_alloc = storage.allocate_retained("retained.input", 4096, dtype="fp32")
    out_alloc = storage.allocate_retained("retained.output", 4096, dtype="fp32")
    frame_alloc = storage.allocate_retained("abi.frame_index", 256, dtype="i32")
    seq_alloc = storage.allocate_retained("abi.submission_sequence", 256, dtype="i64")
    cont_alloc = storage.allocate_dynamic(
        "state.continuation_pool",
        Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=512, maximum=16),
        planned_units=16,
    )
    storage.allocate_dynamic(
        "kv.layer0.k",
        Sizing(DynamicCapacityGroup.KV_PAGES, unit_bytes=4096, maximum=64),
        planned_units=16,
    )
    scratch_alloc = storage.allocate_scratch_arena("scratch_arena", 4096)

    catalog = ProgramCatalog()
    sig = ProgramSignature(
        name="decode_b1",
        kind=ProgramKind.DECODE,
        batch_capacity=1,
        token_capacity=1,
        allows_dual_frame_pipeline=True,
    )
    rec = ProgramRecorder(sig)
    rec.bind_input(frame_alloc.id, ValueSourceKind.FRAME_INDEX)
    rec.bind_input(seq_alloc.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    rec.dispatch(
        "two_stage_affine",
        "stage1_affine_to_scratch",
        grid=(4, 1, 1),
        tg=(64, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, w_alloc.id, 0),
            SymbolicArgBinding.buffer(1, in_alloc.id, 0),
            SymbolicArgBinding.buffer(2, scratch_alloc.id, 0),
        ),
    )
    rec.dispatch(
        "two_stage_affine",
        "stage2_scratch_to_output",
        grid=(4, 1, 1),
        tg=(64, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, scratch_alloc.id, 0),
            SymbolicArgBinding.buffer(1, out_alloc.id, 0),
        ),
    )
    rec.register_scratch_interval("stage1_tmp", 1024, 0, 1)
    rec.record_state_access(cont_alloc.id, 0, 512, 512, StateAccessKind.READ_WRITE)
    catalog.add_program(rec.finalize())

    contract = ServingContractSpec(
        model_id="org/crucible-smoke-model",
        identity="crucible-smoke-v1",
        vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
        sampling_defaults=DefaultSamplingParameters(temperature=0.7, top_p=0.95, top_k=40),
        vision=VisionCapacity(),
        frontend=FrontendContract(
            tools=ToolParserContract(kind=ToolParserKind.XML_FUNCTION_CALL),
            reasoning=ReasoningParserContract(kind=ReasoningParserKind.THINK_TAGS),
        ),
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
            reproduction_args=("export", "--recipe", "smoke"),
            recipe_name="smoke",
            arm_name="fp32",
            model_id="org/crucible-smoke-model",
            hardware_identity=M5_PRO_ROOFLINE_PROFILE.hardware_identity,
        ),
        completion_token_capacity=0,  # verifies default resolution -> 8 in Rust ingot
    )

    kernel_sources = (
        {
            "name": "stage1_affine_to_scratch",
            "label": "stage1_affine_to_scratch",
            "source_utf8": TWO_STAGE_MSL_4_1,
            "include_dir": None,
            "req_threads_x": 0,
            "support_icb": False,
        },
        {
            "name": "stage2_scratch_to_output",
            "label": "stage2_scratch_to_output",
            "source_utf8": TWO_STAGE_MSL_4_1,
            "include_dir": None,
            "req_threads_x": 0,
            "support_icb": False,
        },
    )
    return PreparedBuildArtifacts(
        storage=storage,
        catalog=catalog,
        contract=contract,
        weight_payloads={"w.scale": padded_weights},
        inspection_summary={"serving_residency_limit_bytes": 1024**3},
        kernel_sources=kernel_sources,
        signing_key_hex=signing_key_hex,
        publisher_id=publisher_id,
    )


def test_crucible_constants_and_ed25519_keypair() -> None:
    assert superalloy_crucible.INGOT_PAGE_ALIGN_BYTES == 16_384
    assert superalloy_crucible.STATE_ALIGN_BYTES == 256
    assert superalloy_crucible.STRIDE_ALIGN_BYTES == 128
    assert superalloy_crucible.QUALIFICATION_ENABLED is True
    assert superalloy_crucible.POISON_PATTERN_U32 == 0x7FC0_DEAD

    sk1, pk1 = superalloy_crucible.generate_ed25519_keypair()
    sk2, pk2 = superalloy_crucible.generate_ed25519_keypair()
    assert len(sk1) == 64 and len(pk1) == 64
    assert sk1 != sk2 and pk1 != pk2


def test_preparation_arena_and_flux_page_cache_release(tmp_path: Path) -> None:
    arena = superalloy_crucible.PreparationArena()
    w = arena.allocate("weights.0", 5000, "persistent_weights")
    assert w["alignment"] == 16_384
    assert w["aligned_nbytes"] == 16_384
    assert w["offset"] == 0

    # Under-aligned persistent weight must fail deterministically
    with pytest.raises(ValueError, match="16384"):
        arena.allocate("bad_w", 1024, "persistent_weights", 256)

    r = arena.allocate("retained.0", 300, "retained_storage")
    assert r["alignment"] == 256
    assert r["aligned_nbytes"] == 512

    t = arena.allocate("tmp.0", 100, "transient")
    assert t["alignment"] == 128
    assert t["aligned_nbytes"] == 128

    rep_before = arena.report()
    assert rep_before["active_transient_bytes"] == 128
    assert rep_before["host_physical_memory_bytes"] >= 8 * 1024**3
    assert rep_before["process_rss_bytes"] > 0

    freed = arena.retire_transients()
    assert freed == 128
    rep_after = arena.report()
    assert rep_after["active_transient_bytes"] == 0
    assert rep_after["peak_transient_bytes"] == 128
    assert arena.total_bytes() == 16_384 + 512
    assert arena.peak_bytes() == 16_384 + 512 + 128

    # Alignment, LCM, and silicon-verified K=2880 -> S=3072 -> scale stride 96 B
    assert superalloy_crucible.PreparationArena.align_up(1, 16_384) == 16_384
    assert superalloy_crucible.PreparationArena.lcm_alignment([16_384, 256, 128]) == 16_384
    geo = superalloy_crucible.PreparationArena.blockwise_stride(2880, 4)
    assert geo["stride_elems"] == 3072
    assert geo["row_bytes"] == 1536
    assert geo["scale_row_stride_bytes"] == 96

    # Flux page-cache release over a 32 KiB file
    blob = tmp_path / "weights_page_cache.bin"
    blob.write_bytes(b"\x5a" * 32_768)
    rel = superalloy_crucible.release_page_cache([str(blob)])
    assert rel["files_processed"] == 1
    assert rel["bytes_released"] == 32_768


def test_compile_export_verify_and_zero_jit_poisoned_replay(tmp_path: Path) -> None:
    n = 256
    # Use exact binary (dyadic) float32 values so GPU FMA and CPU mul+add agree bit-for-bit.
    weights = (np.arange(n, dtype=np.float32) * np.float32(0.25)) + np.float32(0.5)
    inputs = (np.arange(n, dtype=np.float32) - np.float32(128.0)) * np.float32(0.5)
    expected = (inputs * weights + np.float32(1.5)) * np.float32(2.0) - np.float32(0.5)

    # 1. Compile real MSL 4.1 kernels via QuenchCompiler (CaptureBinaries = 2 ONLY)
    archive_path = tmp_path / "two_stage.mtl4archive"
    arch_meta = superalloy_crucible.compile_mtl4_archive(
        [
            {
                "name": "stage1_affine_to_scratch",
                "label": "stage1_affine_to_scratch",
                "source_utf8": TWO_STAGE_MSL_4_1,
                "include_dir": None,
                "req_threads_x": 0,
                "support_icb": False,
            },
            {
                "name": "stage2_scratch_to_output",
                "label": "stage2_scratch_to_output",
                "source_utf8": TWO_STAGE_MSL_4_1,
                "include_dir": None,
                "req_threads_x": 0,
                "support_icb": False,
            },
        ],
        str(archive_path),
    )
    assert archive_path.is_file()
    assert arch_meta["capture_binaries_only"] is True
    assert arch_meta["msl_version"] == "4.1"
    assert arch_meta["raw_nbytes"] > 0
    assert arch_meta["compressed_nbytes"] > 0
    assert len(arch_meta["chunk_sha256"]) >= 1
    assert len(arch_meta["pipelines"]) == 2

    # 2. Export signed 16 KiB-aligned packed & directory ingots
    sk_hex, pk_hex = superalloy_crucible.generate_ed25519_keypair()
    _, wrong_pk_hex = superalloy_crucible.generate_ed25519_keypair()

    artifacts = _build_crucible_artifacts(weights_f32=weights)
    contract_dict = artifacts.contract.to_dict()
    contract_dict["rank"] = artifacts.storage.rank
    contract_dict["hardware_identity"] = M5_PRO_ROOFLINE_PROFILE.hardware_identity
    contract_dict["allocations"] = [
        r.to_dict() for r in artifacts.storage.exportable_allocations()
    ]
    contract_json = json.dumps(contract_dict, sort_keys=True)

    packed_path = tmp_path / "smoke_packed.safetensors"
    packed_meta = superalloy_crucible.export_ingot(
        contract_json,
        dict(artifacts.weight_payloads),
        str(archive_path),
        str(packed_path),
        "packed",
        sk_hex,
        "superalloy-qualify",
    )
    assert packed_meta["alignment_bytes"] == 16_384
    assert packed_meta["has_mtl4_archive"] is True
    assert packed_meta["public_key_hex"] == pk_hex
    assert packed_meta["ephemeral_dev_key"] is False

    dir_path = tmp_path / "smoke_dir"
    dir_meta = superalloy_crucible.export_ingot(
        contract_json,
        dict(artifacts.weight_payloads),
        str(archive_path),
        str(dir_path),
        "directory",
        sk_hex,
        "superalloy-qualify",
    )
    assert dir_meta["output_format"] == "directory"
    assert (dir_path / "model.safetensors").is_file()

    # 3. Verify both forms in Rust `superalloy-ingot`
    ver_packed = superalloy_crucible.verify_ingot(str(packed_path), pk_hex)
    assert ver_packed["signature_verified"] is True
    assert ver_packed["alignment_verified"] is True
    assert ver_packed["contract_verified"] is True
    assert ver_packed["payloads_verified"] is True
    assert ver_packed["deployments"][0]["resolved_completion_token_capacity"] == 8
    assert ver_packed["decoded_executables"][0]["decoded_sha256"] == arch_meta["raw_sha256"]

    ver_dir = superalloy_crucible.verify_ingot(str(dir_path), pk_hex)
    assert ver_dir["signature_verified"] is True
    assert ver_dir["container_form"] == "directory"

    # Wrong public key must be rejected
    with pytest.raises(ValueError):
        superalloy_crucible.verify_ingot(str(packed_path), wrong_pk_hex)

    # Null VisionCapacity must be rejected by Rust PreparedContract::validate()
    bad_contract = dict(contract_dict)
    bad_contract["vision"] = None
    with pytest.raises(ValueError, match="VisionCapacity"):
        superalloy_crucible.export_ingot(
            json.dumps(bad_contract),
            dict(artifacts.weight_payloads),
            None,
            str(tmp_path / "bad.safetensors"),
            "packed",
            sk_hex,
            "superalloy-qualify",
        )

    # 4. Zero-JIT QualificationReplay from exported signed ingot with 0x7FC0_DEAD poisoned scratch!
    replay = superalloy_crucible.QualificationReplay.from_ingot(str(packed_path), pk_hex)
    w_id = artifacts.storage.by_name("w.scale").id
    in_id = artifacts.storage.by_name("retained.input").id
    out_id = artifacts.storage.by_name("retained.output").id
    scratch_id = artifacts.storage.by_name("scratch_arena").id
    assert replay.scratch_ids() == [scratch_id]

    p0 = replay.load_pipeline("stage1_affine_to_scratch", "stage1_affine_to_scratch")
    p1 = replay.load_pipeline("stage2_scratch_to_output", "stage2_scratch_to_output")
    assert p0["zero_jit_archive"] is True
    assert p1["zero_jit_archive"] is True

    replay.write_buffer(in_id, inputs.tobytes(), 0)
    step = replay.replay_program(
        [
            {
                "op_type": "compute_dispatch",
                "pipeline_label": "stage1_affine_to_scratch",
                "grid": [n // 64, 1, 1],
                "tg": [64, 1, 1],
                "barrier_before": "none",
                "bindings": [
                    {"slot": 0, "allocation_id": w_id, "byte_offset": 0},
                    {"slot": 1, "allocation_id": in_id, "byte_offset": 0},
                    {"slot": 2, "allocation_id": scratch_id, "byte_offset": 0},
                ],
            },
            {
                "op_type": "compute_dispatch",
                "pipeline_label": "stage2_scratch_to_output",
                "grid": [n // 64, 1, 1],
                "tg": [64, 1, 1],
                "barrier_before": "device_flush",
                "bindings": [
                    {"slot": 0, "allocation_id": scratch_id, "byte_offset": 0},
                    {"slot": 1, "allocation_id": out_id, "byte_offset": 0},
                ],
            },
        ],
        poison_scratch=True,
        readback_allocations=[out_id],
    )
    assert step["scratch_poisoned"] is True
    assert step["poisoned_allocations"] == [scratch_id]
    assert step["zero_jit_archive"] is True
    assert step["gpu_elapsed_us"] >= 0.0

    # Bitwise Python-vs-Metal-4 verification
    got_f32 = np.frombuffer(step["readbacks"][out_id][: n * 4], dtype=np.float32)
    np.testing.assert_array_equal(got_f32.view(np.uint32), expected.view(np.uint32))

    # Untouched tail of scratch buffer must still contain 0x7FC0_DEAD poison pattern
    scratch_tail = replay.read_buffer(scratch_id, n * 4, 16)
    expected_poison = struct.pack("<IIII", *(0x7FC0_DEAD,) * 4)
    assert scratch_tail == expected_poison


def test_runtime_core_exporter_nine_stage_crucible_directory_and_packed(tmp_path: Path) -> None:
    n = 256
    weights = np.arange(1, n + 1, dtype=np.float32) * np.float32(0.125)
    inputs = np.arange(n, dtype=np.float32) - np.float32(32.0)
    expected = (inputs * weights + np.float32(1.5)) * np.float32(2.0) - np.float32(0.5)

    sk_hex, pk_hex = superalloy_crucible.generate_ed25519_keypair()
    exporter = RuntimeCoreExporter(device=M5_PRO_ROOFLINE_PROFILE)

    for fmt, rel in (
        (IngotOutputFormat.DIRECTORY, "nine_stage_dir"),
        (IngotOutputFormat.PACKED, "nine_stage_packed.safetensors"),
    ):
        built_storage: CoreStorage | None = None

        def _build(_loader: object, _dev: object) -> PreparedBuildArtifacts:
            nonlocal built_storage
            art = _build_crucible_artifacts(
                weights_f32=weights,
                signing_key_hex=sk_hex,
                publisher_id="superalloy-pipeline",
            )
            built_storage = art.storage
            return art

        res = exporter.export(
            recipe_name="smoke",
            arm_name="fp32",
            build_fn=_build,
            output_path=tmp_path / rel,
            output_format=fmt,
        )
        assert tuple(s.stage for s in res.stages) == ORDERED_STAGES
        assert res.used_crucible is True
        assert res.archive_manifest["used_crucible"] is True

        verified = superalloy_crucible.verify_ingot(str(res.output_path), pk_hex)
        assert verified["signature_verified"] is True
        assert verified["alignment_verified"] is True
        assert verified["container_form"] == fmt.value
        assert len(verified["decoded_executables"]) == 1

        # Replay directly from the 9-stage exported ingot with zero JIT and poisoned scratch!
        assert built_storage is not None
        w_id = built_storage.by_name("w.scale").id
        in_id = built_storage.by_name("retained.input").id
        out_id = built_storage.by_name("retained.output").id
        scratch_id = built_storage.by_name("scratch_arena").id

        replay = superalloy_crucible.QualificationReplay.from_ingot(str(res.output_path), pk_hex)
        replay.load_pipeline("stage1_affine_to_scratch", "stage1_affine_to_scratch")
        replay.load_pipeline("stage2_scratch_to_output", "stage2_scratch_to_output")
        replay.write_buffer(in_id, inputs.tobytes(), 0)
        replay.replay_program(
            [
                {
                    "op_type": "compute_dispatch",
                    "pipeline_label": "stage1_affine_to_scratch",
                    "grid": [n // 64, 1, 1],
                    "tg": [64, 1, 1],
                    "bindings": [
                        {"slot": 0, "allocation_id": w_id, "byte_offset": 0},
                        {"slot": 1, "allocation_id": in_id, "byte_offset": 0},
                        {"slot": 2, "allocation_id": scratch_id, "byte_offset": 0},
                    ],
                },
                {
                    "op_type": "compute_dispatch",
                    "pipeline_label": "stage2_scratch_to_output",
                    "grid": [n // 64, 1, 1],
                    "tg": [64, 1, 1],
                    "barrier_before": "device_flush",
                    "bindings": [
                        {"slot": 0, "allocation_id": scratch_id, "byte_offset": 0},
                        {"slot": 1, "allocation_id": out_id, "byte_offset": 0},
                    ],
                },
            ],
            poison_scratch=True,
        )
        got = np.frombuffer(replay.read_buffer(out_id, 0, n * 4), dtype=np.float32)
        np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))


def test_orthogonal_tiered_slabs_contract_validation_and_protobuf_wire() -> None:
    """Pure-CPU 1:1 validation & Protobuf wire encoding for orthogonal tiered_slabs
    (tag 27), slab_staging_allocation_ids (tag 28), and ValueSourceKind.TIERED_SLAB_SLOT (63)."""
    from smelt.preparation.contract import (
        TieredSlabDesc,
        _pb_iter_fields,
        encode_serving_contract_pb,
    )
    from smelt.preparation.diffusion import (
        AudioPcmFormat,
        DiffusionDeliveryContract,
        IterationBounds,
        MediaBucketSpec,
        MediaModality,
        MediaPixelFormat,
        bind_diffusion_seed,
        bind_diffusion_step_count,
        bind_diffusion_step_index,
        bind_media_output_bytes,
        expected_visual_output_bytes,
    )
    from smelt.preparation.programs import InputIndexingKind

    assert int(ValueSourceKind.TIERED_SLAB_SLOT) == 63

    width, height = 64, 64
    vis_bytes = expected_visual_output_bytes(MediaPixelFormat.RGB8, width, height, 1)

    storage = CoreStorage(rank=0)
    storage.allocate_dynamic(
        "state.rows",
        Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=4096, maximum=4),
        planned_units=4,
    )
    scalars = storage.allocate_retained("abi.scalars", 4096, alignment=256)
    media_out = storage.allocate_retained("abi.media_out", vis_bytes, alignment=256)
    slot0 = storage.allocate_retained("slab.slot0", 32_768, alignment=16_384)
    slot1 = storage.allocate_retained("slab.slot1", 32_768, alignment=16_384)

    catalog = ProgramCatalog()
    enc = ProgramRecorder(
        ProgramSignature(
            name="diff_encode",
            kind=ProgramKind.DIFFUSION_ENCODE,
            batch_capacity=1,
            token_capacity=64,
            media_bucket_index=0,
        )
    )
    bind_diffusion_seed(enc, scalars.id, byte_offset=0)
    enc.buffer_fill(SymbolicArgBinding.buffer(0, scalars.id, 0), 16, 0)
    catalog.add_program(enc.finalize())

    den = ProgramRecorder(
        ProgramSignature(
            name="diff_denoise",
            kind=ProgramKind.DIFFUSION_DENOISE,
            batch_capacity=1,
            token_capacity=64,
            media_bucket_index=0,
        )
    )
    bind_diffusion_step_index(den, scalars.id, byte_offset=0)
    bind_diffusion_step_count(den, scalars.id, byte_offset=16)
    den.bind_input(
        slot0.id,
        ValueSourceKind.TIERED_SLAB_SLOT,
        byte_offset=0,
        indexing=InputIndexingKind.SCALAR,
    )
    den.buffer_fill(SymbolicArgBinding.buffer(0, scalars.id, 0), 16, 0)
    catalog.add_program(den.finalize())

    dec = ProgramRecorder(
        ProgramSignature(
            name="diff_decode",
            kind=ProgramKind.DIFFUSION_DECODE,
            batch_capacity=1,
            token_capacity=64,
            media_bucket_index=0,
        )
    )
    bind_media_output_bytes(dec, media_out.id, byte_offset=0)
    dec.buffer_fill(SymbolicArgBinding.buffer(0, media_out.id, 0), 16, 0)
    catalog.add_program(dec.finalize())

    slabs = (
        TieredSlabDesc(
            id=0,
            name="layer00.weights",
            layer_index=0,
            byte_length=32_768,
            data_offset=0,
            shard_filename="slabs/layer00.bin",
            shard_sha256="ab" * 32,
            pin_resident=True,
        ),
        TieredSlabDesc(
            id=1,
            name="layer01.weights",
            layer_index=1,
            byte_length=32_768,
            data_offset=16_384,
            shard_filename="slabs/layer01.bin",
            shard_sha256="cd" * 32,
            pin_resident=False,
        ),
    )

    contract = ServingContractSpec(
        model_id="org/synthetic-orthogonal-slabs",
        identity="synthetic-orthogonal-slabs-v1",
        model_contract_version=4,
        vocab=None,
        sampling_defaults=None,
        vision=VisionCapacity(),
        frontend=FrontendContract(),
        cache_geometry=CacheGeometryContract(
            page_tokens=0,
            planes=(),
            row_plane_name="state.rows",
            row_bytes=4096,
        ),
        continuation=ContinuationPoolLayout(
            total_rows=4,
            execution_rows=1,
            row_bytes=4096,
            regions=(StateRegion("latent", 0, 4096),),
        ),
        max_active=1,
        max_sequence_tokens=256,
        prefill_chunk_size=0,
        page_tokens=0,
        completion_token_capacity=8,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=("export", "--recipe", "slabs_smoke"),
            recipe_name="slabs_smoke",
            arm_name="bf16",
            model_id="org/synthetic-orthogonal-slabs",
            hardware_identity=M5_PRO_ROOFLINE_PROFILE.hardware_identity,
        ),
        diffusion=DiffusionDeliveryContract(
            modality=MediaModality.IMAGE,
            iterations=IterationBounds(min_steps=1, default_steps=4, max_steps=16),
            pixel_format=MediaPixelFormat.RGB8,
            audio_format=AudioPcmFormat.UNSPECIFIED,
            default_bucket_index=0,
            buckets=(
                MediaBucketSpec(
                    bucket_index=0,
                    label="64x64",
                    width=64,
                    height=64,
                    frames=1,
                    visual_output_bytes=vis_bytes,
                    required_state_row_bytes=4096,
                ),
            ),
            max_batch_outputs=1,
            supports_edits=False,
            requires_text_encoder=False,
            supported_output_formats=("png",),
            default_output_format="png",
        ),
        tiered_slabs=slabs,
        slab_staging_allocation_ids=(slot0.id, slot1.id),
    )

    contract.validate(storage)
    payload = contract.to_dict()
    assert len(payload["tiered_slabs"]) == 2
    assert payload["slab_staging_allocation_ids"] == [slot0.id, slot1.id]

    pb = encode_serving_contract_pb(contract)
    fields = _pb_iter_fields(pb)
    tag27 = [v for fno, wt, v in fields if fno == 27 and wt == 2]
    tag28 = [v for fno, wt, v in fields if fno == 28 and wt == 2]
    assert len(tag27) == 2
    assert len(tag28) == 1

    # Negative validation checks (1:1 parity with Rust ingot):
    # 1. Dangling slab_staging_allocation_id rejected.
    bad_dangling = ServingContractSpec(
        **{
            f: getattr(contract, f)
            for f in contract.__dataclass_fields__
            if f != "slab_staging_allocation_ids"
        },
        slab_staging_allocation_ids=(slot0.id, 9999),
    )
    with pytest.raises(ValueError, match="does not exist in storage"):
        bad_dangling.validate(storage)

    # 2. Duplicate slab_staging_allocation_id rejected.
    bad_dup = ServingContractSpec(
        **{
            f: getattr(contract, f)
            for f in contract.__dataclass_fields__
            if f != "slab_staging_allocation_ids"
        },
        slab_staging_allocation_ids=(slot0.id, slot0.id),
    )
    with pytest.raises(ValueError, match="Duplicate slab_staging_allocation_id"):
        bad_dup.validate(storage)

    # 2b. More than 2 slab_staging_allocation_ids rejected (ping-pong max = 2).
    slot2 = storage.allocate_retained("slab.slot2", 32_768, alignment=16_384)
    bad_too_many = ServingContractSpec(
        **{
            f: getattr(contract, f)
            for f in contract.__dataclass_fields__
            if f != "slab_staging_allocation_ids"
        },
        slab_staging_allocation_ids=(slot0.id, slot1.id, slot2.id),
    )
    with pytest.raises(ValueError, match="exceeding ping-pong maximum"):
        bad_too_many.validate(storage)

    # 2c. Statically initialized allocation (PERSISTENT_WEIGHTS / payload_name) rejected.
    static_w = storage.allocate_persistent("static.weights", 32_768, alignment=16_384)
    bad_init = ServingContractSpec(
        **{
            f: getattr(contract, f)
            for f in contract.__dataclass_fields__
            if f != "slab_staging_allocation_ids"
        },
        slab_staging_allocation_ids=(slot0.id, static_w.id),
    )
    with pytest.raises(ValueError, match="cannot carry static initializers"):
        bad_init.validate(storage)

    # 3. Non-16 KiB-aligned byte_length rejected.
    with pytest.raises(ValueError, match="16 KiB aligned"):
        TieredSlabDesc(
            id=0,
            name="bad.slab",
            layer_index=0,
            byte_length=4096,
            shard_filename="slabs/bad.bin",
        ).validate()

    # 4. Path traversal, absolute path, and NUL byte rejected.
    for bad_path in ("../escape.bin", "/abs/path.bin", "slabs/a\x00b.bin", "slabs\\win.bin"):
        with pytest.raises(ValueError, match="safe relative path"):
            TieredSlabDesc(
                id=0,
                name="bad.path",
                layer_index=0,
                byte_length=16_384,
                shard_filename=bad_path,
            ).validate()

    # 5. Invalid SHA-256 hex length / non-hex rejected.
    for bad_sha in ("abcd", "zz" * 32, "ab " * 21 + "a"):
        with pytest.raises(ValueError, match="64 hex chars"):
            TieredSlabDesc(
                id=0,
                name="bad.sha",
                layer_index=0,
                byte_length=16_384,
                shard_filename="slabs/ok.bin",
                shard_sha256=bad_sha,
            ).validate()


def test_crucible_orthogonal_tiered_slabs_export_and_verify(tmp_path: Path) -> None:
    """Full crucible export + verify_ingot roundtrip with orthogonal tiered_slabs and
    slab_staging_allocation_ids on a standard autoregressive core (diffusion=None)."""
    from smelt.preparation.contract import TieredSlabDesc

    weights = np.linspace(-0.5, 0.5, 256, dtype=np.float32)
    sk_hex, pk_hex = superalloy_crucible.generate_ed25519_keypair()
    art = _build_crucible_artifacts(
        weights_f32=weights,
        signing_key_hex=sk_hex,
        publisher_id="superalloy-slabs-test",
    )
    slot0 = art.storage.allocate_retained("slab.slot0", 32_768, alignment=16_384)
    slot1 = art.storage.allocate_retained("slab.slot1", 32_768, alignment=16_384)
    art.contract.tiered_slabs = (
        TieredSlabDesc(
            id=0,
            name="layer00.experts",
            layer_index=0,
            byte_length=32_768,
            data_offset=0,
            shard_filename="slabs/layer00.bin",
            shard_sha256="11" * 32,
            pin_resident=True,
        ),
        TieredSlabDesc(
            id=1,
            name="layer01.experts",
            layer_index=1,
            byte_length=32_768,
            data_offset=16_384,
            shard_filename="slabs/layer01.bin",
            shard_sha256="22" * 32,
            pin_resident=False,
        ),
    )
    art.contract.slab_staging_allocation_ids = (slot0.id, slot1.id)
    art.contract.validate(art.storage)

    exporter = RuntimeCoreExporter(device=M5_PRO_ROOFLINE_PROFILE)
    res = exporter.export(
        recipe_name="slabs_llm_smoke",
        arm_name="fp32",
        build_fn=lambda _l, _d: art,
        output_path=tmp_path / "slabs_llm_ingot",
        output_format=IngotOutputFormat.DIRECTORY,
    )
    assert res.used_crucible is True
    verified = superalloy_crucible.verify_ingot(str(res.output_path), pk_hex)
    assert verified["signature_verified"] is True
    assert verified["alignment_verified"] is True
