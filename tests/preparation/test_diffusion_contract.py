"""Tests for Contract v4 diffusion delivery ABI and protobuf wire serialization."""

from __future__ import annotations

import pytest

from smelt.components.capacity import ProgramKind, VisionCapacity
from smelt.components.diffusion_delivery import (
    AudioPcmFormat,
    DiffusionDeliveryContract,
    IterationBounds,
    MediaBucketSpec,
    MediaModality,
    MediaPixelFormat,
    bind_diffusion_seed,
    bind_diffusion_step_count,
    bind_diffusion_step_index,
    bind_image_feature_slot,
    bind_media_output_bytes,
    expected_visual_output_bytes,
)
from smelt.components.state import ContinuationPoolLayout, StateRegion
from smelt.preparation.contract import (
    CacheGeometryContract,
    CoreParameterSpec,
    FrontendContract,
    ImageLayoutKind,
    ImagePreprocessorKind,
    RebuildManifest,
    ServingContractSpec,
    VocabContract,
    _PROGRAM_KIND_TO_PROTO,
    _TENSOR_DTYPE_TO_PROTO,
    _pb_iter_fields,
    decode_diffusion_contract_pb,
    encode_serving_contract_pb,
)
from smelt.preparation.core_storage import (
    CoreStorage,
    DynamicCapacityGroup,
    Sizing,
)
from smelt.preparation.programs import (
    InputIndexingKind,
    ProgramCatalog,
    ProgramRecorder,
    ProgramSignature,
    SymbolicArgBinding,
    ValueSourceKind,
)


def _build_pure_diffusion_contract(
    *,
    supports_edits: bool = False,
    max_reference_media: int = 0,
    model_contract_version: int = 4,
) -> tuple[ServingContractSpec, CoreStorage]:
    width, height = 64, 64
    vis_bytes = expected_visual_output_bytes(MediaPixelFormat.RGB8, width, height, 1)

    storage = CoreStorage()
    state_alloc = storage.allocate_dynamic(
        "state.rows",
        Sizing(group=DynamicCapacityGroup.STATE_ROWS, unit_bytes=4096, maximum=8),
    )
    scalars_alloc = storage.allocate_retained("abi.scalars", nbytes=4096, alignment=256)
    media_out_alloc = storage.allocate_retained("abi.media_out", nbytes=vis_bytes, alignment=256)
    image_tensor_alloc = storage.allocate_retained("abi.image_tensor", nbytes=65536, alignment=256)

    enc_rec = ProgramRecorder(
        ProgramSignature(
            name="diff_encode_64",
            kind=ProgramKind.DIFFUSION_ENCODE,
            batch_capacity=1,
            token_capacity=512,
            prefill_capacity=512,
            media_bucket_index=0,
        )
    )
    bind_diffusion_seed(enc_rec, scalars_alloc.id, byte_offset=0)
    enc_rec.buffer_fill(SymbolicArgBinding.buffer(0, scalars_alloc.id, 0), 16, 0)
    enc_rec.bind_input(
        scalars_alloc.id, ValueSourceKind.PROMPT_TOKEN, byte_offset=16, indexing=InputIndexingKind.PACKED_TOKEN
    )
    enc_rec.bind_input(
        scalars_alloc.id, ValueSourceKind.QUERY_LENGTH, byte_offset=2048, indexing=InputIndexingKind.SCALAR
    )
    if supports_edits or max_reference_media > 0:
        bind_image_feature_slot(enc_rec, scalars_alloc.id, byte_offset=2064)
        if max_reference_media > 1:
            enc_rec.bind_input(
                scalars_alloc.id,
                ValueSourceKind.REFERENCE_MEDIA_META,
                byte_offset=2080,
                indexing=InputIndexingKind.SCALAR,
            )

    den_rec = ProgramRecorder(
        ProgramSignature(
            name="diff_denoise_64",
            kind=ProgramKind.DIFFUSION_DENOISE,
            batch_capacity=1,
            token_capacity=64,
            media_bucket_index=0,
        )
    )
    bind_diffusion_step_index(den_rec, scalars_alloc.id, byte_offset=0)
    den_rec.buffer_fill(SymbolicArgBinding.buffer(0, scalars_alloc.id, 0), 16, 0)
    bind_diffusion_step_count(den_rec, scalars_alloc.id, byte_offset=16)
    den_rec.bind_input(
        scalars_alloc.id,
        ValueSourceKind.CORE_PARAMETER,
        byte_offset=32,
        indexing=InputIndexingKind.SCALAR,
        core_parameter_index=0,
    )

    dec_rec = ProgramRecorder(
        ProgramSignature(
            name="diff_decode_64",
            kind=ProgramKind.DIFFUSION_DECODE,
            batch_capacity=1,
            token_capacity=64,
            media_bucket_index=0,
        )
    )
    bind_media_output_bytes(dec_rec, media_out_alloc.id, byte_offset=0)
    dec_rec.buffer_fill(SymbolicArgBinding.buffer(0, media_out_alloc.id, 0), vis_bytes, 0)

    catalog = ProgramCatalog()
    catalog.add_program(enc_rec.finalize())
    catalog.add_program(den_rec.finalize())
    catalog.add_program(dec_rec.finalize())

    if supports_edits or max_reference_media > 0:
        vis_rec = ProgramRecorder(
            ProgramSignature(
                name="vision_ref",
                kind=ProgramKind.VISION,
                batch_capacity=1,
                token_capacity=64,
            )
        )
        vis_rec.bind_input(
            image_tensor_alloc.id, ValueSourceKind.IMAGE_TENSOR, byte_offset=0, indexing=InputIndexingKind.SCALAR
        )
        vis_rec.buffer_fill(SymbolicArgBinding.buffer(0, image_tensor_alloc.id, 0), 16, 0)
        catalog.add_program(vis_rec.finalize())
        vision = VisionCapacity(
            max_images_per_request=max(max_reference_media, 1),
            patches_per_feature=4,
            patch_capacities=(16, 64),
            patch_size=16,
            image_token_id=10,
        )
        frontend = FrontendContract(
            image_preprocessor=ImagePreprocessorKind.STANDARD_RGB_RESIZE,
            image_layout=ImageLayoutKind.PATCH_FLAT_NHWC,
            position_dimensions=2,
        )
        feature_slots = 2 * max(max_reference_media, 1)
    else:
        vision = VisionCapacity()
        frontend = FrontendContract()
        feature_slots = 0

    diffusion = DiffusionDeliveryContract(
        modality=MediaModality.IMAGE,
        iterations=IterationBounds(min_steps=1, default_steps=8, max_steps=32),
        pixel_format=MediaPixelFormat.RGB8,
        audio_format=AudioPcmFormat.UNSPECIFIED,
        default_bucket_index=0,
        buckets=(
            MediaBucketSpec(
                bucket_index=0,
                label="64x64",
                width=width,
                height=height,
                frames=1,
                visual_output_bytes=vis_bytes,
                required_state_row_bytes=4096,
            ),
        ),
        max_batch_outputs=2,
        supports_edits=supports_edits,
        supports_mask=False,
        supports_negative_prompt=False,
        max_reference_media=max_reference_media,
        max_reference_media_bytes=16 * 1024 * 1024 if supports_edits else 0,
        requires_text_encoder=True,
        supported_output_formats=("png", "jpeg", "webp"),
        default_output_format="png",
    )

    spec = ServingContractSpec(
        model_id="test-diff-image",
        identity="test-diff-image-v1",
        vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
        sampling_defaults=None,  # type: ignore[arg-type]
        vision=vision,
        frontend=frontend,
        cache_geometry=CacheGeometryContract(
            page_tokens=0,
            planes=(),
            row_plane_name=state_alloc.name,
            row_bytes=4096,
        ),
        continuation=ContinuationPoolLayout(
            total_rows=8,
            execution_rows=2,
            row_bytes=4096,
            regions=(StateRegion("latent", 0, 4096),),
        ),
        max_active=2,
        max_sequence_tokens=512,
        prefill_chunk_size=512,
        page_tokens=0,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=("prepare",),
            recipe_name="synthetic_diff",
            arm_name="bf16",
            model_id="test-diff-image",
            hardware_identity="apple10",
        ),
        model_contract_version=model_contract_version,
        vision_feature_slots=feature_slots,
        vision_features_per_request=max(max_reference_media, 1) if supports_edits else 0,
        core_parameters=(
            CoreParameterSpec(
                name="guidance_scale",
                default_value=3.5,
                min_value=1.0,
                max_value=10.0,
                affects_prefix_cache=False,
                parameter_index=0,
            ),
        ),
        diffusion=diffusion,
    )
    return spec, storage


def test_contract_v4_proto_tags_and_roundtrip() -> None:
    assert _PROGRAM_KIND_TO_PROTO[ProgramKind.DIFFUSION_ENCODE] == 17
    assert _PROGRAM_KIND_TO_PROTO[ProgramKind.DIFFUSION_DENOISE] == 18
    assert _PROGRAM_KIND_TO_PROTO[ProgramKind.DIFFUSION_DECODE] == 19
    assert _TENSOR_DTYPE_TO_PROTO["uint8"] == 13
    assert _TENSOR_DTYPE_TO_PROTO["int16"] == 14
    assert int(ValueSourceKind.DIFFUSION_STEP_INDEX) == 51
    assert int(ValueSourceKind.NEGATIVE_QUERY_LENGTH) == 61

    spec, storage = _build_pure_diffusion_contract()
    assert spec.is_diffusion_only()
    assert not spec.is_omni()
    spec.validate(storage)

    wire = encode_serving_contract_pb(spec)
    top_fields = _pb_iter_fields(wire)

    # Field 4 is model_contract_version == 4; field 24 is DiffusionContract.
    versions = [val for fno, wt, val in top_fields if fno == 4 and wt == 0]
    assert versions == [4]

    diff_blobs = [val for fno, wt, val in top_fields if fno == 24 and wt == 2]
    assert len(diff_blobs) == 1
    decoded = decode_diffusion_contract_pb(diff_blobs[0])
    assert decoded == spec.diffusion

    # Verify GraphContract.media_bucket_index (tag 16) is emitted even for bucket 0.
    graph_blobs = [val for fno, wt, val in top_fields if fno == 19 and wt == 2]
    assert len(graph_blobs) == 3
    for gblob in graph_blobs:
        gfields = _pb_iter_fields(gblob)
        bucket_tags = [val for fno, wt, val in gfields if fno == 16 and wt == 0]
        assert bucket_tags == [0]


def test_contract_v4_image_edit_and_rejections() -> None:
    spec, storage = _build_pure_diffusion_contract(supports_edits=True, max_reference_media=2)
    spec.validate(storage)

    # Reject contract v3 with diffusion.
    bad_v3, bad_storage = _build_pure_diffusion_contract(model_contract_version=3)
    with pytest.raises(ValueError, match="model_contract_version >= 4"):
        bad_v3.validate(bad_storage)

    # Reject insufficient vision_feature_slots.
    spec.vision_feature_slots = 3
    with pytest.raises(ValueError, match="vision_feature_slots"):
        spec.validate(storage)
