"""Tests for recipe-free SSD Engram/PLE contract fields, PleShardWriter, and declarative ToolParser tags."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from smelt.components.capacity import ProgramKind, VisionCapacity
from smelt.components.engram import EngramStorageMode, EngramTableSpec
from smelt.components.sampling import DefaultSamplingParameters
from smelt.components.state import ContinuationPoolLayout, StateRegion
from smelt.preparation.contract import (
    CacheGeometryContract,
    EmbeddingTableDesc,
    FrontendContract,
    PagePlaneContract,
    ReasoningParserContract,
    ReasoningParserKind,
    RebuildManifest,
    ServingContractSpec,
    ToolParserContract,
    ToolParserKind,
    VocabContract,
    encode_serving_contract_pb,
)
from smelt.preparation.core_storage import CoreStorage
from smelt.preparation.programs import (
    InputIndexingKind,
    ProgramCatalog,
    ProgramRecorder,
    ProgramSignature,
    SymbolicArgBinding,
    ValueSourceKind,
)
from smelt.preparation.runtime_core import (
    IngotOutputFormat,
    PreparedBuildArtifacts,
    RuntimeCoreExporter,
)


def test_engram_table_spec_extended_validation() -> None:
    sha = hashlib.sha256(b"payload").hexdigest()
    spec = EngramTableSpec(
        table_id=0,
        num_rows=4096,
        row_bytes=192,
        scale_row_bytes=0,
        storage_mode=EngramStorageMode.SSD_DIRECT,
        name="ngram.layer1",
        embedding_width=96,
        scale_block=0,
        ngram_max_order=3,
        hash_multipliers=(101, 211, 307),
        head_vocab_sizes=(1000, 1000, 1000, 1000),
        head_offsets=(0, 1000, 2000, 3000),
        canonical_map_asset="canonical.i32",
        shard_filename="embeddings/ngram.layer1.ple",
        shard_sha256=sha,
    )
    spec.validate()

    # Bad head span rejected.
    with pytest.raises(ValueError):
        EngramTableSpec(
            table_id=0,
            num_rows=2000,
            row_bytes=192,
            scale_row_bytes=0,
            storage_mode=EngramStorageMode.SSD_DIRECT,
            ngram_max_order=3,
            hash_multipliers=(101, 211, 307),
            head_vocab_sizes=(1000, 1000, 1000, 1000),
            head_offsets=(0, 1000, 2000, 3000),
        ).validate()

    # Path traversal shard_filename rejected.
    with pytest.raises(ValueError):
        EngramTableSpec(
            table_id=0,
            num_rows=64,
            row_bytes=64,
            scale_row_bytes=0,
            storage_mode=EngramStorageMode.SSD_DIRECT,
            shard_filename="../escape.ple",
        ).validate()


def test_serving_contract_embedding_tables_tool_tags_and_shard_staging(tmp_path: Path) -> None:
    storage = CoreStorage(rank=0)
    w_alloc = storage.allocate_persistent("weights.w0", 16_384)
    in_alloc = storage.allocate_retained("retained.inputs", 4096)
    storage.allocate_scratch_arena(nbytes=4096)

    rec = ProgramRecorder(
        ProgramSignature(
            name="decode_b1",
            kind=ProgramKind.DECODE,
            batch_capacity=1,
            token_capacity=1,
        )
    )
    rec.dispatch(
        "dummy_kernel",
        "dummy_entry",
        (1, 1, 1),
        (32, 1, 1),
        (
            SymbolicArgBinding.buffer(0, w_alloc.id, 0),
            SymbolicArgBinding.buffer(1, in_alloc.id, 0),
        ),
    )
    rec.bind_input(in_alloc.id, ValueSourceKind.FRAME_INDEX, byte_offset=0)
    rec.bind_input(in_alloc.id, ValueSourceKind.SUBMISSION_SEQUENCE, byte_offset=16)
    rec.bind_input(
        in_alloc.id,
        ValueSourceKind.EMBEDDING_ROWS,
        byte_offset=64,
        indexing=InputIndexingKind.PACKED_TOKEN,
        embedding_table_id=0,
    )
    rec.bind_input(
        in_alloc.id,
        ValueSourceKind.EMBEDDING_SCALES,
        byte_offset=512,
        indexing=InputIndexingKind.PACKED_TOKEN,
        embedding_table_id=1,
    )
    rec.add_embedding_table(0)
    rec.add_embedding_table(1)

    catalog = ProgramCatalog()
    catalog.add_program(rec.finalize())

    sha0 = bytes([0xAA] * 32)
    t0 = EmbeddingTableDesc(
        id=0,
        name="ngram.layer1",
        rows=4096,
        embedding_width=96,
        row_bytes=192,
        ngram_max_order=3,
        hash_multipliers=(101, 211, 307),
        head_vocab_sizes=(1000, 1000, 1000, 1000),
        head_offsets=(0, 1000, 2000, 3000),
        canonical_map_asset="canonical.i32",
        shard_filename="embeddings/ngram.layer1.ple",
        shard_sha256=sha0,
    )
    t1 = EmbeddingTableDesc(
        id=1,
        name="ple.layer2",
        rows=512,
        embedding_width=128,
        scale_block=32,
        row_bytes=96,
        scale_row_bytes=32,
        shard_filename="embeddings/ple.layer2.ple",
    )

    tools = ToolParserContract(
        kind=ToolParserKind.ARGUMENT_TAGS,
        call_open="<tool_call:custom>",
        call_close="</tool_call:custom>",
        block_open="<tool_calls:custom>",
        block_close="</tool_calls:custom>",
        key_open="<arg_key:custom>",
        key_close="</arg_key:custom>",
        value_open="<arg_value:custom>",
        value_close="</arg_value:custom>",
    )
    contract = ServingContractSpec(
        model_id="org/test-engram-model",
        identity="test-engram-v1",
        vocab=VocabContract(vocabulary=4096, input_vocabulary=4096, eos_token_ids=(2,)),
        sampling_defaults=DefaultSamplingParameters(temperature=0.7, top_p=0.95),
        vision=VisionCapacity(),
        frontend=FrontendContract(
            tools=tools,
            reasoning=ReasoningParserContract(
                kind=ReasoningParserKind.THINK_TAGS,
                open_tag="<think:custom>",
                close_tag="</think:custom>",
            ),
        ),
        cache_geometry=CacheGeometryContract(
            page_tokens=64,
            planes=(PagePlaneContract("kv.l0.k", 8192),),
            row_plane_name="continuation.rows",
            row_bytes=512,
        ),
        continuation=ContinuationPoolLayout(
            total_rows=8,
            execution_rows=2,
            row_bytes=512,
            regions=(StateRegion("r0", 0, 512),),
        ),
        max_active=2,
        max_sequence_tokens=8192,
        prefill_chunk_size=512,
        page_tokens=64,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=("--test",),
            recipe_name="synthetic_test",
            arm_name="bf16",
            model_id="org/test-engram-model",
            hardware_identity="apple10",
        ),
        embedding_tables=(t0, t1),
    )

    contract.validate(storage)
    pb = encode_serving_contract_pb(contract)
    assert b"<tool_calls:custom>" in pb
    assert b"<arg_value:custom>" in pb
    assert b"embeddings/ngram.layer1.ple" in pb
    assert sha0 in pb

    # Unpaired ToolParserContract tags rejected.
    with pytest.raises(ValueError):
        ToolParserContract(
            kind=ToolParserKind.ARGUMENT_TAGS,
            block_open="<tool_calls:custom>",
            block_close="",
        ).validate()

    # Non-positional EmbeddingTableDesc.id rejected.
    bad_contract = ServingContractSpec(
        model_id=contract.model_id,
        identity=contract.identity,
        vocab=contract.vocab,
        sampling_defaults=contract.sampling_defaults,
        vision=contract.vision,
        frontend=contract.frontend,
        cache_geometry=contract.cache_geometry,
        continuation=contract.continuation,
        max_active=contract.max_active,
        max_sequence_tokens=contract.max_sequence_tokens,
        prefill_chunk_size=contract.prefill_chunk_size,
        page_tokens=contract.page_tokens,
        catalog=catalog,
        rebuild_manifest=contract.rebuild_manifest,
        embedding_tables=(
            EmbeddingTableDesc(id=1, name="wrong_id", rows=16, embedding_width=16),
        ),
    )
    with pytest.raises(ValueError, match="positional index"):
        bad_contract.validate(storage)

    # PreparedBuildArtifacts.embedding_table_shards stages external shard files in directory export.
    src_shard = tmp_path / "src_ngram.ple"
    src_shard.write_bytes(b"SUPLE001" + bytes(16_384))
    out_dir = tmp_path / "exported_dir"

    def _build(_loader: object, _dev: object) -> PreparedBuildArtifacts:
        return PreparedBuildArtifacts(
            storage=storage,
            catalog=catalog,
            contract=contract,
            embedding_table_shards={"embeddings/ngram.layer1.ple": src_shard},
        )

    res = RuntimeCoreExporter().export(
        recipe_name="synthetic_test",
        arm_name="bf16",
        build_fn=_build,
        output_path=out_dir,
        output_format=IngotOutputFormat.DIRECTORY,
        use_crucible=False,
    )
    assert "embeddings/ngram.layer1.ple" in res.emitted_files
    assert (out_dir / "embeddings" / "ngram.layer1.ple").is_file()


def test_crucible_ple_shard_writer_and_oneshot_parity(tmp_path: Path) -> None:
    crucible = pytest.importorskip("superalloy_crucible")
    if not hasattr(crucible, "PleShardWriter"):
        pytest.skip("installed superalloy_crucible wheel predates PleShardWriter")

    rows = 29
    row_bytes = 128
    payload = bytes((i * 53 + 11) & 0xFF for i in range(rows * row_bytes))

    p_one = tmp_path / "oneshot.ple"
    p_stream = tmp_path / "stream.ple"

    hdr_one = crucible.write_ple_shard(str(p_one), rows, row_bytes, payload)
    writer = crucible.PleShardWriter(str(p_stream), rows, row_bytes)
    assert writer.expected_bytes() == len(payload)
    for off in range(0, len(payload), 500):
        writer.write_chunk(payload[off : off + 500])
    assert writer.bytes_written() == len(payload)
    hdr_stream = writer.finish()

    assert hdr_one == hdr_stream
    assert hdr_one["sha256"] == hashlib.sha256(payload).hexdigest()
    assert p_one.read_bytes() == p_stream.read_bytes()
    assert len(p_one.read_bytes()) % 16_384 == 0

    # Verify bytes, bytearray, memoryview(bytes), and readonly memoryview(bytearray)
    # all produce identical bit-exact shards (non-PyBytes views safely copy before py.detach).
    ba = bytearray(payload)
    ro_mv_over_ba = memoryview(ba).toreadonly()
    ro_mv_over_bytes = memoryview(payload)

    for tag, obj in (
        ("bytearray", ba),
        ("ro_mv_ba", ro_mv_over_ba),
        ("ro_mv_bytes", ro_mv_over_bytes),
    ):
        p_o = tmp_path / f"oneshot_{tag}.ple"
        p_s = tmp_path / f"stream_{tag}.ple"
        h_o = crucible.write_ple_shard(str(p_o), rows, row_bytes, obj)
        w = crucible.PleShardWriter(str(p_s), rows, row_bytes)
        w.write_chunk(obj[:1000])
        w.write_chunk(obj[1000:])
        h_s = w.finish()
        assert h_o == hdr_one, f"{tag} oneshot header mismatch"
        assert h_s == hdr_one, f"{tag} streaming header mismatch"
        assert p_o.read_bytes() == p_one.read_bytes()
        assert p_s.read_bytes() == p_one.read_bytes()

    ro_mv_over_ba.release()
    ro_mv_over_bytes.release()
