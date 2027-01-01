"""Tests for `SUPLE002` compressed `.ple` serialization in `smelt.preparation.ple`.

Verifies:
1. Exact 128-byte header layout, 16 KiB alignment, and SHA-256 commitment across all 9 codec IDs.
2. Direct `write_suple002_from_grain` bridge (both `rows_per_block=1` and `rows_per_block=32`).
3. Fail-closed corruption rejection (bad magic, unknown codec, non-monotonic offsets, OOB, etc.).
4. Cross-check against real `grain.ple_lossless` encoders/decoders when `grain` is importable.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from smelt.preparation import (
    PLE_ALIGNMENT_BYTES,
    SUPLE001_MAGIC,
    SUPLE002_FORMAT_VERSION,
    SUPLE002_GUARD_BYTES,
    SUPLE002_HEADER_BYTES,
    SUPLE002_MAGIC,
    PleV1Header,
    Suple002Codec,
    Suple002Header,
    compute_suple002_layout,
    decode_ple_header,
    read_ple_header,
    write_suple002_from_grain,
    write_suple002_shard,
)


def _dummy_valid_lut(codec: Suple002Codec) -> bytes:
    if codec == Suple002Codec.RAW:
        return b""
    if codec in (Suple002Codec.BF16_TANS_4L, Suple002Codec.BF16_TANS_8L, Suple002Codec.FP8_TANS_4L):
        # Valid tANS entries: nb=0, base=0, exp=0
        return struct.pack("<1024I", *([0] * 1024))
    if codec in (Suple002Codec.BF16_PAIRHUFF_4L, Suple002Codec.BF16_PAIRHUFF_32L):
        # Valid BF16 PairHuff entries: clen=1
        return struct.pack("<2048I", *([1] * 2048))
    # Valid FP8 PairHuff entries: clen=1 at bits[10:7]
    return struct.pack("<2048H", *([1 << 7] * 2048))


def test_suple002_pure_python_header_layout_and_roundtrip(tmp_path: Path) -> None:
    for codec in Suple002Codec:
        lut = _dummy_valid_lut(codec)
        if codec.elem_bytes == 2:
            row_elems, row_bytes = 64, 128
        elif codec.elem_bytes == 1:
            row_elems, row_bytes = 64, 64
        else:
            row_elems, row_bytes = 64, 128

        num_rows = 5
        rows_per_block = 2  # num_blocks = 3
        blk_len = 256
        block_offsets = [0, blk_len, blk_len * 2, blk_len * 3]
        payload = bytes((i * 37 + 13) & 0xFF for i in range(blk_len * 3))

        p = tmp_path / f"test_{codec.codec_name}.ple"
        hdr = write_suple002_shard(
            p,
            codec=codec,
            num_rows=num_rows,
            row_elems=row_elems,
            rows_per_block=rows_per_block,
            row_bytes=row_bytes,
            lut=lut,
            block_offsets=block_offsets,
            payload=payload,
            use_crucible=False,
        )
        raw = p.read_bytes()
        assert raw[:8] == SUPLE002_MAGIC
        assert len(raw) % PLE_ALIGNMENT_BYTES == 0
        assert hdr.version == SUPLE002_FORMAT_VERSION
        assert hdr.codec == codec
        assert hdr.num_blocks == 3
        assert hdr.block_elems == row_elems * rows_per_block
        assert hdr.lut_bytes == len(lut)
        assert hdr.payload_bytes == len(payload)
        assert hdr.max_block_bytes == blk_len

        lut_off, off_off, data_off = compute_suple002_layout(codec, 3)
        assert (hdr.lut_offset, hdr.offsets_offset, hdr.data_offset) == (lut_off, off_off, data_off)

        # Verify SHA256(lut || payload || offsets_le)
        expected_sha = hashlib.sha256(
            lut + payload + struct.pack("<4Q", *block_offsets)
        ).hexdigest()
        assert hdr.sha256 == expected_sha

        # Guard bytes after compressed payload are zeroed
        if codec.is_compressed:
            end_pay = data_off + len(payload)
            assert end_pay + SUPLE002_GUARD_BYTES <= len(raw)
            assert raw[end_pay : end_pay + SUPLE002_GUARD_BYTES] == bytes(SUPLE002_GUARD_BYTES)

        parsed = read_ple_header(p)
        assert isinstance(parsed, Suple002Header)
        assert parsed == hdr


def test_suple002_from_grain_duck_typed_and_v1_header_compat(tmp_path: Path) -> None:
    # 1. SUPLE001 backward-compatible header decoding
    v1_sha = hashlib.sha256(b"abc").digest()
    v1_page = struct.pack("<8sIQQQ32s", SUPLE001_MAGIC, 1, 16, 128, PLE_ALIGNMENT_BYTES, v1_sha)
    v1_hdr = decode_ple_header(v1_page)
    assert isinstance(v1_hdr, PleV1Header)
    assert v1_hdr.rows == 16
    assert v1_hdr.row_bytes == 128
    assert v1_hdr.sha256 == v1_sha.hex()

    # 2. write_suple002_from_grain with packed rows_per_block=32 (e.g. K=96 -> 3072)
    lut = _dummy_valid_lut(Suple002Codec.BF16_TANS_4L)
    num_blocks = 3
    offsets = struct.pack("<4Q", 0, 3800, 7600, 11400)
    slab = bytes(11400 + SUPLE002_GUARD_BYTES)
    fake_enc = SimpleNamespace(
        codec_kind=0,
        num_lanes=4,
        num_rows=num_blocks,
        k=3072,
        elem_bytes=2,
        lut=lut,
        row_offsets=offsets,
        slab=slab,
    )
    out_p = tmp_path / "packed_heads.ple"
    hdr = write_suple002_from_grain(
        out_p,
        fake_enc,
        num_rows=75,
        row_elems=96,
        rows_per_block=32,
        use_crucible=False,
    )
    assert hdr.codec == Suple002Codec.BF16_TANS_4L
    assert hdr.num_rows == 75
    assert hdr.row_elems == 96
    assert hdr.rows_per_block == 32
    assert hdr.row_bytes == 192
    assert hdr.num_blocks == 3
    assert hdr.payload_bytes == 11400


def test_suple002_fail_closed_validation(tmp_path: Path) -> None:
    lut = _dummy_valid_lut(Suple002Codec.FP8_PAIRHUFF_4L)
    # Non-monotonic offsets rejected
    with pytest.raises(ValueError, match="non-monotonic"):
        write_suple002_shard(
            tmp_path / "bad_mono.ple",
            codec="fp8_pairhuff_4l",
            num_rows=2,
            row_elems=64,
            rows_per_block=1,
            row_bytes=64,
            lut=lut,
            block_offsets=[0, 100, 80],
            payload=bytes(200),
            use_crucible=False,
        )
    # Wrong LUT length rejected
    with pytest.raises(ValueError, match="LUT length"):
        write_suple002_shard(
            tmp_path / "bad_lut.ple",
            codec="fp8_pairhuff_4l",
            num_rows=1,
            row_elems=64,
            rows_per_block=1,
            row_bytes=64,
            lut=b"\x00" * 16,
            block_offsets=[0, 64],
            payload=bytes(64),
            use_crucible=False,
        )
    # Truncated compressed block (< min_block_bytes) rejected identically to Rust ingot
    with pytest.raises(ValueError, match="minimum"):
        write_suple002_shard(
            tmp_path / "short_blk.ple",
            codec="bf16_tans_4l",
            num_rows=1,
            row_elems=64,
            rows_per_block=1,
            row_bytes=128,
            lut=_dummy_valid_lut(Suple002Codec.BF16_TANS_4L),
            block_offsets=[0, 32],
            payload=bytes(32),
            use_crucible=False,
        )
    # Raw block with mismatched byte length rejected identically to Rust ingot
    with pytest.raises(ValueError, match="block_uncompressed_bytes"):
        write_suple002_shard(
            tmp_path / "bad_raw.ple",
            codec="raw",
            num_rows=1,
            row_elems=64,
            rows_per_block=1,
            row_bytes=128,
            lut=b"",
            block_offsets=[0, 140],
            payload=bytes(140),
            use_crucible=False,
        )
    # Unknown magic / codec / non-zero flags rejected by decode_ple_header
    with pytest.raises(ValueError, match="magic"):
        decode_ple_header(b"SUPLE999" + bytes(SUPLE002_HEADER_BYTES))
    bad_codec_hdr = struct.pack(
        "<8sIIQIIQQQQQQQII32s",
        SUPLE002_MAGIC,
        2,
        99,
        4,
        64,
        1,
        64,
        4,
        16384,
        4096,
        20480,
        32768,
        256,
        0,
        64,
        bytes(32),
    )
    with pytest.raises(ValueError, match="codec_id"):
        decode_ple_header(bad_codec_hdr)


def test_suple002_real_grain_ple_lossless_roundtrip_if_available(tmp_path: Path) -> None:
    grain_ple = pytest.importorskip("grain.ple_lossless")

    rows = 4
    bf16_k = 3072
    bf16_vals = [((122 + (i % 5)) << 7) | (i & 0x7F) for i in range(rows * bf16_k)]
    bf16_bytes = struct.pack(f"<{rows * bf16_k}H", *bf16_vals)

    for enc, expected_codec in (
        (grain_ple.encode_ple_bf16_tans(bf16_bytes, rows, bf16_k, num_lanes=4), Suple002Codec.BF16_TANS_4L),
        (grain_ple.encode_ple_bf16_tans(bf16_bytes, rows, bf16_k, num_lanes=8), Suple002Codec.BF16_TANS_8L),
        (grain_ple.encode_ple_bf16_pairhuff(bf16_bytes, rows, bf16_k, num_lanes=4), Suple002Codec.BF16_PAIRHUFF_4L),
        (grain_ple.encode_ple_bf16_pairhuff(bf16_bytes, rows, bf16_k, num_lanes=32), Suple002Codec.BF16_PAIRHUFF_32L),
    ):
        p = tmp_path / f"grain_{expected_codec.codec_name}.ple"
        hdr = write_suple002_from_grain(p, enc, use_crucible=False)
        assert hdr.codec == expected_codec
        assert hdr.num_rows == rows
        assert hdr.row_elems == bf16_k
        assert hdr.payload_bytes < len(bf16_bytes)

    fp8_k = 128
    fp8_bytes = bytes((((5 + (i % 4)) << 3) | (i & 0x07)) for i in range(rows * fp8_k))
    for enc, expected_codec in (
        (grain_ple.encode_ple_fp8_tans(fp8_bytes, rows, fp8_k, num_lanes=4), Suple002Codec.FP8_TANS_4L),
        (grain_ple.encode_ple_fp8_pairhuff(fp8_bytes, rows, fp8_k, num_lanes=1), Suple002Codec.FP8_PAIRHUFF_1L),
        (grain_ple.encode_ple_fp8_pairhuff(fp8_bytes, rows, fp8_k, num_lanes=4), Suple002Codec.FP8_PAIRHUFF_4L),
        (grain_ple.encode_ple_fp8_pairhuff(fp8_bytes, rows, fp8_k, num_lanes=32), Suple002Codec.FP8_PAIRHUFF_32L),
    ):
        p = tmp_path / f"grain_{expected_codec.codec_name}.ple"
        hdr = write_suple002_from_grain(p, enc, use_crucible=False)
        assert hdr.codec == expected_codec
        assert hdr.num_rows == rows
        assert hdr.row_elems == fp8_k


def test_suple002_streaming_encoder_and_transcode_crucible_parity(tmp_path: Path) -> None:
    crucible = pytest.importorskip("superalloy_crucible")
    if not hasattr(crucible, "Suple002StreamingEncoder"):
        pytest.skip("superalloy_crucible build predates Suple002StreamingEncoder")

    from smelt.preparation.ple import Suple002StreamingEncoder, transcode_suple001_to_suple002

    num_rows = 75
    row_elems = 96
    rows_per_block = 32
    row_bytes = row_elems * 2
    vals = [((122 + ((i * 7) % 5)) << 7) | (i & 0x7F) for i in range(num_rows * row_elems)]
    raw = struct.pack(f"<{num_rows * row_elems}H", *vals)

    ref_path = tmp_path / "ref_oneshot.ple"
    ref_d = crucible.write_suple002_compressed_shard(
        str(ref_path), "bf16_tans_4l", num_rows, row_elems, rows_per_block, row_bytes, raw
    )
    ref_bytes = ref_path.read_bytes()

    # Two-pass streaming encoder with irregular chunk boundaries
    stream_path = tmp_path / "stream.ple"
    enc = Suple002StreamingEncoder(
        codec="bf16_tans_4l",
        num_rows=num_rows,
        row_elems=row_elems,
        rows_per_block=rows_per_block,
        row_bytes=row_bytes,
        num_threads=4,
    )
    chunks = [raw[: 11 * row_bytes], raw[11 * row_bytes : 47 * row_bytes], raw[47 * row_bytes :]]
    for c in chunks:
        enc.observe_rows(c)
    assert enc.rows_observed == num_rows
    enc.begin_writing(stream_path)
    for c in chunks:
        enc.write_rows(c)
    assert enc.rows_written == num_rows
    shdr = enc.finish()
    assert shdr.sha256 == ref_d["sha256"]
    assert stream_path.read_bytes() == ref_bytes

    # Direct SUPLE001 -> SUPLE002 streaming transcode
    v1_path = tmp_path / "src_v1.ple"
    crucible.write_ple_shard(str(v1_path), num_rows, row_bytes, raw)
    trans_path = tmp_path / "trans_v2.ple"
    thdr = transcode_suple001_to_suple002(
        v1_path,
        trans_path,
        codec=Suple002Codec.BF16_TANS_4L,
        rows_per_block=rows_per_block,
        row_elems=row_elems,
        chunk_bytes=row_bytes * rows_per_block * 2,
        num_threads=4,
    )
    assert thdr.sha256 == ref_d["sha256"]
    assert trans_path.read_bytes() == ref_bytes
    assert read_ple_header(trans_path) == thdr

    # Regression test (R1-SF1): crucible parse_u64_offsets handles bytes/bytearray/memoryview
    # as LE u64 arrays (not per-byte ints) alongside list[int], matching pure Python bit-for-bit.
    raw_rows = bytes(range(256)) * 2  # 4 rows x 128 B
    off_list = [0, 128, 256, 384, 512]
    off_bytes = struct.pack(f"<{len(off_list)}Q", *off_list)
    py_ref_path = tmp_path / "off_py_ref.ple"
    py_ref_hdr = write_suple002_shard(
        py_ref_path,
        codec=Suple002Codec.RAW,
        num_rows=4,
        row_elems=64,
        rows_per_block=1,
        row_bytes=128,
        lut=b"",
        block_offsets=off_bytes,
        payload=raw_rows,
        use_crucible=False,
    )
    py_ref_bytes = py_ref_path.read_bytes()
    for tag, off_arg in (
        ("bytes", off_bytes),
        ("bytearray", bytearray(off_bytes)),
        ("memoryview", memoryview(off_bytes)),
        ("list", off_list),
    ):
        p = tmp_path / f"off_crucible_{tag}.ple"
        hdr = write_suple002_shard(
            p,
            codec=Suple002Codec.RAW,
            num_rows=4,
            row_elems=64,
            rows_per_block=1,
            row_bytes=128,
            lut=b"",
            block_offsets=off_arg,
            payload=raw_rows,
            use_crucible=True,
        )
        assert hdr == py_ref_hdr
        assert p.read_bytes() == py_ref_bytes

        # Also exercise Suple002ShardWriter.write_encoded_chunk with bytes-like local offsets
        pw = tmp_path / f"off_chunk_{tag}.ple"
        w = crucible.Suple002ShardWriter(str(pw), int(Suple002Codec.RAW), 4, 64, 1, 128, b"")
        w.write_encoded_chunk(raw_rows, off_arg)
        wd = w.finish()
        assert wd["sha256"] == py_ref_hdr.sha256
        assert pw.read_bytes() == py_ref_bytes
