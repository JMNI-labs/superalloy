"""16 KiB-aligned `SUPLE001` / `SUPLE002` `.ple` sidecar shard serialization helpers for ``smelt``.

Provides recipe-free Python writers & header decoders matching ``superalloy-ingot``'s
``ingot/src/ple.rs`` binary container layout bit-for-bit, allowing preparation pipelines to
emit ``SUPLE002`` compressed `.ple` shards directly from ``grain.ple_lossless`` outputs
using ``superalloy_crucible`` when available and falling back cleanly to a byte-identical
pure-Python implementation.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

PLE_ALIGNMENT_BYTES: int = 16_384
SUPLE001_MAGIC: bytes = b"SUPLE001"
SUPLE001_FORMAT_VERSION: int = 1
SUPLE002_MAGIC: bytes = b"SUPLE002"
SUPLE002_FORMAT_VERSION: int = 2
SUPLE002_HEADER_BYTES: int = 128
SUPLE002_META_ALIGN_BYTES: int = 16
SUPLE002_GUARD_BYTES: int = 64
MAX_SUPLE002_BLOCK_BYTES: int = 64 * 1024 * 1024
MAX_SUPLE002_OFFSETS_BYTES: int = 256 * 1024 * 1024

_SUPLE001_HDR_STRUCT = struct.Struct("<8sIQQQ32s")
_SUPLE002_HDR_STRUCT = struct.Struct("<8sIIQIIQQQQQQQII32s")
assert _SUPLE001_HDR_STRUCT.size == 68
assert _SUPLE002_HDR_STRUCT.size == SUPLE002_HEADER_BYTES


class Suple002Codec(IntEnum):
    """Explicit wire codec IDs matching ``superalloy_ingot::Suple002Codec``."""

    RAW = 0
    BF16_TANS_4L = 1
    BF16_TANS_8L = 2
    BF16_PAIRHUFF_4L = 3
    BF16_PAIRHUFF_32L = 4
    FP8_TANS_4L = 5
    FP8_PAIRHUFF_1L = 6
    FP8_PAIRHUFF_4L = 7
    FP8_PAIRHUFF_32L = 8

    @property
    def codec_name(self) -> str:
        return _CODEC_NAMES[self]

    @property
    def is_compressed(self) -> bool:
        return self != Suple002Codec.RAW

    @property
    def num_lanes(self) -> int:
        return _CODEC_LANES[self]

    @property
    def elem_bytes(self) -> int | None:
        return _CODEC_ELEM_BYTES[self]

    @property
    def lut_bytes(self) -> int:
        return _CODEC_LUT_BYTES[self]

    @property
    def block_align(self) -> int:
        return _CODEC_BLOCK_ALIGN[self]

    @property
    def gpu_kernel_name(self) -> str | None:
        return _CODEC_GPU_KERNELS[self]

    def min_block_bytes(self, block_elems: int, block_uncompressed_bytes: int) -> int:
        """Minimum valid byte length for one encoded block, matching ``ingot::Suple002Codec::min_block_bytes``."""
        nl = self.num_lanes
        hdr_bytes = (nl * 10 + 7) >> 3
        if self == Suple002Codec.RAW:
            return block_uncompressed_bytes
        if self in (Suple002Codec.BF16_TANS_4L, Suple002Codec.BF16_TANS_8L):
            return _align_up(block_elems, 4) + hdr_bytes + nl
        if self in (Suple002Codec.BF16_PAIRHUFF_4L, Suple002Codec.BF16_PAIRHUFF_32L):
            return _align_up(block_elems, 4) + 1
        if self == Suple002Codec.FP8_TANS_4L:
            return ((block_elems + 1) // 2) + hdr_bytes + nl
        return ((block_elems + 1) // 2) + 1

    @classmethod
    def from_name(cls, name: str) -> Suple002Codec:
        key = name.strip().lower()
        if key not in _NAME_TO_CODEC:
            raise ValueError(f"unknown SUPLE002 codec name {name!r}")
        return _NAME_TO_CODEC[key]

    @classmethod
    def from_grain_kind_and_lanes(cls, codec_kind: int, num_lanes: int) -> Suple002Codec:
        """Map ``(PleLosslessEncoded.codec_kind, num_lanes)`` to :class:`Suple002Codec`."""
        pair = (int(codec_kind), int(num_lanes))
        if pair not in _GRAIN_TO_CODEC:
            raise ValueError(
                f"unsupported grain PLE lossless codec_kind={codec_kind}, num_lanes={num_lanes}"
            )
        return _GRAIN_TO_CODEC[pair]


_CODEC_NAMES: dict[Suple002Codec, str] = {
    Suple002Codec.RAW: "raw",
    Suple002Codec.BF16_TANS_4L: "bf16_tans_4l",
    Suple002Codec.BF16_TANS_8L: "bf16_tans_8l",
    Suple002Codec.BF16_PAIRHUFF_4L: "bf16_pairhuff_4l",
    Suple002Codec.BF16_PAIRHUFF_32L: "bf16_pairhuff_32l",
    Suple002Codec.FP8_TANS_4L: "fp8_tans_4l",
    Suple002Codec.FP8_PAIRHUFF_1L: "fp8_pairhuff_1l",
    Suple002Codec.FP8_PAIRHUFF_4L: "fp8_pairhuff_4l",
    Suple002Codec.FP8_PAIRHUFF_32L: "fp8_pairhuff_32l",
}
_NAME_TO_CODEC: dict[str, Suple002Codec] = {v: k for k, v in _CODEC_NAMES.items()}
_CODEC_LANES: dict[Suple002Codec, int] = {
    Suple002Codec.RAW: 0,
    Suple002Codec.BF16_TANS_4L: 4,
    Suple002Codec.BF16_TANS_8L: 8,
    Suple002Codec.BF16_PAIRHUFF_4L: 4,
    Suple002Codec.BF16_PAIRHUFF_32L: 32,
    Suple002Codec.FP8_TANS_4L: 4,
    Suple002Codec.FP8_PAIRHUFF_1L: 1,
    Suple002Codec.FP8_PAIRHUFF_4L: 4,
    Suple002Codec.FP8_PAIRHUFF_32L: 32,
}
_CODEC_ELEM_BYTES: dict[Suple002Codec, int | None] = {
    Suple002Codec.RAW: None,
    Suple002Codec.BF16_TANS_4L: 2,
    Suple002Codec.BF16_TANS_8L: 2,
    Suple002Codec.BF16_PAIRHUFF_4L: 2,
    Suple002Codec.BF16_PAIRHUFF_32L: 2,
    Suple002Codec.FP8_TANS_4L: 1,
    Suple002Codec.FP8_PAIRHUFF_1L: 1,
    Suple002Codec.FP8_PAIRHUFF_4L: 1,
    Suple002Codec.FP8_PAIRHUFF_32L: 1,
}
_CODEC_LUT_BYTES: dict[Suple002Codec, int] = {
    Suple002Codec.RAW: 0,
    Suple002Codec.BF16_TANS_4L: 4096,
    Suple002Codec.BF16_TANS_8L: 4096,
    Suple002Codec.BF16_PAIRHUFF_4L: 8192,
    Suple002Codec.BF16_PAIRHUFF_32L: 8192,
    Suple002Codec.FP8_TANS_4L: 4096,
    Suple002Codec.FP8_PAIRHUFF_1L: 4096,
    Suple002Codec.FP8_PAIRHUFF_4L: 4096,
    Suple002Codec.FP8_PAIRHUFF_32L: 4096,
}
_CODEC_BLOCK_ALIGN: dict[Suple002Codec, int] = {
    Suple002Codec.RAW: 1,
    Suple002Codec.BF16_TANS_4L: 4,
    Suple002Codec.BF16_TANS_8L: 4,
    Suple002Codec.BF16_PAIRHUFF_4L: 4,
    Suple002Codec.BF16_PAIRHUFF_32L: 4,
    Suple002Codec.FP8_TANS_4L: 1,
    Suple002Codec.FP8_PAIRHUFF_1L: 1,
    Suple002Codec.FP8_PAIRHUFF_4L: 1,
    Suple002Codec.FP8_PAIRHUFF_32L: 1,
}
_CODEC_GPU_KERNELS: dict[Suple002Codec, str | None] = {
    Suple002Codec.RAW: None,
    Suple002Codec.BF16_TANS_4L: "ple_decode_bf16_tans_4l",
    Suple002Codec.BF16_TANS_8L: "ple_decode_bf16_tans_8l",
    Suple002Codec.BF16_PAIRHUFF_4L: "ple_decode_bf16_pairhuff_4l",
    Suple002Codec.BF16_PAIRHUFF_32L: "ple_decode_bf16_pairhuff_32l",
    Suple002Codec.FP8_TANS_4L: "ple_decode_fp8_tans_4l",
    Suple002Codec.FP8_PAIRHUFF_1L: "ple_decode_fp8_pairhuff_1l",
    Suple002Codec.FP8_PAIRHUFF_4L: "ple_decode_fp8_pairhuff_4l",
    Suple002Codec.FP8_PAIRHUFF_32L: "ple_decode_fp8_pairhuff_32l",
}
_GRAIN_TO_CODEC: dict[tuple[int, int], Suple002Codec] = {
    (0, 4): Suple002Codec.BF16_TANS_4L,
    (0, 8): Suple002Codec.BF16_TANS_8L,
    (1, 4): Suple002Codec.BF16_PAIRHUFF_4L,
    (1, 32): Suple002Codec.BF16_PAIRHUFF_32L,
    (2, 4): Suple002Codec.FP8_TANS_4L,
    (3, 1): Suple002Codec.FP8_PAIRHUFF_1L,
    (3, 4): Suple002Codec.FP8_PAIRHUFF_4L,
    (3, 32): Suple002Codec.FP8_PAIRHUFF_32L,
}


def _align_up(value: int, align: int) -> int:
    return (value + align - 1) & ~(align - 1)


def compute_suple002_layout(codec: Suple002Codec, num_blocks: int) -> tuple[int, int, int]:
    """Return ``(lut_offset, offsets_offset, data_offset)`` matching ``ingot::compute_suple002_layout``."""
    if num_blocks <= 0:
        raise ValueError("num_blocks must be > 0")
    lut_bytes = codec.lut_bytes
    offsets_bytes = (num_blocks + 1) * 8
    if offsets_bytes > MAX_SUPLE002_OFFSETS_BYTES:
        raise ValueError(f"offsets table {offsets_bytes} B exceeds safety cap {MAX_SUPLE002_OFFSETS_BYTES} B")
    if lut_bytes > 0:
        lut_offset = PLE_ALIGNMENT_BYTES
        offsets_offset = _align_up(lut_offset + lut_bytes, SUPLE002_META_ALIGN_BYTES)
    else:
        lut_offset = 0
        offsets_offset = PLE_ALIGNMENT_BYTES
    data_offset = _align_up(offsets_offset + offsets_bytes, PLE_ALIGNMENT_BYTES)
    return lut_offset, offsets_offset, data_offset


@dataclass(frozen=True, slots=True)
class PleV1Header:
    """Decoded ``SUPLE001`` uncompressed header."""

    version: int
    rows: int
    row_bytes: int
    data_offset: int
    sha256: str


@dataclass(frozen=True, slots=True)
class Suple002Header:
    """Decoded ``SUPLE002`` compressed header."""

    version: int
    codec: Suple002Codec
    num_rows: int
    row_elems: int
    rows_per_block: int
    row_bytes: int
    num_blocks: int
    lut_offset: int
    lut_bytes: int
    offsets_offset: int
    data_offset: int
    payload_bytes: int
    flags: int
    max_block_bytes: int
    sha256: str

    @property
    def block_elems(self) -> int:
        return self.rows_per_block * self.row_elems

    def encode_page(self) -> bytes:
        digest = bytes.fromhex(self.sha256)
        if len(digest) != 32:
            raise ValueError("sha256 must be a 64-character hex string")
        hdr = _SUPLE002_HDR_STRUCT.pack(
            SUPLE002_MAGIC,
            self.version,
            int(self.codec),
            self.num_rows,
            self.row_elems,
            self.rows_per_block,
            self.row_bytes,
            self.num_blocks,
            self.lut_offset,
            self.lut_bytes,
            self.offsets_offset,
            self.data_offset,
            self.payload_bytes,
            self.flags,
            self.max_block_bytes,
            digest,
        )
        return hdr + bytes(PLE_ALIGNMENT_BYTES - len(hdr))


def decode_ple_header(raw: bytes | bytearray | memoryview) -> PleV1Header | Suple002Header:
    """Decode and validate a ``SUPLE001`` or ``SUPLE002`` header from raw bytes."""
    mv = memoryview(raw)
    if len(mv) < 8:
        raise ValueError("PLE header truncated (< 8 bytes)")
    magic = bytes(mv[:8])
    if magic == SUPLE001_MAGIC:
        if len(mv) < _SUPLE001_HDR_STRUCT.size:
            raise ValueError("SUPLE001 header truncated (< 68 bytes)")
        _, version, rows, row_bytes, data_offset, digest = _SUPLE001_HDR_STRUCT.unpack_from(mv, 0)
        if version != SUPLE001_FORMAT_VERSION:
            raise ValueError(f"unsupported SUPLE001 version {version}")
        if rows <= 0 or row_bytes <= 0:
            raise ValueError("SUPLE001 rows and row_bytes must be > 0")
        if data_offset <= 0 or (data_offset % PLE_ALIGNMENT_BYTES) != 0:
            raise ValueError(f"SUPLE001 data_offset {data_offset} is not 16 KiB aligned")
        return PleV1Header(
            version=version,
            rows=rows,
            row_bytes=row_bytes,
            data_offset=data_offset,
            sha256=digest.hex(),
        )
    if magic == SUPLE002_MAGIC:
        if len(mv) < SUPLE002_HEADER_BYTES:
            raise ValueError(f"SUPLE002 header truncated (< {SUPLE002_HEADER_BYTES} bytes)")
        (
            _,
            version,
            codec_id,
            num_rows,
            row_elems,
            rows_per_block,
            row_bytes,
            num_blocks,
            lut_offset,
            lut_bytes,
            offsets_offset,
            data_offset,
            payload_bytes,
            flags,
            max_block_bytes,
            digest,
        ) = _SUPLE002_HDR_STRUCT.unpack_from(mv, 0)
        if version != SUPLE002_FORMAT_VERSION:
            raise ValueError(f"unsupported SUPLE002 version {version}")
        try:
            codec = Suple002Codec(codec_id)
        except ValueError:
            raise ValueError(f"unknown SUPLE002 codec_id {codec_id}") from None
        if flags != 0:
            raise ValueError(f"unsupported SUPLE002 flags 0x{flags:08x}")
        if num_rows <= 0 or row_elems <= 0 or rows_per_block <= 0 or row_bytes <= 0:
            raise ValueError("SUPLE002 dimensions must all be > 0")
        if codec.elem_bytes is not None and row_bytes != row_elems * codec.elem_bytes:
            raise ValueError(f"SUPLE002 row_bytes {row_bytes} != {row_elems * codec.elem_bytes}")
        if num_blocks != math.ceil(num_rows / rows_per_block):
            raise ValueError(f"SUPLE002 num_blocks {num_blocks} mismatch")
        if lut_bytes != codec.lut_bytes:
            raise ValueError(f"SUPLE002 lut_bytes {lut_bytes} != expected {codec.lut_bytes}")
        if data_offset < PLE_ALIGNMENT_BYTES or (data_offset % PLE_ALIGNMENT_BYTES) != 0:
            raise ValueError(f"SUPLE002 data_offset {data_offset} is not 16 KiB aligned")
        if payload_bytes <= 0 or max_block_bytes <= 0 or max_block_bytes > MAX_SUPLE002_BLOCK_BYTES:
            raise ValueError("SUPLE002 payload_bytes / max_block_bytes out of bounds")
        return Suple002Header(
            version=version,
            codec=codec,
            num_rows=num_rows,
            row_elems=row_elems,
            rows_per_block=rows_per_block,
            row_bytes=row_bytes,
            num_blocks=num_blocks,
            lut_offset=lut_offset,
            lut_bytes=lut_bytes,
            offsets_offset=offsets_offset,
            data_offset=data_offset,
            payload_bytes=payload_bytes,
            flags=flags,
            max_block_bytes=max_block_bytes,
            sha256=digest.hex(),
        )
    raise ValueError(f"invalid PLE shard magic {magic!r}")


def read_ple_header(path: str | Path) -> PleV1Header | Suple002Header:
    """Read and validate the header of a ``SUPLE001`` or ``SUPLE002`` `.ple` file."""
    with Path(path).open("rb") as f:
        head = f.read(SUPLE002_HEADER_BYTES)
    return decode_ple_header(head)


def _normalize_offsets(block_offsets: Sequence[int] | bytes | bytearray | memoryview) -> tuple[list[int], bytes]:
    if isinstance(block_offsets, (bytes, bytearray, memoryview)):
        raw = bytes(block_offsets)
        if len(raw) % 8 != 0:
            raise ValueError("block_offsets bytes length must be a multiple of 8")
        count = len(raw) // 8
        vals = list(struct.unpack(f"<{count}Q", raw))
        return vals, raw
    vals = [int(v) for v in block_offsets]
    raw = struct.pack(f"<{len(vals)}Q", *vals)
    return vals, raw


def write_suple002_shard(
    path: str | Path,
    *,
    codec: Suple002Codec | str | int,
    num_rows: int,
    row_elems: int,
    rows_per_block: int,
    row_bytes: int,
    lut: bytes | bytearray | memoryview,
    block_offsets: Sequence[int] | bytes | bytearray | memoryview,
    payload: bytes | bytearray | memoryview,
    use_crucible: bool = True,
) -> Suple002Header:
    """Write a 16 KiB-aligned ``SUPLE002`` `.ple` shard from pre-encoded blocks.

    Uses ``superalloy_crucible.write_suple002_shard`` (``F_NOCACHE`` direct I/O) when available
    and ``use_crucible=True``, falling back to a byte-for-byte identical pure-Python writer.
    """
    if isinstance(codec, Suple002Codec):
        codec_enum = codec
    elif isinstance(codec, str):
        codec_enum = Suple002Codec.from_name(codec)
    else:
        codec_enum = Suple002Codec(int(codec))

    if use_crucible:
        try:
            import superalloy_crucible  # type: ignore[import-not-found]

            if hasattr(superalloy_crucible, "write_suple002_shard"):
                offsets_arg = (
                    block_offsets
                    if isinstance(block_offsets, (bytes, bytearray, memoryview))
                    else [int(v) for v in block_offsets]
                )
                d = superalloy_crucible.write_suple002_shard(
                    str(path),
                    int(codec_enum),
                    int(num_rows),
                    int(row_elems),
                    int(rows_per_block),
                    int(row_bytes),
                    lut,
                    offsets_arg,
                    payload,
                )
                return Suple002Header(
                    version=int(d["version"]),
                    codec=Suple002Codec(int(d["codec_id"])),
                    num_rows=int(d["num_rows"]),
                    row_elems=int(d["row_elems"]),
                    rows_per_block=int(d["rows_per_block"]),
                    row_bytes=int(d["row_bytes"]),
                    num_blocks=int(d["num_blocks"]),
                    lut_offset=int(d["lut_offset"]),
                    lut_bytes=int(d["lut_bytes"]),
                    offsets_offset=int(d["offsets_offset"]),
                    data_offset=int(d["data_offset"]),
                    payload_bytes=int(d["payload_bytes"]),
                    flags=int(d["flags"]),
                    max_block_bytes=int(d["max_block_bytes"]),
                    sha256=str(d["sha256"]),
                )
        except ImportError:
            pass

    if num_rows <= 0 or row_elems <= 0 or rows_per_block <= 0 or row_bytes <= 0:
        raise ValueError("num_rows, row_elems, rows_per_block, and row_bytes must all be > 0")
    if codec_enum.elem_bytes is not None and row_bytes != row_elems * codec_enum.elem_bytes:
        raise ValueError(
            f"SUPLE002 {codec_enum.codec_name} expects row_bytes={row_elems * codec_enum.elem_bytes} (got {row_bytes})"
        )
    lut_bytes_obj = bytes(lut)
    if len(lut_bytes_obj) != codec_enum.lut_bytes:
        raise ValueError(
            f"SUPLE002 {codec_enum.codec_name} LUT length {len(lut_bytes_obj)} != expected {codec_enum.lut_bytes}"
        )

    num_blocks = math.ceil(num_rows / rows_per_block)
    offsets_list, offsets_raw = _normalize_offsets(block_offsets)
    if len(offsets_list) != num_blocks + 1:
        raise ValueError(f"block_offsets length {len(offsets_list)} != num_blocks + 1 ({num_blocks + 1})")
    if offsets_list[0] != 0:
        raise ValueError(f"block_offsets[0] must be 0 (got {offsets_list[0]})")

    payload_bytes = offsets_list[-1]
    pay_mv = memoryview(payload)
    if payload_bytes <= 0 or payload_bytes > len(pay_mv):
        raise ValueError(f"payload_bytes {payload_bytes} invalid for payload length {len(pay_mv)}")

    max_block_bytes = 0
    align = codec_enum.block_align
    block_elems = rows_per_block * row_elems
    block_uncomp = rows_per_block * row_bytes
    min_blk = codec_enum.min_block_bytes(block_elems, block_uncomp)
    for b in range(num_blocks):
        s, e = offsets_list[b], offsets_list[b + 1]
        if (s % align) != 0:
            raise ValueError(f"block_offsets[{b}]={s} not {align}-byte aligned")
        if e < s:
            raise ValueError(f"non-monotonic block_offsets at block {b}: {e} < {s}")
        blen = e - s
        if blen < min_blk:
            raise ValueError(
                f"block {b} length {blen} < minimum {min_blk} B for {codec_enum.codec_name}"
            )
        if codec_enum == Suple002Codec.RAW and blen != block_uncomp:
            raise ValueError(
                f"Raw block {b} length {blen} != block_uncompressed_bytes {block_uncomp}"
            )
        if blen > MAX_SUPLE002_BLOCK_BYTES:
            raise ValueError(f"block {b} length {blen} out of range 1..={MAX_SUPLE002_BLOCK_BYTES}")
        if blen > max_block_bytes:
            max_block_bytes = blen

    lut_offset, offsets_offset, data_offset = compute_suple002_layout(codec_enum, num_blocks)
    active_payload = pay_mv[:payload_bytes]

    hasher = hashlib.sha256()
    if lut_bytes_obj:
        hasher.update(lut_bytes_obj)
    hasher.update(active_payload)
    hasher.update(offsets_raw)
    digest_hex = hasher.hexdigest()

    header = Suple002Header(
        version=SUPLE002_FORMAT_VERSION,
        codec=codec_enum,
        num_rows=num_rows,
        row_elems=row_elems,
        rows_per_block=rows_per_block,
        row_bytes=row_bytes,
        num_blocks=num_blocks,
        lut_offset=lut_offset,
        lut_bytes=len(lut_bytes_obj),
        offsets_offset=offsets_offset,
        data_offset=data_offset,
        payload_bytes=payload_bytes,
        flags=0,
        max_block_bytes=max_block_bytes,
        sha256=digest_hex,
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    guard = SUPLE002_GUARD_BYTES if codec_enum.is_compressed else 0
    aligned_end = _align_up(data_offset + payload_bytes + guard, PLE_ALIGNMENT_BYTES)
    tail_pad = aligned_end - (data_offset + payload_bytes)

    with out_path.open("wb") as f:
        f.write(header.encode_page())
        cursor = PLE_ALIGNMENT_BYTES
        if lut_bytes_obj:
            if lut_offset > cursor:
                f.write(bytes(lut_offset - cursor))
            f.write(lut_bytes_obj)
            cursor = lut_offset + len(lut_bytes_obj)
        if offsets_offset > cursor:
            f.write(bytes(offsets_offset - cursor))
        f.write(offsets_raw)
        cursor = offsets_offset + len(offsets_raw)
        if data_offset > cursor:
            f.write(bytes(data_offset - cursor))
        f.write(active_payload)
        if tail_pad > 0:
            f.write(bytes(tail_pad))
        f.flush()

    return header


def write_suple002_from_grain(
    path: str | Path,
    encoded: Any,
    *,
    num_rows: int | None = None,
    row_elems: int | None = None,
    rows_per_block: int = 1,
    use_crucible: bool = True,
) -> Suple002Header:
    """Emit a ``SUPLE002`` `.ple` shard directly from a ``grain.ple_lossless.PleLosslessEncoded`` object.

    Supports both row-granular tables (``rows_per_block=1``) and packed narrow-row tables
    (e.g., ``rows_per_block=32`` where ``encoded.k == rows_per_block * row_elems`` and
    ``encoded.num_rows == ceil(num_rows / rows_per_block)``).
    """
    if rows_per_block <= 0:
        raise ValueError("rows_per_block must be >= 1")
    codec = Suple002Codec.from_grain_kind_and_lanes(encoded.codec_kind, encoded.num_lanes)
    enc_blocks = int(encoded.num_rows)
    enc_k = int(encoded.k)
    elem_bytes = int(encoded.elem_bytes)

    if row_elems is None:
        if (enc_k % rows_per_block) != 0:
            raise ValueError(
                f"encoded.k ({enc_k}) is not divisible by rows_per_block ({rows_per_block})"
            )
        row_elems = enc_k // rows_per_block
    elif row_elems * rows_per_block != enc_k:
        raise ValueError(
            f"row_elems ({row_elems}) * rows_per_block ({rows_per_block}) != encoded.k ({enc_k})"
        )

    if num_rows is None:
        num_rows = enc_blocks * rows_per_block
    elif math.ceil(num_rows / rows_per_block) != enc_blocks:
        raise ValueError(
            f"ceil(num_rows={num_rows} / rows_per_block={rows_per_block}) != encoded.num_rows ({enc_blocks})"
        )

    row_bytes = row_elems * elem_bytes
    return write_suple002_shard(
        path,
        codec=codec,
        num_rows=num_rows,
        row_elems=row_elems,
        rows_per_block=rows_per_block,
        row_bytes=row_bytes,
        lut=encoded.lut,
        block_offsets=encoded.row_offsets,
        payload=encoded.slab,
        use_crucible=use_crucible,
    )


def _header_from_crucible_dict(d: dict[str, Any]) -> Suple002Header:
    return Suple002Header(
        version=int(d["version"]),
        codec=Suple002Codec(int(d["codec_id"])),
        num_rows=int(d["num_rows"]),
        row_elems=int(d["row_elems"]),
        rows_per_block=int(d["rows_per_block"]),
        row_bytes=int(d["row_bytes"]),
        num_blocks=int(d["num_blocks"]),
        lut_offset=int(d["lut_offset"]),
        lut_bytes=int(d["lut_bytes"]),
        offsets_offset=int(d["offsets_offset"]),
        data_offset=int(d["data_offset"]),
        payload_bytes=int(d["payload_bytes"]),
        flags=int(d["flags"]),
        max_block_bytes=int(d["max_block_bytes"]),
        sha256=str(d["sha256"]),
    )


def _coerce_codec(codec: Suple002Codec | str | int) -> Suple002Codec:
    if isinstance(codec, Suple002Codec):
        return codec
    if isinstance(codec, str):
        return Suple002Codec.from_name(codec)
    return Suple002Codec(int(codec))


class Suple002StreamingEncoder:
    """Two-pass O(1)-RAM multi-threaded streaming encoder for ``SUPLE002`` `.ple` shards.

    Backed by ``superalloy_crucible.Suple002StreamingEncoder`` (native Rust + ``F_NOCACHE``).
    """

    def __init__(
        self,
        *,
        codec: Suple002Codec | str | int,
        num_rows: int,
        row_elems: int,
        rows_per_block: int,
        row_bytes: int,
        num_threads: int = 0,
    ) -> None:
        codec_enum = _coerce_codec(codec)
        try:
            import superalloy_crucible  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Suple002StreamingEncoder requires the compiled superalloy_crucible extension"
            ) from exc
        if not hasattr(superalloy_crucible, "Suple002StreamingEncoder"):
            raise RuntimeError(
                "installed superalloy_crucible lacks Suple002StreamingEncoder; rebuild crucible"
            )
        self._codec = codec_enum
        self._inner = superalloy_crucible.Suple002StreamingEncoder(
            int(codec_enum),
            int(num_rows),
            int(row_elems),
            int(rows_per_block),
            int(row_bytes),
            int(num_threads),
        )

    @property
    def codec(self) -> Suple002Codec:
        return self._codec

    def observe_rows(self, raw_rows: bytes | bytearray | memoryview) -> None:
        self._inner.observe_rows(raw_rows)

    def begin_writing(self, path: str | Path) -> None:
        self._inner.begin_writing(str(path))

    def write_rows(self, raw_rows: bytes | bytearray | memoryview) -> None:
        self._inner.write_rows(raw_rows)

    @property
    def rows_observed(self) -> int:
        return int(self._inner.rows_observed())

    @property
    def rows_written(self) -> int:
        return int(self._inner.rows_written())

    def finish(self) -> Suple002Header:
        return _header_from_crucible_dict(self._inner.finish())


def transcode_suple001_to_suple002(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    codec: Suple002Codec | str | int,
    rows_per_block: int = 1,
    row_elems: int | None = None,
    chunk_bytes: int = 64 * 1024 * 1024,
    num_threads: int = 0,
) -> Suple002Header:
    """Stream-transcode a ``SUPLE001`` `.ple` shard into a bit-exact ``SUPLE002`` `.ple` shard."""
    codec_enum = _coerce_codec(codec)
    try:
        import superalloy_crucible  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "transcode_suple001_to_suple002 requires the compiled superalloy_crucible extension"
        ) from exc
    if not hasattr(superalloy_crucible, "transcode_suple001_to_suple002"):
        raise RuntimeError(
            "installed superalloy_crucible lacks transcode_suple001_to_suple002; rebuild crucible"
        )
    d = superalloy_crucible.transcode_suple001_to_suple002(
        str(src_path),
        str(dst_path),
        int(codec_enum),
        int(rows_per_block),
        None if row_elems is None else int(row_elems),
        int(chunk_bytes),
        int(num_threads),
    )
    return _header_from_crucible_dict(d)


__all__ = [
    "MAX_SUPLE002_BLOCK_BYTES",
    "MAX_SUPLE002_OFFSETS_BYTES",
    "PLE_ALIGNMENT_BYTES",
    "PleV1Header",
    "SUPLE001_FORMAT_VERSION",
    "SUPLE001_MAGIC",
    "SUPLE002_FORMAT_VERSION",
    "SUPLE002_GUARD_BYTES",
    "SUPLE002_HEADER_BYTES",
    "SUPLE002_MAGIC",
    "SUPLE002_META_ALIGN_BYTES",
    "Suple002Codec",
    "Suple002Header",
    "Suple002StreamingEncoder",
    "compute_suple002_layout",
    "decode_ple_header",
    "read_ple_header",
    "transcode_suple001_to_suple002",
    "write_suple002_from_grain",
    "write_suple002_shard",
]
