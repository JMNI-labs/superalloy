"""Forge-ABI contracts for 16 KiB-aligned Engram / PLE external embedding tables."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath

PAGE_ALIGNMENT_BYTES: int = 16_384


class EngramStorageMode(StrEnum):
    """UMA zero-copy mmap vs direct-I/O NVMe streaming mode."""

    UMA_NOCOPY = "uma_nocopy"
    SSD_DIRECT = "ssd_direct"


@dataclass(frozen=True, slots=True)
class EngramTableSpec:
    """Descriptor for an external 16 KiB-aligned Engram or PLE table."""

    table_id: int
    num_rows: int
    row_bytes: int
    scale_row_bytes: int
    storage_mode: EngramStorageMode
    payload_offset_bytes: int = 0
    name: str = ""
    embedding_width: int = 0
    scale_block: int = 0
    ngram_max_order: int = 1
    hash_multipliers: tuple[int, ...] = ()
    head_vocab_sizes: tuple[int, ...] = ()
    head_offsets: tuple[int, ...] = ()
    canonical_map_asset: str = ""
    shard_filename: str = ""
    shard_sha256: str = ""

    def validate(self) -> None:
        if self.table_id < 0:
            raise ValueError("table_id must be >= 0")
        if self.num_rows <= 0 or self.row_bytes <= 0:
            raise ValueError("num_rows and row_bytes must be > 0")
        if self.scale_row_bytes < 0:
            raise ValueError("scale_row_bytes must be >= 0")
        if self.scale_row_bytes > 0 and self.scale_row_bytes >= self.row_bytes:
            raise ValueError(
                f"scale_row_bytes ({self.scale_row_bytes}) must be < row_bytes ({self.row_bytes})"
            )
        if (self.payload_offset_bytes % PAGE_ALIGNMENT_BYTES) != 0:
            raise ValueError(
                f"payload_offset_bytes ({self.payload_offset_bytes}) must be 16 KiB aligned"
            )
        if self.embedding_width < 0 or self.scale_block < 0:
            raise ValueError("embedding_width and scale_block must be >= 0")
        if len(self.head_vocab_sizes) != len(self.head_offsets):
            raise ValueError(
                f"head_vocab_sizes len ({len(self.head_vocab_sizes)}) != "
                f"head_offsets len ({len(self.head_offsets)})"
            )
        for idx, (sz, off) in enumerate(zip(self.head_vocab_sizes, self.head_offsets, strict=True)):
            if sz <= 0 or off < 0 or off + sz > self.num_rows:
                raise ValueError(
                    f"head[{idx}] span [{off}, {off + sz}) invalid for num_rows={self.num_rows}"
                )
        if self.ngram_max_order > 1:
            if len(self.hash_multipliers) < self.ngram_max_order:
                raise ValueError(
                    f"ngram_max_order={self.ngram_max_order} requires >= {self.ngram_max_order} "
                    f"hash_multipliers (got {len(self.hash_multipliers)})"
                )
            if any(m <= 0 for m in self.hash_multipliers):
                raise ValueError("hash_multipliers must all be positive")
            num_orders = self.ngram_max_order - 1
            if not self.head_vocab_sizes or (len(self.head_vocab_sizes) % num_orders) != 0:
                raise ValueError(
                    f"ngram_max_order={self.ngram_max_order} requires non-empty head_vocab_sizes "
                    f"divisible by {num_orders}"
                )
        if self.shard_sha256:
            if len(self.shard_sha256) != 64:
                raise ValueError("shard_sha256 must be empty or a 64-character hex string")
            bytes.fromhex(self.shard_sha256)
        if self.shard_filename:
            if (
                self.shard_filename.startswith("/")
                or "\\" in self.shard_filename
                or "\x00" in self.shard_filename
                or ".." in PurePosixPath(self.shard_filename).parts
            ):
                raise ValueError(f"shard_filename {self.shard_filename!r} must be a safe relative path")


@dataclass(frozen=True, slots=True)
class EngramPrefetchSpec:
    """Bounded worker and 4-way two-choice RowCache sizing for SSD Engram streaming."""

    reader_threads: int = 4
    cache_rows: int = 4096
    resident_scales: bool = True

    def validate(self) -> None:
        if self.reader_threads <= 0:
            raise ValueError("reader_threads must be > 0")
        if self.cache_rows <= 0 or (self.cache_rows % 4) != 0:
            raise ValueError("cache_rows must be a positive multiple of 4 (4-way cache)")
