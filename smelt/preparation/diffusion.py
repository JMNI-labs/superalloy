"""Forge-ABI typed diffusion & omnimodal delivery contracts (zero model names, zero domain math)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from smelt.preparation.programs import ProgramRecorder, ValueBindingRecord

STATE_ALIGN_BYTES: int = 256


class MediaModality(IntEnum):
    """Exact enum values matching ``runtime_core.proto::MediaModality``."""

    UNSPECIFIED = 0
    IMAGE = 1
    VIDEO = 2
    AUDIO = 3
    AUDIO_VIDEO = 4


class MediaPixelFormat(IntEnum):
    """Exact enum values matching ``runtime_core.proto::MediaPixelFormat``."""

    UNSPECIFIED = 0
    RGB8 = 1
    RGBA8 = 2
    NV12 = 3


class AudioPcmFormat(IntEnum):
    """Exact enum values matching ``runtime_core.proto::AudioPcmFormat``."""

    UNSPECIFIED = 0
    PCM_S16LE = 1
    PCM_F32LE = 2


def expected_visual_output_bytes(
    pixel_format: MediaPixelFormat,
    width: int,
    height: int,
    frames: int,
) -> int:
    """Return the exact visual byte span for a packed pixel format and shape."""
    if pixel_format == MediaPixelFormat.RGB8:
        return width * height * frames * 3
    if pixel_format == MediaPixelFormat.RGBA8:
        return width * height * frames * 4
    if pixel_format == MediaPixelFormat.NV12:
        if (width % 2) != 0 or (height % 2) != 0:
            raise ValueError(f"NV12 requires even width and height, got {width}x{height}")
        return (width * height * frames * 3) // 2
    raise ValueError(f"Unsupported MediaPixelFormat: {pixel_format!r}")


def expected_audio_output_bytes(
    audio_format: AudioPcmFormat,
    audio_samples: int,
    audio_channels: int,
) -> int:
    """Return the exact audio byte span for an interleaved PCM format."""
    if audio_format == AudioPcmFormat.PCM_S16LE:
        return audio_samples * audio_channels * 2
    if audio_format == AudioPcmFormat.PCM_F32LE:
        return audio_samples * audio_channels * 4
    raise ValueError(f"Unsupported AudioPcmFormat: {audio_format!r}")


@dataclass(frozen=True, slots=True)
class IterationBounds:
    """Declarative step count bounds matching ``runtime_core.proto::IterationBounds``."""

    min_steps: int
    default_steps: int
    max_steps: int

    def validate(self) -> None:
        if self.min_steps < 1:
            raise ValueError(f"IterationBounds.min_steps ({self.min_steps}) must be >= 1")
        if self.default_steps < self.min_steps or self.default_steps > self.max_steps:
            raise ValueError(
                f"IterationBounds requires 1 <= min_steps ({self.min_steps}) <= "
                f"default_steps ({self.default_steps}) <= max_steps ({self.max_steps})"
            )

    def to_dict(self) -> dict[str, int]:
        return {
            "min_steps": int(self.min_steps),
            "default_steps": int(self.default_steps),
            "max_steps": int(self.max_steps),
        }


@dataclass(frozen=True, slots=True)
class MediaBucketSpec:
    """Prepared resolution/frame/audio bucket matching ``runtime_core.proto::MediaBucketSpec``."""

    bucket_index: int
    label: str
    width: int = 0
    height: int = 0
    frames: int = 1
    fps_numerator: int = 0
    fps_denominator: int = 0
    audio_sample_rate_hz: int = 0
    audio_channels: int = 0
    audio_samples: int = 0
    visual_output_bytes: int = 0
    audio_output_bytes: int = 0
    required_state_row_bytes: int = 0

    def validate(
        self,
        *,
        modality: MediaModality,
        pixel_format: MediaPixelFormat,
        audio_format: AudioPcmFormat,
    ) -> None:
        if self.bucket_index < 0:
            raise ValueError("MediaBucketSpec.bucket_index must be >= 0")
        if not self.label or self.label.strip() != self.label:
            raise ValueError(f"MediaBucketSpec.label must be non-empty trimmed string, got {self.label!r}")
        if self.fps_numerator < 0 or self.fps_denominator < 0:
            raise ValueError("MediaBucketSpec fps numerator/denominator must be >= 0")
        if self.fps_numerator > 0 and self.fps_denominator < 1:
            raise ValueError("MediaBucketSpec.fps_denominator must be >= 1 when fps_numerator > 0")
        if self.required_state_row_bytes < 0:
            raise ValueError("MediaBucketSpec.required_state_row_bytes must be >= 0")

        has_visual = modality in (MediaModality.IMAGE, MediaModality.VIDEO, MediaModality.AUDIO_VIDEO)
        has_audio = modality in (MediaModality.AUDIO, MediaModality.AUDIO_VIDEO)

        if has_visual:
            if self.width <= 0 or self.height <= 0 or self.frames < 1:
                raise ValueError(
                    f"Visual MediaBucketSpec {self.label!r} requires width > 0, height > 0, frames >= 1"
                )
            if modality == MediaModality.IMAGE and self.frames != 1:
                raise ValueError(
                    f"IMAGE MediaBucketSpec {self.label!r} requires frames == 1 (got {self.frames})"
                )
            exp_vis = expected_visual_output_bytes(
                pixel_format, self.width, self.height, self.frames
            )
            if self.visual_output_bytes != exp_vis:
                raise ValueError(
                    f"MediaBucketSpec {self.label!r} visual_output_bytes ({self.visual_output_bytes}) "
                    f"!= expected {exp_vis}"
                )
        elif self.visual_output_bytes != 0:
            raise ValueError(
                f"Audio-only MediaBucketSpec {self.label!r} must set visual_output_bytes == 0"
            )

        if has_audio:
            if self.audio_sample_rate_hz <= 0 or self.audio_channels <= 0 or self.audio_samples <= 0:
                raise ValueError(
                    f"Audio MediaBucketSpec {self.label!r} requires positive sample_rate, channels, samples"
                )
            exp_aud = expected_audio_output_bytes(
                audio_format, self.audio_samples, self.audio_channels
            )
            if self.audio_output_bytes != exp_aud:
                raise ValueError(
                    f"MediaBucketSpec {self.label!r} audio_output_bytes ({self.audio_output_bytes}) "
                    f"!= expected {exp_aud}"
                )
        elif self.audio_output_bytes != 0:
            raise ValueError(
                f"Silent MediaBucketSpec {self.label!r} must set audio_output_bytes == 0"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_index": int(self.bucket_index),
            "label": self.label,
            "width": int(self.width),
            "height": int(self.height),
            "frames": int(self.frames),
            "fps_numerator": int(self.fps_numerator),
            "fps_denominator": int(self.fps_denominator),
            "audio_sample_rate_hz": int(self.audio_sample_rate_hz),
            "audio_channels": int(self.audio_channels),
            "audio_samples": int(self.audio_samples),
            "visual_output_bytes": int(self.visual_output_bytes),
            "audio_output_bytes": int(self.audio_output_bytes),
            "required_state_row_bytes": int(self.required_state_row_bytes),
        }


@dataclass(frozen=True, slots=True)
class DiffusionDeliveryContract:
    """Forge-ABI diffusion contract matching ``runtime_core.proto::DiffusionContract``."""

    modality: MediaModality
    iterations: IterationBounds
    buckets: tuple[MediaBucketSpec, ...]
    pixel_format: MediaPixelFormat = MediaPixelFormat.UNSPECIFIED
    audio_format: AudioPcmFormat = AudioPcmFormat.UNSPECIFIED
    default_bucket_index: int = 0
    max_batch_outputs: int = 1
    supports_edits: bool = False
    supports_mask: bool = False
    supports_negative_prompt: bool = False
    max_reference_media: int = 0
    max_reference_media_bytes: int = 0
    requires_text_encoder: bool = True
    supported_output_formats: tuple[str, ...] = ("png",)
    default_output_format: str = "png"

    def validate(self, *, max_active: int | None = None, row_bytes: int | None = None) -> None:
        if self.modality == MediaModality.UNSPECIFIED:
            raise ValueError("MediaModality.UNSPECIFIED (0) is forbidden")
        has_visual = self.modality in (
            MediaModality.IMAGE,
            MediaModality.VIDEO,
            MediaModality.AUDIO_VIDEO,
        )
        has_audio = self.modality in (MediaModality.AUDIO, MediaModality.AUDIO_VIDEO)
        if has_visual and self.pixel_format == MediaPixelFormat.UNSPECIFIED:
            raise ValueError("Visual modality requires non-UNSPECIFIED pixel_format")
        if has_audio and self.audio_format == AudioPcmFormat.UNSPECIFIED:
            raise ValueError("Audio modality requires non-UNSPECIFIED audio_format")
        self.iterations.validate()
        if not self.buckets:
            raise ValueError("DiffusionDeliveryContract.buckets must be non-empty")
        if not (0 <= self.default_bucket_index < len(self.buckets)):
            raise ValueError(
                f"default_bucket_index ({self.default_bucket_index}) out of range [0, {len(self.buckets)})"
            )
        seen_labels: set[str] = set()
        for idx, bucket in enumerate(self.buckets):
            if bucket.bucket_index != idx:
                raise ValueError(
                    f"buckets[{idx}].bucket_index ({bucket.bucket_index}) must equal positional index {idx}"
                )
            bucket.validate(
                modality=self.modality,
                pixel_format=self.pixel_format,
                audio_format=self.audio_format,
            )
            if bucket.label in seen_labels:
                raise ValueError(f"Duplicate MediaBucketSpec label: {bucket.label!r}")
            seen_labels.add(bucket.label)
            if row_bytes is not None and bucket.required_state_row_bytes > row_bytes:
                raise ValueError(
                    f"MediaBucketSpec {bucket.label!r} required_state_row_bytes "
                    f"({bucket.required_state_row_bytes}) exceeds row_bytes ({row_bytes})"
                )
        if self.max_batch_outputs < 1:
            raise ValueError("max_batch_outputs must be >= 1")
        if max_active is not None and self.max_batch_outputs > max_active:
            raise ValueError(
                f"max_batch_outputs ({self.max_batch_outputs}) must be <= max_active ({max_active})"
            )
        if self.max_reference_media < 0 or self.max_reference_media_bytes < 0:
            raise ValueError("max_reference_media and max_reference_media_bytes must be >= 0")
        if not self.supported_output_formats:
            raise ValueError("supported_output_formats must be non-empty")
        seen_fmts: set[str] = set()
        for fmt in self.supported_output_formats:
            if not fmt or fmt.strip() != fmt:
                raise ValueError(f"Invalid supported_output_format: {fmt!r}")
            if fmt in seen_fmts:
                raise ValueError(f"Duplicate supported_output_format: {fmt!r}")
            seen_fmts.add(fmt)
        if not self.default_output_format or self.default_output_format not in seen_fmts:
            raise ValueError(
                f"default_output_format {self.default_output_format!r} must be in "
                f"supported_output_formats {list(self.supported_output_formats)!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": int(self.modality),
            "modality_name": self.modality.name,
            "iterations": self.iterations.to_dict(),
            "pixel_format": int(self.pixel_format),
            "audio_format": int(self.audio_format),
            "default_bucket_index": int(self.default_bucket_index),
            "buckets": [b.to_dict() for b in self.buckets],
            "max_batch_outputs": int(self.max_batch_outputs),
            "supports_edits": bool(self.supports_edits),
            "supports_mask": bool(self.supports_mask),
            "supports_negative_prompt": bool(self.supports_negative_prompt),
            "max_reference_media": int(self.max_reference_media),
            "max_reference_media_bytes": int(self.max_reference_media_bytes),
            "requires_text_encoder": bool(self.requires_text_encoder),
            "supported_output_formats": list(self.supported_output_formats),
            "default_output_format": self.default_output_format,
        }


# ---------------------------------------------------------------------------
# Pure-ABI binding helpers (zero math; binds ValueSource 51..61 onto recorders)
# ---------------------------------------------------------------------------


def bind_diffusion_step_index(
    recorder: ProgramRecorder,
    allocation_id: int,
    *,
    byte_offset: int = 0,
) -> ValueBindingRecord:
    from smelt.preparation.programs import InputIndexingKind, ValueBindingRecord, ValueSourceKind

    recorder.bind_input(
        allocation_id,
        ValueSourceKind.DIFFUSION_STEP_INDEX,
        byte_offset=byte_offset,
        indexing=InputIndexingKind.SCALAR,
    )
    return ValueBindingRecord(
        allocation_id=allocation_id,
        byte_offset=byte_offset,
        source=ValueSourceKind.DIFFUSION_STEP_INDEX,
        indexing=InputIndexingKind.SCALAR,
    )


def bind_diffusion_step_count(
    recorder: ProgramRecorder,
    allocation_id: int,
    *,
    byte_offset: int = 0,
) -> ValueBindingRecord:
    from smelt.preparation.programs import InputIndexingKind, ValueBindingRecord, ValueSourceKind

    recorder.bind_input(
        allocation_id,
        ValueSourceKind.DIFFUSION_STEP_COUNT,
        byte_offset=byte_offset,
        indexing=InputIndexingKind.SCALAR,
    )
    return ValueBindingRecord(
        allocation_id=allocation_id,
        byte_offset=byte_offset,
        source=ValueSourceKind.DIFFUSION_STEP_COUNT,
        indexing=InputIndexingKind.SCALAR,
    )


def bind_diffusion_seed(
    recorder: ProgramRecorder,
    allocation_id: int,
    *,
    byte_offset: int = 0,
) -> ValueBindingRecord:
    from smelt.preparation.programs import InputIndexingKind, ValueBindingRecord, ValueSourceKind

    recorder.bind_input(
        allocation_id,
        ValueSourceKind.DIFFUSION_SEED,
        byte_offset=byte_offset,
        indexing=InputIndexingKind.SCALAR,
    )
    return ValueBindingRecord(
        allocation_id=allocation_id,
        byte_offset=byte_offset,
        source=ValueSourceKind.DIFFUSION_SEED,
        indexing=InputIndexingKind.SCALAR,
    )


def bind_diffusion_bucket_index(
    recorder: ProgramRecorder,
    allocation_id: int,
    *,
    byte_offset: int = 0,
) -> ValueBindingRecord:
    from smelt.preparation.programs import InputIndexingKind, ValueBindingRecord, ValueSourceKind

    recorder.bind_input(
        allocation_id,
        ValueSourceKind.DIFFUSION_BUCKET_INDEX,
        byte_offset=byte_offset,
        indexing=InputIndexingKind.SCALAR,
    )
    return ValueBindingRecord(
        allocation_id=allocation_id,
        byte_offset=byte_offset,
        source=ValueSourceKind.DIFFUSION_BUCKET_INDEX,
        indexing=InputIndexingKind.SCALAR,
    )


def bind_diffusion_dims(
    recorder: ProgramRecorder,
    allocation_id: int,
    *,
    byte_offset: int = 0,
) -> ValueBindingRecord:
    from smelt.preparation.programs import InputIndexingKind, ValueBindingRecord, ValueSourceKind

    recorder.bind_input(
        allocation_id,
        ValueSourceKind.DIFFUSION_DIMS,
        byte_offset=byte_offset,
        indexing=InputIndexingKind.SCALAR,
    )
    return ValueBindingRecord(
        allocation_id=allocation_id,
        byte_offset=byte_offset,
        source=ValueSourceKind.DIFFUSION_DIMS,
        indexing=InputIndexingKind.SCALAR,
    )


def bind_image_feature_slot(
    recorder: ProgramRecorder,
    allocation_id: int,
    *,
    byte_offset: int = 0,
) -> ValueBindingRecord:
    from smelt.preparation.programs import InputIndexingKind, ValueBindingRecord, ValueSourceKind

    recorder.bind_input(
        allocation_id,
        ValueSourceKind.IMAGE_FEATURE_SLOT,
        byte_offset=byte_offset,
        indexing=InputIndexingKind.SCALAR,
    )
    return ValueBindingRecord(
        allocation_id=allocation_id,
        byte_offset=byte_offset,
        source=ValueSourceKind.IMAGE_FEATURE_SLOT,
        indexing=InputIndexingKind.SCALAR,
    )


def bind_media_output_bytes(
    recorder: ProgramRecorder,
    allocation_id: int,
    *,
    byte_offset: int = 0,
) -> ValueBindingRecord:
    from smelt.preparation.programs import InputIndexingKind, ValueBindingRecord, ValueSourceKind

    recorder.bind_input(
        allocation_id,
        ValueSourceKind.MEDIA_OUTPUT_BYTES,
        byte_offset=byte_offset,
        indexing=InputIndexingKind.SCALAR,
    )
    return ValueBindingRecord(
        allocation_id=allocation_id,
        byte_offset=byte_offset,
        source=ValueSourceKind.MEDIA_OUTPUT_BYTES,
        indexing=InputIndexingKind.SCALAR,
    )


def bind_audio_output_bytes(
    recorder: ProgramRecorder,
    allocation_id: int,
    *,
    byte_offset: int = 0,
) -> ValueBindingRecord:
    from smelt.preparation.programs import InputIndexingKind, ValueBindingRecord, ValueSourceKind

    recorder.bind_input(
        allocation_id,
        ValueSourceKind.AUDIO_OUTPUT_BYTES,
        byte_offset=byte_offset,
        indexing=InputIndexingKind.SCALAR,
    )
    return ValueBindingRecord(
        allocation_id=allocation_id,
        byte_offset=byte_offset,
        source=ValueSourceKind.AUDIO_OUTPUT_BYTES,
        indexing=InputIndexingKind.SCALAR,
    )


__all__ = [
    "AudioPcmFormat",
    "DiffusionDeliveryContract",
    "IterationBounds",
    "MediaBucketSpec",
    "MediaModality",
    "MediaPixelFormat",
    "bind_audio_output_bytes",
    "bind_diffusion_bucket_index",
    "bind_diffusion_dims",
    "bind_diffusion_seed",
    "bind_diffusion_step_count",
    "bind_diffusion_step_index",
    "bind_image_feature_slot",
    "bind_media_output_bytes",
    "expected_audio_output_bytes",
    "expected_visual_output_bytes",
]
