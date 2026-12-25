"""Forge-ABI typed vision delivery selectors (enum 0 = unspecified and strictly rejected)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class ImagePreprocessorSelector(IntEnum):
    UNSPECIFIED = 0
    STANDARD_RGB_RESIZE = 1
    DYNAMIC_PATCH_GRID = 2
    ROW_MAJOR_GRID = 3
    PATCH_MERGE = 4
    PADDED_GRID = 5


class ImageLayoutSelector(IntEnum):
    UNSPECIFIED = 0
    PATCH_FLAT_NHWC = 1
    MERGED_SPATIAL_2X2 = 2
    BRACKETED_TOKENS = 3
    CLASS_TOKEN = 4


@dataclass(frozen=True, slots=True)
class VisionDeliveryContract:
    """Host-to-GPU vision preprocessor & layout selector contract."""

    preprocessor: ImagePreprocessorSelector
    layout: ImageLayoutSelector
    max_image_pixels: int

    def validate(self) -> None:
        if self.preprocessor == ImagePreprocessorSelector.UNSPECIFIED:
            raise ValueError("ImagePreprocessorSelector.UNSPECIFIED (0) is forbidden")
        if self.layout == ImageLayoutSelector.UNSPECIFIED:
            raise ValueError("ImageLayoutSelector.UNSPECIFIED (0) is forbidden")
        if self.max_image_pixels <= 0:
            raise ValueError("max_image_pixels must be > 0")
