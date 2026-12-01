from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

_DEPTH_STENCIL_DTYPE = np.dtype(
    {
        "names": ("depth", "stencil"),
        "formats": (np.float32, np.uint8),
        "offsets": (0, 4),
        "itemsize": 8,
    }
)


@dataclass(frozen=True)
class TextureFormat:
    """One row of ``source/include/VernonFormats.def``; instances live in ``vernon_dsl._formats``."""

    name: str
    _native_name: str
    component_class: str
    element: str
    channels: int
    """Host array channels of a texel, or the bytes of a block of a compressed format; a packed format holds all its
    components in one."""
    components: int
    """Components a shader reads and writes; the depth of a depth format."""
    integer_bits: tuple[int, ...]
    """Bits of each component of an integer format, in shader component order; empty for any other format."""
    pixel_bytes: int
    aspects: frozenset[str]
    capabilities: frozenset[str]
    block_width: int = 1
    """Texels per block of a compressed format along x; 1 for any other format."""
    block_height: int = 1

    @property
    def compressed(self) -> bool:
        """Host data holds the format's blocks, one host array element per byte, block row by block row."""
        return self.block_width * self.block_height > 1

    @property
    def storage(self) -> bool:
        return "storage" in self.capabilities

    @property
    def integer(self) -> bool:
        return self.component_class in ("uint", "sint")

    @property
    def shader_scalar(self) -> str:
        """Scalar type a shader reads from and writes to this format."""
        return {"uint": "u32", "sint": "i32"}.get(self.component_class, "f32")

    @cached_property
    def dtype(self) -> np.dtype[Any]:
        if self.aspects == {"depth", "stencil"}:
            return _DEPTH_STENCIL_DTYPE
        return np.dtype(self.element)
