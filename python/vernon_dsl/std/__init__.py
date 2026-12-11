"""Host standard library (`vernon_dsl.std`): pure Host/shared modules with full Python + AOT parity.

Modules:
- `vernon_dsl.std.rng`: deterministic `Pcg32` PRNG
- `vernon_dsl.std.math`: `Quat`, `AABB`, `Ray`, `lerp`, `smoothstep`, transforms on `Vector`/`Matrix`
- `vernon_dsl.std.collections`: `RingBuffer`, `RingBufferF32`, in-place sorts
- `vernon_dsl.std.json`: zero-dependency JSON encode/decode & field readers
"""

from . import collections, json, math, rng

__all__ = ["rng", "math", "collections", "json"]
