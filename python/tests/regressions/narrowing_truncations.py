"""NVIDIA's OpenGL compiler dropped unsigned truncations to 8 or 16 bits of values it took to fit already, found by the
program generator (seeds 70, 205, 272 and 275)."""

from __future__ import annotations

from typing import Annotated

import numpy as np
import vernon_dsl as vd

from . import Regression


@vd.kernel(workgroup_size=(4, 1, 1))
def truncated_products_and_quotients(
    unsigned: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    signed: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    masked: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    remainder: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    shifted: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    byte: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    quotient: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    assembled: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    product = (unsigned[lane] & 1023) * ((unsigned[lane] >> 3) & 1023)
    masked[lane] = product & 65535
    remainder[lane] = product % 65536
    shifted[lane] = (product << 16) >> 16
    byte[lane] = ((unsigned[lane] & 255) * (unsigned[lane] & 1023)) & 255
    quotient[lane] = (signed[lane] // ((signed[lane] & 7) + 1)) & 65535
    assembled[lane] = (product & 65534) | (product & 1)


_UNSIGNED = np.array([1000, 300, 70000, 123456789, 65535, 1023, 4097, 999999], np.uint32)

REGRESSIONS = (
    Regression(
        truncated_products_and_quotients,
        frozenset({"LANG-SCALAR-003"}),
        (2, 1, 1),
        (
            _UNSIGNED,
            np.array([-6002, -1, 6002, -65537, -123456, 7, -8, 2147483647], np.int32),
            *(np.zeros(8, np.uint32) for _ in range(4)),
            np.zeros(8, np.int32),
            np.zeros(8, np.uint32),
        ),
    ),
)
