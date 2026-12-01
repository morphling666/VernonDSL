"""Bugs the frontend fuzzer found: `/=` on an integer divided as integers where Python makes a float, an infinite
float literal printed as MLIR could not parse, and literals out of their type's range reached native parsing or
became infinities."""

from __future__ import annotations

from typing import Annotated

import numpy as np
import vernon_dsl as vd

from . import Regression


@vd.kernel(workgroup_size=(4, 1, 1))
def true_division_into_integer(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("global_invocation_id")],
) -> None:
    value = vd.i32(gid[0]) + 7
    value /= 2
    output[gid[0]] = value


@vd.kernel(workgroup_size=(4, 1, 1))
def infinite_literals(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("global_invocation_id")],
) -> None:
    output[gid[0]] = 1e309 if gid[0] % 2 == 0 else -1e309


@vd.kernel(workgroup_size=(4, 1, 1))
def integer_literal_out_of_range(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("global_invocation_id")],
) -> None:
    output[gid[0]] = vd.i32(gid[0]) + 1099511627776


@vd.kernel(workgroup_size=(4, 1, 1))
def float_literal_out_of_range(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("global_invocation_id")],
) -> None:
    output[gid[0]] = vd.f32(gid[0]) * 1e300


REGRESSIONS = (
    Regression(
        true_division_into_integer,
        frozenset({"LANG-SCALAR-003"}),
        (1, 1, 1),
        (np.zeros(4, np.int32),),
        rejection="'/=' makes a float",
        rejected_at="value",
    ),
    Regression(infinite_literals, frozenset({"LANG-SCALAR-001"}), (1, 1, 1), (np.zeros(4, np.float32),)),
    Regression(
        integer_literal_out_of_range,
        frozenset({"LANG-SCALAR-001"}),
        (1, 1, 1),
        (np.zeros(4, np.int32),),
        rejection="literal 1099511627776 does not fit in i32",
        rejected_at="1099511627776",
    ),
    Regression(
        float_literal_out_of_range,
        frozenset({"LANG-SCALAR-001"}),
        (1, 1, 1),
        (np.zeros(4, np.float32),),
        rejection="does not fit in f32",
        rejected_at="1e+300",
    ),
)
