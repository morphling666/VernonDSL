"""Bugs found by the metamorphic rewrites: helpers validated outside their entry, and early returns lowering the
rest of a block statement by statement."""

from __future__ import annotations

from typing import Annotated

import numpy as np
import vernon_dsl as vd

from . import Regression


@vd.func
def count_once(values):
    vd.atomic_add(values, 0, 1.0)


@vd.kernel(workgroup_size=(4, 1, 1))
def atomic_through_generic_helper(values: vd.TensorView[vd.f32, (vd.dyn,), vd.read_write]) -> None:
    count_once(values)


@vd.func
def store_first(output: vd.TensorView[vd.f32, (vd.dyn,), vd.write]) -> None:
    output[0] = 1.0


@vd.kernel(workgroup_size=(4, 1, 1))
def unproven_store_through_helper(output: vd.TensorView[vd.f32, (vd.dyn,), vd.write]) -> None:
    store_first(output)


@vd.func(shared=True)
def generic_square(value):
    return value * value


@vd.func(shared=True)
def fourth_power(value: vd.f32) -> vd.f32:
    return generic_square(generic_square(value))


@vd.kernel(workgroup_size=(4, 1, 1))
def shared_generic_helper(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("global_invocation_id")],
) -> None:
    output[gid[0]] = fourth_power(vd.f32(gid[0]))


@vd.kernel(workgroup_size=(4, 1, 1))
def allocation_and_store_after_early_return(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("global_invocation_id")],
    lid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("local_invocation_id")],
) -> None:
    if output.shape[0] < 0:
        return
    shared = vd.workgroup_storage(vd.i32, shape=(4,))
    lane = gid[0]
    shared[lid[0]] = vd.i32(lane)
    vd.workgroup_barrier()
    output[lane] = shared[3 - lid[0]]


@vd.kernel(workgroup_size=(4, 1, 1))
def barrier_under_loop_carried_count(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("global_invocation_id")],
) -> None:
    count = 0
    for _ in range(2):
        count = count + 1
    if count > 0:
        vd.workgroup_barrier()
    output[gid[0]] = count


REGRESSIONS = (
    Regression(
        atomic_through_generic_helper,
        frozenset({"LANG-HELPER-001", "LANG-ATOMIC-002"}),
        (2, 1, 1),
        (np.zeros(1, np.float32),),
    ),
    Regression(
        unproven_store_through_helper,
        frozenset({"LANG-HELPER-001"}),
        (2, 1, 1),
        (np.zeros(1, np.float32),),
        rejection="not proven lane-exclusive",
        rejected_at="output[0]",
    ),
    Regression(shared_generic_helper, frozenset({"LANG-HELPER-002"}), (1, 1, 1), (np.zeros(4, np.float32),)),
    Regression(
        allocation_and_store_after_early_return,
        frozenset({"LANG-CONTROL-004", "LANG-WORKGROUP-001", "LANG-BARRIER-001"}),
        (2, 1, 1),
        (np.zeros(8, np.int32),),
    ),
    Regression(
        barrier_under_loop_carried_count,
        frozenset({"LANG-BARRIER-001"}),
        (1, 1, 1),
        (np.zeros(4, np.int32),),
    ),
)
