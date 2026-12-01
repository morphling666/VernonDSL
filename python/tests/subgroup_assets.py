from __future__ import annotations

from typing import Annotated

import vernon_dsl as vd

COMPACT_LANES = 64
COMPACT_GROUPS = 3


@vd.kernel(workgroup_size=(COMPACT_LANES, 1, 1))
def compact_per_workgroup(
    values: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    totals: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    group: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    """Each subgroup reserves one range for its flagged values with one atomic and fills it by exclusive count."""
    i = gid[0]
    keep = values[i] % 2 == 1
    kept = vd.subgroup_count(keep)
    slot = vd.subgroup_exclusive_count(keep)
    first = vd.u32(0)
    if vd.subgroup_lane() == 0:
        first = vd.atomic_add(totals, group[0], kept)
    first = vd.subgroup_shuffle(first, 0)
    if keep:
        vd.scatter(output, group[0] * COMPACT_LANES + first + slot, values[i])


class CompactPerWorkgroup(vd.Module):
    def forward(self, values, output, totals):
        compact_per_workgroup(values, output, totals, grid=(COMPACT_GROUPS, 1, 1))


compact_per_workgroup_asset = vd.program_asset(id="tests/compact_per_workgroup", program=CompactPerWorkgroup())
