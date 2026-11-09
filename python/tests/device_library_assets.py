from __future__ import annotations

from typing import Annotated

import vernon_dsl as vd
from vernon_dsl import lib

RADIX_SORT_CAPACITY = 2000
GATHER_CAPACITY = 3 * lib.BLOCK + 9
GATHER_LANES = 64


@vd.kernel(workgroup_size=(GATHER_LANES, 1, 1))
def gather_flagged(
    groups: vd.TensorView[vd.u32, (3,), vd.read],
    count: vd.TensorView[vd.u32, (1,), vd.read],
    indices: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    values: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    if i < count[0]:
        output[i] = values[indices[i]]


class GatherFlagged(vd.Module):
    """`output[k]` = the value of the k-th flagged element, launched over only the workgroups the device count needs."""

    def __init__(self, capacity: int) -> None:
        super().__init__()
        self.capacity = capacity
        self.compact = lib.Compact(capacity)
        self.groups = lib.WorkgroupCounts(GATHER_LANES, capacity)

    def forward(self, flags, values, output):
        indices = vd.storage.zeros(dtype=vd.u32, shape=(self.capacity,))
        count = self.compact(flags, indices)
        groups = self.groups(count)
        gather_flagged(groups, count, indices, values, output, grid=groups)


radix_sort_asset = vd.program_asset(id="tests/radix_sort", program=lib.RadixSort(RADIX_SORT_CAPACITY))
gather_flagged_asset = vd.program_asset(id="tests/gather_flagged", program=GatherFlagged(GATHER_CAPACITY))
