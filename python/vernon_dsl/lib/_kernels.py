"""Kernels of the device library. The scans, compaction and radix sort take blocks of `BLOCK` consecutive elements,
`ITEMS` per lane, so each lane owns the elements `ITEMS * gid .. ITEMS * gid + ITEMS - 1` and a block's elements are
its lanes' in lane order. The other kernels take one element per lane."""

from __future__ import annotations

from typing import Annotated

import vernon_dsl as vd

LANES = 128
ITEMS = 4
BLOCK = LANES * ITEMS
RADIX_BITS = 4
DIGITS = 16
assert 1 << RADIX_BITS == DIGITS
# A Hillis-Steele scan over the lanes of a workgroup takes `1 << s` for s in range(LANE_STEPS).
LANE_STEPS = 7
assert 1 << LANE_STEPS == LANES

ELEMENT = vd.specialization("VERNON_LIB_ELEMENT", vd.type)


@vd.kernel(workgroup_size=(LANES, 1, 1))
def block_scan(
    values: vd.TensorView[ELEMENT, (vd.dyn,), vd.read],
    output: vd.TensorView[ELEMENT, (vd.dyn,), vd.write],
    sums: vd.TensorView[ELEMENT, (vd.dyn,), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    lid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    """Each block's exclusive scan into `output`, and its total into `sums`."""
    shared = vd.workgroup_storage(ELEMENT, shape=(LANES,))
    lane = lid[0]
    first = gid[0] * ITEMS
    exclusive = vd.tensor.zeros(ELEMENT, (ITEMS,))
    running = ELEMENT(0)
    for j in vd.static(range(ITEMS)):
        exclusive = exclusive.at[j].set(running)
        if first + j < count:
            running = running + values[first + j]
    shared[lane] = running
    vd.workgroup_barrier()
    for s in vd.static(range(LANE_STEPS)):
        step = vd.u32(1 << s)
        earlier = ELEMENT(0)
        if lane >= step:
            earlier = shared[lane - step]
        vd.workgroup_barrier()
        shared[lane] = shared[lane] + earlier
        vd.workgroup_barrier()
    offset = shared[lane] - running
    for j in vd.static(range(ITEMS)):
        if first + j < count:
            output[first + j] = offset + exclusive[j]
    if lane == 0:
        sums[group[0]] = shared[LANES - 1]


@vd.kernel(workgroup_size=(LANES, 1, 1))
def add_block_offsets(
    output: vd.TensorView[ELEMENT, (vd.dyn,), vd.read_write],
    offsets: vd.TensorView[ELEMENT, (vd.dyn,), vd.read],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    group: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    first = gid[0] * ITEMS
    offset = offsets[group[0]]
    for j in vd.static(range(ITEMS)):
        if first + j < count:
            output[first + j] = output[first + j] + offset


@vd.kernel(workgroup_size=(LANES, 1, 1))
def compact_indices(
    flags: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    positions: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    first = gid[0] * ITEMS
    for j in vd.static(range(ITEMS)):
        i = first + j
        if i < count:
            if flags[i] != 0:
                vd.scatter(output, positions[i], i)


@vd.func
def _digit(key: vd.u32, shift: vd.u32) -> vd.u32:
    return (key >> shift) & (DIGITS - 1)


@vd.kernel(workgroup_size=(LANES, 1, 1))
def digit_counts(
    keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    counts: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    shift: vd.u32,
    count: vd.u32,
    blocks: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    lid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    """How many of each block's keys have each digit, digit-major: `counts[digit * blocks + block]`, so that the
    exclusive scan of `counts` is each block's first destination for each digit."""
    shared = vd.workgroup_storage(vd.u32, shape=(DIGITS,))
    lane = lid[0]
    if lane < DIGITS:
        shared[lane] = vd.u32(0)
    vd.workgroup_barrier()
    first = gid[0] * ITEMS
    for j in vd.static(range(ITEMS)):
        digit = vd.u32(DIGITS - 1)
        if first + j < count:
            digit = _digit(keys[first + j], shift)
        vd.atomic_add(shared, digit, vd.u32(1))
    vd.workgroup_barrier()
    if lane < DIGITS:
        vd.scatter(counts, lane * blocks + group[0], shared[lane])


@vd.kernel(workgroup_size=(LANES, 1, 1))
def digit_scatter(
    keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    values: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    sorted_keys: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    sorted_values: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    offsets: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    shift: vd.u32,
    count: vd.u32,
    capacity: vd.u32,
    blocks: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    lid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    """Each key to its stable place by its digit: its block's first destination for the digit, then the earlier lanes'
    keys with the digit, then the lane's own earlier keys with it. Positions from `count` to `capacity` sort as the
    largest key, so they stay behind every key, in place."""
    shared = vd.workgroup_storage(vd.u32, shape=(DIGITS * LANES,))
    lane = lid[0]
    first = gid[0] * ITEMS
    digits = vd.tensor.zeros(vd.u32, (ITEMS,))
    ranks = vd.tensor.zeros(vd.u32, (ITEMS,))
    histogram = vd.tensor.zeros(vd.u32, (DIGITS,))
    for j in vd.static(range(ITEMS)):
        digit = vd.u32(DIGITS - 1)
        if first + j < count:
            digit = _digit(keys[first + j], shift)
        digits = digits.at[j].set(digit)
        ranks = ranks.at[j].set(histogram[digit])
        histogram = histogram.at[digit].set(histogram[digit] + 1)
    for d in vd.static(range(DIGITS)):
        shared[d * LANES + lane] = histogram[d]
    vd.workgroup_barrier()
    for s in vd.static(range(LANE_STEPS)):
        step = vd.u32(1 << s)
        earlier = vd.tensor.zeros(vd.u32, (DIGITS,))
        if lane >= step:
            for d in vd.static(range(DIGITS)):
                earlier = earlier.at[d].set(shared[d * LANES + lane - step])
        vd.workgroup_barrier()
        for d in vd.static(range(DIGITS)):
            shared[d * LANES + lane] = shared[d * LANES + lane] + earlier[d]
        vd.workgroup_barrier()
    for j in vd.static(range(ITEMS)):
        i = first + j
        if i < capacity:
            digit = digits[j]
            lanes_before = shared[digit * LANES + lane] - histogram[digit]
            destination = offsets[digit * blocks + group[0]] + lanes_before + ranks[j]
            key = vd.u32(0xFFFFFFFF)
            value = i
            if i < count:
                key = keys[i]
                value = values[i]
            vd.scatter(sorted_keys, destination, key)
            vd.scatter(sorted_values, destination, value)


@vd.kernel(workgroup_size=(LANES, 1, 1))
def segment_sum(
    keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    values: vd.TensorView[ELEMENT, (vd.dyn,), vd.read],
    sums: vd.TensorView[ELEMENT, (vd.dyn,), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    """The first element of each run of equal keys sums its run in order into `sums[key]`."""
    i = gid[0]
    if i < count:
        key = keys[i]
        head = True
        if i > 0:
            head = keys[i - 1] != key
        if head:
            total = values[i]
            j = i + 1
            while j < count and keys[j] == key:
                total = total + values[j]
                j = j + 1
            vd.scatter(sums, key, total)


@vd.kernel(workgroup_size=(LANES, 1, 1))
def count_collisions(
    indices: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    marks: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
    collisions: vd.TensorView[vd.u32, (1,), vd.read_write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    if i < count:
        if vd.atomic_add(marks, indices[i], vd.u32(1)) != 0:
            vd.atomic_add(collisions, 0, vd.u32(1))


@vd.kernel(workgroup_size=(1, 1, 1))
def workgroup_counts(
    count: vd.TensorView[vd.u32, (1,), vd.read],
    groups: vd.TensorView[vd.u32, (3,), vd.write],
    per_group: vd.u32,
    limit: vd.u32,
) -> None:
    """`groups` = (ceil(count / per_group), 1, 1), at most `limit` workgroups."""
    whole = count[0] // per_group
    if count[0] % per_group != 0:
        whole = whole + vd.u32(1)
    if whole > limit:
        whole = limit
    groups[0] = whole
    groups[1] = vd.u32(1)
    groups[2] = vd.u32(1)
