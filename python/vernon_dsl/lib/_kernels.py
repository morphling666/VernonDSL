"""Kernels of the device library. The scans, compaction and radix sort take blocks of `BLOCK` consecutive elements,
`ITEMS` per lane, so each lane owns the elements `ITEMS * gid .. ITEMS * gid + ITEMS - 1` and a block's elements are
its lanes' in lane order. `serial_sort` and `workgroup_counts` run in one invocation; the other kernels take one
element per lane."""

from __future__ import annotations

from typing import Annotated

import vernon_dsl as vd

# On the CPU each lane of a workgroup with barriers resumes at every barrier, so blocks take few lanes with many
# elements each.
LANES = 64
ITEMS = 16
BLOCK = LANES * ITEMS
RADIX_BITS = 4
DIGITS = 16
assert 1 << RADIX_BITS == DIGITS
SERIAL_BITS = 8
SERIAL_DIGITS = 1 << SERIAL_BITS
# A scan over the lanes of a workgroup scans SEGMENTS runs of SEGMENT lanes serially, then adds each run the totals of
# the runs before it, so it takes two barriers; on the CPU, where every barrier resumes every lane, that is the cost.
SEGMENT = 16
SEGMENTS = LANES // SEGMENT
assert SEGMENT * SEGMENTS == LANES
assert DIGITS * SEGMENTS == LANES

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
    totals = vd.workgroup_storage(ELEMENT, shape=(SEGMENTS,))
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
    if lane < SEGMENTS:
        total = ELEMENT(0)
        for k in vd.static(range(SEGMENT)):
            total = total + shared[lane * SEGMENT + k]
            shared[lane * SEGMENT + k] = total
        totals[lane] = total
    vd.workgroup_barrier()
    inclusive = shared[lane]
    for s in vd.static(range(SEGMENTS - 1)):
        if s < lane // SEGMENT:
            inclusive = inclusive + totals[s]
    offset = inclusive - running
    for j in vd.static(range(ITEMS)):
        if first + j < count:
            output[first + j] = offset + exclusive[j]
    if lane == LANES - 1:
        sums[group[0]] = inclusive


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
def _digit(key: vd.u32, shift: vd.u32, mask: vd.u32) -> vd.u32:
    return (key >> shift) & mask


@vd.func
def _pass_mask(key_bits: vd.u32, shift: vd.u32, bits: vd.u32) -> vd.u32:
    """The digit mask of the pass at `shift` of a sort by the low `key_bits` bits, `bits` a pass: the last pass takes
    only the bits left."""
    remaining = key_bits - shift
    if remaining > bits:
        remaining = bits
    return (vd.u32(1) << remaining) - 1


@vd.func
def _sort_extent(
    count: vd.u32, extent: vd.u32, capacity: vd.u32, counted: vd.u32, live: vd.TensorView[vd.u32, (1,), vd.read]
):
    """The pass's keys, `live[0]` up to `capacity` when `counted`, else `count`; and the blocks holding them or the
    positions to `extent`, which the digit-major counts span."""
    keys = count
    if counted != 0:
        keys = vd.min(live[0], capacity)
    blocks = (vd.max(keys, extent) + BLOCK - 1) // BLOCK
    return keys, blocks


@vd.kernel(workgroup_size=(LANES, 1, 1))
def digit_counts(
    keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    counts: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    live: vd.TensorView[vd.u32, (1,), vd.read],
    groups: vd.TensorView[vd.u32, (3,), vd.read],
    shift: vd.u32,
    mask: vd.u32,
    count: vd.u32,
    extent: vd.u32,
    capacity: vd.u32,
    counted: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    lid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    """How many of each block's keys have each digit, digit-major: `counts[digit * blocks + block]`, so that the
    exclusive scan of `counts` is each block's first destination for each digit. `groups` is the grid of a counted
    sort."""
    shared = vd.workgroup_storage(vd.u32, shape=(DIGITS,))
    lane = lid[0]
    real, blocks = _sort_extent(count, extent, capacity, counted, live)
    if lane < DIGITS:
        shared[lane] = vd.u32(0)
    vd.workgroup_barrier()
    first = gid[0] * ITEMS
    for j in vd.static(range(ITEMS)):
        digit = mask
        if first + j < real:
            digit = _digit(keys[first + j], shift, mask)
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
    live: vd.TensorView[vd.u32, (1,), vd.read],
    groups: vd.TensorView[vd.u32, (3,), vd.read],
    shift: vd.u32,
    mask: vd.u32,
    count: vd.u32,
    extent: vd.u32,
    capacity: vd.u32,
    counted: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    lid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    """Each key to its stable place by its digit: its block's first destination for the digit, then the earlier lanes'
    keys with the digit, then the lane's own earlier keys with it. Positions from the keys to `extent` sort as the
    largest key, so they stay behind every key, in place; positions past both are untouched."""
    shared = vd.workgroup_storage(vd.u32, shape=(DIGITS * LANES,))
    totals = vd.workgroup_storage(vd.u32, shape=(DIGITS * SEGMENTS,))
    lane = lid[0]
    real, blocks = _sort_extent(count, extent, capacity, counted, live)
    first = gid[0] * ITEMS
    digits = vd.tensor.zeros(vd.u32, (ITEMS,))
    ranks = vd.tensor.zeros(vd.u32, (ITEMS,))
    histogram = vd.tensor.zeros(vd.u32, (DIGITS,))
    for j in vd.static(range(ITEMS)):
        digit = mask
        if first + j < real:
            digit = _digit(keys[first + j], shift, mask)
        digits = digits.at[j].set(digit)
        ranks = ranks.at[j].set(histogram[digit])
        histogram = histogram.at[digit].set(histogram[digit] + 1)
    for d in vd.static(range(DIGITS)):
        shared[d * LANES + lane] = histogram[d]
    vd.workgroup_barrier()
    # Lane `SEGMENTS * d + s` scans run s of digit d's row.
    run = lane // SEGMENTS * LANES + lane % SEGMENTS * SEGMENT
    total = vd.u32(0)
    for k in vd.static(range(SEGMENT)):
        total = total + shared[run + k]
        shared[run + k] = total
    totals[lane] = total
    vd.workgroup_barrier()
    segment = lane // SEGMENT
    for j in vd.static(range(ITEMS)):
        i = first + j
        if i < vd.max(real, extent):
            digit = digits[j]
            lanes_before = shared[digit * LANES + lane] - histogram[digit]
            for s in vd.static(range(SEGMENTS - 1)):
                if s < segment:
                    lanes_before = lanes_before + totals[digit * SEGMENTS + s]
            destination = offsets[digit * blocks + group[0]] + lanes_before + ranks[j]
            key = vd.u32(0xFFFFFFFF)
            value = i
            if i < real:
                key = keys[i]
                value = values[i]
            vd.scatter(sorted_keys, destination, key)
            vd.scatter(sorted_values, destination, value)


@vd.kernel(workgroup_size=(LANES, 1, 1))
def block_sort(
    keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    values: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    sorted_keys: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    sorted_values: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    count: vd.u32,
    extent: vd.u32,
    key_bits: vd.u32,
    passes: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    """Every pass of a sort of at most `BLOCK` positions in one workgroup, which holds the keys and their source
    positions in workgroup storage between passes; a lane holds its own while the pass places them, so the pass writes
    the storage it read. Positions from `count` to `extent` sort as the largest key with
    their own index as value. A lane ranks its keys per digit as `digit_scatter` does; the digit-major counters of the
    whole block are its destinations, each lane scanning the run of `DIGITS` counters it owns."""
    staged_keys = vd.workgroup_storage(vd.u32, shape=(BLOCK,))
    staged_order = vd.workgroup_storage(vd.u32, shape=(BLOCK,))
    counters = vd.workgroup_storage(vd.u32, shape=(DIGITS * LANES,))
    totals = vd.workgroup_storage(vd.u32, shape=(LANES,))
    # The global id proves the output stores lane-exclusive; the launch is one workgroup, so it is the lane too.
    lane = gid[0]
    first = lane * ITEMS
    for j in vd.static(range(ITEMS)):
        i = first + j
        key = vd.u32(0xFFFFFFFF)
        if i < count:
            key = keys[i]
        staged_keys[i] = key
        staged_order[i] = i
    vd.workgroup_barrier()
    for p in range(vd.i32(passes)):
        shift = vd.u32(p * RADIX_BITS)
        mask = _pass_mask(key_bits, shift, vd.u32(RADIX_BITS))
        held_keys = vd.tensor.zeros(vd.u32, (ITEMS,))
        held_order = vd.tensor.zeros(vd.u32, (ITEMS,))
        digits = vd.tensor.zeros(vd.u32, (ITEMS,))
        ranks = vd.tensor.zeros(vd.u32, (ITEMS,))
        histogram = vd.tensor.zeros(vd.u32, (DIGITS,))
        for j in vd.static(range(ITEMS)):
            held_keys = held_keys.at[j].set(staged_keys[first + j])
            held_order = held_order.at[j].set(staged_order[first + j])
            digit = _digit(held_keys[j], shift, mask)
            digits = digits.at[j].set(digit)
            ranks = ranks.at[j].set(histogram[digit])
            histogram = histogram.at[digit].set(histogram[digit] + 1)
        for d in vd.static(range(DIGITS)):
            counters[d * LANES + lane] = histogram[d]
        vd.workgroup_barrier()
        total = vd.u32(0)
        for k in vd.static(range(DIGITS)):
            here = counters[lane * DIGITS + k]
            counters[lane * DIGITS + k] = total
            total = total + here
        totals[lane] = total
        vd.workgroup_barrier()
        before = vd.u32(0)
        for s in vd.static(range(LANES - 1)):
            if s < lane:
                before = before + totals[s]
        for k in vd.static(range(DIGITS)):
            counters[lane * DIGITS + k] = counters[lane * DIGITS + k] + before
        vd.workgroup_barrier()
        for j in vd.static(range(ITEMS)):
            destination = counters[digits[j] * LANES + lane] + ranks[j]
            staged_keys[destination] = held_keys[j]
            staged_order[destination] = held_order[j]
        vd.workgroup_barrier()
    for j in vd.static(range(ITEMS)):
        i = first + j
        if i < extent:
            order = staged_order[i]
            value = order
            if order < count:
                value = values[order]
            sorted_keys[i] = staged_keys[i]
            sorted_values[i] = value


@vd.kernel(workgroup_size=(1, 1, 1))
def serial_sort(
    keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    values: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    sorted_keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
    sorted_values: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
    spare_keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
    spare_values: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
    live: vd.TensorView[vd.u32, (1,), vd.read],
    count: vd.u32,
    extent: vd.u32,
    counted: vd.u32,
    key_bits: vd.u32,
    passes: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    """Every pass of a sort in one invocation, `SERIAL_BITS` a pass: the first `live[0]` positions, at most `extent`,
    when `counted`; else the first `count`, and the positions from it to `extent` as the largest key with their own
    index as value. Each pass counts its digits, scans the counts and places the positions in order, reading what the
    pass before wrote; the passes alternate between the spare storages and the output, so the last lands in it."""
    counters = vd.workgroup_storage(vd.u32, shape=(SERIAL_DIGITS,))
    real = count
    total = extent
    if counted != 0:
        real = vd.min(live[0], extent)
        total = real
    for p in range(vd.i32(passes)):
        shift = vd.u32(p * SERIAL_BITS)
        mask = _pass_mask(key_bits, shift, vd.u32(SERIAL_BITS))
        into_output = (vd.i32(passes) - p) % 2 == 1
        for d in range(SERIAL_DIGITS):
            counters[d] = vd.u32(0)
        for i in range(vd.i32(total)):
            key = vd.u32(0xFFFFFFFF)
            if p == 0:
                if vd.u32(i) < real:
                    key = keys[i]
            elif into_output:
                key = spare_keys[i]
            else:
                key = sorted_keys[i]
            digit = _digit(key, shift, mask)
            counters[digit] = counters[digit] + 1
        start = vd.u32(0)
        for d in range(SERIAL_DIGITS):
            counted_here = counters[d]
            counters[d] = start
            start = start + counted_here
        for i in range(vd.i32(total)):
            key = vd.u32(0xFFFFFFFF)
            value = vd.u32(i)
            if p == 0:
                if vd.u32(i) < real:
                    key = keys[i]
                    value = values[i]
            elif into_output:
                key = spare_keys[i]
                value = spare_values[i]
            else:
                key = sorted_keys[i]
                value = sorted_values[i]
            digit = _digit(key, shift, mask)
            destination = counters[digit]
            counters[digit] = destination + 1
            if into_output:
                vd.scatter(sorted_keys, destination, key)
                vd.scatter(sorted_values, destination, value)
            else:
                vd.scatter(spare_keys, destination, key)
                vd.scatter(spare_values, destination, value)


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
