"""Device library: data-parallel building blocks as Modules over device storage, each built for a static capacity
and deterministic on every backend. Composing Programs call them from `forward` like any child Module. The small-matrix
helpers are device functions that kernels call."""

from __future__ import annotations

from typing import Any

import vernon_dsl as vd

from ._kernels import (
    BLOCK,
    DIGITS,
    ELEMENT,
    RADIX_BITS,
    SERIAL_BITS,
    add_block_offsets,
    block_scan,
    block_sort,
    compact_indices,
    count_collisions,
    digit_counts,
    digit_scatter,
    segment_sum,
    serial_sort,
    workgroup_counts,
)
from ._kernels import LANES as _LANES
from ._matrix import JACOBI_SWEEPS, polar3, project_psd3, svd3, symmetric_eigen3

__all__ = [
    "BLOCK",
    "JACOBI_SWEEPS",
    "Compact",
    "CountedRadixSort",
    "Distinct",
    "ExclusiveScan",
    "RadixSort",
    "SegmentSum",
    "WorkgroupCounts",
    "polar3",
    "project_psd3",
    "svd3",
    "symmetric_eigen3",
]


def _blocks(count: int) -> int:
    return max(1, -(-count // BLOCK))


def _groups(count: int) -> int:
    return max(1, -(-count // _LANES))


class ExclusiveScan(vd.Module):
    """`output[i]` = the sum of `values[0 .. i-1]` for the first `capacity` elements; returns a (1,) storage holding
    the sum of them all. Integer element types only, so the result does not depend on the summation order."""

    def __init__(self, capacity: int, dtype: Any = vd.u32) -> None:
        super().__init__()
        if dtype not in (vd.u32, vd.i32):
            raise TypeError("ExclusiveScan takes u32 or i32 elements")
        self.capacity = capacity
        self.dtype = dtype
        self.blocks = _blocks(capacity)
        if self.blocks > 1:
            self.inner = ExclusiveScan(self.blocks, dtype)

    def forward(self, values, output):
        sums = vd.storage.zeros(dtype=self.dtype, shape=(self.blocks,))
        block_scan(values, output, sums, self.capacity, grid=(self.blocks, 1, 1), specializations={ELEMENT: self.dtype})
        if self.blocks == 1:
            return sums
        offsets = vd.storage.zeros(dtype=self.dtype, shape=(self.blocks,))
        total = self.inner(sums, offsets)
        add_block_offsets(
            output, offsets, self.capacity, grid=(self.blocks, 1, 1), specializations={ELEMENT: self.dtype}
        )
        return total


class Compact(vd.Module):
    """The indices `i < capacity` with `flags[i] != 0`, ascending, into the front of `output`; returns a (1,) storage
    holding how many."""

    def __init__(self, capacity: int) -> None:
        super().__init__()
        self.capacity = capacity
        self.blocks = _blocks(capacity)
        self.scan = ExclusiveScan(capacity)

    def forward(self, flags, output):
        positions = vd.storage.zeros(dtype=vd.u32, shape=(self.capacity,))
        count = self.scan(flags, positions)
        compact_indices(flags, positions, output, self.capacity, grid=(self.blocks, 1, 1))
        return count


class _RadixPasses(vd.Module):
    """The passes of `RadixSort` and `CountedRadixSort`, whose `count` is a host u32 or a device (1,) storage."""

    def __init__(self, capacity: int, key_bits: int, counted: bool, serial: bool) -> None:
        super().__init__()
        if not 0 < key_bits <= 32:
            raise ValueError(f"{'CountedRadixSort' if counted else 'RadixSort'} takes 1 to 32 key bits")
        self.capacity = capacity
        self.key_bits = key_bits
        self.counted = counted
        self.counted_flag = int(counted)
        self.serial = serial
        self.blocks = _blocks(capacity)
        if serial:
            self.passes = -(-key_bits // SERIAL_BITS)
            return
        self.passes = -(-key_bits // RADIX_BITS)
        self.masks = tuple((1 << min(RADIX_BITS, key_bits - p * RADIX_BITS)) - 1 for p in range(self.passes))
        self.one_block = not counted and capacity <= BLOCK
        if self.one_block:
            return
        # Pass p writes the caller's output when an odd number of passes remain, so the last pass lands there.
        self.into_output = tuple((self.passes - p) % 2 == 1 for p in range(self.passes))
        self.scan = ExclusiveScan(DIGITS * self.blocks)
        if counted:
            self.groups = WorkgroupCounts(BLOCK, capacity)

    def forward(self, keys, values, sorted_keys, sorted_values, count) -> None:
        if self.serial:
            spare_keys = vd.storage.zeros(dtype=vd.u32, shape=(self.capacity,))
            spare_values = vd.storage.zeros(dtype=vd.u32, shape=(self.capacity,))
            if self.counted:
                live = count
                host_count = 0
            else:
                live = vd.storage.zeros(dtype=vd.u32, shape=(1,))
                host_count = count
            serial_sort(
                keys,
                values,
                sorted_keys,
                sorted_values,
                spare_keys,
                spare_values,
                live,
                host_count,
                self.capacity,
                self.counted_flag,
                self.key_bits,
                self.passes,
                grid=(1, 1, 1),
            )
            return
        if self.one_block:
            block_sort(
                keys,
                values,
                sorted_keys,
                sorted_values,
                count,
                self.capacity,
                self.key_bits,
                self.passes,
                grid=(1, 1, 1),
            )
            return
        spare_keys = vd.storage.zeros(dtype=vd.u32, shape=(self.capacity,))
        spare_values = vd.storage.zeros(dtype=vd.u32, shape=(self.capacity,))
        counts = vd.storage.zeros(dtype=vd.u32, shape=(DIGITS * self.blocks,))
        offsets = vd.storage.zeros(dtype=vd.u32, shape=(DIGITS * self.blocks,))
        # A host-counted pass binds an unread stand-in for the device count.
        if self.counted:
            live = count
            launch = self.groups(count)
            host_count, extent, later_count = 0, 0, 0
        else:
            live = vd.storage.zeros(dtype=vd.u32, shape=(1,))
            launch = (self.blocks, 1, 1)
            host_count, extent, later_count = count, self.capacity, self.capacity
        counted = self.counted_flag
        source_keys = keys
        source_values = values
        for p in range(self.passes):
            target_keys = sorted_keys if self.into_output[p] else spare_keys
            target_values = sorted_values if self.into_output[p] else spare_values
            shift = p * RADIX_BITS
            mask = self.masks[p]
            digit_counts(
                source_keys,
                counts,
                live,
                shift,
                mask,
                host_count,
                extent,
                self.capacity,
                counted,
                grid=launch,
            )
            self.scan(counts, offsets)
            digit_scatter(
                source_keys,
                source_values,
                target_keys,
                target_values,
                offsets,
                live,
                shift,
                mask,
                host_count,
                extent,
                self.capacity,
                counted,
                grid=launch,
            )
            source_keys = target_keys
            source_values = target_values
            host_count = later_count


class RadixSort(vd.Module):
    """A stable sort of the first `count` (key, value) pairs by the low `key_bits` bits of the u32 key, into
    `sorted_keys` and `sorted_values`. Positions from `count` to `capacity` receive key 0xFFFFFFFF and their own index
    as value; positions past `capacity` are untouched. A `serial` sort runs every pass in one invocation: for the CPU,
    which runs a workgroup's lanes one after another, resuming each at every barrier of the parallel passes."""

    def __init__(self, capacity: int, key_bits: int = 32, *, serial: bool = False) -> None:
        super().__init__()
        self.sort = _RadixPasses(capacity, key_bits, False, serial)
        self.passes = self.sort.passes

    def forward(
        self,
        keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
        values: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
        sorted_keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
        sorted_values: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
        count: vd.u32,
    ) -> None:
        self.sort(keys, values, sorted_keys, sorted_values, count)


class CountedRadixSort(vd.Module):
    """`RadixSort` of the first `count[0]` pairs, a device-written count taken as `capacity` past it: it counts and
    scatters over the blocks holding them alone, so those launches' cost follows the count, and writes no padding,
    leaving every position past the count untouched; `serial` as for `RadixSort`."""

    def __init__(self, capacity: int, key_bits: int = 32, *, serial: bool = False) -> None:
        super().__init__()
        self.sort = _RadixPasses(capacity, key_bits, True, serial)
        self.passes = self.sort.passes

    def forward(
        self,
        keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
        values: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
        sorted_keys: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
        sorted_values: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
        count: vd.TensorView[vd.u32, (1,), vd.read],
    ) -> None:
        self.sort(keys, values, sorted_keys, sorted_values, count)


class SegmentSum(vd.Module):
    """For keys sorted ascending, `sums[k]` = the sum of the `values` whose key is k, added in index order; keys
    absent from the first `count` elements leave their sum untouched."""

    def __init__(self, capacity: int, dtype: Any) -> None:
        super().__init__()
        self.capacity = capacity
        self.dtype = dtype
        self.groups = _groups(capacity)

    def forward(self, keys, values, sums, count: vd.u32) -> None:
        segment_sum(keys, values, sums, count, grid=(self.groups, 1, 1), specializations={ELEMENT: self.dtype})


class Distinct(vd.Module):
    """How many of the first `count` indices repeat an earlier one, for checking the indices a `vd.scatter` is given;
    every index must be below `extent`. Returns a (1,) storage; 0 means the indices are distinct."""

    def __init__(self, capacity: int, extent: int) -> None:
        super().__init__()
        self.capacity = capacity
        self.extent = extent
        self.groups = _groups(capacity)

    def forward(self, indices, count: vd.u32):
        marks = vd.storage.zeros(dtype=vd.u32, shape=(self.extent,))
        collisions = vd.storage.zeros(dtype=vd.u32, shape=(1,))
        count_collisions(indices, marks, collisions, count, grid=(self.groups, 1, 1))
        return collisions


class WorkgroupCounts(vd.Module):
    """The workgroup counts that cover a device-written (1,) `count` with `per_group` elements per workgroup, as a
    (3,) storage that a later launch passes as `grid=`; at most enough workgroups to cover `capacity` elements, so a
    count past what the caller's storages hold launches no workgroup outside them."""

    def __init__(self, per_group: int, capacity: int) -> None:
        super().__init__()
        if per_group <= 0 or capacity < 0:
            raise ValueError("WorkgroupCounts takes a positive per_group and a nonnegative capacity")
        self.per_group = per_group
        self.limit = -(-capacity // per_group)

    def forward(self, count):
        groups = vd.storage.zeros(dtype=vd.u32, shape=(3,))
        workgroup_counts(count, groups, self.per_group, self.limit, grid=(1, 1, 1))
        return groups
