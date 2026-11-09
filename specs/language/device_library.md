# Device library

Status: implemented (`python/vernon_dsl/lib`, tests in `python/tests/test_device_library.py`).

`vernon_dsl.lib` holds data-parallel building blocks written in the DSL: ordinary kernels composed by ordinary
`vd.Module`s, with no compiler or runtime support of their own. A Program uses one as a child Module from `forward`,
so its launches fuse and cook like the caller's own; Python mode and cooked Programs run the same code.

| Module | Inputs | Result |
|---|---|---|
| `ExclusiveScan(capacity, dtype=u32)` | `values`, `output` | `output[i]` = sum of `values[:i]`; returns a (1,) total |
| `Compact(capacity)` | `flags` (u32), `output` | ascending indices with a nonzero flag; returns a (1,) count |
| `RadixSort(capacity, key_bits=32)` | u32 `keys`, u32 `values`, outputs, `count` | stable sort by key |
| `SegmentSum(capacity, dtype)` | sorted u32 `keys`, `values`, `sums`, `count` | `sums[k]` = sum of the run of key k |
| `Distinct(capacity, extent)` | u32 `indices`, `count` | returns a (1,) count of repeated indices |
| `WorkgroupCounts(per_group, capacity)` | (1,) u32 `count` | returns (3,) u32 `(ceil(count / per_group), 1, 1)`, at most enough to cover `capacity` |

## Contracts

- **Static capacity.** Each Module is built for a capacity, which fixes its launch grids and transient storages; a
  run-time `count` argument, where taken, selects a prefix and is at most `capacity`. Every storage a caller passes
  holds at least `capacity` elements, and the elements past it are neither read nor written. A later launch over a device-written count, such as the
  count `Compact` returns, passes `WorkgroupCounts` of it as `grid=` ([`device_grids.md`](device_grids.md)).
  A transient that a configuration leaves unused, such as the spare buffers of a one-pass `RadixSort`, is dropped
  when the calling Module is captured, as is any `forward` allocation that no call, output or `like=` reaches.
- **Determinism.** Every result is bitwise reproducible on one backend and identical across backends for integer
  data. Scans take only u32 and i32, whose sums do not depend on order. `SegmentSum` adds each run in index order in
  one invocation, so float sums are reproducible too; its cost grows with the longest segment.
- **Sort padding.** `RadixSort` writes key `0xFFFFFFFF`, with the position as value, to every position from
  `count` to `capacity`, so a later pass may sort the whole capacity. Pads sort after every real key, including real
  `0xFFFFFFFF` keys, because the sort is stable and they come later.
- **Scatter.** The destinations of `Compact`, `RadixSort` and `SegmentSum` come from scans or sorted runs, so they
  are distinct by construction and use `vd.scatter`. `Distinct` checks a caller's own scatter indices.

## Algorithms

Every launch has 128 lanes, the workgroup size every target guarantees. The scans, `Compact` and `RadixSort` share
one block shape, 4 consecutive elements per lane, so a block is 512 elements, held in registers and lane order;
`SegmentSum` and `Distinct` take one element per lane.

- **Scan.** One launch scans each block: serial in the lane, then a Hillis-Steele scan of the 128 lane totals in
  workgroup storage (7 steps), and the block total is written by lane 0. If there is more than one block, the block
  totals are scanned by a nested `ExclusiveScan`, and a second launch adds each block's offset. Recursion gives
  ceil(log512 n) levels with no single-workgroup limit. Decoupled look-back would take one pass, but it needs
  forward-progress guarantees that not every target gives.
- **Radix sort.** LSD, 4-bit digits, ceil(key_bits / 4) passes, ping-ponging between a transient and the output so
  that the last pass lands in the output. Each pass counts each block's digits with workgroup atomics into
  `counts[digit * blocks + block]`, then scans `counts`, which gives each (digit, block) its first destination.
  It then scatters each key to that offset, plus the keys of the digit in earlier lanes (a 16-wide Hillis-Steele
  over the lanes), plus the lane's own earlier keys of the digit. Integer atomics into a histogram are
  order-independent, so the pass is deterministic.
- **Distinct.** Each index increments a mark with `atomic_add`; an index whose mark was already set counts one
  collision.
