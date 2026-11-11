# Device library

Status: implemented (`python/vernon_dsl/lib`, tests in `python/tests/test_device_library.py`).

`vernon_dsl.lib` holds data-parallel building blocks written in the DSL: ordinary kernels composed by ordinary
`vd.Module`s, with no compiler or runtime support of their own. A Program uses one as a child Module from `forward`,
so its launches fuse and cook like the caller's own; Python mode and cooked Programs run the same code.

| Module | Inputs | Result |
|---|---|---|
| `ExclusiveScan(capacity, dtype=u32)` | `values`, `output` | `output[i]` = sum of `values[:i]`; returns a (1,) total |
| `Compact(capacity)` | `flags` (u32), `output` | ascending indices with a nonzero flag; returns a (1,) count |
| `RadixSort(capacity, key_bits=32, *, serial=False)` | u32 `keys`, u32 `values`, outputs, `count` | stable sort by the key's low `key_bits` bits |
| `CountedRadixSort(capacity, key_bits=32, *, serial=False)` | as `RadixSort`, with a (1,) u32 device `count` | stable sort of the counted prefix, launched over its blocks |
| `SegmentSum(capacity, dtype)` | sorted u32 `keys`, `values`, `sums`, `count` | `sums[k]` = sum of the run of key k |
| `Distinct(capacity, extent)` | u32 `indices`, `count` | returns a (1,) count of repeated indices |
| `WorkgroupCounts(per_group, capacity)` | (1,) u32 `count` | returns (3,) u32 `(ceil(count / per_group), 1, 1)`, at most enough to cover `capacity` |

## Contracts

- **Static capacity.** Each Module is built for a capacity, which fixes its launch grids and transient storages; a
  run-time `count` argument, where taken, selects a prefix and is at most `capacity`; a device count past it counts
  as `capacity`. Every storage a caller passes holds at least `capacity` elements, and the elements past it are
  neither read nor written. A later launch over a device-written count, such as the count `Compact` returns, passes
  `WorkgroupCounts` of it as `grid=` ([`device_grids.md`](device_grids.md)).
  A transient that a configuration leaves unused, such as the spare buffers of a one-pass `RadixSort`, is dropped
  when the calling Module is captured, as is any `forward` allocation that no call, output or `like=` reaches.
- **Determinism.** Every result is bitwise reproducible on one backend and identical across backends for integer
  data. Scans take only u32 and i32, whose sums do not depend on order. `SegmentSum` adds each run in index order in
  one invocation, so float sums are reproducible too; its cost grows with the longest segment.
- **Sort padding.** `RadixSort` writes key `0xFFFFFFFF`, with the position as value, to every position from
  `count` to `capacity`, so a later pass may sort the whole capacity. Pads sort after every real key, including real
  `0xFFFFFFFF` keys, because the sort is stable and they come later. `CountedRadixSort` writes no pads: its digit
  counting and scattering launches cover only the blocks its device count fills, so their cost follows the count,
  and every position past the count is untouched; the scan of the digit counts spans the capacity's blocks. The
  digit counts span the count's blocks alone, so the scan's prefix over them is exact whatever an earlier, longer
  count left past it.
- **Scatter.** The destinations of `Compact`, `RadixSort` and `SegmentSum` come from scans or sorted runs, so they
  are distinct by construction and use `vd.scatter`. `Distinct` checks a caller's own scatter indices.

## Algorithms

Every launch but those of `serial_sort` and `WorkgroupCounts`, which run one invocation, has 64 lanes. The scans, `Compact` and `RadixSort` share one block shape, 16 consecutive elements per
lane, so a block is 1024 elements, held in registers and lane order; `SegmentSum` and `Distinct` take one element per
lane. The CPU runs each lane of a workgroup with barriers as a coroutine that resumes at every barrier, so a launch
costs about its lanes times its barriers: few lanes with many elements each keep that cost per element low, and 64
lanes still fill a GPU's SIMD width.

- **Lane scans.** A scan over a workgroup's 64 lanes scans 4 runs of 16 lanes serially in workgroup storage, then
  adds each lane the totals of the runs before its own: two barriers, against 6 steps of two barriers each for a
  Hillis-Steele scan. On a GPU
  the serial runs are 16 adds.
- **Scan.** One launch scans each block: serial in the lane, then a lane scan of the 64 lane totals, and the block
  total is written by the last lane. If there is more than one block, the block
  totals are scanned by a nested `ExclusiveScan`, and a second launch adds each block's offset. Recursion gives
  ceil(log1024 n) levels with no single-workgroup limit. Decoupled look-back would take one pass, but it needs
  forward-progress guarantees that not every target gives.
- **One-block sort.** A `RadixSort` whose capacity fits one block runs every pass in one launch of one workgroup,
  which keeps the keys and their source positions in workgroup storage (12.25 KiB, under OpenGL ES's 16 KiB). Each
  pass ranks a lane's keys per digit as below, scans the block's digit-major counters, a run of 16 per lane, and
  writes each key to its place; a lane holds its keys in registers while the pass places them, so the pass needs
  no second buffer. Four barriers a pass, against three launches for the general sort.
- **Radix sort.** LSD, 4-bit digits, ceil(key_bits / 4) passes, ping-ponging between a transient and the output so
  that the last pass lands in the output; the last pass's digit takes only the key bits left, so bits past
  `key_bits` never order keys. Each pass counts each block's digits with workgroup atomics into
  `counts[digit * blocks + block]`, then scans `counts`, which gives each (digit, block) its first destination.
  It then scatters each key to that offset, plus the keys of the digit in earlier lanes (a lane scan of each of the
  16 digits' lane counts, a lane per run of each digit), plus the lane's own earlier keys of the digit. Integer
  atomics into a histogram are order-independent, so the pass is deterministic.
- **Serial sort.** With `serial`, a sort is one launch of a single invocation (`serial_sort`), for a Program cooked
  for the CPU: LSD with 8-bit digits, ceil(key_bits / 8) passes, each counting the digits into 256 counters in
  workgroup storage, scanning them and placing every key in order, ping-ponging so the last pass lands in the output.
  It has none of the barriers and per-pass launches that dominate the parallel sort on the CPU, and since both order
  keys by their low `key_bits` bits alone and stably, it gives the parallel sort's order, padding and counted prefix
  bit for bit. On a GPU it leaves all but one lane idle.
- **Distinct.** Each index increments a mark with `atomic_add`; an index whose mark was already set counts one
  collision.
