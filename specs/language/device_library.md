# Device library

Status: implemented (`python/vernon_dsl/lib`, tests in `python/tests/test_device_library.py`).

`vernon_dsl.lib` holds data-parallel building blocks written in the DSL: ordinary kernels composed by ordinary
`vd.Module`s, with no compiler or runtime support of their own, and device functions on small matrices (below). A Program uses one as a child Module from `forward`,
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

## Small matrices

`vernon_dsl.lib` also holds device functions over 3x3 Tensor Values, which kernels import by name
(`from vernon_dsl.lib import svd3`) and call. They are generic helpers: the element type of the argument, `f32` or
`f64`, is the element type of every result, so a kernel specialized on a type-valued `REAL` uses them unchanged. Their
loops are static, so every index is a constant and the values stay in registers.

| Function | Result |
|---|---|
| `symmetric_eigen3(a)` | `(values, vectors)`: the eigenvalues ascending, the eigenvectors as the columns of a rotation (`det = +1`); reads `a`'s upper triangle |
| `project_psd3(a)` | `V diag(max(lambda, 0)) V^T` for symmetric `a`, the nearest PSD matrix in the Frobenius norm; `a` itself when its smallest eigenvalue is not negative |
| `svd3(a)` | `(u, sigma, v)` with `a = u diag(sigma) v^T`, `u` and `v` rotations, `sigma1 >= sigma2 >= abs(sigma3)`, and `sigma3 < 0` exactly when `det(a) < 0` |
| `polar3(a)` | `(r, s)` with `a = r s`, `r = u v^T` a rotation and `s = v diag(sigma) v^T` symmetric, indefinite when `a` inverts |

- **Eigensolve.** Cyclic Jacobi over the pairs (0, 1), (0, 2), (1, 2), `JACOBI_SWEEPS` (5) sweeps. A rotation
  is Numerical Recipes': `theta = (a_qq - a_pp) / (2 a_pq)`, `t = sign(theta) / (|theta| + sqrt(theta^2 + 1))`,
  or `t = a_pq / (a_qq - a_pp)` when `a_pq` is below `1e-8` of that difference, where theta would overflow. A pair
  with `a_pq == 0` is skipped. A sorting network of three compare-swaps orders the eigenpairs; each swap negates one
  of the two columns, so the eigenvectors stay a rotation.
- **SVD.** The rotation-variant SVD of Irving, Teran and Fedkiw (2004): `v` holds the eigenvectors of `a^T a`
  descending, its third column negated so `det v = +1`; with `b = a v`, `u1 = b1 / |b1|`, `u2` is `b2`
  orthogonalized against `u1` (twice, so a `b2` of rounding noise still gives an orthogonal `u2`), `u3 = u1 x u2`,
  and `sigma_i = u_i . b_i`. A `b1` or orthogonalized `b2` with no length left takes any unit vector orthogonal to
  the earlier columns, so rank-deficient and zero inputs still return rotations. Before `u`, two sweeps of one-sided
  Jacobi (`POLISH_SWEEPS`) orthogonalize `b`'s columns, rotating `v` with them, and a compare-swap network orders
  them by length.
- **Scaling.** `svd3` divides `a` by its largest entry's magnitude and multiplies `sigma` back, so `a^T a` neither
  overflows nor underflows for inputs far from 1.
- **Accuracy.** Reconstruction, orthonormality and `abs(sigma)` against LAPACK hold to about `2e-5` of `|a|` in
  `f32` and `1e-12` in `f64`, including rank-deficient, repeated, inverted and badly scaled inputs.
- **Derivatives.** Out of scope: no derivative through these functions is defined or tested, and at repeated
  eigenvalues or singular values the decompositions have none. Energies built on them supply analytic gradients and
  Hessians.
