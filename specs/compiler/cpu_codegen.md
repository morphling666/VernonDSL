# CPU and CUDA kernel code generation

How a compute kernel's body becomes fast native code on the CPU and CUDA. The
CPU workers that run it are [`../runtime/cpu_execution.md`](../runtime/cpu_execution.md).
The SIMT-to-SIMD pass that replaces the lane loop below, multi-version AOT
objects and per-kernel fast math are
[`../../proposals/performance.md`](../../proposals/performance.md) section 4.

## 1. Chunk entries

The ABI wrapper (`VernonCpuAbiWrapper.cpp`) gives a CPU kernel two entries and
leaves vectorization to LLVM:

- **Chunk entry.** `<wrapper>_chunk(const VernonCpuChunk *)`
  (`VernonCommon.h`) runs every lane of workgroups
  `[group_begin, group_end)`. The wrapper emits it for kernels without
  barriers, workgroup helpers, results or texture callbacks; the others
  keep the range entry only. In AOT objects it is weak and in its own
  COMDAT like the range entry, since identical helper Programs in several
  objects of one application must fold.
- **Lane loop.** Both entries call one outlined loop that copies the
  argument record once, walks each workgroup row with a linear induction
  variable and publishes range progress once on exit. Its buffer pointers
  are `noalias` parameters (section 3); the loop is never inlined into its
  caller, where those parameters would become per-iteration scopes the
  vectorizer cannot use.
- **Unit strides.** A TensorView's strides are runtime values, so the loop
  reads and writes views with gathers and scatters. A second copy of the
  loop stores 1 into every innermost stride after copying the record, and a
  launch whose innermost strides are all 1 runs that copy, whose accesses
  are consecutive vector loads and stores. Both copies compute the same
  addresses, so results do not change.
- **Unit strides on CUDA.** `VernonToGPU` emits a kernel's body twice under
  a uniform branch on whether every innermost stride is 1, and the first
  copy reads those strides as the constant 1, so its addresses need no
  64-bit multiply. Kernels with barriers, workgroup storage or workgroup
  reductions keep one body: their lowering assumes the body is the
  function's, and a second copy would reserve workgroup storage twice.

## 2. Targets

JIT compilation targets the host CPU, its name and features, for both the
TargetMachine that emits the object and the JIT (`processor == "native"` in
`compiler_cpu.cpp`), and the stage cache keys such a stage by the host CPU.
An AOT object keeps the baseline of its triple.

## 3. Aliasing

The language contract rejects a call whose written TensorView overlaps
another argument, and every CPU dispatch path checks it: the compute
invocation planner, the Program boundary binder, provider storage bindings
and the linked-schedule stub, which compares the arguments' byte spans,
O(arguments²) over a handful. A kernel therefore compiles to one executable
whose single-leaf TensorView pointers are `noalias`. Two executables, one per
aliasing class, were rejected: no legal call reaches the aliasing one. numba
cannot assume this without proof, so `noalias` is where VernonDSL vectorizes
and reorders memory beyond it.

## 4. `min`, `max` and `clamp`

`min`, `max` and `clamp` are a compare and a select
([`../language/contract.md`](../language/contract.md)): `min(a, b)` is
`a < b ? a : b`, so a NaN or an equal operand selects `b`, as compiled host
code and numba compute it, and x86 implements it as one `minsd`/`maxsd`. The
IEEE `minimum`/`maximum` they lowered to before expand to NaN and signed-zero
fixups around each one; that was the whole of `nearest_segment`'s 1.24x
single-thread gap.
