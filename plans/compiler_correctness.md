# Compiler Correctness Plan

Status: active. Complements
[`cross_backend_language_testing.md`](cross_backend_language_testing.md), which
defines *what* must be covered (contract IDs × backends). This plan defines *how a result is
judged correct* and how bugs outside the hand-written cases are found.

## Problem

Bugs found while writing the Vernon physics, rendering and editor kernels fell into these classes:

| Observed bug | Class | Why existing tests missed it |
| --- | --- | --- |
| A `vertex()` that declares a texture it never samples failed to cook (implicit binding conflict) | Irrelevant-context sensitivity | Cases declare only what they use |
| Guarded `for`/`if` assigning an outer variable after an early return lowered wrongly | Control-flow lowering | Hand-written cases rarely combine constructs |
| One kernel stores into an image, a second samples it, and no write→sample ordering was recorded | Synchronization | Many GPUs produce the right image anyway; no validator ran |
| A Params struct declared `read` but a kernel wrote it | Declared vs. actual effect | Lowering accepted the mismatch; only GPU results could show it |
| `byte_offset` in binding sets, cubemap Y orientation, specialization keys | Backend/ABI divergence | Each backend was checked against its own expectation |
| Diagnostics pointing at the wrong source line after specialization regenerated source | Diagnostic provenance | Negative tests check message text, not location |
| Owned child resource leaked on in-flight pipeline teardown; delayed DX12 crash in `examples/pbr.py` | Lifetime | Tests are short and exit before the fault |

Two structural gaps sit behind most of these:

1. **The reference is not independent.** The CPU backend is the f64 reference, but it shares the
   whole Python frontend and the MLIR pipeline with every GPU target. A frontend or lowering bug
   produces the *same* wrong answer everywhere, so cross-backend comparison cannot see it.
2. **Validation is off in tests.** `VERNON_HAL_DEVICE_VALIDATION` exists for D3D12, Metal and
   OpenGL but only `runtime_external_gl_test.cpp` sets it; Vulkan has no validation-layer wiring.

## Approach

Industry practice for compilers without a formal proof (CompCert-style verification is out of
scope) is defense in depth: a narrow written contract, plus several *independent* oracles so that a
bug has to evade all of them. Each phase below adds one oracle and names the bug class it targets.

A feature is **supported** only when its contract ID has positive and negative cases and a runtime
oracle check on every applicable backend (layers `F I C A R` in the inventory). A feature with no
inventory record, or whose record lacks a required layer, carries no correctness promise; what the
language excludes is the Deferred column of `contract.md` §10.

## Phase 1: Independent reference interpreter

The oracle for every runtime check, replacing hand-computed expected values.

- [ ] Add `python/vernon_dsl/testing/reference.py`: a NumPy interpreter over the typed model
  (`TypedFunctionInstance`: source AST + `ConcreteType` + effects), i.e. after type analysis and
  specialization but **before** every lowering pass (`control_flow_lowering`, `loop_lowering`,
  `aggregate_lowering`, `storage_lowering`, `resource_lowering`, MLIR, backends).
- [ ] Semantics follow `contract.md`, not the compiler: exact dtype arithmetic (`np.float16/32/64`,
  `int32`/`uint32` wraparound), Python division and shift rules (`design.md` "Python division
  semantics", "Shift semantics"), short-circuit evaluation, early return, `break`/`continue`.
- [ ] Execution model: run the kernel body once per invocation over the dispatch grid with
  TensorView addressing `offset + Σ index[i]·stride[i]` on NumPy owners.
- [ ] Workgroup memory and barriers: run invocations of one workgroup as cooperating coroutines
  that yield at each barrier, so barrier placement is checked rather than assumed.
- [ ] Atomics: apply in a fixed order; compare only order-independent results (sums of integers,
  final min/max), and declare f32 atomic-add results with a tolerance.
- [ ] Unsupported constructs raise `ReferenceUnsupported`; the coverage audit (cross-backend plan
  Phase 3) treats a supported contract ID whose oracle is unsupported as missing.
- [ ] Keep the interpreter small and obviously correct: no optimizations, no sharing of helpers with
  lowering code beyond the typed model itself. Its own tests are hand-computed and few.
- [ ] Tolerance policy in one place: exact for integers, bools and moves; per-dtype ULP bounds for
  arithmetic; documented wider bounds for transcendental builtins on GPU fast-math paths.

## Phase 2: Differential execution

- [ ] Every `R`-layer case in `language_contract_cases.py` runs the reference interpreter and every
  available backend, comparing each backend to the reference (not to each other).
- [ ] Report the first differing element with its index, both values and the backend, plus the
  per-pass IR dump path for the failing target.
- [ ] Run the Vernon kernel corpus (below) through the same comparison.

## Phase 3: Metamorphic testing

Semantics-preserving rewrites applied to every positive case; output must equal the original's.
This targets irrelevant-context and control-flow bugs, following GraphicsFuzz/spirv-fuzz.

- [ ] `python/vernon_dsl/testing/metamorphic.py` with AST transforms:
  - add an unused parameter, TensorView, Texture or Sampler to each stage (the unused-sampler bug);
  - wrap a statement in `if True:`, or in a static branch whose other arm is dead;
  - wrap a statement in a one-iteration `for` loop; add an early `return` guarded by a false
    runtime condition;
  - move code into a `@func` helper and call it (exercises specialization);
  - introduce temporaries / inline them; reorder independent statements;
  - split one kernel into two Program nodes through a TensorStorage (exercises ordering).
- [ ] Each transform is a pure function `ast -> ast` with its own test; transforms compose.
- [ ] Diagnostics: for negative cases, irrelevant rewrites must keep the same diagnostic *and the
  same reported source line* (the specialization line-number bug).

## Phase 4: Random program generation and reduction

- [ ] Add `hypothesis` to the dev dependencies.
- [ ] Generator of well-defined kernels inside the supported contract: typed expression trees over
  scalars/Tensors/Structs, nested `if`/`for`/early `return`/`break`, helper calls, TensorView
  reads/writes with non-overlapping indices. No undefined behavior by construction (no
  out-of-bounds, no racing writes, no division by zero unless the contract defines it).
- [ ] Oracle: reference interpreter vs. every backend, plus metamorphic variants of each program.
- [ ] Shrinking via `hypothesis`; a failing case is saved as a minimized regression file under
  `python/tests/regressions/` with its contract IDs.
- [ ] Nightly long run (minutes per backend) separate from the per-commit run (fixed seed, short).

## Phase 5: Validators as hard errors

- [ ] Wire Vulkan validation (`VK_LAYER_KHRONOS_validation`) behind `VERNON_HAL_DEVICE_VALIDATION`,
  with synchronization validation enabled; route messages to the existing debug callback.
- [ ] Test harness (`HalTestDevice`, Python backend matrix) sets `VERNON_HAL_DEVICE_VALIDATION` by
  default; any validation error or warning fails the test.
- [ ] D3D12: enable GPU-based validation in a nightly job (slow); debug layer per commit.
- [ ] Metal: API and shader validation (`MTL_DEBUG_LAYER`, `MTL_SHADER_VALIDATION`) in CI.
- [ ] CUDA: nightly `compute-sanitizer` with `memcheck`, `racecheck` and `synccheck`.
- [ ] Offline: run `spirv-val` on every emitted SPIR-V and the DXIL validator on every DXIL module
  at cook time in tests.
- [ ] Soak test: run each graphics example for N seconds with validation on (the delayed DX12
  crash, resource leaks at teardown); fail on leak reports from the HAL.

## Phase 6: Pass-level and autodiff checks

- [ ] Run the MLIR verifier after every pass in tests (`-verify-each`), and a Python-side typed
  model verifier after each frontend lowering step.
- [ ] Effect checker: declared access (`read`/`write`/`read_write`) must cover the effects the typed
  model records; a mismatch is a compile error, never a lowering detail.
- [ ] VJP: for each `program_vjp` case, check against central finite differences in f64 on the CPU
  target and with the dot-product test ⟨u, J v⟩ = ⟨Jᵀ u, v⟩ for random u, v.
- [ ] Diagnostic location goldens: negative cases assert file, line and column.

## Phase 7: Compiler robustness

- [ ] Fuzz the Python frontend with `hypothesis` over arbitrary (mostly ill-formed) ASTs: the only
  acceptable outcomes are success or a `VernonDiagnostic`; any other exception is a bug.
- [ ] libFuzzer target for the native compiler C API on serialized requests, built with ASan/UBSan.

## Real-world corpus

- [ ] `python/tests/corpus/`: the Vernon kernels (physics world step, contacts, deformables,
  rendering passes, editor) with recorded inputs; compiled for every target and compared through
  Phase 2. Kernels are copied, not imported, so Vernon changes cannot silently change the corpus.

## Process rules

- Every compiler bug fix lands with its minimized reproducer in `python/tests/regressions/`,
  tagged with the violated contract ID, and the reproducer must fail before the fix.
- A contract ID counts as supported only when it passes Phases 1–3 on every applicable backend;
  until then it carries no correctness promise.
- Quarterly mutation check: apply a set of deliberate compiler mutations (drop a barrier, flip a
  comparison in lowering, skip a cast); each must be caught. A surviving mutation is a coverage gap.
- Track compiler line coverage under the full suite; uncovered lowering code is reviewed, not
  ignored.

## Order and expected payoff

1. Phase 5 (validators): days; catches synchronization and lifetime bugs immediately.
2. Phase 1 + 2 (reference + differential): the foundation; removes hand-written expected values and
   catches common-mode frontend/lowering bugs.
3. Phase 3 (metamorphic): small once Phase 1 exists; targets the bug classes seen most often.
4. Phase 6, then Phase 4, then Phase 7 and the corpus.

## Non-goals

- Formal verification of the compiler or translation validation of every pass (Alive2-style);
  revisit only for the VJP rewrite if Phase 6 keeps finding bugs there.
- Bit-exact floating-point agreement across GPUs; tolerances are part of the contract.
