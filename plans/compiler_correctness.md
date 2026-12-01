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

Design: `specs/compiler/design.md`, "Reference interpreter".

- [x] `python/vernon_dsl/testing/reference.py` interprets the typed model before every lowering pass.
- [x] Semantics follow `contract.md`: exact dtypes, division and shift rules, short-circuit `and`/`or`,
  early return, `break`/`continue`, `vd.static` loops, helpers, Structs, Tuples and Tensors.
- [x] Workgroup invocations run as generators that yield at barriers; races, unreached barriers and
  reads of unwritten workgroup memory raise `ReferenceViolation`.
- [x] Atomics apply in invocation order; tests compare only order-independent results.
- [x] Unsupported constructs raise `ReferenceUnsupported`.
- [x] Tolerances `EXACT`, `ARITHMETIC` and `TRANSCENDENTAL` in one place.
- [x] `test_reference.py`: a few hand-computed semantics tests, plus reproducing every hand-computed
  `float_buffer` acceptance oracle.
- [ ] Model what acceptances still need: TensorView strides and offsets other than dense, Vector and
  Struct elements in device storage, subgroup operations. Texture and graphics oracles stay hand-written.

## Phase 2: Differential execution

- [x] `python/tests/reference_differential.py` runs a kernel on the active backend and on the reference,
  and reports the storage, the first differing element and both values. The backend matrix names the
  backend.
- [x] The control-flow runtime tests in `test_kernel_runtime.py` compare every backend with the
  reference instead of hand-written results.
- [ ] Every `R`-layer compute case runs differentially. The C++ acceptance test keeps its hand
  oracles, which the reference must reproduce (Phase 1).
- [ ] Add the per-pass IR dump path of the failing target to the mismatch report.
- [ ] Run the Vernon kernel corpus (below) through the same comparison.

## Phase 3: Metamorphic testing

Semantics-preserving rewrites applied to every positive case; output must equal the original's.
This targets irrelevant-context and control-flow bugs, following GraphicsFuzz/spirv-fuzz.

Design: `specs/compiler/design.md`, "Metamorphic rewrites".

- [x] `python/vernon_dsl/testing/metamorphic.py` with AST transforms:
  - add an unused scalar and TensorView to each kernel, and an unused Texture and Sampler to each
    stage (the unused-sampler bug; compile-only, since a dispatch cannot bind them);
  - wrap a statement in `if True:` or in a one-iteration `for` loop; add an early `return` guarded by
    a false runtime condition;
  - move values into generic `@func` helpers (exercises specialization);
  - hoist stored values into temporaries; swap adjacent independent assignments.
- [ ] Remaining transforms: a static branch whose other arm is dead; inlining temporaries; reordering
  independent statements beyond adjacent assignments; splitting one kernel into two Program nodes
  through a TensorStorage (exercises ordering).
- [x] Each transform is a pure function `ast -> ast`, pinned in `test_metamorphic.py`; transforms
  compose. Every dispatchable transform runs on the reference kernels on the CPU, and their
  composition on every backend (`test_kernel_runtime.py`).
- [x] Diagnostics: every contract case keeps its outcome under every transform: the same frontend
  message at the same construct, frontend or native.

Bugs found, each fixed with a reproducer in `python/tests/regressions/` or a lit test:

- Validation judged helpers on their own. A helper's device store escaped the lane-exclusivity
  proof (a race the direct store would have been rejected for), and helper atomics, barriers and
  subgroup operations were rejected although the contract allows them. Validation now judges a copy
  with helpers inlined into each entry.
  Seeing helper reads exposed two over-strict memory-phase rules, found cooking Vernon's physics:
  a barrier and a read in sibling branches that no loop repeats were taken as unordered, and a
  one-invocation workgroup was checked for cross-lane reads. Both are lit cases now. Vernon's island
  solver also read scattered scratch across workgroup barriers, which it already did inline;
  those phase boundaries are storage barriers now.
- A barrier bounded by a loop-carried value (`scf.for` or `scf.while` result) was rejected as
  lane-varying.
- An early return lowered each following statement in its own branch, so a store's index reached
  it through branch results the ownership proof cannot follow, and a `workgroup_storage` after the
  return could not be lowered.
- Specializing a generic `@func(shared=True)` helper dropped `shared`.

## Phase 4: Random program generation and reduction

`vernon_dsl.testing.generator` uses no new dependency. It is a seeded numpy generator over a typed
IR, with its own reducer, in place of `hypothesis`.

- [x] Generator of well-defined kernels over `i32`, `u32`, `f32` and `bool` Values:
  - expression trees with every arithmetic, bitwise, shift, comparison and logical operator,
    plus conversions, `min`/`max` and selects;
  - nested `if`/`else`;
  - counted and `n`-bounded `for` loops with `break` and `continue`;
  - early returns;
  - helpers with early returns;
  - loads, and stores at the invocation's index.

  No undefined behavior by construction:
  - indices are masked;
  - divisors are at least 1;
  - stored values are clamped, and so are the operands of `*`, `<<` and conversions, so every
    `f32` stays an integer below 2^24 and results compare exactly.
- [ ] Local Tensors and Structs in generated programs.
- [x] Oracle: the reference interpreter against the active backend, and each metamorphic variant
  against both, since a variant's own reference must equal the program's.
- [x] Reduction: greedy single edits that each shrink the program and keep its failure kind (drop a
  statement, helper or branch; inline a branch or one loop iteration; replace an expression by a
  same-typed operand or zero), down to a 1-minimal program. `regression_source` renders the result
  as a `python/tests/regressions/` module tagged with the contract IDs its constructs use.
- [x] Per-commit run: `test_generated_programs.py` checks determinism, construct coverage,
  1-minimality and the regression round trip. It also runs 16 fixed programs on every backend;
  each runs one metamorphic rewrite on the CPU, in turn.
- [ ] Long run: `python -m vernon_dsl.testing.generator --count N --arch A [--rewrites]
  [--regressions DIR]`. 300 programs pass on CPU (with rewrites), CUDA, Vulkan, D3D12, OpenGL and
  OpenGL ES. Scheduling it is blocked: there is no GPU CI runner.

Bugs found:

- NVIDIA's OpenGL compiler drops unsigned truncations to 8 or 16 bits (`& 65535`, `% 65536`,
  `(x << 16) >> 16`, `& 255`) after a product of masked operands or a floor division (seeds 70,
  205, 272, 275). The GL pipelines respell them; see "Narrowing truncations on OpenGL" in
  [`specs/compiler/design.md`](../specs/compiler/design.md).

## Phase 5: Validators as hard errors

The design is in [`specs/runtime/hot_path_diagnostics.md`](../specs/runtime/hot_path_diagnostics.md)
section 1.1. No step may require installing a package: layers are used where present.

- [x] Wire Vulkan validation (`VK_LAYER_KHRONOS_validation`) behind `VERNON_HAL_DEVICE_VALIDATION`,
  with synchronization validation enabled. Not yet run against an installed layer.
- [x] Test harness: CTest and pytest set `VERNON_HAL_VALIDATION=1`; any validation warning or error
  fails the operation, and so the test.
- [x] D3D12: debug layer per commit; GPU-based validation through `VERNON_HAL_VALIDATION=gpu`.
- [ ] D3D12 and Vulkan GPU-assisted validation in a scheduled job. Blocked: no GPU CI runner.
- [x] Metal: `MTL_DEBUG_LAYER` in macOS CI. Shader validation (`MTL_SHADER_VALIDATION`) belongs in
  the scheduled job.
- [ ] CUDA: scheduled `compute-sanitizer` with `memcheck`, `racecheck` and `synccheck`. Blocked: no
  CUDA CI runner.
- [x] DXIL: DXC validates every module it emits (the compiler never passes `-Vd`).
- [ ] SPIR-V: `spirv-val` runs where the Vulkan layer is installed (the layer validates each module
  at pipeline creation); a compiler-side validator was rejected as a new dependency.
- [ ] Soak test: run each graphics example for N seconds with validation on (the delayed DX12
  crash, resource leaks at teardown); fail on leak reports from the HAL.

## Phase 6: Pass-level and autodiff checks

- [x] Verify the IR after every transformation. MLIR pass managers verify after each pass by default
  and none disables it, so every rewrite (the backends' own included) runs inside a pass; the
  frontend's MLIR is verified after parsing. On the LLVM side, translation verifies its output, and
  the CPU path verifies after each of its own rewrites (ABI wrappers before `-O2`, f16
  legalization, static registration before object emission); the host path verifies before `-O2`.
  No Python-side verifier: the typed model is immutable and lowered in one walk whose output is
  the verified MLIR, so there is no intermediate step to check.
- [x] Effect checker: declared access (`read`/`write`/`read_write`) must cover the effects the typed
  model records; a mismatch is a compile error, never a lowering detail. Each layer checks it: the
  frontend per operation (stores, `scatter`, atomics, `texture_load`/`texture_store`, through
  `@params` leaves and helpers), the IR verifiers of `vernon.load`/`vernon.store`, and the runtime
  link, where each Program edge must equal its stage's reflected access (`program_manifest_test`).
- [x] VJP: `vernon_dsl.testing.check_vjp` compares a pullback with central differences of the
  program's own primal in f64 on the CPU target. It checks the whole Jacobian, `pullback(u) = Jᵀ u`
  for random u, which is the dot-product test ⟨u, J v⟩ = ⟨Jᵀ u, v⟩ over every basis v, at rtol
  1e-6. `test_vjp_gradients.py` runs it over the differentiable contract: every scalar rule,
  control flow (`while`, `continue`, `break`, early `return`, `while`/`else`), nested and
  dynamic-trip loops, helpers and local Tensors, gathers, scatters and atomics, in-place updates,
  vectors and matrices, Struct storage, workgroup reductions, and a Module graph with fan-out,
  aliased operands and a reused kernel. The f32 finite-difference checks at 2e-3 to 5e-3 it
  supersedes were removed or replaced by exact values.
- [x] Diagnostic locations: every operation the frontend emits carries the source location of the
  statement lowering it, so native validation reports `file:line:column` like the frontend.
  `test_diagnostic_locations.py` pins the line, column and construct of every contract case a
  module compile rejects, and checks that moving source changes no artifact on any target; a
  rejected regression names the construct it locates.

Bugs found, each reproduced by a `test_vjp_gradients.py` case that failed before the fix:

- Float `min` and `max` had no differentiation rule, so any active use was rejected.
- Tape planning skipped the indices of additive effects (`scatter_add`, atomics, reductions), so a
  scatter or atomic at a loaded index could not be reversed.

Imprecise locations the goldens exposed, each now pinned in `test_diagnostic_locations.py`: builtin
annotation errors, implicit return conversions, return-kind mismatches and stage-restricted
operations (texture sampling outside fragment, synchronization outside kernels) were reported at the
whole function rather than at the annotation, value or statement.

Limits found, recorded rather than fixed here:

- Fixed: a Module Value read by several nodes could not be differentiated, since summing its
  cotangents needed a Value passed between nodes. A Value's gradient is now one rank-0 Storage of
  its derivative type, and each reader adds its share with the Storage DPS add. On the CPU the sum
  runs in lane order; on the GPU it is a per-root `reduce_sum`. Scalars, Vectors, Matrices,
  Tensors, Tuples and Structs all take this path. `BlendGraph` shares its weight between two
  nodes again. `test_module_vjp_differentiates_every_kind_of_value_argument` checks every kind,
  read once and read by two nodes, on every backend.
- Fixed: a direct kernel pullback took a cotangent either output-shaped or prefixed by the
  invocation carrier's shape, which was ambiguous for an output whose shape starts with the
  carrier's. A cotangent now always has its output's shape; the native side never read the prefixed
  form.
- Fixed: an invocation that overwrites one element of an output (a store in every iteration of a
  loop, or a store over an earlier atomic or scatter add) gave the full cotangent to every write,
  though only the last is live. One native analysis of the primal kernel names the arguments an
  invocation may store over its own earlier write; their cotangents bind `read_write`, the Program
  VJP passes a copy, and each reverse store loads its element and stores zero. Kernels without
  overwrites are unchanged. `test_overwritten_output` checks both shapes; the same kernels pass in
  f32 on CPU, CUDA, Vulkan, DirectX 12, OpenGL and OpenGL ES.
- Fixed: the lane-exclusivity proof now admits a launch-uniform offset (`out[base + gid]` with `base`
  a scalar argument or a read-only load) and `gid // W` under a leader guard, which forced
  `vd.scatter` onto provable stores. Measured on Vernon's tier-0 physics Programs (456 scatter sites
  compiled), 170 now prove as plain stores against 84 before, and the only contract change is the
  1-D launch every physics kernel already uses. The other 286 index through a permutation or an
  atomic ticket, a per-invocation counter, a branch-selected base or a constant under a guard;
  a checked validation mode is the next step for them.
- Fixed: a `vd.scatter` to a loaded destination crashed the VJP transform when nothing else needed a
  tape. A store inside a loop whose result is dead dropped every gradient through earlier iterations
  (an ordinary store as well as a scatter).

## Phase 7: Compiler robustness

- [x] Fuzz the Python frontend with seeded AST mutations of the corpus (`vernon_dsl.testing.frontend_fuzz`):
  the only acceptable outcomes are success or a `CompileError` located in the source. The first runs found
  nine bugs, all now fixed:
  - an undecorated device function raised `IndexError`;
  - an expression used as a class decorator raised `AttributeError`;
  - unreachable Host statements raised `KeyError` in the validator, ownership and emitter;
  - `is` raised `KeyError` in Host code;
  - a nested `def` raised `TypeError` in Host code;
  - `/=` on an integer raised `ValueError` in Host code and silently floor-divided on the device;
  - float literals overflowed to infinity (Host and device);
  - device `inf` and `nan` literals emitted MLIR that does not parse;
  - out-of-range integer literals reached native parsing.

  After the fixes, 7000 mutants gave no findings. `python/tests/test_frontend_fuzz.py` keeps the minimized
  findings and 200 seeds.
- [x] libFuzzer target for the native compiler C API (`compiler_c_api_fuzz_target.cpp`), with a replay
  driver run by ctest over the lit modules, checked-in seeds and the frontend's MLIR. Open items:
  - libFuzzer itself has not been run here; only the replay has;
  - the backends report unsupported but well-formed modules as `INTERNAL_ERROR`, so the status cannot yet
    tell a caller's error from a compiler bug.

## Real-world corpus

- [ ] `python/tests/corpus/`: the Vernon kernels (physics world step, contacts, deformables,
  rendering passes, editor) with recorded inputs; compiled for every target and compared through
  Phase 2. Kernels are copied, not imported, so Vernon changes cannot silently change the corpus.

## Process rules

- Every compiler bug fix lands with its minimized reproducer in `python/tests/regressions/`,
  tagged with the violated contract ID, and the reproducer must fail before the fix. A fix in
  native validation alone may land with a lit test instead.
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
