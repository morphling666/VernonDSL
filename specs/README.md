# VernonDSL specifications

`specs/` describes VernonDSL as it is: contracts, architecture and the design
decisions behind them, in present tense. Designs not yet built are in
[`../proposals/`](../proposals/README.md), work in progress is in
[`../plans/`](../plans/README.md), tutorials and findings are in
[`../docs/`](../docs/README.md), and measurements are in `reports/`.
[Documentation layout](#documentation-layout) states the rules.

## Version authority

[`versions.toml`](../versions.toml) is the only manually edited version source:

- `RELEASE_VERSION` identifies the package release;
- `COMPILER_CONTRACT_VERSION` versions source semantics, compiler IR
  contracts, reflection, and Stage compilation;
- `PROGRAM_VERSION` versions Program manifests, deployment artifacts, and the
  Runtime, schedule and HAL ABI.

Current values are read from `versions.toml`. Before a release is published,
the selected contract may replace an incomplete intermediate implementation
without retaining compatibility code. After publication, backend
implementation, bug fixes, tests, and completion of documented behavior do not
require a version change.

A future version changes only through an explicit release/contract decision.
If implementation work conflicts with the frozen contract, report that
conflict; do not bump versions or add a compatibility path automatically.

There is no independent numeric frontend or pipeline version. `Pipeline`
denotes the graphics authoring object or a native backend pipeline, not a
deployment contract axis.

## Normative contracts

1. [`language/unified_contract.md`](language/unified_contract.md) defines the
   unified four-tier type system, single authoritative portable intrinsics, and
   shared GPU/Host language contract.
2. [`language/contract.md`](language/contract.md) defines language semantic
   categories, types, effects, entry interfaces, specialization, and supported
   differentiation boundaries.
3. [`language/tensor_view.md`](language/tensor_view.md) defines Tensor,
   TensorStorage, TensorView, workgroup storage, indexing, and descriptor
   semantics in detail.
4. [`language/placement.md`](language/placement.md) defines `@vd.params`,
   per-leaf placement and groups.
5. [`program/execution_manifest.md`](program/execution_manifest.md) is the
   field-level Program JSON, artifact, resolve, ABI, and fail-closed validation
   contract.
6. [`autodiff/contract.md`](autodiff/contract.md) defines compute Program VJP,
   residuals, pullbacks, tangent layout, and deployment behavior.

Normative field definitions must appear in one of these documents only.
Architecture and tutorials link to the contract instead of redefining fields.

## Architecture

1. [`program/architecture.md`](program/architecture.md) defines the one-Program
   model shared by Kernel, graphics pipeline, Module, and VJP.
2. [`compiler/design.md`](compiler/design.md) defines compiler layering,
   lowering, reflection, target routing, and artifact cooking.
3. [`runtime/design.md`](runtime/design.md) defines Program execution,
   HAL device ownership, transfers, scheduling, and backend behavior.
4. [`runtime/architecture_v2.md`](runtime/architecture_v2.md) defines the
   runtime: the compiler emits a schedule fragment per Program, the runtime
   links a graph's fragments when its structure changes, a thin asynchronous
   HAL records the result once, with grids and sizes as data, a call writes
   changed bytes and submits, buffers have one home, outputs are written in
   place and draws are data.
5. [`autodiff/program_adjoint_ssa.md`](autodiff/program_adjoint_ssa.md) defines
   interior Program cotangent SSA and destination-passing accumulation.
6. [`host/language.md`](host/language.md) is the Host language reference:
   types, values and places, statements, effects, externs, classes, and the
   accepted Python-mode differences.
7. [`host/design.md`](host/design.md) defines the Host language pipeline,
   classes, metadata, the reflection table, generic externs, and state
   migration.

## Language designs

- [`language/static_specialization.md`](language/static_specialization.md)
  records the rationale for static specialization branches, `When`
  predicates, params, typed method resolution, and type-valued
  specializations, whose rules are in `language/contract.md` section 6.
- [`language/static_loops.md`](language/static_loops.md): `vd.static(range(...))`
  compile-time loops.
- [`language/subtensor_values.md`](language/subtensor_values.md): sub-tensor
  TensorView loads and stores and the device `zeros`, `full` and `eye`
  constructors.
- [`language/math_intrinsics.md`](language/math_intrinsics.md): the `tan`,
  `asin`, `atan`, `tanh`, `ceil`, `round`, `trunc`, `sign`, `fma`, `rsqrt`,
  `isnan` and `isfinite` intrinsics, their lowering on every backend and their
  VJP rules.
- [`language/subgroups.md`](language/subgroups.md): the subgroup intrinsics,
  their CPU emulation and their lowering on every backend.
- [`language/device_library.md`](language/device_library.md): the
  `vernon_dsl.lib` scan, compaction, sort, segment-sum and distinct Modules.
- [`language/device_grids.md`](language/device_grids.md): launches whose
  workgroup counts a device tensor holds.

## Compiler designs

- [`compiler/cpu_codegen.md`](compiler/cpu_codegen.md): CPU chunk entries,
  unit-stride loop copies on the CPU and CUDA, host-CPU JIT targets, `noalias`
  from the aliasing rule, and `min`/`max` as compare and select.
- [`compiler/invocation_index_ownership.md`](compiler/invocation_index_ownership.md):
  ordinary device-write injectivity and dispatch residuals.
- [`compiler/local_value_lowering.md`](compiler/local_value_lowering.md):
  `tensor.insert` and the promotion of dynamically indexed local Tensor Values
  to per-invocation private arrays.

## Graphics Programs

- [`program/graphics_execution.md`](program/graphics_execution.md): graphics
  normalization, controls, attachments, image versions, and render-scope
  planning.
- [`program/graphics_storage_reads.md`](program/graphics_storage_reads.md):
  vertex and fragment TensorView reads, per-stage carriers, and graphics
  binding allocation.
- [`program/recorded_draws.md`](program/recorded_draws.md): graphics Nodes
  whose draws, pipelines, and per-draw parameter bindings come from a pass
  table per call.
- [`program/fragment_discard.md`](program/fragment_discard.md): the
  `vd.discard_fragment()` statement for masked raster.
- [`program/integer_targets.md`](program/integer_targets.md): the single
  format table, `r32_uint`/`rg32_uint` color targets, interpolation
  qualifiers, sampled texel fetch, and typed clear values.

## Runtime designs

- [`runtime/cpu_execution.md`](runtime/cpu_execution.md): the process-wide
  source epoch and the persistent CPU workers.
- [`runtime/image_resources.md`](runtime/image_resources.md): image, view and
  HAL image behavior.
- [`runtime/reflection_binding_architecture.md`](runtime/reflection_binding_architecture.md):
  the compiler-reflection-to-provider mapping, its cross-backend invariants,
  and the prepared-binding architecture.
- [`runtime/tensor_view_metadata_abi.md`](runtime/tensor_view_metadata_abi.md):
  the aggregate TensorView metadata ABI.
- [`runtime/graphics_linked_kernels.md`](runtime/graphics_linked_kernels.md):
  eager kernel calls on Vulkan, D3D12, OpenGL and Metal link as the
  executable's pass schedule with a native argument record, as the CPU and
  CUDA link them over their kernel fragments.
- [`runtime/presentable_surfaces.md`](runtime/presentable_surfaces.md): HAL
  surfaces for host windows, whose acquired images schedules bind as ordinary
  color targets.
- [`runtime/dlpack_sharing.md`](runtime/dlpack_sharing.md): DLPack export of
  CUDA storages to torch and other consumers, and the leases that keep
  Vernon's copies coherent while consumers hold views.
- [`runtime/gpu_profiling.md`](runtime/gpu_profiling.md): per-Node and
  recorded debug groups and opt-in timed scopes.
- [`runtime/hot_path_diagnostics.md`](runtime/hot_path_diagnostics.md): the
  device flags that keep driver error checks, timers and labels off the call
  path unless asked for.

## Host and platform

- [`host/bindgen.md`](host/bindgen.md): native-library bindings. The Host
  extern module is the schema, C libraries need only externs, and C++
  libraries get generated thunks and a nanobind symbol table
  (`vernon_dsl.bindgen`), so both modes call the same C functions.
- [`platform/wasm.md`](platform/wasm.md): wasm32 CPU deployment.
- [`platform/linux.md`](platform/linux.md): manylinux2014 wheels for x86_64
  and aarch64 and their old-distribution verification.

## Testing

- [`testing/language_feature_inventory.md`](testing/language_feature_inventory.md)
  assigns stable test IDs, regions, capability requirements, layers, and
  oracles to the supported language surface.
- [`testing/program_acceptance.md`](testing/program_acceptance.md) defines
  permanent Kernel/Module/Program/VJP regression gates.

## Program boundary

Every public executable is a Program:

```text
Kernel / vd.pipeline / initialized Module / Program transform
  -> capture and MLIR Program IR
  -> Program + target ArtifactSystem
  -> load Program bundle
  -> resolve immutable execution plan
  -> link schedule
  -> write argument record
  -> call -> timeline point
```

Standalone compute and graphics executables are one-node Programs. A Module
differs only in node count. Runtime owns command recording and submission
internally.

## Documentation layout

Four roots hold documentation, each with one role:

| Root | Holds | Status line |
|---|---|---|
| `specs/` | what is: contracts, architecture, design decisions | optional; never proposed, accepted, pending or a phase |
| `proposals/` | designs not yet built | `Status: proposed`, `accepted` or `rejected` |
| `plans/` | work in progress: checklists, gates, roadmaps | `Status: active` or `blocked` |
| `docs/` | non-normative tutorials, guides and findings | none required |

A document moves through them:

1. A design starts as a proposal. Accepting it changes its status; rejecting
   it keeps it, with the reason, so the question is not reopened.
2. Work that takes more than one change gets a plan with exit criteria. A plan
   may implement a proposal or stand alone (a test campaign, a release cut).
3. When a proposal lands, its design moves into the `specs/` document of its
   area, or becomes one, in the same change as the code, and the proposal is
   deleted.
4. When a plan's items are done, its lasting decisions move into `specs/` and
   the plan is deleted. Git history keeps the rest.

Rules:

- Update the authoritative contract in the same change as a contract change.
- Describe current behavior in present tense. A limit of the implementation
  is stated as current behavior ("D3D12 rejects a nonzero `first_instance`"),
  and the work that lifts it is a proposal or a plan item that links back.
- Do not put checklists, phases, "on acceptance" sections or implementation
  status in `specs/`.
- Do not duplicate manifest fields, API contracts, or acceptance gates.
- Do not use removed API names as current architecture.
- Do not add benchmark output, session handoffs, or temporary investigations
  to any documentation root.
- Every Markdown file is linked from a `README.md` under its root.

`python/tests/test_docs_layout.py` checks these roles, the indexes, and that
every relative link and anchor resolves.
