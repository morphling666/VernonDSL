# VernonDSL specifications

`specs/` contains only current contracts, stable architecture, accepted future
designs, active plans, and the forward roadmap. Git history is the archive for
completed migrations and superseded plans. Measurement output belongs in
`reports/`.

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

1. [`language/contract.md`](language/contract.md) defines language semantic
   categories, types, effects, entry interfaces, specialization, and supported
   differentiation boundaries.
2. [`language/tensor_view.md`](language/tensor_view.md) defines Tensor,
   TensorStorage, TensorView, workgroup storage, indexing, and descriptor
   semantics in detail.
3. [`language/placement.md`](language/placement.md) defines `@vd.params`,
   per-leaf placement, groups and by-value packing.
4. [`program/execution_manifest.md`](program/execution_manifest.md) is the
   field-level Program JSON, artifact, resolve, ABI, and fail-closed validation
   contract.
5. [`autodiff/contract.md`](autodiff/contract.md) defines compute Program VJP,
   residuals, pullbacks, tangent layout, and deployment behavior.

Normative field definitions must appear in one of these documents only.
Architecture and tutorials link to the contract instead of redefining fields.

## Architecture

1. [`program/architecture.md`](program/architecture.md) defines the one-Program
   model shared by Kernel, graphics pipeline, Module, and VJP.
2. [`program/graphics_execution.md`](program/graphics_execution.md) defines
   graphics normalization, controls, attachments, image versions, and
   render-scope planning.
   [`program/graphics_storage_reads.md`](program/graphics_storage_reads.md)
   defines vertex and fragment TensorView reads, per-stage carriers, and
   graphics binding allocation.
3. [`compiler/design.md`](compiler/design.md) defines compiler layering,
   lowering, reflection, target routing, and artifact cooking.
4. [`compiler/invocation_index_ownership.md`](compiler/invocation_index_ownership.md)
   defines ordinary device-write injectivity and dispatch residuals.
   [`compiler/local_value_lowering.md`](compiler/local_value_lowering.md)
   defines `tensor.insert` and the promotion of dynamically indexed local
   Tensor Values to per-invocation private arrays.
5. [`runtime/design.md`](runtime/design.md) defines Program execution,
   HAL device ownership, transfers, scheduling, and backend behavior.
6. [`runtime/image_resources.md`](runtime/image_resources.md) defines current
   image, view and HAL image behavior.
7. [`runtime/reflection_binding_architecture.md`](runtime/reflection_binding_architecture.md)
   records the current compiler-reflection-to-provider mapping, its
   cross-backend invariants, and the assessed `PreparedBindingPlan` end state.
8. [`autodiff/program_adjoint_ssa.md`](autodiff/program_adjoint_ssa.md) defines
   interior Program cotangent SSA and destination-passing accumulation.
9. [`host/language.md`](host/language.md) is the Host language reference:
   types, values and places, statements, effects, externs, classes, and the
   accepted Python-mode differences.
10. [`host/design.md`](host/design.md) defines the Host language pipeline,
    classes, metadata, the reflection table, generic externs, and state
    migration.

## Guides and platform documents

- [`autodiff/tutorial.md`](autodiff/tutorial.md) is the non-normative VJP guide.
- [`platform/wasm.md`](platform/wasm.md) defines current wasm32 CPU deployment.
- [`examples/design.md`](examples/design.md) records non-obvious example
  algorithms and third-party design provenance.

## Active plans and future designs

- [`runtime/reflection_binding_architecture.md`](runtime/reflection_binding_architecture.md)
  records the implemented prepared-binding architecture.
- [`runtime/tensor_view_metadata_abi_plan.md`](runtime/tensor_view_metadata_abi_plan.md)
  records the implemented aggregate TensorView metadata ABI.
- [`program/recorded_draws.md`](program/recorded_draws.md) proposes graphics
  Nodes whose draws, pipelines, and per-draw parameter bindings come from a
  pass table per call.
- [`program/fragment_discard.md`](program/fragment_discard.md) proposes the
  `vd.discard_fragment()` statement for masked raster.
- [`program/integer_targets.md`](program/integer_targets.md) records the
  design of the single format table, `r32_uint`/`rg32_uint` color targets,
  interpolation qualifiers, sampled texel fetch, and typed clear values.
- [`runtime/architecture_v2.md`](runtime/architecture_v2.md) is the accepted
  runtime architecture: the compiler emits a schedule fragment per Program,
  the runtime links a graph's fragments when its structure changes, a thin
  asynchronous HAL records the result once, with grids and sizes as data, a
  call writes changed bytes and submits, buffers have one home, outputs are
  written in place and draws are data. It supersedes stored plans, binding groups, transactional
  publication and the per-Execute interpreter.
- [`performance.md`](performance.md) designs compute and graphics
  performance on that runtime: targets, the source epoch, ISPC-style
  SIMT-to-SIMD CPU kernels, host-CPU targets, aliasing classes, exact
  floating point, fusion, 64-bit integers and the Vulkan high tier.
- [`runtime/graphics_linked_kernels.md`](runtime/graphics_linked_kernels.md)
  links eager kernel calls on Vulkan, D3D12, OpenGL and Metal as the
  executable's pass schedule with a native argument record, as the CPU and
  CUDA link them over their kernel fragments.
- [`runtime/presentable_surfaces.md`](runtime/presentable_surfaces.md)
  defines HAL surfaces for host windows, whose acquired images schedules
  bind as ordinary color targets.
- [`runtime/dlpack_sharing.md`](runtime/dlpack_sharing.md) designs DLPack
  export of CUDA storages to torch and other consumers, and the leases that
  keep Vernon's copies coherent while consumers hold views.
- [`runtime/gpu_profiling.md`](runtime/gpu_profiling.md) proposes per-Node
  and recorded debug groups and opt-in timed scopes.
- [`testing/compiler_correctness_plan.md`](testing/compiler_correctness_plan.md): independent
  oracles (reference interpreter, differential, metamorphic, random programs, validators).
- [`testing/cross_backend_language_testing_plan.md`](testing/cross_backend_language_testing_plan.md)
  tracks contract-driven, capability-based language test normalization.
- [`testing/language_feature_inventory.md`](testing/language_feature_inventory.md)
  assigns stable test IDs, regions, capability requirements, layers, and
  oracles to the supported language surface.
- [`testing/program_acceptance.md`](testing/program_acceptance.md) defines
  permanent Kernel/Module/Program/VJP regression gates.
- [`language/static_specialization.md`](language/static_specialization.md)
  records the rationale for static specialization branches, `When`
  predicates, params, typed method resolution, and type-valued
  specializations, whose rules are in `language/contract.md` section 6.
- [`language/static_loops.md`](language/static_loops.md) designs
  `vd.static(range(...))` compile-time loops.
- [`language/subtensor_values.md`](language/subtensor_values.md) designs
  sub-tensor TensorView loads and stores and the device `zeros`, `full` and
  `eye` constructors.
- [`language/math_intrinsics.md`](language/math_intrinsics.md) designs the
  `tan`, `asin`, `atan`, `tanh`, `ceil`, `round`, `trunc`, `sign`, `fma`,
  `rsqrt`, `isnan` and `isfinite` intrinsics, their lowering on every
  backend and their VJP rules.
- [`language/device_library.md`](language/device_library.md) designs the
  `vernon_dsl.lib` scan, compaction, sort, segment-sum and distinct Modules.
- [`language/device_grids.md`](language/device_grids.md) designs launches
  whose workgroup counts a device tensor holds.
- [`language/subgroups.md`](language/subgroups.md) designs the subgroup
  intrinsics, their CPU emulation and their lowering on every backend.
- [`language/future_language_roadmap.md`](language/future_language_roadmap.md)
  lists remaining language-v4 gates.
- [`language/kernel_limitations.md`](language/kernel_limitations.md) records
  compute-kernel gaps and CPU performance limits that a real workload, the
  Vernon engine's procedural terrain, works around.
- [`future/README.md`](future/README.md) indexes the non-normative future
  compiler architecture, optimization IR, joint planner, numerical
  representation, backend lowering, and implementation roadmap.
- [`future/host_language.md`](future/host_language.md) is a non-normative future
  Host-language and native-interop design.
- [`host/roadmap.md`](host/roadmap.md) plans the Host language's next
  features, its owned-container memory model, call-site type reflection and
  the ABI v0.1.3 freezes.
- [`host/bindgen.md`](host/bindgen.md) describes native-library bindings:
  the Host extern module is the schema, C libraries need only externs, and
  C++ libraries get generated thunks and a nanobind symbol table
  (`vernon_dsl.bindgen`, level 1, implemented), so both modes call the same
  C functions.
- [`host/protocols.md`](host/protocols.md) proposes Host protocols, Rust
  trait style without inheritance: explicit `implements=`, static dispatch by
  specialization, and C function tables in reflection for engines and C++
  plugins.
- [`roadmap.md`](roadmap.md) lists project-wide unfinished work.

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

## Documentation rules

- Update the authoritative contract in the same change as a contract change.
- Describe current behavior in present tense; migration history belongs in Git.
- Mark every non-normative document as architecture, tutorial, active plan, or
  future design.
- Do not duplicate manifest fields, API contracts, or acceptance gates.
- Do not use removed API names as current architecture.
- Do not add benchmark output, session handoffs, or temporary investigations
  to `specs/`.
- Every Markdown file under `specs/` must be linked from this index directly or
  through its owning section.
