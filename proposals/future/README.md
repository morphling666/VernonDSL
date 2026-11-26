# Future designs

Documents in this directory are proposals. They are not current VernonDSL
language, compiler, Program, manifest, Runtime, HAL, or ABI contracts.

Current normative architecture remains under the corresponding directories in
`specs/`. A future design becomes current only through an explicit versioned
release with implementation, compatibility rules, and acceptance coverage.

## Compiler reading order

1. [`architecture.md`](architecture.md) — goals, layers, authorities,
   invariants, and the complete joint optimization boundary.
2. [`optimization_ir.md`](optimization_ir.md) — analyzable operation
   interfaces, partition/placement IR, distributed primitives, fusion, physical
   tasks, schedules, and verification.
3. [`joint_planner.md`](joint_planner.md) — topology, recipe-free search, cost
   model, profiles, measurement, optimization memory, the common
   `CandidateGenerator` protocol, and Pareto selection.
4. [`numerical_representation.md`](numerical_representation.md) — mixed
   precision, quantization, accumulation, storage/transfer representation, and
   numerical quality.
5. [`backend_lowering.md`](backend_lowering.md) — CUDA Tile IR, portable target
   paths, artifacts, capability qualification, and fallback.

The compiler's output is schedule fragments in the current artifact form,
linked and executed by the current runtime
([`architecture.md`](architecture.md#48-lowering-into-the-runtime)).

Optional research track, not required by the documents above:

- [`agent_generators.md`](agent_generators.md) — agents as candidate
  generators, generated cost extensions, insight promotion, and the
  interactive MoE decoder case study
  ([`llm_joint_optimization_case_study.html`](llm_joint_optimization_case_study.html)).

Each compiler fact has one owner:

| Question | Owner |
| --- | --- |
| Why, what, and which layer owns a fact? | `architecture.md` |
| What IR is represented and what is legal? | `optimization_ir.md` |
| How are candidates searched, costed, and learned from? | `joint_planner.md` |
| What are the numerical and representation semantics? | `numerical_representation.md` |
| How does a verified leaf become a target artifact? | `backend_lowering.md` |
| In what order is the system delivered and accepted? | a plan written when the work starts |

## Orthogonal language track

- [`host_language.md`](host_language.md) — rejected. The Host language was
  built with a different design; see
  [`../../specs/host/language.md`](../../specs/host/language.md) and
  [`../../plans/host_language.md`](../../plans/host_language.md).
- [`value_updates_and_static_structure.md`](value_updates_and_static_structure.md)
  — what remains of local Value updates: construction from computed rows,
  `vd.static` beyond `range`, constant Values and specializations, and replay
  residuals.
- [`shared_declarations.md`](shared_declarations.md) — shared `@vd.struct`
  and `@vd.func` across device, Host and C++: one meaning, one checked
  layout, performance, metadata, and the C++ surface of Host modules.
- [`sparse_tensors.md`](sparse_tensors.md) — formats, static-pattern
  `SparseTensor` Values, runtime-pattern `SparseStorage`/`SparseView`, pattern
  construction, sparse tangents, and lowering for physics and deep learning.

## Core vocabulary

- `Program`: sole semantic authority.
- `SemanticRegion`: referenced, progressively analyzable view of Program
  meaning presented to candidate generators.
- `OptimizationDecisionGraph`: compiler provenance graph relating choices,
  assumptions, consequences, alternatives, and evidence.
- `CandidateGenerator`: common proposal protocol implemented by rules, solvers,
  enumerators, autotuners, retrieval, agents, and external synthesis.
- `Partition`: logical pieces independent of resources.
- `Placement`: mapping pieces and replicas to topology resources.
- `PartialValue`: contribution requiring a declared combine.
- `Redistribution`: required partition, placement, replication, or
  representation change.
- `AsyncTask`: explicit physical work, dependency, and completion.
- `FusionRegion`: semantic group eligible for one implementation.
- `TileTask` and other typed physical tasks: target-oriented work.
- `PlanCandidate`: one complete numerical, distributed, fusion, and target
  projection of a consistent decision subgraph.
- `ImplementationCandidate`: generated physical or target implementation of a
  semantic region with explicit assumptions and fallback.
- `EvidenceBundle`: independent verification, numerical, compilation, model,
  measurement, counterexample, and qualification evidence.
- `OptimizationMemory`: versioned successful and failed decision/evidence
  records used through retrieval and adaptation.
- `PhysicalPlanVariant`: an immutable alternative schedule fragment installed
  in a Program artifact, which the linker selects when a graph links. It is
  distinct from the current compile-time Program typed specialization variant
  and requires a versioned extension of the artifact's fragment section.

Human strategy names such as DP, TP, PP, CP, and EP are optional validation
recipes. They are not core IR, automatic-planner actions, or cost features.

## Shared rules

- Future documents state their non-contract status.
- They do not silently redefine current behavior.
- New public fields and serialized metadata require a separately versioned
  contract.
- Program semantics remain separate from physical representation.
- Compiler-induced communication is explicit before communication fusion.
- Cost models rank legal plans; they do not own correctness.
- Every candidate generator passes the same typed decision, verifier,
  reference, independent calibration, measurement, and installation contracts.
- The linker selects only installed validated `PhysicalPlanVariant`
  fragments; nothing plans per call.
- Backend fast paths have a valid fallback or explicit unsupported diagnostic.
