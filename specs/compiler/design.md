# Compiler design

Status: current compiler architecture.

## Version policy

`versions.toml` is the only manually edited version source. Vernon has three
version axes:

- `RELEASE_VERSION` identifies a packaged release and does not determine
  compatibility.
- `COMPILER_CONTRACT_VERSION` covers Python semantics, MLIR module attributes,
  canonical Value layout, stage topology, and compiler reflection.
- `PROGRAM_VERSION` covers Program manifests and invocation, CPU/GPU
  artifacts, graphics draw data, and the Runtime, schedule and HAL APIs.

Generated Python, C/C++, and CMake constants are consumed directly. Caches use
the compiler-contract and Program versions instead of private cache epochs.
Changing `PROGRAM_VERSION` requires rebuilding every Runtime and HAL
component; third-party precompiled HAL backends are not supported.

## Compute kernel compile vs bind

Kernel native artifacts stay layout-polymorphic. Compiler analysis, kernel
`specialize`, and compute `finalize` must not consume invoke-time extents.
Borrowed dynamic Storage keeps TensorView `vd.dyn` as `-1` on Value shape and
omits unknown concrete extent from its descriptor; bind uses the provider
resource descriptor.
Do not restore a Python `specialize(shapes=...)` path for compute. Graphics
`shape_facts` remain the way to materialize image/attachment extents at
pipeline finalize.

## Logical types and ABI materialization

Public entry signatures use first-class `!vernon.*` logical types. They are the
only compiler-IR authority for language scalar identity, ranked constructor,
logical shape, aggregate structure, Storage access, and Resource kind. A
TensorView of a named structure is written once:

```mlir
%values: !vernon.tensor_view<2x@Nested, read, device>
```

The `@Nested` declaration owns its field types. Reflection expands the
declaration only when serializing the self-contained canonical Program type.
Parallel semantic strings and leaf-dtype attributes are forbidden.

Vector and Matrix are Tensor aliases, not distinct logical types. Their
annotations normalize to `!vernon.tensor`; rank-specific operations validate
the required rank and shape. Program reflection emits `tensor<...>` as the one
canonical ranked Value spelling. Physical lowering may use vectors, tensors,
linalg, memrefs, or target-native carriers independently of that logical type.

Language ABI scalars are `bool`, `i32`, `u32`, `f16`, `f32`, and `f64`.
Logical integer types distinguish signedness. One explicit ABI
materialization boundary maps both `i32` and `u32` to signless MLIR `i32`;
unsigned operation choice remains explicit (`divui`, `uitofp`, and related
operations).

ABI materialization recursively validates the logical type and produces the
physical Vernon/MLIR type and layout plan. It is the only layer where logical
and physical types coexist. After conversion:

- backend IR contains no language-semantic metadata;
- layout leaves and language dtypes are derived from the retained logical type;
- `layout_hash` combines physical canonical layout with those derived dtypes;
- reflection uses the retained logical entry model, never reverse-infers
  language semantics from physical types;
- shape specialization remains a separate invocation-time axis.

Graphics Program attachments are `!vernon.texture` values with `attachment`
access and their concrete target format, which must be renderable in
`VernonFormats.def`. Typing them as `read_write` storage would make the storage
format check admit depth formats, which are never storage images; the
per-use `attachment` tag, not the type's access, carries their read and write
effects.

## Backend split

SPIR-V is not the universal backend IR. Target lowering branches from typed
Vernon and standard MLIR:

- Graphics stages lower through Vernon interface semantics to SPIR-V.
- Compute kernels lower to `gpu.module`/`gpu.func`, then to SPIR-V or NVVM
  according to the current target.
- CPU reference execution lowers directly to LLVM.

CUDA therefore uses GPU to NVVM to NVPTX and never depends on SPIR-V.

`VernonCompiler.cpp` is a thin C API shell. Target selection and compile-result
ownership cross compiler module interfaces; backend headers, pass pipelines,
artifact generation, and target state remain in target-owned implementation
files. Shared Vernon-to-standard-dialect conversions may be reused, but a
backend must not call another backend's lowering as an accidental dependency.
Compiler and Runtime remain independently buildable projects.

## Prepared module boundary

Each C API compile request parses source once, verifies it once, runs common
Vernon validation and deterministic helper inlining once, and retains the
result in an owned `PreparedModule`. Reflection is built from that prepared IR
and the original validated module so canonical module hashes remain unchanged.
Target backends receive independent clones because their pass pipelines mutate
IR destructively; no backend reparses source or repeats common preparation.

CUDA kernel values retain canonical Tensor types through `VernonToGPU`.
Inside the resulting isolated `gpu.module`, static value Tensors of at most 16
elements are flattened in row-major order to MLIR vectors before structured
control flow is lowered. The shape-based limit includes `Matrix[f32, 4, 4]` without giving
vector or matrix aliases separate type rules. Larger static values lower
through Linalg, one-shot bufferization, and GPU-local SCF loops. Addressable
Tensor resources remain memrefs, preserving N-D indexing through the
frontend's row-major linearization; dynamic local value Tensors are rejected.

## Graphics attribute locations

`attribute(location=None, divisor=0)` is the only Python vertex-buffer
annotation. A zero divisor advances per vertex; a positive divisor advances
per that many instances. Explicit attribute ranges are reserved first, then
automatic locations use declaration-order first-fit over the remaining
contiguous ranges. Unlocated params attribute leaves take the ranges left
free by the entry's other attributes, in flattened declaration order,
because a params parameter's leaves exist only once the entry is flattened
while the module graph places the other parameters before it.
Uniforms, resources, and builtins never consume locations.
Stage outputs and varyings use the same declaration-order location planning;
the removed `location()` and `instance()` annotations have no compatibility
aliases.

The vertex `position` output is always decorated `Invariant` (GLSL
`invariant gl_Position`). Separately compiled pipelines that share a depth
buffer, such as a depth prepass followed by an `EQUAL` depth test, need
bit-identical positions from the same expression; without the decoration a
driver may contract each stage differently. An opt-in annotation would make
the failure a silent z-fight in whichever pipeline forgot it, and the cost of
forbidding contraction on one output per vertex is negligible.

CUDA marks every floating-point arithmetic operation `contract`
(`vernon-lower-cuda-math`). Without the flag NVPTX emits each multiply and add
rounded separately (`.rn`), which ptxas does not fuse. Vulkan and D3D12
drivers fuse unless told otherwise, so CUDA results then round as theirs do.
The CPU backend stays uncontracted, so its f64 results are the reference.

Vulkan compute uses the same shape-based small value-Tensor normalization
before MLIR GPU-to-SPIR-V conversion. SPIR-V ABI materialization assigns
storage-buffer descriptors to both Tensor resources and scalar kernel inputs.
Metal compute source is generated by SPIRV-Cross from that finalized SPIR-V,
so Vulkan and Metal share structured-control-flow and math semantics rather
than passing through CUDA's LLVM intrinsic lowering.

Vulkan compilation rejects f16 until the runtime queries and enables both
`shaderFloat16` and the required 16-bit storage features. Emitting f16 SPIR-V
without enabling those device features can execute silently with incorrect
loads or arithmetic, so target compilation fails explicitly instead. SPIR-V
targets (Vulkan, OpenGL, OpenGL ES, DirectX, Metal) likewise reject f64 with
`PROGRAM_SPIRV_F64_UNSUPPORTED`. Shader-only SPIR-V has no f64 lowering path
for the `Float64` capability, and the runtime does not query `shaderFloat64`,
so this fails at capability validation instead of inside SPIR-V
legalization. CPU and CUDA retain their independently tested f16/f64 support.

## Pure bundle planning boundary

Program value types, compiler-reflection validation, canonical parameter
construction, variant planning, and Program serialization live in separate
pure modules.
The planner composes those modules and owns no duplicate implementation.
Neither bundle planning nor serialization imports the Python frontend or
Runtime, allowing cooked-manifest identity to be tested independently of
compiler and device availability.

The planner takes one `CompiledProgramVariant` per key: its logical stages,
canonical Program, stage contracts, and target implementations. Variants whose
compiled stages have identical bytes share one stage ID, but the contracts stay
on each variant, because a contract also records state the bytes do not
encode, such as the color attachment formats a format specialization selects
(`language/contract.md` section 6.6.1). Storing contracts on the shared stage
was rejected because two such variants would conflict.

Runtime TensorStorage, TensorView, and TensorLayout implementations live in
`_runtime.tensor`; Texture and Sampler implementations live in
`_runtime.texture` and `_runtime.sampler`. There is no aggregate compatibility
facade. These modules resolve the owning session only when allocating or
registering a resource, so importing annotation/resource types does not create
a session import cycle. Runtime generation, native context ownership, and child
invalidation remain session state; resources never cache a copied global
runtime handle.

Shader artifact encoding, extension selection, and content-addressed file writes
live in `_program_assets.artifact_io`. Cooking consumes that implementation
through the public facade, preserving canonical pipeline bytes while keeping filesystem
artifact policy independent of descriptor parsing and native compilation.
Cooking (`_program_assets.cooking`) evaluates the declaring module through
`_program_assets.source`, reads the typed `ProgramAssetDeclaration`, captures
it (`_program_assets.capture`), and compiles the captured variants. A caller
may instead pass an evaluated `ProgramAssetDeclaration`: an engine cooker
builds declarations from its own asset data (for example the variant set a
material library needs), and capture does not depend on where the declaration
was written. The static
Program Asset lint lives in `_program_assets.parsing`. It reads the source AST
and resolves names through the source module graph without importing or
executing the declaring module, so its diagnostics and variant
canonicalization are testable without a native compiler. Cooking never
consults it.

Compute source compilation and invocation behavior lives in `_runtime.kernel`.
The `Kernel` frontend decorator retains the semantic/artifact cache, but loaded
native entries are `PythonProgramExecutable` objects and invoke the same compute pipeline
ABI as ProgramAssets. Reinitializing a session invalidates loaded pipelines
without discarding deterministic frontend and compiler results.
Graphics Pipeline authoring and interactive invocation live in `_runtime.pipeline`;
cooked deployment is captured into the same Program Asset path as every other
authored form. Session contains only backend/context lifecycle and generation
state. Public Runtime and Program Asset modules are thin facades, and
implementation modules never circularly re-export those facades.

## Autodiff representation boundary

The normative contract is
[`../autodiff/contract.md`](../autodiff/contract.md). Autodiff is a
VJP transform of specialized, validated typed programs, not an arbitrary
Python-object Tensor element model. The transform generates explicit primal,
adjoint, and bounded tape representations with deterministic ABI and cache
identity. Floating leaves are differentiable; aggregates derive adjoint
structure recursively, while integer, Boolean, Resource handle, sampler, and
opaque leaves remain non-differentiable unless a versioned custom rule applies.
Stateful compute Kernel and Module VJP use Program functionalization,
effect/alias-safe reverse traversal, explicit residuals, and compiler-owned
tape/replay planning. Graphics VJP remains unsupported and requires separately
versioned differentiability rules for rasterization, visibility, depth, blend,
and texture sampling.
The initial public surface rejects JVP, full Jacobian materialization, nested
transforms, Hessians, and HVPs.
Native stage compilation, compile-result normalization, variant deduplication,
and manifest materialization live in `_program_assets.cooking`. Tests inject
compiler and project capabilities at that implementation boundary rather than
patching the public facade.

## Python and native boundary

The restricted Python frontend is an AOT tool. It parses source without
executing user code and emits textual MLIR. The C API accepts that MLIR,
validates it, emits reflection, and invokes an available target pipeline. It
does not embed CPython.

### Frontend cache

Completed frontend requests are cached by the immutable
`FrontendCompileRequest`, including source path, entry, the canonical typed
specialization key, ordinary captured constants,
annotation-static Tensor shapes and TensorView constraints, and workgroup size.
Concrete dynamic TensorView shape, stride, offset, and extent are invocation
data and never enter frontend cache identity. Static branch and `When`
evaluation is derived from the typed key inside the module graph; it is not a
second request representation. Each hit
rehashes every previously discovered source dependency before returning the
immutable semantic result. This keeps the hit path independent of Python AST
objects while invalidating changes to any transitive module; failed requests
are not cached. The cache applies to entry-specialized `compile_request`
operations used by runtime and pipeline compilation.

Results also persist across processes, under `frontend` in the compile cache
directory (see the stage cache below). A request names no target, so the cooks
of one declaration for every target share each result: Vulkan, DirectX and CUDA
cooks of the sand-bed continuum make the same 108 requests, and capture fell
from about 31 s to 8 s in the cooks after the first. The directory is per
build of the native libraries, the package's Python sources and the
interpreter, because an entry is pickled frontend state that only the code
that produced it can read. The key is a digest
of the request's repr, and a stored request must equal the caller's. A type
assignment's host class takes no part in that equality and cannot be imported
by another process when it comes from a Program asset module, so it is stored
without the class and a hit returns the caller's request. A hit rehashes the
dependencies as a memory hit does.

A result (`FrontendCompileResult`) holds the MLIR and what its callers read of
the entry (`FrontendEntry`): parameters, effects, storage activity, and, for a
request that plans autodiff, the TensorView access evidence VJP planning
reads. It keeps no specialized AST or typed functions. Those dominated an
entry: a world-tier `constrain` request was 68 MB pickled, 10.8 MB of it MLIR,
and unpickling the 118 hits of a 128-world CUDA cook took 28.7 s, most of it
in the garbage collector, of a 45 s capture that now takes 1 s. The full typed
model comes from `Compiler.analyze_request`, which is uncached; only tests and
diagnostics need it.

Raw-source compilation
and whole-module `compile_file(entry=None)` are uncached validation/emission
surfaces because they do not have a complete `FrontendCompileRequest`.

Project module graphs have a separate source-syntax cache keyed by the resolved
root path, selected entry, and the key's type assignments. Discovery depends on
the key only through type assignments, whose defining modules join the graph;
scalar values never change discovery. The cache retains parsed modules,
resolved imports, and dependency identity only; every load still deep-copies
its reachable definitions before applying the key and before semantic
analysis. Dependency digests guard reuse, so
different graphics stages share discovery without sharing mutable specialized
AST or typed records.

A source file is parsed once per process (`source_files.parsed_source`), keyed
by its resolved path and checked against its text digest on every use. The
module graph and the Kernel loader both read that tree, and the graph clones it
before rewriting a module, because the tree is shared. Each parsing it
separately cost 3.8 s of the 128-world capture.

Specialization values are substituted, static branches pruned, and `When`
parameters removed by the module graph (`module_graph._Specializer`), per
`specs/language/contract.md` sections 6.2 and 6.3. The module graph is also the
only place a key is checked against declarations. Hosts (`Kernel`, `Pipeline`,
Program capture) pass keys through unchecked: only the graph knows which
declarations an entry reaches, and an earlier Kernel pre-check that required
every loaded non-Boolean specialization rejected valid keys once type values
brought more modules into the graph.

A Struct is emitted under its declared class name from every module, while
other imported definitions keep the `__vernon_<module>__` prefix. Host Values,
`concrete_type_from_annotation`, reflection, and manifests name a Struct by
its class, and the prefixed name made every imported Struct unbindable from
the host; the graph instead rejects two reachable Structs with one name.

A VJP over a Kernel keeps its `wrt` and `outputs` selections unexpanded and
expands params roots per specialization key
(`ProgramExpression.transform_for`), because a type specialization decides
which params class, and therefore which leaves, a parameter has.
Annotation-static shape-constraint and captured-constant substitution lives in
`frontend.specialization`. It consumes only the immutable compile request and
project source, before inference, and does not select operations or result
types. Typed analysis remains the sole source of those semantic decisions.

Module-level MLIR serialization lives in `frontend.emission`. It owns module
attributes, Struct ABI declarations, deterministic function ordering, and
syntax rejection at the module boundary. Function body lowering is supplied as
a callback over already typed functions, keeping project orchestration and
module text assembly independent.

Lowering-only records (`Value`, `ViewLayout`, function signatures, and module
context) live in `frontend.lowering_types`; they are not semantic types or
cache identity. TensorView physical index/store emission lives in
`frontend.storage_lowering`, while texture sampling and size-query emission
lives in `frontend.resource_lowering`. Both consume typed Values through a
narrow emitter protocol and do not redo inference.

Numeric operations and literals, aggregate construction, and expression-level
structured control flow live in `frontend.numeric_lowering`,
`frontend.aggregate_lowering`, and `frontend.control_flow_lowering`. These
modules consume the typed-expression model through narrow emitter protocols;
they own operation selection and serialization, not inference.

Statement-level branch and termination lowering is also owned by
`frontend.control_flow_lowering`; `frontend.loop_lowering` owns range and while
loop serialization, including carried break, continue, and nested-return
state. Loop lowering consumes the analyzed branch merges and loop depth rather
than rediscovering assignments from syntax.

`frontend.compiler` owns project preparation, declaration collection, request
caching, and module orchestration. `frontend.lowering` contains function-body
coordination only. Runtime workgroup size is applied to the selected compute
entry during that orchestration, so every `FrontendCompileRequest` field that
participates in cache identity also participates in emitted semantics.

Resource reads are represented by structured `ResourceEffect` records carrying
the operation, resource parameter owner, and legal entry stages. They remain
distinct from Storage regions while contributing to the coarse read/pure
summary, propagate through ordinary helper calls, and are validated once a
concrete entry stage is known; lowering and diagnostics do not infer Resource
effects from operation-name fallbacks.

### Unified compilation surfaces

There is one Python AST-to-MLIR frontend (`FrontendCompileRequest`) and one
native compiler implementation behind the stable C API. Interactive
`Kernel`/`Pipeline`, the owning `_native.CompiledProgram`, `vernon-compile`,
and the target `vernon-cook-program` tool must pass the same specialized MLIR
and target options to that C API; none may carry an independent lowering or
reflection path.

`compile_file` accepts one canonical `tuple[SpecializationAssignment, ...]`,
with or without a selected entry. The module graph resolves every
specialization reference to its declaration, so assignments are keyed by public
specialization name only and no source-name binding is needed.
`vernon-compile-python` exposes the same input as repeatable
`--specialization NAME:TYPE=VALUE` options, where `TYPE` is `bool`, `i32`,
`u32`, `f32`, or `f64`, or `NAME:type=IDENTITY` with a canonical type
identity. There is no parallel `features=` or `--feature` compile surface.

`vernon-compile` is a compatibility and file-packaging shell over the C API,
not an internal compiler service. Python runtime and cooker code must never
invoke it as a subprocess. It may write raw compiler artifacts and reflection;
the removed `--compute-bundle` option and `compute.json` format are not
pipeline packaging surfaces.

Compilation stops at owned artifacts, reflection, and optional CPU JIT entry
points. Creating a runtime context, loading a pipeline, and dispatching work
are separate execution operations. Offline compilation and cooking therefore
must not create CPU, CUDA, Vulkan, or OpenGL runtime contexts. The CPU JIT is
in-process reference execution only: an entry pointer remains valid for the
lifetime of its owning compile result, and a loaded runtime kernel retains
that result. Relocatable objects remain the persistent CPU format.

Native stage compilation is a pure function of the entry, the target spec, the
graphics binding layout and the stage MLIR, so `_program_assets/stage_cache.py`
caches it under the sha256 of those inputs. A CPU spec that leaves the triple or
the processor to the machine (`processor="native"`, what a process compiles for
itself) also keys the host's triple or its CPU name and features, so a
directory shared with or moved to another machine never runs objects built
for an instruction set it lacks. A process keeps up to 1024 results
in memory and Programs share them, because compile results are read-only. The
disk caches (`_compile_cache.py`) live in the platform cache directory
(`%LOCALAPPDATA%`, `~/Library/Caches` or `$XDG_CACHE_HOME`) under `vernon_dsl`,
or under `VERNON_DSL_COMPILE_CACHE`, which also turns them off with `0`, `off`,
`false` or `no`; `Kernel.clear_cache` empties the memory. Stages are under
`stages`, in a subdirectory per native build named by the size and mtime of the
package's native libraries plus the compiler-contract and Program versions. A
new build of the same package prunes its older directories, so a rebuilt
compiler never loads artifacts it did not produce. An entry holds canonical
reflection and the artifacts. Entries are written to a temporary file and
renamed, so concurrent processes see either a whole entry or none, and an
unreadable entry is recompiled. A hit rebuilds the
compile result through `vernonCompilerLoadCompiled`. For a CPU stage whose
triple is the host's, this JITs the stored object, so loaded stages execute in
process like fresh ones. The JIT is skipped when the object needs a runtime
helper this build does not register.

A Program variant lowers all of its requests before it compiles any stage, and
the stages neither cache holds compile in one native batch
(`_compile_program_results`). Workers each own a `Compiler`, so an MLIR
context is never shared across threads, and they run without the GIL. A batch
runs `VERNON_DSL_COMPILE_JOBS` workers (default: one per hardware thread);
`VERNON_PROGRAM_COOK_JOBS` sets it for CMake cooks, so that a build running
several cooks at once does not oversubscribe the CPU. The batch takes as long
as its longest stage, so one very large stage still bounds a cook. Results come
back in module order, and a failed stage fails the variant as a serial compile
would. The cook profile records each miss's own compile time, so the misses'
sum can exceed the `stage_compile` phase that ran them together.

Stage cache identity is derived from the semantic module ID, entry, stage,
target options, reflected dependencies and interface, and exact artifact
digest. ProgramAsset serialization is deliberately excluded: changing
asset packaging without changing the specialized program must not create a
different stage. Frontend specialization caches include source dependency
hashes, the canonical typed specialization key, captured constants,
annotation-static shape constraints, and workgroup size. Cache hits must
preserve byte-identical artifacts and canonical reflection; content changes
must invalidate the corresponding key.

## Program Asset declarations

A persistent executable is declared by one module-level
`program_asset(...)` assignment beside its entry functions. The cooker
evaluates the declaring module on the host to obtain the typed declaration;
the entry functions it names are still compiled from source through the module
graph, which never executes DSL modules. `ProgramAsset` applies equally to
compute and graphics pipelines.

`program=` accepts one of these executable source forms:

- one `@kernel` entry, which defines a compute Kernel program;
- one `vd.pipeline(...)` graphics pipeline;
- one initialized `Module`;
- one explicit Program transform such as VJP.

All forms lower to the same typed Program IR. A standalone compute kernel or
graphics pipeline is a one-node Program; a Module differs only in node count.

```python
FAST_PATH = vd.feature("FAST_PATH")
SKIN = vd.feature("SKIN")

compute_asset = vd.program_asset(
    id="pipeline/simulate",
    program=simulate_kernel,
    variants=({}, {FAST_PATH: True}),
)

graphics_asset = vd.program_asset(
    id="pipeline/mesh",
    program=vd.pipeline(mesh_vertex, mesh_fragment),
    variants=({}, {SKIN: True}),
)
```

Kernel is compute-only and `vd.pipeline(...)` is graphics-only. An initialized
Module may compose compute and graphics Nodes.

Every graphics entry carries its stage kind through its decorator. Argument
position does not infer stage kind. A target-independent stage registry and
topology rules validate the set and ordering. The current registry accepts
`vertex -> fragment`; future tessellation, task, mesh, or other graphics stages
can use the same mechanism without changing Program
structure. Unknown stages, duplicate singleton stages, invalid ordering, and
incompatible stage families are program-validation errors. Stage topology is
part of `COMPILER_CONTRACT_VERSION` and frontend semantic identity. Stage
additions use the Program portable `stages` contract map; each variant stores
the implementing target artifact directly at
`artifact_system.artifacts[stage]`. Implementations must conform to the frozen
contract for the active release line. A future incompatible topology change requires a
separately approved contract cut; implementation work must not bump the
contract automatically.

`variants=` explicitly enumerates every accepted canonical specialization
combination, preventing implicit powerset growth. It contains at least one
mapping from `vd.specialization(...)` or `vd.feature(...)` declarations, local
or imported, to typed values: scalars, or a class or scalar type for `vd.type`.
The static lint resolves each key and type value through the source module
graph, the same resolution compilation uses, so an asset may name a
specialization its template declares without importing the template's
content. Host evaluation of a declaration
(`load_program_asset_declaration`) resolves absolute imports against the
roots the module graph searches, the declaring file's directory and then the
project root, whatever the caller's `sys.path` holds; otherwise a declaration
importable as a package module could not import its sibling modules.

Each resulting key is sorted by specialization name, contains no duplicate
name, and the list contains no duplicate key. `{}` is
the empty specialization key, not an implicit fallback. Stage compilation
remains cached per entry and specialization key, so unchanged artifacts are
content-addressed and shared across variants.

Target architecture and target options are cooker inputs, not ProgramAsset
source fields. A compute ProgramAsset accepts a compute target; a graphics
ProgramAsset accepts a graphics target. The same backend-independent
ProgramAsset may be cooked separately for multiple targets. Target and options
participate in artifact and cache identity and are recorded in the resulting
manifest, but do not alter backend-independent program semantic identity.

A build learns what a cook read from the depfile the cooker writes
(`--depfile`). It lists the Python modules the cooking process imported from
outside the interpreter's installation and the DSL sources the frontend
compiled, so a build re-cooks a Program when a source it reaches changes rather
than when any file of its package does. Data files a declaration opens are not
listed; the build names them (`vernon_add_program_asset(DEPENDS ...)`).
`vernon_add_program_asset(AFTER ...)` orders the other targets' cooks of a
declaration after the first one, so they load its frontend results from the
compile cache instead of compiling the same requests at the same time.

The legacy stage-specific
`program_asset(compute=..., vertex=..., fragment=..., targets=...)` signature
is rejected.

## Host orchestration boundary

Program semantic topology, attachment operations, resource transitions, and
forward/backward/residual AD topology belong to typed Program IR. A linked
schedule consumes the resolved static graph and owns hazards,
barriers, render-scope fusion, scheduling, and submission; it does not define a
parallel deployment or AD topology. The target Program contract contains only
static compute and graphics DAG nodes. Transfer and deployment control-flow
nodes are excluded; structured control flow inside a compute implementation
remains Kernel IR.

Texture parameter constraints are queried through a separate `struct_size`-
versioned runtime view so `VernonProgramParameterView` remains ABI-stable.
The current Program contract records the required texture dimension; format remains
unconstrained.

A target is reported as available only after its complete lowering and
artifact generation pipeline is registered. An IR-only prototype must return
`VERNON_STATUS_UNSUPPORTED_TARGET`. Source artifacts are valid terminal
compiler products: Metal availability means MSL generation works. DirectX
availability means SPIRV-Cross HLSL generation and pinned DXC compilation both
work, producing a validated DXIL container. SPIRV-Cross builds a struct or
array value as an initializer list, which HLSL accepts only in a declaration,
and it declares a value that leaves its block ahead of that block and assigns
it there. So the DirectX path first reads composites built only to be read
through their members, then builds each remaining struct or array that leaves
its block in a function variable, member by member, and loads it; SPIRV-Cross
stays unpatched. Compiler target availability is
distinct from Runtime availability: cooked MSL is consumed by the stable Metal
compute and offscreen graphics Runtime on supported Apple Silicon Macs.

## CPU resource ABI

CPU shader execution receives plain ABI input/output structures plus an
explicit callback table for texture sampling and queries. It executes shader
entry functions for reference testing; it is not a software rasterizer.

CPU kernel bodies lower through the registered in-process
`vernon-cpu-pipeline`: Vernon value tensors become unrestricted static MLIR
vectors, resources become memrefs or integer handles, SCF becomes control
flow, and the standard MLIR conversion interfaces produce LLVM dialect IR.
`translateModuleToLLVMIR` then creates the target LLVM module. LLVM
`TargetMachine` emits a relocatable object for the requested triple. This
avoids a second hand-written implementation of arithmetic, vector, math, and
SCF semantics.

The external `__vernon_cpu_<module-hash>_<entry>` ABI remains a dedicated
LLVM-only component. The module hash prevents symbol collisions when many
objects are statically linked into one game. Every exported CPU entry accepts a
`VernonCpuInvocation` whose argument is exactly one checked
`VernonCpuRange`; scalar-entry compatibility dispatch is not supported. The
wrapper rejects a stale descriptor size, empty or out-of-bounds lane interval,
zero or overflowing grid/workgroup extent, out-of-range group coordinate, and
undersized or null common/per-invocation frames before entering the lane loop.
The LLVM `StructLayout` for the generated descriptor is checked against the
host C layout during compilation.

The generated wrapper loops directly over one contiguous workgroup-linear lane
interval. It derives local, workgroup, and global IDs in compiled code, selects
either common packed frames or flattened-global per-invocation frame tables,
unpacks direct values, constructs the internal memref arguments, and appends
the texture callback table. There is no runtime per-lane callback or indirect
kernel-entry call inside the loop. The private texture helper owns
callback-table layout knowledge; generic Vernon conversion patterns do not.
Internal entry functions and memref descriptors are never exported.

Barrier-free entries are one complete range phase. If an entry contains a
validated workgroup barrier, the ABI wrapper clones its lowered function into
an LLVM coroutine before the standard `-O2` pipeline. Barrier calls become
suspension points, and values live across a barrier are spilled by coroutine
lowering into lane-owned frame storage obtained from
`vernonCpuLaneAddress`. A final suspend distinguishes lane completion from a
barrier yield. Frames use a reserved lane-allocation site; allocation overflow
or failure returns an internal error rather than dereferencing a null frame.
The scheduler owns one coroutine-handle slot per lane, zeroed for every
workgroup and passed in the range descriptor (`lane_coroutines`). Phase 0 sets
up each lane's packed arguments and builtins and creates its coroutine; a later
phase only loads the lane's handle and resumes it, since the frame already
holds what the lane started with. A barrier therefore costs a resume per lane
whatever the entry's argument count, with no runtime call or lock; a null
handle past phase 0 is an internal error. The runtime advances a workgroup only
when every range reports the same barrier site or every lane completes.

An entry with workgroup storage begins with a preflight that allocates it and,
when the entry has barriers, ends in its own barrier, the coroutine's first
suspend. The rest of the body runs under the preflight's success. LLVM's
coroutine split breaks an alloca that follows a suspend point ("does not
dominate all uses"), so static stack slots stay in the entry block ahead of
the preflight: private arrays of promoted local Tensors, with their constant
sizes.

Relocatable objects are the canonical persistent CPU artifact. Desktop Python
uses LLJIT to load the same host object directly for immediate execution.
Vernon desktop/mobile builds link target objects into the application and
register their exported wrappers;
the lightweight Runtime never embeds an object linker. Initial cross-target
support covers the compiler host and iOS arm64 Mach-O.

On Windows the LLJIT links COFF objects with RuntimeDyld, whose image-relative
relocations (the unwind tables) and RIP-relative ones need all of an object's
sections within 2 GB of each other. LLVM's default `SectionMemoryManager` maps
code, read-only and read-write sections separately, and once a process has
held several gigabytes those mappings land far apart: the next object aborts
on an image-relative overflow, or runs with a silently truncated RIP-relative
address. So COFF objects load through a memory manager that reserves one
block per object, laid out code, read-only data, read-write data, from
RuntimeDyld's total sizes. JITLink, which allocates one slab per object, is
not used for COFF because LLJIT does not yet default to it there.

## Target routing invariant

The common typed MLIR is the last shared representation. Backend routing is:

```text
Graphics DSL -> Vernon graphics IR -> SPIR-V
                                  |-> Vulkan consumes SPIR-V directly
                                  |-> SPIRV-Cross -> GLSL for OpenGL/OpenGL ES
                                  |-> SPIRV-Cross -> MSL for Metal
                                  `-> SPIRV-Cross -> HLSL -> DXC -> DXIL for DirectX

Compute DSL -> MLIR GPU dialect
                            |-> SPIR-V for Vulkan compute
                            |-> NVVM -> NVPTX/PTX for CUDA
                            `-> standard MLIR -> LLVM for CPU reference
```

SPIR-V is canonical for graphics and Vulkan compute, but it is not the
universal compute backend. CUDA must not be routed through SPIR-V. The project
must not maintain independent GLSL, MSL, or HLSL emitters; those languages are
produced through SPIRV-Cross, with target capability validation before
translation. AMD/ROCDL remains future work rather than a registered target.

### Static Tensor GPU value ABI

Scalar-element, positive-shape static Tensor Values use target-native SPIR-V
scalars, 2-4 component vectors, and 2-4 by 2-4 column-major matrices where
legal. Every other shape is represented by one row-major array of all its
elements, never by arrays of arrays: GLSL below 4.30 and ESSL below 3.10 have
none, and `GL_ARB_arrays_of_arrays` is absent on macOS OpenGL 4.1. SPIRV-Cross
`flatten_multidimensional_arrays` was rejected because it cannot flatten nested
array constructors or access chains that stop at an inner array. The flat
array keeps every std140 offset, since each std140 dimension stride is the
next stride times its extent; lowering rejects any layout where that fails.
Those arrays use the conservative 16-byte array alignment accepted by Vulkan
uniform buffers; compute inline-value buffers use the same reflected padding
instead of defining a second host layout. Reflection records dtype, logical
shape, physical size/alignment, every byte stride, matrix stride/order when
native, and the proposed interface storage class. This physical metadata is an
ABI description and does not alter Tensor semantic identity.

Graphics lowering supports constants, construction, splats, extraction, and
elementwise arithmetic over that representation. Each stage has a conservative
128-byte inline-uniform budget. Unbound values that exceed that budget, use
arrays (any Tensor other than a scalar, a 1-4 element vector, or a 2-4 by 2-4
f32 matrix, which are the only shapes OpenGL can upload as native uniforms), or
are Struct, Tuple, or Tensor aggregates receive
deterministic internal set-zero bindings and lower as uniform blocks; native
scalar and vector values within the budget remain push constants or
target-native inline uniforms. Aggregates always spill because OpenGL, OpenGL
ES, and Metal have no native inline aggregate uniform, and one policy for every
target keeps reflection target-independent. Elementwise operations on native matrices lower
per column vector and reconstruct the matrix; they are distinct from `matmul`.

Compiler reflection is the only source of descriptor `(set, binding)` records.
Cooking never invents missing bindings. Current `PROGRAM_VERSION` manifests
retain sampler-to-texture provenance, and Runtime validates duplicate descriptors, stage
visibility, and sampler resolution before preparing provider state. OpenGL
accepts descriptor set zero and rejects other sets before provider mutation;
its Provider path binds textures, samplers, UBOs, SSBOs, vertex buffers, and
native uniforms exclusively from reflected records. OpenGL native uniforms
accept f32 scalar/vector/matrix values and i32/u32 scalar/vector values; the
reflected dtype is preserved in the Provider layout so upload selects the
matching `glUniform*` family.

Numeric Tensor elementwise arithmetic follows NumPy trailing-dimension
broadcasting while retaining Vernon's safe dtype-promotion rules and positive
static extents. `matmul` follows NumPy's 1D promotion/removal rules and
broadcasts all leading batch dimensions: `(K) @ (K)` is scalar, `(K) @
(..., K, N)` is `(..., N)`, `(..., M, K) @ (K)` is `(..., M)`, and matrix or
batched operands produce `broadcast(batch_l, batch_r) + (M, N)`. Core
dimensions must match, so `(4, 4, 4) @ (4, 2, 2)` is invalid while `(4, 4, 4)
@ (4, 4, 2)` is valid. One canonical static-shape plan drives frontend
inference and target lowering; physical vector, matrix, or aggregate choices
must not change these logical semantics.

SPIR-V compute lowers each static Tensor-by-value argument to one read-only
descriptor-backed scalar buffer in the same flattened source-argument binding
order used by Runtime. The kernel prologue reconstructs the logical Tensor
using reflected physical byte strides, including the conservative 16-byte
matrix-column stride used by host packing. Vulkan, DirectX, OpenGL, OpenGL ES, and
Metal therefore share one binding and packing contract. CUDA does not use
SPIR-V: it lowers each static Tensor-by-value argument to one NVVM kernel
parameter. Ranked numeric fields use LLVM arrays rather than target-native
vectors so the recursive struct/tuple/Tensor layout remains identical to the
canonical host bytes. Reflection records the CUDA parameter size, alignment,
and row-major byte strides, and Runtime packs host Tensor storage against that
profile before `cuLaunchKernel`. The CUDA prologue reloads the argument with
those row-major strides, never the std430 ones, whose native matrices are
column-major.

The SPIR-V path uses vectors only for 2-4 components and reconstructs larger or
one-element Values as SPIR-V composites. The Vulkan adapter maps compute inline
values to storage-buffer descriptors consistently during layout creation and
descriptor updates.

GLSL language versions belong to the OpenGL target options, not to a shared
compile-options bag or backend constants. An omitted version selects the target
default; OpenGL and OpenGL ES callers may request a specific version through
their typed C API union member or `--opengl-version`.

Every compile surface uses the same target-discriminated vocabulary:

- CPU: `triple`, `processor`, and ordered `features`
- OpenGL/OpenGL ES: `version`
- Metal: `platform`
- DirectX: `shader_model`
- Vulkan/CUDA: no configurable target options

The C API represents these as `VernonCompileOptions.target` plus the matching
`as.*` union member. Python exposes one frozen dataclass per target. Reflection
and ProgramAssets serialize the same model as
`{"kind": <target>, "options": {...}}`; emitted language and minimum-OS
metadata are output facts, not compile options.

HLSL Shader Model is likewise a compile option and is valid only for DirectX.
The C API DirectX union member and cooker encode it as major times ten plus minor (`60` for
Shader Model 6.0), defaulting to `60` and rejecting older models. It
participates in artifact identity and is recorded in compiler reflection and
the ProgramAsset target spec. Builds use a pinned, hash-verified official DXC
redistributable so developer and CI artifacts share the same compiler.
`VERNON_DXC_EXECUTABLE` remains an explicit override for offline and managed
toolchains. The cooker strips debug/reflection data for deterministic runtime
DXIL, while `VernonRuntime` never links or loads DXC.

## Shader function kinds

Every DSL function has exactly one explicit kind. The currently implemented
entry decorators are `@kernel`, `@vertex`, and `@fragment`; `@func` declares a
private, stage-polymorphic helper. Future graphics entry decorators register a
stage kind and topology constraints under `COMPILER_CONTRACT_VERSION` rather
than changing ProgramAsset syntax. The module graph preserves helper
dependency hashes, rejects recursion and calls to entries, and the normal
per-stage compiler validation checks an inlined helper's operations against
each reachable stage. Requiring `@func` avoids silently treating unrelated
host utilities as shader code and gives interactive and cooked compilation the
same call-graph rules.

## Type inference

Scalar promotion is a small lattice with `f16 < f32 < f64`; signed and
unsigned 32-bit integers may promote to a floating type but have no implicit
common integer type. This avoids target-dependent integer behavior while
allowing ordinary Python literals in floating expressions. Integer `/` first
promotes to at least `f32`, matching Python true division.

Unannotated `@func` helpers are monomorphized by qualified function, concrete
argument types, and enabled features. Symbols include a stable digest of that
key. Entry ABI functions remain annotated. The frontend performs this typing
before MLIR emission so lowering consumes concrete types and does not make
call-site-dependent inference decisions.

The typed semantic model records lvalues, branch merges, effects, and
termination. Phase 5B early return, `break`, `continue`, and dynamic `range`
are implemented under the current `COMPILER_CONTRACT_VERSION`. This boundary
keeps later autodiff control-flow rules from changing expression typing or
helper specialization.

## Cross-stage GLSL interface names

SPIR-V locations are the canonical linkage between adjacent graphics stages.
SPIRV-Cross normally derives GLSL identifiers from each entry point, but Vernon
compiles interactive pipeline stages separately and GLSL 3.30 links varyings
by identifier. Vernon therefore uses the sanitized source-derived vertex
output name for both sides of each located varying. Other interfaces retain
their source names; module-wide SPIR-V symbol collisions receive a deterministic
stage suffix. This preserves location-based linkage without discarding author
names or requiring GLSL 4.30 varying-location qualifiers.

## Cross-stage HLSL signatures

D3D12 links a pixel shader's input signature to the vertex shader's output
signature by register. A pixel input must sit in the register the matching
vertex output does. SPIRV-Cross puts `SV_Position` after the varyings on both
sides. A fragment that declares fewer varyings than its vertex stage writes,
and also reads the position, would then hold `SV_Position` in a varying's
register, and pipeline creation fails with `E_INVALIDARG`.

The stages compile separately, so neither side can copy the other's varyings.
Instead the HLSL interface structs are rewritten so both signatures start with
`SV_Position`. The pixel shader declares it even when it reads no position.
Fragment varyings are always a location prefix of the vertex outputs, so the
pixel signature is then a register prefix of the vertex signature for every
pair the language accepts. Rewriting the emitted struct keeps SPIRV-Cross
unpatched.

Unbound graphics uniforms use target-specific SPIR-V interfaces. Vulkan packs
them into one aligned push-constant block per module role within the graphics
StageArtifact, while OpenGL, OpenGL ES,
and Metal represent each value as a separately named `UniformConstant` so
SPIRV-Cross preserves plain source-level uniforms. Explicitly descriptor-bound
uniforms remain `Uniform` blocks.

The OpenGL native-inline uniform path must not wrap each value in a one-member
`Block` struct. The required interface is the original source path, for example
`uniform mat4 projection`. Values selected by the deterministic spill policy
are the exception: they use a reflected uniform-buffer binding and SPIRV-Cross
may address the block member as `model._m0`, which Runtime derives from the same
reflection. Regression coverage checks both native-inline names and spilled
block names while retaining Vulkan packed push-constant coverage.

A Struct or Tuple Value crossing a `Uniform` block, the push-constant block, or
an aggregate Tensor storage-buffer element is emitted as its scalar leaves, one
top-level member each, at the planned physical offsets. A graphics field read
of a block-wrapped uniform loads only that field's leaves from the block and
rebuilds them with the same row-major leaf order as `flattenComposite`; the
entry prologue rebuilds the whole Value only when some use needs it whole, and
a field read is not materialized when every use reads through it into the
block. A nested SPIR-V struct cannot carry the canonical
layout portably: canonical Struct placement is dense (a `mat4` may follow an
`f32` at offset 4), which neither std140, std430, nor HLSL `packoffset` can
express for a nested member. A scalar at any 4-byte-aligned offset is valid in
every target, so the physical layout stays the one Runtime already packs. The
MLIR SPIR-V serializer also decorates every struct reachable from these
pointers as `Block`, which makes SPIRV-Cross omit nested GLSL declarations, so
scalarizing removes that failure mode as well.

In a `Uniform` or push-constant block, a Tensor leaf of 32-bit scalars whose
elements are a whole number of 4-vectors and start on a 16-byte boundary is
one top-level 4-vector member, or one array of them with stride 16, instead of
one member per element. Its bytes and every other leaf's offsets are
unchanged, so Runtime packing does not depend on the choice. A runtime-indexed
graphics `tensor.extract` whose Tensor is such a leaf, reached from the
stage-entry argument through Struct or Tuple field reads, is one access chain
into the block (`block.leaf[i / 4][i % 4]`) rather than a read of a rebuilt
Value; a constant-indexed one reads its member from any leaf. std140
cannot index a scalar run in place: its scalar-array stride is 16, which would
change the canonical layout. Storage-buffer records stay scalar, because their
loads always read whole records.

Any other runtime-indexed graphics `tensor.extract` of a Value reads a
4-vector with `OpVectorExtractDynamic` and an array or matrix through a
function-local variable that holds the Value: SPIR-V can index composites in
place only through a pointer. Each extract stores the Value again, as glslang
does for an indexed rvalue array; driver compilers drop the copy. A select
chain over every element, the earlier lowering, cost one compare and select per
element on each read. Compute lowering through the GPU dialect follows the
same rule for register Values: a vector is read with a dynamic
`vector.extract`, and a SPIR-V array with a `Function` variable or an LLVM
array with an `alloca`, allocated once in the entry block. CPU lowering reads
aggregate Tensors through the same `alloca`.

The GLSL identifier of a non-varying interface is the source name with every
character outside `[A-Za-z0-9_]` replaced by `_` and a leading `_` added when
it does not start with a letter or `_`, so params leaf
`material.albedo` becomes `material_albedo`. The OpenGL-family Runtime binds
named uniforms and textures by that identifier, and both sides call
`runtime/interface_names.h` so the spelling has one definition.

Value-yielding graphics `scf.if` lowers to a structured SPIR-V selection with
explicit header, branch, and merge blocks. Function-local result slots carry
yielded values across the merge, matching MLIR's standard SCF-to-SPIR-V
strategy while allowing nested straight-line selection regions.

## Sampled-resource provenance

Reflection analyzes an inlined clone of validated typed MLIR, leaving the
canonical reflected artifact and module hash unchanged. A forward fixed-point
analysis traces texture and sampler values through casts, selects, SCF
conditionals and loop-carried arguments, and supported CFG branches back to
entry arguments. Unresolved provenance is invalid instead of producing
incomplete runtime metadata.

Sampler reflection is a relation from one sampler argument to every sampled
texture descriptor binding it can reach. OpenGL binds that sampler object to
each corresponding texture unit, and Vulkan writes it into each corresponding
combined-image descriptor. The current SPIR-V representation stores the
sampled image at the texture binding and does not dynamically select a sampler;
therefore one texture binding reaching multiple sampler entry arguments is
rejected during reflection. Each pair copies the set and binding of its
texture's own reflected row instead of restating them, so pairs follow the
stage's numbering: declared bindings in graphics, flattened argument bindings
in compute.

### Compute bindings

Kernel Resources bind in argument order: the frontend emits set 0 and the
argument index, validation rejects any other pair on a compute Resource, and
`VernonToGPU` flattens each argument's storage leaves into consecutive
interface ABI bindings. The frontend rejects `resource(...)`, and
`uniform(...)` with a set or binding, on Kernel parameters and params leaves.
Kernel placement by `set`, which gives each set's by-value leaves one
carrier instead of the single argument-order carrier of set 0, is
[`../../proposals/program/group_partitions.md`](../../proposals/program/group_partitions.md).

### Compute sampling

A compute `texture_sample` always takes an explicit LOD and lowers to
`OpImageSampleExplicitLod`, because compute has no implicit derivatives. The
sampler stays a kernel argument through GPU lowering, because the
`texture_sample` verifier needs it as an operand. It therefore takes a
flattened binding index and leaves a gap, as a graphics sampler occupies its
declared binding. `VernonToGPU` assigns explicit interface ABI bindings, so
removing the argument later renumbers nothing.

The sampler has no SPIR-V value. Upstream `gpu.func` conversion is one-to-one
per argument and replaces the sampler type with a placeholder, so
`vernon-convert-gpu-to-spirv` marks sampler arguments from their type before
conversion and erases them afterwards. The mark is private to that pass. A
public attribute set by `VernonToGPU` was rejected: it restated the type and
made the GPU lowering depend on the SPIR-V combined image-sampler model.
Before marking, the pass rejects what compute cannot express: a sampler used
other than as the sampler operand of `texture_sample`, `texture_sample`
without a LOD, and any other operation on a sampled Texture, such as
`texture_load` or `texture_size`.
Graphics and compute lowering build sampled-image types, samples and fetches
with the same helpers (`VernonSpirvImageFormat.h`), so the two paths cannot
disagree on image operands. A storage image of a `sint` format has a signed
`i32` sampled type, because SPIRV-Cross rejects a signed image format over
an unsigned sampled type. The Vernon texel stays signless, and each read and
write bitcasts it, since a SPIR-V texel must match the sampled type exactly.

Image Storage usage and `sample_result_class` come from endpoint requirements
that the compute and graphics stage builders plan with one function, so a
sampled compute Texture requires `sampled` usage and its result class exactly
as a fragment one does.

### Generated graphics inputs

Parameterless graphics builtins are source-level intrinsics but become
generated entry inputs, so stage validation and SPIR-V interface lowering use
the same path as explicitly annotated inputs. Generated inputs carry
`vernon.implicit` metadata and deterministic source names. `resolution()` is a
generated viewport uniform; fragment/vertex hardware values use SPIR-V builtin
decorations.
Deployment reflection normalizes these generated inputs to StageArtifact
`system` endpoints. They do not become Program Parameters or Values.

Raw `builtin(...)` annotations use the same closed stage/direction/type
contracts as generated inputs. In particular, graphics IDs are `u32`,
fragment coordinates and vertex position are `Vector[f32, 4]`, and compute IDs
are `Vector[u32, 3]`; unknown builtin spellings are rejected by the frontend.

An implicit `texture_sample` receives a generated sampler resource at a free
descriptor binding. The normal sampled-resource provenance analysis still
associates it with the sampled texture binding, preserving the explicit
sampler ABI and reflection model.

`texture_sample_bias` is its own intrinsic rather than a flag on
`texture_sample`, whose four-operand form already means an explicit LOD: a
pass that knows only `texture_sample` then rejects the biased sample as an
unknown operation instead of reading the bias as a level. It lowers to
`OpImageSampleImplicitLod` with the `Bias` image operand, which SPIRV-Cross
carries to every graphics target. A sampler bias would not serve: Metal,
OpenGL ES and WebGPU samplers have no LOD bias state.

`texture_size` is a native image query and never creates an external parameter.
The pinned MLIR SPIR-V dialect lacks `OpImageQuerySizeLod`, so lowering emits a
verified `spirv.Image` plus adjacent uniquely marked scalar/vector operations.
It also records the expected query count on the SPIR-V module. The compiler
validates marker operands, SSA IDs, and that count before materializing
`OpImageQuerySizeLod` in the serialized binary; any mismatch fails compilation.
SPIRV-Cross therefore receives the target instruction and emits `textureSize`.

## Power operator

`base ** exponent` is the operator spelling of the floating-point `pow`
intrinsic and accepts literal or dynamic exponents. CUDA compiler builds embed
NVIDIA's redistributable `libdevice.10.bc` into MLIR's NVVM target support, so
generated PTX has no end-user CUDA Toolkit dependency. Integer literals inherit
the floating-point type of the other operand.

## Unsigned multiply overflow checks

SPIR-V-derived GPU targets (Vulkan, DirectX, OpenGL, OpenGL ES, Metal) run
`vernon-lower-mul-overflow-checks` on each `gpu.module` before SPIR-V
conversion, ahead of floor-division expansion. It rewrites unsigned and signed
(truncating or floor) `(a * b) / a == b` and unsigned
`b <= UMAX / a` (with their negations and commuted forms) into a division-free
high-word test on half-width limbs; the signed form tests `|a| * |b|` against
`SMAX` or `SMAX + 1`. NVIDIA's D3D12 and Vulkan compilers (driver 32.0.16.1088)
fail pipeline creation on these idioms (D3D12 once `a` is provably nonzero,
Vulkan unconditionally), and Vernon cannot depend on a driver fix. The rewrite
is exact wherever the original is defined; `a == 0` and signed `SMIN / -1` are
undefined, so any result is a valid refinement. CUDA and CPU keep the idiom
because LLVM recognizes it as a multiply-with-overflow check.

## Narrowing truncations on OpenGL

NVIDIA's OpenGL compiler (driver 610.88, also for GLES) narrows an unsigned
truncation to 8 or 16 bits and then drops it when its range analysis takes the
operand to fit already, which it gets wrong after a product of masked operands
or a floor division: `((a & 1023) * (b & 1023)) & 65535` yields the whole
product. `& 0xFF`, `& 0xFFFF`, `% 256`, `% 65536` and `(x << 16) >> 16` all
fail; masks of other widths, signed truncations and the same SPIR-V through
Vulkan or D3D12 are correct. The program generator found it. The OpenGL and
GLES pipelines therefore respell those truncations as `x ^ (x & ~mask)` on the
SPIR-V module, after every folding pass, so the spelling reaches the driver.
The driver also assembles the mask from disjoint selections of one value, such
as `(x & 65534) | (x & 1)`; any tree of `|`, `^` or `+` over disjoint constant
masks whose union is `0xFF` or `0xFFFF` is respelled the same way.
`regressions/narrowing_truncations.py` holds the reproducer, and
`test_regressions.py` checks the respelling without a GPU.

## Device library small matrices

`vernon_dsl.lib._matrix` (`specs/language/device_library.md`, "Small matrices") is DSL source, not compiler
support.

- Cyclic Jacobi rather than a closed-form cubic (Smith 1961) for the symmetric eigensolve: the cubic's `acos` loses
  the eigenvectors of nearly repeated eigenvalues, which elastic energies at rest hit constantly, while Jacobi's
  rotations stay orthogonal at any spectrum and its fixed sweep count keeps the code branch-light. Numerical
  Recipes' rotation (Press et al., section 11.1) is the small-angle form, accurate where `a_pq` is tiny. Five sweeps:
  four leave a relative off-diagonal below `1e-22` in f64 over random, clustered and badly scaled inputs.
- The SVD is Irving, Teran and Fedkiw, "Invertible Finite Elements for Robust Simulation of Large Deformation"
  (SCA 2004), because FEM needs its sign convention: rotations `U` and `V`, the inversion carried by the sign of
  `sigma3`. McAdams et al.'s branch-free quaternion Jacobi (2011) targets SIMD f32 alone and gives the same
  factors. In f32 the eigenvectors of `a^T a` lose singular values below about `sqrt(eps) sigma1` (`diag(1e4, 1,
  1e-4)` returned `sigma2 = 0.27`), so two one-sided Jacobi sweeps (Hestenes 1958) on `b = a v` polish the basis
  before `u` is formed. They act on `a` itself, and from Irving's nearly orthogonal start two sweeps reach rounding.
- The library's helpers are importable into kernels because the module graph resolves `vernon_dsl.lib` as DSL source
  and follows a package's re-exports; the rest of `vernon_dsl` stays the language's own import.

## Python division semantics

`//` and `%` follow Python, because kernels are Python syntax and module-level
constant folding already evaluates them with `operator.floordiv`/`operator.mod`;
truncating kernels would disagree with their own folded constants. Signed `//`
emits `arith.floordivsi` and signed `%` emits `a - (a // b) * b`; u32 keeps
`divui`/`remui`, which already agree. Float `%` follows CPython `float_rem`:
`fmod`, plus the divisor when the signs differ, and an exact zero takes the
divisor's sign. The zero is built by masking the divisor's sign bit, since
Vulkan and D3D12 compilers may fold `select(c, -0.0, +0.0)` to one constant.
Float `//` follows numpy's `npy_divmod` rather than `floor(a / b)`, which is
off by one when `a / b` rounds up to an integer: from `r = fmod(a, b)` it
takes `(a - r) / b`, subtracts one when `r` is nonzero and its sign differs
from `b`'s, and adds one to the floor when that quotient sits more than half
above it, which absorbs the rounding error of the division.
A zero result takes the sign of `a / b`, and a zero divisor returns `a / b`.
The frontend emits it, so every backend and compiled host code share one
expansion. Integer division by zero and `SMIN // -1` are undefined.
`/=` on an integer target is rejected rather than truncated, since Python would
rebind the name to a float; `//=` is the integer spelling.

## Integer and mask builtins

MLIR integers are signless, so the frontend resolves signedness from the
declared element type: integer `min`/`max`/`clamp` lower to
`cmpi slt`/`ult` (`sgt`/`ugt`) plus `select`, a tie picking the second
operand as float `min`/`max` do, and u32 `abs` is the identity. Integer
`dot`, `cross`, and `@` stay intrinsics, and each backend picks integer or
float multiply-add. SPIR-V matrices hold floats only; the value ABI lays every
small rank-2 Tensor out column-major, so an integer matrix converts to an
array of its column vectors with the column stride as `ArrayStride`.

SPIR-V before 1.4 cannot `OpSelect` composites with a scalar condition, so
`select` with a scalar condition and Tensor values splats the condition to a
bool Tensor in the frontend. `any`/`all` lower to an `ori`/`andi` chain over
extracted elements, which every backend handles without a reduction op.

## Software half-precision and CUDA math

The CPU target with software f16 widens half-typed LLVM intrinsics (`sin`,
`exp`, `pow`, ...) to their f32 overloads with `fpext` operands and a
`fptrunc` result, before validating that no half operation remains, because
the CPU backend has no half libm. On CUDA, `llvm.cos` with `afn` lowers to
the fast approximation for f32 only; f64 `cos` goes to libdevice, since NVPTX
instruction selection crashes on an f64 `llvm.cos`. Vector `arith.remf` is
unrolled into libdevice `fmod` calls per element.

## Shift semantics

`arith.shli`, `shrui` and `shrsi` are poison for amounts at or past the bit
width, and the SPIR-V, HLSL and MSL shifts they lower to are undefined or mask
the amount. The language takes numpy's definition instead, which Python-mode
Host code already follows. An amount the width or more, or a negative one
(caught by an unsigned compare), gives 0 for a left or unsigned right shift. A
signed right shift by such an amount shifts by `width - 1`, which fills with
the sign. Each shift costs one compare and one select.

No MLIR conversion lowers `floordivsi`/`ceildivsi`/`ceildivui`, so
`vernon-expand-floor-ceil-division` runs in the CPU, CUDA, and SPIR-V
pipelines. Float `%` magnitude is the backend's `fmod`. It is exact on CPU and
CUDA (libdevice `__nv_fmodf`, called directly because the NVVM pipeline turns
`arith.remf` into an illegal `llvm.frem` before its libdevice patterns run).
Shading languages define it through approximate division (D3D12 as
`frac(x / y) * y`), so it loses precision for quotients near an integer or of
large magnitude. That definition is also NaN for a finite dividend over an
infinite divisor, and Vulkan leaves an infinite dividend, a zero divisor and
NaN operands undefined (MoltenVK returns a finite `fmod(inf, y)` on some Metal
compilers). Both SPIR-V converters therefore select C's `fmod` result for each:
the dividend over an infinite divisor, and NaN for an infinite or NaN dividend
or a zero or NaN divisor. The driver's fast-math mode is user-configurable and
may fold float compares and `OpIsInf`, so the guard classifies operands by
integer compares on their magnitude bits. CPU and CUDA keep a bare `fmod`.

## Reference interpreter

`vernon_dsl.testing.run_kernel` is the oracle that runtime tests compare
backends against (`python/tests/reference_differential.py`). It interprets the
specialized source AST with the types and operations that
`Compiler().analyze_request` records, before any lowering pass, so a bug in
lowering, MLIR or a backend cannot also produce its answer. Specialization folds
literal expressions before typing; constant folding and type analysis are the
only steps it shares with the compiler. The hand-computed acceptance oracles
anchor it there: `test_reference.py` requires it to reproduce every
`float_buffer` acceptance, and those values stay hand-written rather than
generated from the reference.

Undefined behavior raises `ReferenceViolation` instead of yielding a value:
- data races, tracked per element as the last writer, its readers, the
  workgroup and a barrier epoch;
- out-of-range indices;
- reads of unwritten workgroup memory;
- integer division by zero;
- a zero `range` step;
- a barrier that not every invocation reaches.

A workgroup's invocations run as generators that yield at each barrier, and all
of them must wait at the same barrier. Atomics apply in invocation order, so
tests compare only results that don't depend on that order. Constructs the
interpreter does not model, such as textures, graphics stages and subgroups,
raise `ReferenceUnsupported`, never an approximation. Float comparison is exact
by default; `ARITHMETIC` allows 4 ULP and `TRANSCENDENTAL` adds `2**-11`
absolute, the Vulkan bound for `sin` and `cos`.

## Metamorphic rewrites

`vernon_dsl.testing.metamorphic` rewrites a kernel's module so that its meaning
cannot change, after GraphicsFuzz and spirv-fuzz (Donaldson et al., "Automated
Testing of Graphics Shader Compilers", OOPSLA 2017). A variant must keep the
original's reference results and every backend must reproduce them; a contract
case must keep each diagnostic, frontend or native, and the construct it points
at. Rewrites work on source rather than the typed model so that
specialization, inference and lowering all see the variant. A variant is a
module file of its own, since the compiler reads kernels from files.

Each rewrite applies only where it is an identity under the contract, never
where a variant would be rejected for a reason unrelated to the bug it hunts:
- A name first bound in a block is unknown after it, so a statement is wrapped
  in `if True:` or a one-iteration loop only when later code reads no name it
  binds. Returning on every path is checked without folding constants, so a
  value-returning function's last statement stays.
- A value typed by its literals alone takes its type from its use, so it never
  moves into a temporary or helper.
- Allocation, `static` loops, `discard` and `workgroup_uniform` stay in their
  function; values computed from a texture or sampler stay, since implicit
  sampling must name an entry's own parameters. An extracted helper keeps the
  enclosing helper's decorator, so a shared function stays host-callable.
- The guard's false condition comes from a parameter (`view.shape[0] < 0`,
  `n != n`, `id[0] < 0`), never a constant the frontend could fold, and never
  from a lane id in a function with a barrier.

## Program generator

`vernon_dsl.testing.generator` generates random kernels in the manner of Csmith
(Yang et al., "Finding and Understanding Bugs in C Compilers", PLDI 2011). It
builds well-defined programs from a seeded `numpy` generator over a typed IR,
renders them as source, and judges them with the reference interpreter and the
metamorphic rewrites. Undefined behavior is ruled out by construction, not
filtered after generation:
- indices are masked;
- divisors are `(x & 7) + 1`;
- operands of `*`, `<<` and conversions are clamped or masked;
- assignments clamp to ±2^16.

So no signed value overflows, and every `f32` stays an integer below 2^24,
which every backend computes exactly whatever it contracts or flushes; results
compare bit for bit. `hypothesis` was rejected as a new dependency, and its
shrinking does not respect scoping. The reducer, in the manner of C-Reduce, works
on the IR: each step applies one edit that lowers the node count and keeps the
failure kind, and it skips any edit that would carry `break` or `continue` out of
its loop. The result is therefore 1-minimal and still a program. Literal-only
operands are avoided, because the frontend folds them before typing and the
operation would never reach the compiler.

## Robustness fuzzing

`vernon_dsl.testing.frontend_fuzz` mutates the ASTs of known-good sources (the
contract cases, the Host programs, generated kernels) instead of generating
from a grammar: a few edits of a valid program reach typing, lowering and the
native verifier, while random ASTs mostly die in the parser. Only mutants that
Python compiles are kept. The oracle accepts success or a `CompileError` located
in the source; any other exception, or a native diagnostic that points outside
the source, is a finding. Findings deduplicate on the exception type and the
innermost `vernon_dsl` frame, and a greedy statement- and expression-level
reducer minimizes them. The first runs found nine distinct bugs, now fixed and
guarded by regressions. They settled these language rules:
- integer literals outside their type, and float literals that become infinite
  at their type, are rejected; a literal argument of `u32(...)` takes that type,
  so `vd.u32(0xFFFFFFFF)` stays writable; `inf` and `nan` are emitted as bit patterns,
  because MLIR does not parse them as float literals;
- statements after a block's first `return`, `break` or `continue` are not
  typed, so every walk over a Host body goes through `reached_nodes`, and the
  emitters stop at the jump;
- Host syntax is a closed list of statement kinds, and `is` is rejected.

`compiler_c_api_fuzz_target.cpp` is a libFuzzer target over the native C API.
The first input line selects a call (validate, plan, compile for a target, load,
link, finalize) and `----` lines separate its payloads. The oracle requires a
result with a known status, and a diagnostic for every rejection.
`VERNON_STATUS_INTERNAL_ERROR` is no finding, because the backends report a
well-formed but unsupported module (no entry points, a missing capability) with
that status too. Sanitizers catch memory errors. `VERNON_ENABLE_FUZZER` builds
the target. Every build runs its replay driver over the lit modules, the checked-in
seeds, and the MLIR that the frontend emits for the contract cases and the
generated programs, so the corpus follows the language.

## VJP gradient oracle

`vernon_dsl.testing.check_vjp` judges a pullback against central differences of
the program's own primal, compiled in f64 on the CPU, rather than against a
hand-written reference that could share a derivation mistake. It checks the
full Jacobian, `pullback(u) = Jᵀ u` for a few standard-normal `u`, which is
the dot-product test over every basis direction and needs no forward-mode
derivative. The step is `1e-6·max(1, |x|)`: the truncation error O(h²) and the
rounding error O(ε/h) then both sit near 1e-10 relative, well inside the rtol
1e-6 the checks use. Points stay away from kinks (`abs`, `min`, rounding
steps), where central differences average two one-sided slopes.

## Value gradients

Program VJP gives each differentiated Value one owned rank-0 gradient Storage,
`tensor_view<T(v), [], "write">` of its derivative type, and every node that
reads the Value adds its contribution to it with the Storage DPS
`vernon.builtin.add`. Values stay SSA in both graphs; only the gradient is
Storage. Fan-in therefore needs no Value passed between nodes, and no
accumulate operation beside `add`: an adjoint a Program-level Value operation
produces (arith today, ML operators later) is copied into the rank-0 Storage
with `vernon.builtin.copy` and then summed like any kernel's. A per-Value
`AccumulateOp` was rejected because it duplicates `add` for one operand kind
and every new operator would need it.

A compute node publishes its share by backend:

- CPU: the lanes' contributions are summed in lane order (`ResultSum`) and
  committed additively (`ResultCommit`), so the result does not depend on
  scheduling. The leaves of one Struct gradient share one address field.
- GPU: one `read_write` resource per Value root, typed by the root's
  derivative (a Struct's is the Tuple of its differentiable leaves in layout
  order). Members are placed by ABI-leaf index rather than by `wrt` path order,
  members not in `wrt` contribute zero, and the contribution is a
  non-deterministic `reduce_sum`. Aggregate atomics split into per-scalar
  atomics, and the workgroup reduction reduces one scalar at a time. The
  SPIR-V tree reuses one scratch array per float width, with a barrier between
  scalars so no lane overwrites slot 0 before every lane has read it.

## Overwritten outputs

When one invocation may store an element over an earlier write of its own (a
store in every loop iteration, or a store after an atomic or scatter add),
only the last write is live, so its reverse store must consume the element's
cotangent. `getOverwrittenStorageArguments` decides this from the primal
kernel alone, without activity, so the kernel VJP, the Python Program template
and the profile plan all read one answer. It proves two writes distinct when
an index position holds distinct constants, or one loop-invariant root at
distinct offsets, or they sit in exclusive `scf.if` branches; a loop's
iterations are distinct when an index is linear in its induction variable.
Anything else counts as an overwrite.

The consumed cotangent binds `read_write`: each reverse store loads its
element and stores zero, keeping the forward store's `distinct` assertion.
Forward stores are lane-exclusive, so no other invocation reads that element.
The Program VJP passes a copy, returned as an in-place result because every
write produces a Storage version, so the caller's cotangent is untouched. A
false positive costs one copy; kernels without overwrites bind exactly as before.

Rejected: a lane-private internal adjoint per overwritten output. It costs a
full-output buffer per lane on the CPU, GPU lowering rejects it, and it needs
a lane-ownership proof that control flow and `vd.scatter` kernels lack.

## Source locations

Every operation the frontend emits carries the location of the statement being
lowered, so native validation reports `file:line:column: error:` as the
frontend does, using the first file location in an MLIR location. A statement
rather than an expression is the unit: validation rejects operations, and an
expression lowers to several of them that would otherwise name different
columns of one construct. A function's terminator carries the function's
location, and a workgroup allocation the call that makes it.

Operations name aliases, `loc(#locN)`, defined in a table after the module.
Identities (stage keys, Program asset identity, structured VJP symbols) hash the
module with every location removed, so moving or renaming a source file
recompiles nothing and changes no asset; code generation drops locations, so
artifacts are equal too. Native code that hands a module back to Python for
recompilation (host-constant folding, VJP profiles) prints it with debug info,
and MLIR's printer then places some aliases before the module and some
locations inline, so an identity strips each alias line and each ` loc(...)`
rather than cutting the text at its first alias.

## Helpers validated in their entries

Native validation judges stage legality, uniform control, memory phases and
store ownership on a copy of the module with every helper inlined into each
entry, the inlining every target applies after validation apart from the
helpers it keeps as functions (see Helpers kept as functions). A helper is
therefore checked in each context it runs in: its stores' indices meet the
entry's invocation ids, its barriers sit under the caller's conditions, and its
atomics, barriers and subgroup operations are legal exactly when the calling
entry's stage allows them. Judging helpers alone could not do this without an
interprocedural copy of every analysis. A helper no entry calls never runs and
is not judged. Diagnostics keep the helper operation's own location; one
reported from several inlined copies is shown once. Inlining detects recursion
before cloning, and inlines callees first so each call clones a call-free body
once.

A helper's device reads therefore meet the entry's barriers. The memory-phase
check orders a write, a barrier and a read by their structured placement. A
barrier in a sibling branch of an `scf.if` or `scf.index_switch` that no loop
repeats does not separate them, since no path runs both. Other placements it
cannot order, such as across a loop's regions or in branches a loop repeats,
are rejected. A workgroup of one invocation skips the check: no other lane's
write exists for a barrier to publish.

## Helpers kept as functions

Inlining every helper at every call made large kernels expensive to compile:
the physics `sdf_contacts` kernel unrolls four sweeps that each call the
candidate helpers, so the module after inlining held about 38 copies of them
(535k operations) and the CPU compile took 63 s, CUDA 47 s. Targets whose
lowering carries calls therefore keep some helpers as functions through the
MLIR pipeline (`KeptHelpers`), and LLVM's always-inliner inlines each one's
optimized body at the end, so the generated code is still fully inlined. Real
calls were rejected: a call passes dozens of storage descriptors, and measured
20% slower on CPU with every shared helper kept and 6.7% slower with one.

A kept helper is called from at least two sites, uses only operations the
call-aware lowerings handle (non-Vernon operations, shared-value intrinsics,
aggregate and element access, loads, stores and atomics) and passes only
scalars, small vectors and tensors (at most 16 elements; larger aggregates left
insert/extract chains that instruction selection handled slowly, making
`pair_contacts` take 13 s), tuples, structs and device views. Workgroup views
stay inlined, as do all helpers of differentiated modules and Program graphs,
whose passes read one function's body. A device view's metadata reaches a kept
helper as index arguments built at each call from the caller's carrier fields.

CPU keeps every shared helper: `sdf_contacts` compiles in 18.5 s and the SDF
step runs 8% faster (11.9 ms against 13.0 ms). CUDA keeps only helpers that
just entries call and inlines everything below them: keeping every shared
helper there made the SDF step 18% slower. Deep helpers such as corner pickers
and shape distances are called with site-specific constants that folding the
inlined body exploits, and kept, they left dynamically indexed vectors spilled
through the stack. Keeping only entry-called helpers compiles `sdf_contacts` in
18 s and runs the step at 11.4 ms against 11.5 ms; the same restriction on CPU
ran at 13.2 ms. SPIR-V targets inline every helper: storage passed to functions
needs pointer parameters that logical addressing restricts and that GLSL cannot
express after SPIRV-Cross, and DirectX's largest cost is DXC, which inlines
every HLSL function anyway.

## Early returns and workgroup allocations

After a statement that may return, or leave the enclosing loop, lowering emits
the rest of the block under one `scf.if` on "not returned", nesting again after
each further return, instead of guarding each statement separately. Values the
tail computes keep their definitions in one region, so the ownership proof and
the uniformity analysis, which follow definitions rather than branch results,
still see a store's index derived from the invocation id. Views, textures and
samplers bound in the tail stay inside it, since they cannot be branch results.
`workgroup_storage` allocations are static, so lowering emits each at the start
of its entry, which is where validation requires them, wherever the source
creates them.

## Python control-flow type convergence

Python frontend branch results use the safe common type of both outgoing
values, inserting widening conversions inside each SCF region. While-loop
carried values are solved to a fixed point before emission, then initial and
back-edge values are converted to that stable type. This keeps SCF signatures
well-typed when a branch or iteration widens (for example, f16 to f32) and
prevents lowering order from determining a local variable's type.

Phase 5B represents break, continue, and nested return as typed region exits.
Structured lowering carries a control tag and optional return payload through
SCF regions; only the function epilogue emits `func.return`. Dynamic ranges
evaluate their arguments once and use `scf.while` so signed positive and
negative steps share the same loop-carried representation. A zero dynamic step
enters an explicit backend contract-violation path, while arithmetic overflow
marks the range exhausted instead of allowing induction-variable wraparound.
CPU and CUDA lower that path to a runtime assertion. Current SPIR-V targets
reject dynamic step values during capability validation because Vulkan,
OpenGL, and OpenGL ES cannot reliably report the required violation; dynamic
bounds with a nonzero literal positive or negative step remain supported.

`vernonCompilerQueryTargetCapabilities` and its caller-sized,
versioned `VernonTargetCapabilities` record are the sole authoritative query
for target-dependent test selection. In addition to graphics, compute, and
atomic support, the record reports dynamic range-step, f16, f64, f64
device-atomic, compute-texture-binding, and non-R32 read-write storage-image
support. OpenGL ES does not support non-R32 read-write storage images. Test
matrices consume these fields and must not reconstruct capability decisions
from target names.

Integer and floating literals remain symbolic during helper inference.
Annotation, operand, constructor, call, branch, and return constraints resolve
them; only an unconstrained specialization boundary applies the i32/f32
defaults. Loop inference may temporarily discover helper specializations, so a
post-convergence reachability pass removes transient instances before symbol
ordering and lowering.

After specialization, the same analyzer validates every retained annotated
function, including entry functions, before MLIR emission. Concrete reachable
helper specialization keys are copied into frontend semantic cache inputs;
transient fixed-point probe instances are excluded by the reachability pass.

Tensor Values and TensorView Storage are distinct semantic categories within
one public Tensor family. Compute entry
`TensorView[T, shape, access]` parameters infer device address space;
`workgroup_storage` results infer workgroup address space. Lowering maps both
to one address-space-parameterized `!vernon.tensor_view` type. Public `Buffer`,
`workgroup_array`, `!vernon.buffer`, and `!vernon.workgroup` spellings are
removed. Untyped external bytes remain `RawBuffer`. Backend conversion lowers
TensorView to target memrefs or storage resources.

Inference produces deterministic typed function, statement, expression,
lvalue, effect, termination, and branch/loop-merge records. Each expression
stores its canonical operation, result type, and required operand types.
Lowering walks those typed records and uses the attached AST only as source
syntax/location payload; promotion, overload resolution, and loop convergence
remain exclusively in semantic analysis.

## Persistent Program asset contract

The target `vernon-cook-program` command emits exactly one Program object and
content-addressed external StageArtifacts, exactly one per selected stage ID;
nodes may share a stage ID, and a graphics StageArtifact contains both shader
modules. The Program directly contains
`stages`, `parameters`, `storages`, `values`, `graphs`, and `abi`.
`stages` identify portable StageContracts; each variant stores its target
StageArtifact directly at `artifact_system.artifacts[stage]`, without a second
name-binding authority. The
command compiles in process through
`vernon_dsl._native`; there is no compiler-executable argument, compatibility
manifest, legacy profile input, or direct topology. For runtime-backed targets,
`ResolveProgram` validates Program structure,
content hashes, artifact paths, sizes, digests, reflection, and exact feature
keys. Metal MSL artifacts are consumed by the Metal Runtime on Apple; that path
is part of the stable Apple Silicon macOS compute and offscreen graphics
subset. DirectX DXIL stage artifacts resolve through the Windows D3D12 runtime
backend.

The current Program contract is intentionally artifact-incompatible with pre-Program
artifacts: loaders do not
reinterpret old pipeline or profile manifests as Programs. Primal Programs contain only a forward graph.
Differentiated Programs contain forward and backward graphs plus residual and
ProgramABI derivative-projection metadata. CPU cooking writes the same Program, a
content-addressed relocatable `.o`/`.obj`, and generated static-registration
`.c`/`.h` sources.

`StorageDescriptor` is the sole authority for resource allocation identity,
layout, extent, lifetime, and ownership. Program control metadata is entry-only
and cannot override it. Resources use ordinary public ProgramABI output slots.
The cooker emits no copied `parameters`/`internal_parameters`/`uses` tracks and
no compatibility name-binding table.

Each StageArtifact carries hash-covered `runtime_requirements` derived from
its emitted object, GLSL/GLES, SPIR-V, PTX, MSL, or DXIL modules and portable
reflection features. Each cooked variant carries the aggregate of only its
reachable StageArtifacts.
Each StageArtifact ID hashes the selected compiler and Program contract pair,
ArtifactSystem target, and its own requirements together with its code
modules, entry points, and reflection.
Code Blobs retain independent content hashes,
so identical module bytes can still be deduplicated without allowing a
requirement or ABI change to retain stage identity.
The artifact-system `target` descriptor is a tagged union with `kind` and one
backend-specific `options` object; it describes compilation inputs.
`runtime_requirements` describe the resulting artifact's minimum execution environment. Metal requirements
record the Apple platform, MSL version, minimum OS version, and required
features.

Every node stage resolves through the ArtifactSystem to one strict
StageArtifact. Compute artifacts contain one compute module. Graphics
artifacts contain ordered vertex and fragment modules. Each module records its
exact deployment format, authenticated Blob range, and entry point; filename
or extension inference is forbidden. Supported deployment formats are CPU
relocatable object, PTX, SPIR-V, GLSL/GLES, MSL, and DXIL.
One cooked bundle contains one target ArtifactSystem and all typed
specialization variants for that target. Multi-target deployment emits
separate bundles.
Artifact reflection emits the closed endpoint resource layout and portable ABI
from the Program manifest. The optional target `implementation` record may
serialize hash-covered compiled endpoint locations, interface plans, and the
aggregate TensorView metadata carrier selected by the compiler. Descriptor
sets, root parameters, Metal indices, and GL locations are forbidden in
portable Program/StageContract reflection, but may appear in this
target-specific StageArtifact record. Runtime validates it and does not infer
native locations from neighboring portable slots. Legacy
`entries[].arguments[].physical_layouts` is not carried into the new pair.

The compiler serializes no node `dependencies` member. It emits Value SSA,
ResourceAccess version transitions, and canonical node order; ResolveProgram
derives producer and overlapping-resource RAW/WAR/WAW edges exactly as
specified by the Program manifest. The compiler rejects forked Storage
versions before cooking.

### Finalization cost

Finalization is linear in the Program's node and Value counts, which matters
because physics Programs reach thousands of nodes and tens of thousands of
Values. Two rules keep it so:

- Values are looked up by indexing, never by scanning. Finalization relies on
  the manifest rule that `values[i].id == i`. Program reflection produces Values
  in that order, and finalization checks it once at its entry point, rejecting
  a plan that breaks it.
- Normalizing a kernel's ABI edits only its own request and node. The
  plan-level data derived from all nodes, the node dependencies and the
  signature captures, is rebuilt once after every kernel is normalized. Nothing
  in the kernel loop reads it. Rebuilding it per kernel made finalization
  quadratic.

Measured on the mixed sand-bed CUDA Program (3,326 nodes, 50,491 Values),
finalization took 1,231 s with the per-kernel rebuild and the scans, and 38 s
after these two changes. Most of the remainder is appending kernel modules and
serializing the 342 MB manifest, both linear in the size of the output.

Capture refines each resource owner's logical type once per kernel call that
passes it, and a buffer a physics step updates in place has thousands of
versions. `OperationGraph` therefore indexes the versions of each owner and
keeps the merge of its refinements. Merging is associative and commutative, so
a refinement that leaves that merge unchanged, with no version defined since
the last one, is skipped. Applying every refinement to every version cost 12 s
of the sand bed's 32 s capture.

## Language representation boundary

The normative source-language model is specified in
`specs/language/contract.md`. It is implemented phase by phase toward frontend
version 4, while released builds remain frontend version 3 until all required
v4 acceptance gates pass. There is currently no numeric `FRONTEND_VERSION`
constant. Unchecked language-v4 contract gates remain future work. Historical
planning documents do not redefine this current compiler contract.

Typed IR must classify each entity as Value, Storage, or Resource. Value
`Tensor` identity contains recursively ABI-stable element type and logical
shape only. Nested Tensor Values normalize by concatenating logical shapes;
register packing, spills, offsets, strides, and padding are lowering or ABI
decisions and cannot affect semantic or cache identity.

MLIR builtin Tensor types cannot contain Tuple or Struct elements. Vernon
therefore represents aggregate-element Tensor Values with
`!vernon.tensor`, then lowers them to LLVM arrays on CPU/CUDA and
SPIR-V arrays on Vulkan/OpenGL. A runtime index reads them through a
function-local copy, like any other register array. ABI
boundaries still use the backend-independent product layout from the language
contract, independent of these internal representations.

`TensorStorage` owns dense runtime allocation and `TensorView` carries owner,
source shape constraints, concrete shape, element strides, offset, inferred
address space, and access mode.
Struct-field projections preserve a shared owner and explicit projected
region. Semantic analysis proves bounds, injectivity, borrow lifetime, and
read/write alias legality before lowering. Reflection converts typed
element-based layout to byte offsets and strides only after leaf and Struct
ABI layout is fixed. `RawBuffer` bypasses typed ownership/layout guarantees and
therefore requires explicit view validation.

Direct compute projects `TensorView` indices from the per-dispatch descriptor:
logical indices become `offset + sum(index[i] * stride[i])`. Rank, static
extent constraints, element type, and access are artifact state; extents,
signed element strides, and element offset are invocation state and are
excluded from artifact cache identity. Backends receive the owner's whole
allocation plus the canonical descriptor sequence, so CPU, CUDA, and SPIR-V
use identical addressing without layout-specific recompilation.

Aggregate TensorView elements use canonical ABI leaf expansion during backend
lowering because MLIR memrefs cannot contain LLVM/SPIR-V aggregate element
types. Each Scalar leaf receives a typed rank-one storage descriptor over the
same owner allocation; record size and ABI byte offset become scalar indices.
Loads reconstruct the logical Tensor, Tuple, or Struct Value and stores
decompose it recursively. Reflection records the generated leaf bindings so
CPU, CUDA, Vulkan, and OpenGL bind one source argument to every generated
descriptor without exposing this representation in the language or runtime API.

GPU compute receives an aggregate Value parameter (Struct, Tuple, or
aggregate Tensor) as one read-only `i32` word buffer holding its canonical
bytes, recorded as `ParameterUse::bufferValue`. The kernel reloads each
scalar leaf from its canonical byte offset. Sub-word leaves shift and
truncate; `bool` compares its byte against zero; 64-bit leaves combine two
words. The canonical layout aligns each scalar to its size, so a sub-word
leaf never straddles a word and a 64-bit leaf starts on a word boundary;
lowering rejects any other placement. The word buffer was chosen over
per-leaf push constants or uniforms because it reuses the storage-binding
path every compute backend already has. It needs no per-backend
aggregate-uniform layout rules, and Struct leaves inside params get
the same transport.

Autodiff is a deterministic VJP transform of specialized, validated typed
Program IR. Generated primal, adjoint, and tape objects remain ordinary typed
representations; mutable inputs produce separate owned gradient Storage.
Program VJP alone constructs the Program forward graph, backward graph, and
residual contract, including fan-in accumulation. Kernel structured VJP is only
a compute-node implementation transform and owns only its local tape ABI.
A linked schedule executes the resolved Program topology; it does not
compose node profiles into a second reverse topology.

Vertex and instance Tensor inputs use one rank-independent attribute ABI.
Positive static logical shapes are flattened in row-major order and partitioned
into consecutive scalar/vector leaves with at most four components and 128
bits. Each leaf records its location offset and contiguous byte offset; the
SPIR-V entry prologue reconstructs the source Tensor from those leaves.
Location allocation and direct-MLIR validation use this same plan, so Matrix
aliases, rank-three Tensors, and instancing do not create separate layouts.
