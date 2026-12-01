# Autodiff contract

Status: normative compute Program VJP contract.

> Canonical forward/backward Program graphs, typed derivative groups, checked
> dynamic tape, explicit accumulation plans, persistent boundary binding, and
> invocation-time `(x,y,z)` grids are implemented. Direct Kernel VJP is a
> one-node Program; Module VJP uses the same linked VJP and residuals. CPU
> supports recursive
> Scalar/Tensor/Tuple/Struct Storage elements, dynamic and signed-stride
> TensorViews, mutable scratch versioning, structured control flow,
> gather/scatter accumulation, reusable pullbacks, and packed tangent owners.
> Available GPU backends support the covered compute Program VJP surface,
> including structured Storage gradients and non-contiguous views.
>
> Graphics VJP, browser wasm32 Program VJP, custom compute VJPs, higher-order
> AD, persistent `.grad`, and unrestricted temporal differentiation remain
> deferred. Module and Kernel VJP reject every Texture or Sampler parameter,
> including params leaves, during Program VJP planning; compute
> sampling through Sampler is unsupported, while graphics forward supports
> Texture/Sampler. GPU `f16` remains unsupported on every backend in the
> current contract and requires a future versioned capability change.
> No capability failure may silently widen, switch backend, or use a legacy
> profile executor.

This document defines Vernon's first public automatic-differentiation model.
The design uses reverse-mode vector-Jacobian products (VJPs) and preserves the
Value/Storage/Resource split. The implemented surface differentiates compute
Programs on CPU and supported GPU backends; differentiated graphics stages
remain future work.

## 1. Design principles

- Source `@kernel`, `@vertex`, and `@fragment` signatures never gain a
  `grad_or_not` parameter.
- `vd.ad.vjp(program, ...)` is the only initial public reverse-mode transform.
  `grad`, `value_and_grad`, an implicit Tape, and a combined `apply` shortcut
  are not separate initial APIs.
- `wrt` is the only declaration of differentiated inputs. There is no
  `requires_grad` flag, implicit `.grad` state, global gradient clearing, or
  context exit that silently executes a backward pass.
- One execution returns `(outputs, pullback)`. Applying the pullback to output
  cotangents returns gradients for the declared `wrt` inputs.
- Primal and differentiated artifacts have separate deterministic identities.
  An ordinary primal invocation never pays tape or backward costs.
- Unsupported differentiation is rejected before artifacts or Runtime state
  are produced. The compiler never substitutes a zero gradient silently.

The initial public surface is deliberately VJP-only. JVP, full-Jacobian
materialization, higher-order differentiation, and convenience aliases may be
added later without changing the VJP contract.

## 2. Mathematical contract

For a specialized program

```text
Y = F(X)
```

the pullback computes

```text
dX = J_F(X)^T dY
```

where `dY` has the same differentiable Value/Storage structure as `Y`, and
`dX` has the structure selected by `wrt`.

Aggregate Storage cotangents and gradients preserve this logical structure at
the public API boundary. Compute-node ABIs may transport canonical leaves
independently, but the host reconstructs them through one structural
`TangentLayout` and one packed tangent owner per primal Storage owner.

Autodiff does not require `Y` to be scalar. For
`Y.shape = (2, 2, 2)` and `X.shape = (2, 2)`, the full Jacobian has logical
shape `(2, 2, 2, 2, 2, 2)`. The initial API does not materialize that matrix; it
computes its product with a supplied output cotangent.

If the output is one floating Scalar, `pullback()` may omit the cotangent and
uses the unique natural seed `1`. Tensor, Tuple, Struct, Storage, and
multi-output results require an explicitly matching cotangent. There is no
implicit Tensor `sum` or `mean`.

A downstream scalar objective commonly supplies a non-scalar cotangent. For
example,

```text
L = mean((image - target)^2)
d_image = 2 * (image - target) / element_count
```

and the renderer pullback maps `d_image` to scene gradients. Graph-level
reverse traversal is not currently supported; callers compose intermediate
cotangents explicitly.

## 3. Value, Storage, and Resource gradients

Floating Scalar leaves are differentiable Values. Tensor, Tuple, and Struct
Values derive gradient structure recursively from floating leaves.

- A floating Scalar gradient is an ordinary Scalar Value.
- An immutable Tensor gradient is an ordinary Tensor Value with the same
  logical shape.
- A TensorView or mutable Storage gradient is newly owned Storage at the public
  pullback boundary. In the compute-node ABI it is a writable TensorView
  endpoint of the backward stage, not a fixed-shape SSA result. It is compact
  and has the view's logical shape: a strided or offset view's gradient does
  not reproduce the view's owner or layout.
- Vector, Matrix, Tensor, Tuple, and Struct Storage elements derive one
  structural tangent schema recursively. Their public gradient is one packed
  tangent `TensorStorage`, not one owner per ABI leaf.
- Integer and Boolean leaves are non-differentiable unless an explicit custom
  rule consumes them without requesting a gradient.
- Resource handles and sampler state are non-differentiable.
- A params value is differentiated leaf by leaf; each cotangent is keyed by
  the leaf's dotted path. A `wrt` or `outputs` path naming a params root is
  shorthand for its differentiable (for `outputs`, writable floating
  TensorView) leaves, expanded before the paths become the transform
  identity ([`../language/contract.md`](../language/contract.md)
  section 6.4).

The initial gradient accumulation types are:

```text
f16 primal -> f32 gradient
f32 primal -> f32 gradient
f64 primal -> f64 gradient
```

Gradient Storage is separate from primal Storage and never changes primal
type, identity, ownership, or layout. The first API does not expose
`accumulate_into` or persistent `.grad` state. Explicit reusable accumulation
buffers are a later, independent Runtime feature.

Dynamic Storage extents remain dynamic through differentiation. Backward
compute-node implementations receive descriptor-backed shape-source TensorViews
for primal Storage identities, descriptor-backed cotangent TensorViews, and writable gradient
TensorViews. Invocation-local adjoint buffers use those runtime extents;
compiler analysis and reflection must not specialize `dyn` dimensions. This
does not change the tape allocator ABI.

External gradient destinations carry mandatory ownership metadata derived by
autodiff analysis: `invocation_private`, `workgroup_shared`, `atomic_shared`,
or `none`. Static and dynamic TensorViews use the same rule; shape size never
selects ownership. Missing metadata fails Program resolution, and unsupported
shared accumulation fails lowering instead of selecting shared staging or
serial execution.

Forward and backward compute stages each reflect the same internal dispatch
contract used by ordinary compute. `ResolveProgram` validates both contracts
against the requested primal grid before constructing an effect transaction,
allocating tape, or staging gradients, and validates the backward contract
again when a reusable pullback is applied.

The tangent layout is independent from the primal layout. Dtype promotion may
change element size, alignment, product offsets, and element stride.
Non-differentiable product children remain logical `Zero` nodes and occupy no
tangent bytes. A tangent layout is structural metadata, not a generated
nominal DSL Struct declaration, and it must never reinterpret primal bytes.

The recursive tangent schema is:

```text
T(f16) = Scalar(f32)
T(f32) = Scalar(f32)
T(f64) = Scalar(f64)
T(bool | i32 | u32) = Zero
T(Tensor[S, shape]) = Tensor(shape, T(S))
T(Vector[S, n]) = Tensor((n,), T(S))
T(Matrix[S, m, n]) = Tensor((m, n), T(S))
T(Tuple[A, ...]) = Product(0:T(A), ...)
T(Struct{a:A, ...}) = Product(a:T(A), ...)
```

`TangentLayout` adapts this schema to the same canonical host ABI planner used
for ordinary Values. It does not maintain an independent alignment or offset
algorithm. Product-valued Tensor elements retain their element coordinates in
canonical derivative paths; `Zero` projections fail deterministically.

All compatible `wrt` views of one primal allocation accumulate into one fresh
tangent owner. Separately bound overlapping read/write aliases remain invalid.
A legal in-place `read_write` binding is differentiated through explicit
Storage versions. The cotangent of its final version seeds the backward once,
as the difference the kernel adds to the entry version, so a `wrt` of the
binding is the gradient of its entry contents and counts that cotangent once.
On GPU targets a kernel whose backward needs an internal Storage adjoint (a
device Storage the same kernel writes and then reads, or updates in place)
fails lowering with that diagnostic; only the CPU lowers lane-private adjoint
buffers.

## 4. Source and asset declaration

`program_asset()` remains the only cookable declaration. For supported
autodiff cooking, its `program=` operand is a VJP `ProgramExpression`. A CPU
Kernel operand normalizes to a one-node Program before VJP construction.

```python
loss_asset = vd.program_asset(
    id="pipeline/loss",
    program=vd.ad.vjp(
        loss_kernel,
        wrt=("parameters",),
        outputs=("loss",),
    ),
    variants=({},),
)
```

`vd.ad.vjp(...)` in this position is a statically parsed program transform,
not an execution call and not another asset type.

An ordinary `program=vd.pipeline(vertex, fragment, ...)` or `program=kernel`
declaration cooks one primal Program. A VJP program expression cooks one differentiated Program
containing forward and backward graphs, residual state, and versioned
cotangent/gradient signature metadata. The cooker does not emit a three-profile
topology.

The cooker CLI and descriptor reference remain unchanged:

```text
vernon-cook-program model.py:loss_asset --target cpu -o build/loss
```

There is no `ad_program_asset()` and no `autodiff=True` Boolean.

## 5. Python execution

After Runtime resolves the cooked Program:

```python
program = vd.load_program(
    "build/render/render.program.json",
    specializations={},
)
image, pullback = program.vjp(bindings, grid=(grid_x, grid_y, grid_z))
gradients = pullback(d_image)

d_roughness = gradients["material.roughness"]
d_vertices = gradients["vertices.position"]
```

`grid` is required exactly when the resolved Program exposes the three
`__grid_{x,y,z}` invocation Values. A Module whose authored graph owns every
kernel launch grid omits those boundary Values, so callers omit `grid`; passing
one is rejected rather than silently overriding the authored launches.

The binding names and paths accepted by `wrt` are canonical reflected source
paths. They are fixed at cook time and cannot be changed by a Runtime call.
Program signature groups transport structured output cotangents and
aggregate gradients through flattened, fully qualified leaf paths such as
`output.color` and `material.roughness`. The public pullback API groups those
leaves by the declared output or `wrt` path and packs aggregate Storage through
its reflected `TangentLayout`; leaf paths are not separate public Storage
owners. Every Program variant must expose identical groups and leaf paths.

The serialized Program stores derivative authority only in ProgramABI boundary
slots and derivative projections. `ResolveProgram` validates canonical paths
and unique group ownership once and stores the executable projection in
ResolvedProgram. Interactive and cooked APIs read groups from ResolvedProgram;
neither has a second signature, grouping, or execution model.

The public C Runtime exposes generic indexed Program boundary reflection through
`vernonRuntimeProgramExecutableGetBoundaryCount`,
`vernonRuntimeProgramExecutableGetBoundaryByIndex`, and
`vernonRuntimeProgramExecutableFindBoundary`. The
`VernonProgramBoundaryRole` distinguishes Input, Output, Cotangent, and
Gradient slots; every invocation argument uses the exact reflected slot.
`vernonRuntimeProgramExecutableGetBoundaryValueLeaf` exposes each boundary's
canonical payload layout. Derivative-group count/index queries and indexed
leaf-path queries preserve Python grouping semantics but are not an execution
transport. Residual captures are internal pullback state and are not reflected
as callable boundaries.

A cotangent has its output's shape, whatever the launch size: every invocation
of a launch writes into the same output, so one cotangent per output element is
the only layout. A cotangent prefixed by the invocation domain is rejected
rather than guessed at, since an output whose shape starts with that domain
would make the two forms indistinguishable.

The CPU static tape stride is the fixed compiler/manifest estimate. The Runtime
does not calibrate later dispatches from maximum observed per-lane usage;
runtime calibration was removed because it inflated subsequent reservations.

The positive three-dimensional workgroup grid is supplied for each forward invocation;
it is not part of Program semantic identity or cooked artifact identity. Each
workgroup contains the reflected
`workgroup_size`; invocation carriers use physical `(z, y, x)` order, with X
fastest. A pullback retains its forward grid and
always runs backward over that same logical invocation domain.

A no-Tape or bounded-replay pullback owns immutable primal inputs/versions and
launch geometry rather than whole-dispatch Tape. A retained static pullback owns
immutable CPU Tape only when its selected `balanced`/`min_runtime` plan fits the
hard context budget. Every form may be called sequentially with
multiple cotangents; each call returns fresh gradients and does not consume or
mutate retained state. Destroying the pullback releases that state. The synchronous
Runtime contract does not promise concurrent calls on one pullback.

### CPU range-phase execution

CPU primal, forward-with-tape, and backward compute implementations all use the
ordinary range-phase scheduler described by
[`runtime/design.md`](../runtime/design.md#range-phase-scheduler). There is no
AD scalar-entry adapter, worker-local lane identity, fixed-tape execution
branch, or serial fallback.

Runtime stores packed argument/result frames in dispatch-level contiguous
slabs and supplies flattened-global pointer tables to each scheduler range.
The generated wrapper invokes the lowered program for every lane in the
contiguous interval without a Runtime callback per lane. Frame storage persists
while a lane is yielded; completion clears its pointer-table entries without a
per-lane heap allocation. Pointer-table bounds are explicit in
`VernonCpuRange`.

One `HostStaticTapeBatch` owns either an admitted complete static dispatch or one
complete-workgroup replay segment. Straight-line lanes write compiler-assigned
fixed residual offsets. A lane that opens nested
control flow promotes into the batch's shared `HostDynamicTapeBatch`, whose
POD lane state appends to chunked payload, child, region, and record arenas.
Descriptors carry their batch identity directly, so semantic callbacks do not
acquire a process-global ownership-registry lock. Final completion validates
every lane and compacts dynamic metadata into page-layout-v1 arrays; immutable
readers are range-local views over the retained batch.
Compiler-generated code sees only the versioned semantic allocator callbacks
and opaque handles; Runtime alone owns payload, region, record, and index
representation. CPU autodiff lowering also inspects function argument and result
types, so a logical Tape handle is lowered even when canonicalization leaves no
operation-level use from which to rediscover it; logical handles never reach the
CPU ABI wrapper.

Backward execution creates fresh mutable lane/workgroup phase state for each
pullback application. The original bounded forward uses the Tape-free primal
implementation and retains one immutable prepared input shadow; it does not construct
and discard per-workgroup Tape. Bounded replay restores that shadow, replays one
complete workgroup with its original virtual IDs, applies backward into shared
transactional gradient destinations, and releases that segment's Tape. Reverse
barriers are lowered through the same coroutine/yield machinery as primal
barriers. Invocation-private gradients follow logical lanes across workers;
workgroup-shared gradients remain in the group arena; atomic-shared updates use
the declared target capability. External gradients are accumulated and
published only after every backward workgroup completes successfully.

Before dispatch, checked policy accounting covers tape reservation,
cotangents, invocation-private or workgroup-shared gradient staging,
and arithmetic overflow. Forward Storage/output writes use
`HostEffectTransaction` shadows and commit exactly once only after every lane
has completed and the dispatch batch is valid. Failure discards shadows,
construction arenas, compact metadata, frame slabs, group arenas, staging, and
dispatch reservations. Parallel range failures collect diagnostics without
writing shared invocation state from worker threads.

## 6. Typed transform and cache identity

Autodiff runs after source loading, feature/constant specialization,
monomorphization, type inference, and effect validation, but before target
lowering.

An immutable `ProgramTransformSpec` records:

- transform kind (`vjp`);
- canonical `wrt` leaf paths;
- output cotangent paths;
- gradient element-type policy;
- semantic accumulation operations and determinism requirements;
- bounded tape/checkpoint policy;
- derivative-rule and custom-rule-set versions.

The transform spec participates in frontend semantic identity, compiler cache
identity, symbols, reflection, cooked stage identity, and the pipeline
manifest. It does not alter primal helper specialization keys.

The compiler's typed Program IR represents one specialized program's Value
flow, structured kernel-local control semantics, Storage effects, alias
regions, differentiability boundaries, saved Values, and reverse dependencies.
Program VJP is the sole authority that constructs deployment forward,
backward, and residual topology. Kernel structured VJP only supplies a selected
compute-node implementation and its tape ABI.

## 7. Stateful Kernel differentiation

Stateful reverse mode requires all of the following:

- functionalize local mutation and TensorView writes where semantics permit;
- preserve typed read/write/atomic/barrier effects;
- prove alias, injectivity, and owner-lifetime constraints;
- generate `ReduceSum` and `ScatterAdd` adjoints, with `DisjointScatter`
  evidence only when injectivity is proven independently of one invocation's
  grid;
- define bounded branch/loop tape layouts and reject unbounded tape;
- keep primal, tape, cotangent, and gradient bindings explicit in reflection.

A target lowers semantic accumulation to disjoint direct stores, a supported
atomic-add fast path, or canonical X-fastest deterministic serial reduction.
Backend capability does not change the frontend derivative graph.

## 8. Deferred graphics VJP

Compute GPU autodiff supports no-Tape and captured static/dynamic Storage
pullbacks on CUDA, Vulkan, and OpenGL; DirectX 12 and Metal return with their
HAL devices. Captured implementations use complete-workgroup bounded replay
with original virtual IDs, device-local Tape, fixed lane-status readback,
gradients written in place, and no GPU-to-host Tape payload readback.
Checkpointed VJPs, which rerun a forward prefix
([`../runtime/design.md`](../runtime/design.md) section 7), link on the CPU
and CUDA. Cotangents and gradients are slots of the backward schedule's
argument record like primal Values and may remain device-resident; there is
no device-specific pullback ABI. Derivative execution
and temporary Tape/gradient storage remain backend-local. Graphics autodiff
remains unsupported. Graphics support must
account for the fact that
differentiating vertex and fragment functions independently does not define a
differentiable graphics pipeline. The Pipeline ProgramGraph would model varying
interpolation, rasterization, visibility, depth, blending, and texture
sampling as versioned stage-boundary primitives.

Ordinary differentiable arithmetic uses built-in versioned rules. Graphics
Program VJP is rejected during Program capture, before provider lowering.
There is no public custom-rule set, transform identity, or manifest field for
graphics autodiff in this contract. Resource handles and sampler state remain
non-differentiable. A future graphics differentiation contract must first
define rasterization, visibility, depth, blend, and texture semantics as
versioned Program operations; it cannot be added as an authored-form
compatibility branch.

## 9. Program composition

`ProgramGraph` is a primal compute/resource scheduling graph. Value
connections and Storage-version chains carry no derivative semantics of their
own. A differentiated cooked Program remains differentiable when used as one
graph node: `vernonScheduleLinkVjp` of a graph of such nodes links a backward
schedule that runs the nodes' backward graphs in reverse order, each node's
input gradient feeding the cotangent of the output it reads. A Value read by
several nodes, or by a node and the caller, needs cotangent fan-in and does
not link. A derivative with fan-in is authored as one Module and cooked as
one VJP Program, where the compiler owns reverse topology and cotangent
accumulation. In that Program a Value of any kind (Scalar, Vector, Matrix,
Tensor, Tuple, Struct) read by several nodes gets the sum of their
contributions: its gradient is one rank-0 Storage every reader adds to
([`program_adjoint_ssa.md`](program_adjoint_ssa.md)). That transform differentiates only the operands that
depend on a `wrt` input: a node none of whose operands vary contributes no
backward node, and a constant operand of a varied node, such as a scale
factor, gets no gradient, so its kernel VJP never computes one.

## 10. C deployment API

The C ABI links a differentiated Program's VJP once and calls it per step
([`../runtime/design.md`](../runtime/design.md) section 7). The backward
schedule's slots are a cotangent per differentiated output and a gradient per
differentiated input, in boundary slot order; `vernonScheduleVjpSlotRole`
tells them apart:

```c
VernonScheduleVjp *vjp = vernonScheduleLinkVjp(context, executable);
/* Write each record from the template, slots and fields of
   vernonScheduleVjpSchedule(vjp, 0) and vernonScheduleVjpSchedule(vjp, 1). */
VernonScheduleResiduals *residuals = NULL;
uint64_t point = 0;
vernonScheduleVjpForward(vjp, forward_record, forward_size, &residuals, &point);
vernonScheduleVjpBackward(vjp, backward_record, backward_size, residuals, &point);
vernonScheduleWait(context, point);
vernonScheduleResidualsDestroy(residuals);
vernonScheduleVjpDestroy(vjp);
```

The C structures use `struct_size`. Deployment never runs Python or performs
the autodiff transform.

## 11. Versioning and acceptance

The current Compiler Contract and Program Version define the Program VJP
boundary. Older profile manifests are rejected rather than reinterpreted,
normalized, or retained as a parallel loading path. CPU and supported GPU VJP
use the same linked VJP path. Differentiated
graphics remains unsupported.

CPU acceptance covers direct and cooked structured Storage VJP, recursive
aggregate tangents, multiple outputs, owner aliases, signed-stride descriptors,
multi-invocation launches, dynamic control flow, scratch overwrite,
finite differences, and deterministic reusable pullbacks. Runtime acceptance
also covers tape allocator ABI, ownership, memory charging, failure latching,
and public exception containment. Supported GPU backends cover canonical
compute Program VJP, including no-Tape rematerialization and device-resident
residual and gradient paths.

Any missing derivative or custom rule, unbounded tape, unsupported target
capability, uncertain write conflict, malformed group/cotangent/signature,
or stale contract version fails before execution.

## 12. Residual planning

Residual decisions are keyed by active Program Value and ABI leaf. A value may
be rematerialized only when its dependency slice is pure, reconstructible, and
exact-version safe. Storage reload uses logical resource versions rather than
current owner identity. A recipe is capped at 8 recomputed ops. A dynamic
index the reverse pass rebuilds gets 32 when it is an `index`: an `index` has
no Value ABI layout, so it can never be taped, and a wrapped and clamped
window start would otherwise fail the gradient. Replay legality (whether a
loop or branch can be reconstructed) keeps the cap of 8, since a larger one
changes which loops are replayed.

A dynamic index without a recipe, such as a scatter destination loaded from
Storage, is saved through the operands of its pure definition. Each operand
takes its own source, and only one whose selected source is a capture gets a
tape slot. A reloaded destination therefore costs no tape, and the reverse
pass rebuilds the index from the reloaded operand. A record leaf that no
capture writes would leave the backward reading a tape that does not exist.

A loop carries the adjoint of a carried value whenever that value is active
inside the body, even when the loop's result is dead. A store in the body
reads the carried value, so its adjoint reaches earlier iterations and the
loop's initial value.

An output element that one invocation writes more than once receives its
cotangent only at its last store; an earlier store or additive write to it gets
zero. A kernel that may do so takes that cotangent writable, on a copy the
Program VJP makes, and each reverse store consumes the element it reads.

A branch is reconstructed instead of taped when its predicate is. Shape
queries are pure for this purpose, so a bounds guard over `gid` and a
TensorView's shape costs no tape. A branch that writes or reads Storage is
reversed under its recomputed predicate, which the reverse pass rebuilds only
from pure operations of entry values; such a branch whose predicate depends on
loaded data keeps its tape record.

The planner distinguishes:

- logical residual bytes;
- retained allocation bytes;
- forward construction and compaction scratch;
- resident and allocated tape;
- checkpoints and restoration state;
- backward values and accumulation;
- recomputation cost;
- total Runtime-managed peak.

Legality is decided before policy or cost. `min_memory`, `balanced`, and
`min_runtime` select only among legal plans and obey hard physical budgets.
Replay segments are complete workgroups and preserve virtual global,
workgroup, and local IDs. A running workgroup is not suspended to satisfy a
budget.

Backward reads immutable retained state. Construction scratch is recyclable
only after its read epoch ends. Missing write-footprint metadata requires
conservative whole-view restoration. Gradients use transactional publication.
No tape strategy uses file backing or GPU-to-host spill.

The compiler emits explicit captures and residual source metadata. Runtime
enforces the resolved plan and physical budget; it does not recreate compiler
cost planning or choose workload-size heuristics.
