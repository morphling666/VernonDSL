# Vernon DSL language contract

> **Status: normative definition of language v4 under the current
> `COMPILER_CONTRACT_VERSION` in `versions.toml`. Released builds declare
> frontend version 3 until every gate of
> [`../../plans/language_v4.md`](../../plans/language_v4.md) passes. There is
> no independent numeric `FRONTEND_VERSION` axis.**
>
> A region is an end-to-end guarantee once its gate in that plan passes; the
> open gates and the language-v4 work of the
> [project roadmap](../../plans/roadmap.md#2-language-v4) name what is not
> yet guaranteed. Git history is the archive for superseded contract text.

Vernon is a statically typed GPU and graphics DSL embedded in Python syntax.
The frontend parses source without importing or executing the shader module.
Python spelling does not imply Python runtime semantics.

> **Unified Language Contract:** The cross-cutting type taxonomy (Pure SSA Values vs `@vd.params` vs Device Storage
> vs Host Memory & Runtime), single authoritative portable intrinsics table, and GPU/Host
> anti-divergence rules are normatively defined in [`unified_contract.md`](unified_contract.md).

## 1. Semantic categories

Every language type belongs to exactly one category:

- **Value**: immutable data consumed and produced by computation;
- **Storage**: mutable addressable memory from which Values are loaded and to
  which Values are stored;
- **Resource**: opaque device objects whose operations have resource-specific
  semantics.

The central rule is:

> Storage loads produce Values. Computation consumes and produces Values.
> Storage writes consume Values.

Storage and Resource handles are not Values, cannot be Tensor elements, and do
not implicitly copy. Value shape never carries ownership or physical-layout
semantics.

## 2. Value types

### 2.1 Scalars

`bool`, `i32`, `u32`, `f16`, `f32`, and `f64` are scalar Values. Python `int`
and `float` are annotation and explicit-cast aliases for `i32` and `f32`.
Language `u32` is ABI metadata; MLIR storage is signless `i32`. See
[compiler design](../compiler/design.md#logical-types-and-abi-materialization).

Integer and floating literals remain contextual until constraints are solved.
Unconstrained literals default to `i32` and `f32`. Safe implicit conversions
are integer-to-floating and `f16 -> f32 -> f64`. Floating narrowing,
floating-to-integer conversion, and dynamic `i32`/`u32` mixing require an
explicit cast. `bool` does not participate in numeric arithmetic. `/` is true
division; integer operands produce at least `f32`.

### 2.2 Tensor Values

`Tensor[T, static_shape]` is an immutable, homogeneous, rectangular Value.
Every extent is a positive compile-time integer after specialization. A Tensor
type exposes only its logical element type, rank, and shape:

```python
Tensor[f32, (4,)]
Tensor[f32, (3, 3)]
Tensor[Particle, (16,)]
```

`T` may be any recursively ABI-stable Value, including a Scalar, Tensor,
Tuple, or Struct. `T` may not be Storage, Resource, or an arbitrary Python
object. Numeric Tensor operations additionally require numeric leaves; element
legality does not imply that every operation is defined for that element.

Stride, offset, order, padding, alignment, address space, and ownership are
not part of a Tensor Value type. The compiler may use registers, vectors,
matrices, aggregate ABI values, or spills for the same source type. This
physical choice does not change type identity.

Nested Tensor Values canonicalize by logical shape composition:

```text
Tensor[Tensor[T, inner_shape], outer_shape]
    == Tensor[T, outer_shape + inner_shape]
```

For example, `Tensor[Tensor[f32, (3,)], (8,)]` normalizes to
`Tensor[f32, (8, 3)]`. Canonicalization is recursive. Struct boundaries remain
nominal and are never flattened by Tensor canonicalization.

`Vector[T, N]` and `Matrix[T, R, C]` are canonical aliases for rank-1 and
rank-2 Tensor Values. `Tensor([...])` is the canonical fixed-value constructor.
It requires a rectangular literal list or tuple with a common element type.
`Vector([...])` and `Matrix([[...]])` are rank-constrained constructors.
`Vector` may concatenate scalar and rank-1 Tensor segments from its single
sequence literal. The v3 `vec`, `mat`, `vec*`, and `mat*` spellings are removed.

`Array` is removed. `Tensor[T, (N,)]` is the fixed-size homogeneous sequence
Value.

In device and Host code, `vd.tensor.zeros(T, shape)`, `vd.tensor.full(T, shape, value)` and
`vd.tensor.eye(T, n)` construct Pure SSA Tensor Values with compile-time shapes, and in device code `k`
leading indices into a rank-`r` TensorView load or store the Tensor over its
`r - k` trailing static axes ([`subtensor_values.md`](subtensor_values.md)).

### 2.3 Tuple and Struct

`Tuple[T0, ..., Tn]` is a structural anonymous product Value. Tuples support
construction, constant indexing, and destructuring. Two Tuple types are equal
when their ordered element types are equal.

`@struct` declares an immutable nominal product Value. Structs support
construction by declared fields and field access. Two Structs with identical
fields remain different types when their declarations differ.

Tuple and Struct share deterministic product-layout rules at ABI boundaries,
but structural and nominal identity remain distinct. All fields must be
recursively ABI-stable Values.

#### Value updates

A Value is never written into: `v[i] = x` on a Tensor and `p.f = x` on a
Struct are rejected in device and Host code alike. Updates build a new Value,
with JAX's spelling for Tensors and `dataclasses.replace`'s for Structs:

```python
lanes = lanes.at[i].set(x)                # one element replaced
lanes = lanes.at[0].add(x)                # x added to one element
table = table.at[1:3, i : i + 2].set(b)   # a block replaced
pose = vd.replace(pose, scale=2.0)
```

- `.at` takes the same selection as a read, with scalar elements only: an
  index per axis, or numpy slices, whose rules are in
  [`../host/language.md`](../host/language.md#slices). In short, constant
  slices follow numpy, a dynamic start is the window `i:i+n` with a literal
  `n`, and a window that runs off the end has its start clamped, as JAX's
  `dynamic_slice` does. The value is a scalar or a Tensor of the selection's
  shape. Reads `v[1:3, :]` take the same selections.
- A negative index counts from the end. A constant index out of range is a
  compile error. A dynamic one changes nothing in device code, is an
  `INDEX_OUT_OF_RANGE` error in compiled Host code, and raises `IndexError`
  in Python mode.
- `vd.replace` takes the Struct and at least one keyword naming a field.
- A selection read lowers to one `tensor.extract` per selected element and
  one `construct`; a window's extracts use the clamped start (`arith.cmpi`
  and `arith.select` on `index`, so no `minsi`/`maxsi` is needed on any
  target), and a signed dynamic index wraps by a select on `index < 0`.
- `.at` with one index per axis lowers to `tensor.insert` (`.add` reads the
  element first). A Tensor updated or read at a dynamic index is held in a
  per-invocation private array when every update consumes the latest version,
  so an update or read costs O(1)
  ([`../compiler/local_value_lowering.md`](../compiler/local_value_lowering.md)).
  A dynamic read out of range yields an unspecified element of the Tensor.
- `.at` with slices or windows lowers to `tensor.extract` of every element
  and one `construct`. A window covers `p` from each start that puts `p`
  inside it, and the block element is chosen by a select chain over those
  starts. Autodiff follows the `construct` rule and the `arith.select` rule,
  which sends the cotangent to the chosen operand; `tensor.insert` has its
  own linear rule.
- The reverse pass rematerializes `index` values rather than taping them,
  since `index` has no Value ABI layout. A dynamic index has a recomputation
  budget of 32 ops instead of 8, which covers a wrapped and clamped window
  start ([`../autodiff/contract.md`](../autodiff/contract.md#12-residual-planning)).
- `vd.replace` lowers to `struct_get` of the kept fields and one
  `struct_create`.
- Elements that change in place belong in a TensorStorage (Host) or a
  TensorView (device), which are places.

### 2.4 Portable Value ABI layout

The canonical Value ABI is backend-independent. Scalar size/alignment pairs
in bytes are: `bool` `(1, 1)`, `i32`/`u32`/`f32` `(4, 4)`, `f16` `(2, 2)`,
and `f64` `(8, 8)`. A Tensor is a row-major repetition of its canonical
element layout; its element stride is the element size rounded up to element
alignment. Tuple and Struct fields retain declaration order. Each field starts
at its size-so-far rounded up to that field's alignment, aggregate alignment is
the maximum field alignment, and final aggregate size is rounded up to
aggregate alignment. Empty products have size zero and alignment one.

These are logical boundary rules, not an instruction to use the same physical
representation inside a function. A backend may use vectors, registers, or a
native block layout internally, but must insert an explicit conversion when
that representation differs from the canonical ABI. Reflection records size,
alignment, field offsets, Tensor element stride, and the layout-rule version.

## 3. Storage types and layouts

### 3.1 TensorStorage

`TensorStorage[T]` is a host-runtime owner of a dense typed allocation. Its
runtime descriptor records logical shape, resolved element layout, byte size,
device/backend ownership, and synchronization state. It is not a device
computation Value.

`TensorStorage[Vertex]` is the canonical typed array-of-structures (AoS)
representation for interleaved records. Struct field offsets, alignment, and
record stride are deterministic and reflected for every backend ABI.

At a `Module.forward` boundary, an owner parameter has three canonical
annotation forms:

```python
TensorStorage
TensorStorage[f32]
TensorStorage[f32, (1024,), read]
```

The bare form leaves element type, shape, and access to nested typed Program
calls or an explicit export argument. `TensorStorage[T]` fixes the element type
and infers shape and access. The three-argument form fixes the complete static
contract. Explicit constraints must agree with every nested kernel, Module,
and graphics-pipeline use; read and write uses join to `read_write`, while
`vd.dyn` unifies with a compatible static extent. A nested call's
`specializations=` must be known before `forward` runs: a dict literal, a
global, or an attribute of `self`. A call inside `for target in <a tuple or
list attribute of self>` counts once per element, with the loop target bound
to it, so a Module may launch a kernel once per entry of a cooked launch table.
Cooking rejects any unresolved
element type, extent, or access instead of consulting runtime values; a `vd.dyn`
extent is resolved, and cooks as a runtime-bound extent exactly as it does for a
bare kernel.

`TensorStorage[...]` denotes an owner boundary and rejects borrowed
`TensorView` values. A Module parameter intended to accept a full view or
subview uses `TensorView[T, shape, access]`.

### 3.2 TensorView

`TensorView[T, shape, access]` is the only non-owning shaped Storage type used
by kernel parameters, slices, field projections, and local allocations.
`access` is `read`, `write`, or `read_write`. Shape contains positive static
integer extents and `vd.dyn` markers for runtime-resolved extents:

```python
TensorView[f32, (4, 4), read]
TensorView[f32, (vd.dyn, 4), read_write]
```

Address space is inferred from origin and cannot be written in ordinary source:
kernel parameters are device storage and `workgroup_storage` results are
workgroup storage. The concrete semantic descriptor also carries one signed
element stride per dimension, an element offset, owner and lifetime, and the
inferred address space.

A host-side subview is constructed explicitly, for example:

```python
positions = storage.view(
    shape=(vertex_count, 3),
    strides=(8, 1),
    offset=0,
    access="read",
)
```

The corresponding kernel parameter is annotated
`TensorView[f32, (vd.dyn, 3), read]`. Shape constraints are source type
arguments. Concrete strides and offset are layout metadata, not core source
type identity. Runtime binding verifies static extents and resolves every
`vd.dyn` extent from the supplied descriptor.

`T` may be any recursively ABI-stable Value element: Scalar, fixed Tensor,
Tuple, or Struct. Aggregate elements retain their canonical product layout.
Backend lowering may expand them into Scalar leaf descriptors over the same
owner allocation, but that expansion is not observable in source typing,
ownership, access, or dispatch semantics.

Compute artifacts must not specialize for a concrete runtime layout. Shape,
signed element strides, and offset are dispatch descriptor values, and every
logical index is projected to the owner's physical element index before
backend lowering.

Do not feed `TensorStorage`, `TensorView`, or `GraphBuffer` extents into
kernel `_lower`, `specialize`, or compute `finalize` `shape_facts`. Annotation
static extents may be recorded in the Program. `vd.dyn` stays `-1` on the
Value shape; borrowed Storage does not invent a compile-time byte length.
C++ bind/invoke reads shape, strides, offset, and byte length from the bound
buffer. Python must not paper over GPU `finalize` by baking a launch shape
into the native artifact. Graphics `shape_facts` exist only for
image/attachment extents.

Language-level typed shape, strides, and offset use units of the recursively
resolved leaf element. Compiler reflection and `PROGRAM_VERSION` manifests
record static shape constraints and the entry-owned semantic metadata field
sequence, never concrete dispatch values. The selected StageArtifact
implementation records one aggregate physical metadata carrier and its target
location. Runtime descriptors record byte strides and byte offsets after
Tensor and Struct layout is resolved. Runtime validation performs one checked
byte-to-element conversion. External APIs must state whether supplied layout
values are element or byte units; implicit unit conversion is forbidden.

A view is legal when every in-bounds logical index maps within its owner.
Writable views must be internally injective: distinct logical indices cannot
name the same location. Read-only overlapping views may be admitted by an
explicit backend capability, but overlap is never inferred to be safe.
Negative strides are view semantics because they change the base/offset and
address mapping; they are not Tensor Value layout.

Views may share one owner without being internally overlapping. Disjoint
writable projections may be borrowed simultaneously. Potentially overlapping
writable projections, or a writable projection aliasing an active reader,
require rejection unless an explicit synchronization/effect rule proves the
access safe.

Loading through a view materializes a Value independent of physical layout.
Storing performs the inverse projection:

```text
TensorView load  : TensorView[T, shape, read] x indices -> T
TensorView store : TensorView[T, shape, write] x indices x T -> ()
```

The notation describes semantics, not a promise that a whole dynamic view is
copied at once; scalar and sub-Tensor indexing obey the same rule.

`vd.workgroup_storage(T, shape=(...))` creates a workgroup-address-space
`TensorView` with read-write access and contiguous row-major layout. Every
extent must be a positive compile-time integer after specialization. Literal
and captured host constants are legal; device-runtime values are not. The
combined allocations of a compute entry, after canonical ABI layout, fit the
target's limit: 64 KiB on the CPU, 48 KiB on CUDA, 32 KiB on Vulkan, OpenGL,
Metal, and DirectX, and 16 KiB on OpenGL ES. The frontend rejects a kernel over
64 KiB for every target; compiling for a target rejects one over that target's
limit. Every recursively
ABI-stable Value element is legal. There is no dynamic shared-memory form,
stride argument, offset argument, or `workgroup_array` compatibility spelling.

### 3.3 Interleaved attributes

Interleaved structured storage is a core dense layout. For a record
`[position(3), normal(3), uv(2)]`, field projections may expose:

- position: shape `(N, 3)`, outer stride `8`, offset `0`;
- normal: shape `(N, 3)`, outer stride `8`, offset `3`;
- UV: shape `(N, 2)`, outer stride `8`, offset `6`.

Each projection is internally injective although all three share one owner.
Field projection from `TensorStorage[Vertex]` is the canonical form. A typed
view over `RawBuffer` is permitted only for an exact byte ABI.

### 3.4 RawBuffer

`vd.interop.RawBuffer` is a low-level host/runtime boundary for copying
externally defined bytes into an owned allocation with explicit alignment and
typed view construction. The source buffer is never a mutable alias of the
runtime allocation; host mutation occurs only through claim-scoped
`TensorView` operations. `RawBuffer` is not a source-language type: the
frontend parser/model must reject it in kernel, shader, and shared-function
annotations. It provides no implicit element type or shape.

The public `Buffer` spelling is removed. A shaped kernel storage parameter uses
`TensorView`; ownership uses `TensorStorage`; untyped host bytes use
`vd.interop.RawBuffer`. Typed backend-facing IR uses
`!vernon.tensor_view<element, shape, access, address_space>`; only opaque runtime
allocation handles retain device-buffer terminology.

The current baseline does not claim byte-address device operations, unsized
trailing-array layouts, or CUDA/Vulkan external-memory import. Those require
separate ownership, synchronization, bounds, and lifetime contracts before
they become supported interop features.

### 3.5 Dense-only core

Core Storage is dense. The current contract has no SNode/layout tree, transparent sparse
Tensor layout, or sparse Value type. CSR, COO, blocked-grid, hash-grid, and
other sparse structures are library data structures composed from dense
`TensorStorage` and, where necessary, `RawBuffer`. Their capacity, indexing,
allocation, failure, and synchronization policies remain explicit.

## 4. Resource types

`Texture` and `Sampler` are opaque Resource handles. A sampled texture is
`Texture[dimension, sample_type]`, where `dimension` is `2d`, `3d`, `cube`,
`2d_array`, or `cube_array` and `sample_type` is `f32`, `i32`, or `u32`. A
storage texture is `Texture[dimension, format, access]`, where `dimension` is
`2d`, `3d`, or `2d_array`,
`access` is `read`, `write`, or `read_write`, and format is one whose row in
`source/include/VernonFormats.def` allows `storage`: every uncompressed color
format except `rgb8_unorm`, `rgb32_float`, `rgb9e5_ufloat`, and the sRGB and
BGRA formats. A device may support fewer. Block-compressed formats are only
sampled, as `f32`.

Texture queries and sampling use resource-specific operations; they are not
ordinary TensorView loads or stores. Sampler state is separate from sampled
storage. Resource format, dimensions, binding, and backend capabilities are
validated at entry interfaces and reflected in pipeline metadata.

A Module may pass one Texture to a storage parameter of one call and a sampled
parameter of a later call, as a bloom chain samples the level it just
stored. The Module orders the calls by the Texture's resource versions, and
the image needs both usages (runtime/image_resources.md section 3).

The supported texture operation regions are:

- `texture_sample(texture, coordinates)` and
  `texture_sample(texture, sampler, coordinates)` use implicit LOD and are
  fragment-only;
- `texture_sample(texture, coordinates, lod)` uses an implicit sampler and is
  valid in vertex and fragment stages;
- `texture_sample(texture, sampler, coordinates, lod)` is valid in compute,
  vertex, and fragment stages;
- `texture_sample_bias(texture, sampler, coordinates, bias)` adds a floating
  Scalar `bias` to the level the implicit derivatives select and is
  fragment-only;
- `texture_size(texture[, lod])` is valid in vertex and fragment stages and
  requires an integer scalar LOD when present;
- `texture_load` and `texture_store` operate on storage Textures with integer
  coordinates and enforce the declared read/write access;
- `texture_load(texture, coordinates)` also fetches one texel of the base
  level of a sampled `2d`, `3d`, or `2d_array` Texture, with integer
  coordinates, in vertex and fragment stages. A `cube` or `cube_array`
  Texture has no texel space and is rejected.

An `i32` or `u32` sampled Texture is read with `texture_load` only, because
integer formats are not filterable; `texture_sample` on it fails with
`integer textures are read with texture_load, not texture_sample`.

Sampling coordinates are floating Tensor Values with rank determined by the
Texture dimension, and sampling LOD is a floating Scalar. Arrayed dimensions
follow SPIR-V: the layer is the last coordinate component and `texture_size`
appends the layer count. A `cube_array` layer selects a whole cube.

| Dimension | Sample coordinates | Texel coordinates | `texture_size` |
|---|---|---|---|
| `2d` | `(u, v)` | `(x, y)` | `(w, h)` |
| `3d` | `(u, v, w)` | `(x, y, z)` | `(w, h, d)` |
| `cube` | `(x, y, z)` direction | — | `(w, h)` |
| `2d_array` | `(u, v, layer)` | `(x, y, layer)` | `(w, h, layers)` |
| `cube_array` | `(x, y, z, cube)` | — | `(w, h, cubes)` |

One Texture entry parameter cannot mix implicit and explicit sampler forms in
the same stage, whether it is sampled directly or through helpers. Implicit
sampling creates a deterministic sampler interface binding.

## 5. Ownership, borrowing, and effects

A TensorStorage owns its allocation. A TensorView borrows one owner and cannot
outlive it. A dispatch borrows every view for the complete asynchronous device
use, not merely for the duration of the host call. The runtime retains owners
until completion and rejects host mutation, destruction, or incompatible
borrows while device work is outstanding.

`wait()` on a TensorStorage, RawBuffer or TensorView blocks until every
device write submitted to the owner has completed, and copies nothing: the
host copy stays stale until a host read synchronizes it. A failure of that
write raises from `wait()`. On the CPU, where calls return after their work
completes, it returns at once.

Typed semantic nodes record effects independently from types:

- `read(owner, region)`;
- `write(owner, region)`;
- `atomic(owner, region, ordering, scope)`;
- `barrier(ordering, scope)`;
- `fragment_discard`;
- Resource-specific query/sample effects.

`discard_fragment()` is a no-argument statement intrinsic returning nothing
(distinct from `vd.discard`, the attachment load operation). It is valid in a
`@fragment` entry and in helpers reachable only from fragment entries; its
`fragment_discard` effect propagates to callers, and a vertex or compute entry
that reaches it fails with `discard_fragment() is not available in this shader
stage`. It may appear in non-uniform control flow any number of times. It
terminates the fragment invocation: no later statement runs and the fragment
writes no color, depth, or stencil output, so statements after it in the same
block are unreachable and are neither typed nor lowered. Derivatives and
implicit-LOD sampling after a `discard_fragment()` reached non-uniformly within
a quad are undefined; sample before discarding. It never enters a derivative
path. Lowering is [`../program/fragment_discard.md`](../program/fragment_discard.md).

`atomic_add`, `atomic_min`, `atomic_max`, and `atomic_exchange` accept i32/u32
writable `TensorView` elements. `atomic_add` additionally accepts f32/f64 when
the selected target profile has a legal native or integer-compare-exchange
implementation for that type and scope. A rank-one atomic accepts one scalar
index; a higher-rank atomic requires a tuple containing exactly one index per
dimension. Scope is inferred from the Storage address space: workgroup storage
uses workgroup scope and device storage uses device scope. Unsupported
type/scope/target combinations are rejected during capability validation.
The source ordering is `relaxed`: a backend may emit a stronger ordering when
its legal lowering cannot represent relaxed ordering, but must never weaken a
requested ordering.
Read/write effects include projected regions where statically known, and an
atomic read-modify-write also marks its owner writable for runtime
synchronization. Unknown overlap is conservatively aliasing.

`scatter(storage, index, value)` is a statement intrinsic: `storage[index] =
value` on device `TensorView` storage, at an index the ownership proof of
[`compiler/invocation_index_ownership.md`](../compiler/invocation_index_ownership.md)
cannot establish, such as a destination taken from a scan or a sort. The
author asserts that no two invocations of one launch store to the same
element; when two do, the element holds one of the stored values, and which
one is unspecified. Indexing follows ordinary stores, one index or a tuple
with one per dimension. It has no value, rejects workgroup storage (whose
lanes can be proven or use atomics), and fixes no grid axis of the dispatch
contract. A read of a scattered element by another lane after a workgroup
barrier is still rejected as unproven communication. Its effects,
autodiff and lowering are those of the ordinary store; in the IR it is
`vernon.store` with the `distinct` unit attribute. The assertion is checked
by running `vernon_dsl.lib.Distinct` over the indices
([`device_library.md`](device_library.md)), which counts collisions.

`subgroup_size`, `subgroup_lane`, `subgroup_add`, `subgroup_min`,
`subgroup_max`, `subgroup_shuffle`, `subgroup_count` and
`subgroup_exclusive_count` exchange values within a subgroup of a compute
workgroup. The collective ones are reached under workgroup-uniform control
flow, like `workgroup_barrier()`, in workgroups of a multiple of 32
invocations; their results are not workgroup-uniform. Types, rules and
lowering are in [`subgroups.md`](subgroups.md).

`workgroup_uniform(x)` returns the scalar `x` and asserts that every
invocation of the workgroup holds the same value, so a value loaded from
storage, such as a total read back from workgroup storage after a barrier,
may bound a loop or branch that contains barriers or collective subgroup
operations. It is valid in compute entries only and takes one scalar. The
assertion is not checked: a value that differs between invocations makes
the barriers it controls undefined. Without it, validation counts any value
loaded from storage or computed from a lane id as lane-varying
([`tensor_view.md`](tensor_view.md) section 7). In the IR it is
`vernon.workgroup_uniform`.

Every compute entry carries a compiler-derived `vernon.dispatch_contract`.
Its `unit_grid_axes` and `requires_unit_workgroup` constraints are residual
conditions of the ordinary-write injectivity proof. The lemmas (affine
unique-axis, unsigned mixed-radix, workgroup leader, and the serialized
single-invocation fallback) are
[`compiler/invocation_index_ownership.md`](../compiler/invocation_index_ownership.md).
All public direct, cooked,
AOT, graph, and autodiff dispatch paths validate this contract before
allocation, staging, mutation, or submission. A failed constraint is an error;
the runtime never serializes the dispatch. Constant ordinary writes therefore
require a unit grid and unit workgroup, while unconstrained multi-invocation
accumulation must use a formal accumulation or atomic operation.

TensorView bounds, writable injectivity, physical identity, and overlap use
the shared native validation model. Distinct allocation identities and
non-overlapping byte spans prove disjointness; regular strided views may also
use stride-lattice congruence. An unproven writable overlap is rejected.
Semantic acceptance never depends on enumerating elements or on an
element-count threshold.

Ordinary `@func` code may carry Storage and Resource effects through explicit
parameters and may use atomics, barriers or subgroup operations where their
concrete entry stage permits them. Those effects propagate through the call
graph and are checked against parameter access and the concrete entry stage;
uniform control and store ownership are judged at each call, as if the helper
were written in its caller. Shared
`@func(shared=True)` code remains host/device-pure and cannot use Storage or
device-only Resource operations. Kernels and graphics entries may perform
effects allowed by their stage and parameter access modes. Host runtime
allocation, uploads, dispatch, downloads, and resource lifetime are not parsed
device-language expressions.
Multi-node ordering, render state, resource transitions, and cross-backend
synchronization are canonical Program and linked-schedule semantics. They
are not shader-language semantics.

## 6. Functions, interfaces, and specialization

- The currently registered `@kernel`, `@vertex`, and `@fragment` decorators
  declare externally visible entries. Future graphics entry decorators must
  register a distinct stage kind and topology rules. Parameters and non-`None`
  results require annotations.
- `@func` declares a non-recursive, stage-polymorphic helper. Parameter and
  result annotations may be partial; every reachable specialization must
  resolve completely.
- `@func(shared=True)` is limited to host/device common Values and pure
  operations.
- Functions accept required positional parameters only. Device calls do not
  have Python keyword-argument semantics.
- Helpers specialize by qualified declaration, concrete argument types,
  enabled features, and captured constants. Ordering, symbols, and cache keys
  are deterministic.
- Unreachable helpers are pruned. Unreachable generic bodies have no
  diagnostic obligation.
- Calls resolve by name: `vd.dot`, `vernon_dsl.dot` and a bare `dot` all name
  the `dot` intrinsic, and the `vd.tensor` and `vd.storage` constructors keep
  their namespace (`vd.tensor.zeros`). A function the module defines shadows
  the intrinsic of its name; calling the shadowed intrinsic by its qualified
  name is an error ("this module's function 'dot' shadows 'vd.dot'"), since
  Python mode would run the intrinsic there.

At a direct compute boundary, a `Tensor` parameter is a snapshotted immutable
Value and accepts a compatible NumPy array or immutable host Tensor Value. It
does not accept `TensorStorage` or `TensorView`. A `TensorView` parameter
accepts a compatible `TensorStorage` owner as its canonical full view or an
explicit subview; a raw NumPy array is not implicitly allocated as Storage.
A `TensorView` parameter that no kernel the Program traces reads accepts the
same arguments on every backend, host or device resident, as one a kernel
reads: whether a parameter is read depends on what the call traced, not on its
declaration.
Every asynchronous dispatch retains borrowed owners until completion.

Graphics transport does not change semantic category. A
`Tensor[..., attribute()]` is one immutable per-invocation Value sourced from
a host-bound vertex stream, and a `Tensor[..., uniform()]` is an immutable
Value even if a backend uses a buffer physically. Direct shader addressing,
stores, and atomics require `TensorView[..., resource()]`.

Graphics leaves are placed per leaf: `uniform(set=None, binding=None)` on a
by-value leaf and `resource(set=None, binding=None)` on a TensorView, Texture
or Sampler leaf. `set` is the leaf's group, its update-frequency partition,
and a leaf without it is in set 0; `binding` pins the leaf to that binding of
its set, and the compiler assigns every unpinned binding at the pipeline link
after reserving the pinned ones. Groups and packing are defined by
[`placement.md`](placement.md).

Kernel parameters bind in argument order: set 0, at the flattened binding of
their argument
([`../../proposals/program/group_partitions.md`](../../proposals/program/group_partitions.md)
proposes Kernel placement by `set`).
A Kernel parameter or params leaf annotated with `resource(...)`, or with
`uniform(...)` that gives a set or binding, fails with
`kernel parameters bind in argument order; set and binding apply only to graphics stages`.

A fragment output's element type follows its color target's component class:
`f32` for `float` and `unorm` formats, `u32` for `uint`, and `i32` for `sint`,
with the format's component count (`u32` for `r32_uint`,
`Vector[u32, 2]` for `rg32_uint`). A mismatch fails with a diagnostic
containing `fragment output type does not match color target format`. Integer
color targets cannot blend (`integer color targets cannot blend`), and a
render pass clears them with integers in the format's range.

`varying(interpolation)` qualifies a vertex output field and the matching
fragment input. `Interpolation.PERSPECTIVE` is the default for floating
varyings, `LINEAR` interpolates in screen space, and `FLAT` takes the
provoking vertex's value; which vertex provokes is backend-defined. Integer
varyings are `FLAT` by default, and any other mode on one fails with a
diagnostic containing `integer varyings must be flat`. Both stages must
declare the same mode, or pipeline planning fails with a diagnostic containing
`varying interpolation differs between stages`.

A persistent `ProgramAsset` wraps exactly one executable Program. Its
`program=` is a compute Kernel, a `vd.pipeline(...)` graphics pipeline, an
initialized Module, or a supported explicit Program transform. Standalone
compute and graphics executables normalize to one-node Programs. Modules may
compose compute and graphics Nodes in one static Program DAG.

`Module.forward()` returns the resources it publishes, or nothing. A forward
that returns nothing must write one of its inputs: a `write` or `read_write`
Texture or Tensor argument, or a render pass's attachments. That write is the
Program's caller-visible side effect and is published `in_place`, so an
asynchronous invocation accepts it
([`../program/execution_manifest.md`](../program/execution_manifest.md)
section 12). A forward that neither returns a resource nor writes an input
fails with a diagnostic containing `must return a Program buffer or write one
of its inputs`.

Each graphics entry carries an explicit stage kind. A target-independent stage
registry validates `vd.pipeline(...)` topology and ordering. The registered
graphics topology is `vertex -> fragment`. Future stage additions can extend
topology validation through a versioned compiler contract.

Generated builtin functions are the preferred authoring API.
`builtin("...")` remains a low-level entry-interface annotation and uses the
same closed stage/direction/type registry.

Imported DSL declarations are loaded through the source module graph without
executing Python. Captured constants must belong to the deterministic
constant-expression subset and are part of specialization identity. A Struct
keeps its declared class name in emitted source, reflection, and host Values
whichever module declares it, so two different reachable Structs with one name
are rejected with `conflicting declarations named`; imported helpers are
module-qualified. A module-level `NAME = expression` is a module constant when
the expression is a compile-time expression (section 6.2) over literals and
other module constants, local or imported, that folds to an `int`, `float`,
`bool` or `str`; `INV_PI = 1.0 / PI` with `PI` imported from another file is
one, and so is `MODEL = ROOT + "/model.glb"`. A `str` constant is a string
literal where it is used, which only Host code accepts. Other
modules import a constant by name or read it through an imported module, and
every use is replaced by its value. Importing an assignment that does not fold
is rejected with `is not a compile-time constant`, and a constant whose value
depends on itself with `depends on itself`. The design rationale for
sections 6.1 through 6.6 is in
[`static_specialization.md`](static_specialization.md).

### 6.1 Specializations and variants

`vd.specialization(name, kind)` declares a compile-time value whose kind is
`bool`, `i32`, `u32`, `f32`, `f64`, `vd.type` (section 6.6), or `vd.format`
(section 6.6.1); `vd.feature(name)` is the `bool` form. A specialization key binds declared
names to values. Specialization values and `When` branches are compile-time
inputs, not runtime Python conditions.

`ProgramAsset` explicitly enumerates canonical keys through `variants=`, whose
keys may name specializations the asset module declares or imports. Compute
Kernel, Kernel-VJP, and graphics Pipeline assets accept every kind, and both
graphics stages share one key. Module and Module-VJP assets require the empty
key because their child specialization choices are authored explicitly in the
Module graph. There is no independent public shader-variant selector.

The source module graph is the only authority that checks a key against its
declarations: a name no reachable declaration has is rejected with
`requested undeclared specialization`, a kind that differs from the
declaration with `is declared as`, and a missing value where it is used. An
unassigned scalar fails with `missing specialization`, an unassigned Boolean is
false, and a type specialization has no default.

### 6.2 Compile-time expressions and static branches

A compile-time expression contains only literals, module constants,
specialization names, and these operators, which evaluate with Python
semantics:

- `==` and `!=` on every specialization kind;
- `<`, `<=`, `>`, `>=`, `+`, `-`, `*`, `/`, `//`, `%`, and `**` on numeric
  kinds;
- `and`, `or`, `not`.

A type specialization compares only with `==` and `!=` against a type
reference: a declared Struct or params class, a scalar type, or another type
specialization. Any other use in a compile-time expression fails with
`a type specialization compares only with == and != against a type reference`.

When the test of an `if`, `elif`, or conditional expression references a
specialization, the whole test must be a compile-time expression; otherwise
compilation fails with `specialization condition mixes runtime values`. Such a
branch is static:

- it is decided when the key is bound, before method resolution,
  reachability, and typing;
- only the selected branch remains; discarded branches have no diagnostic
  obligation and contribute no callees, resources, or reachability;
- a name bound only in a discarded branch is undefined afterwards.

A module referenced only from a discarded branch is still loaded and recorded
as a dependency. Any other use of a scalar specialization is a typed constant.

A dimension of a kernel's `workgroup_size` may be an `i32` or `u32`
specialization, as in `@vd.kernel(workgroup_size=(LANES, 1, 1))`. Each key
substitutes its value, so one kernel source compiles at several workgroup
sizes, and its body may size workgroup storage and stride its loops by the same
name. A launch whose key lacks the value, or gives one that is not positive,
fails with `takes its workgroup size from specialization`. Any other kind of
dimension fails with `workgroup_size must contain three positive integers or
integer specializations`.

`for k in vd.static(range(...))` is a compile-time loop: its bounds must be
compile-time expressions, which may also name enclosing static loop
variables, and it is expanded in the same pass, each copy of the body seeing
`k` as an integer literal. Its rules and diagnostics are in
[`static_loops.md`](static_loops.md).

### 6.3 Conditional parameters

`When[condition, T]` accepts any compile-time expression as `condition`. A
disabled parameter is absent from the entry interface, host call signature,
reflection, and Program parameters, and using it in a selected branch fails
with `disabled value`. Attribute and varying locations are assigned before any
`When` is evaluated, so disabled parameters keep stable reservations. Resource
bindings are planned after evaluation, so disabled resources take no binding.

The host evaluates annotations with each specialization name bound to its
value in the key (a type specialization to its class or scalar type), and a
`When` annotation resolves to its wrapped type; the host's parameter set comes
from the specialized entry. A `Specialization` object refuses `bool()`,
ordering, and arithmetic, so on Python 3.11 through 3.13 a module whose
annotations contain conditions other than `==` and `!=` needs
`from __future__ import annotations`.

### 6.4 Params

A `@vd.params` class declares named entry parameters with no physical
meaning: an entry parameter of a params type is exactly its leaves, declared
in field order under their dotted paths, and placement and packing never look
at the class. Its fields are `TensorView`, `Texture`, and `Sampler`
resources; Values, including Structs, which bind as immutable uniforms in
graphics stages and as ordinary Value parameters in Kernels; vertex
attributes; and nested params. A field takes every annotation an entry
parameter of its type takes (`attribute`, `builtin`, `varying`, `uniform`,
`resource`), with its location and placement (section 6), so a params class
places its leaves the same way wherever it is used. A field cannot declare a
`When` condition (`params field cannot declare a When condition`), and a
params parameter takes no annotation at its use site (`params parameter
cannot declare interface metadata`). Graphics TensorView fields follow the
read-only rule of
[`../program/graphics_storage_reads.md`](../program/graphics_storage_reads.md).

A params value is not a Value. It appears only as an entry parameter, a
helper parameter, a forwarded argument, or the receiver of a field access or
method call. It cannot be constructed in device code, assigned to a local,
returned, compared, used as a Struct field or a Tensor or TensorView element,
or passed to `@func(shared=True)` code (`params cannot be`). Methods are
`@vd.func`, cannot reassign fields, and a params class has no `shared`
option.

Each leaf is an entry interface item named by its dotted path, for example
`material.noise`, in reflection, Program parameters, host keyword binding, and
derivative paths. On the host the class is a plain immutable container that
binds its fields by keyword: `Hologram(params=HologramParams(...),
noise=texture)` binds leaf by leaf. Each leaf is placed like a parameter of
its own (section 6), and its `set` is its group. Attribute
leaves take vertex-input locations and belong to no group: after the entry's
explicit locations are placed, unlocated attribute leaves take the first
free ranges in flattened declaration order.

Every backend accepts every params leaf kind, including Struct and Tuple Value
leaves in GPU Kernels; leaf scalar types still follow target capabilities.
Kernels, Pipelines, and `Module.forward()` accept params. `Module.forward()`
params parameters must be annotated, and `forward` may pass a params value to
the Kernels and Pipelines it calls or construct one from leaves it holds.

Differentiation treats a params value leaf by leaf under
[`../autodiff/contract.md`](../autodiff/contract.md) section 3. A VJP `wrt` or
`outputs` path naming a params root, or a nested params, is shorthand for its
leaves in field order: for `wrt` every floating Value leaf (Struct and Tuple
Values expanded to floating fields) and whole floating TensorView leaf, for
`outputs` the writable floating TensorView leaves. A root with no such leaf
fails with `names params with no ... leaves`. Expansion happens per
specialization key, before the paths become the transform identity.

### 6.5 Typed method resolution

`x.m(...)` resolves on the inferred Struct or params type of `x` during
typed helper specialization, not by syntactic lookup of the receiver. Generic
helpers may call methods on unannotated parameters, and each helper
specialization resolves its calls independently. Methods are reachable only
through resolved calls, so unreachable methods are pruned without diagnostics.
A missing method fails at the call site with `'T' has no method 'm'` and the
helper specialization chain. Methods are not first-class values.

### 6.6 Type-valued specializations

`vd.specialization(name, vd.type)` declares a specialization whose value is a
`@vd.params` class, a `@vd.struct` class, or a scalar type.

- The name is a type wherever a type is allowed: `material: MATERIAL` for a
  params class, `Annotated[MATERIAL, uniform()]` for a Struct in a graphics
  stage, a `TensorView[ELEMENT, ...]` element, or a constructor call
  `ELEMENT(x)`.
- At key binding, the module that defines the value joins the source module
  graph as if imported; the template's own imports are unchanged.
- `variants=` and Kernel and Pipeline `specializations=` take the class or
  scalar type itself, for example `{MATERIAL: Hologram}`. The frontend loads
  the declaration from its defining source and never executes that module.
- Conformance is checked at each use, not declared.

A declared type's canonical identity is `<module>:<Class>`. For a source in a
regular package (its directory holds `__init__.py`), `<module>` is the import
name, counted from the first ancestor directory that is not a package, so a
checkout, an editable install and an installed wheel agree. That directory
must be one Python imports the package from: the project root or its `src/`
directory, a `sys.path` entry, or any directory outside a project (an
installed wheel). Otherwise it is the source path relative to that source's
own project root (the nearest directory containing `pyproject.toml`), with
`.` separators and no `.py` suffix. A regular package nested in namespace
packages, `<root>/a/b/pkg/` with no `a/__init__.py`, is therefore
`a.b.pkg`, the name Python imports it by, never `pkg`. The type may belong to a different project than the template it
specializes: the graph loads it from its declaring file, and its modules
import absolutely from their own project root before the template's. Two
modules of different projects with the same module name fail with
`share the project module path`, because the name prefixes their emitted
symbols.

An absolute import is resolved, without running anything, in this order: the
importing file's directory; for a package module, the directory its package
is imported from (a `src/` layout); the importing file's project root; the
program's project root. After those come `sys.path` entries and then the
`sys.meta_path` finders of editable installs. A source found through the last
two joins the graph only if it imports `vernon_dsl`. Any other module, such as
the standard library or `numpy`, stays a Python import that DSL code cannot
name, and so does `vernon_dsl` itself, except its device library
`vernon_dsl.lib` and that package's modules
([`device_library.md`](device_library.md#small-matrices)). A symbol imported
from a module that itself imports it under that name resolves to the module
defining it, so a package re-exports its modules' declarations. The module graph cache keys on `sys.path`. Variant keys are scoped to one Program, so identities need only be
unique among one Program's variants: types from two files with one identity
in the same Program fail with `share the identity`. A scalar type's identity is
its scalar name. A class without such a
module-level path fails with `type value has no portable identity`, and a value
that is neither fails with
`type specialization requires a declared type or scalar type`. A missing
assignment fails where it is used with `missing type specialization`.

#### 6.6.1 Format specializations

`vd.specialization(name, vd.format)` declares a specialization whose value is a
color texture format, for example `vd.rgba8_unorm`. It selects pipeline state,
not source: its only use is as a color format in a graphics Pipeline's
`vd.target_formats(colors=...)`, so one Pipeline declaration cooks one variant
per attachment format, for example a format the presentable surface reports.

- A value that is not a color format fails with
  `requires a color texture format`.
- A Pipeline's key must assign exactly the format specializations its color
  targets name: an extra one fails with
  `requested format specialization(s) the pipeline's color targets do not name`,
  a missing one with `missing format specialization(s)`.
- Format assignments are removed from the key before the source module graph
  binds it, so the shader source and its compiled stages do not depend on them.
  Naming one in device code fails with `not visible to device code`, and a
  format assignment in the key of any asset other than a graphics Pipeline
  fails with
  `format specialization(s) select graphics pipeline color target formats only`.
- A format's canonical identity is its format name, such as `rgba8_srgb`.

Variants that differ only in format share compiled stage bytes but each own
their stage contracts, because the contract records the attachment formats.

### 6.7 Processing order and identity

Project processing order is:

1. load and validate source imports;
2. bind captured constants and the canonical typed specialization key:
   substitute specialization values, decide static branches, remove disabled
   `When` parameters, and load type-valued modules;
3. normalize generated builtins;
4. prune to selected entries and validate the call graph;
5. infer, specialize, and validate typed semantic nodes and effects,
   resolving method calls and flattening params;
6. lower typed nodes;
7. validate target capabilities and materialize artifacts.

Semantic cache identity includes `COMPILER_CONTRACT_VERSION`,
`PROGRAM_VERSION`, all source dependency digests (including each type value's
defining module graph), entry, the typed specialization key (type values by
canonical identity), annotation-static shape constraints and interfaces,
captured constants, workgroup size, helper specializations, and
derivative-transform identity. Two keys that differ only in a type value never
share frontend results. Concrete dynamic TensorView descriptors remain
invocation data as defined in [`tensor_view.md`](tensor_view.md). Diagnostics
include source path, one-based line and column, and a stable reason string.

## 7. Stable syntax target and deferred ergonomics

The current core statement subset is `pass`, expression statements, simple local or
indexed assignment, annotated assignment, augmented assignment, `return`,
`if`, `range` loops, `while`, loop `else`, `break`, and `continue`. Return may
terminate a nested structured region; break and continue target the nearest
enclosing loop.

A string literal that is the first statement of a module, function or class
is a docstring, as in Python. It is documentation only: the frontend drops it
before typing, and a body that holds only a docstring is empty. Any other
string expression statement is rejected.

The expression subset includes names, numeric and Boolean literals, arithmetic,
bitwise operators and shifts on integers, unary operations (`~` on integers),
one comparison, calls, indexing, Tensor/Tuple/Struct construction, and
constant Tuple indexing. A left or unsigned right shift by the bit width or
more, or by a negative amount, is 0, and a signed right shift by such an
amount fills with the sign, as in numpy. Supported attributes are immutable
Struct fields, `.shape` on rank-one-or-greater Tensor/TensorView values, and
rank-one Tensor swizzles over `xyzw`/`rgba`; color aliases canonicalize to the
corresponding positional mask.

The portable floating-point math surface includes `sin`, `cos`, `tan`,
`acos`, `asin`, `atan`, `atan2`, `tanh`, `exp`, `log`, `sqrt`, `rsqrt`,
`floor`, `ceil`, `round`, `trunc`, `sign`, `fma`, `abs`, `min`, `max`, `pow`,
`clamp`, `isnan`, and `isfinite`, plus vector `dot`, `cross`, `norm`,
`normalize`, and `reflect`. Their semantics, including `round` rounding half
to even and `sign` keeping NaN, are in
[math_intrinsics.md](math_intrinsics.md).
`atan2(y, x)` follows the conventional quadrant-aware argument order.
`min(a, b)` is `a if a < b else b`, `max(a, b)` is `a if a > b else b`, and
`clamp(x, low, high)` is `min(max(x, low), high)`. So a NaN in either operand,
or two equal operands such as `0.0` and `-0.0`, select the second operand, on
every backend and in compiled host code. These are x86's `minsd`/`maxsd`; the
IEEE 754-2019 `minimum`/`maximum`, which propagate NaN and order `-0.0` below
`0.0`, cost several instructions more per call on x86 and are not used.
On integers, `abs`, `min`, `max`, `clamp`, `dot`, `cross`, and `@` keep the
integer type; signed `abs` of the minimum value wraps, as in numpy, and `min`/
`max` compare signed or unsigned by the declared element type. Integer `**`
is rejected.

`//` floors on every numeric type. On floats it is numpy's `floor_divide`:
the result is `floor` of the exact quotient, `-0.0` when that quotient is a
negative zero, and `a / b` when `b` is zero.

Comparing two Tensors, or a Tensor and a scalar, is elementwise and yields a
bool Tensor of the Tensor shape, as in numpy and WGSL. A bool Tensor has no
single truth value: a condition must reduce it with `any(mask)` or
`all(mask)`. `select(condition, a, b)` picks `a` where the condition is true
and `b` elsewhere, in the argument order of `np.where` and HLSL; a scalar
condition picks whole values and a bool Tensor condition picks elements of
values with its shape.

Tuple destructuring, short-circuit `and`/`or`, conditional expressions,
dynamic `range`, `break`, `continue`, and nested/early return are implemented
current phases under `COMPILER_CONTRACT_VERSION`. Compute autodiff accepts
pure-Value early returns and literal-bounded loops with one dynamic leading
`if condition: break` guard; general dynamic `range`, `while`, `continue`, and
loop-local return remain deferred. Chained comparisons, recursion, dynamic allocation, exceptions,
generators, arbitrary classes, Python list/dict semantics, and Python object
mutation remain deferred.

`range(start, stop, step)` evaluates its arguments once before entering the
loop. Integer literals and dynamic `i32` bounds are accepted; `u32` values
require an explicit cast. Positive and negative steps follow Python's exclusive
stop semantics. A literal zero step is a compile error. A dynamic zero step is
a runtime contract violation and must never silently execute zero iterations.
Fixed-width overflow must terminate the range rather than wrap into an
unbounded loop. A target without a legal contract-violation mechanism must
reject dynamic step values during capability validation. Phase 5B control flow
outside the accepted compute-autodiff subset above remains deferred until
separate derivative and tape policies are specified.

Frontend acceptance guarantees well-typed Vernon IR, not that every target
implements every operation. Unsupported target/type/stage combinations fail
explicitly and never silently narrow or change semantics.

## 8. First-order autodiff

The complete normative design is
[`../autodiff/contract.md`](../autodiff/contract.md).
Autodiff transforms specialized, validated typed IR and never executes Python
to trace a function.

The initial public reverse-mode surface is one transform:
`vd.ad.vjp(program, wrt=..., outputs=..., planning_policy=...)`. It produces a
program whose execution returns primal outputs and a pullback. `outputs` may
select public output paths and `planning_policy` selects a supported
deterministic planning policy; neither is a custom derivative-rule surface.
Applying the pullback to explicit output cotangents returns gradients for the
canonical input paths selected by `wrt`.
One floating Scalar output may omit its cotangent and uses seed `1`.
Tensor/aggregate outputs may not omit cotangents and are never implicitly
reduced.

Authored Kernel and graphics entry signatures do not change. The language has
no `grad_or_not`, `requires_grad`, implicit `.grad`, global gradient clearing,
or context that silently executes backward work. `program_asset()` remains the
only cookable declaration; a VJP is represented by a declarative
`ProgramExpression` in its `program=` operand.

Floating-point Scalar leaves are differentiable. Tensor, Tuple, and Struct
Values derive adjoint structure recursively from floating leaves. Floating
Scalar and immutable Tensor gradients are ordinary Values. A differentiated
TensorView or mutable Storage input produces newly owned gradient Storage.
A TensorView's gradient is shaped as the view's owner rather than as the view:
the differentiated views of one owner share one gradient Storage, which each
view's gradient accumulates into where that view lies (aliased views add), and
which is zero where no differentiated view lies.
The backward compiler ABI receives that Storage as a writable TensorView
argument, with dynamic extents preserved in its descriptor; it is not returned
as a fixed-shape Value.
Integer, Boolean, Resource handle, sampler state, and opaque leaves are
non-differentiable unless a custom operation rule consumes them without
requesting a gradient. Gradients never change primal type or identity.

The compiler-internal `ProgramGraph` for one specialized program represents
typed Value flow, structured control flow, Storage effects, aliases, saved
Values, and reverse dependencies. It is not a host orchestration graph.
Stateful differentiation requires legal mutation functionalization, bounded
tape, effect-preserving reverse traversal, alias/race validation, and
deterministic or capability-checked gather/scatter accumulation.

Arithmetic, casts, Tensor construction, `matmul`, and supported math intrinsics
use versioned built-in VJP rules. Graphics Program VJP is not a supported
capability and is rejected during Program capture. There is no public graphics
custom-rule API in this contract. Texture handles and sampler state remain
non-differentiable.

Applying `vd.ad.vjp` to a Module produces explicit forward, backward, and
residual Program topology. Runtime executes that topology without a separate
host pass graph.

A Module VJP binds inputs once with
`step.bind(name=value, ..., gradients={name: storage})`, as a Program
instance binds its parameters (`../program/execution_manifest.md` section
5). The bound VJP is called with the remaining `forward()` parameters, in
order. Its pullback writes the gradient of each bound input in `wrt` into
that input's gradient Storage, replacing its contents, and returns those
Storages, the same objects on every application; the gradients of unbound
inputs are newly owned. A gradient Storage `gradients` omits is allocated by
`bind` with the input's shape and element type; a supplied one must have
them and must not alias a bound input. Binding neither copies nor freezes
an input: writes to it between calls are seen by the next call, while a
pullback reads it as of its forward call, as for every input the backward
graph reads. `step.bind` requires every `forward()`
parameter to be positional and DSL-annotated.

JVP, full-Jacobian materialization, convenience `grad` aliases, implicit
gradient accumulation, nested transforms, Hessians, and Hessian-vector
products are outside the initial public surface.

## 9. Legacy migration

- Host runtime `Tensor` ownership becomes `TensorStorage`.
- Kernel storage parameters become `TensorView[T, shape, access]`.
- Pure fixed-shape computation values remain `Tensor[T, static_shape]`.
- Removed `Buffer` becomes a typed `TensorView` or runtime-only
  `vd.interop.RawBuffer`.
- `Array[T, N]` is not introduced; use `Tensor[T, (N,)]`.
- `Vector` and `Matrix` are rank aliases; v3 `vec`, `mat`, `vec*`, and `mat*`
  spellings are rejected.
- V3 addressability metadata becomes explicit Storage typing and access mode.
- Physical shape/stride/offset metadata moves from Tensor Value concepts to
  TensorView descriptors.
- `workgroup_array` becomes `workgroup_storage` directly; no alias remains.

Removed v3 aliases must not create a fourth semantic category or distinct
cache identity.

## 10. Feature status

| Area | Legacy implementation | Current normative target | Deferred |
| --- | --- | --- | --- |
| Tensor | Fixed numeric aggregate; entry addressability metadata | Immutable Value with recursively ABI-stable Value elements and logical shape only | Dynamic-shape Value |
| Ownership | Runtime `Tensor`; removed `Buffer` | `TensorStorage`, borrowed `TensorView`, runtime-only `vd.interop.RawBuffer` escape hatch | General allocator model |
| Layout | Backend/runtime details | Dense strided views, AoS field projections, explicit alias rules | Transparent sparse layouts and SNode trees |
| Aggregates | Nominal immutable Struct; Vector/Matrix constructors | Tensor, structural Tuple, nominal Struct; no Array | Enums and tagged unions |
| Effects | Typed read/write records | Region-aware reads/writes, relaxed i32/u32 atomics, capability-checked f32/f64 atomic add, and typed barriers | Additional atomic operations/orderings and full race model |
| Autodiff | No public transform | First-order compute Program VJP over typed Programs and stateful Kernels; graphics paths fail closed | Graphics VJP/custom rules, JVP, full Jacobians, convenience aliases, and higher-order AD |
| Control flow | Tuple destructuring, short-circuit expressions, early return, dynamic range, break, and continue | Current subset plus explicitly AD-covered flow | Unrestricted recursion and Python-only control flow |
| Rendering | Typed graphics stages, textures, samplers | Same model with versioned rasterization/visibility/depth/blend/texture VJP boundaries | Graphics derivatives without explicit accepted custom rules |

## 11. Workload expressiveness

A dense fluid simulation uses TensorStorage grids, TensorView stencil
projections, pure numerical helpers, and multiple host-ordered compute
dispatches. Sparse acceleration is a library data structure, not a transparent
Tensor layout. Stateful fluid gradients remain gated on mutation, tape,
checkpoint, reverse traversal, and the program-internal autodiff graph.

PBR and SSR use Value Tensors and Structs for local calculations,
TensorView/Texture inputs for scene data, Sampler resources for filtering, and
graphics or compute entries for passes. Their primal execution does not
require arbitrary Python objects. First-order derivatives apply only to the
pure typed arithmetic or explicitly differentiable primitives, not visibility
or raster decisions.

## 12. Current contract acceptance gates

The current `COMPILER_CONTRACT_VERSION` may be declared implemented only when:

- every public term in this document maps to one typed semantic category;
- Tensor element legality, nested normalization, and Struct boundaries have
  parser, inference, ABI, cache-identity, and backend tests;
- TensorStorage ownership, TensorView shape constraints, layout units, lifetime, projection,
  injectivity, and alias diagnostics have CPU reference tests and backend
  parity tests where supported;
- rank-1 Tensor replacement of Array is consistent across constructors,
  interfaces, reflection, and diagnostics;
- Resource operations remain distinct from Storage operations;
- first-order transforms, built-in versioned rules, rejection of public custom
  rules and higher-order transforms, and non-differentiable boundaries have
  deterministic tests;
- v3 migration diagnostics and compatibility aliases are versioned;
- unsupported target combinations fail explicitly;
- cache identity and generated symbols remain deterministic;
- static specialization meets section 6: an integer static branch prunes the
  callees and type errors of discarded branches, and a `When` resource
  disappears from the interface when disabled, for Kernels and graphics
  stages; graphics Pipeline assets cook and render with integer and type
  variants; params with every leaf kind work in Kernels and both graphics
  stages on every backend, reject every misuse with its diagnostic, place
  each leaf by its own annotation, and yield dotted-leaf VJP cotangents; one
  generic helper calls the same method on two params classes; a template that
  does not import its material cooks against two params values whose
  frontend results never alias and whose source edits invalidate only their
  own keys; manifest keys carry checkout-independent type identities;
- fluid simulation, PBR/SSR, and first-order autodiff examples compile within
  their stated boundaries.

Until every gate in this document passes, unchecked sections remain unavailable
as end-to-end guarantees even though the frontend reports the current compiler
contract version.
