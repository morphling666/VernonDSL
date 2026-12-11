# VernonDSL Unified Language Contract

> **Status: normative single source of truth across GPU Kernels / Graphics Pipelines and HostLang.**
> Every language frontend (`frontend/`, `hostlang/`), lowering pass, runtime, and bindgen target MUST conform to this
> contract. Any divergence between GPU and Host semantics for a shared construct is a compiler bug.

## 1. Type Taxonomy (Four Disjoint Tiers)

Every VernonDSL type belongs to **exactly one** of four tiers. No decorator or type constructor may cross tier
boundaries.

| Tier | Types / Decorators | Compile-Time Fixed Size? | Nestable in `Tensor` / `Vector` / `Matrix` / `TensorView` / `TensorStorage`? | GPU Kernel / Pipeline | `@vd.host` (HostLang) |
|---|---|---|---|---|---|
| **1. Pure SSA Value** | Scalars (`bool`, `i32`, `u32`, `i64`, `u64`, `f16`*, `f32`, `f64`), `@vd.enum` (`IntEnum` `i32`), `Tensor[SSA, shape]` (`Vector[SSA, N]`, `Matrix[SSA, R, C]`), `Tuple[SSA, ...]`, Pure-SSA `@vd.struct` (all fields recursively Pure SSA) | **Yes** (canonical Value ABI) | **Yes — ALL Pure SSA types** | Yes (*`f16` device-only) | Yes (except `f16`) |
| **2. GPU Entry Params** | `@vd.params` | No (flattened to dotted leaves at entry) | **No** | Entry parameters only | Launch-arg bundle only |
| **3. Device Storage & Resources** | `TensorView[SSA, shape, access]`, `Texture*`, `Sampler`, `workgroup_storage[SSA, shape]` | No (device descriptor/handle) | **No** | Yes | `TensorView` (view over memory) |
| **4. Host Memory & Runtime** | Host-only `@vd.struct` (holds `@vd.handle` / `Optional`), `@vd.handle` (opaque 64-bit handle), `Optional[T]`, `TensorStorage[SSA, shape]`, `list[T]`, `dict[K, V]`, `str`, `@vd.host` class (mutable place) | Host runtime / C ABI | **No** | **No** | Yes |

### 1.1 Pure SSA Closure Law

The set of **Pure SSA Value** types is defined inductively:

1. **Scalars**: `bool`, `i32`, `u32`, `i64`, `u64`, `f16` (device-only), `f32`, `f64`.
2. **Enums (`@vd.enum`)**: C-style fieldless `enum.IntEnum` with compile-time integer literal members and fixed
   `i32` (`int32_t`) representation.
   - Because Python's `enum.IntEnum` models named integer discriminants rather than algebraic sum types, `@vd.enum` is
     strictly fixed-size `i32` (GPU + Host portable).
   - Rust-style **Variants / Tagged Unions** carrying typed per-branch payloads are a distinct future construct (e.g.
     `Union` / `@vd.variant` + `match`), never conflated with `@vd.enum`; when introduced, a variant whose branches
     are all Pure SSA will be Pure SSA (`align(tag + max(sizeof(branch_i)))`), whereas one containing Host memory or
     handles will be Host-only.
3. **Fixed Tensors**: `Tensor[T, static_shape]`, `Vector[T, N]`, `Matrix[T, R, C]` where `T` is a Pure SSA Value.
   Nested Tensors canonicalize by shape composition (`Tensor[Tensor[T, inner], outer] == Tensor[T, outer + inner]`);
   `@vd.struct` boundaries remain nominal.
4. **Tuples**: `Tuple[T0, ..., Tn]` where every `Ti` is a Pure SSA Value.
5. **Structs (`@vd.struct`)**: nominal immutable product values (acyclic, copy-by-value, `vd.replace`, C ABI
   `VH_STRUCT`). Their tier is derived automatically from their fields:
   - If **every field** is recursively a Pure SSA Value → **Pure SSA Value** (Tier 1; usable in GPU kernels/pipelines,
     `Tensor`/`Vector`/`Matrix`, `TensorView`, `TensorStorage`, and Host).
   - If any field is a `@vd.handle` or `Optional[Pure SSA | @vd.handle | @vd.struct]` (directly or transitively) →
     **Immutable Host Value** (Tier 4; usable in `@vd.host`, `@vd.extern`, `list`, `dict`, and bindgen, and rejected
     in GPU kernels/pipelines and inside `Tensor`/`TensorView`/`TensorStorage`).
   - Heap-owning containers (`str`, `list`, `dict`, `TensorStorage`, `Optional[str]`), mutable `@vd.host` classes, and
     device resources (`TensorView`, `Texture`, `Sampler`, `@vd.params`) are **never** allowed in `@vd.struct`.

**Consequences:**
- Every Pure SSA Value has a deterministic, compile-time-known canonical byte size and alignment (Value ABI).
- **Every Pure SSA Value** (scalar, enum, Pure-SSA struct, tuple, vector, matrix, tensor) can be nested inside:
  - `vd.Vector[SSA, N]` / `vd.Matrix[SSA, R, C]` / `vd.Tensor[SSA, shape]`
  - `vd.TensorView[SSA, shape, access]`
  - `vd.TensorStorage[SSA, shape]` (Host side excludes `f16`)
- Putting `@vd.handle`, `Optional[T]`, Host-only `@vd.struct`, mutable `@vd.host` classes, `str`, `list`, `dict`,
  `TensorStorage`, `TensorView`, `Texture`, `Sampler`, or `@vd.params` inside a GPU kernel/pipeline or as an element
  of `Tensor` / `TensorView` / `TensorStorage` is a compile error.

### 1.2 Explicit Separation of `@vd.struct`, `@vd.params`, and `@vd.host`

The top-level aggregate decorators stay strictly partitioned into three orthogonal concepts:

| Decorator | Semantics | Allowed Fields | Mutability | Where Usable |
|---|---|---|---|---|
| `@vd.struct` | Immutable nominal value record (C ABI `VH_STRUCT`, copy-by-value); tier derived automatically from fields | Pure SSA Values, `@vd.handle`, other `@vd.struct`, `Optional[SSA \| handle \| @vd.struct]` (NO heap-owning containers or mutable `@vd.host` classes) | Immutable (`vd.replace`, copyable by value, no heap ownership) | Pure-SSA fields → GPU + Host + `Tensor`/`TensorView`/`TensorStorage`. Contains `@vd.handle`/`Optional` → Host-only (`@vd.host`, `@vd.extern`, `list`, `dict`, bindgen; **never** GPU or `Tensor`/`TensorView`/`TensorStorage`) |
| `@vd.params` | GPU kernel / pipeline entry parameter bundle | Pure SSA Values, `TensorView`, `Texture`, `Sampler`, nested `@vd.params` | Entry bundle only | GPU kernel / pipeline entry signatures only |
| `@vd.host` (class) | Host mutable state object (place, single-owner) | Pure SSA Values, `@vd.struct`, `@vd.handle`, `Optional[...]`, `str`, `list`, `dict`, `TensorStorage`, nested `@vd.host` class | Mutable in place (borrow-checked, move semantics) | `@vd.host` only |

## 2. Single Authoritative Intrinsics & Math Contract

All portable math, classification, reduction, selection, and linear-algebra intrinsics are declared **once** in
`python/vernon_dsl/language/intrinsics_spec.py` (`MATH_INTRINSICS`, `PORTABLE_INTRINSICS`).

- **Inference** (`frontend/inference_core.py`), **GPU lowering** (`frontend/lowering.py`), **Host frontend**
  (`hostlang/frontend.py`), **Host LLVM emitter** (`hostlang/llvm_emitter.py`), and **Python mode** (`intrinsics.py`)
  MUST all derive from or match `language/intrinsics_spec.py`.
- No backend may maintain a separate hand-copied subset of portable intrinsics.

### 2.1 Portable Intrinsics Set (Shared GPU + Host)

| Group | Intrinsics | Operands | Result |
|---|---|---|---|
| Unary float | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `tanh`, `exp`, `log`, `sqrt`, `rsqrt`, `floor`, `ceil`, `round`, `trunc` | float scalar or float Tensor | same type |
| Unary numeric | `abs`, `sign` | numeric scalar or numeric Tensor | same type |
| Binary float | `atan2`, `pow` | 2 float scalars or Tensors (common type) | common type |
| Binary numeric | `min`, `max` | 2 numeric scalars or Tensors (common type) | common type |
| Ternary float | `fma` | 3 float scalars or Tensors (common type) | common type |
| Ternary numeric | `clamp` | 3 numeric scalars or Tensors (common type) | common type |
| Vector / Tensor float | `normalize(v)`, `norm(v)`, `reflect(d, n)` | float Tensor(s) | `normalize`/`reflect`: Tensor; `norm`: scalar |
| Vector / Tensor numeric | `dot(a, b)`, `cross(a, b)` | numeric Tensors (`cross`: 3-component vector) | `dot`: scalar; `cross`: 3-component vector |
| Matrix / Linear algebra | `matmul(a, b)` / `a @ b` | non-scalar numeric Tensors (compatible dims) | contracted Tensor |
| Classification | `isnan(x)`, `isfinite(x)` | float scalar or float Tensor | `bool` or `bool` Tensor of same shape |
| Reduction / Selection | `any(x)`, `all(x)`, `select(cond, t, f)` | `bool` / `bool` Tensor (`select`: compatible `t`, `f`) | `any`/`all`: `bool`; `select`: broadcast shape |
| SSA Tensor constructors | `vd.tensor.zeros(T, shape)`, `vd.tensor.full(T, shape, v)`, `vd.tensor.eye(T, n)` | compile-time shape & scalar/SSA element type | Pure SSA `Tensor[T, shape]` |

### 2.2 Standard Library (`vernon_dsl.std`) Policy

- **`vernon_dsl.std.math`**: Pure-SSA math helpers built **on top of canonical `Vector` / `Matrix` / `Tensor`,
  `vd.tensor.*` constructors (`zeros`, `full`, `eye`), and portable intrinsics**, decorated with `@vd.func(shared=True)`
  so both GPU and Host code share one implementation. Never duplicates `Vector[f32, 3]` as a custom `@vd.struct Vec3`,
  never duplicates `vd.tensor.eye`/`zeros`/`full`, and never re-implements builtin `clamp`/`min`/`max`/`dot`/`cross`.
- **`vernon_dsl.std.rng`, `std.collections`, `std.json`**: Explicitly Host-only utility libraries built on Host
  runtime types (`@vd.host` class, `list`, `dict`, `str`, `Optional`).

## 3. Core vs Device-Only vs Host-Only Feature Matrix

| Feature | Core (Shared GPU + Host) | Device-Only (GPU Kernel / Pipeline) | Host-Only (`@vd.host`) |
|---|---|---|---|
| Pure SSA types (`Scalar`, `@vd.enum`, `Tensor`/`Vector`/`Matrix`, `Tuple`, `@vd.struct`) | Yes (`f16` device-only) | `f16` | — |
| Arithmetic, bitwise, comparison, boolean ops, casts | Yes | — | — |
| Tensor value constructors (`Tensor`/`Vector`/`Matrix`, `vd.tensor.zeros`/`full`/`eye`), slicing, `.at[...].set/.add`, `vd.replace` | Yes | — | — |
| Control flow: `if`/`elif`/`else`, `while`, `for i in range(...)`, `break`, `continue`, `match` | Yes | `vd.static(range(...))` | `for` over `list`/`dict`/`enumerate`/`zip`, `with`, `try`/`except HostError`, `raise` |
| Portable math & logical intrinsics (§2.1) + `@` (`matmul`) | Yes | — | — |
| `@vd.func(shared=True)` pure helpers & struct methods | Yes | `@vd.kernel`, `@vd.vertex`, `@vd.fragment`, `@vd.func` | `@vd.host` functions/methods, `@vd.extern` |
| Device memory & intrinsics | — | `TensorView`, `Texture*`, `Sampler`, `workgroup_storage`, `atomic_*`, `scatter`, `workgroup_barrier`, `subgroup_*`, `discard`, autodiff | — |
| Host memory & runtime | — | — | `TensorStorage` + `vd.storage.*` (`zeros`, `empty`, `zeros_like`, `empty_like`, `from_values`), `list`, `dict`, `str`, `@vd.host` class (mutable place), Host-only `@vd.struct` (immutable value), `@vd.handle`, `Optional[T]` + `None` narrowing, comprehensions, f-strings, `Final` const tables, `del`, `in`/`is` |

## 4. Frontend Modularity & Anti-Divergence Invariants

To prevent silent divergence between GPU and Host frontends:

1. **Single Intrinsics Registry**: `python/vernon_dsl/language/intrinsics_spec.py` is the ONLY table of portable
   intrinsics. `frontend/inference_core.py` and `hostlang/frontend.py` import directly from it.
2. **Single Type-Rules Module**: `python/vernon_dsl/frontend/type_rules.py` is the ONLY definition of Pure SSA Value
   legality, `@vd.struct` vs `@vd.host` class field legality, and `Tensor`/`TensorView`/`TensorStorage` element
   legality.
3. **Decomposed Inference**:
   - `frontend/inference_core.py`: shared SSA expressions, operators, intrinsics, slicing/updates, core control flow.
   - `frontend/inference_device.py`: GPU/device-only inference (`DeviceInference`).
   - `frontend/inference_host.py`: Host-only inference (`HostInference`).
   - `frontend/inference.py`: clean public facade (`infer_module(..., host=...)`) eliminating ad-hoc `if self.host:`
     branching in core expression/statement dispatch.
4. **Automated Anti-Divergence Tests**: `python/tests/test_unified_language_contract.py` verifies at test time that:
   - The portable intrinsics set is identical across `intrinsics_spec.py`, `intrinsics.py`, `hostlang/frontend.py`,
     and `inference_core.py`;
   - All Pure SSA types (`Scalar`, `@vd.enum`, Pure-SSA `@vd.struct`, `Tuple`, `Tensor`) compose inside
     `Tensor[SSA, shape]` and `TensorView`/`TensorStorage`;
   - `@vd.struct` rejects all heap-owning types (`str`, `list`, `dict`, `TensorStorage`, `Optional[str]`, mutable
     `@vd.host` class) and automatically classifies structs holding `@vd.handle` or `Optional` as Host-only Values
     rejected in GPU kernels and inside `Tensor`/`TensorView`/`TensorStorage`.
