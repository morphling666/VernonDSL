# Unified Specialization, Static Polymorphism, and Variants

Status: proposed. Records the unified compile-time specialization and
polymorphism design across Device and Host, complementing
[`../specs/language/unified_contract.md`](../specs/language/unified_contract.md),
[`../specs/language/contract.md`](../specs/language/contract.md) section 6,
and [`host/protocols.md`](host/protocols.md).

## 1. Motivation

VernonDSL already has a single four-tier type system and single portable
intrinsic surface across Device and Host, but compile-time parameterization
and polymorphism remain asymmetric:

- Device code uses `vd.specialization(name, kind)` and `vd.feature(name)` for
  program-level variants (values, types, and formats), `vd.When[cond, T]` for
  conditional parameters, static `if` pruning, and `vd.static(range(...))`.
- Host code uses `TypeVar` on generic `@vd.extern` declarations and has no
  user-defined generic classes/functions, no `vd.When` field/parameter pruning,
  and no closed sum type with typed payloads.

Keeping two separate syntaxes for compile-time type parameters
(`vd.specialization("M", vd.type)` vs `TypeVar("M", bound=Material)`) causes
two problems:

1. **Redundant language surface** — the same concept (compile-time type
   monomorphization) has different spellings in Device and Host.
2. **Broken Python static tooling** — Pyright, mypy, and IDE completion only
   recognize `typing.TypeVar` (and PEP 695 type parameters) as type variables;
   a function call such as `vd.specialization("M", bound=Material)` cannot
   carry `Protocol` bounds into Python type checkers.

Conversely, replacing module-level value specializations with bare annotations
like `NAME: vd.Const[i32] = 3` loses object identity at Python runtime (putting
`NAME` as a key in `variants=[{NAME: 64}]` evaluates to `{3: 64}`) and breaks
cross-module disambiguation.

This proposal closes the language with three orthogonal, zero-GC building
blocks that work identically across Device, Host AOT, and Host Python mode,
while staying 100% compatible with the minimum supported **Python 3.11**
release runtime.

## 2. Design Overview

| Need | Mechanism | Runtime Cost |
|---|---|---|
| Closed runtime polymorphism (events, states, shapes, ASTs) | `@vd.variant` / tagged `Union` + exhaustive `match` | Fixed-size inline tag + max payload (zero boxing) |
| Compile-time type parameterization & interface bounds | `typing.TypeVar` (with optional `bound=Protocol`) + `typing.Generic[T]` | Monomorphized (zero vtable) |
| Compile-time value parameterization & conditional pruning | `vd.const(...)` + `vd.When` + static `if` + `vd.static` | Partially evaluated & pruned at compile time |

### Priority Order

1. **Tagged Union (`@vd.variant` / `Union`) + exhaustive `match`** — solves
   95% of real ECS, gameplay, protocol, and scripting polymorphism with fixed
   inline layouts, reflection, JSON serialization, and hot-reload support.
2. **Unified compile-time specialization (`TypeVar` + `vd.const` + `vd.When`)**
   — unifies Device variants with Host generics and static feature pruning
   under one `module_graph` partial-evaluation pass.
3. **Static `Protocol` bounds** — adds early compile-time interface checking
   and IDE completion on top of `TypeVar` without runtime vtables.

## 3. Tagged Unions (`@vd.variant`)

`@vd.enum` remains strictly C-style `IntEnum` (`int32_t`). Closed sum types
with typed payloads are a separate construct (`@vd.variant` or tagged `Union`):

- **Layout:** fixed-size inline `{ tag, payload }` where `payload` has the
  maximum size and alignment of all variants (zero heap boxing, zero vtable).
- **Tier closure (automatic from payload types, matching `@vd.struct`):**
  1. **Pure SSA Value (copyable, no drop):** all variant payloads are Pure SSA
     Values — usable on GPU and inside `Tensor` / `TensorView` / `TensorStorage`.
  2. **Immutable Host Value (copyable, no drop):** payloads include `@vd.handle`,
     Host-only `@vd.struct`, or `Optional` of them (no heap ownership) — usable
     in Host code and across C ABI `VH_STRUCT`, rejected in GPU and `Tensor` /
     `TensorStorage`.
  3. **Owned Host Place (single-owner move semantics + tag-dispatched drop glue):**
     any arm carries a heap-owning type (`str`, `list`, `dict`, `TensorStorage`,
     or mutable `@vd.host` class), generalizing `Optional[str]` to arbitrary
     multi-arm sum types. `match` binds arm payloads either as borrow-checked
     views (forbidding mutation/move of the scrutinee while the arm is active)
     or by moving out of the scrutinee.
- **Exhaustiveness:** `match` over a variant checks every arm at compile time.
- **Parity:** in Python mode each arm is a distinct typed value matched by
  `match` / `case`, identical to compiled code.

## 4. Unified Compile-Time Parameterization

### 4.1 Type Parameters: `TypeVar` Only (Python 3.11+)

Compile-time type parameters use standard Python `typing.TypeVar`,
`typing.Generic`, and `typing.Protocol` everywhere, replacing
`vd.specialization(..., vd.type)`:

```python
from typing import Generic, Protocol, TypeVar
import vernon_dsl as vd

class Material(Protocol):
    def evaluate(self, uv: vd.Vector[vd.f32, 2]) -> vd.Vector[vd.f32, 3]: ...

M = TypeVar("M", bound=Material)
T = TypeVar("T")
```

- **Python 3.11 compatibility:** every construct (`TypeVar`, `Generic`,
  `Protocol`, `T | None`, `match`/`case`, `Final`, `Annotated`) is native in
  Python 3.11. PEP 695 bracket syntax (`def f[T](...)` / `class Box[T]:`,
  introduced in Python 3.12) is intentionally not used or required so every
  VernonDSL source file runs unchanged on Python 3.11+.
- **Static tooling:** Pyright and mypy check `Protocol` method names,
  signatures, and generic return inference natively with zero plugins.
- **Device variants:** `M` is already a unique, hashable Python object with
  `M.__module__` and `M.__name__`, so `variants=[{M: PbrMaterial}]` works
  directly.
- **Host multi-instantiation:** the same `TypeVar` parameterizes generic
  functions (`def sort(xs: list[T]) -> None`) and generic classes
  (`class RingBuffer(Generic[T])`), allowing `RingBuffer[i32]` and
  `RingBuffer[f32]` to coexist in one program.

### 4.2 Value Parameters: Module-Level `vd.const` Only

Compile-time value parameters (`bool`, `i32`, `u32`, `f32`, `f64`, `vd.format`)
have one spelling — module-level `vd.const(name, kind, default=...)`,
replacing both `vd.feature` and value `vd.specialization`:

```python
# lighting.py
USE_SHADOW = vd.const("USE_SHADOW", bool, default=False)
CASCADES = vd.const("CASCADES", vd.i32, default=3)
COLOR_FMT = vd.const("COLOR_FMT", vd.format)
```

- **Type-checker stub:** `def const(name: str, kind: type[T], default: T = ...) -> T: ...`
  so Pyright/mypy sees `USE_SHADOW: bool` and `CASCADES: i32` and type-checks
  `if USE_SHADOW:`, arithmetic, and `vd.When[USE_SHADOW, ...]` natively on
  Python 3.11+.
- **Runtime object:** returns a hashable `ConstSpec` object carrying
  `(defining_module, name, kind, default)` so it serves directly as a dict
  key in `variants=[{M: PbrMaterial, USE_SHADOW: True, CASCADES: 4}]` and
  `HostModule(..., specializations={USE_SHADOW: True})`.
- **Shared across module & imports:** avoids threading build/variant flags
  through every helper, struct, and graphics stage.
- **Orthogonal to `Final`:** `Final[...]` declares immutable runtime
  `.rodata` tables (never specialized or pruned); `vd.const` declares
  compile-time specialization constants.
- **Why no parameter-level const generics (`vd.Const[T]`):** ordinary runtime
  parameters (`descending: bool = False`) are already optimized by LLVM
  inlining and constant propagation; fixed-shape helpers already monomorphize
  on inferred Tensor shapes; and Python's static type system cannot express
  dependent return types such as `Vector[f32, n]` referencing a value parameter
  without breaking Pyright/mypy. Omitting parameter-level const generics keeps
  the language surface to exactly two compile-time primitives (`TypeVar` and
  `vd.const`).

### 4.3 Cross-Module Canonical Identity

Both `TypeVar` and `vd.const` reuse the canonical `<canonical_module>:<Name>`
identity rule already defined for declared types in
[`../specs/language/contract.md`](../specs/language/contract.md) section 6.6:

- **Shared via import:** importing `from lighting import CASCADES` or
  `from materials import M` refers to the single specialization
  `lighting:CASCADES` / `materials:M`. Binding it once in `variants=` applies
  to every module that imported it.
- **Collision-free across distinct modules:** `lighting.py` declaring
  `SCALE = vd.const("SCALE", vd.f32)` (`lighting:SCALE`) and `post.py`
  declaring `SCALE = vd.const("SCALE", vd.f32)` (`post:SCALE`) are distinct
  Python objects and distinct canonical manifest keys; both can be bound
  simultaneously in one variant dict `{lighting.SCALE: 1.0, post.SCALE: 2.0}`.
- **Explicit manifest keys:** an optional explicit key (for stability across
  module renames) is validated across the loaded module graph and fails closed
  if two distinct declarations claim the same explicit key.

### 4.4 Single Compile-Time Evaluation & Pruning Pass

Once a specialization environment `{symbol -> concrete type or const value}`
is bound (whether from a program-level `variants=` / `specializations=` key or
a local generic instantiation), Device and Host run the exact same
`module_graph` partial-evaluation pass before type checking:

1. **Static branches (`if <const_expr>:` / `elif` / conditional expression):**
   evaluated before method resolution and typing; discarded branches have no
   diagnostic obligations and contribute no callees, fields, or resources.
2. **Conditional members & parameters (`vd.When[<const_expr>, T]`):**
   - On Device: removes disabled entry parameters and `@vd.params` leaves.
   - On Host: removes disabled function/method parameters and disabled
     `@vd.struct` / `@vd.host` class fields from memory layout, C headers, and
     `VhType` reflection.
3. **Static loop unrolling (`for k in vd.static(range(<const_expr>)):`):**
   expanded in the same pass for both Device and Host.

### 4.5 Python Mode Parity for Host Specializations

In Python mode, `HostModule(source, registry, specializations={...})` executes
the **specialized AST** produced by `module_graph` (after static branch
pruning, `vd.When` parameter/field removal, and `vd.static` unrolling), rather
than executing raw unspecialized Python source. This guarantees:

- discarded static branches are never executed in Python mode;
- disabled `vd.When` fields and parameters disappear identically in Python
  mode and AOT C ABI;
- one specialization engine is the single source of truth for Device, Host
  AOT, and Host Python mode.

## 5. Relation to `proposals/host/protocols.md` and Explicit Non-Goals

- **Static `Protocol` vs C function tables:** in-language generic polymorphism
  uses static dispatch via `TypeVar(..., bound=Protocol)` across both GPU and
  Host. The C function-table reflection proposed in
  [`host/protocols.md`](host/protocols.md) serves strictly the Host-to-C++
  engine/plugin boundary (an external engine holding `(instance_ptr, vtable)`),
  not in-language boxed `list[dyn Protocol]` containers.
- **Explicit non-goals (permanently excluded to keep VernonDSL small and
  predictable):**
  - class inheritance;
  - in-language dynamic dispatch (`dyn Trait` / boxed heterogeneous lists);
  - garbage collection, `Rc`, or `RefCell` (shared mutable state uses
    single-owner arenas/indices or `@vd.handle` ECS entities);
  - heap-capturing closures (optional future `lambda` arguments, if ever
    added, must be strictly non-escaping and compile-time inlined).

## 6. Transitional Compatibility

When implementation begins:

1. Generalize `module_graph` specialization binding to accept canonical
   `<module>:<Name>` identities for both `TypeVar` and `ConstSpec`.
2. Keep `vd.feature(name)` and `vd.specialization(name, kind)` as thin
   transitional wrappers over `vd.const` / `TypeVar` while existing shader
   assets and tests migrate.
3. Remove the transitional wrappers once all repository shaders and tests use
   the unified surface.
