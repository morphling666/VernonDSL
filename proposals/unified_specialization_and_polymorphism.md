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
| Closed runtime polymorphism (events, states, shapes, ASTs) | Named tagged `Union` (`A \| B` / `Union[A, B]`) + exhaustive `match` | Fixed-size inline tag + max payload (zero boxing) |
| Compile-time type parameterization & interface bounds | `typing.TypeVar` (with optional `bound=Protocol`) + `typing.Generic[T]` | Monomorphized (zero vtable) |
| Compile-time value parameterization & conditional pruning | `vd.const(...)` + `vd.When` + static `if` + `vd.static` | Partially evaluated & pruned at compile time |

### Priority Order

1. **Tagged Union (`A | B` / `Union[A, B]`) + exhaustive `match`** — solves
   95% of real ECS, gameplay, protocol, and scripting polymorphism with fixed
   inline layouts, reflection, JSON serialization, and hot-reload support,
   without adding a dedicated `@vd.variant` decorator.
2. **Unified compile-time specialization (`TypeVar` + `vd.const` + `vd.When`)**
   — unifies Device variants with Host generics and static feature pruning
   under one `module_graph` partial-evaluation pass.
3. **Static `Protocol` bounds** — adds early compile-time interface checking
   and IDE completion on top of `TypeVar` without runtime vtables.

## 3. Tagged Unions (`A | B` / `Union[A, B]`)

`@vd.enum` remains strictly C-style `IntEnum` (`int32_t`). `@vd.struct`
remains strictly non-owning copy-by-value (`str`, `list`, `dict`, and
`TensorStorage` are never fields of `@vd.struct`). Closed sum types with typed
payloads use standard Python 3.11 union type aliases — requiring no
`@vd.variant` decorator:

```python
from typing import Annotated, TypeAlias
import vernon_dsl as vd

@vd.struct
class Idle:
    pass

@vd.struct
class MoveData:
    dx: vd.f32
    dy: vd.f32

@vd.host
class Error:
    code: vd.i32 = 0
    message: str = ""

Event: TypeAlias = Idle | MoveData | Error
# Optional reflection metadata uses Annotated, matching field metadata:
InputEvent: TypeAlias = Annotated[Idle | MoveData, vd.meta(category="input")]
# Value / scalar / string unions work directly as well:
ScalarOrText: TypeAlias = vd.i32 | vd.f32 | str
```

### 3.1 Declaration Rules & Automatic Flattening

- **Named alias for ABI & reflection:** a top-level union alias
  (`Name = A | B`, `Name: TypeAlias = A | B`, `Union[A, B]`, or
  `Annotated[A | B, vd.meta(...)]`) defines a named tagged union with a stable
  C `typedef struct`, reflection name, and declaration-order tags
  (`0, 1, ...`). Exported `@vd.host` boundaries and `@vd.host` class fields
  require a named union alias (whereas `T | None` / `Optional[T]` remains
  `Optional[T]`, and `Event | None` is `Optional[Event]`).
- **Permitted member types:** `@vd.struct` (including empty marker structs),
  mutable `@vd.host` classes, scalars (`bool`, `i32`, `u32`, `i64`, `u64`,
  `f32`, `f64`), `str`, `@vd.enum`, `@vd.handle`, fixed-shape
  `Vector`/`Matrix`/`Tensor`, and other named unions.
- **No duplicate member types:** every member type in a union must be
  distinct. When two cases share the same payload shape with different
  semantics (e.g. `Ok` vs `Err` both holding `i32`), wrap them in distinct
  lightweight `@vd.struct` types.
- **Automatic flattening (Python 3.11 parity):** nesting a union alias
  directly inside another union flattens it in declaration order, matching
  Python 3.11's `types.UnionType` and Pyright/mypy:
  ```python
  Inner: TypeAlias = Idle | MoveData
  Outer: TypeAlias = Inner | Error  # flattens to Idle | MoveData | Error (tags 0, 1, 2)
  ```
  If a member appears twice across flattened unions (e.g. `A | B` combined
  with `B | C`), deduplication or rejection follows a single clear rule:
  duplicate members in the flattened set are rejected at compile time so tag
  indices remain unambiguous.
  To preserve an independent inner tag (non-flattened nesting), store `Inner`
  as a field of a `@vd.struct` or `@vd.host` class and include that wrapper
  class in `Outer`.
- **No containment cycles:** a union cannot directly or transitively contain
  itself by value (through structs, `@vd.host` classes, or other unions).

### 3.2 Layout, Ownership Tiers, and C ABI

- **Layout:** fixed-size inline `{ int32_t tag; union { ... } payload; }`
  where `payload` has the maximum size and alignment of all member types (zero
  heap boxing, zero vtable; if all members are zero-sized empty structs, the
  layout reduces to `{ int32_t tag; }`).
- **Tier closure (automatic from member types, matching `@vd.struct`):**
  1. **Pure SSA Value (copyable, no drop):** all member types are Pure SSA
     Values (scalars, fixed `Vector`/`Matrix`/`Tensor`, Pure SSA `@vd.struct`s,
     or nested Pure SSA unions) — copyable with no drop glue, valid in `Final`
     `.rodata` tables and GPU / `Tensor` contexts.
  2. **Immutable Host Value (copyable, no drop):** members include Host-only
     non-owning types (`@vd.handle`, `@vd.enum`, Host-only `@vd.struct`, or
     `Optional` of them) — usable in Host code and `Final` tables, rejected on
     GPU and in `Tensor`/`TensorStorage`.
  3. **Owned Host Place (single-owner move semantics + tag-dispatched drop glue):**
     any member is heap-owning (`str`, mutable `@vd.host` class, `list`,
     `dict`, `TensorStorage`, or an owning nested union) — generalizes
     `Optional[str]` to arbitrary multi-arm sum types with tag-dispatched
     `fini` and deep-copy helpers.
- **Reflection & JSON:** exposed as `VH_KIND_VARIANT` in `VhType` with each
  member recorded in declaration order (tagged `0, 1, ...`) and serialized as
  externally tagged JSON `{"MoveData": {"dx": 1.0, "dy": 2.0}}` /
  `{"Idle": {}}` / `{"str": "hello"}`, preserving `vd.meta(...)` from
  `Annotated[...]`.

### 3.3 Construction, Upcasting, and Exhaustive `match`

- **Direct construction & implicit upcasting:** values are constructed as
  ordinary member types (`Idle()`, `MoveData(dx=1.0, dy=2.0)`, `Error()`,
  `"text"`, `vd.i32(7)`). Wherever a union type `Event` is expected (annotated
  binding `e: Event = MoveData(...)`, function argument, `return`, container
  element, field assignment), the compiler implicitly wraps the member into
  `Event` with its tag (moving owned values such as `@vd.host` instances or
  `str`).
- **Exhaustive `match`:** `match` over a union checks every flattened member
  type at compile time:
  ```python
  match event:
      case Idle():
          ...
      case MoveData(dx, dy):
          ...
      case Error(code=c, message=m):
          ...
  ```
  - Supports class patterns (`MoveData(dx, dy)`, `Error(message=m)`),
    as-patterns (`case Error() as err:`, `case vd.i32() as n:`,
    `case str() as s:`), OR patterns (`case Idle() | MoveData():` with zero
    captures), wildcard (`case _:`), and duplicate / missing-arm diagnostics.
  - For owned unions, `match` binds arm payloads as borrow-checked views
    (forbidding mutation or move of the scrutinee while the arm is active) or
    moves out of the scrutinee.
- **Python 3.11 & static tooling parity:**
  - `@vd.struct` and `@vd.host` classes define `__match_args__` in field
    declaration order, and scalar types (`vd.i32`, `vd.f32`, `vd.bool`, ...)
    support `isinstance` matching in Python mode so `match`/`case` executes
    identically in Python 3.11 and AOT.
  - Because every union is a standard Python 3.11 `A | B` alias, Pyright,
    mypy, and IDE completion check upcasting, narrowing, and match
    exhaustiveness natively with zero plugins.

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

- **Python 3.11 compatibility:** every construct (`TypeVar`, `Generic[T]`,
  `Protocol`, `A | B`, `T | None`, `match`/`case`, `Final`, `Annotated`) is
  native in Python 3.11. PEP 695 bracket syntax (`def f[T](...)` /
  `class Box[T]:`, introduced in Python 3.12) is intentionally not used or
  required so every VernonDSL source file runs unchanged on Python 3.11+.
- **Static tooling:** Pyright and mypy check `Protocol` method names,
  signatures, and generic return inference natively with zero plugins.
- **Device variants:** `M` is already a unique, hashable Python object with
  `M.__module__` and `M.__name__`, so `variants=[{M: PbrMaterial}]` works
  directly.
- **Host multi-instantiation:** the same `TypeVar` parameterizes generic
  functions (`def sort(xs: list[T]) -> None`, inferred from argument types
  without subscript syntax) and generic classes
  (`class RingBuffer(Generic[T])`, instantiated as `RingBuffer[vd.i32]` and
  `RingBuffer[vd.f32]` coexisting in one program).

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
