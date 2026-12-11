# VernonDSL proposals

Designs that are not built yet. Nothing here is a current contract; what
VernonDSL does is in [`../specs/`](../specs/README.md).

Each proposal starts with one status:

- `Status: proposed`: under discussion;
- `Status: accepted`: agreed, waiting for implementation, which may have a
  plan in [`../plans/`](../plans/README.md);
- `Status: rejected`: kept with the reason, so the question is not reopened.

When a proposal lands, its design moves into the `specs/` document of its
area, or becomes one, in the same change as the code, and the proposal is
deleted. A proposal that lands in parts moves each part as it lands and keeps
only the rest.

## Language and compiler

- [`future/README.md`](future/README.md) indexes the long-range compiler
  architecture (optimization IR, joint planner, numerical representation,
  backend lowering, the optional agent track), sparse tensors, value updates
  and shared declarations.
- [`performance.md`](performance.md) (accepted): compute and graphics
  performance on the linked-schedule runtime: targets, ISPC-style
  SIMT-to-SIMD CPU kernels, exact floating point, fusion, 64-bit integers
  and the Vulkan high tier.
- [`unified_specialization_and_polymorphism.md`](unified_specialization_and_polymorphism.md)
  (proposed): unified compile-time specialization (`TypeVar` + `Protocol`,
  module-level `vd.const`, `vd.When`, static branches, `<module>:<Name>`
  identity) and `@vd.variant` tagged unions across Device and Host (Python
  3.11+).

## Graphics Programs

- [`program/group_partitions.md`](program/group_partitions.md) (accepted):
  per-group metadata carriers, Kernel placement by `set`, binding sets as
  one native object per group.
- [`program/indirect_draws.md`](program/indirect_draws.md) (proposed):
  GPU-produced draws whose argument and count buffers are static Node
  accesses.

## Host language

- [`future/host_language.md`](future/host_language.md) (rejected): the
  original interpreter-and-JIT Host design, with the reasons each choice was
  replaced.
- [`host/protocols.md`](host/protocols.md) (proposed): Host protocols, Rust
  trait style without inheritance: explicit `implements=`, static dispatch by
  specialization, and C function tables in reflection for engines and C++
  plugins.
- [`host/bindgen_language_growth.md`](host/bindgen_language_growth.md)
  (proposed): TensorStorage spans, callbacks and more target triples for
  native-library bindings.
