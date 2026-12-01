# Per-group native bindings

Status: accepted, not started. Vernon's renderer needs it for the native
binding partitions of its E1 item (`Vernon/specs/render/architecture.md`,
engine extensions, phase 2), and this work starts with that phase. It is the
compiler cut of [`../../specs/program/recorded_draws.md`](../../specs/program/recorded_draws.md)
and finishes the groups of
[`../../specs/language/placement.md`](../../specs/language/placement.md)
section 3. When it lands, those two documents,
[`../../specs/language/contract.md`](../../specs/language/contract.md)
section 6 and [`../../specs/compiler/design.md`](../../specs/compiler/design.md)
take its rules, and this proposal is deleted.

## Problem

A group is the set of leaves that declare one `set`, the update-frequency
partition a pass table switches per draw. Today the compiler keeps three
things outside the groups, so a per-draw switch touches more native state
than the switched group:

- every TensorView metadata carrier is in set 0, one per module;
- Kernel parameters bind in argument order, so a Kernel leaf cannot take a
  `set`;
- Runtime builds a binding set's native state per parameter, once per set,
  pipeline and slot group, even when the set covers exactly one group.

## Design

- **Per-group carriers.** Each group owns its TensorView metadata carrier per
  module, so no carrier mixes groups.
- **Kernel placement.** A Kernel parameter or params leaf takes
  `uniform(set=...)` and `resource(set=...)` as graphics leaves do. Packing
  ([`../../specs/language/placement.md`](../../specs/language/placement.md)
  section 4) rebuilds the Kernel layout per group, so each set's by-value
  leaves have one carrier instead of the single argument-order carrier of
  set 0.
- **One uniform block per group.** Every unpinned by-value leaf of a group
  that is not inline, in group 0 the ones past the inline budget, packs into
  one uniform block per group, in flattened declaration order under the
  target's uniform-block rules; a leaf only one stage reads keeps its offset
  in both. Reflection reports each packed leaf's block and byte offset and
  the group's block size, so a group costs at most one uniform binding.
  Today each such leaf takes its own uniform buffer binding.
- **Partitions as native objects.** Runtime reads the group partitions from
  the target implementation records it already validates. A sealed set that
  covers exactly one partition binds as one native object: a descriptor set
  on Vulkan, a descriptor table on D3D12, an argument buffer on Metal. A set
  that covers part of a partition, or several partitions, stays valid, and
  Runtime composes its native state at a higher cost.

## Open question

A Program parameter typed as a TensorView that feeds a `uniform()` Stage
parameter cooks with a descriptor reflection but a push-constant
implementation and fails to load. The cut decides whether a TensorView may
feed a uniform at all, and either lowers it through the group's carrier or
rejects it in the frontend.

## Acceptance

1. A binding set covering one group binds as one native object on set-based
   backends; a binding set covering part of a group draws the same pixels.
2. A Kernel with leaves in two sets runs with the same results as the same
   Kernel in argument order.
3. Two groups of one Stage each read their TensorView metadata from their own
   carrier.

## Contract changes

- [`../../specs/program/graphics_storage_reads.md`](../../specs/program/graphics_storage_reads.md)
  sections 2 to 4: metadata carriers and native binding partitions follow
  top-level group occurrences instead of one descriptor set 0.
- [`../../specs/language/contract.md`](../../specs/language/contract.md)
  section 6.4: the same, and Kernel leaves accept a `set`.
