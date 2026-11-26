# Shared declarations

Status: proposed, partly implemented. `@vd.struct(shared=True)` and
`@vd.func(shared=True)`, their declaration-site checks, the Host layout check
(`hostlang/native.py` `check_layout`) and the header `offsetof` asserts are
implemented and described in
[`../../specs/host/language.md`](../../specs/host/language.md) and
[`../../specs/host/design.md`](../../specs/host/design.md). Still proposed:
`meta=` on `@vd.func`, `vd.meta_of`, and the cook-time check of a Host Struct's
layout against device Program reflection. Device-side rules are in
[`../../specs/language/contract.md`](../../specs/language/contract.md).

## Goal

One declaration of a value type or a helper serves device code, Host code
(Python mode and AOT), and C++ through a Host module. Each rule then exists
once, which Vernon's physics needs for its pool bookkeeping and the tables
C++ fills (Vernon `specs/physics/architecture.md` section 11).

## `shared` stays opt-in

- `shared` keeps its default of `False`. `@vd.struct(shared=True)` lets
  Python and Host code construct the Struct, and `@vd.func(shared=True)`
  lets them call the helper; Host code accepts only shared ones.
- `module_graph` checks a shared func where it is
  declared: no type in `DEVICE_ONLY_TYPE_NAMES` in its signature, no
  operation in `DEVICE_ONLY_OPERATION_NAMES` in its body, and no call to a
  func that is not shared. A change to a shared helper's body therefore fails
  at the helper, not at a Host caller in another module.
- A shared Struct's fields must be Host value types, checked at the
  declaration like a func's signature.

## One meaning on every target

A shared func must mean the same everywhere, or C++ and the GPU disagree.

- **Errors.** An out-of-range dynamic index is a program error on every
  target. Compiled Host code reports `INDEX_OUT_OF_RANGE` and Python raises
  `IndexError`. Device code has no error channel, so it contains the error:
  the write changes nothing and the read yields an unspecified element.
  Correct programs behave alike everywhere.
- **Numerics.** Integer operations and IEEE `+`, `-`, `*`, `/`, `sqrt` and
  conversions are exact on every target. Transcendental functions are not
  bit-identical across backends, so what C++ and the GPU must agree on
  bitwise (hashes, keys, sort orders) is integer code.
- **Effects.** A shared func stays pure: no storages, resources, externs or
  allocation. Host effects belong to `@vd.host`.

## One layout, checked where it is used

A shared Struct has three readers: compiled Host code, the C++ compiler
reading the generated header, and device Stages reading a storage. Each one
computes offsets, so agreement is checked, not assumed.

- **Host and C++.** `hostlang/layout.py` computes every offset with C's
  natural alignment, fields in declaration order. The emitter declares
  non-packed LLVM struct types and parses the IR with the target machine's
  data layout (`compiler_host.cpp`), the one clang uses for C on that
  triple. The generated header asserts `sizeof` and every `offsetof` against
  `layout.py`'s numbers, so a C++ compiler that lays a Struct out otherwise
  fails to build, and Python mode's `check_layout` compares ctypes the same
  way. MSVC, clang and gcc agree on natural layout for the types a Struct
  may hold (fixed-width scalars, one-byte `bool`, arrays and nested Structs;
  no bitfields, packing pragmas or virtual members).
- **Device storages.** Stages read storage records at the canonical Value
  layout ([`../../specs/language/contract.md`](../../specs/language/contract.md#24-portable-value-abi-layout)),
  which SPIR-V lowering emits as scalar leaves at the canonical offsets, not
  std430 offsets ([`../../specs/compiler/design.md`](../../specs/compiler/design.md)). For a
  storage the canonical layout and the Host layout are the same rule, so the
  array C++ fills through the header's `Hull` is the `TensorStorage[Hull]` a
  kernel reads.
- **Uniform blocks** use std140 on graphics backends, which differs. C++
  never writes their bytes: they are Program arguments, which the runtime
  packs and converts (`specs/runtime/architecture_v2.md`, "Stages are
  compiled against the canonical layout").
- **The check.** Cooking a Host module compares each Struct in its header
  with the leaves (byte offset, dtype, shape) of the same Struct in the
  reflection of every device Program asset that names it, and fails on a
  difference. The two rules agree today except for a Struct without fields,
  which is 1 byte in Host code (as in C++) and 0 bytes canonically; a shared
  Struct needs at least one field.

## Performance

Compiled Host code uses LLVM's O2 pipeline for a generic CPU of the triple,
as MSVC's default targets baseline x86-64, so straight-line arithmetic and
loops should compile like the same code in C++. That is an expectation, not
a measurement. Where Host code is slower by construction:

- **Calls from C++ cannot inline.** MSVC cannot link-time-optimize an LLVM
  object, and every export returns a status and writes its result through a
  pointer. C++ never calls DSL code once per element; per-element work is a
  loop inside DSL code or a launch.
- **Checks.** A dynamic index into a Tensor, list or storage is bounds
  checked, where C++ `operator[]` is not.
- **Containers.** `list` and `dict` grow through runtime calls into
  `VernonRuntime`, which do not inline into the caller.

Before a Host module replaces C++ logic, a benchmark in
`reports/benchmarks/` compares the two.

## Metadata

- `meta=vd.meta(...)` is accepted on `@vd.func` as well as on the
  declarations that take it today. Its vocabulary stays open.
- Host reflection keeps it, and Python reads it with `vd.meta_of(x)`.
- Device lowering never sees it, and it never changes generated code on any
  target.
- Device compile keys today include the source digest of every dependency
  (`FrontendCompileResult.semantic_inputs`), so editing metadata, a
  docstring or a comment recompiles kernels. Device artifacts are keyed
  instead on the frontend's MLIR and the other semantic inputs; source
  digests keep validating cached module graphs.

## C++ through Host modules

- Only Host modules emit headers; device Program assets do not.
- **Public surface.** A Host module's root files export their `@vd.host`
  functions and classes and their shared `@vd.func`s whose names do not
  start with an underscore, the rule private methods follow today.
- An exported func uses the one export convention,
  `int32_t <prefix><name>(params..., Result *out)`, since even a pure func
  can fail an index check in compiled code. It must be fully annotated: a
  generic public func is an error that says to annotate it or prefix it
  with `_`.
- **Types.** The header declares every public shared Struct and enum of the
  root files and every one an export reaches, with the layout asserts above.
- **Calls.** There is no inline C++ copy of a func: the Host compiler stays
  the only implementation of the semantics.

## Physics use

Vernon's physics does not use this proposal yet. Its C++ physics System
keeps its own structs, mirroring the DSL Structs, and checks them against Program
reflection when it loads a Program (Vernon `specs/physics/architecture.md`
section 11). The generated header would replace those mirrors.

## Open questions

1. **`f16` tables.** `f16` is not a Host value, so a Struct with an `f16`
   field cannot be shared and is absent from headers. C++ cannot fill an
   `f16` table through a header unless headers also carry layout-only
   Structs, with `f16` as its 16 bits.
