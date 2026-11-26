# Restricted Host language (rejected design)

Status: rejected. The Host language exists, with a different design:
[`../../specs/host/language.md`](../../specs/host/language.md) defines it,
[`../../specs/host/design.md`](../../specs/host/design.md) explains its
pipeline, and [`../../plans/host_language.md`](../../plans/host_language.md)
plans what comes next. Git history keeps the full text of this proposal.

The proposal's choices that were rejected, and why:

- **A typed interpreter for development, and an optional ORC JIT.**
  Development runs the source as ordinary CPython with numpy values: the
  tree-walking interpreter ran slower than CPython, and an ORC JIT needed a
  native compile of the whole import chain on every edit and lost Python's
  debugging
  ([`../../specs/host/design.md`](../../specs/host/design.md), "Why not
  generate Python, and why no JIT").
- **A separate C++ API schema that generates externs.** The Host extern
  module is the schema, so a binding cannot drift between modes and no
  second vocabulary exists
  ([`../../specs/host/bindgen.md`](../../specs/host/bindgen.md)).
- **Interpreted, native and browser results bit-identical.** Python mode
  accepts documented numeric differences; compiled code is authoritative
  ([`../../plans/host_language.md`](../../plans/host_language.md#decisions)).
- **No recursion in Host entries.** `@vd.host` functions may recurse
  ([`../../specs/host/language.md`](../../specs/host/language.md)).
- **No device resources in the first version.** TensorStorage is a Host
  type; launches and TensorView are the Device resources item of the Host
  plan.
- **A Host MLIR lane (`vernon.host_entry`).** Host code lowers to LLVM IR
  directly (`hostlang/llvm_emitter.py`).
