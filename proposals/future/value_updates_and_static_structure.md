# Local Value updates and static structure

Status: proposed, partly implemented. What landed is specified elsewhere and
removed from this document; git history keeps the original text:

- local updates, spelled `.at[...]` and `vd.replace` rather than assignment
  sugar, with slices and dynamic-start windows on Values
  ([`../../specs/language/contract.md`](../../specs/language/contract.md#value-updates)),
  and their in-place lowering
  ([`../../specs/compiler/local_value_lowering.md`](../../specs/compiler/local_value_lowering.md));
- sub-tensor view loads and stores, and `vd.tensor` constructors
  ([`../../specs/language/subtensor_values.md`](../../specs/language/subtensor_values.md));
- `vd.static(range(...))` loops and their expansion budget
  ([`../../specs/language/static_loops.md`](../../specs/language/static_loops.md));
- the autodiff rules for insert, extract, slices, windows and Struct
  updates, with dynamic indices rematerialized rather than taped.

What remains serves batched physics: articulated algorithms whose structure
is fixed per robot, built from computed blocks, and differentiated without a
per-element tape. [`sparse_tensors.md`](sparse_tensors.md) builds on the
static evaluation below.

## 1. Construction from computed Values

`vd.Matrix([r0, r1, ...])` and `vd.Tensor([...])` accept computed Tensor
Values of equal shape as elements, not only scalars. The result shape is the
outer count followed by the element shape. It lowers to the same `construct`
as a nested literal. Today `Matrix([a, b])` over two `Vector` Values fails
with `Matrix requires a rank-2 sequence literal`.

## 2. Static evaluation beyond `range`

Specialization stays the language's only compile-time mechanism
([`../../specs/language/static_specialization.md`](../../specs/language/static_specialization.md));
these forms extend `vd.static` instead of adding a second one:

```python
for row in vd.static(TABLE):         # iterates the leading axis of a constant
if vd.static(TABLE[k] >= 0):         # static branch
i = vd.static(TABLE[k])              # compile-time local
while vd.static(i >= 0):             # static loop; condition is compile-time
    ...
    i = vd.static(TABLE[i])
```

- `vd.static(e)` requires `e` to be a compile-time expression. The
  compile-time subset gains constant Tensor, Tuple and Struct values,
  constant indexing into them, `.shape`, and static locals.
- A name assigned through `vd.static(...)`, or a static loop variable, is a
  compile-time local. Assigning the same name both through `vd.static(...)`
  and dynamically in one function fails with `static local is also assigned
  a runtime value`.
- `break` and `continue` in a static loop are allowed only under a static
  condition, which expansion resolves; a runtime `break` stays rejected.
- Every form expands in the pass that expands static ranges, within the same
  budget.

## 3. Constant Values

- **Module constants.** A module-level `NAME = vd.Tensor([...])` (or a Tuple,
  or a shared Struct constructor) whose leaves fold to scalars is a constant
  Value, extending today's int, float and bool module constants.
- **Specializations.** `vd.specialization(name, vd.constant)` accepts any
  host Value of a `@vd.struct(shared=True)` type, a Tensor or a Tuple, with
  scalar leaves. Its identity in the specialization key is its type identity
  plus its canonical ABI bytes. `variants=` enumerates robots or masks as it
  enumerates materials today.
- Indexing a constant Value with a compile-time index folds; a runtime index
  lowers to a constant table.
- Iterating a static sparse pattern (`sparse_tensors.md` section 4) is
  compile-time by construction and needs no `vd.static` marker.

Topology is static per robot and reaches kernels as a constant
specialization. Numeric parameters (masses, inertias, friction, motor
constants) stay runtime Storage, so domain randomization never recompiles.

## 4. Replay residuals

The landed rules are linear and save no floating residuals, and statically
expanded code is straight-line, so it needs no loop tape. The remaining cost
is the primal of an unrolled factorization: taping it per element costs
hundreds of scalars per environment of device memory.

- **Replay policy (proposed default for Value-local code).** The backward
  invocation recomputes the kernel's Value-local primal from its versioned
  Storage inputs, then runs the reverse sweep in registers (Warp-style
  replay). Taping remains for Storage versions and runtime-loop control.
- Runtime loops that update a Value with dynamic indices stay inside the
  current autodiff loop subset; their tape bound is trip count × Value size,
  checked against the existing bounded-tape rule.

Differentiating an iterative contact solver by unrolling its iterations is
out of scope. System identification wants implicit differentiation at the
solver's fixed point, through custom compute VJP declarations.

## 5. Rejected alternatives

- **Compile-time function evaluation** (`@vd.func(static=True)`). It is a
  general partial evaluator; host tooling precomputes topology data instead.
- **Generating per-robot source text.** Already rejected for wrappers in
  `static_specialization.md`; a constant specialization carries the same
  information with a stable identity.

## 6. Acceptance tests

- `Matrix([a, b])` over computed rows equals the nested literal.
- Static tables, branches, locals and `while` expand to the same code as the
  equivalent handwritten source; the static/runtime local conflict and a
  runtime `break` produce their diagnostics.
- A constant specialization's cache identity changes with its bytes and its
  type identity, and is stable across checkouts.
- Under replay, a statically expanded 18×18 dense Cholesky passes
  finite-difference VJP checks with no per-element tape.

## 7. Open questions

1. **Replay residual policy.** Does it become the default for Value-local
   code, or a new `planning_policy` value
   ([`../../specs/autodiff/contract.md`](../../specs/autodiff/contract.md#12-residual-planning))?
2. **Library home.** Does the articulated-body library live in Vernon or in
   a VernonDSL `lib` package?
