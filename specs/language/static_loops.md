# Compile-time loops

Status: language design, implemented. The normative rule is in
[`contract.md`](contract.md) section 6.2.

## Form

```python
for k in vd.static(range(N)):          # also range(a, b) and range(a, b, step)
    m = m.at[k, k].set(1.0)
```

The bounds are compile-time expressions (section 6.2 of the contract): literals,
module constants, specialization names and the variables of enclosing static
loops. The loop is expanded when the specialization key is bound, in the same
module-graph pass that decides static branches, so each copy of the body sees
`k` as an integer literal. Every entry point that compiles a module (kernel
decoration, `compile_file`, Program cooking) runs that pass; the bare
single-source `compile_source` does not resolve modules and rejects the loop
with `vd.static loops expand when a module is loaded`. Indices built from it
are constant, which lets a promoted local Tensor keep every element in registers
([`../compiler/local_value_lowering.md`](../compiler/local_value_lowering.md)),
and an inner `range(k)` is a literal-bounded loop for autodiff.

## Rules

- The loop variable is a single name. Assigning it in the body fails with
  `static loop variable 'k' is assigned in its body`.
- `break` and `continue` that target the static loop, and a loop `else`, are
  rejected: the expanded copies have no loop to leave. A runtime loop nested in
  the body keeps its own `break` and `continue`.
- The bounds must fold, otherwise compilation fails with
  `vd.static range bounds must be compile-time expressions`. A zero step is a
  compile error, as for a literal `range`.
- Expansion is budgeted: an entry whose static loops expand past 65,536 body
  statements fails with `static expansion exceeds budget`, so a typo in a
  bound cannot produce an unbounded artifact.
- `vd.static(x)` is the identity in Python, so a function that runs as Python
  iterates the same range.
- Literal `range(...)` loops keep their runtime meaning. Unrolling is never
  implicit, because it changes code size and the autodiff control flow of
  existing programs.

Precedent: Taichi's `ti.static` and NVIDIA Warp's `wp.static` mark expansion
the same way.
