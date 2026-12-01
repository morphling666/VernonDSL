# Sub-tensor loads and Tensor constructors

Status: language design, implemented. The normative rules are in
[`contract.md`](contract.md) section 2.2 and [`tensor_view.md`](tensor_view.md)
section 7.

## Sub-tensor loads and stores

Dense per-environment math reads a whole matrix or vector of a batched view
into a local Value and writes one back:

```python
m = a[e]          # a: TensorView[f32, (dyn, 18, 18)] -> Matrix[f32, 18, 18]
row = a[e, i]     # -> Vector[f32, 18]
out[e] = m        # stores all 324 elements
```

- `k` leading integer indices into a rank-`r` TensorView with `k < r` select
  the sub-tensor over the trailing `r - k` axes. Those axes must have static
  extents, since a Value's shape is static; a dynamic trailing extent fails
  with `a sub-tensor load needs static trailing extents`.
- In a load position the result is a Tensor Value of the trailing shape. It
  lowers to one `vernon.load` per element and a `construct`, the same effect
  as indexing every element. Loads from a write-only view are rejected as for
  element loads.
- In a store position the stored value must be a Tensor of the trailing shape
  (or a scalar, which is broadcast), lowered to one `vernon.store` per
  element. Lane-exclusive store rules apply to each element store as written.
- Slices of views remain a host `view(...)` operation; device code takes
  leading integer indices only.

## Constructors

`vd.tensor.zeros(T, shape)`, `vd.tensor.full(T, shape, value)` and `vd.tensor.eye(T, n)` build Tensor
Values in device code and in Python mode. `T` is a scalar type and `shape` a tuple of
compile-time integers (an integer for a vector). `value` may be a runtime
scalar. `zeros` and `eye` lower to a dense `arith.constant` and `full` to `construct`; a later dynamic
update promotes either to a private array whose root stores the elements.

`vd.tensor` builds Values and `vd.storage` (`zeros`, `empty`, `zeros_like`, `empty_like`, `from_values`)
allocates TensorStorage, so the two never share a name. Host code rejects `vd.tensor` constructors.
