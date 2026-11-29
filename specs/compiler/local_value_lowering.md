# Local Tensor Value lowering

Status: compiler design, implemented. The language semantics it implements
are in [`../language/contract.md`](../language/contract.md) section 2.3
("Value updates"); this document defines how the compiler realizes them.

## 1. Problem

A Tensor Value is immutable. A dense solver updates its entries in loops
(`m = m.at[i, j].set(x)` in a factorization) and reads them at loop-variant
indices. Held as a register composite, every update rebuilds the whole
Tensor and every dynamic read copies it into a function-local array first,
so an 18x18 factorization does O(n^2) work per entry it touches.

## 2. Operations

- `v.at[i, ..., k].set(x)` with one index per axis and a scalar element
  lowers to the standard `tensor.insert`. `.add(x)` is a `tensor.extract`, an
  add and a `tensor.insert`. Negative dynamic indices are wrapped by the
  frontend, as for reads. Slices and windows keep the per-element
  `construct` form of the contract.
- Reads are `tensor.extract` (and `vernon.tensor_get` for aggregate
  Tensors).

Autodiff treats `tensor.insert` as a linear op: the cotangent of the scalar
is the result cotangent at the index, and the cotangent of the destination
is the result cotangent with that element zeroed. An index outside its axis
made the insert a no-op, so the scalar then receives zero and the cotangent
passes through. The structured VJP reverses it like `tensor.extract`,
rematerializing the indices in the backward function, because rule-registry
primal requirements are fixed per rule and cannot name a rank-dependent
number of index operands.

## 3. Private-array promotion

`vernon-promote-local-tensors` runs on every backend immediately before the
backend's tensor lowering (`vernon-lower-cpu-tensors`,
`vernon-lower-gpu-tensors`), after helpers are inlined and autodiff has run.
It is the only producer of private arrays for Tensor Values; backends never
see `tensor.insert`.

### 3.1 Webs

A **web** is a maximal set of SSA Tensor values joined by:

- `tensor.insert` (its destination and result);
- `scf.for` (init, region argument, yielded value and result of one
  position);
- `scf.if` (the then and else yields and the result of one position);
- `scf.while` (init and `before` argument; `scf.condition` argument, `after`
  argument and result; `after` yield and `before` argument).

Every other use of a web value is a **read** (`tensor.extract`,
`vernon.tensor_get`) or an **escape** (any other op consuming the whole
value). A value of the web defined by anything else is a **root**.

Before webs are formed, a `vernon.tuple_get` or `vernon.struct_get` of a
`vernon.tuple_create` or `vernon.struct_create` is replaced by the
constructor's operand, and a constructor left unused is erased. An inlined
helper returning several Tensors packs them in a Tuple that its caller
unpacks at once. Otherwise each `tuple_get` would be a second root and the
constructor an escape, and either would keep the web in registers.

### 3.2 Promotion condition

A web is promoted to one private array when all of these hold:

1. its type has a static shape, scalar integer or float elements and more
   than four elements (four or fewer fit a native vector, which indexes
   dynamically on every target);
2. some read or insert in it has a non-constant index;
3. it has exactly one root;
4. **at most one version is live at a time**. A clobber of value `v` is an
   insert whose destination is `v`, or a loop whose init is `v`. For every
   clobber `C` of `v`, every other use `U` of `v` happens before `C`: in the
   innermost block holding both, `U`'s ancestor precedes `C`'s ancestor, and
   `U` is not inside `C`. No loop lies between `C` and the region defining
   `v`, so a clobber never runs twice against one version.

Condition 4 is exactly the absence of read-after-write conflicts, so one
buffer can hold every version in place: the versions the program can still
observe are always the latest. A web that fails it, such as one whose old
version is read after an update, keeps register lowering and is still
correct.

Multiple roots (a Tensor rebuilt from scratch inside a loop that carries it)
are not promoted. Supporting them needs the root's initialization to count
as a clobber of every other version, which is deferred until a workload
needs it.

### 3.3 Rewrite

- The array is allocated once, in the entry block of the enclosing function:
  an `llvm.alloca` on LLVM targets (CPU, CUDA), a `Function` storage class
  `spirv.Variable` on SPIR-V targets. It is flat and row-major. On SPIR-V the
  array holds 4-element vectors and element `i` is lane `i % 4` of vector
  `i / 4`: Apple's shader compiler, behind both Metal and MoltenVK, drops
  stores to a dynamically indexed scalar array once it fully unrolls the
  loops around them.
- The root stores every element after its definition. A `construct` or
  `tensor.from_elements` root stores its operands directly.
- A dynamic index is bounded per axis with an unsigned compare; an index with
  any axis out of range selects element 0 instead, so it never touches other
  memory.
- A read loads the selected element, so a read out of range yields an
  unspecified element of the Tensor.
- An insert stores the element only when every axis is in range, which is the
  contract's "changes nothing" for an out-of-range update.
- An escape loads every element and rebuilds the register value just before
  the escaping op.
- The web's positions are removed from `scf.for`, `scf.if` and `scf.while`,
  so no Tensor is carried through control flow.

LLVM and the SPIR-V drivers keep a private array whose indices are all
constant in registers, so the promotion costs nothing where unrolled code
(`vd.static`) makes every index constant.

### 3.4 Webs that stay in registers

An unpromoted `tensor.insert` expands to `tensor.from_elements` over the
unchanged elements, with an `arith.select` on index equality per element for
a dynamic index. That is the contract's register form; it is cheap for the
small Tensors that stay unpromoted.

## 4. Rejected alternative

Mutable local Storage (a private-address-space TensorView) would let helpers
take a local by reference, its only advantage over Value updates. It costs
alias and effect rules, functionalizing the mutation for autodiff, and a
fourth address space in reflection. Promotion gives the same O(1) updates
without them.
