# Rounding, inverse trigonometric and classification intrinsics

Status: implemented. It adds `tan`, `asin`, `atan`, `tanh`, `ceil`,
`round`, `trunc`, `sign`, `fma`, `rsqrt`, `isnan` and `isfinite` to the
portable math surface of [`contract.md`](contract.md), in kernels, shader
functions and host code, with VJP rules where they have a derivative.

## Why intrinsics

Without them kernels wrote these out by hand
([`../../docs/kernel_limitations.md`](../../docs/kernel_limitations.md)): `ground_kernels._rint`
rounded through `floor`, `_paint` tested finiteness with `w - w == 0.0`, and
an articulated-body or contact kernel had no `atan`, `tanh` or `sign` for
joint limits, friction regularization or soft contact. Hand-written forms
are slower than the hardware or libm instruction, differ between backends
at the edges (half-way cases, signed zeros, NaN), and some have the wrong
derivative.

## Semantics

Each intrinsic applies elementwise to a floating-point scalar or Tensor
and returns the operand's type, except where noted. Python mode computes
them with numpy, as it does `sin`. Type inference checks the operand
count and kind of every math intrinsic once, for kernels and host code
alike, so both report the same error.

| intrinsic | value | derivative |
|---|---|---|
| `tan(x)` | tangent | `1 + tan(x)^2` |
| `asin(x)` | arcsine, in [-π/2, π/2] | `1 / sqrt(1 - x^2)` |
| `atan(x)` | arctangent, in [-π/2, π/2] | `1 / (1 + x^2)` |
| `tanh(x)` | hyperbolic tangent | `1 - tanh(x)^2` |
| `ceil(x)` | least integer value not below `x` | 0 |
| `round(x)` | nearest integer value, half-way cases to even | 0 |
| `trunc(x)` | integer value toward zero | 0 |
| `sign(x)` | 1 for `x > 0`, -1 for `x < 0`, 0 for `±0`, NaN for NaN | 0 |
| `fma(a, b, c)` | `a * b + c` | `(b, a, 1)` |
| `rsqrt(x)` | `1 / sqrt(x)` | `-rsqrt(x)^3 / 2` |
| `isnan(x)` | whether `x` is NaN; bool of the operand's shape | none |
| `isfinite(x)` | whether `x` is neither infinite nor NaN; bool of the operand's shape | none |

- **`round`** rounds half-way cases to even, as Python's `round`, numpy's
  `round` and `rint` do, and returns a float. Half-to-even is also the one
  exact rounding instruction every backend has (LLVM `roundeven`, CUDA
  `rint`, SPIR-V `RoundEven`). Half away from zero has no SPIR-V
  instruction (`Round` leaves the direction to the implementation).
  Host code writes it `vd.round` and rejects a bare `round`: Python mode
  would run the builtin there, which returns an int.
- **`sign`** returns `+0` for both zeros and propagates NaN, as numpy
  does. It also accepts signed and unsigned integers, where it returns -1,
  0 or 1 in the operand's type. The frontend expands it into compares and
  selects, so it needs no backend support. The last select picks the
  operand only when it is NaN and the constant 0 otherwise, so the VJP that
  flows through the selects is 0 at every number, also at `x == 0`, where
  a friction or contact kernel often evaluates it.
- **`fma`** is fused, with one rounding, on the CPU and CUDA. On graphics
  devices it is at least as accurate as a multiply then an add: SPIR-V's
  `Fma` inherits the precision of `OpFMul` and `OpFAdd`, and HLSL's `mad`
  may or may not fuse. Python mode computes `a * b + c` in numpy, unfused.
- **`isnan` and `isfinite`** return `bool`, or a bool Tensor of the
  operand's shape, which conditions take through `any` or `all`. They have
  no derivative: autodiff treats their results as inactive, like a
  comparison's.

## Lowering

Every intrinsic except `sign` is a `math` dialect op: `math.tan`,
`math.asin`, `math.atan`, `math.tanh`, `math.ceil`, `math.roundeven`,
`math.trunc`, `math.fma`, `math.rsqrt`, `math.isnan` and `math.isfinite`.
They join the elementwise patterns that lower Tensor values element by
element.

- **CPU** converts them with MLIR's `MathToLLVM` to LLVM intrinsics, which
  become libm calls or instructions. `math.roundeven` becomes `llvm.rint`
  instead: without SSE4.1, LLVM's `roundeven` is a call to `roundevenf`,
  which the MSVC runtime lacks, and `rint` rounds half to even in the
  default floating-point environment, which kernels never change.
- **CUDA** converts them with the NVVM patterns to libdevice calls
  (`__nv_tanf`, `__nv_rintf`, `__nv_rsqrtf`, `__nv_isnanf` and so on).
- **SPIR-V** (Vulkan, and D3D12, OpenGL and Metal through it) uses the
  GLSL.std.450 instructions `Tan`, `Asin`, `Atan`, `Tanh`, `Ceil`,
  `RoundEven`, `Trunc`, `Fma` and `InverseSqrt`, and `OpIsNan`.
  `isfinite` is `!(OpIsNan(x) || OpIsInf(x))`, since `OpIsFinite` needs the
  Kernel capability, which Vulkan does not have. MLIR's `MathToSPIRV` has
  no GLSL pattern for `math.trunc` and maps `math.isfinite` to
  `OpIsFinite`, so Vernon's compute conversion adds patterns for both, and
  its shader conversion maps all of them. The shader conversion also lowers
  the `ord` and `uno` comparisons, which `sign` emits, through `OpIsNan`,
  since `OpOrdered` and `OpUnordered` need the Kernel capability too.
  For OpenGL and OpenGL ES, `Asin` is expanded to
  `atan2(x, sqrt((1 - x) * (1 + x)))`, the formula Vulkan derives its
  precision from: GLSL leaves the precision of `asin` undefined, and
  Mesa's GLSL `asin` is a polynomial whose absolute error reaches `3.9e-4`.
- **Host code** calls the LLVM intrinsics (`tan`, `ceil`, `rint`,
  `trunc`, `fma`, ...) or libm (`asinf`, `atanf`, `tanhf`), and expands
  `sign`, `rsqrt`, `isnan` and `isfinite` into compares and selects.

## Limits

- On graphics devices, the transcendental functions (`tan`, `asin`,
  `atan`, `tanh`) have the driver's GLSL.std.450 precision, as `sin` does.
  The Vulkan specification bounds `sin` and `cos` to an absolute error of
  `2^-11` in [-π, π] and derives the precision of the others from the
  formulas that define them: `asin` inherits the 4096 ULP of `atan2`.
  Kernels that need libm accuracy run on the CPU or CUDA.
- `isinf`, `exp2`, `log2`, `fract`, `mix`, `step` and `smoothstep` remain
  absent; [`../../docs/kernel_limitations.md`](../../docs/kernel_limitations.md) lists them.
