"""tan, asin, atan, tanh, ceil, round, trunc, sign, fma, rsqrt, isnan, and isfinite agree with numpy on every backend,
in compute kernels and in fragment shaders, which take separate SPIR-V translation paths, and differentiate as
specs/language/math_intrinsics.md states."""

from __future__ import annotations

import unittest
from typing import Annotated, Any

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import (
    BackendRequirements,
    BackendRow,
    backend_matrix_test,
    backend_row,
    expand_backend_matrix_tests,
    probe_backend,
    require_available,
)
from pipeline_shader import triangle_vertex


@vd.kernel(workgroup_size=(4, 1, 1))
def rounding_and_classes(
    output: vd.TensorView[vd.f32, (vd.dyn, 7), vd.write],
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    a = values[x]
    output[x, 0] = vd.ceil(a)
    output[x, 1] = vd.round(a)
    output[x, 2] = vd.trunc(a)
    output[x, 3] = vd.sign(a)
    output[x, 4] = vd.fma(a, 3.0, 1.0)
    output[x, 5] = vd.select(vd.isnan(a), 1.0, 0.0)
    output[x, 6] = vd.select(vd.isfinite(a), 1.0, 0.0)


@vd.kernel(workgroup_size=(4, 1, 1))
def transcendentals(
    output: vd.TensorView[vd.f32, (vd.dyn, 5), vd.write],
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    a = values[x]
    output[x, 0] = vd.tan(a)
    output[x, 1] = vd.asin(vd.clamp(a, -1.0, 1.0))
    output[x, 2] = vd.atan(a * 4.0)
    output[x, 3] = vd.tanh(a * 16.0)
    output[x, 4] = vd.rsqrt(vd.abs(a) + 0.25)


@vd.kernel(workgroup_size=(4, 1, 1))
def vector_intrinsics(
    output: vd.TensorView[vd.f32, (vd.dyn, 13), vd.write],
    values: vd.TensorView[vd.f32, (vd.dyn, 3), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    v = vd.Vector([values[x, 0], values[x, 1], values[x, 2]])
    rounded = vd.round(v)
    signs = vd.sign(v)
    fused = vd.fma(v, v, v)
    truncated = vd.trunc(v)
    for axis in range(3):
        output[x, axis] = rounded[axis]
        output[x, 3 + axis] = signs[axis]
        output[x, 6 + axis] = fused[axis]
        output[x, 9 + axis] = truncated[axis]
    output[x, 12] = 1.0 if vd.any(vd.isnan(v)) else 0.0


@vd.kernel(workgroup_size=(4, 1, 1))
def integer_signs(
    output: vd.TensorView[vd.i32, (vd.dyn, 2), vd.write],
    signed: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    unsigned: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    output[x, 0] = vd.sign(signed[x])
    output[x, 1] = vd.i32(vd.sign(unsigned[x]))


@vd.kernel(workgroup_size=(1, 1, 1))
def intrinsic_objective(
    source: vd.TensorView[vd.f32, (4,), vd.read],
    output: vd.TensorView[vd.f32, (4,), vd.write],
) -> None:
    a = source[0]
    b = source[1]
    c = source[2]
    d = source[3]
    output[0] = vd.tan(a) + vd.asin(b) + vd.atan(c) + vd.tanh(d)
    output[1] = vd.rsqrt(c * c + 1.0) * vd.fma(a, b, d)
    output[2] = vd.round(a) + vd.ceil(b) * a + vd.trunc(c) + vd.sign(d) * b
    output[3] = vd.select(vd.isfinite(a), a * a, 0.0) + (1.0 if vd.isnan(b) else 0.0)


_ROUNDING_EDGES = np.array(
    (2.5, -2.5, 0.5, -0.5, 1.5, -1.7, 0.0, -0.0, 3.0, -3.5, 4.5, -1.0e9, 1.0e7 + 1.0, np.nan, np.inf, -np.inf),
    dtype=np.float32,
)


def _rounding_expected(values: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        columns = (
            np.ceil(values),
            np.rint(values),
            np.trunc(values),
            np.sign(values),
            values * np.float32(3.0) + np.float32(1.0),
            np.isnan(values),
            np.isfinite(values),
        )
    return np.stack(columns, axis=1).astype(np.float32)


def _transcendental_tolerance(backend: BackendRow) -> dict[str, float]:
    # GLSL.std.450 states tan, asin, atan, and tanh only as derived from sin, cos, and exp.
    if backend.name in ("CPU", "CUDA"):
        return {"rtol": 2e-6, "atol": 1e-7}
    return {"rtol": 1e-4, "atol": 2e-5}


def _ulp(value: np.ndarray) -> np.ndarray:
    return np.spacing(np.abs(np.asarray(value, dtype=np.float32))).astype(np.float64)


def _glsl_asin_bound(x: np.ndarray) -> np.ndarray:
    """The error the Vulkan specification allows GLSL.std.450 Asin: that of atan2(x, sqrt(1 - x * x)), where atan2
    has 4096 ULP and sqrt is 1 / inversesqrt. Mesa's Asin uses most of it near |x| = 0.93."""

    square = x * x
    radicand = 1.0 - square
    root = np.sqrt(radicand)
    radicand_error = 0.5 * _ulp(square) + 0.5 * _ulp(radicand)
    # inversesqrt has 2 ULP and the division 2.5 ULP.
    root_error = root - np.sqrt(np.maximum(radicand - radicand_error, 0.0)) + 4.5 * _ulp(root)
    # d/dr atan2(x, r) = -x / (x * x + r * r), and x * x + r * r = 1.
    return 4096.0 * _ulp(np.arcsin(x)) + np.abs(x) * root_error


def _assert_transcendentals_match(
    actual: np.ndarray, expected: np.ndarray, backend: BackendRow, asin_column: int, asin_operand: np.ndarray
) -> None:
    tolerance = _transcendental_tolerance(backend)
    allowed = tolerance["atol"] + tolerance["rtol"] * np.abs(expected)
    if backend.name not in ("CPU", "CUDA"):
        allowed[:, asin_column] = np.maximum(allowed[:, asin_column], _glsl_asin_bound(asin_operand))
    np.testing.assert_array_less(np.abs(actual - expected), allowed)


class MathIntrinsicKernelTests(unittest.TestCase):
    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_rounding_and_classification_match_numpy(self, backend: BackendRow) -> None:
        output = vd.storage.zeros(dtype=vd.f32, shape=(_ROUNDING_EDGES.size, 7))
        rounding_and_classes(output, vd.storage.from_numpy(_ROUNDING_EDGES), grid=(_ROUNDING_EDGES.size // 4, 1, 1))
        actual = output.to_numpy()
        expected = _rounding_expected(_ROUNDING_EDGES)
        np.testing.assert_array_equal(actual, expected)
        numbers = ~np.isnan(_ROUNDING_EDGES)
        np.testing.assert_array_equal(np.signbit(actual[numbers, :4]), np.signbit(expected[numbers, :4]))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_transcendentals_match_numpy(self, backend: BackendRow) -> None:
        values = np.linspace(-1.25, 1.25, 32, dtype=np.float32)
        output = vd.storage.zeros(dtype=vd.f32, shape=(values.size, 5))
        transcendentals(output, vd.storage.from_numpy(values), grid=(values.size // 4, 1, 1))
        wide = values.astype(np.float64)
        clamped = np.clip(wide, -1.0, 1.0)
        expected = np.stack(
            (
                np.tan(wide),
                np.arcsin(clamped),
                np.arctan(wide * 4.0),
                np.tanh(wide * 16.0),
                1.0 / np.sqrt(np.abs(wide) + 0.25),
            ),
            axis=1,
        )
        _assert_transcendentals_match(output.to_numpy(), expected, backend, 1, clamped)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_vector_operands_apply_elementwise(self, backend: BackendRow) -> None:
        rows = np.array(
            ((2.5, -0.5, 1.7), (-2.5, 0.0, -1.2), (0.5, np.nan, 3.0), (-0.0, 4.5, -3.5)),
            dtype=np.float32,
        )
        output = vd.storage.zeros(dtype=vd.f32, shape=(rows.shape[0], 13))
        vector_intrinsics(output, vd.storage.from_numpy(rows), grid=(1, 1, 1))
        expected = np.concatenate(
            (
                np.rint(rows),
                np.sign(rows),
                rows * rows + rows,
                np.trunc(rows),
                np.isnan(rows).any(axis=1, keepdims=True),
            ),
            axis=1,
        ).astype(np.float32)
        np.testing.assert_allclose(output.to_numpy(), expected, rtol=1e-6, equal_nan=True)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_integer_sign_matches_numpy(self, backend: BackendRow) -> None:
        signed = np.array((-7, 0, 9, -2147483648), dtype=np.int32)
        unsigned = np.array((0, 1, 4000000000, 7), dtype=np.uint32)
        output = vd.storage.zeros(dtype=vd.i32, shape=(4, 2))
        integer_signs(output, vd.storage.from_numpy(signed), vd.storage.from_numpy(unsigned), grid=(1, 1, 1))
        expected = np.stack((np.sign(signed), np.sign(unsigned).astype(np.int32)), axis=1)
        np.testing.assert_array_equal(output.to_numpy(), expected)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True, program_vjp=True))
    def test_vjp_follows_the_analytic_derivatives(self, backend: BackendRow) -> None:
        a, b, c, d = 0.3, 0.4, -0.7, 0.6
        source = vd.storage.from_numpy(np.array((a, b, c, d), dtype=np.float32))
        output = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        _, pullback = vd.ad.vjp(intrinsic_objective, wrt=("source",), outputs=("output",))(
            source, output, grid=(1, 1, 1)
        )
        inverse = 1.0 / np.sqrt(c * c + 1.0)
        fused = a * b + d
        expected = np.array(
            (
                1.0 + np.tan(a) ** 2 + inverse * b + np.ceil(b) + 2.0 * a,
                1.0 / np.sqrt(1.0 - b * b) + inverse * a + np.sign(d),
                1.0 / (1.0 + c * c) - fused * c * inverse**3,
                1.0 - np.tanh(d) ** 2 + inverse,
            )
        )
        np.testing.assert_allclose(pullback(None)["source"].to_numpy(), expected, rtol=1e-5)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True, program_vjp=True))
    def test_sign_and_rounding_have_zero_gradient_at_their_steps(self, backend: BackendRow) -> None:
        source = vd.storage.from_numpy(np.array((2.5, 0.3, -1.5, 0.0), dtype=np.float32))
        output = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        _, pullback = vd.ad.vjp(intrinsic_objective, wrt=("source",), outputs=("output",))(
            source, output, grid=(1, 1, 1)
        )
        gradient = pullback({"output": np.array((0.0, 0.0, 1.0, 0.0), dtype=np.float32)})["source"].to_numpy()
        np.testing.assert_array_equal(gradient, np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float32))


expand_backend_matrix_tests(MathIntrinsicKernelTests)


@vd.fragment
def rounding_fragment(values: vd.TensorView[vd.f32, (vd.dyn, 4), vd.read]) -> vd.Vector[vd.f32, 4]:
    row = vd.u32(vd.fragment_coord().x)
    a = values[row, 0]
    b = values[row, 1]
    c = values[row, 2]
    d = values[row, 3]
    flags = (1.0 if vd.isnan(d) else 0.0) + (2.0 if vd.isfinite(d) else 0.0)
    return vd.Vector([vd.round(a) + vd.trunc(b), vd.sign(c) * vd.ceil(b), vd.fma(a, b, c), flags])


@vd.fragment
def transcendental_fragment(values: vd.TensorView[vd.f32, (vd.dyn, 4), vd.read]) -> vd.Vector[vd.f32, 4]:
    row = vd.u32(vd.fragment_coord().x)
    a = values[row, 0]
    b = values[row, 1]
    c = values[row, 2]
    d = values[row, 3]
    return vd.Vector([vd.tan(a), vd.asin(b), vd.atan(c), vd.tanh(d) + vd.rsqrt(vd.abs(c) + 1.0)])


_FULL_SCREEN = np.array(((-1.0, -1.0), (3.0, -1.0), (-1.0, 3.0)), dtype=np.float32)


def _draw_columns(fragment: Any, rows: np.ndarray) -> np.ndarray:
    """One pixel column per input row; returns the fragment's four outputs for each row."""

    target = vd.Texture.zeros(shape=(2, rows.shape[0]), format=vd.rgba32_float)
    vd.pipeline(triangle_vertex, fragment)(
        position=vd.storage.from_numpy(_FULL_SCREEN),
        values=vd.storage.from_numpy(rows),
        render_pass=vd.render_pass(
            vd.RenderTarget.from_attachments(colors={0: target}), color=vd.clear((0.0, 0.0, 0.0, 0.0))
        ),
    )
    return target.to_numpy()[0]


class _MathIntrinsicFragmentCases:
    arch: Any
    requirements: BackendRequirements

    def setUp(self) -> None:
        require_available(probe_backend(backend_row(self.arch), self.requirements))

    def test_rounding_and_classification_in_a_fragment_match_numpy(self) -> None:
        rows = np.array(
            (
                (2.5, -1.7, -3.0, np.nan),
                (-2.5, 1.7, 0.0, np.inf),
                (0.5, -0.5, 4.0, 1.0),
                (1.5, 2.2, -0.5, -np.inf),
                (3.5, -2.5, 2.0, 0.0),
                (-0.5, 0.25, -2.0, -7.0),
            ),
            dtype=np.float32,
        )
        a, b, c, d = (rows[:, axis] for axis in range(4))
        with np.errstate(invalid="ignore"):
            expected = np.stack(
                (np.rint(a) + np.trunc(b), np.sign(c) * np.ceil(b), a * b + c, np.isnan(d) + 2.0 * np.isfinite(d)),
                axis=1,
            ).astype(np.float32)
        np.testing.assert_allclose(_draw_columns(rounding_fragment, rows), expected, rtol=1e-6)

    def test_transcendentals_in_a_fragment_match_numpy(self) -> None:
        rows = np.array(
            ((0.5, 0.25, -3.0, 0.75), (-1.2, -0.9, 0.4, -12.0), (0.0, 1.0, 20.0, 18.0), (1.0, -0.3, -0.1, -0.2)),
            dtype=np.float32,
        )
        wide = rows.astype(np.float64)
        a, b, c, d = (wide[:, axis] for axis in range(4))
        expected = np.stack(
            (np.tan(a), np.arcsin(b), np.arctan(c), np.tanh(d) + 1.0 / np.sqrt(np.abs(c) + 1.0)), axis=1
        )
        _assert_transcendentals_match(
            _draw_columns(transcendental_fragment, rows), expected, backend_row(self.arch), 1, b
        )


class OpenGLMathIntrinsicFragmentTests(_MathIntrinsicFragmentCases, unittest.TestCase):
    arch = vd.opengl
    requirements = BackendRequirements(graphics=True, minimum_api_version=(4, 3))


class OpenGLESMathIntrinsicFragmentTests(_MathIntrinsicFragmentCases, unittest.TestCase):
    arch = vd.opengles
    requirements = BackendRequirements(graphics=True, minimum_api_version=(3, 1))


class VulkanMathIntrinsicFragmentTests(_MathIntrinsicFragmentCases, unittest.TestCase):
    arch = vd.vulkan
    requirements = BackendRequirements(graphics=True)


class DirectXMathIntrinsicFragmentTests(_MathIntrinsicFragmentCases, unittest.TestCase):
    arch = vd.directx
    requirements = BackendRequirements(graphics=True)


class MetalMathIntrinsicFragmentTests(_MathIntrinsicFragmentCases, unittest.TestCase):
    arch = vd.metal
    requirements = BackendRequirements(graphics=True)


if __name__ == "__main__":
    unittest.main()
