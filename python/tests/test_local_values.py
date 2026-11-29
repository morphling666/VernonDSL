from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Annotated

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import (
    BackendRequirements,
    BackendRow,
    backend_matrix_test,
    expand_backend_matrix_tests,
)
from vernon_dsl.frontend.compiler import compile_file

_COUNT = 70


@vd.kernel(workgroup_size=(64, 1, 1))
def cholesky_dynamic(
    a: vd.TensorView[vd.f32, (vd.dyn, 6, 6), vd.read],
    out: vd.TensorView[vd.f32, (vd.dyn, 6, 6), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    e = gid[0]
    if e < count:
        m = a[e]
        for j in range(6):
            s = m[j, j]
            for k in range(j):
                s = s - m[j, k] * m[j, k]
            m = m.at[j, j].set(vd.sqrt(s))
            for i in range(j + 1, 6):
                t = m[i, j]
                for k in range(j):
                    t = t - m[i, k] * m[j, k]
                m = m.at[i, j].set(t / m[j, j])
        for i in range(6):
            for j in range(6):
                out[e, i, j] = m[i, j] if j <= i else 0.0


@vd.kernel(workgroup_size=(64, 1, 1))
def cholesky_dynamic_8(
    a: vd.TensorView[vd.f32, (vd.dyn, 8, 8), vd.read],
    out: vd.TensorView[vd.f32, (vd.dyn, 8, 8), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    e = gid[0]
    if e < count:
        m = a[e]
        for j in range(8):
            s = m[j, j]
            for k in range(j):
                s = s - m[j, k] * m[j, k]
            m = m.at[j, j].set(vd.sqrt(s))
            for i in range(j + 1, 8):
                t = m[i, j]
                for k in range(j):
                    t = t - m[i, k] * m[j, k]
                m = m.at[i, j].set(t / m[j, j])
        for i in range(8):
            for j in range(8):
                out[e, i, j] = m[i, j] if j <= i else 0.0


@vd.kernel(workgroup_size=(64, 1, 1))
def cholesky_dynamic_10(
    a: vd.TensorView[vd.f32, (vd.dyn, 10, 10), vd.read],
    out: vd.TensorView[vd.f32, (vd.dyn, 10, 10), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    e = gid[0]
    if e < count:
        m = a[e]
        for j in range(10):
            s = m[j, j]
            for k in range(j):
                s = s - m[j, k] * m[j, k]
            m = m.at[j, j].set(vd.sqrt(s))
            for i in range(j + 1, 10):
                t = m[i, j]
                for k in range(j):
                    t = t - m[i, k] * m[j, k]
                m = m.at[i, j].set(t / m[j, j])
        for i in range(10):
            for j in range(10):
                out[e, i, j] = m[i, j] if j <= i else 0.0


@vd.kernel(workgroup_size=(64, 1, 1))
def bubble_sort_rows(
    keys: vd.TensorView[vd.i32, (vd.dyn, 36), vd.read],
    out: vd.TensorView[vd.i32, (vd.dyn, 36), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    e = gid[0]
    if e < count:
        row = keys[e]
        for i in range(36):
            for j in range(35 - i):
                left = row[j]
                right = row[j + 1]
                if left > right:
                    row = row.at[j].set(right)
                    row = row.at[j + 1].set(left)
        for i in range(36):
            out[e, i] = row[i]


@vd.kernel(workgroup_size=(64, 1, 1))
def cholesky_static(
    a: vd.TensorView[vd.f32, (vd.dyn, 6, 6), vd.read],
    out: vd.TensorView[vd.f32, (vd.dyn, 6, 6), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    e = gid[0]
    if e < count:
        m = a[e]
        lower = vd.tensor.zeros(vd.f32, (6, 6))
        for j in vd.static(range(6)):
            s = m[j, j]
            for k in vd.static(range(j)):
                s = s - lower[j, k] * lower[j, k]
            lower = lower.at[j, j].set(vd.sqrt(s))
            for i in vd.static(range(j + 1, 6)):
                t = m[i, j]
                for k in vd.static(range(j)):
                    t = t - lower[i, k] * lower[j, k]
                lower = lower.at[i, j].set(t / lower[j, j])
        out[e] = lower


@vd.kernel(workgroup_size=(64, 1, 1))
def constructors_and_versions(
    a: vd.TensorView[vd.f32, (vd.dyn, 6, 6), vd.read],
    out: vd.TensorView[vd.f32, (vd.dyn, 6, 6), vd.read_write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    e = gid[0]
    if e < count:
        m = a[e]
        acc = vd.tensor.eye(vd.f32, 6) + vd.tensor.full(vd.f32, (6, 6), 0.5)
        for i in range(6):
            for j in range(6):
                acc = acc.at[i, j].add(m[j, i])
        # `before` stays live across the update, so the web holds two versions and keeps its register form.
        before = acc
        acc = acc.at[e % 6, 0].set(-1.0)
        row = vd.u32(0)
        while row < 6:
            acc = acc.at[row, 5].add(before[row, 0])
            row = row + 1
        out[e] = acc
        out[e, 0] += 100.0


@vd.kernel(workgroup_size=(4, 1, 1))
def dynamic_update_objective(
    scale: vd.f32,
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = vd.i32(gid[0])
    lanes = vd.tensor.zeros(vd.f32, (8,))
    for i in range(8):
        lanes = lanes.at[(i + x) % 8].set(scale * vd.f32(i + 1))
    for i in range(8):
        lanes = lanes.at[i].add(lanes[(i + 1) % 8] * scale)
    output[x] = lanes[x]


@vd.kernel(workgroup_size=(1, 1, 1))
def out_of_range_updates(
    index: vd.i32,
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
) -> None:
    promoted = vd.tensor.full(vd.f32, (8,), 1.0)
    held = vd.tensor.full(vd.f32, (3,), 1.0)
    for i in range(8):
        promoted = promoted.at[i].add(vd.f32(i))
    promoted = promoted.at[index].set(-5.0)
    held = held.at[index].set(-5.0)
    for i in range(8):
        output[i] = promoted[i]
    for i in range(3):
        output[8 + i] = held[i]


dynamic_update_objective_vjp = vd.ad.vjp(dynamic_update_objective, wrt=("scale",), outputs=("output",))


def _spd(count: int, size: int = 6) -> np.ndarray:
    rng = np.random.default_rng(3)
    b = rng.standard_normal((count, size, size)).astype(np.float32)
    return (b @ b.transpose(0, 2, 1) + size * np.eye(size, dtype=np.float32)).astype(np.float32)


def _objective(scale: float) -> np.ndarray:
    result = np.zeros(4)
    for x in range(4):
        lanes = np.zeros(8)
        for i in range(8):
            lanes[(i + x) % 8] = scale * (i + 1)
        for i in range(8):
            lanes[i] += lanes[(i + 1) % 8] * scale
        result[x] = lanes[x]
    return result


@expand_backend_matrix_tests
class LocalValueTests(unittest.TestCase):
    def _cholesky(self, backend: BackendRow, kernel: object, size: int = 6) -> None:
        vd.init(arch=backend.architecture)  # type: ignore[arg-type]
        a = _spd(_COUNT, size)
        out = vd.storage.zeros(dtype=vd.f32, shape=(_COUNT, size, size))
        kernel(vd.storage.from_numpy(a), out, _COUNT, grid=(2, 1, 1))  # type: ignore[operator]
        np.testing.assert_allclose(out.to_numpy(), np.linalg.cholesky(a), rtol=1e-5, atol=1e-5)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_dynamically_updated_local_tensor(self, backend: BackendRow) -> None:
        self._cholesky(backend, cholesky_dynamic)

    # Apple's shader compiler drops stores to a dynamically indexed scalar array of about 36 to 81 elements once it
    # unrolls the loops around them, so the sizes straddle that range.
    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_dynamically_updated_local_tensors_of_several_sizes(self, backend: BackendRow) -> None:
        for size, kernel in ((8, cholesky_dynamic_8), (10, cholesky_dynamic_10)):
            with self.subTest(size=size):
                self._cholesky(backend, kernel, size)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_dynamically_swapped_integer_elements(self, backend: BackendRow) -> None:
        vd.init(arch=backend.architecture)  # type: ignore[arg-type]
        keys = np.random.default_rng(5).integers(-1000, 1000, size=(_COUNT, 36), dtype=np.int32)
        out = vd.storage.zeros(dtype=vd.i32, shape=(_COUNT, 36))
        bubble_sort_rows(vd.storage.from_numpy(keys), out, _COUNT, grid=(2, 1, 1))
        np.testing.assert_array_equal(out.to_numpy(), np.sort(keys, axis=1))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_static_loops_and_subtensor_store(self, backend: BackendRow) -> None:
        self._cholesky(backend, cholesky_static)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_constructors_live_versions_and_while_carried_updates(self, backend: BackendRow) -> None:
        vd.init(arch=backend.architecture)  # type: ignore[arg-type]
        a = np.random.default_rng(4).standard_normal((_COUNT, 6, 6)).astype(np.float32)
        out = vd.storage.zeros(dtype=vd.f32, shape=(_COUNT, 6, 6))
        constructors_and_versions(vd.storage.from_numpy(a), out, _COUNT, grid=(2, 1, 1))
        expected = a.transpose(0, 2, 1) + np.eye(6, dtype=np.float32) + 0.5
        before = expected[:, :, 0].copy()
        expected[np.arange(_COUNT), np.arange(_COUNT) % 6, 0] = -1.0
        expected[:, :, 5] += before
        expected[:, 0, :] += 100.0
        np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-6, atol=1e-5)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_an_update_out_of_range_changes_nothing(self, backend: BackendRow) -> None:
        vd.init(arch=backend.architecture)  # type: ignore[arg-type]
        expected = np.concatenate([1.0 + np.arange(8), np.ones(3)]).astype(np.float32)
        for index in (100, 8, -9):
            output = vd.storage.zeros(dtype=vd.f32, shape=(11,))
            out_of_range_updates(index, output, grid=(1, 1, 1))
            np.testing.assert_array_equal(output.to_numpy(), expected, err_msg=f"index {index}")


class LocalValueGradientTests(unittest.TestCase):
    def test_dynamic_updates_differentiate(self) -> None:
        vd.init(arch=vd.cpu)
        output = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        _, pullback = dynamic_update_objective_vjp(np.float32(1.5), output, grid=(1, 1, 1))
        np.testing.assert_allclose(output.to_numpy(), _objective(1.5), rtol=1e-6)
        cotangent = np.ones(4, dtype=np.float32)
        step = 1e-3
        expected = (_objective(1.5 + step) - _objective(1.5 - step)).sum() / (2 * step)
        np.testing.assert_allclose(pullback(cotangent)["scale"], expected, rtol=1e-4)


class LocalValueDiagnosticsTests(unittest.TestCase):
    def _compile_error(self, body: str, view: str = "(vd.dyn, 4)") -> str:
        source = (
            "import vernon_dsl as vd\n\n"
            "@vd.kernel(workgroup_size=(1, 1, 1))\n"
            f"def k(a: vd.TensorView[vd.f32, {view}, vd.read], out: vd.TensorView[vd.f32, (vd.dyn,), vd.write],"
            " n: vd.u32) -> None:\n"
            "    lanes = vd.tensor.zeros(vd.f32, (4,))\n"
            f"{body}"
            "    out[0] = lanes[0]\n"
        )
        # Static loops expand in the module graph, which `compile_file` runs and `compile_source` does not.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local_values_diagnostics.py"
            path.write_text(source, encoding="utf-8")
            with self.assertRaises(vd.CompileError) as raised:
                compile_file(path, entry="k")
        return str(raised.exception)

    def test_a_constant_element_read_out_of_range_is_an_error(self) -> None:
        self.assertIn("index -5 is outside an axis of extent 4", self._compile_error("    out[1] = lanes[-5]\n"))

    def test_static_loop_rules(self) -> None:
        loop = "    for k in vd.static(range(4)):\n"
        self.assertIn("static loop variable 'k' is assigned in its body", self._compile_error(loop + "        k = 2\n"))
        self.assertIn("cannot target a static loop", self._compile_error(loop + "        break\n"))
        self.assertIn(
            "vd.static range bounds must be compile-time expressions",
            self._compile_error("    for k in vd.static(range(n)):\n        lanes = lanes.at[k].set(1.0)\n"),
        )
        self.assertIn(
            "range step must not be zero",
            self._compile_error("    for k in vd.static(range(0, 4, 0)):\n        lanes = lanes.at[k].set(1.0)\n"),
        )

    def test_subtensor_loads_need_static_trailing_extents(self) -> None:
        self.assertIn(
            "a sub-tensor load needs static trailing extents",
            self._compile_error("    row = a[0]\n", view="(4, vd.dyn)"),
        )

    def test_device_constructor_spelling(self) -> None:
        self.assertIn(
            "positive compile-time integers", self._compile_error("    lanes = vd.tensor.zeros(vd.f32, (n,))\n")
        )
        self.assertIn("full(T, shape, value)", self._compile_error("    lanes = vd.tensor.full(vd.f32, (4,))\n"))


class LocalValuePythonModeTests(unittest.TestCase):
    def test_python_mode_constructors_and_static(self) -> None:
        self.assertEqual(list(vd.static(range(1, 7, 2))), [1, 3, 5])
        zeros = vd.tensor.zeros(vd.f32, (2, 3))
        self.assertIsInstance(zeros, vd.Tensor)
        self.assertEqual((zeros.shape, zeros.dtype), ((2, 3), np.float32))
        np.testing.assert_array_equal(vd.tensor.eye(vd.f64, 3), np.eye(3))
        np.testing.assert_array_equal(vd.tensor.full(vd.i32, (2,), 7), [7, 7])
        self.assertIsInstance(vd.storage.zeros(dtype=vd.f32, shape=(2,)), vd.TensorStorage)


if __name__ == "__main__":
    unittest.main()
