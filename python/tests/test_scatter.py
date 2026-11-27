from __future__ import annotations

import unittest
from typing import Annotated

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, BackendRow, backend_matrix_test, expand_backend_matrix_tests

from python.tests.compiler_test_support import compile_kernel_artifact


@vd.kernel(workgroup_size=(64, 1, 1))
def permute(
    destinations: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    if i < values.shape[0]:
        vd.scatter(output, destinations[i], values[i] * 2.0)


@vd.kernel(workgroup_size=(64, 1, 1))
def transpose_by_scatter(
    values: vd.TensorView[vd.i32, (vd.dyn, vd.dyn), vd.read],
    output: vd.TensorView[vd.i32, (vd.dyn, vd.dyn), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    rows = values.shape[0]
    columns = values.shape[1]
    if i < rows * columns:
        row = i // columns
        column = i % columns
        vd.scatter(output, (column, row), values[row, column])


@vd.kernel(workgroup_size=(64, 1, 1))
def permute_rows(
    destinations: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    rows: vd.TensorView[vd.f32, (vd.dyn, 3), vd.read],
    output: vd.TensorView[vd.f32, (vd.dyn, 3), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    if i < rows.shape[0]:
        vd.scatter(output, destinations[i], rows[i])


@vd.params
class Scattered:
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.write]


@vd.kernel(workgroup_size=(64, 1, 1))
def permute_into_params(
    destinations: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    outputs: Scattered,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    if i < destinations.shape[0]:
        vd.scatter(outputs.values, destinations[i], vd.f32(i))


@vd.kernel(workgroup_size=(64, 1, 1))
def permute_by_assignment(
    destinations: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    output[destinations[gid[0]]] = 1.0


@vd.kernel(workgroup_size=(64, 1, 1))
def scatter_into_workgroup_storage(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
) -> None:
    shared = vd.workgroup_storage(vd.f32, shape=(64,))
    vd.scatter(shared, 63 - lane_id[0], 1.0)
    vd.workgroup_barrier()
    output[lane_id[0]] = shared[lane_id[0]]


@vd.kernel(workgroup_size=(64, 1, 1))
def scatter_as_a_value(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    written = vd.scatter(output, gid[0], 1.0)
    output[gid[0]] = written


@vd.kernel(workgroup_size=(64, 1, 1))
def scatter_then_read_across_lanes(
    destinations: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    vd.scatter(output, destinations[i], 1.0)
    vd.workgroup_barrier()
    output[i] = output[i] + output[63 - i]


@vd.params
class Staging:
    counts: vd.TensorView[vd.u32, (vd.dyn,), vd.read]


@vd.kernel(workgroup_size=(64, 1, 1))
def append_after_a_loaded_base(
    staging: Staging,
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    if i < staging.counts[0]:
        output[staging.counts[1] + i] = values[i]


@vd.kernel(workgroup_size=(64, 1, 1))
def one_value_per_workgroup(
    output: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    lid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
) -> None:
    if lid[0] == 0:
        output[gid[0] // 64] = gid[0]


class ScatterTest(unittest.TestCase):
    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_stores_the_ownership_proof_accepts_need_no_scatter(self, backend: BackendRow) -> None:
        """A loaded base shifts every invocation's index alike, and `gid // 64` under a leader guard is the
        workgroup id, so both are ordinary stores."""
        count, base = 200, 37
        values = np.arange(count, dtype=np.float32) + 0.5
        output = vd.storage.zeros(dtype=vd.f32, shape=(base + count,))
        append_after_a_loaded_base(
            Staging(counts=vd.storage.from_numpy(np.array([count, base], dtype=np.uint32))),
            vd.storage.from_numpy(values),
            output,
            grid=((count + 63) // 64, 1, 1),
        )
        np.testing.assert_array_equal(output.to_numpy(), np.concatenate([np.zeros(base, np.float32), values]))
        leaders = vd.storage.zeros(dtype=vd.u32, shape=(5,))
        one_value_per_workgroup(leaders, grid=(5, 1, 1))
        np.testing.assert_array_equal(leaders.to_numpy(), np.arange(5, dtype=np.uint32) * 64)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_a_scatter_through_a_permutation_lands_every_value(self, backend: BackendRow) -> None:
        count = 1000
        destinations = np.random.default_rng(3).permutation(count).astype(np.uint32)
        values = np.arange(count, dtype=np.float32)
        output = vd.storage.zeros(dtype=vd.f32, shape=(count,))
        permute(
            vd.storage.from_numpy(destinations),
            vd.storage.from_numpy(values),
            output,
            grid=((count + 63) // 64, 1, 1),
        )
        expected = np.zeros(count, dtype=np.float32)
        expected[destinations] = values * 2.0
        np.testing.assert_array_equal(output.to_numpy(), expected)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_a_scatter_takes_one_index_per_dimension(self, backend: BackendRow) -> None:
        values = np.arange(5 * 7, dtype=np.int32).reshape(5, 7)
        output = vd.storage.zeros(dtype=vd.i32, shape=(7, 5))
        transpose_by_scatter(vd.storage.from_numpy(values), output, grid=(1, 1, 1))
        np.testing.assert_array_equal(output.to_numpy(), values.T)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_a_scatter_of_a_sub_tensor_stores_every_element(self, backend: BackendRow) -> None:
        count = 100
        destinations = np.random.default_rng(5).permutation(count).astype(np.uint32)
        rows = np.arange(count * 3, dtype=np.float32).reshape(count, 3)
        output = vd.storage.zeros(dtype=vd.f32, shape=(count, 3))
        permute_rows(
            vd.storage.from_numpy(destinations), vd.storage.from_numpy(rows), output, grid=((count + 63) // 64, 1, 1)
        )
        expected = np.zeros_like(rows)
        expected[destinations] = rows
        np.testing.assert_array_equal(output.to_numpy(), expected)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_a_scatter_stores_through_a_params_field(self, backend: BackendRow) -> None:
        count = 100
        destinations = np.random.default_rng(7).permutation(count).astype(np.uint32)
        values = vd.storage.zeros(dtype=vd.f32, shape=(count,))
        permute_into_params(
            vd.storage.from_numpy(destinations), Scattered(values=values), grid=((count + 63) // 64, 1, 1)
        )
        expected = np.zeros(count, dtype=np.float32)
        expected[destinations] = np.arange(count, dtype=np.float32)
        np.testing.assert_array_equal(values.to_numpy(), expected)

    def test_an_indexed_store_at_a_loaded_index_still_needs_a_proof(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "not proven lane-exclusive"):
            compile_kernel_artifact(permute_by_assignment, "cpu")

    def test_a_scatter_needs_device_storage(self) -> None:
        with self.assertRaisesRegex(vd.CompileError, "scatter requires device TensorView storage"):
            compile_kernel_artifact(scatter_into_workgroup_storage, "cpu")

    def test_a_scatter_is_a_statement(self) -> None:
        with self.assertRaisesRegex(vd.CompileError, "scatter is a statement and has no value"):
            compile_kernel_artifact(scatter_as_a_value, "cpu")

    def test_a_scattered_element_is_not_read_across_lanes_after_a_barrier(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "cross-lane or unproven read"):
            compile_kernel_artifact(scatter_then_read_across_lanes, "cpu")


expand_backend_matrix_tests(ScatterTest)


if __name__ == "__main__":
    unittest.main()
