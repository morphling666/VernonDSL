from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Annotated

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, BackendRow, backend_matrix_test, expand_backend_matrix_tests
from language_contract_cases import case_by_id
from language_contract_runner import contract_oracle
from language_contract_traceability import covers_case
from vernon_dsl._program_assets.cooking import cook_program_asset

COMPUTE = BackendRequirements(compute=True, storage_buffers=True)


@vd.kernel(workgroup_size=(64, 1, 1))
def mark_launched(
    marks: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    marks[gid[0]] = vd.u32(1)


@vd.kernel(workgroup_size=(64, 1, 1))
def mark_count(
    groups: vd.TensorView[vd.u32, (3,), vd.read],
    marks: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    marks[gid[0]] = groups[0]


@vd.kernel(workgroup_size=(1, 1, 1))
def mark_workgroups(
    marks: vd.TensorView[vd.u32, (vd.dyn, vd.dyn), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    marks[gid[1], gid[0]] = marks[gid[1], gid[0]] + vd.u32(1)


@vd.kernel(workgroup_size=(1, 1, 1))
def write_groups(
    count: vd.TensorView[vd.u32, (1,), vd.read],
    groups: vd.TensorView[vd.u32, (3,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    if gid[0] == 0:
        groups[0] = (count[0] + 63) // 64
        groups[1] = vd.u32(1)
        groups[2] = vd.u32(1)


@vd.kernel(workgroup_size=(1, 1, 1))
def mark_volume(
    marks: vd.TensorView[vd.u32, (vd.dyn, vd.dyn, vd.dyn), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    marks[gid[2], gid[1], gid[0]] = marks[gid[2], gid[1], gid[0]] + vd.u32(1)


@vd.kernel(workgroup_size=(64, 1, 1))
def workgroup_sums(
    values: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    totals: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    lid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    """Each workgroup's 64 values summed through workgroup storage; only its last lane writes."""
    shared = vd.workgroup_storage(vd.u32, shape=(64,))
    lane = lid[0]
    shared[lane] = values[group[0] * 64 + lane]
    vd.workgroup_barrier()
    for level in vd.static(range(6)):
        if lane < (32 >> level):
            shared[lane] = shared[lane] + shared[lane + (32 >> level)]
        vd.workgroup_barrier()
    if lane == 63:
        totals[group[0]] = shared[0]


class SignedGroups(vd.Module):
    def forward(self, marks) -> None:
        groups = vd.storage.zeros(dtype=vd.i32, shape=(3,))
        mark_launched(marks, grid=groups)


class WrittenGroups(vd.Module):
    def forward(self, count, groups) -> None:
        write_groups(count, groups, grid=groups)


class MarkGroups(vd.Module):
    def forward(self, groups, marks) -> None:
        mark_launched(marks, grid=groups)


class MarkCountArgument(vd.Module):
    def forward(self, groups, marks) -> None:
        mark_count(groups, marks, grid=groups)


class MarkEachWorkgroup(vd.Module):
    def forward(self, groups, marks) -> None:
        mark_workgroups(marks, grid=groups)


class MarkVolume(vd.Module):
    def forward(self, groups, marks) -> None:
        mark_volume(marks, grid=groups)


class WorkgroupSums(vd.Module):
    def forward(self, count, values, totals) -> None:
        groups = vd.storage.zeros(dtype=vd.u32, shape=(3,))
        write_groups(count, groups, grid=(1, 1, 1))
        workgroup_sums(values, totals, grid=groups)


class MarkCounted(vd.Module):
    def forward(self, count, marks) -> None:
        groups = vd.storage.zeros(dtype=vd.u32, shape=(3,))
        write_groups(count, groups, grid=(1, 1, 1))
        mark_launched(marks, grid=groups)


mark_groups_asset = vd.program_asset(id="mark_groups", program=MarkGroups())


def _marked(groups: int, total: int) -> np.ndarray:
    expected = np.zeros(total, dtype=np.uint32)
    expected[: 64 * groups] = 1
    return expected


class DeviceGridTest(unittest.TestCase):
    @backend_matrix_test(COMPUTE)
    def test_a_module_dispatches_counts_its_kernel_does_not_take(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 8,))
        MarkGroups()(vd.storage.from_numpy(np.array([5, 1, 1], dtype=np.uint32)), marks)
        np.testing.assert_array_equal(marks.to_numpy(), _marked(5, 64 * 8))

    @backend_matrix_test(COMPUTE)
    def test_a_kernel_may_also_read_its_counts(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 4,))
        MarkCountArgument()(vd.storage.from_numpy(np.array([3, 1, 1], dtype=np.uint32)), marks)
        np.testing.assert_array_equal(marks.to_numpy(), 3 * _marked(3, 64 * 4))

    @backend_matrix_test(COMPUTE)
    def test_each_axis_runs_its_count_once(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(4, 8))
        MarkEachWorkgroup()(vd.storage.from_numpy(np.array([3, 2, 1], dtype=np.uint32)), marks)
        expected = np.zeros((4, 8), dtype=np.uint32)
        expected[:2, :3] = 1
        np.testing.assert_array_equal(marks.to_numpy(), expected)

    @backend_matrix_test(COMPUTE)
    def test_a_kernel_written_count_sizes_a_later_dispatch(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 16,))
        counted = MarkCounted()
        counted(vd.storage.from_numpy(np.array([300], dtype=np.uint32)), marks)
        np.testing.assert_array_equal(marks.to_numpy(), _marked(5, 64 * 16))
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 16,))
        counted(vd.storage.from_numpy(np.array([700], dtype=np.uint32)), marks)
        np.testing.assert_array_equal(marks.to_numpy(), _marked(11, 64 * 16))

    @backend_matrix_test(COMPUTE)
    def test_a_call_dispatches_the_counts_of_each_call(self, backend: BackendRow) -> None:
        program = MarkGroups()
        for groups in (2, 6):
            marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 8,))
            program(vd.storage.from_numpy(np.array([groups, 1, 1], dtype=np.uint32)), marks)
            np.testing.assert_array_equal(marks.to_numpy(), _marked(groups, 64 * 8))

    @backend_matrix_test(COMPUTE)
    def test_counts_past_what_the_device_holds_at_once_run_each_workgroup_once(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(3, 5000))
        MarkEachWorkgroup()(vd.storage.from_numpy(np.array([5000, 3, 1], dtype=np.uint32)), marks)
        np.testing.assert_array_equal(marks.to_numpy(), np.ones((3, 5000), dtype=np.uint32))

    @backend_matrix_test(COMPUTE)
    def test_every_axis_of_the_counts_reaches_the_kernel(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(3, 4, 6))
        MarkVolume()(vd.storage.from_numpy(np.array([5, 3, 2], dtype=np.uint32)), marks)
        expected = np.zeros((3, 4, 6), dtype=np.uint32)
        expected[:2, :3, :5] = 1
        np.testing.assert_array_equal(marks.to_numpy(), expected)

    @backend_matrix_test(COMPUTE)
    def test_counted_workgroups_keep_their_storage_and_barriers(self, backend: BackendRow) -> None:
        groups = 4000
        values = np.random.default_rng(7).integers(0, 1000, size=64 * groups, dtype=np.uint32)
        totals = vd.storage.zeros(dtype=vd.u32, shape=(groups + 1,))
        WorkgroupSums()(
            vd.storage.from_numpy(np.array([64 * groups], dtype=np.uint32)), vd.storage.from_numpy(values), totals
        )
        expected = np.append(values.reshape(groups, 64).sum(axis=1, dtype=np.uint32), np.uint32(0))
        np.testing.assert_array_equal(totals.to_numpy(), expected)

    @backend_matrix_test(COMPUTE)
    def test_zero_counts_dispatch_nothing(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64,))
        MarkGroups()(vd.storage.from_numpy(np.array([0, 1, 1], dtype=np.uint32)), marks)
        np.testing.assert_array_equal(marks.to_numpy(), np.zeros(64, dtype=np.uint32))

    @backend_matrix_test(COMPUTE)
    def test_an_eager_call_reads_its_counts_back(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 4,))
        groups = vd.storage.from_numpy(np.array([2, 1, 1], dtype=np.uint32))
        mark_launched(marks, grid=groups)
        np.testing.assert_array_equal(marks.to_numpy(), _marked(2, 64 * 4))

    @covers_case("LANG-DISPATCH-003/counts-type", layers="F")
    @covers_case("LANG-DISPATCH-003/written-counts", layers="F")
    def test_the_counts_are_three_u32_the_call_does_not_write(self) -> None:
        typed = case_by_id("LANG-DISPATCH-003/counts-type")
        written = case_by_id("LANG-DISPATCH-003/written-counts")
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64,))
        signed = vd.storage.from_numpy(np.array([1, 1, 1], dtype=np.int32))
        four = vd.storage.from_numpy(np.array([1, 1, 1, 1], dtype=np.uint32))
        with contract_oracle(typed):
            with self.assertRaisesRegex(TypeError, typed.expected_diagnostic):
                mark_launched(marks, grid=signed)
            with self.assertRaisesRegex(TypeError, typed.expected_diagnostic):
                SignedGroups()(marks)
            with self.assertRaisesRegex(TypeError, "element type conflicts with Module parameter 'groups'"):
                MarkGroups()(signed, marks)
            with self.assertRaisesRegex(TypeError, typed.expected_diagnostic):
                mark_launched(marks, grid=four)
        count = vd.storage.from_numpy(np.array([64], dtype=np.uint32))
        groups = vd.storage.from_numpy(np.array([1, 1, 1], dtype=np.uint32))
        with contract_oracle(written):
            with self.assertRaisesRegex(TypeError, written.expected_diagnostic):
                write_groups(count, groups, grid=groups)
            with self.assertRaisesRegex(TypeError, written.expected_diagnostic):
                WrittenGroups()(count, groups)

    @backend_matrix_test(COMPUTE)
    def test_an_eager_list_grid_is_a_host_grid(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 4,))
        mark_launched(marks, grid=[3, 1, 1])
        np.testing.assert_array_equal(marks.to_numpy(), _marked(3, 64 * 4))

    @backend_matrix_test(COMPUTE)
    def test_counts_past_one_on_a_unit_axis_are_rejected_where_they_are_read(self, backend: BackendRow) -> None:
        if backend.architecture != vd.cpu:
            self.skipTest("a GPU reads its counts on the device, after the host could check them")
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 4,))
        with self.assertRaisesRegex(RuntimeError, "axis y must equal 1"):
            MarkGroups()(vd.storage.from_numpy(np.array([1, 2, 1], dtype=np.uint32)), marks)

    @covers_case("LANG-DISPATCH-003/counts-operand", layers="F")
    def test_the_cooked_node_reads_its_counts_through_an_access_no_binding_names(self) -> None:
        case = case_by_id("LANG-DISPATCH-003/counts-operand")
        with tempfile.TemporaryDirectory() as directory:
            manifest = cook_program_asset(
                program_asset=f"{Path(__file__)}:mark_groups_asset", output=directory, target="vulkan"
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
        (node,) = document["variants"][0]["program"]["graphs"][0]["nodes"]
        with contract_oracle(case):
            access = node["operation"][case.expected]
            self.assertEqual(node["accesses"][access]["tag"], "read")
            self.assertNotIn(access, [binding.get("access") for binding in node["bindings"]])


expand_backend_matrix_tests(DeviceGridTest)


if __name__ == "__main__":
    unittest.main()
