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
    groups: vd.TensorView[vd.u32, (3,), vd.read],
    marks: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    marks[gid[0]] = vd.u32(1)


@vd.kernel(workgroup_size=(1, 1, 1))
def mark_workgroups(
    groups: vd.TensorView[vd.u32, (3,), vd.read],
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


@vd.kernel(workgroup_size=(64, 1, 1))
def signed_groups(
    groups: vd.TensorView[vd.i32, (3,), vd.read],
    marks: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    marks[gid[0]] = vd.u32(1)


@vd.kernel(workgroup_size=(64, 1, 1))
def four_groups(
    groups: vd.TensorView[vd.u32, (4,), vd.read],
    marks: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    marks[gid[0]] = vd.u32(1)


@vd.kernel(workgroup_size=(64, 1, 1))
def written_groups(
    groups: vd.TensorView[vd.u32, (3,), vd.read_write],
    marks: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    marks[gid[0]] = groups[0]


class SignedGroups(vd.Module):
    def forward(self, groups, marks) -> None:
        signed_groups(groups, marks, grid=groups)


class WrittenGroups(vd.Module):
    def forward(self, groups, marks) -> None:
        written_groups(groups, marks, grid=groups)


class MarkGroups(vd.Module):
    def forward(self, groups, marks) -> None:
        mark_launched(groups, marks, grid=groups)


class MarkEachWorkgroup(vd.Module):
    def forward(self, groups, marks) -> None:
        mark_workgroups(groups, marks, grid=groups)


class MarkCounted(vd.Module):
    def forward(self, count, marks) -> None:
        groups = vd.storage.zeros(dtype=vd.u32, shape=(3,))
        write_groups(count, groups, grid=(1, 1, 1))
        mark_launched(groups, marks, grid=groups)


class MarkForeignGroups(vd.Module):
    def forward(self, groups, other, marks) -> None:
        mark_launched(other, marks, grid=groups)


mark_groups_asset = vd.program_asset(id="mark_groups", program=MarkGroups())


def _marked(groups: int, total: int) -> np.ndarray:
    expected = np.zeros(total, dtype=np.uint32)
    expected[: 64 * groups] = 1
    return expected


class DeviceGridTest(unittest.TestCase):
    @backend_matrix_test(COMPUTE)
    def test_a_module_dispatches_the_counts_of_an_argument(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 8,))
        MarkGroups()(vd.storage.from_numpy(np.array([5, 1, 1], dtype=np.uint32)), marks)
        np.testing.assert_array_equal(marks.to_numpy(), _marked(5, 64 * 8))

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
    def test_zero_counts_dispatch_nothing(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64,))
        MarkGroups()(vd.storage.from_numpy(np.array([0, 1, 1], dtype=np.uint32)), marks)
        np.testing.assert_array_equal(marks.to_numpy(), np.zeros(64, dtype=np.uint32))

    @backend_matrix_test(COMPUTE)
    def test_an_eager_call_reads_its_counts_back(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 4,))
        groups = vd.storage.from_numpy(np.array([2, 1, 1], dtype=np.uint32))
        mark_launched(groups, marks, grid=groups)
        np.testing.assert_array_equal(marks.to_numpy(), _marked(2, 64 * 4))

    @covers_case("LANG-DISPATCH-003/foreign-counts", layers="F")
    def test_the_counts_must_be_an_argument_of_the_call(self) -> None:
        case = case_by_id("LANG-DISPATCH-003/foreign-counts")
        groups = vd.storage.from_numpy(np.array([1, 1, 1], dtype=np.uint32))
        other = vd.storage.from_numpy(np.array([1, 1, 1], dtype=np.uint32))
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64,))
        with contract_oracle(case):
            with self.assertRaisesRegex(TypeError, case.expected_diagnostic):
                mark_launched(other, marks, grid=groups)
            with self.assertRaisesRegex(TypeError, case.expected_diagnostic):
                MarkForeignGroups()(groups, other, marks)

    @covers_case("LANG-DISPATCH-003/counts-type", layers="F")
    @covers_case("LANG-DISPATCH-003/written-counts", layers="F")
    def test_the_counts_are_a_read_only_u32_view_of_three(self) -> None:
        typed = case_by_id("LANG-DISPATCH-003/counts-type")
        written = case_by_id("LANG-DISPATCH-003/written-counts")
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64,))
        signed = vd.storage.from_numpy(np.array([1, 1, 1], dtype=np.int32))
        four = vd.storage.from_numpy(np.array([1, 1, 1, 1], dtype=np.uint32))
        with contract_oracle(typed):
            with self.assertRaisesRegex(TypeError, typed.expected_diagnostic):
                signed_groups(signed, marks, grid=signed)
            with self.assertRaisesRegex(TypeError, typed.expected_diagnostic):
                SignedGroups()(signed, marks)
            with self.assertRaisesRegex(TypeError, typed.expected_diagnostic):
                four_groups(four, marks, grid=four)
        groups = vd.storage.from_numpy(np.array([1, 1, 1], dtype=np.uint32))
        with contract_oracle(written):
            with self.assertRaisesRegex(TypeError, written.expected_diagnostic):
                written_groups(groups, marks, grid=groups)
            with self.assertRaisesRegex(TypeError, written.expected_diagnostic):
                WrittenGroups()(groups, marks)

    @backend_matrix_test(COMPUTE)
    def test_an_eager_list_grid_is_a_host_grid(self, backend: BackendRow) -> None:
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 4,))
        groups = vd.storage.from_numpy(np.array([1, 1, 1], dtype=np.uint32))
        mark_launched(groups, marks, grid=[3, 1, 1])
        np.testing.assert_array_equal(marks.to_numpy(), _marked(3, 64 * 4))

    @backend_matrix_test(COMPUTE)
    def test_counts_past_one_on_a_unit_axis_are_rejected_where_they_are_read(self, backend: BackendRow) -> None:
        if backend.architecture not in (vd.cpu, vd.cuda):
            self.skipTest("a GPU reads its counts in the indirect dispatch, after the host could check them")
        marks = vd.storage.zeros(dtype=vd.u32, shape=(64 * 4,))
        with self.assertRaisesRegex(RuntimeError, "axis y must equal 1"):
            MarkGroups()(vd.storage.from_numpy(np.array([1, 2, 1], dtype=np.uint32)), marks)

    @covers_case("LANG-DISPATCH-003/counts-argument", layers="F")
    def test_the_cooked_node_names_its_counts_argument(self) -> None:
        case = case_by_id("LANG-DISPATCH-003/counts-argument")
        with tempfile.TemporaryDirectory() as directory:
            manifest = cook_program_asset(
                program_asset=f"{Path(__file__)}:mark_groups_asset", output=directory, target="vulkan"
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
        (node,) = document["variants"][0]["program"]["graphs"][0]["nodes"]
        with contract_oracle(case):
            self.assertEqual(node["operation"][case.expected], 0)


expand_backend_matrix_tests(DeviceGridTest)


if __name__ == "__main__":
    unittest.main()
