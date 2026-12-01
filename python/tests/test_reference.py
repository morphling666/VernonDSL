"""The reference interpreter's own oracle: hand-computed contract results, and undefined behavior raising instead of
producing a value. Backends are compared against the reference in `reference_differential.py`."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Annotated

import numpy as np
import vernon_dsl as vd
from language_contract_cases import LANGUAGE_CONTRACT_ACCEPTANCES
from vernon_dsl.testing import ARITHMETIC, EXACT, ReferenceViolation, first_mismatch, run_kernel


@vd.kernel
def integer_semantics(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    values: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
) -> None:
    output[0] = values[0] // values[1]
    output[1] = values[0] % values[1]
    output[2] = values[2] << values[3]
    output[3] = values[2] >> values[3]
    output[4] = values[2] >> values[4]
    output[5] = vd.i32(1) << values[-1]


@vd.kernel
def float_semantics(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
) -> None:
    output[0] = vd.round(values[0])
    output[1] = vd.round(values[0] + 1.0)
    output[2] = vd.sign(values[1])
    output[3] = vd.min(values[2], 1.0)
    output[4] = vd.max(1.0, values[2])
    output[5] = values[3] // 2.0


@vd.func
def first_multiple(limit: vd.i32, factor: vd.i32) -> vd.i32:
    for index in range(1, limit):
        if index % factor == 0:
            return index
    return -1


@vd.kernel
def control_flow(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    controls: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
) -> None:
    total = 0
    index = 0
    while index < controls[0]:
        index += 1
        if index == 2:
            continue
        if index == 5:
            break
        total += index
    output[0] = total
    output[1] = first_multiple(controls[0], 4)
    output[2] = first_multiple(3, 4)
    count = 0
    for step in vd.static(range(3)):
        count += step * 10
    output[3] = count


@vd.kernel(workgroup_size=(4, 1, 1))
def reverse_lanes(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
) -> None:
    shared = vd.workgroup_storage(vd.i32, shape=(4,))
    lane = vd.i32(lane_id[0])
    shared[lane] = lane * 10
    vd.workgroup_barrier()
    output[lane] = shared[3 - lane]


@vd.kernel(workgroup_size=(4, 1, 1))
def reverse_lanes_without_barrier(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
) -> None:
    shared = vd.workgroup_storage(vd.i32, shape=(4,))
    lane = vd.i32(lane_id[0])
    shared[lane] = lane * 10
    output[lane] = shared[3 - lane]


@vd.kernel(workgroup_size=(2, 1, 1))
def every_lane_stores_first(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    output[0] = vd.i32(gid[0])


@vd.kernel(workgroup_size=(2, 1, 1))
def each_lane_stores_own(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    output[gid[0]] = vd.i32(gid[0])


@vd.kernel
def divide_and_step(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    controls: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
) -> None:
    total = controls[0] // controls[1]
    for index in range(0, 4, controls[2]):
        total += index
    output[0] = total


def _load_asset(reference: str):
    relative, name = reference.split(":")
    path = Path(__file__).resolve().parents[2] / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Struct declarations resolve their annotations through the module registered under its name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, name)


class ReferenceSemanticsTests(unittest.TestCase):
    def test_integer_division_floors_and_shifts_saturate(self) -> None:
        output = run_kernel(
            integer_semantics, np.zeros(6, np.int32), np.array((-7, 2, -8, 32, -1, 31), np.int32), grid=(1, 1, 1)
        )["output"]
        np.testing.assert_array_equal(output, (-4, 1, 0, -1, -1, np.iinfo(np.int32).min))

    def test_float_rounding_sign_and_nan_selection(self) -> None:
        output = run_kernel(
            float_semantics, np.zeros(6, np.float32), np.array((2.5, -0.0, np.nan, -7.5), np.float32), grid=(1, 1, 1)
        )["output"]
        # min and max select `a if a < b else b`, so a NaN operand on the left loses and on the right wins.
        np.testing.assert_array_equal(output, (2.0, 4.0, 0.0, 1.0, np.nan, -4.0))
        self.assertFalse(np.signbit(output[2]))

    def test_loops_helpers_and_static_unrolling(self) -> None:
        output = run_kernel(control_flow, np.zeros(4, np.int32), np.array((10,), np.int32), grid=(1, 1, 1))["output"]
        np.testing.assert_array_equal(output, (8, 4, -1, 30))

    def test_a_workgroup_barrier_orders_shared_memory(self) -> None:
        output = run_kernel(reverse_lanes, np.zeros(4, np.int32))["output"]
        np.testing.assert_array_equal(output, (30, 20, 10, 0))
        with self.assertRaisesRegex(ReferenceViolation, r"shared\[3\] is read before any invocation writes it"):
            run_kernel(reverse_lanes_without_barrier, np.zeros(4, np.int32))

    def test_undefined_behavior_raises(self) -> None:
        np.testing.assert_array_equal(run_kernel(each_lane_stores_own, np.zeros(2, np.int32))["output"], (0, 1))
        violations = (
            ("written while another invocation", every_lane_stores_first, np.zeros(1, np.int32), (1, 1, 1)),
            (r"outside the extent \(1,\)", each_lane_stores_own, np.zeros(1, np.int32), (1, 1, 1)),
        )
        for pattern, kernel, output, grid in violations:
            with self.subTest(kernel=kernel.__name__), self.assertRaisesRegex(ReferenceViolation, pattern):
                run_kernel(kernel, output, grid=grid)
        np.testing.assert_array_equal(
            run_kernel(divide_and_step, np.zeros(1, np.int32), np.array((7, 2, 3), np.int32))["output"], (6,)
        )
        for controls, pattern in (((7, 0, 1), "division by zero"), ((7, 2, 0), "step")):
            with self.subTest(controls=controls), self.assertRaisesRegex(ReferenceViolation, pattern):
                run_kernel(divide_and_step, np.zeros(1, np.int32), np.array(controls, np.int32))

    def test_reproduces_every_hand_computed_float_buffer_acceptance(self) -> None:
        # The acceptance oracles are computed by hand, independently of the frontend the reference shares.
        acceptances = [item for item in LANGUAGE_CONTRACT_ACCEPTANCES if item.oracle.kind.value == "float_buffer"]
        self.assertGreaterEqual(len(acceptances), 3)
        for acceptance in acceptances:
            with self.subTest(acceptance=acceptance.id):
                oracle = acceptance.oracle
                kernel = _load_asset(acceptance.asset_reference).program
                result = run_kernel(kernel, np.zeros(len(oracle.expected), np.float32), grid=oracle.grid)
                np.testing.assert_array_equal(result[oracle.parameter], np.array(oracle.expected, np.float32))

    def test_first_mismatch_names_the_element_beyond_tolerance(self) -> None:
        reference = np.array((1.0, np.nan, 0.0), np.float32)
        near = np.array((np.nextafter(np.float32(1.0), np.float32(2.0)), np.nan, -0.0), np.float32)
        self.assertIsNone(first_mismatch(near, reference, ARITHMETIC))
        self.assertEqual(
            first_mismatch(near, reference, EXACT),
            "element (0,) is 1.0000001 but the reference computes 1.0",
        )
        self.assertIn("(2,)", first_mismatch(np.array((1.0, np.nan, 1e-3), np.float32), reference, ARITHMETIC))


if __name__ == "__main__":
    unittest.main()
