from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import vernon_dsl as vd
from sized_specialization_kernels import (
    REAL,
    HeldSpecializations,
    LocalSpecializations,
    N,
    RepeatedSums,
    RowInputs,
    RowOutputs,
    ScaledRowSums,
    packed_lower_sums,
    scaled_row_sums,
)


class SizedSpecializationTests(unittest.TestCase):
    def setUp(self) -> None:
        vd.init(arch=vd.cpu)
        rng = np.random.default_rng(3)
        self.matrices = rng.standard_normal((4, 5, 5))
        self.expected = np.tril(self.matrices).sum(axis=(1, 2))

    def test_integer_expressions_of_specializations_size_private_arrays(self) -> None:
        sums = vd.storage.zeros(dtype=vd.f64, shape=(4,))
        packed_lower_sums(
            vd.storage.from_numpy(self.matrices), sums, grid=(4, 1, 1), specializations={REAL: vd.f64, N: 5}
        )
        np.testing.assert_allclose(sums.to_numpy(), self.expected, rtol=1e-12)

    def test_module_forward_binds_specializations_from_a_dictionary_literal(self) -> None:
        sums = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        RepeatedSums(vd.f32, 5)(vd.storage.from_numpy(self.matrices.astype(np.float32)), sums, np.uint32(4))
        np.testing.assert_allclose(sums.to_numpy(), self.expected, rtol=1e-5)

    def test_params_fields_take_the_specializations_of_the_call(self) -> None:
        rows = np.arange(12, dtype=np.float64).reshape(3, 4)
        scale = np.array((1.0, 2.0, 3.0))
        expected = rows.sum(axis=1) * scale
        sums = vd.storage.zeros(dtype=vd.f64, shape=(3,))
        inputs = RowInputs(rows=vd.storage.from_numpy(rows), scale=vd.storage.from_numpy(scale))
        scaled_row_sums(inputs, RowOutputs(sums=sums), grid=(3, 1, 1), specializations={REAL: vd.f64, N: 4})
        np.testing.assert_array_equal(sums.to_numpy(), expected)
        module_sums = vd.storage.zeros(dtype=vd.f64, shape=(3,))
        ScaledRowSums(vd.f64, 4)(inputs, RowOutputs(sums=module_sums), np.uint32(3))
        np.testing.assert_array_equal(module_sums.to_numpy(), expected)

    def test_cooked_module_reflects_params_leaves_with_the_call_specializations(self) -> None:
        from vernon_dsl.program_assets import cook_program_asset

        source = Path(__file__).with_name("sized_specialization_kernels.py")
        with tempfile.TemporaryDirectory() as directory:
            manifest = cook_program_asset(
                program_asset=f"{source}:scaled_row_sums_asset", output=Path(directory) / "cooked", target="cpu"
            )
            document = json.loads(manifest.read_text(encoding="utf-8"))
        slots = {slot["path"]: slot for slot in document["variants"][0]["program"]["abi"]["boundary_slots"]}
        self.assertEqual(slots["inputs.rows"]["logical_type"], "tensor_view<?x4xf64>")
        self.assertEqual(slots["inputs.scale"]["logical_type"], "tensor_view<?xf64>")
        self.assertEqual(slots["outputs.sums"]["logical_type"], "tensor_view<?xf64>")
        self.assertEqual(slots["outputs.sums"]["access"], "write")

    def test_module_reflects_specializations_it_holds(self) -> None:
        sums = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        HeldSpecializations(vd.f32, 5)(vd.storage.from_numpy(self.matrices.astype(np.float32)), sums, np.uint32(4))
        np.testing.assert_allclose(sums.to_numpy(), self.expected, rtol=1e-5)

    def test_specializations_computed_in_forward_type_no_parameter(self) -> None:
        from vernon_dsl.program_assets import cook_program_asset

        sums = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        LocalSpecializations(vd.f32, 5)(vd.storage.from_numpy(self.matrices.astype(np.float32)), sums, np.uint32(4))
        np.testing.assert_allclose(sums.to_numpy(), self.expected, rtol=1e-5)
        source = Path(__file__).with_name("sized_specialization_kernels.py")
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(TypeError, "cannot infer Module"):
            cook_program_asset(
                program_asset=f"{source}:local_specializations_asset", output=Path(directory) / "cooked", target="cpu"
            )

    def test_module_rejects_storage_whose_shape_conflicts_with_the_specialization(self) -> None:
        sums = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        with self.assertRaisesRegex(TypeError, "conflicting shapes for Module parameter 'matrices'"):
            RepeatedSums(vd.f32, 6)(vd.storage.from_numpy(self.matrices.astype(np.float32)), sums, np.uint32(4))


if __name__ == "__main__":
    unittest.main()
