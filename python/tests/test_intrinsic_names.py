from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import vernon_dsl as vd
from vernon_dsl.frontend.compiler import compile_file


@vd.func
def clamp(value: vd.f32, low: vd.f32, high: vd.f32) -> vd.f32:
    return value + low + high


@vd.kernel(workgroup_size=(1, 1, 1))
def shadowed(out: vd.TensorView[vd.f32, (vd.dyn,), vd.write]) -> None:
    out[0] = clamp(5.0, 1.0, 2.0)


def _compile_error(source: str, entry: str) -> str:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "intrinsic_names.py"
        path.write_text("import vernon_dsl as vd\n\n" + source, encoding="utf-8")
        with unittest.TestCase().assertRaises(vd.CompileError) as raised:
            compile_file(path, entry=entry)
    return str(raised.exception)


class IntrinsicNameTests(unittest.TestCase):
    def test_a_module_function_shadows_the_intrinsic_of_its_name(self) -> None:
        vd.init(arch=vd.cpu)
        out = vd.storage.zeros(dtype=vd.f32, shape=(1,))
        shadowed(out, grid=(1, 1, 1))
        np.testing.assert_array_equal(out.to_numpy(), [8.0])

    def test_the_qualified_spelling_of_a_shadowed_intrinsic_is_an_error(self) -> None:
        message = _compile_error(
            "@vd.func\ndef dot(a: vd.f32, b: vd.f32) -> vd.f32:\n    return a - b\n\n\n"
            "@vd.kernel(workgroup_size=(1, 1, 1))\n"
            "def k(out: vd.TensorView[vd.f32, (vd.dyn,), vd.write]) -> None:\n"
            "    out[0] = dot(1.0, 2.0) + vd.dot(vd.Vector([1.0, 2.0]), vd.Vector([3.0, 4.0]))\n",
            "k",
        )
        self.assertIn("this module's function 'dot' shadows 'vd.dot'", message)

    def test_device_code_allocates_no_storage(self) -> None:
        kernel = (
            "@vd.kernel(workgroup_size=(1, 1, 1))\n"
            "def k(out: vd.TensorView[vd.f32, (vd.dyn,), vd.write]) -> None:\n"
            "    lanes = vd.storage.zeros(dtype=vd.f32, shape=(4,))\n"
            "    out[0] = 0.0\n"
        )
        self.assertIn("vd.storage.zeros allocates storage, which only host code does", _compile_error(kernel, "k"))


if __name__ == "__main__":
    unittest.main()
