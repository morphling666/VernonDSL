"""Runs every minimized compiler-bug reproducer in `regressions/` on every backend; a rejected one must name the
construct it rejects."""

from __future__ import annotations

import ast
import importlib
import pkgutil
import re
import unittest
from pathlib import Path

import numpy as np
import regressions
import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, BackendRow, backend_matrix_test, expand_backend_matrix_tests
from compiler_test_support import compile_kernel_artifact
from diagnostic_outcomes import located, native_diagnostics
from language_contract_inventory import inventory_layer_requirements
from reference_differential import assert_matches_reference
from regressions.narrowing_truncations import truncated_products_and_quotients

_INVENTORY = Path(__file__).parents[2] / "specs/testing/language_feature_inventory.md"

_REGRESSIONS = tuple(
    regression
    for module in pkgutil.iter_modules(regressions.__path__)
    for regression in importlib.import_module(f"regressions.{module.name}").REGRESSIONS
)


@expand_backend_matrix_tests
class RegressionTests(unittest.TestCase):
    def test_regressions_name_contract_ids(self) -> None:
        known = inventory_layer_requirements(_INVENTORY.read_text(encoding="utf-8")).keys()
        for regression in _REGRESSIONS:
            with self.subTest(kernel=regression.kernel.__name__):
                self.assertTrue(regression.contract_ids)
                self.assertLessEqual(regression.contract_ids, known)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_regressions_stay_fixed(self, backend: BackendRow) -> None:
        for regression in _REGRESSIONS:
            with self.subTest(kernel=regression.kernel.__name__):
                if regression.rejection is None:
                    assert_matches_reference(regression.kernel, *regression.arguments, grid=regression.grid)
                    continue
                storages = [
                    vd.storage.from_numpy(value) if isinstance(value, np.ndarray) else value
                    for value in regression.arguments
                ]
                with self.assertRaisesRegex(Exception, regression.rejection) as raised:
                    regression.kernel(*storages, grid=regression.grid)
                (diagnostic,) = native_diagnostics(str(raised.exception))
                source = Path(diagnostic.filename)
                self.assertEqual(source.resolve().parent, Path(regressions.__path__[0]).resolve())
                tree = ast.parse(source.read_text(encoding="utf-8"))
                self.assertEqual(located(tree, diagnostic.line, diagnostic.column), regression.rejected_at)

    def test_gl_spells_no_truncation_the_driver_drops(self) -> None:
        for target in ("opengl", "opengles"):
            with self.subTest(target=target):
                artifact, _ = compile_kernel_artifact(truncated_products_and_quotients, target)
                glsl = artifact.decode("utf-8")
                self.assertIn("4294901760u", glsl)
                self.assertIsNone(re.search(r"& (255|65534|65535)u|% (256|65536)u|<< 16u\) >> 16u", glsl))


if __name__ == "__main__":
    unittest.main()
