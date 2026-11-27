"""Metamorphic testing: rewrites that keep a program's meaning must keep its results on every backend and its
diagnostic on every rejected source ([`plans/compiler_correctness.md`](../../plans/compiler_correctness.md) Phase 3).
The backend matrix runs the composed rewrites in `test_kernel_runtime.py`."""

from __future__ import annotations

import ast
import tempfile
import textwrap
import unittest
from pathlib import Path

import vernon_dsl as vd
from diagnostic_outcomes import compile_diagnostics, compile_written, located
from language_contract_cases import CONTRACT_CASE_GROUPS
from reference_differential import assert_rewrite_keeps_results
from test_kernel_runtime import REFERENCE_CASES
from vernon_dsl.testing import metamorphic

_STORES = """
import vernon_dsl as vd

@vd.kernel
def main(output: vd.TensorView[vd.f32, (vd.dyn,), vd.write], values: vd.TensorView[vd.f32, (vd.dyn,), vd.read]) -> None:
    output[0] = values[0] + values[1]
    output[1] = 2.0
"""

_LOCALS = """
import vernon_dsl as vd

@vd.func
def mix(a: vd.f32, b: vd.f32) -> vd.f32:
    x = a * b
    y = a + b
    return x - y
"""

_SHARED = """
import vernon_dsl as vd

@vd.func(shared=True)
def square(value: vd.f32) -> vd.f32:
    return value * value
"""

_READ = "vd.TensorView[vd.f32, (vd.dyn,), vd.read]"
_MAIN = f"def main(output: vd.TensorView[vd.f32, (vd.dyn,), vd.write], values: {_READ}"

# (rewrite, source, expected source or None when no site qualifies)
_PINNED = (
    (
        "hoist_store_values",
        _STORES,
        f"""
        import vernon_dsl as vd

        @vd.kernel
        {_MAIN}) -> None:
            metamorphic_value_0 = values[0] + values[1]
            output[0] = metamorphic_value_0
            output[1] = 2.0
        """,
    ),
    (
        "swap_independent_assignments",
        _LOCALS,
        """
        import vernon_dsl as vd

        @vd.func
        def mix(a: vd.f32, b: vd.f32) -> vd.f32:
            y = a + b
            x = a * b
            return x - y
        """,
    ),
    (
        "extract_helpers",
        _STORES,
        f"""
        import vernon_dsl as vd

        @vd.func
        def metamorphic_helper_0(values):
            return values[0] + values[1]

        @vd.kernel
        {_MAIN}) -> None:
            output[0] = metamorphic_helper_0(values)
            output[1] = 2.0
        """,
    ),
    (
        "extract_helpers",
        _SHARED,
        """
        import vernon_dsl as vd

        @vd.func(shared=True)
        def metamorphic_helper_0(value):
            return value * value

        @vd.func(shared=True)
        def square(value: vd.f32) -> vd.f32:
            return metamorphic_helper_0(value)
        """,
    ),
    (
        "guard_with_false_return",
        _STORES,
        f"""
        import vernon_dsl as vd

        @vd.kernel
        {_MAIN}) -> None:
            if output.shape[0] < 0:
                return
            output[0] = values[0] + values[1]
            output[1] = 2.0
        """,
    ),
    ("guard_with_false_return", _LOCALS, None),
    (
        "wrap_in_true_branch",
        _STORES,
        f"""
        import vernon_dsl as vd

        @vd.kernel
        {_MAIN}) -> None:
            if True:
                output[0] = values[0] + values[1]
            if True:
                output[1] = 2.0
        """,
    ),
    ("wrap_in_true_branch", _LOCALS, None),
    (
        "wrap_in_single_iteration_loop",
        _STORES,
        f"""
        import vernon_dsl as vd

        @vd.kernel
        {_MAIN}) -> None:
            for metamorphic_once_0 in range(1):
                output[0] = values[0] + values[1]
            for metamorphic_once_1 in range(1):
                output[1] = 2.0
        """,
    ),
    (
        "add_unused_values",
        _STORES,
        f"""
        import vernon_dsl as vd

        @vd.kernel
        {_MAIN}, metamorphic_unused_scalar: vd.f32, metamorphic_unused_view: {_READ}) -> None:
            output[0] = values[0] + values[1]
            output[1] = 2.0
        """,
    ),
    (
        "add_unused_resources",
        _STORES,
        f"""
        import vernon_dsl as vd

        @vd.kernel
        {_MAIN}, metamorphic_unused_texture: vd.Texture['2d', vd.f32], metamorphic_unused_sampler: vd.Sampler) -> None:
            output[0] = values[0] + values[1]
            output[1] = 2.0
        """,
    ),
)


Outcome = tuple[tuple[str, str, str | None], ...]


def _outcome(source: str, path: Path) -> Outcome:
    """Each diagnostic of compiling and validating a source, with the construct it points at; none when accepted."""
    tree = ast.parse(source)
    return tuple(
        (diagnostic.origin, diagnostic.message, located(tree, diagnostic.line, diagnostic.column))
        for diagnostic in compile_diagnostics(source, str(path), compile_written)
    )


def _same_outcome(variant: Outcome, baseline: Outcome) -> bool:
    # A temporary or helper the rewrite introduced may now hold the construct the diagnostic names.
    return len(variant) == len(baseline) and all(
        found[:2] == expected[:2] and (found[2] == expected[2] or str(found[2]).startswith("metamorphic_"))
        for found, expected in zip(variant, baseline, strict=True)
    )


class MetamorphicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        vd.init(arch=vd.cpu)

    def test_rewrites_produce_pinned_sources(self) -> None:
        for name, source, expected in _PINNED:
            with self.subTest(rewrite=name, source=source.split("def ")[1].split("(")[0]):
                rewritten = metamorphic.REWRITES[name](ast.parse(source))
                if expected is None:
                    self.assertIsNone(rewritten)
                    continue
                assert rewritten is not None
                self.assertEqual(
                    ast.unparse(ast.fix_missing_locations(rewritten)), ast.unparse(ast.parse(textwrap.dedent(expected)))
                )

    def test_rewritten_kernels_keep_their_reference_and_cpu_results(self) -> None:
        applied = dict.fromkeys(metamorphic.DISPATCHABLE, 0)
        with tempfile.TemporaryDirectory() as directory:
            for kernel, grid, arguments in REFERENCE_CASES:
                for name, rewrite in metamorphic.DISPATCHABLE.items():
                    with self.subTest(kernel=kernel.__name__, rewrite=name):
                        applied[name] += assert_rewrite_keeps_results(
                            kernel, rewrite, *arguments, grid=grid, directory=Path(directory)
                        )
        self.assertEqual([name for name, count in applied.items() if count == 0], [])

    def test_rewritten_contract_cases_keep_their_outcomes(self) -> None:
        applied = dict.fromkeys(metamorphic.REWRITES, 0)
        cases = [case for group in CONTRACT_CASE_GROUPS.values() for case in group if "def " in case.source]
        with tempfile.TemporaryDirectory() as directory:
            paths = (Path(directory) / f"case_{index}.py" for index in range(10**9))
            for case in cases:
                tree = ast.parse(case.source)
                baseline = _outcome(ast.unparse(tree), next(paths))
                for name, rewrite in metamorphic.REWRITES.items():
                    variant = rewrite(tree)
                    if variant is None:
                        continue
                    applied[name] += 1
                    with self.subTest(case=case.id, rewrite=name):
                        outcome = _outcome(ast.unparse(ast.fix_missing_locations(variant)), next(paths))
                        self.assertTrue(_same_outcome(outcome, baseline), f"{outcome} != {baseline}")
        self.assertEqual([name for name, count in applied.items() if count == 0], [])


if __name__ == "__main__":
    unittest.main()
