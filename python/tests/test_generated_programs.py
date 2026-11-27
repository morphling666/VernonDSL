"""The program generator, its reducer and its regression modules, and a fixed set of generated programs on every
backend; `python -m vernon_dsl.testing.generator` runs the long search."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, BackendRow, backend_matrix_test, expand_backend_matrix_tests
from language_contract_inventory import inventory_layer_requirements
from reference_differential import assert_matches_reference
from vernon_dsl.testing import generator, metamorphic

_INVENTORY = Path(__file__).parents[2] / "specs/testing/language_feature_inventory.md"
# Seeds 70, 205, 272 and 275 found the OpenGL narrowing-truncation driver bug.
_MATRIX_SEEDS = (*range(12), 70, 205, 272, 275)


def _features(node: Any) -> Iterator[tuple[str, object]]:
    if isinstance(node, tuple):
        for item in node:
            yield from _features(item)
        return
    if not dataclasses.is_dataclass(node):
        return
    yield type(node).__name__, None
    if isinstance(node, (generator.Binary, generator.Unary, generator.Extremum)):
        yield type(node).__name__, node.op
    if isinstance(node, generator.Cast):
        yield "Cast", (node.operand.type, node.type)
    if isinstance(node, generator.For):
        yield "For", node.count is None
    if isinstance(node, generator.Helper):
        yield "Helper", node.guard is not None
    for field in dataclasses.fields(node):
        yield from _features(getattr(node, field.name))


def _load_regression(source: str, directory: Path) -> Any:
    import regressions

    name = "regressions.generated_round_trip"
    path = directory / "generated_round_trip.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    assert module.__package__ == regressions.__name__
    return module


def _renders_remainder(program: generator.Program) -> bool:
    return " % " in generator.render(program)


@expand_backend_matrix_tests
class GeneratedProgramTests(unittest.TestCase):
    def test_generation_is_deterministic_and_reaches_every_construct(self) -> None:
        known = inventory_layer_requirements(_INVENTORY.read_text(encoding="utf-8")).keys()
        features: set[tuple[str, object]] = set()
        for seed in range(40):
            program = generator.generate(seed)
            self.assertEqual(generator.render(program), generator.render(generator.generate(seed)))
            self.assertLessEqual(generator.contract_ids(program), known)
            features |= set(_features(program))
        self.assertNotEqual(generator.render(generator.generate(0)), generator.render(generator.generate(1)))
        operators = ("+", "-", "*", "//", "%", "&", "|", "^", "<<", ">>", "<", "<=", "==", "!=", ">", ">=", "and", "or")
        expected = {
            *((name, None) for name in ("Var", "Const", "Load", "Select", "Call", "Assign", "Store", "If")),
            *(("Binary", op) for op in operators),
            *(("Unary", op) for op in ("-", "abs", "not")),
            *(("Extremum", op) for op in ("min", "max")),
            ("Cast", ("i32", "f32")),
            ("Cast", ("f32", "i32")),
            ("Cast", ("u32", "i32")),
            ("Cast", ("i32", "u32")),
            ("For", True),
            ("For", False),
            ("Helper", True),
            ("Helper", False),
            ("Break", None),
            ("Continue", None),
            ("Return", None),
        }
        self.assertLessEqual(expected, features)

    def test_reduction_is_one_minimal_and_keeps_programs_defined(self) -> None:
        vd.init(arch=vd.cpu)
        seeds = [seed for seed in range(40) if _renders_remainder(generator.generate(seed))][:3]
        self.assertEqual(len(seeds), 3)
        with tempfile.TemporaryDirectory() as directory:
            for seed in seeds:
                with self.subTest(seed=seed):
                    program = generator.generate(seed)
                    reduced = generator.reduce(program, _renders_remainder)
                    self.assertTrue(_renders_remainder(reduced))
                    self.assertLess(generator.size(reduced), generator.size(program))
                    self.assertFalse(
                        any(
                            _renders_remainder(candidate)
                            for candidate in generator._program_edits(reduced)
                            if generator.size(candidate) < generator.size(reduced)
                            and generator._exits_in_loops(candidate.body)
                        )
                    )
                    self.assertIsNone(generator.check(reduced, Path(directory)))

    def test_regression_source_reproduces_its_program(self) -> None:
        vd.init(arch=vd.cpu)
        seed = next(seed for seed in range(40) if _renders_remainder(generator.generate(seed)))
        program = generator.reduce(generator.generate(seed), _renders_remainder)
        failure = generator.Failure("mismatch", 'i_out[3]: 1 != 2 """ C:\\path\nsecond line')
        with tempfile.TemporaryDirectory() as directory:
            module = _load_regression(generator.regression_source(program, failure, seed), Path(directory))
            self.assertEqual(
                module.__doc__,
                f"Reduced from generated program {seed}, which failed with mismatch: i_out[3]: 1 != 2 ''' C:/path",
            )
            (regression,) = module.REGRESSIONS
            self.assertEqual(regression.contract_ids, generator.contract_ids(program))
            self.assertEqual(regression.grid, generator.GRID)
            self.assertEqual(
                [value.tolist() if hasattr(value, "tolist") else value for value in regression.arguments],
                [value.tolist() if hasattr(value, "tolist") else value for value in program.arguments()],
            )
            assert_matches_reference(regression.kernel, *regression.arguments, grid=regression.grid)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_generated_programs_match_the_reference(self, backend: BackendRow) -> None:
        # Each program runs one rewrite on the CPU, in turn, so every rewrite runs without multiplying the cost.
        names = tuple(metamorphic.DISPATCHABLE)
        self.assertLessEqual(len(names), len(_MATRIX_SEEDS))
        with tempfile.TemporaryDirectory() as directory:
            for index, seed in enumerate(_MATRIX_SEEDS):
                program = generator.generate(seed)
                rewrites = (names[index % len(names)],) if backend.architecture == vd.cpu else ()
                failure = generator.check(program, Path(directory), rewrites)
                self.assertIsNone(failure, f"seed {seed}: {failure}\n{generator.render(program)}")


if __name__ == "__main__":
    unittest.main()
