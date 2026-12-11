"""The frontend fuzzer and the sources it found; `python -m vernon_dsl.testing.frontend_fuzz` runs the long search."""

from __future__ import annotations

import ast
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from language_contract_cases import LANGUAGE_CONTRACT_REGISTRY
from vernon_dsl import CompileError, compile_source
from vernon_dsl.diagnostics import SourceLocation
from vernon_dsl.hostlang.aot import compile_host
from vernon_dsl.testing import frontend_fuzz, generator

_HOST_PROGRAMS = Path(__file__).parent / "host_programs"
_HOST = "import vernon_dsl as vd\nfrom vernon_dsl import f32, i32\n\n\n@vd.host\n"

# Each minimized source a fuzzer finding reduced to, and the diagnostic it now gets; None when it now compiles.
_FOUND: dict[str, tuple[str, str | None]] = {
    "undecorated function": ("def main(output: 0) -> None:\n    pass\n", "DSL functions require @func"),
    "expression class decorator": ("@2(c_type='Entity')\nclass Entity:\n    pass\n", "DSL classes must use @struct"),
    "host identity comparison": (
        _HOST + "def same(value: i32) -> bool:\n    return value is not 0\n",
        "identity comparison is only supported with None",
    ),
    "host nested function": (
        _HOST + "def outer(value: i32) -> i32:\n    def inner():\n        pass\n    return value\n",
        "nested function definitions are not supported",
    ),
    "host statements after return": (
        _HOST + "def first(value: i32) -> i32:\n    if value > 0:\n        return 1\n        value + 1\n"
        "    return value\n    value = 3\n    def inner():\n        pass\n",
        None,
    ),
    "host true division into an integer": (
        _HOST + "def halve(value: i32) -> i32:\n    value /= 2\n    return value\n",
        "'/=' makes a float",
    ),
    "host float literal out of range": (
        _HOST + "def huge(value: f32) -> f32:\n    return value * 1e300\n",
        "literal 1e\\+300 does not fit in f32",
    ),
}


def _sources() -> list[str]:
    sources = [case.source for case in LANGUAGE_CONTRACT_REGISTRY.cases]
    sources += [file.read_text(encoding="utf-8") for file in sorted(_HOST_PROGRAMS.rglob("*.py"))]
    return sources + [generator.render(generator.generate(seed)) for seed in range(20)]


def _contains_remainder(source: str) -> bool:
    return any(isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod) for node in ast.walk(ast.parse(source)))


class FrontendFuzzTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sources = _sources()

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "fuzz.py"

    def test_found_sources_get_their_diagnostics(self) -> None:
        for name, (source, diagnostic) in _FOUND.items():
            with self.subTest(name):
                self.assertIsNone(frontend_fuzz.finding(source, self.path))
                self.path.write_text(source, encoding="utf-8")
                try:
                    compile_host(self.path) if "@vd.host" in source else compile_source(source, str(self.path))
                except CompileError as error:
                    self.assertIsNotNone(diagnostic, error.message)
                    self.assertRegex(error.message, diagnostic)
                else:
                    self.assertIsNone(diagnostic)

    def test_mutation_is_deterministic_and_yields_python(self) -> None:
        mutated = [frontend_fuzz.mutate(self.sources, seed) for seed in range(40)]
        self.assertEqual(mutated[:10], [frontend_fuzz.mutate(self.sources, seed) for seed in range(10)])
        self.assertGreater(len(set(mutated)), 35)
        self.assertFalse(set(mutated) & set(self.sources))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            for source in mutated:
                compile(source, "<fuzz>", "exec")

    def test_reduction_is_one_minimal(self) -> None:
        source = next(text for text in self.sources if _contains_remainder(text) and len(text) > 400)
        reduced = frontend_fuzz.reduce_source(source, _contains_remainder)
        self.assertTrue(_contains_remainder(reduced))
        self.assertLess(len(reduced), len(source) // 2)
        for candidate in frontend_fuzz._reductions(ast.parse(reduced)):
            text = frontend_fuzz._accepted(candidate)
            if text is not None and len(text) < len(reduced):
                self.assertFalse(_contains_remainder(text), text)

    def test_mutated_sources_yield_programs_or_located_diagnostics(self) -> None:
        for seed in range(200):
            source = frontend_fuzz.mutate(self.sources, seed)
            found = frontend_fuzz.finding(source, self.path)
            self.assertIsNone(found, f"seed {seed}: {found and found.detail}\n{source}")

    def test_only_located_diagnostics_pass_the_oracle(self) -> None:
        source = "@vd.kernel(workgroup_size=(1, 1, 1))\ndef main() -> None:\n    pass\n"

        def raising(error: Exception):
            def compile_case(*_: object) -> str:
                raise error

            return compile_case

        located = CompileError("bad", SourceLocation(str(self.path), 2, 1))
        cases = {
            "KeyError in frontend_fuzz.py:finding": KeyError("missing"),
            "CompileError location": CompileError("bad", SourceLocation("elsewhere.py", 2, 1)),
            None: located,
        }
        for signature, error in cases.items():
            with self.subTest(signature), mock.patch("vernon_dsl.compile_source", raising(error)):
                found = frontend_fuzz.finding(source, self.path)
                self.assertEqual(found and found.signature, signature)
        unparsable = "module {\n  func.func @main() {\n    return %x\n  }\n}\n"
        with mock.patch("vernon_dsl.compile_source", lambda *_: unparsable):
            found = frontend_fuzz.finding(source, self.path)
        self.assertEqual(found and found.signature, "native diagnostic outside the source")


if __name__ == "__main__":
    unittest.main()
