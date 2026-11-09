from __future__ import annotations

import tempfile
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from language_contract_cases import LanguageContractCase, MlirOracle
from language_contract_traceability import mark_case_observed
from vernon_dsl import CompileError, _native, compile_source
from vernon_dsl.compiler import FrontendCompileRequest
from vernon_dsl.frontend.compiler import Compiler, compile_file
from vernon_dsl.types import SpecializationAssignment

# Compiles a case's source, named by its file name, to MLIR.
CompileCase = Callable[[str, str], str]


def compile_loaded(entry: str | None = None, specializations: tuple[SpecializationAssignment, ...] = ()) -> CompileCase:
    """Compiles from a file, through the loading pass that resolves specializations and expands `vd.static`; the
    whole module when `entry` is None."""

    def compile_case(source: str, filename: str) -> str:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / filename.replace("-", "_")
            path.write_text(source, encoding="utf-8")
            if entry is None:
                return compile_file(path)
            return Compiler().compile_request(FrontendCompileRequest(path, entry, specializations)).mlir

    return compile_case


def assert_verified_ir(test: unittest.TestCase, mlir: str, case: LanguageContractCase | None = None) -> None:
    result = _native.Compiler().verify_program_result(mlir)
    test.assertTrue(result.ok, result.diagnostics)
    if case is not None:
        mark_case_observed(case.id)


def assert_frontend_ir(
    test: unittest.TestCase, case: LanguageContractCase, compile_case: CompileCase = compile_source
) -> None:
    if case.expected is None:
        raise AssertionError(f"{case.id} has no IR oracle")
    if isinstance(case.expected, MlirOracle):
        oracle = case.expected
    else:
        required = (case.expected,) if isinstance(case.expected, str) else case.expected
        if not isinstance(required, tuple) or not all(isinstance(marker, str) for marker in required):
            raise AssertionError(f"{case.id} has an invalid IR oracle")
        oracle = MlirOracle(required=required)
    if any(count < 0 for _, count in oracle.counts):
        raise AssertionError(f"{case.id} has an invalid IR oracle")
    output = compile_case(case.source, f"{case.name}.py")
    assert_verified_ir(test, output)
    with test.subTest(case=case.id):
        for marker in oracle.required:
            test.assertIn(marker, output)
        for marker in oracle.forbidden:
            test.assertNotIn(marker, output)
        for marker, count in oracle.counts:
            test.assertEqual(output.count(marker), count)
    mark_case_observed(case.id)


def assert_frontend_rejects(
    test: unittest.TestCase, case: LanguageContractCase, compile_case: CompileCase = compile_source
) -> None:
    if case.expected_diagnostic is None:
        raise AssertionError(f"{case.id} has no expected diagnostic")
    with test.subTest(case=case.id), test.assertRaisesRegex(CompileError, case.expected_diagnostic):
        compile_case(case.source, f"{case.name}.py")
    mark_case_observed(case.id)


@contextmanager
def contract_oracle(case: LanguageContractCase) -> Iterator[None]:
    yield
    mark_case_observed(case.id)
