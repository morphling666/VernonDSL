"""Fast static checking and linting for HostLang programs without LLVM codegen."""

from __future__ import annotations

import ast
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .aot import HostSources, load_programs
from .model import HostProgram
from .reflect import describe

_PURE_STR_METHODS = frozenset({"startswith", "endswith", "find", "strip", "lower", "upper", "replace", "split"})


@dataclass(frozen=True)
class LintWarning:
    path: Path
    line: int
    column: int
    code: str
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}:{self.column}: warning[{self.code}]: {self.message}"


@dataclass(frozen=True)
class CheckReport:
    programs: tuple[HostProgram, ...]
    warnings: tuple[LintWarning, ...]
    elapsed_ms: float


def _is_vd_replace(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr == "replace":
        if isinstance(func.value, ast.Name) and func.value.id in {"vd", "vernon_dsl"}:
            return True
    if isinstance(func, ast.Name) and func.id == "replace":
        return True
    return False


def _statement_terminates(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
        return True
    if isinstance(stmt, ast.If) and stmt.orelse:
        return _block_terminates(stmt.body) and _block_terminates(stmt.orelse)
    return False


def _block_terminates(stmts: list[ast.stmt]) -> bool:
    return any(_statement_terminates(stmt) for stmt in stmts)


def _lint_statements(
    stmts: list[ast.stmt],
    program: HostProgram,
    info,
    source_path: Path,
    warnings: list[LintWarning],
    seen: set[tuple[Path, int, int, str]],
) -> None:
    def emit(node: ast.AST, code: str, message: str) -> None:
        line = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0) + 1
        key = (source_path, line, col, code)
        if key not in seen:
            seen.add(key)
            warnings.append(LintWarning(source_path, line, col, code, message))

    terminated = False
    for stmt in stmts:
        if terminated:
            emit(stmt, "unreachable-code", "unreachable statement after unconditional exit")
            break
        if isinstance(stmt, ast.Expr):
            expr = stmt.value
            # Ignore docstrings (bare string literal as first statement).
            if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                pass
            elif isinstance(expr, ast.Call):
                if _is_vd_replace(expr):
                    emit(
                        expr,
                        "unused-replace",
                        "result of vd.replace(...) is discarded; @vd.struct values are immutable",
                    )
                elif (
                    isinstance(expr.func, ast.Attribute)
                    and expr.func.attr in _PURE_STR_METHODS
                    and id(expr.func.value) in info.expressions
                    and info.expression_type(expr.func.value).kind == "str"
                ):
                    emit(
                        expr,
                        "unused-pure-expr",
                        f"result of str.{expr.func.attr}(...) is discarded; str is immutable",
                    )
                elif isinstance(expr.func, ast.Name) and expr.func.id in program.structs:
                    emit(
                        expr,
                        "unused-pure-expr",
                        f"constructed @vd.struct '{expr.func.id}' is discarded",
                    )
            elif isinstance(
                expr,
                (
                    ast.BinOp,
                    ast.UnaryOp,
                    ast.BoolOp,
                    ast.Compare,
                    ast.IfExp,
                    ast.Subscript,
                    ast.Tuple,
                    ast.List,
                    ast.Dict,
                    ast.ListComp,
                    ast.JoinedStr,
                ),
            ):
                emit(expr, "unused-pure-expr", "expression result has no effect and is discarded")
        elif isinstance(stmt, ast.If):
            _lint_statements(stmt.body, program, info, source_path, warnings, seen)
            _lint_statements(stmt.orelse, program, info, source_path, warnings, seen)
        elif isinstance(stmt, (ast.While, ast.For)):
            _lint_statements(stmt.body, program, info, source_path, warnings, seen)
            _lint_statements(stmt.orelse, program, info, source_path, warnings, seen)
        elif isinstance(stmt, ast.With):
            _lint_statements(stmt.body, program, info, source_path, warnings, seen)
        elif isinstance(stmt, ast.Try):
            _lint_statements(stmt.body, program, info, source_path, warnings, seen)
            for handler in stmt.handlers:
                _lint_statements(handler.body, program, info, source_path, warnings, seen)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                _lint_statements(case.body, program, info, source_path, warnings, seen)

        if _statement_terminates(stmt):
            terminated = True


def _lint_program(program: HostProgram, warnings: list[LintWarning], seen: set[tuple[Path, int, int, str]]) -> None:
    for info in program.functions.values():
        source_path = Path(getattr(info.source, "_vernon_source_path", program.source_path))
        _lint_statements(info.source.body, program, info, source_path, warnings, seen)


def check_host(sources: HostSources, entries: Iterable[str] | None = None) -> CheckReport:
    """Runs type, ownership, effect, ABI/reflection, and lint checks without invoking LLVM."""

    started = time.perf_counter()
    programs = load_programs(sources, entries)
    # Validate reflection & ABI layouts for every type/function without generating LLVM IR.
    describe(programs, prefix="vernon_host_")
    warnings: list[LintWarning] = []
    seen: set[tuple[Path, int, int, str]] = set()
    for program in programs:
        _lint_program(program, warnings, seen)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return CheckReport(programs=tuple(programs), warnings=tuple(warnings), elapsed_ms=elapsed_ms)


__all__ = ["CheckReport", "LintWarning", "check_host"]
