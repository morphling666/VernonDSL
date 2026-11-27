"""What compiling a source yields: nothing, or its diagnostics, each located in the source by file, line and column,
whether the frontend or native validation reported it."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from vernon_dsl import CompileError, _native, compile_source
from vernon_dsl.frontend.compiler import compile_file

_NATIVE = re.compile(r"^(?P<file>.+):(?P<line>\d+):(?P<column>\d+): error: (?P<message>.*)$")


@dataclass(frozen=True)
class Diagnostic:
    origin: str
    message: str
    filename: str
    line: int
    column: int


def compile_written(source: str, filename: str) -> str:
    """Compiles `source` from the file `filename`, through the loading pass."""

    Path(filename).write_text(source, encoding="utf-8")
    return compile_file(filename)


def compile_diagnostics(
    source: str, filename: str, compile_case: Callable[[str, str], str] = compile_source
) -> tuple[Diagnostic, ...]:
    """The diagnostics of compiling `source` as `filename` and validating it; none when it is accepted. A native
    diagnostic without a source position fails, since every operation the frontend emits has one."""

    try:
        mlir = compile_case(source, filename)
    except CompileError as error:
        location = error.location
        return (Diagnostic("frontend", error.message, location.filename, location.line, location.column),)
    result = _native.Compiler().analyze_program_result(mlir)
    return () if result.ok else native_diagnostics(result.diagnostics)


def native_diagnostics(text: str) -> tuple[Diagnostic, ...]:
    """The distinct diagnostics native validation reported in `text`, in source order."""

    diagnostics: set[Diagnostic] = set()
    for line in filter(None, text.splitlines()):
        match = _NATIVE.match(line)
        if match is None:
            raise AssertionError(f"native diagnostic has no source position: {line}")
        diagnostics.add(
            Diagnostic("native", match["message"].strip(), match["file"], int(match["line"]), int(match["column"]))
        )
    return tuple(sorted(diagnostics, key=lambda diagnostic: (diagnostic.line, diagnostic.column, diagnostic.message)))


def located(tree: ast.Module, line: int, column: int) -> str | None:
    """The source text of the widest expression starting at a diagnostic's location, or the statement kind there."""
    best: tuple[int, str] | None = None
    for node in ast.walk(tree):
        if getattr(node, "lineno", None) != line or getattr(node, "col_offset", None) != column - 1:
            continue
        if isinstance(node, ast.expr):
            text = ast.unparse(node)
            if best is None or len(text) > best[0]:
                best = (len(text), text)
        elif best is None:
            best = (-1, type(node).__name__)
    return best[1] if best else None


__all__ = ["Diagnostic", "compile_diagnostics", "compile_written", "located", "native_diagnostics"]
