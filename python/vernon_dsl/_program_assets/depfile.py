"""The sources a cook read, as a Makefile-syntax depfile a build system re-cooks the output from.

They are the declaration's source, the Python modules the cooking process imported outside the interpreter's
installation, among them every module the declaration imports, and the DSL sources the frontend compiled. The
declaration's own module is not among the imported ones because evaluating it leaves no `sys.modules` entry. Data files
a declaration opens are not tracked; a build lists them itself.
"""

from __future__ import annotations

import sys
import sysconfig
from pathlib import Path

from ..frontend.cache import frontend_cache


def write_depfile(path: Path, output: Path, declaration: Path) -> None:
    sources = sorted({declaration.resolve()} | _imported_sources() | frontend_cache.dependency_files())
    lines = [f"{_escape(output)}:"] + [f" \\\n {_escape(source)}" for source in sources]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines) + "\n", encoding="utf-8")


def _imported_sources() -> set[Path]:
    installation = {Path(directory).resolve() for directory in sysconfig.get_paths().values()}
    sources = set()
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not isinstance(file, str) or not file.endswith(".py"):
            continue
        source = Path(file).resolve()
        if source.is_file() and not any(source.is_relative_to(directory) for directory in installation):
            sources.add(source)
    return sources


def _escape(path: Path) -> str:
    return path.resolve().as_posix().replace("$", "$$").replace("#", "\\#").replace(" ", "\\ ")
