"""Source files parsed once per process and shared by every reader of their syntax.

A file is reread and rehashed on each request and reparsed only when its text changed. The tree is shared, so a
reader that rewrites it works on a `clone_tree` copy.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import Lock

from .source_identity import source_text_digest


@dataclass(frozen=True, eq=False)
class ParsedSource:
    path: Path
    text: str
    digest: str
    tree: ast.Module

    @cached_property
    def loaded_names(self) -> frozenset[str]:
        """Every name the file loads anywhere."""
        return frozenset(
            node.id for node in ast.walk(self.tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        )


_lock = Lock()
_parsed: dict[Path, ParsedSource] = {}


def parsed_source(path: Path) -> ParsedSource:
    """The file's current text and tree. Raises OSError when it cannot be read and SyntaxError when it does not
    parse."""
    path = path.resolve()
    text = path.read_text(encoding="utf-8")
    digest = source_text_digest(text)
    with _lock:
        cached = _parsed.get(path)
    if cached is not None and cached.digest == digest:
        return cached
    parsed = ParsedSource(path, text, digest, ast.parse(text, filename=str(path), type_comments=False))
    with _lock:
        _parsed[path] = parsed
    return parsed


def clear_parsed_sources() -> None:
    with _lock:
        _parsed.clear()
