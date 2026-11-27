"""Source locations of emitted MLIR. An operation names an alias, `loc(#locN)`, that a table after the module
defines, as MLIR's own printer does. Identities hash the module without its locations, so moving a kernel neither
recompiles it nor changes an asset."""

from __future__ import annotations

import ast
import re

from ..diagnostics import SourceLocation, node_location

# MLIR prints a location as ` loc(...)` after what it locates, nesting at most one level of parentheses
# (`callsite(... at ...)`) since deeper ones are aliased; an alias is defined on a line of its own, which the printer
# places before or after the module.
_LOCATION = re.compile(r' loc\((?:[^()"]|"(?:[^"\\]|\\.)*"|\((?:[^()"]|"(?:[^"\\]|\\.)*")*\))*\)')
_ALIAS = re.compile(r"^#loc\w* = loc\(.*$\n?", re.MULTILINE)


def without_locations(mlir: str) -> str:
    """`mlir` without any location: what an identity of the module may hash."""

    return _LOCATION.sub("", _ALIAS.sub("", mlir))


def mlir_string(text: str) -> str:
    escaped: list[str] = []
    for byte in text.encode("utf-8"):
        if byte in b'"\\':
            escaped.append("\\" + chr(byte))
        elif 0x20 <= byte < 0x7F:
            escaped.append(chr(byte))
        else:
            escaped.append(f"\\{byte:02X}")
    return '"' + "".join(escaped) + '"'


class LocationTable:
    """The aliases of one module's source locations, numbered in order of first use."""

    def __init__(self, filename: str) -> None:
        self._filename = filename
        self._aliases: dict[SourceLocation, str] = {}

    def suffix(self, node: ast.AST) -> str:
        location = node_location(node, self._filename)
        alias = self._aliases.get(location)
        if alias is None:
            alias = self._aliases[location] = f"#loc{len(self._aliases)}"
        return f" loc({alias})"

    def definitions(self) -> str:
        return "".join(
            f"{alias} = loc({mlir_string(location.filename)}:{location.line}:{location.column})\n"
            for location, alias in self._aliases.items()
        )
