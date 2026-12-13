"""The declaration marker every Vernon decorator attaches: `__vernon_dsl__ = (kind, options)`.

`kind` names what the object declares (`struct`, `params`, `compute`, `vertex`, `fragment`, `func`, ...);
`options` holds the decorator's keyword options. Read and write the marker only through this module.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeVar

_T = TypeVar("_T")
_ATTRIBUTE = "__vernon_dsl__"
_SOURCE_ATTRIBUTE = "__vernon_source__"
_NO_OPTIONS: Mapping[str, Any] = MappingProxyType({})


def mark(value: _T, kind: str, **options: Any) -> _T:
    setattr(value, _ATTRIBUTE, (kind, options))
    return value


def dsl_kind(value: Any) -> str | None:
    marker = getattr(value, _ATTRIBUTE, None)
    return marker[0] if marker is not None else None


def dsl_options(value: Any) -> Mapping[str, Any]:
    marker = getattr(value, _ATTRIBUTE, None)
    return marker[1] if marker is not None else _NO_OPTIONS


def is_struct_class(value: Any) -> bool:
    return isinstance(value, type) and dsl_kind(value) == "struct"


def is_params(value: Any) -> bool:
    return isinstance(value, type) and dsl_kind(value) == "params"


def is_declared_type(value: Any) -> bool:
    return isinstance(value, type) and dsl_kind(value) in {"struct", "params", "host", "enum", "handle"}


def record_declaration_source(cls: type[Any]) -> None:
    """Records the file that defines `cls`; must run while the class body's module is still in `sys.modules`.

    Program Asset sources are executed under a temporary module entry, so asking `inspect` later can fail.
    """

    try:
        source = inspect.getsourcefile(cls)
    except TypeError:
        source = None
    setattr(cls, _SOURCE_ATTRIBUTE, Path(source).resolve() if source is not None else None)


def declaration_source(cls: type[Any]) -> Path | None:
    return getattr(cls, _SOURCE_ATTRIBUTE, None)


__all__ = [
    "declaration_source",
    "dsl_kind",
    "dsl_options",
    "is_declared_type",
    "is_params",
    "is_struct_class",
    "mark",
    "record_declaration_source",
]
