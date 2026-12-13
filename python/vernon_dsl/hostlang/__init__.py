"""The Host language: typed CPU code over C externs, with stateful classes and a reflection table. It runs as the
Python it is written in during development and is compiled ahead of time for packaged builds."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .check import CheckReport, LintWarning, check_host
from .externs import ExternRegistry, HostBindingError, default_registry
from .model import HostEffect, HostProgram, HostStatus
from .values import HostError, HostExecutionError

if TYPE_CHECKING:
    from .module import HostModule


def load_host_program(source_path: Any, entry: str, *, specializations: Any = None) -> HostProgram:
    from .frontend import load_host_program as load

    return load(source_path, entry, specializations=specializations)


def load_host_module(source_path: Any, *, specializations: Any = None) -> HostProgram:
    from .frontend import load_host_module as load

    return load(source_path, specializations=specializations)


def library_identity(source_path: Any, name: str, version: int) -> str:
    """The `<name>-v<version>:<hash>` schema identity of the `vd.library` module `source_path`."""

    from .library import library_identity as identity

    return identity(source_path, name, version)


def address_of(instance: Any) -> int:
    """The address of a Host class instance's state, as C callers and the reflection table's methods take it."""

    from .native import address_of as address

    return address(instance)


def __getattr__(name: str) -> Any:
    if name == "HostModule":
        from . import module

        return module.HostModule
    raise AttributeError(name)


__all__ = [
    "CheckReport",
    "ExternRegistry",
    "HostBindingError",
    "HostEffect",
    "HostError",
    "HostExecutionError",
    "HostModule",
    "HostProgram",
    "HostStatus",
    "LintWarning",
    "address_of",
    "check_host",
    "default_registry",
    "library_identity",
    "load_host_module",
    "load_host_program",
]
