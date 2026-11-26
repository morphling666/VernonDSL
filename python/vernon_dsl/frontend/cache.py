"""Completed frontend requests, from this process and from earlier processes on this machine.

A request names no target, so every target a Program is cooked for, and every later process, reuses one result. The
`frontend` compile cache directory (`_compile_cache`) holds them per build of the native libraries, the package's
Python sources and the interpreter, since a result is pickled frontend state. Either way a hit rehashes the sources
the result was compiled from.
"""

from __future__ import annotations

import hashlib
import pickle
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock

from .. import _compile_cache
from ..source_identity import source_file_digest
from .request import FrontendCompileRequest, FrontendCompileResult

_MAGIC = b"VDSLFRONTEND1\n"


@dataclass(frozen=True)
class _CacheEntry:
    result: FrontendCompileResult
    dependencies: tuple[tuple[Path, str], ...]

    def current(self) -> bool:
        return all(source_file_digest(path) == digest for path, digest in self.dependencies)


class FrontendCache:
    def __init__(self) -> None:
        self._entries: dict[FrontendCompileRequest, _CacheEntry] = {}
        self._lock = RLock()

    def get(self, request: FrontendCompileRequest) -> FrontendCompileResult | None:
        with self._lock:
            entry = self._entries.get(request)
        if entry is None:
            entry = _load(request)
            if entry is None:
                return None
            with self._lock:
                self._entries.setdefault(request, entry)
        if entry.current():
            return entry.result
        with self._lock:
            if self._entries.get(request) is entry:
                self._entries.pop(request)
        return None

    def put(
        self,
        request: FrontendCompileRequest,
        result: FrontendCompileResult,
        dependencies: tuple[tuple[Path, str], ...],
    ) -> None:
        entry = _CacheEntry(result, dependencies)
        with self._lock:
            self._entries[request] = entry
        _store(request, entry)

    def dependency_files(self) -> set[Path]:
        """Every source file a result this process compiled or loaded was compiled from."""
        with self._lock:
            entries = list(self._entries.values())
        return {Path(path) for entry in entries for path, _ in entry.dependencies}

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def _path(request: FrontendCompileRequest) -> Path | None:
    directory = _compile_cache.build_directory("frontend", _compile_cache.python_build())
    if directory is None:
        return None
    key = hashlib.sha256(repr(request).encode()).hexdigest()
    return directory / key[:2] / key


def _load(request: FrontendCompileRequest) -> _CacheEntry | None:
    path = _path(request)
    data = None if path is None else _compile_cache.read_entry(path, _MAGIC)
    if data is None:
        return None
    try:
        stored_request, entry = pickle.loads(zlib.decompress(data))
    except Exception:  # noqa: BLE001 - an unreadable entry is a miss, and the next put replaces it
        return None
    # The key is a digest of the request's repr; equality is what makes the entry this request's.
    if stored_request != request or not isinstance(entry, _CacheEntry):
        return None
    return _CacheEntry(replace(entry.result, request=request), entry.dependencies)


def _store(request: FrontendCompileRequest, entry: _CacheEntry) -> None:
    path = _path(request)
    if path is None:
        return
    # A type assignment's host class takes no part in request equality, and the class of a Program asset module is
    # not importable by another process; `_load` restores it from the caller's request.
    portable = replace(
        request,
        specializations=tuple(replace(assignment, type_value=None) for assignment in request.specializations),
    )
    stored = _CacheEntry(replace(entry.result, request=portable), entry.dependencies)
    data = zlib.compress(pickle.dumps((portable, stored), protocol=pickle.HIGHEST_PROTOCOL), 1)
    _compile_cache.write_entry(path, _MAGIC, [data])


frontend_cache = FrontendCache()
