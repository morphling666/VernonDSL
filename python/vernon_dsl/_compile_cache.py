"""The directories that hold what earlier processes on this machine compiled.

`VERNON_DSL_COMPILE_CACHE` names their root, or turns every one of them off with `0`, `off`, `false` or `no`. Each
cache keeps one subdirectory per build of what produces its entries, so a rebuilt compiler never reads entries it did
not produce, and the first process of a new build of a package removes that cache's directories of the package's
earlier builds.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import sys
import threading
from collections.abc import Iterable
from pathlib import Path

from ._versions import COMPILER_CONTRACT_VERSION, PROGRAM_VERSION

_OFF = frozenset({"0", "off", "false", "no"})
_NATIVE_SUFFIXES = frozenset({".pyd", ".dll", ".so", ".dylib"})
_PACKAGE = Path(__file__).resolve().parent

_pruned: set[Path] = set()
_lock = threading.Lock()


def build_directory(cache: str, identity: str) -> Path | None:
    """The directory of `cache` for the build `identity`, or None when the caches are off."""
    configured = os.environ.get("VERNON_DSL_COMPILE_CACHE")
    if configured is not None and configured.strip().lower() in _OFF:
        return None
    parent = (Path(configured) if configured else _default_root()) / cache
    directory = parent / identity
    with _lock:
        if directory in _pruned:
            return directory
        _pruned.add(directory)
    _prune(parent, directory)
    return directory


@functools.lru_cache(maxsize=1)
def native_build() -> str:
    """An identity of the package's native libraries, which a rebuild changes."""
    files = []
    for path in sorted(_PACKAGE.iterdir()):
        if path.is_file() and _NATIVE_SUFFIXES.intersection(path.suffixes):
            status = path.stat()
            files.append([path.name, status.st_size, status.st_mtime_ns])
    return _identity({"compiler_contract": COMPILER_CONTRACT_VERSION, "program": PROGRAM_VERSION, "native": files})


@functools.lru_cache(maxsize=1)
def python_build() -> str:
    """An identity of the native libraries, the package's Python sources and the interpreter, which a change to any of
    them changes."""
    sources = []
    for path in sorted(_PACKAGE.rglob("*.py")):
        status = path.stat()
        sources.append([path.relative_to(_PACKAGE).as_posix(), status.st_size, status.st_mtime_ns])
    return _identity({"native": native_build(), "python": sys.version, "sources": sources})


def _identity(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:32]


def _default_root() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "vernon_dsl"


def _prune(parent: Path, current: Path) -> None:
    """Records `current` as a build of this package and removes the directories of its earlier builds."""
    try:
        current.mkdir(parents=True, exist_ok=True)
        (current / "build.json").write_text(json.dumps({"package": str(_PACKAGE)}))
        siblings = [path for path in parent.iterdir() if path.is_dir() and path != current]
    except OSError:
        return
    for sibling in siblings:
        try:
            owner = json.loads((sibling / "build.json").read_text()).get("package")
        except (OSError, ValueError, AttributeError):
            continue
        if owner == str(_PACKAGE):
            shutil.rmtree(sibling, ignore_errors=True)


def read_entry(path: Path, magic: bytes) -> bytes | None:
    """The payload of the entry at `path`, or None when there is none or it is not an entry of this format."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return data[len(magic) :] if data.startswith(magic) else None


def write_entry(path: Path, magic: bytes, chunks: Iterable[bytes]) -> None:
    # Another process may store the same entry at once; each writes its own file and the last rename wins.
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        # A newer build's process may have pruned this build's directory; recreating it without `build.json` would
        # leave a directory no prune removes.
        path.parent.mkdir(exist_ok=True)
        with temporary.open("wb") as file:
            file.write(magic)
            for chunk in chunks:
                file.write(chunk)
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass
