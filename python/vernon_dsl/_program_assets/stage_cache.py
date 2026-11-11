"""The compiled stages of a process, and of earlier processes on this machine.

Native stage compilation is a pure function of the stage's MLIR, entry, target options and graphics binding layout,
so every Program shares the stages it has in common with the Programs compiled before it: from memory in this
process, else from a directory that holds, per native build, what each stage compiled to. A Module instance's
Program cache only covers its own calls.

`VERNON_DSL_STAGE_CACHE` names the directory, or turns the directory off with `0`, `off`, `false` or `no`.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

from .._versions import COMPILER_CONTRACT_VERSION, PROGRAM_VERSION
from ..bundle import CpuTargetOptions, TargetOptions, canonical_json

_MEMORY_LIMIT = 1024
_MAGIC = b"VDSLSTAGE1\n"
_OFF = frozenset({"0", "off", "false", "no"})
_NATIVE_SUFFIXES = frozenset({".pyd", ".dll", ".so", ".dylib"})

_memory: OrderedDict[str, Any] = OrderedDict()
_lock = threading.Lock()
_pruned: set[Path] = set()


def stage_key(entry: str, target: TargetOptions, mlir: str, graphics_binding_layout: str) -> str:
    identity: dict[str, Any] = {"entry": entry, "target": target.spec, "layout": graphics_binding_layout}
    if isinstance(target, CpuTargetOptions):
        identity["host"] = _host_cpu(target)
    digest = hashlib.sha256(canonical_json(identity).encode())
    digest.update(b"\0")
    digest.update(mlir.encode())
    return digest.hexdigest()


def _host_cpu(target: CpuTargetOptions) -> dict[str, str]:
    """What a CPU stage compiles for that its options leave to the machine: a directory moved to, or shared with,
    another machine must not load objects for this one."""
    from .. import _native

    host: dict[str, str] = {}
    if not target.triple:
        host["triple"] = str(_native._default_host_triple())
    if target.processor == "native":
        host["cpu"] = str(_native._native_cpu())
    return host


def cached_stage(key: str, build: Callable[[], Any]) -> Any:
    """The value `build` made for `key` in this process, else what it makes now."""
    with _lock:
        value = _memory.get(key)
        if value is not None:
            _memory.move_to_end(key)
            return value
    value = build()
    with _lock:
        _memory[key] = value
        while len(_memory) > _MEMORY_LIMIT:
            _memory.popitem(last=False)
    return value


def clear_memory() -> None:
    with _lock:
        _memory.clear()


def compile_or_load(compiler: Any, native_target: Any, key: str, compile_result: Callable[[], Any]) -> Any:
    """The native result of the stage `key`: loaded from the directory when an earlier compile stored it, else
    compiled by `compile_result` and stored."""
    directory = _directory()
    path = None if directory is None else directory / key[:2] / key
    if path is not None:
        stored = _read(path)
        if stored is not None:
            reflection, artifacts = stored
            loaded = compiler.load_compiled_result(native_target, reflection, artifacts)
            if bool(loaded.ok):
                return loaded
    result = compile_result()
    if path is not None and bool(result.ok):
        _write(path, str(result.reflection), [(str(name), bytes(data)) for name, data in result.artifacts])
    return result


def _directory() -> Path | None:
    configured = os.environ.get("VERNON_DSL_STAGE_CACHE")
    if configured is not None and configured.strip().lower() in _OFF:
        return None
    root = Path(configured) if configured else _default_root()
    package, identity = _native_build()
    directory = root / identity
    if directory not in _pruned:
        _pruned.add(directory)
        _prune(root, directory, package)
    return directory


def _default_root() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "vernon_dsl" / "stages"


@functools.lru_cache(maxsize=1)
def _native_build() -> tuple[str, str]:
    """The package directory and an identity of its native libraries, which a rebuild changes."""
    package = Path(__file__).resolve().parent.parent
    files = []
    for path in sorted(package.iterdir()):
        if path.is_file() and _NATIVE_SUFFIXES.intersection(path.suffixes):
            status = path.stat()
            files.append([path.name, status.st_size, status.st_mtime_ns])
    identity = canonical_json(
        {"compiler_contract": COMPILER_CONTRACT_VERSION, "program": PROGRAM_VERSION, "native": files}
    )
    return str(package), hashlib.sha256(identity.encode()).hexdigest()[:32]


def _prune(root: Path, current: Path, package: str) -> None:
    """Records `current` as the build of `package` and removes the directories of its earlier builds."""
    try:
        current.mkdir(parents=True, exist_ok=True)
        (current / "build.json").write_text(json.dumps({"package": package}))
        siblings = [path for path in root.iterdir() if path.is_dir() and path != current]
    except OSError:
        return
    for sibling in siblings:
        try:
            owner = json.loads((sibling / "build.json").read_text()).get("package")
        except (OSError, ValueError, AttributeError):
            continue
        if owner == package:
            shutil.rmtree(sibling, ignore_errors=True)


def _read(path: Path) -> tuple[str, list[tuple[str, bytes]]] | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    try:
        if not data.startswith(_MAGIC):
            return None
        offset = len(_MAGIC)
        header_size = int.from_bytes(data[offset : offset + 8], "little")
        offset += 8
        header = json.loads(data[offset : offset + header_size])
        offset += header_size
        artifacts = []
        for name, size in header["artifacts"]:
            artifacts.append((str(name), data[offset : offset + int(size)]))
            offset += int(size)
        if offset != len(data):
            return None
        return str(header["reflection"]), artifacts
    except (ValueError, KeyError, TypeError):
        return None


def _write(path: Path, reflection: str, artifacts: list[tuple[str, bytes]]) -> None:
    header = json.dumps({"reflection": reflection, "artifacts": [[name, len(data)] for name, data in artifacts]})
    encoded = header.encode()
    # Another process may store the same stage at once; each writes its own file and the last rename wins.
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        # A newer build's process may have pruned this build's directory; recreating it without `build.json` would
        # leave a directory no prune removes.
        path.parent.mkdir(exist_ok=True)
        with temporary.open("wb") as file:
            file.write(_MAGIC)
            file.write(len(encoded).to_bytes(8, "little"))
            file.write(encoded)
            for _, data in artifacts:
                file.write(data)
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass
