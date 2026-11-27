"""The compiled stages of a process, and of earlier processes on this machine.

Native stage compilation is a pure function of the stage's MLIR, entry, target options and graphics binding layout,
so every Program shares the stages it has in common with the Programs compiled before it: from memory in this
process, else from the `stages` compile cache directory (`_compile_cache`), which holds, per native build, what each
stage compiled to. A Module instance's Program cache only covers its own calls. The stages none of those hold are
compiled in one native batch, `VERNON_DSL_COMPILE_JOBS` at once (default: one per hardware thread).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from .. import _compile_cache
from ..bundle import CpuTargetOptions, ProgramCompileError, TargetOptions, canonical_json
from ..frontend.locations import without_locations
from . import cook_profile

_MEMORY_LIMIT = 1024
_MAGIC = b"VDSLSTAGE1\n"

_memory: OrderedDict[str, Any] = OrderedDict()
_lock = threading.Lock()

T = TypeVar("T")


@dataclass(frozen=True)
class StageCompile:
    """One stage to compile, under the key `stage_key` gives it."""

    key: str
    entry: str
    mlir: str
    graphics_binding_layout: str = ""


def stage_key(entry: str, target: TargetOptions, mlir: str, graphics_binding_layout: str) -> str:
    identity: dict[str, Any] = {"entry": entry, "target": target.spec, "layout": graphics_binding_layout}
    if isinstance(target, CpuTargetOptions):
        identity["host"] = _host_cpu(target)
    digest = hashlib.sha256(canonical_json(identity).encode())
    digest.update(b"\0")
    digest.update(without_locations(mlir).encode())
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


def compiled_stages(
    stages: Sequence[StageCompile],
    *,
    compiler: Any,
    native: Any,
    native_target: Any,
    options: Mapping[str, Any],
    build: Callable[[StageCompile, Any], T],
) -> list[T]:
    """What `build` makes of each stage's native result, in order. A result comes from this process's memory, else
    from the directory, else from compiling it; the stages left to compile are compiled together."""
    values: dict[str, T] = {}
    with _lock:
        for stage in stages:
            value = _memory.get(stage.key)
            if value is not None:
                _memory.move_to_end(stage.key)
                values[stage.key] = value
    directory = _compile_cache.build_directory("stages", _compile_cache.native_build())
    missing: dict[str, StageCompile] = {}
    for stage in stages:
        if stage.key in values:
            cook_profile.record_stage(stage.entry, "memory", 0.0)
            continue
        if stage.key in missing:
            cook_profile.record_stage(stage.entry, "memory", 0.0)
            continue
        start = time.perf_counter()
        loaded = None if directory is None else _load(compiler, native_target, directory / stage.key[:2] / stage.key)
        if loaded is None:
            missing[stage.key] = stage
            continue
        values[stage.key] = _remember(stage.key, build(stage, loaded))
        cook_profile.record_stage(stage.entry, "disk", time.perf_counter() - start)
    batch = list(missing.values())
    results = (
        native._compile_program_results(
            [(stage.mlir, stage.graphics_binding_layout) for stage in batch],
            native_target,
            dict(options),
            compile_jobs(),
        )
        if batch
        else []
    )
    for stage, result in zip(batch, results, strict=True):
        cook_profile.record_stage(stage.entry, "miss", float(result.seconds))
        if directory is not None and bool(result.ok):
            _write(
                directory / stage.key[:2] / stage.key,
                str(result.reflection),
                [(str(name), bytes(data)) for name, data in result.artifacts],
            )
        values[stage.key] = _remember(stage.key, build(stage, result))
    return [values[stage.key] for stage in stages]


def compile_jobs() -> int:
    """How many stages a batch compiles at once; 0 leaves it to the native compiler, one per hardware thread."""
    value = os.environ.get("VERNON_DSL_COMPILE_JOBS", "").strip()
    if not value:
        return 0
    try:
        jobs = int(value)
    except ValueError:
        jobs = 0
    if jobs <= 0:
        raise ProgramCompileError(f"VERNON_DSL_COMPILE_JOBS must be a positive integer, not {value!r}")
    return jobs


def _remember(key: str, value: T) -> T:
    with _lock:
        _memory[key] = value
        while len(_memory) > _MEMORY_LIMIT:
            _memory.popitem(last=False)
    return value


def clear_memory() -> None:
    with _lock:
        _memory.clear()


def _load(compiler: Any, native_target: Any, path: Path) -> Any | None:
    stored = _read(path)
    if stored is None:
        return None
    reflection, artifacts = stored
    loaded = compiler.load_compiled_result(native_target, reflection, artifacts)
    return loaded if bool(loaded.ok) else None


def _read(path: Path) -> tuple[str, list[tuple[str, bytes]]] | None:
    data = _compile_cache.read_entry(path, _MAGIC)
    if data is None:
        return None
    try:
        header_size = int.from_bytes(data[:8], "little")
        offset = 8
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
    _compile_cache.write_entry(
        path, _MAGIC, [len(encoded).to_bytes(8, "little"), encoded, *(data for _, data in artifacts)]
    )
