from __future__ import annotations

from typing import Any

from vernon_dsl import _native
from vernon_dsl.bundle import make_target_options

_TARGETS = {
    "cpu": _native.Target.CPU,
    "cuda": _native.Target.CUDA,
    "vulkan": _native.Target.VULKAN,
    "directx": _native.Target.DIRECTX,
    "metal": _native.Target.METAL,
    "opengl": _native.Target.OPENGL,
    "opengles": _native.Target.OPENGL_ES,
}
COMPILE_TARGETS = tuple(_TARGETS)


def _compile(mlir: str, target: str) -> Any:
    options = make_target_options(
        target,
        {"version": 430} if target == "opengl" else {"version": 310} if target == "opengles" else {},
    )
    result = _native.Compiler().compile_program_result(mlir, _TARGETS[target], **options.native_options)
    if not result.ok:
        raise RuntimeError(result.diagnostics)
    return result


def compile_mlir_artifacts(mlir: str, target: str) -> tuple[tuple[str, bytes], ...]:
    """Each artifact compiling frontend MLIR for `target` produces, by name."""

    return tuple((str(name), bytes(artifact)) for name, artifact in _compile(mlir, target).artifacts)


def compile_kernel_artifact(kernel: Any, target: str) -> tuple[bytes, str]:
    """Compile lowered kernel IR for compiler tests without creating a runtime execution surface."""

    result = _compile(kernel._lower(()).frontend.mlir, target)
    if len(result.artifacts) != 1:
        raise RuntimeError("kernel compilation must produce exactly one artifact")
    return bytes(result.artifacts[0][1]), str(result.reflection)


__all__ = ["COMPILE_TARGETS", "compile_kernel_artifact", "compile_mlir_artifacts"]
