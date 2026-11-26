"""Thin orchestration entry point for cooking typed Program Assets."""

from __future__ import annotations

from pathlib import Path

from ..bundle import OpenGLTargetOptions, ProgramCompileError, TargetOptions, make_target_options
from . import cook_profile
from .artifact_io import write_bundle_artifacts
from .capture import CapturedProgram, capture_program
from .compile_orchestration import compile_captured_program
from .declaration import ProgramAssetDeclaration
from .parsing import program_asset_reference
from .source import load_program_asset_declaration


def _validate_captured_target(captured: CapturedProgram, target: TargetOptions) -> None:
    if target.target == "cpu" and any(
        implementation.kind == "graphics"
        for variant in captured.variants
        for implementation in variant.ir.implementations
    ):
        raise ProgramCompileError("CPU Program Assets do not support graphics implementations")


def cook_program_asset(
    *,
    program_asset: str | Path | ProgramAssetDeclaration,
    output: str | Path,
    target: TargetOptions | str | None = None,
) -> Path:
    """Cook a `source.py:declaration` reference, or a declaration a caller built from data such as asset files."""

    if isinstance(program_asset, ProgramAssetDeclaration):
        declaration = program_asset
    else:
        source, descriptor_name = program_asset_reference(program_asset)
        with cook_profile.phase("import"):
            declaration = load_program_asset_declaration(source, descriptor_name)
    if isinstance(target, str):
        target = make_target_options(target)
    if declaration.is_host:
        from .host_cooking import cook_host_asset

        with cook_profile.phase("host_cook"):
            return cook_host_asset(declaration, Path(output).resolve(), target or make_target_options("cpu"))
    with cook_profile.phase("capture"):
        captured = capture_program(declaration)
    if target is None:
        target = OpenGLTargetOptions()

    _validate_captured_target(captured, target)
    plan = compile_captured_program(captured, target)
    return write_bundle_artifacts(plan, Path(output).resolve())


__all__ = ["cook_program_asset"]
