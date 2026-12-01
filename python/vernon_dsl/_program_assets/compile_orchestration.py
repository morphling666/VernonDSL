"""Compilation orchestration for captured Program Assets."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Mapping

from .._runtime.operators import ImplementationUnavailable
from .._versions import PROGRAM_VERSION
from ..bundle import (
    BundlePlan,
    CompiledArtifact,
    CompiledProgramVariant,
    CompiledStage,
    ProgramCompileError,
    TargetOptions,
    build_program_plan,
    canonical_json,
    compiled_stage_from_program,
    parse_reflection_json,
)
from ..program_frontend import (
    BuiltinDslProvider,
    CapturedDslProvider,
    CapturedVjpDslProvider,
    ParsedProgram,
    ProgramImplementation,
    ProviderChain,
)
from ..types import SpecializationAssignment
from . import cook_profile, stage_cache
from .capture import CapturedProgram
from .deployment_validation import validate_canonical_deployment


def _native_module() -> Any:
    try:
        from .. import _native as native
    except (ImportError, OSError):
        raise ProgramCompileError(
            "shader cooking requires vernon_dsl._native; build the native extension or install a wheel containing it"
        ) from None
    return native


def _native_target(native: Any, target: str) -> Any:
    try:
        name = {
            "cpu": "CPU",
            "cuda": "CUDA",
            "vulkan": "VULKAN",
            "metal": "METAL",
            "directx": "DIRECTX",
            "opengl": "OPENGL",
            "opengles": "OPENGL_ES",
        }[target]
    except KeyError:
        raise ProgramCompileError(f"target '{target}' is not available through the native compiler") from None
    try:
        return getattr(native.Target, name)
    except AttributeError:
        raise ProgramCompileError(f"target '{target}' is not available through the native compiler") from None


def _cpu_object_format(filename: str, target_triple: str) -> str:
    if Path(filename).suffix == ".obj":
        return "coff"
    normalized = target_triple.lower()
    if "wasm" in normalized:
        return "wasm"
    if any(name in normalized for name in ("apple", "darwin", "macos", "ios")):
        return "macho"
    return "elf"


def _cpu_stage_metadata(stage: CompiledStage) -> dict[str, Any]:
    symbol = stage.interface.get("symbol")
    reflected_target = stage.reflection.get("target")
    reflected_options = reflected_target.get("options") if isinstance(reflected_target, Mapping) else None
    if not isinstance(symbol, str) or not symbol:
        raise ProgramCompileError(f"CPU compiler reflection has no exported symbol for {stage.entry}")
    if not isinstance(reflected_options, Mapping):
        raise ProgramCompileError("CPU compiler reflection has no target options")
    target_triple = reflected_options.get("triple")
    if not isinstance(target_triple, str) or not target_triple:
        raise ProgramCompileError("CPU compiler reflection has no normalized target triple")
    metadata: dict[str, Any] = {
        "symbol": symbol,
        "program_version": PROGRAM_VERSION,
        "target_triple": target_triple,
        "object_format": _cpu_object_format(stage.artifact.filename, target_triple),
    }
    for source_name, metadata_name in (
        ("processor", "cpu"),
        ("features", "cpu_features"),
    ):
        value = reflected_options.get(source_name)
        if isinstance(value, str):
            metadata[metadata_name] = value
        elif source_name == "features" and isinstance(value, list) and all(isinstance(item, str) for item in value):
            metadata[metadata_name] = ",".join(value)
    return metadata


@dataclasses.dataclass(frozen=True)
class _StageJob:
    module_id: str
    role: str
    compile: stage_cache.StageCompile


def _stage_job(
    module_id: str, entry: str, role: str, target: TargetOptions, mlir: str, graphics_binding_layout: str = ""
) -> _StageJob:
    key = stage_cache.stage_key(entry, target, mlir, graphics_binding_layout)
    return _StageJob(module_id, role, stage_cache.StageCompile(key, entry, mlir, graphics_binding_layout))


def _compile_stages(
    jobs: Sequence[_StageJob],
    target: TargetOptions,
    compiler: Any,
    native: Any,
    native_target: Any,
    retained_programs: list[tuple[CompiledStage, Any]] | None,
) -> list[CompiledStage]:
    module_ids: dict[str, str] = {}
    for job in jobs:
        module_ids.setdefault(job.compile.key, job.module_id)
    # The results are read-only native objects, so several Programs may hold one.
    with cook_profile.phase("stage_compile"):
        cached = stage_cache.compiled_stages(
            [job.compile for job in jobs],
            compiler=compiler,
            native=native,
            native_target=native_target,
            options=target.native_options["options"],
            build=lambda stage, result: (_native_stage(result, module_ids[stage.key], stage.entry, target), result),
        )
    compiled_stages: list[CompiledStage] = []
    for job, (compiled, result) in zip(jobs, cached, strict=True):
        if compiled.module != job.module_id:
            compiled = dataclasses.replace(compiled, module=job.module_id)
        if compiled.stage != job.role:
            raise ProgramCompileError(
                f"compiler reflected {job.compile.entry} as {compiled.stage}, expected {job.role}"
            )
        if retained_programs is not None:
            retained_programs.append((compiled, result))
        compiled_stages.append(compiled)
    return compiled_stages


def _native_stage(result: Any, module_id: str, entry: str, target: TargetOptions) -> CompiledStage:
    compiled = compiled_stage_from_program(result, module=module_id, entry=entry, target=target)
    if target.target == "cpu":
        compiled = CompiledStage(
            compiled.module,
            compiled.entry,
            compiled.stage,
            compiled.target,
            compiled.reflection,
            compiled.interface,
            compiled.artifact,
            _cpu_stage_metadata(compiled),
        )
        if compiled.artifact.format != "relocatable_object":
            raise ProgramCompileError("CPU cooking requires the compiler relocatable object artifact")
    return compiled


def _link_graphics_bindings(compiler: Any, modules: list[str], implementation: str) -> list[str]:
    """Return one canonical layout per shader module of one graphics pipeline, in input order."""
    linked = compiler.link_graphics_bindings_result(modules)
    if not bool(linked.ok):
        raise ProgramCompileError(
            str(linked.diagnostics) or f"cannot link graphics bindings of Program implementation {implementation!r}"
        )
    layouts = parse_reflection_json(linked.reflection).get("layouts")
    if not isinstance(layouts, list) or len(layouts) != len(modules):
        raise ProgramCompileError(f"graphics binding link of {implementation!r} returned no layout per module")
    return [canonical_json(layout) for layout in layouts]


def _specialize_program_implementations(
    implementations: Sequence[ProgramImplementation],
    native: Any,
) -> tuple[ProgramImplementation, ...]:
    specialized: list[ProgramImplementation] = []
    for implementation in implementations:
        if not implementation.host_constants:
            specialized.append(implementation)
        elif implementation.graphics_stages:
            stages = tuple(
                (role, entry, _fold_host_constants(native, implementation, mlir, entry, declared), declared)
                for role, entry, mlir, declared in implementation.graphics_stages
            )
            specialized.append(dataclasses.replace(implementation, mlir=stages[0][2], graphics_stages=stages))
        else:
            names = tuple(name for name, _ in implementation.host_constants)
            mlir = _fold_host_constants(native, implementation, implementation.mlir, implementation.entry, names)
            specialized.append(dataclasses.replace(implementation, mlir=mlir))
    return tuple(specialized)


def _fold_host_constants(
    native: Any, implementation: ProgramImplementation, mlir: str, entry: str, declared: Sequence[str]
) -> str:
    """`mlir` with the implementation's host constants that `entry` declares folded in; a graphics stage declares
    only some of its call's parameters."""
    constants = [(name, value) for name, value in implementation.host_constants if name in declared]
    if not constants:
        return mlir
    try:
        return native._specialize_kernel_constants(
            mlir, entry, [name for name, _ in constants], [value for _, value in constants]
        )
    except ValueError as error:
        raise ProgramCompileError(
            f"cannot specialize Program callee {implementation.callee!r} host constants: {error}"
        ) from None


def _compile_program_variant(
    parsed: ParsedProgram,
    *,
    program_id: str,
    variant: tuple[SpecializationAssignment, ...],
    target: TargetOptions,
    compiler: Any,
    native: Any,
    native_target: Any,
    retained_programs: list[tuple[CompiledStage, Any]] | None = None,
) -> tuple[TargetOptions, CompiledProgramVariant]:
    with cook_profile.phase("plan"):
        planned = compiler.plan_program_result(parsed.mlir)
    if not bool(planned.ok):
        raise ProgramCompileError(str(planned.diagnostics) or "Program planning failed")
    reflection = parse_reflection_json(planned.reflection)
    execution = reflection.get("program_plan")
    if not isinstance(execution, Mapping):
        raise ProgramCompileError("Program compiler reflection has no typed Program plan")
    requests = reflection.get("kernel_compile_requests")
    if not isinstance(requests, list):
        raise ProgramCompileError("Program compiler reflection has no kernel compile requests")

    stages: dict[str, CompiledStage] = {}
    graphics_implementations: dict[str, tuple[CompiledStage, tuple[CompiledStage, ...]]] = {}
    finalize_rows: list[tuple[str, str, str, str]] = []
    reflected_values = execution.get("values")
    if not isinstance(reflected_values, list):
        raise ProgramCompileError("Program compiler reflection has no reflected values")
    values = {
        value["id"]: value
        for value in reflected_values
        if isinstance(value, Mapping) and isinstance(value.get("id"), int)
    }
    with cook_profile.phase("specialize"):
        implementations = _specialize_program_implementations(parsed.implementations, native)
    providers = ProviderChain(
        (
            CapturedDslProvider(implementations),
            CapturedVjpDslProvider(implementations, native),
            BuiltinDslProvider(native=native),
        )
    )
    vjp_requests: list[Mapping[str, Any]] = []
    other_requests: list[Mapping[str, Any]] = []
    for request in requests:
        if not isinstance(request, Mapping):
            raise ProgramCompileError("Program planner returned an invalid kernel compile request")
        hint = request.get("implementation_hint")
        if isinstance(hint, str) and hint.endswith(".vjp"):
            vjp_requests.append(request)
        else:
            other_requests.append(request)
    # Every request lowers before any stage compiles, so one batch compiles all of the variant's stage misses.
    jobs: list[_StageJob] = []
    graphics_jobs: dict[str, range] = {}
    compute_jobs: dict[tuple[str, str], int] = {}
    lowered: list[tuple[str, str, ProgramImplementation]] = []
    for request in (*vjp_requests, *other_requests):
        request_id = request.get("id")
        hint = request.get("implementation_hint")
        kind = request.get("kind")
        if not isinstance(request_id, str) or not isinstance(hint, str) or kind not in {"compute", "render"}:
            raise ProgramCompileError("Program planner returned incomplete kernel compile request metadata")
        try:
            with cook_profile.phase("lower"):
                implementation = providers.lower(request, values)
        except ImplementationUnavailable as error:
            raise ProgramCompileError(
                f"Python DSL provider cannot lower Program request {request_id!r}: {error}"
            ) from None
        if implementation is None:
            raise ProgramCompileError(
                f"no Python DSL implementation provider can lower Program request {request_id!r} ({hint!r})"
            )
        if implementation.kind != ("compute" if kind == "compute" else "graphics"):
            raise ProgramCompileError(f"Program request {request_id!r} selected an incompatible implementation")
        lowered.append((request_id, hint, implementation))
        if implementation.kind == "graphics":
            if hint in graphics_jobs:
                continue
            if not implementation.graphics_stages:
                raise ProgramCompileError(f"graphics Program implementation {hint!r} has no shader stages")
            with cook_profile.phase("link_graphics"):
                layouts = _link_graphics_bindings(
                    compiler, [stage_mlir for _, _, stage_mlir, _ in implementation.graphics_stages], hint
                )
            first = len(jobs)
            jobs.extend(
                _stage_job(f"{program_id}/{hint}/{entry}", entry, role, target, stage_mlir, layout)
                for (role, entry, stage_mlir, _), layout in zip(implementation.graphics_stages, layouts, strict=True)
            )
            graphics_jobs[hint] = range(first, len(jobs))
            continue
        compile_key = (hint, implementation.entry)
        if compile_key not in compute_jobs:
            compute_jobs[compile_key] = len(jobs)
            jobs.append(
                _stage_job(
                    f"{program_id}/{hint}/{implementation.entry}",
                    implementation.entry,
                    implementation.kind,
                    target,
                    implementation.mlir,
                )
            )
    compiled_jobs = _compile_stages(jobs, target, compiler, native, native_target, retained_programs)
    for request_id, hint, implementation in lowered:
        if implementation.kind == "graphics":
            cached_graphics = graphics_implementations.get(hint)
            if cached_graphics is None:
                compiled_graphics = [compiled_jobs[index] for index in graphics_jobs[hint]]
                offsets: list[int] = []
                payload = bytearray()
                modules: list[dict[str, Any]] = []
                for compiled_stage in compiled_graphics:
                    offsets.append(len(payload))
                    payload.extend(compiled_stage.artifact.data)
                    modules.append(
                        {
                            "role": compiled_stage.stage,
                            "format": compiled_stage.artifact.format,
                            "entry_point": compiled_stage.metadata.get("symbol", compiled_stage.entry),
                            "offset": offsets[-1],
                            "byte_length": len(compiled_stage.artifact.data),
                            "sha256": compiled_stage.artifact.sha256,
                        }
                    )
                representative = CompiledStage(
                    f"{program_id}/{hint}",
                    implementation.entry,
                    "graphics",
                    target,
                    {},
                    {},
                    CompiledArtifact("graphics_stage_group", bytes(payload), "graphics-stage-group.bin"),
                    {
                        "graphics_modules": tuple(modules),
                        "graphics_compiled_stages": tuple(compiled_graphics),
                    },
                )
                cached_graphics = (representative, tuple(compiled_graphics))
                graphics_implementations[hint] = cached_graphics
            stage, compiled_graphic_stages = cached_graphics
            stages[request_id] = stage
            finalize_rows.extend(
                (
                    request_id,
                    stage.id,
                    compiled_stage.entry,
                    canonical_json(dict(compiled_stage.reflection)),
                )
                for compiled_stage in compiled_graphic_stages
            )
            continue
        stage = compiled_jobs[compute_jobs[(hint, implementation.entry)]]
        stages[request_id] = stage
        finalize_rows.append(
            (
                request_id,
                stage.id,
                stage.entry,
                canonical_json(dict(stage.reflection)),
            )
        )
    with cook_profile.phase("finalize"):
        finalized = compiler.finalize_program_result(
            planned.reflection,
            finalize_rows,
        )
    if not bool(finalized.ok):
        raise ProgramCompileError(str(finalized.diagnostics) or "Program finalization failed")
    with cook_profile.phase("finalize"):
        finalized_reflection = parse_reflection_json(finalized.reflection)
    reflected_targets = {stage.target for stage in stages.values()}
    if len(reflected_targets) != 1:
        raise ProgramCompileError("Program stages disagree on their reflected target")
    canonical_program = finalized_reflection.get("canonical_program")
    contracts = finalized_reflection.get("stage_contracts")
    if not isinstance(canonical_program, Mapping) or not isinstance(contracts, Mapping):
        raise ProgramCompileError("C++ Program finalization returned no canonical deployment")
    with cook_profile.phase("validate"):
        validate_canonical_deployment(canonical_program)
    reflected_target = reflected_targets.pop()
    if set(contracts) != set(stages) or any(not isinstance(contract, Mapping) for contract in contracts.values()):
        raise ProgramCompileError("canonical stage contracts do not exactly cover logical compute requests")
    target_implementations = finalized_reflection.get("target_implementations")
    implementations = {
        logical_stage: implementation
        for logical_stage, implementation in (
            target_implementations.items() if isinstance(target_implementations, Mapping) else ()
        )
        if logical_stage in stages and isinstance(implementation, Mapping)
    }
    return reflected_target, CompiledProgramVariant(variant, stages, canonical_program, contracts, implementations)


def compile_captured_program(
    captured: CapturedProgram,
    target: TargetOptions,
    retained_programs: list[tuple[CompiledStage, Any]] | None = None,
) -> BundlePlan:
    """Compile canonical captured variants into a target-specific bundle plan."""
    if not isinstance(captured, CapturedProgram):
        raise TypeError("compile_captured_program requires a CapturedProgram")
    native = _native_module()
    native_target = _native_target(native, target.target)
    compiler = native.Compiler()
    compiled_variants = [
        _compile_program_variant(
            variant.ir,
            program_id=captured.id,
            variant=variant.key,
            target=target,
            compiler=compiler,
            native=native,
            native_target=native_target,
            retained_programs=retained_programs,
        )
        for variant in captured.variants
    ]
    targets = {canonical_json(target.spec): target for target, _ in compiled_variants}
    if len(targets) != 1:
        raise ProgramCompileError("compiler returned inconsistent target options across Program variants")
    with cook_profile.phase("bundle_plan"):
        return build_program_plan(
            captured.id, next(iter(targets.values())), [variant for _, variant in compiled_variants]
        )


__all__ = ["compile_captured_program"]
