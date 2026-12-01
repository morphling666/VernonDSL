from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .._versions import COMPILER_CONTRACT_VERSION, PROGRAM_VERSION
from ..ad import ProgramTransformSpec
from ..types import SpecializationAssignment, specialization_key_data
from .analysis import typed_effect_data
from .autodiff_profiles import AutodiffProfilePlan, tensor_view_access_evidence
from .autodiff_types import AccessPatternEvidence
from .model import ConcreteType, StorageActivitySummary, TypedEffect, TypedFunctionInstance, TypedParameter


@dataclass(frozen=True)
class FrontendCompileRequest:
    """Complete, deterministic inputs to one Python frontend specialization."""

    source_path: Path
    entry: str
    specializations: tuple[SpecializationAssignment, ...] = ()
    tensor_shapes: tuple[tuple[str, str, tuple[int, ...]], ...] = ()
    captured_constants: tuple[tuple[str, int | float | bool], ...] = ()
    workgroup_size: tuple[int, int, int] | None = None
    program_transform: ProgramTransformSpec | None = None
    autodiff_planning_policy: str | None = None
    # Sampled textures the entry does not read but another Stage of its pipeline reads, which pairs their combined
    # image-sampler bindings; the entry plans no implicit sampler for them.
    textures_read_elsewhere: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_path", Path(self.source_path).resolve())
        canonical = tuple(sorted(self.specializations))
        if len({assignment.name for assignment in canonical}) != len(canonical):
            raise ValueError("frontend specializations contain duplicate names")
        object.__setattr__(self, "specializations", canonical)
        object.__setattr__(
            self,
            "tensor_shapes",
            tuple(sorted((name, dtype, tuple(shape)) for name, dtype, shape in self.tensor_shapes)),
        )
        object.__setattr__(
            self,
            "captured_constants",
            tuple(sorted(self.captured_constants, key=lambda value: value[0])),
        )
        object.__setattr__(self, "textures_read_elsewhere", tuple(sorted(set(self.textures_read_elsewhere))))
        if self.autodiff_planning_policy not in {None, "min_memory", "balanced", "min_runtime"}:
            raise ValueError("autodiff planning policy must be 'min_memory', 'balanced', or 'min_runtime'")


@dataclass(frozen=True)
class FrontendEntry:
    """The interface of a compiled entry: its specialized signature, typed parameters and effects."""

    symbol: str
    name: str
    # The specialized definition's argument names in order; a params argument is one name here and its leaves are
    # parameters.
    arguments: tuple[str, ...]
    result_type: ConcreteType | None
    parameters: tuple[TypedParameter, ...]
    effects: tuple[TypedEffect, ...]
    storage_activity: StorageActivitySummary | None
    # Each TensorView parameter's access evidence, which plans a VJP's gradient accumulation. Only a request that
    # plans autodiff computes it, since it walks the whole expanded entry.
    access_evidence: tuple[tuple[str, tuple[AccessPatternEvidence, ...], tuple[int, ...]], ...] | None

    @classmethod
    def of(
        cls, typed: TypedFunctionInstance, definition: ast.FunctionDef, request: FrontendCompileRequest
    ) -> FrontendEntry:
        plans_autodiff = request.program_transform is not None or request.autodiff_planning_policy is not None
        return cls(
            typed.symbol,
            typed.source.name,
            tuple(argument.arg for argument in definition.args.args),
            typed.result_type,
            typed.parameters,
            typed.effects,
            typed.storage_activity,
            tensor_view_access_evidence(typed) if plans_autodiff else None,
        )


@dataclass(frozen=True)
class FrontendCompileResult:
    """What a compiled entry exposes. It holds no AST or typed bodies, which a cache hit would have to load and that
    grow with the source a specialization expands; `Compiler.analyze_request` returns those."""

    mlir: str
    entry: FrontendEntry
    dependencies: tuple[tuple[str, str], ...]
    declared_features: tuple[str, ...]
    request: FrontendCompileRequest
    helper_specializations: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = ()
    autodiff_profiles: AutodiffProfilePlan | None = None
    entry_workgroup_size: tuple[int, int, int] | None = None
    structs: tuple[tuple[str, tuple[tuple[str, ConcreteType], ...]], ...] = ()

    @property
    def semantic_inputs(self) -> dict[str, Any]:
        return {
            "compiler_contract_version": COMPILER_CONTRACT_VERSION,
            "program_version": PROGRAM_VERSION,
            "entry": self.request.entry,
            "specializations": specialization_key_data(self.request.specializations),
            "tensor_shapes": [[name, dtype, list(shape)] for name, dtype, shape in self.request.tensor_shapes],
            "captured_constants": [
                [name, type(value).__name__, value] for name, value in self.request.captured_constants
            ],
            "workgroup_size": list(self.request.workgroup_size) if self.request.workgroup_size else None,
            "helper_specializations": [
                [name, list(argument_types), list(features)]
                for name, argument_types, features in self.helper_specializations
            ],
            "entry_effects": [typed_effect_data(effect) for effect in self.entry.effects],
            "dependencies": [[path, digest] for path, digest in self.dependencies],
            "program_transform": (
                self.request.program_transform.to_dict() if self.request.program_transform is not None else None
            ),
            "autodiff_planning_policy": self.request.autodiff_planning_policy,
            "textures_read_elsewhere": list(self.request.textures_read_elsewhere),
            "autodiff_profiles": (
                self.autodiff_profiles.manifest_dict() if self.autodiff_profiles is not None else None
            ),
        }


@dataclass(frozen=True)
class FrontendAnalysis:
    """A compile's full typed model: the specialized module before lowering and every typed function instance."""

    result: FrontendCompileResult
    specialized_module: ast.Module
    typed_functions: tuple[TypedFunctionInstance, ...]
