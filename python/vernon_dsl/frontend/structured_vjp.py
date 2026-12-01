from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import import_module
from types import MappingProxyType
from typing import Any

from ..ad import ProgramTransformSpec
from .autodiff_profiles import (
    AutodiffProfilePlan,
    _gradient_type,
    _resolve_path,
    _structured_leaves,
    build_structured_profile_plan,
    structured_profile_symbols,
)
from .model import AccessMode, ConcreteType
from .parameter_paths import split_parameter_path
from .request import FrontendCompileResult, FrontendEntry


@dataclass(frozen=True)
class StructuredVjpBuild:
    transform: ProgramTransformSpec
    entry: FrontendEntry
    plan: AutodiffProfilePlan
    profiles: Mapping[str, str]
    uses_dynamic_tape: bool
    residual_storage_kind: str
    active_operation_count: int
    recomputation_cost: int
    source_kind_counts: Mapping[str, int]
    cost_components: Mapping[str, int]
    selected_policy: str
    whole_dispatch_retention_permitted: bool


@lru_cache(maxsize=256)
def overwritten_storage_arguments(mlir: str, entry: str) -> frozenset[str]:
    """The entry's TensorView arguments of which one invocation may store an element over an earlier write of its
    own; a VJP consumes their output cotangents, on a copy."""
    return frozenset(import_module("vernon_dsl._native")._overwritten_storage_arguments(mlir, entry))


def _validate_nonoverlapping_paths(paths: tuple[str, ...], role: str) -> None:
    for index, left in enumerate(paths):
        for right in paths[index + 1 :]:
            if left.startswith(right + ".") or right.startswith(left + "."):
                raise ValueError(f"structured VJP {role} paths {left!r} and {right!r} overlap")


def resolve_vjp_transform(
    transform: ProgramTransformSpec,
    output_cotangents: tuple[str, ...],
) -> ProgramTransformSpec:
    if transform.output_cotangents != output_cotangents:
        raise ValueError("structured VJP output paths changed after declaration")
    return transform


def _validate_selected_outputs(
    entry: FrontendEntry,
    transform: ProgramTransformSpec,
    structs: dict[str, tuple[tuple[str, ConcreteType], ...]],
) -> tuple[tuple[str, ConcreteType], ...]:
    if entry.result_type is not None:
        raise ValueError("structured compute VJP requires a void kernel")
    if not transform.output_cotangents:
        raise ValueError("structured compute VJP requires writable Storage outputs")
    parameters = {parameter.name: parameter for parameter in entry.parameters}
    selected: list[tuple[str, ConcreteType]] = []
    for path in transform.output_cotangents:
        root = split_parameter_path(path, parameters)[0]
        parameter = parameters.get(root)
        if parameter is None:
            raise ValueError(f"VJP output path {path!r} names no entry parameter")
        if parameter.builtin is not None:
            raise ValueError(f"VJP output path {path!r} names a builtin parameter")
        try:
            value_type = _resolve_path(
                path,
                {name: value.type for name, value in parameters.items()},
                structs,
            )
        except (KeyError, ValueError, IndexError):
            raise ValueError(f"VJP output path {path!r} is not a canonical Storage projection") from None
        if value_type.kind != "tensor_view":
            raise ValueError(f"VJP output path {path!r} must resolve to TensorView Storage")
        if parameter.access is AccessMode.READ:
            raise ValueError(f"VJP output path {path!r} must be writable")
        if not _structured_leaves(value_type, structs, tuple(path.split("."))):
            raise ValueError(f"VJP output path {path!r} has no floating elements")
        selected.append((path, value_type))
    return tuple(selected)


def is_structured_vjp_abi_eligible(
    frontend: FrontendCompileResult,
    transform: ProgramTransformSpec,
) -> bool:
    entry = frontend.entry
    structs = dict(frontend.structs)
    try:
        _validate_selected_outputs(entry, transform, structs)
    except ValueError:
        return False
    parameters = {parameter.name: parameter for parameter in entry.parameters}
    try:
        _validate_nonoverlapping_paths(transform.wrt, "wrt")
        _validate_nonoverlapping_paths(transform.output_cotangents, "output")
        for path in transform.wrt:
            root = split_parameter_path(path, parameters)[0]
            if root not in parameters or parameters[root].builtin is not None:
                return False
            value_type = _resolve_path(path, {name: value.type for name, value in parameters.items()}, structs)
            leaves = _structured_leaves(value_type, structs, tuple(path.split(".")))
            if not leaves:
                return False
            for _, leaf_type in leaves:
                if leaf_type.kind == "tensor_view":
                    element = leaf_type.arguments[0]
                    if not isinstance(element, ConcreteType):
                        return False
                    _gradient_type(element)
                else:
                    _gradient_type(leaf_type)
    except (KeyError, ValueError, IndexError):
        return False
    return True


def build_structured_vjp(
    native: Any,
    frontend: FrontendCompileResult,
    transform: ProgramTransformSpec,
) -> StructuredVjpBuild:
    if (
        frontend.request.program_transform != transform
        and frontend.request.autodiff_planning_policy != transform.planning_policy
    ):
        from .compiler import Compiler

        frontend = Compiler().compile_request(
            replace(frontend.request, autodiff_planning_policy=transform.planning_policy)
        )
    entry = frontend.entry
    _validate_nonoverlapping_paths(transform.wrt, "wrt")
    _validate_nonoverlapping_paths(transform.output_cotangents, "output")
    if not is_structured_vjp_abi_eligible(frontend, transform):
        raise ValueError("structured VJP requires canonical differentiable result and wrt leaves")
    structs = dict(frontend.structs)
    selected_outputs = _validate_selected_outputs(entry, transform, structs)
    output_cotangents = tuple(path for path, _ in selected_outputs)
    resolved = resolve_vjp_transform(transform, output_cotangents)
    _, forward_symbol, backward_symbol = structured_profile_symbols(
        resolved,
        entry,
        frontend.mlir,
    )
    transformed = native._build_structured_vjp(
        frontend.mlir,
        entry.symbol,
        list(resolved.wrt),
        list(resolved.output_cotangents),
        forward_symbol,
        backward_symbol,
    )
    plan = build_structured_profile_plan(
        resolved,
        entry,
        structs,
        frontend.mlir,
        int(transformed.tape_bytes),
        tuple(str(rule) for rule in transformed.derivative_rules),
        tuple(str(path) for path in transformed.required_primal_paths),
        tuple(sorted((str(kind), int(count)) for kind, count in transformed.source_kind_counts.items())),
        tuple(sorted((str(kind), int(cost)) for kind, cost in transformed.cost_components.items())),
        str(transformed.selected_policy),
        bool(transformed.whole_dispatch_retention_permitted),
        frontend.entry_workgroup_size or (1, 1, 1),
        overwritten_storage_arguments(frontend.mlir, entry.symbol),
    )
    profiles = MappingProxyType(dict(transformed.profiles(plan.identity)))
    storage_kinds = {
        kind
        for kind in ("none", "static", "dynamic")
        if all(f'vernon.ad.residual_storage = "{kind}"' in module for module in profiles.values())
    }
    if len(storage_kinds) != 1:
        raise RuntimeError("structured VJP profiles disagree on residual storage classification")
    residual_storage_kind = storage_kinds.pop()
    return StructuredVjpBuild(
        resolved,
        entry,
        plan,
        profiles,
        any("!vernon.ad_tape" in module for module in profiles.values()),
        residual_storage_kind,
        int(transformed.active_operation_count),
        int(transformed.recomputation_cost),
        MappingProxyType({str(kind): int(count) for kind, count in transformed.source_kind_counts.items()}),
        MappingProxyType({str(kind): int(cost) for kind, cost in transformed.cost_components.items()}),
        str(transformed.selected_policy),
        bool(transformed.whole_dispatch_retention_permitted),
    )


__all__ = [
    "StructuredVjpBuild",
    "build_structured_vjp",
    "is_structured_vjp_abi_eligible",
    "resolve_vjp_transform",
]
