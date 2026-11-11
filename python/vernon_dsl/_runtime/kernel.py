from __future__ import annotations

import ast
import atexit
import dataclasses
import hashlib
import inspect
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol, cast

import numpy as np

from .._dtypes import NUMPY_DTYPE_BY_SCALAR
from .._markers import is_struct_class, mark
from .._params import params_leaf_items
from .._versions import COMPILER_CONTRACT_VERSION, PROGRAM_VERSION
from ..bundle import canonical_json, make_target_options
from ..compiler import Compiler, FrontendCompileRequest, FrontendCompileResult
from ..frontend.model import ConcreteType
from ..frontend.runtime_types import resolved_annotations, resolved_leaf_annotations
from ..host_values import pack_host_value
from ..language.ast_utils import clone_tree
from ..operation_graph import DeviceGrid
from ..types import Specialization, SpecializationAssignment, TypeExpr, _Scalar, i32, specialization_key, u32
from .session import (
    _active_invocation,
    _ArtifactCache,
    _interactive_target_options,
    _invocation_context,
    _registry,
    _scoped_session,
    _session_state,
    _SessionArtifactCache,
    cpu,
    cuda,
    directx,
    metal,
    opengl,
    opengles,
    vulkan,
)
from .source_epoch import source_epoch
from .tensor import TensorStorage, TensorView
from .texture import _TextureResource


@dataclass(frozen=True)
class _LoweredKernel:
    """Source + annotations compiled to MLIR. No target, no runtime tensors."""

    frontend: FrontendCompileResult
    function: ast.FunctionDef
    source: ast.FunctionDef
    builtins: tuple[str, ...]


@dataclass
class _CompiledKernel:
    frontend: FrontendCompileResult
    builtin_names: tuple[str, ...]
    invocation: Any
    specialization: Any
    dependency_hashes: tuple[tuple[Path, str], ...] = ()


class _DependencyTracked(Protocol):
    dependency_hashes: tuple[tuple[Path, str], ...]


@dataclass(frozen=True)
class _LinkedLaunch:
    """The unspecialized kernel linked as a schedule (specs/runtime/architecture_v2.md) in one session.

    It holds while the source epoch it was validated at is current.
    """

    session: int
    epoch: int
    schedule: Any


WorkgroupSize = tuple[int | Specialization, int | Specialization, int | Specialization]


def _workgroup_dimension(value: object) -> bool:
    if isinstance(value, Specialization):
        return value.type in (i32, u32)
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class Kernel:
    """Device kernel: lower source to MLIR, specialize MLIR to a native artifact, bind tensors at launch."""

    _cache: ClassVar[_SessionArtifactCache] = _SessionArtifactCache()

    def __init__(self, function: Any, *, workgroup_size: WorkgroupSize = (1, 1, 1)):
        if len(workgroup_size) != 3 or any(not _workgroup_dimension(value) for value in workgroup_size):
            raise ValueError("workgroup_size must contain three positive integers or integer specializations")
        self.__name__ = function.__name__
        self.__module__ = function.__module__
        self.__doc__ = function.__doc__
        mark(self, "compute", workgroup_size=workgroup_size)
        self._function = function
        self._file = Path(inspect.getsourcefile(function) or "")
        self._entry = function.__name__
        self._workgroup_size = workgroup_size
        self._globals = function.__globals__
        self._frontend_cache = _ArtifactCache()
        self.compile_count = 0
        self._launch: weakref.ref[_LinkedLaunch] | None = None
        # (session, epoch) at which linking last failed, so unsupported kernels do not retry on every call.
        self._unlinkable: tuple[int, int] | None = None

    def _workgroup_extent(self, key: tuple[SpecializationAssignment, ...]) -> tuple[int, int, int]:
        """The workgroup size under `key`, a dimension that names a specialization taking its value."""
        values = {assignment.name: assignment.value for assignment in key}
        extent = []
        for dimension in self._workgroup_size:
            if isinstance(dimension, Specialization):
                value = values.get(dimension.name)
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(
                        f"kernel {self._entry!r} takes its workgroup size from specialization {dimension.name!r}, "
                        "which needs a positive value"
                    )
                dimension = value
            extent.append(dimension)
        return (extent[0], extent[1], extent[2])

    @classmethod
    def clear_cache(cls) -> None:
        source_epoch.bump()
        cls._cache.clear()
        from .._program_assets import stage_cache
        from .autodiff import clear_vjp_cache

        clear_vjp_cache()
        stage_cache.clear_memory()

    def _resolve_dependency(self, spelling: str) -> Path:
        path = Path(spelling)
        if path.is_absolute():
            return path
        for parent in (self._file.parent, *self._file.parents):
            candidate = parent / path
            if candidate.is_file():
                return candidate
        return path

    def _dependency_hashes(self, frontend: FrontendCompileResult) -> tuple[tuple[Path, str], ...]:
        return tuple(
            (self._resolve_dependency(str(path)), str(digest))
            for path, digest in frontend.semantic_inputs.get("dependencies", ())
        )

    @staticmethod
    def _dependencies_current(compiled: _DependencyTracked) -> bool:
        try:
            return all(
                hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest() == digest
                for path, digest in compiled.dependency_hashes
            )
        except OSError:
            return False

    def _frontend_dependencies_current(self, frontend: FrontendCompileResult) -> bool:
        try:
            return all(
                hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest() == digest
                for path, digest in self._dependency_hashes(frontend)
            )
        except OSError:
            return False

    def _specialization_key(
        self,
        specializations: tuple[SpecializationAssignment, ...],
        target: str,
        target_options: tuple[tuple[str, Any], ...],
    ) -> tuple[Any, ...]:
        source_digest = hashlib.sha256(self._file.read_bytes()).hexdigest()
        constants = tuple(
            sorted(
                (name, type(value).__name__, repr(value))
                for name, value in self._globals.items()
                if isinstance(value, (int, float, bool))
            )
        )
        return (
            str(self._file.resolve()),
            source_digest,
            self._entry,
            self._workgroup_size,
            target,
            target_options,
            specializations,
            constants,
        )

    @staticmethod
    def _annotation_name(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        return ""

    @classmethod
    def _builtin_parameters(cls, function: ast.FunctionDef) -> tuple[str, ...]:
        return tuple(
            argument.arg
            for argument in function.args.args
            if argument.annotation
            and any(
                isinstance(node, ast.Call)
                and cls._annotation_name(node.func) == "builtin"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                for node in ast.walk(argument.annotation)
            )
        )

    @classmethod
    def _is_static_tensor_annotation(cls, annotation: ast.expr | None) -> bool:
        if isinstance(annotation, ast.Subscript) and cls._annotation_name(annotation.value) == "Annotated":
            annotation = annotation.slice.elts[0] if isinstance(annotation.slice, ast.Tuple) else annotation.slice
        return isinstance(annotation, ast.Subscript) and cls._annotation_name(annotation.value) == "Tensor"

    @staticmethod
    def _typed_entry(lowered: _LoweredKernel) -> Any:
        entry = next(
            (
                function
                for function in lowered.frontend.typed_functions
                if function.source.name == lowered.function.name
            ),
            None,
        )
        if entry is None:
            raise RuntimeError("compiled kernel has no typed entry function")
        return entry

    @classmethod
    def _parameter_names(cls, lowered: _LoweredKernel) -> tuple[str, ...]:
        """Launch parameters of the specialized entry, with each params parameter expanded to its dotted leaves.

        `When` parameters disabled by the key are absent.
        """
        return tuple(
            parameter.name
            for parameter in cls._typed_entry(lowered).parameters
            if parameter.name not in lowered.builtins
        )

    def _launch_leaves(self, lowered: _LoweredKernel, arguments: tuple[Any, ...]) -> list[tuple[str, Any]]:
        """Pairs positional source arguments with the entry's launch parameters, expanding params."""
        source_parameters = [
            argument.arg for argument in lowered.function.args.args if argument.arg not in lowered.builtins
        ]
        if len(arguments) != len(source_parameters):
            raise TypeError(f"{self._entry} expects {len(source_parameters)} launch arguments")
        annotations = resolved_annotations(self._function, lowered.frontend.request.specializations)
        return [
            (leaf, leaf_value)
            for name, value in zip(source_parameters, arguments, strict=True)
            for leaf, _, leaf_value in params_leaf_items(name, annotations.get(name), value)
        ]

    def _device_grid(self, lowered: _LoweredKernel, leaves: list[tuple[str, Any]], counts: Any) -> DeviceGrid:
        """The device grid of a call passing `counts` as `grid=`. Every parameter they are bound to reads a u32 (3,)
        TensorView, so the call writes no buffer its dispatch reads its counts from."""
        typed = {parameter.name: parameter.type for parameter in self._typed_entry(lowered).parameters}
        bound = [name for name, value in leaves if value is counts]
        if not bound:
            raise TypeError("a grid of device workgroup counts must be one of the kernel's arguments")
        for name in bound:
            view = typed[name]
            element = view.arguments[0] if view.kind == "tensor_view" else None
            if not (
                isinstance(element, ConcreteType)
                and element.kind == "scalar"
                and element.name == "u32"
                and tuple(view.arguments[1]) == (3,)  # type: ignore[arg-type]
            ):
                raise TypeError(f"device workgroup counts {name!r} must be a TensorView[u32, (3,), read]")
            if view.arguments[2] != "read":
                raise TypeError(f"device workgroup counts {name!r} are read-only for the call they size")
        return DeviceGrid(bound[0])

    def _normalize_arguments(
        self,
        lowered: _LoweredKernel,
        arguments: tuple[Any, ...],
    ) -> tuple[list[str], tuple[Any, ...]]:
        typed_parameters = {parameter.name: parameter for parameter in self._typed_entry(lowered).parameters}
        user_parameters: list[str] = []
        normalized: list[Any] = []
        for name, value in self._launch_leaves(lowered, arguments):
            parameter_type = typed_parameters[name].type
            access = parameter_type.arguments[2] if parameter_type.kind == "tensor_view" else None
            user_parameters.append(name)
            normalized.append(value._full_view(access) if isinstance(value, TensorStorage) and access else value)
        return user_parameters, tuple(normalized)

    def _validate_tensor_view_arguments(
        self,
        frontend: FrontendCompileResult,
        user_parameters: list[str],
        arguments: tuple[Any, ...],
    ) -> None:
        entry = next(
            (function for function in frontend.typed_functions if function.source.name == self._entry),
            None,
        )
        if entry is None:
            raise RuntimeError("compiled kernel has no typed entry function")
        typed_parameters = {parameter.name: parameter for parameter in entry.parameters}
        access_compatibility = {
            "read": {"read", "read_write"},
            "write": {"write", "read_write"},
            "read_write": {"read_write"},
        }
        annotations = resolved_leaf_annotations(self._function, frontend.request.specializations)

        def dsl_signature(value_type: Any) -> Any:
            if value_type.kind == "scalar":
                return ("scalar", value_type.name)
            if value_type.kind == "struct":
                return ("struct", value_type.name)
            if value_type.kind == "tuple":
                return ("tuple", tuple(dsl_signature(item) for item in value_type.arguments))
            if value_type.kind == "tensor":
                return (
                    "tensor",
                    dsl_signature(value_type.arguments[0]),
                    tuple(value_type.arguments[1:]),
                )
            return (value_type.kind, value_type.name)

        def runtime_signature(annotation: Any) -> Any:
            if isinstance(annotation, _Scalar):
                return ("scalar", annotation.name)
            if isinstance(annotation, TypeExpr):
                if annotation.name == "Tuple":
                    return ("tuple", tuple(runtime_signature(item) for item in annotation.arguments))
                if annotation.name == "Tensor" and len(annotation.arguments) == 2:
                    return (
                        "tensor",
                        runtime_signature(annotation.arguments[0]),
                        tuple(annotation.arguments[1]),
                    )
                if annotation.name in {"Vector", "Matrix"}:
                    rank = 1 if annotation.name == "Vector" else 2
                    if len(annotation.arguments) == rank + 1:
                        return (
                            "tensor",
                            runtime_signature(annotation.arguments[0]),
                            tuple(annotation.arguments[1:]),
                        )
            if is_struct_class(annotation):
                return ("struct", annotation.__name__)
            return None

        for name, value in zip(user_parameters, arguments, strict=True):
            parameter = typed_parameters[name]
            if parameter.type.kind != "tensor_view":
                if parameter.type.kind == "tensor" and isinstance(value, (TensorStorage, TensorView)):
                    element = parameter.type.arguments[0]
                    expected_shape = tuple(parameter.type.arguments[1:])
                    element_type = value.element_type if isinstance(value, TensorView) else value._element_type
                    if tuple(value.shape) != expected_shape:
                        raise TypeError(
                            f"kernel Tensor argument {name!r} has shape {tuple(value.shape)}, expected {expected_shape}"
                        )
                    if not isinstance(element, ConcreteType):
                        raise RuntimeError(f"kernel Tensor argument {name!r} has an unresolved element type")
                    if runtime_signature(element_type) != dsl_signature(element):
                        raise TypeError(f"kernel Tensor argument {name!r} element type does not match {element.name}")
                    continue
                if isinstance(value, (TensorStorage, TensorView)):
                    raise TypeError(f"kernel argument {name!r} is runtime storage but its annotation is not TensorView")
                if parameter.type.kind == "struct":
                    annotation = annotations.get(name)
                    if isinstance(value, Mapping):
                        if runtime_signature(annotation) != dsl_signature(parameter.type):
                            raise RuntimeError(f"kernel Struct argument {name!r} has an inconsistent host annotation")
                        pack_host_value(annotation, value, name)
                    elif runtime_signature(type(value)) != dsl_signature(parameter.type):
                        raise TypeError(
                            f"kernel Struct argument {name!r} has type {type(value).__name__}, "
                            f"expected {parameter.type.name}"
                        )
                continue
            if not isinstance(value, TensorView):
                raise TypeError(f"kernel argument {name!r} must be a TensorView")
            element, shape, declared_access, address_space = parameter.type.arguments
            if not isinstance(element, ConcreteType):
                raise RuntimeError(f"kernel TensorView argument {name!r} has an unresolved element type")
            if not isinstance(shape, tuple):
                raise RuntimeError(f"kernel TensorView argument {name!r} has an unresolved shape")
            if not isinstance(declared_access, str):
                raise RuntimeError(f"kernel TensorView argument {name!r} has unresolved access")
            if address_space != "device":
                raise RuntimeError(f"kernel parameter {name!r} has non-device TensorView address space")
            if len(value.shape) != len(shape):
                raise TypeError(
                    f"kernel TensorView argument {name!r} has rank {len(value.shape)}, expected {len(shape)}"
                )
            for dimension, (actual, expected) in enumerate(zip(value.shape, shape, strict=True)):
                if expected != "?" and actual != expected:
                    raise TypeError(
                        f"kernel TensorView argument {name!r} dimension {dimension} is {actual}, expected {expected}"
                    )
            if element.kind == "scalar":
                matches_element = value.dtype == NUMPY_DTYPE_BY_SCALAR[element.name]
            else:
                matches_element = runtime_signature(value.element_type) == dsl_signature(element)
            if not matches_element:
                raise TypeError(
                    f"kernel TensorView argument {name!r} dtype {value.dtype} does not match {element.name}"
                )
            if value.access not in access_compatibility[declared_access]:
                raise TypeError(
                    f"kernel TensorView argument {name!r} access {value.access!r} does not satisfy {declared_access!r}"
                )

    def _bind_launch(self, lowered: _LoweredKernel, arguments: tuple[Any, ...]) -> None:
        user_parameters, normalized = self._normalize_arguments(lowered, arguments)
        self._validate_tensor_view_arguments(lowered.frontend, user_parameters, normalized)

    def _session_target(self) -> tuple[Any, Any, Any]:
        state = _session_state()
        if state.native is None:
            raise RuntimeError(f"{state.arch.name} kernel execution requires the native runtime")
        target = {
            cpu: state.native.Target.CPU,
            cuda: state.native.Target.CUDA,
            vulkan: state.native.Target.VULKAN,
            directx: state.native.Target.DIRECTX,
            metal: state.native.Target.METAL,
            opengl: state.native.Target.OPENGL,
            opengles: state.native.Target.OPENGL_ES,
        }.get(state.arch)
        options = make_target_options(state.arch.name, _interactive_target_options(state))
        return state, target, options

    def _lower(
        self,
        specializations: tuple[SpecializationAssignment, ...] = (),
        *,
        autodiff_planning_policy: str | None = None,
    ) -> _LoweredKernel:
        key = (specializations, autodiff_planning_policy)
        return self._frontend_cache.get_or_create(
            key,
            lambda: self._lower_uncached(
                specializations,
                autodiff_planning_policy=autodiff_planning_policy,
            ),
            lambda lowered: self._frontend_dependencies_current(lowered.frontend),
        )

    def _lower_uncached(
        self,
        specializations: tuple[SpecializationAssignment, ...] = (),
        *,
        autodiff_planning_policy: str | None = None,
    ) -> _LoweredKernel:
        source = self._file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(self._file))
        function = next(
            (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == self._entry),
            None,
        )
        if function is None:
            raise RuntimeError("kernel functions must be top-level definitions in files")
        builtins = self._builtin_parameters(function)
        loaded_names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        constants = tuple(
            (name, value)
            for name, value in self._globals.items()
            if name in loaded_names and isinstance(value, (int, float, bool))
        )
        request = FrontendCompileRequest(
            self._file,
            self._entry,
            specializations=specializations,
            captured_constants=constants,
            workgroup_size=self._workgroup_extent(specializations),
            autodiff_planning_policy=autodiff_planning_policy,
        )
        frontend = Compiler().compile_request(request)
        # The frontend cache shares its result, so the kernel works on its own copy.
        specialized_function = clone_tree(
            next(
                node
                for node in frontend.specialized_module.body
                if isinstance(node, ast.FunctionDef) and node.name == self._entry
            )
        )
        return _LoweredKernel(frontend, specialized_function, function, builtins)

    def _resolved_annotations(
        self,
        specializations: tuple[SpecializationAssignment, ...],
    ) -> dict[str, Any]:
        return resolved_leaf_annotations(self._function, specializations)

    def specialize(
        self,
        specializations: Mapping[Specialization, object] | None = None,
        *,
        lowered: _LoweredKernel | None = None,
    ) -> _CompiledKernel:
        with _invocation_context():
            return self._specialize(specializations, lowered=lowered)

    def _specialize(
        self,
        specializations: Mapping[Specialization, object] | None = None,
        *,
        lowered: _LoweredKernel | None = None,
    ) -> _CompiledKernel:
        key_assignments = specialization_key(specializations)
        lowered = lowered or self._lower(key_assignments)
        frontend = lowered.frontend
        state, target, options = self._session_target()
        key = hashlib.sha256(
            canonical_json(
                {
                    "compiler_contract_version": COMPILER_CONTRACT_VERSION,
                    "program_version": PROGRAM_VERSION,
                    "frontend": frontend.semantic_inputs,
                    "target": options.spec,
                }
            ).encode()
        ).hexdigest()

        def compile_specialization() -> _CompiledKernel:
            compiled = self._compile_specialization(lowered, state, target, key_assignments)
            self.compile_count += 1
            return compiled

        return self._cache.get_or_create(
            state,
            key,
            compile_specialization,
            self._dependencies_current,
        )

    def _compile_specialization(
        self,
        lowered: _LoweredKernel,
        state: Any,
        target: Any,
        key_assignments: tuple[SpecializationAssignment, ...],
    ) -> _CompiledKernel:
        if target is None:
            raise RuntimeError(f"unsupported kernel architecture {state.arch.name!r}")
        frontend = lowered.frontend
        entry = self._typed_entry(lowered)
        if entry.storage_activity is None:
            raise RuntimeError("compiled kernel has no typed storage activity")
        annotations = self._resolved_annotations(key_assignments)
        parameter_names = self._parameter_names(lowered)
        from ..frontend.runtime_types import runtime_parameter_descriptor
        from ..program import _one_node_program

        parameter_types: dict[str, Any] = {}
        for name in parameter_names:
            annotation = annotations.get(name)
            if annotation is None:
                raise TypeError(f"kernel argument {name!r} requires a runtime annotation")
            parameter_types[name] = runtime_parameter_descriptor(annotation)
        from ..types import u32

        for axis in "xyz":
            parameter_types[f"__grid_{axis}"] = runtime_parameter_descriptor(u32)

        template, invocation, parsed = _one_node_program(
            self,
            parameter_types,
            lambda capture, inputs: capture.capture_kernel(
                self,
                tuple(inputs[name] for name in parameter_names),
                tuple(inputs[f"__grid_{axis}"] for axis in "xyz"),
                key_assignments,
            ),
            None,
        )
        from .program_autodiff import compile_program

        specialization = compile_program(parsed, template)
        cached = _CompiledKernel(
            frontend,
            lowered.builtins,
            invocation,
            specialization,
            self._dependency_hashes(frontend),
        )
        return cached

    def _invoke(
        self,
        arguments: tuple[Any, ...],
        grid: tuple[int, int, int] | None,
        specializations: Mapping[Specialization, object] | None = None,
    ) -> None:
        key_assignments = specialization_key(specializations)
        lowered = self._lower(key_assignments)
        user_parameters, normalized = self._normalize_arguments(lowered, arguments)
        self._validate_tensor_view_arguments(lowered.frontend, user_parameters, normalized)
        entry = self._typed_entry(lowered)
        writable = entry.storage_activity.writable_roots if entry.storage_activity is not None else frozenset()
        if grid is None:
            writable_shapes = {
                value.shape
                for name, value in zip(user_parameters, normalized, strict=True)
                if name in writable and isinstance(value, (TensorStorage, TensorView, _TextureResource))
            }
            if not writable_shapes:
                raise TypeError("grid is required when no writable Tensor domain can be inferred")
            if len(writable_shapes) != 1:
                raise ValueError("all writable Tensor arguments must have the same shape")
            shape = next(iter(writable_shapes))
            if len(shape) > 3:
                raise ValueError("inferred compute grids require Tensor rank zero through three")
            extent = tuple(reversed(shape)) + (1,) * (3 - len(shape))
            workgroup = self._workgroup_extent(key_assignments)
            grid = (
                (extent[0] + workgroup[0] - 1) // workgroup[0],
                (extent[1] + workgroup[1] - 1) // workgroup[1],
                (extent[2] + workgroup[2] - 1) // workgroup[2],
            )
        if len(grid) != 3 or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in grid):
            raise ValueError("grid must contain three positive integers")
        compiled = self.specialize(specializations, lowered=lowered)
        actual = dict(zip(user_parameters, normalized, strict=True))
        outputs = {name: actual[name] for name in compiled.invocation.outputs}
        actual.update({f"__grid_{axis}": value for axis, value in zip("xyz", grid, strict=True)})
        compiled.specialization.invoke(dataclasses.replace(compiled.invocation, inputs=actual, outputs=outputs))

    def _link(self) -> None:
        """Links the unspecialized kernel as a schedule when each launch argument is a TensorView or scalar: over its
        kernel fragment on the CPU and CUDA, and as its executable's pass schedule on a graphics device."""
        state = _session_state()
        epoch = source_epoch.value
        if self._unlinkable == (state.identity, epoch):
            return
        linked = self._linked
        if linked is not None and linked.session == state.identity and linked.epoch == epoch:
            return
        lowered = self._lower(specialization_key(None))
        epoch = source_epoch.watch((self._file, *(path for path, _ in self._dependency_hashes(lowered.frontend))))
        compiled = self.specialize(None, lowered=lowered)
        deployment = compiled.specialization.deployment
        compute = state.arch in {cpu, cuda}
        stages = deployment.compiled_stages if state.arch == cpu else deployment.device_stages
        source_parameters = tuple(
            argument.arg for argument in lowered.function.args.args if argument.arg not in lowered.builtins
        )
        typed = {parameter.name: parameter.type.kind for parameter in self._typed_entry(lowered).parameters}
        # A params group flattens into leaves the typed entry names instead, so it has no kind here and stays unlinked.
        kinds = [{"tensor_view": "buffer", "scalar": "scalar"}.get(typed.get(name, "")) for name in source_parameters]
        eligible = self._parameter_names(lowered) == source_parameters and None not in kinds
        schedule = None
        try:
            if eligible and not compute:
                schedule = state.native._ProgramKernel(
                    compiled.specialization.executable,
                    list(source_parameters),
                    TensorStorage,
                    TensorView,
                    state.identity,
                )
            elif eligible and len(stages) == 1 and state.arch == cpu:
                _, entry, program = stages[0]
                schedule = state.native._ScheduleKernel(state.native_runtime, program, entry, TensorStorage, TensorView)
            elif eligible and len(stages) == 1:
                entry, reflection, artifact = stages[0]
                schedule = state.native._ScheduleKernel(
                    state.native_runtime,
                    None,
                    entry,
                    TensorStorage,
                    TensorView,
                    reflection=reflection,
                    artifact=artifact,
                    residency_key=state.identity,
                )
        except ValueError:
            schedule = None
        if schedule is None or (compute and list(schedule.slot_kinds) != kinds):
            self._unlinkable = (state.identity, epoch)
            return
        launch = _LinkedLaunch(state.identity, epoch, schedule)
        # The schedule keeps its session's device alive, so only the session's cache partition may own it.
        self._cache.get_or_create(state, (_LinkedLaunch, self), lambda: launch, lambda current: current is launch)
        self._launch = weakref.ref(launch)

    @property
    def _linked(self) -> _LinkedLaunch | None:
        return self._launch() if self._launch is not None else None

    def __call__(
        self,
        *arguments: Any,
        grid: Any = None,
        specializations: Mapping[Specialization, object] | None = None,
    ) -> None:
        if isinstance(grid, (TensorStorage, TensorView)):
            lowered = self._lower(specialization_key(specializations))
            self._device_grid(lowered, self._launch_leaves(lowered, arguments), grid)
            # The record a linked call fills holds host grid slots, so an eager call reads its counts back.
            counts = np.asarray(grid.to_numpy()).reshape(-1)
            if not counts.all():
                return None
            grid = tuple(int(count) for count in counts)
        launch = self._launch
        linked = launch() if launch is not None else None
        if (
            linked is not None
            and grid is not None
            and specializations is None
            and linked.epoch == source_epoch.value
            and _active_invocation.get() is None
        ):
            session = _scoped_session.get()
            if session is None:
                session = _registry.default
            if session is not None and session.identity == linked.session and linked.schedule.call(arguments, grid):
                return None
        runtime_grid = None
        if grid is not None:
            if len(grid) != 3 or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in grid
            ):
                raise ValueError("grid must contain three positive integers")
            runtime_grid = cast(tuple[int, int, int], grid)
        with _invocation_context():
            self._invoke(arguments, runtime_grid, specializations)
            if runtime_grid is not None and specializations is None:
                self._link()


atexit.register(Kernel.clear_cache)

__all__ = ["Kernel"]
