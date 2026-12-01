"""Typed, resource-versioned program graph used above execution passes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

from .frontend.model import ConcreteType
from .frontend.runtime_types import RuntimeParameterDescriptor
from .types import SpecializationAssignment


class OperationKind(Enum):
    ALLOC = "alloc"
    KERNEL_CALL = "kernel_call"
    GRAPHICS_CALL = "graphics_call"


@dataclass
class GraphBuffer:
    """SSA symbol for a Program Storage full view. Not a runtime allocation."""

    dtype: Any
    shape: tuple[int | str, ...]
    access: str
    as_view: bool = False
    logical: ConcreteType | None = None


@dataclass(frozen=True, eq=False)
class GraphValueInput:
    """Typed invocation Value that remains a Program argument."""

    name: str
    descriptor: RuntimeParameterDescriptor

    @property
    def annotation(self) -> Any:
        return self.descriptor.annotation

    @property
    def logical(self) -> ConcreteType:
        return self.descriptor.logical


@dataclass(frozen=True, eq=False)
class GraphResourceInput:
    """Typed non-storage resource imported by one Program invocation."""

    name: str
    descriptor: RuntimeParameterDescriptor

    @property
    def annotation(self) -> Any:
        return self.descriptor.annotation

    @property
    def logical(self) -> ConcreteType:
        return self.descriptor.logical


@dataclass(frozen=True, eq=False)
class GraphControlInput:
    """A typed Program invocation control, never a public boundary value."""

    name: str
    kind: str
    prototype: Any = None

    @property
    def ref(self) -> ProgramControlRef:
        return ProgramControlRef(self.kind, ProgramControlSource.ARGUMENT, self.name)


@dataclass(frozen=True)
class ProgramControlDescriptor:
    kind: str
    annotation: Any
    prototype: Any = None


class ProgramControlSource(Enum):
    ARGUMENT = "argument"
    CAPTURE = "capture"


@dataclass(frozen=True)
class ProgramControlRef:
    """Stable identity of one invocation control in a captured Program."""

    kind: str
    source: ProgramControlSource
    identifier: str | int


@dataclass(frozen=True)
class AttachmentProjection:
    """One attachment projected from a RenderPass control."""

    control: ProgramControlRef
    aspect: str
    location: int | None


@dataclass(frozen=True)
class GraphAttachmentOutput:
    """Symbolic output version selected from a RenderPass control."""

    render_pass: GraphControlInput
    projection: AttachmentProjection


class DispatchControlKind(Enum):
    STATIC = "static"
    VALUE = "value"


@dataclass(frozen=True)
class DispatchControl:
    """One dispatch axis, either compile-time static or invocation-resolved."""

    kind: DispatchControlKind
    static_value: int | None = None
    value: GraphValueInput | None = None

    def __post_init__(self) -> None:
        if self.kind is DispatchControlKind.STATIC:
            if self.static_value is None or self.static_value <= 0 or self.value is not None:
                raise ValueError("static dispatch control requires one positive integer")
        elif self.kind is DispatchControlKind.VALUE:
            if self.static_value is not None or not isinstance(self.value, GraphValueInput):
                raise ValueError("dynamic dispatch control requires one Program Value")
        else:
            raise ValueError(f"unknown dispatch control kind {self.kind!r}")

    @classmethod
    def from_value(cls, value: int | GraphValueInput) -> DispatchControl:
        if isinstance(value, GraphValueInput):
            return cls(DispatchControlKind.VALUE, value=value)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("static dispatch controls must be positive integers")
        return cls(DispatchControlKind.STATIC, static_value=value)


@dataclass(frozen=True, eq=False)
class GraphControlResource:
    """An attachment resource projected from a RenderPass control."""

    name: str
    shape: tuple[int, ...]
    logical: ConcreteType
    projection: AttachmentProjection


@dataclass(frozen=True)
class ResourceType:
    shape: tuple[int | str, ...]
    dtype: str
    logical: ConcreteType | None = None


@dataclass(frozen=True)
class ResourceVersion:
    id: int
    owner: int
    version: int
    type: ResourceType
    producer: int | None


@dataclass(frozen=True)
class KernelParameter:
    name: str
    access: str
    differentiable_input: bool
    differentiable_output: bool
    # One invocation may store an element of it over an earlier write of its own.
    overwritten: bool = False


@dataclass(frozen=True)
class AllocOp:
    id: int
    kind: OperationKind
    name: str
    like: int | None
    values: Any
    result: int


@dataclass(frozen=True)
class KernelCallOp:
    id: int
    kind: OperationKind
    name: str
    kernel: Any
    binding_slots: Mapping[str, int]
    parameters: tuple[KernelParameter, ...]
    inputs: Mapping[str, int]
    outputs: Mapping[str, int]
    grid: tuple[DispatchControl, DispatchControl, DispatchControl]
    specializations: tuple[SpecializationAssignment, ...]
    # The version of the u32 (3,) buffer whose counts the dispatch reads on the device when it runs, in place of its
    # unit `grid`; the call writes no version of it.
    counts: int | None = None


@dataclass(frozen=True)
class GraphicsCallOp:
    id: int
    kind: OperationKind
    name: str
    pipeline: Any
    binding_slots: Mapping[str, int]
    control_slots: Mapping[str, int]
    parameters: tuple[KernelParameter, ...]
    inputs: Mapping[str, int]
    outputs: Mapping[str, int]
    attachment_names: tuple[str, ...]
    color_count: int
    specializations: tuple[SpecializationAssignment, ...]


def _resource_owner(value: Any) -> Any | None:
    return value if isinstance(value, (GraphBuffer, GraphResourceInput, GraphControlResource)) else None


def _resource_type(value: Any) -> ResourceType:
    if isinstance(value, GraphResourceInput):
        return ResourceType((), value.logical.mlir, value.logical)
    if isinstance(value, GraphControlResource):
        return ResourceType(value.shape, value.logical.mlir, value.logical)
    return ResourceType(
        tuple(value.shape),
        str(getattr(value, "dtype", value)),
        value.logical,
    )


def _merge_logical_resource_type(current: ConcreteType | None, refined: ConcreteType) -> ConcreteType:
    if current is None:
        return refined
    if current.kind != refined.kind:
        raise TypeError(f"resource type changed from {current.kind} to {refined.kind}")
    if current.kind in {"tensor_view", "tensor_view_abi"}:
        current_element, current_shape, current_access, current_space = current.arguments
        refined_element, refined_shape, refined_access, refined_space = refined.arguments
        if current_element != refined_element or len(current_shape) != len(refined_shape):
            raise TypeError("resource TensorView refinement has an incompatible element type or rank")
        shape = tuple(
            right if left == "?" else left if right == "?" or left == right else None
            for left, right in zip(current_shape, refined_shape, strict=True)
        )
        if any(extent is None for extent in shape):
            raise TypeError("resource TensorView refinement has incompatible static extents")
        if current_space != refined_space:
            raise TypeError("resource TensorView refinement changed address space")
        access = current_access if current_access == refined_access else "read_write"
        return ConcreteType("tensor_view", "TensorView", (current_element, shape, access, current_space))
    if current.kind == "texture":
        current_dimension, current_element, current_format, current_access = current.arguments
        refined_dimension, refined_element, refined_format, refined_access = refined.arguments
        if current_dimension != refined_dimension or current_element != refined_element:
            raise TypeError("resource Texture refinement has an incompatible dimension or element type")
        if current_format != "unknown" and refined_format != "unknown" and current_format != refined_format:
            raise TypeError("resource Texture refinement has incompatible formats")
        texture_format = refined_format if current_format == "unknown" else current_format
        access = current_access if current_access == refined_access else "read_write"
        return ConcreteType("texture", "Texture", (current_dimension, current_element, texture_format, access))
    if current != refined:
        raise TypeError(f"resource type {current.kind} has incompatible logical refinements")
    return current


class OperationGraph:
    """Primal Module graph with owner-level resource versioning."""

    def __init__(self):
        self._values: list[ResourceVersion] = []
        # Owner id -> the ids of its versions in version order; every appended version joins its owner's list.
        self._versions: dict[int, list[int]] = {}
        # Owner id -> the merge of every logical type refined onto it, and its version count at the last refinement.
        self._refinements: dict[int, tuple[ConcreteType, int]] = {}
        self._nodes: list[AllocOp | KernelCallOp | GraphicsCallOp] = []
        self._current: dict[int, int] = {}
        self._owner_ids: dict[int, int] = {}
        self._owner_objects: dict[int, Any] = {}
        self._inputs: dict[str, int] = {}
        self._outputs: dict[str, int] = {}

    @property
    def values(self) -> tuple[ResourceVersion, ...]:
        return tuple(self._values)

    @property
    def nodes(self) -> tuple[AllocOp | KernelCallOp | GraphicsCallOp, ...]:
        return tuple(self._nodes)

    @property
    def operations(self) -> tuple[KernelCallOp | GraphicsCallOp, ...]:
        return tuple(node for node in self._nodes if isinstance(node, (KernelCallOp, GraphicsCallOp)))

    @property
    def inputs(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self._inputs))

    @property
    def outputs(self) -> Mapping[str, int]:
        return MappingProxyType(dict(self._outputs))

    @property
    def entry_values(self) -> frozenset[int]:
        """Resource versions available before the first Program operation."""

        return frozenset(value.id for value in self._values if value.producer is None)

    def import_input(self, name: str, value: Any) -> None:
        owner = _resource_owner(value)
        if owner is None:
            return
        version = self._define_version(value, producer=None)
        existing = self._inputs.get(name)
        if existing is not None and existing != version:
            raise ValueError(f"Module input {name!r} was imported with inconsistent resource versions")
        self._inputs[name] = version

    def import_control_resource(self, value: GraphControlResource) -> int:
        return self._define_version(value, producer=None)

    def append_alloc(
        self,
        *,
        buffer: GraphBuffer,
        name: str,
        like: GraphBuffer | None = None,
        values: Any = None,
    ) -> AllocOp:
        operation_id = len(self._nodes)
        like_id = None if like is None else self._current_version(like)
        result = self._define_version(buffer, producer=operation_id)
        operation = AllocOp(operation_id, OperationKind.ALLOC, name, like_id, values, result)
        self._nodes.append(operation)
        return operation

    def append_kernel(
        self,
        *,
        name: str,
        kernel: Any,
        bindings: Mapping[str, Any],
        binding_slots: Mapping[str, int],
        parameters: tuple[KernelParameter, ...],
        grid: tuple[int | GraphValueInput, int | GraphValueInput, int | GraphValueInput],
        specializations: tuple[SpecializationAssignment, ...],
        counts: Any = None,
    ) -> KernelCallOp:
        operation_id = len(self._nodes)
        inputs: dict[str, int] = {}
        outputs: dict[str, int] = {}
        counts_version = None
        if counts is not None:
            if _resource_owner(counts) is None:
                raise TypeError("device workgroup counts must be a Program buffer")
            counts_version = self._current_version(counts)
        for parameter in parameters:
            value = bindings[parameter.name]
            owner = _resource_owner(value)
            if owner is None:
                continue
            before = self._current_version(value)
            inputs[parameter.name] = before
            if parameter.access in {"write", "read_write"}:
                if before == counts_version:
                    raise TypeError(
                        f"{name} writes {parameter.name!r}, the buffer its dispatch reads its device workgroup counts "
                        "from"
                    )
                outputs[parameter.name] = self._advance(value, operation_id)
        operation = KernelCallOp(
            operation_id,
            OperationKind.KERNEL_CALL,
            name,
            kernel,
            MappingProxyType(dict(binding_slots)),
            parameters,
            MappingProxyType(inputs),
            MappingProxyType(outputs),
            tuple(DispatchControl.from_value(component) for component in grid),  # type: ignore[arg-type]
            specializations,
            counts_version,
        )
        self._nodes.append(operation)
        return operation

    def append_graphics(
        self,
        *,
        name: str,
        pipeline: Any,
        bindings: Mapping[str, Any],
        binding_slots: Mapping[str, int],
        control_slots: Mapping[str, int],
        parameters: tuple[KernelParameter, ...],
        attachments: tuple[GraphControlResource, ...],
        color_count: int,
        specializations: tuple[SpecializationAssignment, ...],
    ) -> GraphicsCallOp:
        operation_id = len(self._nodes)
        inputs: dict[str, int] = {attachment.name: self._current_version(attachment) for attachment in attachments}
        outputs: dict[str, int] = {
            attachment.name: self._advance(attachment, operation_id) for attachment in attachments
        }
        for parameter in parameters:
            value = bindings[parameter.name]
            owner = _resource_owner(value)
            if owner is None:
                continue
            inputs[parameter.name] = self._current_version(value)
            if parameter.access in {"write", "read_write"}:
                outputs[parameter.name] = self._advance(value, operation_id)
        operation = GraphicsCallOp(
            operation_id,
            OperationKind.GRAPHICS_CALL,
            name,
            pipeline,
            MappingProxyType(dict(binding_slots)),
            MappingProxyType(dict(control_slots)),
            parameters,
            MappingProxyType(inputs),
            MappingProxyType(outputs),
            tuple(attachment.name for attachment in attachments),
            color_count,
            specializations,
        )
        self._nodes.append(operation)
        return operation

    def set_outputs(self, outputs: Mapping[str, Any]) -> None:
        resolved: dict[str, int] = {}
        for path, value in outputs.items():
            if _resource_owner(value) is not None:
                resolved[path] = self._current_version(value)
        # Without outputs, the Program's only effects are its writes to resources the caller passed in.
        entry_owners = {self._values[value].owner for value in self.entry_values}
        if not resolved and not any(
            value.producer is not None and value.owner in entry_owners for value in self._values
        ):
            raise ValueError("Module.forward() must return a Program buffer or write one of its inputs")
        self._outputs = resolved
        self._validate()

    def owner_id(self, value: Any) -> int:
        owner = _resource_owner(value)
        if owner is None or id(owner) not in self._owner_ids:
            raise ValueError("resource is not present in this Program graph")
        return self._owner_ids[id(owner)]

    def refine_logical_type(self, value_id: int, logical: ConcreteType) -> None:
        """Attach compiler-resolved type information to every version of one owner."""

        if value_id < 0 or value_id >= len(self._values):
            raise ValueError(f"Program value {value_id} is not present in this graph")
        owner = self._values[value_id].owner
        versions = self._versions[owner]
        # Merging is associative and commutative, so a refinement that leaves the merge of the owner's refinements
        # unchanged changes no version it was applied to. A version defined since then has not seen them.
        previous = self._refinements.get(owner)
        merged = _merge_logical_resource_type(previous[0] if previous else None, logical)
        if previous is not None and previous == (merged, len(versions)):
            return
        self._refinements[owner] = (merged, len(versions))
        for index in versions:
            value = self._values[index]
            resource_type = ResourceType(
                value.type.shape,
                value.type.dtype,
                _merge_logical_resource_type(value.type.logical, logical),
            )
            self._values[index] = ResourceVersion(
                value.id,
                value.owner,
                value.version,
                resource_type,
                value.producer,
            )

    def _owner(self, value: Any) -> int:
        owner = _resource_owner(value)
        assert owner is not None
        identity = id(owner)
        owner_id = self._owner_ids.get(identity)
        if owner_id is None:
            owner_id = len(self._owner_ids)
            self._owner_ids[identity] = owner_id
            self._owner_objects[identity] = owner
        elif self._owner_objects[identity] is not owner:
            raise RuntimeError("Python resource identity collision during Program capture")
        return owner_id

    def _define_version(self, value: Any, *, producer: int | None) -> int:
        owner_id = self._owner(value)
        existing = self._current.get(owner_id)
        if existing is not None:
            return existing
        value_id = len(self._values)
        self._values.append(ResourceVersion(value_id, owner_id, 0, _resource_type(value), producer))
        self._versions[owner_id] = [value_id]
        self._current[owner_id] = value_id
        return value_id

    def _current_version(self, value: Any) -> int:
        owner_id = self._owner(value)
        existing = self._current.get(owner_id)
        if existing is None:
            raise ValueError("resource version is not defined in this Program graph")
        return existing

    def _advance(self, value: Any, producer: int) -> int:
        previous = self._values[self._current_version(value)]
        value_id = len(self._values)
        self._values.append(
            ResourceVersion(
                value_id,
                previous.owner,
                previous.version + 1,
                _resource_type(value),
                producer,
            )
        )
        self._versions[previous.owner].append(value_id)
        self._current[previous.owner] = value_id
        return value_id

    def _validate(self) -> None:
        versions: dict[int, list[int]] = {}
        for value in self._values:
            versions.setdefault(value.owner, []).append(value.id)
        if versions != self._versions or any(
            self._values[index].version != version for owned in versions.values() for version, index in enumerate(owned)
        ):
            raise ValueError("Program graph owner versions are inconsistent with its values")
        produced: set[int] = set(self.entry_values)
        declared_results: set[int] = set()
        for node in self._nodes:
            if isinstance(node, AllocOp):
                if node.like is not None and node.like not in produced:
                    raise ValueError(f"AllocOp {node.name!r} copies an unavailable resource version")
                results = (node.result,)
            else:
                read = list(node.inputs.values())
                if isinstance(node, KernelCallOp) and node.counts is not None:
                    read.append(node.counts)
                if any(value not in produced for value in read):
                    raise ValueError(f"{type(node).__name__} {node.name!r} consumes an unavailable resource version")
                results = tuple(node.outputs.values())
            if any(result in produced or result in declared_results for result in results):
                raise ValueError(f"{type(node).__name__} {node.name!r} redefines a resource version")
            if any(self._values[result].producer != node.id for result in results):
                raise ValueError(f"{type(node).__name__} {node.name!r} has an inconsistent resource producer")
            declared_results.update(results)
            produced.update(results)
        internal_values = {value.id for value in self._values if value.producer is not None}
        if internal_values != declared_results:
            raise ValueError("Program graph contains an internal resource version without exactly one defining result")
        if any(value not in self.entry_values for value in self._inputs.values()):
            raise ValueError("Module input must refer to an entry resource version")
        if any(value not in produced for value in self._outputs.values()):
            raise ValueError("Module output refers to an unavailable resource version")


__all__ = [
    "AllocOp",
    "DispatchControl",
    "DispatchControlKind",
    "GraphBuffer",
    "GraphControlInput",
    "GraphControlResource",
    "GraphResourceInput",
    "GraphValueInput",
    "GraphicsCallOp",
    "KernelCallOp",
    "KernelParameter",
    "OperationGraph",
    "OperationKind",
    "ProgramControlDescriptor",
    "ResourceType",
    "ResourceVersion",
]
