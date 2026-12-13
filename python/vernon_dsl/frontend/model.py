from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..language.scalar_types import ALL_SCALAR_TYPES, INTEGER_SCALARS

# The most axes of a Host TensorStorage; VernonRuntime's VERNON_HOST_STORAGE_MAX_RANK.
HOST_STORAGE_MAX_RANK = 8
# The elements a Host TensorStorage holds: those a Python `vd.TensorStorage` does, f16 aside, so Python mode runs over
# the same type.
HOST_STORAGE_ELEMENTS = frozenset({"bool", "i32", "u32", "f32", "f64"})


@dataclass(frozen=True)
class SourceType:
    spelling: str


@dataclass(frozen=True)
class LiteralType:
    category: str
    value: int | float


@dataclass(frozen=True)
class ConcreteType:
    kind: str
    name: str
    arguments: tuple["ConcreteType | tuple[int | str, ...] | int | str", ...] = ()

    def __post_init__(self) -> None:
        if self.kind != "tensor" or not self.arguments:
            return
        element = self.arguments[0]
        if not isinstance(element, ConcreteType) or element.kind != "tensor":
            return
        # Tensor nesting is logical shape composition. Structs remain nominal
        # because only an immediately nested Tensor is flattened here.
        object.__setattr__(
            self,
            "arguments",
            (element.arguments[0], *self.arguments[1:], *element.arguments[1:]),
        )

    @property
    def mlir(self) -> str:
        if self.kind == "scalar":
            return ALL_SCALAR_TYPES[self.name].mlir
        if self.kind == "handle":
            return "i64"
        if self.kind == "enum":
            return "i32"
        if self.kind in {"str", "list", "dict", "variant"}:
            raise ValueError(f"{self.spelling} is a Host type and has no device IR type")
        if self.kind == "index":
            return "index"
        if self.kind == "void":
            return "none"
        if self.kind == "tensor":
            element = self.arguments[0]
            assert isinstance(element, ConcreteType)
            if element.kind != "scalar":
                shape = ", ".join(str(value) for value in self.arguments[1:])
                return f"!vernon.tensor<{element.mlir}, [{shape}]>"
            dimensions = "x".join(str(value) for value in self.arguments[1:])
            return f"tensor<{dimensions + 'x' if dimensions else ''}{element.mlir}>"
        if self.kind == "tuple":
            elements = self.arguments
            assert all(isinstance(element, ConcreteType) for element in elements)
            return f"tuple<{', '.join(element.mlir for element in elements if isinstance(element, ConcreteType))}>"
        if self.kind == "struct":
            return f'!vernon.struct<"{self.name}">'
        if self.kind == "tensor_view_abi":
            element, shape, access, address_space = self.arguments
            assert isinstance(element, ConcreteType)
            assert isinstance(shape, tuple)
            dimensions = ", ".join(str(-1 if extent == "?" else extent) for extent in shape)
            return f'!vernon.tensor_view<{element.mlir}, [{dimensions}], "{access}", "{address_space}">'
        if self.kind == "tensor_storage":
            raise ValueError("TensorStorage is host-runtime only and has no device IR type")
        if self.kind == "tensor_view":
            element, shape, access, address_space = self.arguments
            assert isinstance(element, ConcreteType)
            assert isinstance(shape, tuple)
            dimensions = ", ".join(str(-1 if extent == "?" else extent) for extent in shape)
            return f'!vernon.tensor_view<{element.mlir}, [{dimensions}], "{access}", "{address_space}">'
        if self.kind == "texture":
            dimension, element, format_name, access = self.arguments
            assert isinstance(element, ConcreteType)
            return f'!vernon.texture<"{dimension}", {element.mlir}, "{format_name}", "{access}">'
        if self.kind == "sampler":
            return "!vernon.sampler"
        raise AssertionError(f"unknown type kind {self.kind}")

    @property
    def spelling(self) -> str:
        """The type as a DSL annotation writes it. Diagnostics name types this way, because MLIR integers are
        signless and `mlir` spells i32 and u32 alike."""

        def shape(extents: Iterable[object]) -> str:
            names = ["dyn" if extent == "?" else str(extent) for extent in extents]
            return f"({names[0]},)" if len(names) == 1 else f"({', '.join(names)})"

        def element_spelling(value: object) -> str:
            assert isinstance(value, ConcreteType)
            return value.spelling

        if self.kind in {"scalar", "struct", "handle", "enum", "variant"}:
            return self.name
        if self.kind == "str":
            return "str"
        if self.kind == "list":
            return f"list[{element_spelling(self.arguments[0])}]"
        if self.kind == "dict":
            return f"dict[{element_spelling(self.arguments[0])}, {element_spelling(self.arguments[1])}]"
        if self.kind == "optional":
            return f"Optional[{element_spelling(self.arguments[0])}]"
        if self.kind == "none":
            return "None"
        if self.kind == "host_error":
            return "HostError"
        if self.kind == "index":
            return "index"
        if self.kind == "void":
            return "None"
        if self.kind == "tensor":
            return f"Tensor[{element_spelling(self.arguments[0])}, {shape(self.arguments[1:])}]"
        if self.kind == "tuple":
            return f"Tuple[{', '.join(element_spelling(element) for element in self.arguments)}]"
        if self.kind in {"tensor_view", "tensor_view_abi"}:
            element, extents, access, _ = self.arguments
            assert isinstance(extents, tuple)
            return f"TensorView[{element_spelling(element)}, {shape(extents)}, {access}]"
        if self.kind == "storage":
            element, extents = self.arguments
            assert isinstance(extents, tuple)
            return f"TensorStorage[{element_spelling(element)}, {shape(extents)}]"
        if self.kind == "tensor_storage":
            if len(self.arguments) == 1:
                return f"TensorStorage[{element_spelling(self.arguments[0])}]"
            element, extents, access = self.arguments
            assert isinstance(extents, tuple)
            return f"TensorStorage[{element_spelling(element)}, {shape(extents)}, {access}]"
        if self.kind == "texture":
            dimension, element, format_name, access = self.arguments
            if access == "sampled":
                return f"Texture[{dimension}, {element_spelling(element)}]"
            return f"Texture[{dimension}, {format_name}, {access}]"
        if self.kind == "sampler":
            return "Sampler"
        raise AssertionError(f"unknown type kind {self.kind}")

    @property
    def is_float(self) -> bool:
        if self.kind == "scalar":
            return self.name.startswith("f")
        return self.kind == "tensor" and isinstance(self.arguments[0], ConcreteType) and self.arguments[0].is_float

    @property
    def is_integer(self) -> bool:
        if self.kind == "index":
            return True
        if self.kind == "scalar":
            return self.name in INTEGER_SCALARS
        return self.kind == "tensor" and isinstance(self.arguments[0], ConcreteType) and self.arguments[0].is_integer


class SemanticCategory(Enum):
    VALUE = "value"
    STORAGE = "storage"
    RESOURCE = "resource"


def semantic_category(value_type: ConcreteType) -> SemanticCategory | None:
    if value_type.kind in {"scalar", "tensor", "tuple", "struct"}:
        return SemanticCategory.VALUE
    if value_type.kind in {"tensor_storage", "tensor_view"}:
        return SemanticCategory.STORAGE
    if value_type.kind in {"texture", "sampler"}:
        return SemanticCategory.RESOURCE
    return None


def variant_member_label(member: ConcreteType) -> str:
    """Canonical reflection and JSON arm label for one member of a named tagged union."""
    if member.kind in {"scalar", "str", "struct", "enum", "handle", "variant"}:
        return member.name
    return member.spelling


def is_abi_stable_value(
    value_type: ConcreteType,
    struct_fields: Callable[[str], tuple[ConcreteType, ...]] | None = None,
    active_structs: frozenset[str] = frozenset(),
) -> bool:
    """Return whether a type has a finite, deterministic Value ABI."""
    if value_type.kind in {"scalar", "handle", "enum"}:
        return True
    if value_type.kind == "variant":
        owning = getattr(struct_fields, "owning_variants", frozenset()) if struct_fields is not None else frozenset()
        return value_type.name not in owning
    if value_type.kind == "tensor":
        element = value_type.arguments[0] if value_type.arguments else None
        return isinstance(element, ConcreteType) and is_abi_stable_value(element, struct_fields, active_structs)
    if value_type.kind == "tuple":
        return all(
            isinstance(element, ConcreteType) and is_abi_stable_value(element, struct_fields, active_structs)
            for element in value_type.arguments
        )
    if value_type.kind == "struct":
        if struct_fields is None:
            # Nominal declarations are resolved after all Struct bodies are collected.
            return True
        if value_type.name in active_structs:
            return False
        nested = active_structs | {value_type.name}
        return all(is_abi_stable_value(field, struct_fields, nested) for field in struct_fields(value_type.name))
    return False


class AccessMode(Enum):
    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"


@dataclass(frozen=True)
class TypedExpression:
    source: ast.expr
    type: ConcreteType
    operation: str | None = None
    operand_types: tuple[ConcreteType, ...] = ()
    access: AccessMode = AccessMode.READ


@dataclass(frozen=True)
class InterfaceMetadata:
    kind: str
    arguments: tuple[int | str, ...]


@dataclass(frozen=True)
class TypedParameter:
    name: str
    type: ConcreteType
    access: AccessMode = AccessMode.READ
    interface: tuple[InterfaceMetadata, ...] = ()

    @property
    def builtin(self) -> str | None:
        values = tuple(str(item.arguments[0]) for item in self.interface if item.kind == "builtin" and item.arguments)
        if not values:
            return None
        if len(values) != 1:
            raise ValueError(f"typed parameter '{self.name}' has multiple builtin interfaces")
        return values[0]


class Effect(Enum):
    PURE = "pure"
    READ = "read"
    WRITE = "write"


class StorageEffectKind(Enum):
    READ = "read"
    WRITE = "write"


class StorageRegionKind(Enum):
    ELEMENT = "element"
    UNKNOWN = "unknown"


class StorageOwnerKind(Enum):
    PARAMETER = "parameter"
    WORKGROUP_LOCAL = "workgroup_local"


@dataclass(frozen=True)
class StorageOwner:
    kind: StorageOwnerKind
    name: str


@dataclass(frozen=True)
class StorageRegion:
    kind: StorageRegionKind
    indices: tuple[int, ...] = ()

    def overlaps(self, other: "StorageRegion") -> bool:
        if self.kind is StorageRegionKind.UNKNOWN or other.kind is StorageRegionKind.UNKNOWN:
            return True
        return self.indices == other.indices


@dataclass(frozen=True)
class StorageEffect:
    kind: StorageEffectKind
    owner: StorageOwner
    region: StorageRegion
    atomic: bool = False


@dataclass(frozen=True)
class ResourceEffect:
    operation: str
    owner: str
    stages: frozenset[str]
    has_lod: bool
    # "implicit" or "explicit" for texture_sample and texture_sample_bias; None for operations that read no sampler.
    sampler_mode: str | None


class MemoryOrdering(Enum):
    RELAXED = "relaxed"
    ACQUIRE = "acquire"
    RELEASE = "release"
    ACQUIRE_RELEASE = "acquire_release"
    SEQUENTIAL = "sequential"


class EffectScope(Enum):
    INVOCATION = "invocation"
    WORKGROUP = "workgroup"
    DEVICE = "device"


@dataclass(frozen=True)
class AtomicEffect:
    operation: str
    owner: StorageOwner
    region: StorageRegion
    ordering: MemoryOrdering
    scope: EffectScope


@dataclass(frozen=True)
class BarrierEffect:
    ordering: MemoryOrdering
    scope: EffectScope


@dataclass(frozen=True)
class FragmentDiscardEffect:
    """The statement may terminate its fragment invocation; it propagates to callers so that only fragment entries
    may reach it."""


TypedEffect = StorageEffect | ResourceEffect | AtomicEffect | BarrierEffect | FragmentDiscardEffect


def resource_sampler_modes(effects: Iterable[TypedEffect]) -> tuple[dict[str, str], ResourceEffect | None]:
    """The sampler mode of each sampled texture, and the first effect whose mode contradicts an earlier one."""
    modes: dict[str, str] = {}
    for effect in effects:
        if not isinstance(effect, ResourceEffect) or effect.sampler_mode is None:
            continue
        if modes.setdefault(effect.owner, effect.sampler_mode) != effect.sampler_mode:
            return modes, effect
    return modes, None


class Termination(Enum):
    FALLTHROUGH = "fallthrough"
    BREAK = "break"
    CONTINUE = "continue"
    RETURN = "return"
    DISCARD = "discard"


@dataclass(frozen=True)
class LValue:
    kind: str
    name: str
    type: ConcreteType
    access: AccessMode = AccessMode.READ_WRITE


@dataclass(frozen=True)
class BranchMerge:
    name: str
    type: ConcreteType


@dataclass(frozen=True)
class StorageActivitySummary:
    readable_roots: frozenset[str]
    writable_roots: frozenset[str]
    output_dependencies: tuple[tuple[str, frozenset[str]], ...]

    def dependencies_for(self, output: str) -> frozenset[str]:
        return dict(self.output_dependencies).get(output, frozenset())


@dataclass(frozen=True)
class TypedStatement:
    source: ast.stmt
    termination: Termination
    effects: tuple[TypedEffect, ...] = ()
    expressions: tuple[TypedExpression, ...] = ()
    lvalues: tuple[LValue, ...] = ()
    branch_merges: tuple[BranchMerge, ...] = ()
    children: tuple["TypedStatement", ...] = ()
    loop_depth: int = 0
    return_type: ConcreteType | None = None

    @property
    def effect(self) -> Effect:
        nested_effects = self._nested_effects()
        storage_effects = tuple(effect for effect in nested_effects if isinstance(effect, StorageEffect))
        if any(effect.kind is StorageEffectKind.WRITE for effect in storage_effects) or any(
            isinstance(effect, (AtomicEffect, BarrierEffect, FragmentDiscardEffect)) for effect in nested_effects
        ):
            return Effect.WRITE
        if any(effect.kind is StorageEffectKind.READ for effect in storage_effects):
            return Effect.READ
        if any(isinstance(effect, ResourceEffect) for effect in nested_effects):
            return Effect.READ
        return Effect.PURE

    def _nested_effects(self) -> tuple[TypedEffect, ...]:
        return (
            *self.effects,
            *(effect for child in self.children for effect in child._nested_effects()),
        )

    def _nested_storage_effects(self) -> tuple[StorageEffect, ...]:
        return tuple(effect for effect in self._nested_effects() if isinstance(effect, StorageEffect))


@dataclass(frozen=True)
class TypedFunctionInstance:
    qualified_name: str
    symbol: str
    argument_types: tuple[ConcreteType, ...]
    result_type: ConcreteType | None
    enabled_features: tuple[str, ...]
    source: ast.FunctionDef
    body: tuple[TypedStatement, ...] = ()
    parameters: tuple[TypedParameter, ...] = ()
    effects: tuple[TypedEffect, ...] = ()
    storage_activity: StorageActivitySummary | None = None

    @property
    def specialization_key(
        self,
    ) -> tuple[str, tuple[ConcreteType, ...], tuple[str, ...]]:
        return self.qualified_name, self.argument_types, self.enabled_features


SemanticType = SourceType | LiteralType | ConcreteType
SemanticValue = (
    SemanticType
    | AtomicEffect
    | BarrierEffect
    | EffectScope
    | InterfaceMetadata
    | MemoryOrdering
    | TypedExpression
    | TypedParameter
    | StorageOwner
    | StorageOwnerKind
    | StorageRegion
    | StorageEffect
    | TypedEffect
    | LValue
    | BranchMerge
    | StorageActivitySummary
    | TypedStatement
    | TypedFunctionInstance
    | Any
)
