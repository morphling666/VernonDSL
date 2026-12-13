from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

from ..language.scalar_types import can_implicitly_convert, common_scalar
from .model import ConcreteType, LiteralType
from .tensor_shapes import broadcast_shape

InferenceType: TypeAlias = ConcreteType | LiteralType
VariantMemberLookup: TypeAlias = Callable[[str], tuple[ConcreteType, ...]]


def resolve_variant_member(
    value_type: InferenceType,
    target_variant: str,
    variant_members: VariantMemberLookup | None,
) -> ConcreteType | None:
    """Returns the unique member type of `target_variant` that `value_type` upcasts into, or `None`."""
    if variant_members is None:
        return None
    members = variant_members(target_variant)
    if isinstance(value_type, ConcreteType):
        return value_type if value_type in members else None
    default = default_type(value_type)
    if default in members:
        return default
    matches = [
        member
        for member in members
        if member.kind == "scalar"
        and (
            (value_type.category == "integer" and member.is_integer)
            or (value_type.category == "floating" and member.is_floating)
        )
    ]
    return matches[0] if len(matches) == 1 else None


def scalar(name: str) -> ConcreteType:
    return ConcreteType("scalar", name)


def literal(value: bool | int | float) -> InferenceType:
    if isinstance(value, bool):
        return scalar("bool")
    if isinstance(value, int):
        return LiteralType("integer", value)
    return LiteralType("floating", value)


def default_type(value_type: InferenceType) -> ConcreteType:
    if isinstance(value_type, ConcreteType):
        return value_type
    return scalar("i32" if value_type.category == "integer" else "f32")


def contextualize(value_type: InferenceType, expected: ConcreteType | None) -> ConcreteType:
    if isinstance(value_type, ConcreteType):
        return value_type
    if expected is not None and expected.kind == "optional":
        inner = expected.arguments[0]
        assert isinstance(inner, ConcreteType)
        expected = inner
    if expected is None or expected.kind != "scalar" or expected.name == "bool":
        return default_type(value_type)
    if value_type.category == "floating" and not expected.is_float:
        return default_type(value_type)
    if value_type.category == "integer" and not (expected.is_integer or expected.is_float):
        return default_type(value_type)
    return expected


def element_type(value_type: InferenceType) -> InferenceType:
    if isinstance(value_type, ConcreteType) and value_type.kind == "tensor":
        element = value_type.arguments[0]
        assert isinstance(element, ConcreteType)
        return element
    return value_type


def common_type(
    left: InferenceType,
    right: InferenceType,
    *,
    division: bool = False,
    variant_members: VariantMemberLookup | None = None,
) -> InferenceType | None:
    if isinstance(left, ConcreteType) and left.kind == "none":
        if isinstance(right, ConcreteType) and right.kind == "none":
            return left
        if isinstance(right, ConcreteType) and right.kind == "optional":
            return right
        concrete = default_type(right)
        if concrete.kind in {"void", "list", "dict", "storage"}:
            return None
        return ConcreteType("optional", "Optional", (concrete,))
    if isinstance(right, ConcreteType) and right.kind == "none":
        if isinstance(left, ConcreteType) and left.kind == "optional":
            return left
        concrete = default_type(left)
        if concrete.kind in {"void", "list", "dict", "storage"}:
            return None
        return ConcreteType("optional", "Optional", (concrete,))
    if isinstance(left, ConcreteType) and left.kind == "optional":
        left_inner = left.arguments[0]
        assert isinstance(left_inner, ConcreteType)
        right_inner: InferenceType = (
            right.arguments[0]  # type: ignore[assignment]
            if isinstance(right, ConcreteType) and right.kind == "optional"
            else right
        )
        merged = common_type(left_inner, right_inner, division=division, variant_members=variant_members)
        if merged is None:
            return None
        return ConcreteType("optional", "Optional", (default_type(merged),))
    if isinstance(right, ConcreteType) and right.kind == "optional":
        right_inner2 = right.arguments[0]
        assert isinstance(right_inner2, ConcreteType)
        merged = common_type(left, right_inner2, division=division, variant_members=variant_members)
        if merged is None:
            return None
        return ConcreteType("optional", "Optional", (default_type(merged),))
    if (
        isinstance(left, ConcreteType)
        and left.kind == "variant"
        and can_convert(right, left, variant_members=variant_members)
    ):
        return left
    if (
        isinstance(right, ConcreteType)
        and right.kind == "variant"
        and can_convert(left, right, variant_members=variant_members)
    ):
        return right

    if isinstance(left, LiteralType) and isinstance(right, LiteralType):
        if division or "floating" in {left.category, right.category}:
            return LiteralType("floating", 0.0)
        return LiteralType("integer", 0)

    if isinstance(left, LiteralType):
        right_element = element_type(right)
        expected = right_element if isinstance(right_element, ConcreteType) else None
        left = contextualize(left, expected)
    if isinstance(right, LiteralType):
        left_element = element_type(left)
        expected = left_element if isinstance(left_element, ConcreteType) else None
        right = contextualize(right, expected)

    assert isinstance(left, ConcreteType)
    assert isinstance(right, ConcreteType)
    if left.kind not in {"scalar", "tensor"} or right.kind not in {"scalar", "tensor"}:
        return left if left == right else None
    shape: tuple[int, ...] = ()
    if left.kind == "tensor" and right.kind == "tensor":
        broadcast = broadcast_shape(left.arguments[1:], right.arguments[1:])
        if broadcast is None:
            return None
        shape = broadcast
    elif left.kind == "tensor":
        shape = left.arguments[1:]
    elif right.kind == "tensor":
        shape = right.arguments[1:]
    left_element = element_type(left)
    right_element = element_type(right)
    assert isinstance(left_element, ConcreteType)
    assert isinstance(right_element, ConcreteType)
    if left_element.kind != "scalar" or right_element.kind != "scalar":
        return None
    name = common_scalar(left_element.name, right_element.name, true_division=division)
    if name is None:
        return None
    element = scalar(name)
    return ConcreteType("tensor", "Tensor", (element, *shape)) if shape else element


def can_convert(
    value_type: InferenceType,
    target: ConcreteType,
    *,
    variant_members: VariantMemberLookup | None = None,
) -> bool:
    if target.kind == "optional":
        inner = target.arguments[0]
        assert isinstance(inner, ConcreteType)
        if isinstance(value_type, ConcreteType) and value_type.kind == "none":
            return True
        if isinstance(value_type, ConcreteType) and value_type.kind == "optional":
            src_inner = value_type.arguments[0]
            assert isinstance(src_inner, ConcreteType)
            return can_convert(src_inner, inner, variant_members=variant_members)
        return can_convert(value_type, inner, variant_members=variant_members)
    if target.kind == "variant" and variant_members is not None:
        if value_type == target:
            return True
        if isinstance(value_type, ConcreteType) and value_type.kind == "variant":
            sub = variant_members(value_type.name)
            sup = variant_members(target.name)
            return bool(sub) and all(member in sup for member in sub)
        return resolve_variant_member(value_type, target.name, variant_members) is not None
    source = contextualize(value_type, target)
    if source == target:
        return True
    if source.kind != target.kind:
        return False
    if source.kind == "storage":
        # A storage of known extents is also one of dyn extents; the other direction would need a run-time check.
        (source_element, source_shape), (target_element, target_shape) = source.arguments, target.arguments
        assert isinstance(source_shape, tuple) and isinstance(target_shape, tuple)
        return (
            source_element == target_element
            and len(source_shape) == len(target_shape)
            and all(wanted in {"?", given} for given, wanted in zip(source_shape, target_shape, strict=True))
        )
    if source.kind == "tuple":
        return len(source.arguments) == len(target.arguments) and all(
            isinstance(source_element, ConcreteType)
            and isinstance(target_element, ConcreteType)
            and can_convert(source_element, target_element, variant_members=variant_members)
            for source_element, target_element in zip(source.arguments, target.arguments, strict=True)
        )
    if source.kind == "tensor" and source.arguments[1:] != target.arguments[1:]:
        return False
    source_element = element_type(source)
    target_element = element_type(target)
    return (
        isinstance(source_element, ConcreteType)
        and isinstance(target_element, ConcreteType)
        and source_element.kind == "scalar"
        and target_element.kind == "scalar"
        and can_implicitly_convert(source_element.name, target_element.name)
    )


def describe(value_type: InferenceType) -> str:
    if isinstance(value_type, ConcreteType):
        return value_type.spelling
    return f"{value_type.category} literal"
