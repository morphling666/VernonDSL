from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Protocol

from .._formats import TEXTURE_FORMATS_BY_NAME
from ..language.ast_utils import dotted_name, subscript_items
from ..language.scalar_types import HOST_SCALAR_TYPES, SCALAR_ALIASES, SCALAR_TYPES
from ..types import Interpolation
from .model import (
    HOST_STORAGE_MAX_RANK,
    ConcreteType,
    InterfaceMetadata,
    is_abi_stable_value,
    semantic_category,
)
from .texture_dimensions import STORAGE_TEXTURE_DIMENSIONS, TEXTURE_DIMENSIONS, dimension_list


def _unwrap_annotated_expr(node: ast.expr) -> ast.expr:
    if isinstance(node, ast.Subscript) and (dotted_name(node.value) or "").split(".")[-1] == "Annotated":
        if isinstance(node.slice, ast.Tuple) and node.slice.elts:
            return node.slice.elts[0]
        return node.slice
    return node


def split_union_operands(node: ast.expr) -> list[ast.expr] | None:
    """Returns the top-level member expressions of `A | B` or `Union[A, B]` (unwrapping `Annotated`), or `None`."""
    inner = _unwrap_annotated_expr(node)
    if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.BitOr):
        parts: list[ast.expr] = []

        def collect_bitor(expr: ast.expr) -> None:
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
                collect_bitor(expr.left)
                collect_bitor(expr.right)
            else:
                parts.append(expr)

        collect_bitor(inner)
        return parts
    if isinstance(inner, ast.Subscript) and (dotted_name(inner.value) or "").split(".")[-1] == "Union":
        if isinstance(inner.slice, ast.Tuple):
            return list(inner.slice.elts)
        return [inner.slice]
    return None


def extract_union_alias(node: ast.stmt) -> tuple[str, ast.expr] | None:
    """Recognizes a top-level named tagged union alias (`Name = A | B`, `Name: TypeAlias = A | B`,
    `Union[A, B]`, or `Annotated[A | B, ...]`), excluding `Optional[T]` / `T | None`."""

    def is_none(expr: ast.expr) -> bool:
        return (isinstance(expr, ast.Constant) and expr.value is None) or (
            isinstance(expr, ast.Name) and expr.id == "None"
        )

    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
        if (dotted_name(node.annotation) or "").split(".")[-1] != "TypeAlias":
            return None
        operands = split_union_operands(node.value)
        if operands is None:
            return None
        non_none = [item for item in operands if not is_none(item)]
        return (node.target.id, node.value) if len(non_none) >= 2 else None
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        operands = split_union_operands(node.value)
        if operands is None:
            return None
        non_none = [item for item in operands if not is_none(item)]
        if len(non_none) < 2:
            return None
        if not all(isinstance(item, (ast.Name, ast.Attribute, ast.Subscript)) for item in non_none):
            return None
        return node.targets[0].id, node.value
    return None


class TypeContext(Protocol):
    structs: dict[str, object]

    def error(self, node: ast.AST, message: str) -> Exception: ...


@dataclass(frozen=True)
class AnnotatedType:
    type: ConcreteType
    metadata: tuple[InterfaceMetadata, ...] = ()


class TypeParser:
    def __init__(self, context: TypeContext, *, host: bool = False):
        self.context = context
        # Host parsing also names opaque handles, 64-bit integers, str, and list; device code rejects all three.
        self.host = host

    def parse(self, node: ast.AST) -> AnnotatedType:
        if isinstance(node, ast.Constant) and node.value is None:
            raise self.context.error(node, "None is only valid as a function return annotation")
        if isinstance(node, ast.Subscript) and (dotted_name(node.value) or "").split(".")[-1] == "Annotated":
            items = subscript_items(node)
            if len(items) < 2:
                raise self.context.error(node, "Annotated requires a type and at least one metadata item")
            return AnnotatedType(
                self.parse_type(items[0]),
                tuple(self._metadata(item) for item in items[1:]),
            )
        return AnnotatedType(self.parse_type(node))

    def parse_type(self, node: ast.AST) -> ConcreteType:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            if not self.host:
                raise self.context.error(node, "union types are Host-only; device code cannot use them")
            left_none = isinstance(node.left, ast.Constant) and node.left.value is None
            right_none = isinstance(node.right, ast.Constant) and node.right.value is None
            if left_none == right_none:
                raise self.context.error(
                    node,
                    "anonymous union types require a named top-level alias (e.g. Name: TypeAlias = A | B); "
                    "inline '|' is supported only for T | None (Optional[T])",
                )
            inner = self.parse_type(node.right if left_none else node.left)
            if inner.kind == "optional":
                raise self.context.error(node, "nested Optional is not supported")
            return ConcreteType("optional", "Optional", (inner,))
        type_name = (dotted_name(node) or "").split(".")[-1]
        type_name = SCALAR_ALIASES.get(type_name, type_name)
        if type_name in SCALAR_TYPES:
            return ConcreteType("scalar", type_name)
        if type_name in HOST_SCALAR_TYPES or type_name == "str":
            if not self.host:
                raise self.context.error(node, f"'{type_name}' is a Host-only type; device code cannot use it")
            return ConcreteType("scalar", type_name) if type_name != "str" else ConcreteType("str", "str")
        if type_name in getattr(self.context, "handles", ()):
            if not self.host:
                raise self.context.error(node, f"handle '{type_name}' is a Host-only type; device code cannot use it")
            return ConcreteType("handle", type_name)
        if type_name in getattr(self.context, "enums", ()):
            if not self.host:
                raise self.context.error(node, f"enum '{type_name}' is a Host-only type; device code cannot use it")
            return ConcreteType("enum", type_name)
        if type_name in getattr(self.context, "variants", ()):
            if not self.host:
                raise self.context.error(
                    node, f"variant '{type_name}' is currently Host-only; device code cannot use it"
                )
            return ConcreteType("variant", type_name)
        if type_name in self.context.structs:
            return ConcreteType("struct", type_name)
        if type_name == "Sampler":
            return ConcreteType("sampler", "Sampler")
        if not isinstance(node, ast.Subscript):
            raise self.context.error(node, f"unknown DSL type '{type_name or ast.dump(node)}'")

        constructor = (dotted_name(node.value) or "").split(".")[-1]
        items = subscript_items(node)
        if constructor == "Optional":
            if not self.host:
                raise self.context.error(node, "'Optional' is a Host-only type; device code cannot use it")
            if len(items) != 1:
                raise self.context.error(node, "Optional takes one type argument")
            inner = self.parse_type(items[0])
            if inner.kind == "optional":
                raise self.context.error(node, "nested Optional is not supported")
            return ConcreteType("optional", "Optional", (inner,))
        if constructor == "Union":
            if not self.host:
                raise self.context.error(node, "union types are Host-only; device code cannot use them")
            non_none = [item for item in items if not (isinstance(item, ast.Constant) and item.value is None)]
            if len(items) == 2 and len(non_none) == 1:
                inner = self.parse_type(non_none[0])
                if inner.kind == "optional":
                    raise self.context.error(node, "nested Optional is not supported")
                return ConcreteType("optional", "Optional", (inner,))
            raise self.context.error(
                node,
                "anonymous union types require a named top-level alias (e.g. Name: TypeAlias = A | B); "
                "inline Union is supported only for Optional[T]",
            )
        if constructor == "list" and dotted_name(node.value) == "list":
            if not self.host:
                raise self.context.error(node, "'list' is a Host-only type; device code cannot use it")
            if len(items) != 1:
                raise self.context.error(node, "list takes one element type")
            return ConcreteType("list", "list", (self.parse_type(items[0]),))
        if constructor == "dict" and dotted_name(node.value) == "dict":
            if not self.host:
                raise self.context.error(node, "'dict' is a Host-only type; device code cannot use it")
            if len(items) != 2:
                raise self.context.error(node, "dict takes a key type and a value type")
            return ConcreteType("dict", "dict", (self.parse_type(items[0]), self.parse_type(items[1])))
        if constructor == "Tensor":
            if len(items) < 2:
                raise self.context.error(node, "Tensor requires an element type and shape")
            element = self.parse_type(items[0])
            shape_nodes = items[1].elts if len(items) == 2 and isinstance(items[1], ast.Tuple) else items[1:]
            shape = tuple(self._positive_int(item, "tensor dimension") for item in shape_nodes)
            return self._tensor_type(items[0], element, shape)
        if constructor in {"Vector", "Matrix"}:
            rank = 1 if constructor == "Vector" else 2
            if len(items) != rank + 1:
                raise self.context.error(
                    node,
                    f"{constructor} requires an element type followed by {rank} dimension(s)",
                )
            element = self.parse_type(items[0])
            shape = tuple(self._positive_int(item, f"{constructor} dimension") for item in items[1:])
            return self._tensor_type(items[0], element, shape)
        if constructor == "Tuple":
            elements = tuple(self.parse_type(item) for item in items)
            if any(not is_abi_stable_value(element) for element in elements):
                raise self.context.error(node, "Tuple elements must be ABI-stable Values")
            return ConcreteType("tuple", "Tuple", elements)
        if constructor == "TensorStorage" and self.host:
            # A Host storage owns its elements, so it has no access mode; its rank is static and each extent is
            # a size or dyn. Elements must be Pure SSA Values (excluding f16).
            if len(items) != 2 or not isinstance(items[1], ast.Tuple) or not items[1].elts:
                raise self.context.error(
                    node, "a Host TensorStorage takes an element type and a shape, as in TensorStorage[f32, (dyn, 4)]"
                )
            element = self.parse_type(items[0])
            if element.kind not in {"scalar", "enum", "struct", "tuple", "tensor"} or (
                element.kind == "scalar" and element.name == "f16"
            ):
                raise self.context.error(
                    items[0],
                    f"Host TensorStorage elements must be Pure SSA Values (excluding f16); {element.spelling} is not one",
                )
            if len(items[1].elts) > HOST_STORAGE_MAX_RANK:
                raise self.context.error(items[1], f"a Host TensorStorage has at most {HOST_STORAGE_MAX_RANK} axes")
            extents = tuple(self._host_storage_extent(item) for item in items[1].elts)
            return ConcreteType("storage", "TensorStorage", (element, extents))
        if constructor == "TensorStorage":
            if len(items) not in {1, 3}:
                raise self.context.error(
                    node,
                    "TensorStorage requires an element type, optionally followed by shape and access mode",
                )
            element = self.parse_type(items[0])
            self._require_storage_element(items[0], element, "TensorStorage")
            if len(items) == 3:
                if not isinstance(items[1], ast.Tuple):
                    raise self.context.error(items[1], "TensorStorage shape must be a tuple")
                shape = tuple(self._tensor_view_extent(item) for item in items[1].elts)
                access = self._string_or_name(items[2], "TensorStorage access")
                if access not in {"read", "write", "read_write"}:
                    raise self.context.error(items[2], "TensorStorage access must be read, write, or read_write")
                return ConcreteType("tensor_storage", "TensorStorage", (element, shape, access))
            return ConcreteType("tensor_storage", "TensorStorage", (element,))
        if constructor == "TensorView":
            if len(items) != 3:
                raise self.context.error(node, "TensorView requires an element type, shape, and access mode")
            element = self.parse_type(items[0])
            self._require_storage_element(items[0], element, "TensorView")
            if not isinstance(items[1], ast.Tuple):
                raise self.context.error(items[1], "TensorView shape must be a tuple")
            shape = tuple(self._tensor_view_extent(item) for item in items[1].elts)
            access = self._string_or_name(items[2], "TensorView access")
            if access not in {"read", "write", "read_write"}:
                raise self.context.error(items[2], "TensorView access must be read, write, or read_write")
            address_space = getattr(node, "_vernon_address_space", "device")
            return ConcreteType("tensor_view", "TensorView", (element, shape, access, address_space))
        if constructor == "Texture":
            if len(items) not in {2, 3}:
                raise self.context.error(
                    node,
                    "Texture requires dimension and sample type, or dimension, storage format, and access",
                )
            dimension = self._string_or_name(items[0], "texture dimension")
            if dimension not in TEXTURE_DIMENSIONS:
                raise self.context.error(
                    items[0],
                    f"texture dimension must be one of {dimension_list(TEXTURE_DIMENSIONS)}",
                )
            if len(items) == 2:
                element = self.parse_type(items[1])
                if element.kind != "scalar" or element.name not in {"f32", "i32", "u32"}:
                    raise self.context.error(items[1], "sampled Texture type must be f32, i32, or u32")
                return ConcreteType("texture", "Texture", (dimension, element, "unknown", "sampled"))
            if dimension not in STORAGE_TEXTURE_DIMENSIONS:
                raise self.context.error(
                    items[0],
                    f"storage Texture dimension must be one of {dimension_list(STORAGE_TEXTURE_DIMENSIONS)}",
                )
            format_name = self._string_or_name(items[1], "storage texture format")
            texture_format = TEXTURE_FORMATS_BY_NAME.get(format_name)
            if texture_format is None or not texture_format.storage:
                raise self.context.error(items[1], "unsupported storage texture format")
            access = self._string_or_name(items[2], "storage Texture access")
            if access not in {"read", "write", "read_write"}:
                raise self.context.error(items[2], "storage Texture access must be read, write, or read_write")
            element = ConcreteType("scalar", texture_format.shader_scalar)
            return ConcreteType("texture", "Texture", (dimension, element, format_name, access))
        raise self.context.error(node, f"unknown DSL type constructor '{constructor}'")

    def _require_storage_element(self, node: ast.AST, element: ConcreteType, constructor: str) -> None:
        if not is_abi_stable_value(element):
            category = semantic_category(element)
            description = category.value.capitalize() if category is not None else f"type kind '{element.kind}'"
            raise self.context.error(
                node,
                f"{constructor} element type must be an ABI-stable Value, not {description} '{element.name}'",
            )

    def _tensor_type(
        self,
        element_node: ast.AST,
        element: ConcreteType,
        shape: tuple[int | str, ...],
    ) -> ConcreteType:
        if not is_abi_stable_value(element):
            category = semantic_category(element)
            description = category.value.capitalize() if category is not None else f"type kind '{element.kind}'"
            raise self.context.error(
                element_node,
                f"Tensor element type must be an ABI-stable Value, not {description} '{element.name}'",
            )
        return ConcreteType("tensor", "Tensor", (element, *shape))

    def _positive_int(self, node: ast.AST, description: str) -> int:
        if (
            not isinstance(node, ast.Constant)
            or not isinstance(node.value, int)
            or isinstance(node.value, bool)
            or node.value <= 0
        ):
            raise self.context.error(node, f"{description} must be a positive integer literal")
        return node.value

    def _host_storage_extent(self, node: ast.AST) -> int | str:
        if (dotted_name(node) or "").split(".")[-1] == "dyn":
            return "?"
        return self._positive_int(node, "TensorStorage extent")

    def _tensor_view_extent(self, node: ast.AST) -> int | str:
        if (dotted_name(node) or "").split(".")[-1] == "dyn":
            return "?"
        return self._positive_int(node, "TensorView dimension")

    def _string_or_name(self, node: ast.AST, description: str) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        value = dotted_name(node)
        if value:
            return value.split(".")[-1]
        raise self.context.error(node, f"{description} must be a string literal or name")

    def _metadata(self, node: ast.AST) -> InterfaceMetadata:
        if not isinstance(node, ast.Call):
            raise self.context.error(node, "DSL annotation metadata must be a call")
        kind = (dotted_name(node.func) or "").split(".")[-1]
        if kind == "varying":
            return self._varying(node)
        arities: dict[str, int | tuple[int, ...]] = {
            "attribute": (0, 1, 2),
            "builtin": 1,
            "uniform": (0, 1, 2),
            "resource": (0, 1, 2),
        }
        if kind not in arities:
            raise self.context.error(node, f"unknown annotation metadata '{kind}'")
        if node.keywords:
            values: dict[str, ast.AST] = {}
            for keyword in node.keywords:
                if keyword.arg is None:
                    raise self.context.error(keyword, "metadata does not support **kwargs")
                values[keyword.arg] = keyword.value
            if kind == "attribute" and not node.args:
                args = [
                    values.get("location", ast.Constant(value=-1)),
                    values.get("divisor", ast.Constant(value=0)),
                ]
            elif kind in {"resource", "uniform"} and not node.args and set(values) <= {"set", "binding"}:
                args = [values.get(key, ast.Constant(value=-1)) for key in ("set", "binding")]
            else:
                raise self.context.error(node, f"{kind} metadata does not accept keyword arguments here")
        else:
            args = list(node.args)
        expected = arities[kind]
        valid = len(args) in expected if isinstance(expected, tuple) else len(args) == expected
        if not valid:
            raise self.context.error(node, f"{kind} metadata has the wrong number of arguments")
        parsed: list[int | str] = []
        for argument in args:
            if (
                not isinstance(argument, ast.Constant)
                or not isinstance(argument.value, (int, str))
                or isinstance(argument.value, bool)
            ):
                raise self.context.error(argument, "metadata arguments must be integer or string literals")
            parsed.append(argument.value)
        if kind == "attribute":
            if not parsed:
                parsed.extend((-1, 0))
            elif len(parsed) == 1:
                parsed.append(0)
            location, divisor = parsed
            if not isinstance(location, int) or location < -1:
                raise self.context.error(node, "attribute location must be non-negative")
            if not isinstance(divisor, int) or divisor < 0:
                raise self.context.error(node, "attribute divisor must be non-negative")
        if kind in {"resource", "uniform"}:
            parsed.extend([-1] * (2 - len(parsed)))
            if any(not isinstance(value, int) or value < -1 for value in parsed):
                raise self.context.error(node, f"{kind} set and binding must be non-negative")
        return InterfaceMetadata(kind, tuple(parsed))

    def _varying(self, node: ast.Call) -> InterfaceMetadata:
        values = list(node.args)
        for keyword in node.keywords:
            if keyword.arg is None:
                raise self.context.error(keyword, "metadata does not support **kwargs")
            if keyword.arg != "interpolation":
                raise self.context.error(keyword, "varying metadata accepts only interpolation")
            values.append(keyword.value)
        if len(values) > 1:
            raise self.context.error(node, "varying metadata has the wrong number of arguments")
        if not values or (isinstance(values[0], ast.Constant) and values[0].value is None):
            return InterfaceMetadata("varying", ())
        owner, _, member = (dotted_name(values[0]) or "").rpartition(".")
        if owner.split(".")[-1] != "Interpolation" or member not in Interpolation.__members__:
            members = ", ".join(f"vd.Interpolation.{name}" for name in Interpolation.__members__)
            raise self.context.error(values[0], f"varying interpolation must be one of {members}")
        return InterfaceMetadata("varying", (Interpolation[member].value,))
