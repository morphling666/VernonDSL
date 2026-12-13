"""Static `Protocol` conformance checking for `TypeVar(..., bound=Protocol)`.

Used at compile time across Device and Host without runtime vtables:
- in `module_graph.py` when a `TypeVar` is bound via program-level `specializations=` / `variants=` or when a
  `Generic[...]` class is instantiated;
- in `frontend/inference_core.py` when a generic `@vd.func` is monomorphized at a call site.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..language.ast_utils import dotted_name
from ..language.scalar_types import SCALAR_ALIASES
from .model import ConcreteType

_PROTOCOL_SCALAR_ALIASES: dict[str, str] = {
    **SCALAR_ALIASES,
    "str": "str",
}


@dataclass(frozen=True)
class ProtocolMethodRequirement:
    name: str
    params: tuple[ast.expr, ...]
    returns: ast.expr | None
    node: ast.FunctionDef


@dataclass(frozen=True)
class ProtocolFieldRequirement:
    name: str
    annotation: ast.expr
    node: ast.AnnAssign


@dataclass(frozen=True)
class ProtocolSpec:
    name: str
    fields: tuple[ProtocolFieldRequirement, ...]
    methods: tuple[ProtocolMethodRequirement, ...]
    node: ast.ClassDef


def _is_stub_body(statements: list[ast.stmt]) -> bool:
    for stmt in statements:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            if stmt.value.value is Ellipsis or isinstance(stmt.value.value, str):
                continue
        return False
    return True


def parse_protocol(
    node: ast.ClassDef,
    error: Callable[[ast.AST, str], Exception],
    *,
    display_name: str | None = None,
) -> ProtocolSpec:
    """Extracts required fields and method signatures from a `class Foo(Protocol):` declaration."""

    fields: list[ProtocolFieldRequirement] = []
    methods: list[ProtocolMethodRequirement] = []
    seen_fields: set[str] = set()
    seen_methods: set[str] = set()
    proto_name = display_name or node.name
    for stmt in node.body:
        if isinstance(stmt, ast.Pass):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and (stmt.value.value is Ellipsis or isinstance(stmt.value.value, str))
        ):
            continue
        if isinstance(stmt, ast.AnnAssign):
            if not isinstance(stmt.target, ast.Name) or stmt.value is not None:
                raise error(stmt, f"protocol '{proto_name}' fields must be annotation-only names")
            if stmt.target.id in seen_fields:
                raise error(stmt, f"duplicate protocol field '{proto_name}.{stmt.target.id}'")
            seen_fields.add(stmt.target.id)
            fields.append(ProtocolFieldRequirement(stmt.target.id, stmt.annotation, stmt))
            continue
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name in seen_methods:
                raise error(stmt, f"duplicate protocol method '{proto_name}.{stmt.name}'")
            if not stmt.args.args or stmt.args.args[0].arg != "self":
                raise error(stmt, f"protocol method '{proto_name}.{stmt.name}' must take 'self' as its first parameter")
            if not _is_stub_body(stmt.body):
                raise error(stmt, f"protocol method '{proto_name}.{stmt.name}' must be a signature stub (`...`)")
            params: list[ast.expr] = []
            for arg in stmt.args.args[1:]:
                if arg.annotation is None:
                    raise error(
                        arg, f"protocol method '{proto_name}.{stmt.name}' parameter '{arg.arg}' requires a type"
                    )
                params.append(arg.annotation)
            seen_methods.add(stmt.name)
            methods.append(ProtocolMethodRequirement(stmt.name, tuple(params), stmt.returns, stmt))
            continue
        raise error(stmt, f"protocol '{proto_name}' may declare only annotation-only fields and method stubs")
    return ProtocolSpec(proto_name, tuple(fields), tuple(methods), node)


def _strip_annotated(node: ast.expr) -> ast.expr:
    while isinstance(node, ast.Subscript) and (dotted_name(node.value) or "").split(".")[-1] == "Annotated":
        if isinstance(node.slice, ast.Tuple) and node.slice.elts:
            node = node.slice.elts[0]
        else:
            break
    return node


def _is_none_expr(node: ast.expr | None) -> bool:
    return (
        node is None
        or (isinstance(node, ast.Constant) and node.value is None)
        or (isinstance(node, ast.Name) and node.id == "None")
    )


def _normalize_ast_type(node: ast.expr | None, self_type: str) -> Any:
    """Canonical structural key for comparing AST type annotations (resolving `Self`, `Vector`, `Optional`, aliases)."""

    if _is_none_expr(node):
        return "None"
    assert node is not None
    node = _strip_annotated(node)
    if isinstance(node, ast.Constant):
        return ("const", node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        if _is_none_expr(node.right):
            return ("Optional", _normalize_ast_type(node.left, self_type))
        if _is_none_expr(node.left):
            return ("Optional", _normalize_ast_type(node.right, self_type))
    if isinstance(node, ast.Tuple):
        return ("tuple", *(_normalize_ast_type(elt, self_type) for elt in node.elts))
    if isinstance(node, ast.Subscript):
        head = (dotted_name(node.value) or "").split(".")[-1]
        items = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        if head == "Optional" and len(items) == 1:
            return ("Optional", _normalize_ast_type(items[0], self_type))
        if head == "Vector" and len(items) == 2:
            return ("Tensor", _normalize_ast_type(items[0], self_type), _normalize_ast_type(items[1], self_type))
        if head == "Matrix" and len(items) == 3:
            return (
                "Tensor",
                _normalize_ast_type(items[0], self_type),
                _normalize_ast_type(items[1], self_type),
                _normalize_ast_type(items[2], self_type),
            )
        if head == "Tensor" and len(items) >= 2:
            shape = items[1]
            if isinstance(shape, ast.Tuple):
                dims = tuple(_normalize_ast_type(elt, self_type) for elt in shape.elts)
            else:
                dims = tuple(_normalize_ast_type(elt, self_type) for elt in items[1:])
            return ("Tensor", _normalize_ast_type(items[0], self_type), *dims)
        return (head, *(_normalize_ast_type(item, self_type) for item in items))
    dotted = dotted_name(node)
    if dotted is not None:
        tail = dotted.split(".")[-1]
        if tail == "Self":
            return self_type
        return _PROTOCOL_SCALAR_ALIASES.get(tail, tail)
    return ast.dump(node)


def _format_ast_type(node: ast.expr | None, self_type: str) -> str:
    if _is_none_expr(node):
        return "None"
    assert node is not None
    raw = ast.unparse(_strip_annotated(node))
    return self_type if raw in {"Self", "typing.Self"} else raw


def check_protocol_ast(
    protocol: ProtocolSpec,
    concrete_name: str,
    concrete_class: ast.ClassDef | None,
    *,
    at: ast.AST,
    error: Callable[[ast.AST, str], Exception],
    handle_methods: Mapping[str, ast.FunctionDef] | None = None,
) -> None:
    """Checks that `concrete_name` (either a scalar or a `ClassDef`) satisfies every requirement of `protocol`."""

    if concrete_class is None:
        if protocol.fields:
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"missing field '{protocol.fields[0].name}'",
            )
        if protocol.methods:
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"missing method '{protocol.methods[0].name}'",
            )
        return

    class_fields: dict[str, ast.expr] = {}
    class_methods: dict[str, ast.FunctionDef] = {}
    for stmt in concrete_class.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            class_fields[stmt.target.id] = stmt.annotation
        elif isinstance(stmt, ast.FunctionDef):
            class_methods[stmt.name] = stmt
    if handle_methods:
        for method_name, extern_fn in handle_methods.items():
            class_methods.setdefault(method_name, extern_fn)

    for req_field in protocol.fields:
        actual = class_fields.get(req_field.name)
        if actual is None:
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': missing field '{req_field.name}'",
            )
        if _normalize_ast_type(actual, concrete_name) != _normalize_ast_type(req_field.annotation, concrete_name):
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"field '{req_field.name}' has type {_format_ast_type(actual, concrete_name)}, "
                f"expected {_format_ast_type(req_field.annotation, concrete_name)}",
            )

    for req_method in protocol.methods:
        actual_fn = class_methods.get(req_method.name)
        if actual_fn is None:
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"missing method '{req_method.name}'",
            )
        # Skip leading receiver (`self` or handle parameter for hoisted handle externs).
        actual_params = actual_fn.args.args[1:] if actual_fn.args.args else []
        if len(actual_params) != len(req_method.params):
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"method '{req_method.name}' takes {len(actual_params)} parameter(s), "
                f"expected {len(req_method.params)}",
            )
        for index, (actual_arg, expected_ann) in enumerate(zip(actual_params, req_method.params, strict=True)):
            if actual_arg.annotation is None:
                continue
            if _normalize_ast_type(actual_arg.annotation, concrete_name) != _normalize_ast_type(
                expected_ann, concrete_name
            ):
                raise error(
                    at,
                    f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                    f"method '{req_method.name}' parameter {index + 1} ('{actual_arg.arg}') has type "
                    f"{_format_ast_type(actual_arg.annotation, concrete_name)}, "
                    f"expected {_format_ast_type(expected_ann, concrete_name)}",
                )
        if _normalize_ast_type(actual_fn.returns, concrete_name) != _normalize_ast_type(
            req_method.returns, concrete_name
        ):
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"method '{req_method.name}' returns {_format_ast_type(actual_fn.returns, concrete_name)}, "
                f"expected {_format_ast_type(req_method.returns, concrete_name)}",
            )


def _substitute_self_ast(node: ast.expr, concrete_name: str) -> ast.expr:
    class _SelfRewriter(ast.NodeTransformer):
        def visit_Name(self, item: ast.Name) -> ast.expr:
            if item.id == "Self":
                return ast.copy_location(ast.Name(id=concrete_name, ctx=item.ctx), item)
            return item

        def visit_Attribute(self, item: ast.Attribute) -> ast.expr:
            if dotted_name(item) == "typing.Self":
                return ast.copy_location(ast.Name(id=concrete_name, ctx=item.ctx), item)
            return self.generic_visit(item)

    import copy

    return _SelfRewriter().visit(copy.deepcopy(node))


def check_protocol_typed(
    protocol: ProtocolSpec,
    concrete_type: ConcreteType,
    *,
    at: ast.AST,
    parse_type: Callable[[ast.expr], ConcreteType],
    structs: Mapping[str, tuple[tuple[str, ConcreteType], ...]],
    method_tables: Mapping[str, Mapping[str, str]],
    functions: Mapping[str, ast.FunctionDef],
    error: Callable[[ast.AST, str], Exception],
) -> None:
    """Checks `ConcreteType` conformance against `protocol` inside `TypeInferrer` (after method hoisting)."""

    concrete_name = (
        concrete_type.name if concrete_type.kind in {"struct", "handle", "enum", "variant"} else concrete_type.spelling
    )
    is_record = concrete_type.kind in {"struct", "handle"}
    if not is_record:
        if protocol.fields:
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"missing field '{protocol.fields[0].name}'",
            )
        if protocol.methods:
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"missing method '{protocol.methods[0].name}'",
            )
        return

    field_map = dict(structs.get(concrete_type.name, ()))
    for req_field in protocol.fields:
        actual_type = field_map.get(req_field.name)
        if actual_type is None:
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': missing field '{req_field.name}'",
            )
        expected_type = parse_type(_substitute_self_ast(req_field.annotation, concrete_name))
        if actual_type != expected_type:
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"field '{req_field.name}' has type {actual_type.spelling}, expected {expected_type.spelling}",
            )

    methods = method_tables.get(concrete_type.name, {})
    for req_method in protocol.methods:
        hoisted_name = methods.get(req_method.name)
        actual_fn = functions.get(hoisted_name) if hoisted_name is not None else None
        if actual_fn is None:
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"missing method '{req_method.name}'",
            )
        actual_params = actual_fn.args.args[1:] if actual_fn.args.args else []
        if len(actual_params) != len(req_method.params):
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"method '{req_method.name}' takes {len(actual_params)} parameter(s), "
                f"expected {len(req_method.params)}",
            )
        for index, (actual_arg, expected_ann) in enumerate(zip(actual_params, req_method.params, strict=True)):
            expected_type = parse_type(_substitute_self_ast(expected_ann, concrete_name))
            if actual_arg.annotation is not None:
                actual_type = parse_type(actual_arg.annotation)
                if actual_type != expected_type:
                    raise error(
                        at,
                        f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                        f"method '{req_method.name}' parameter {index + 1} ('{actual_arg.arg}') has type "
                        f"{actual_type.spelling}, expected {expected_type.spelling}",
                    )
        expected_return = (
            None
            if _is_none_expr(req_method.returns)
            else parse_type(_substitute_self_ast(req_method.returns, concrete_name))
        )
        actual_return = None if _is_none_expr(actual_fn.returns) else parse_type(actual_fn.returns)
        if actual_return != expected_return:
            actual_str = "None" if actual_return is None else actual_return.spelling
            expected_str = "None" if expected_return is None else expected_return.spelling
            raise error(
                at,
                f"type '{concrete_name}' does not satisfy protocol '{protocol.name}': "
                f"method '{req_method.name}' returns {actual_str}, expected {expected_str}",
            )
