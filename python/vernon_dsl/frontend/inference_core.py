from __future__ import annotations

import ast
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from ..diagnostics import copy_location, fix_missing_locations
from ..language.ast_utils import (
    assigned_names,
    call_name,
    clone_tree,
    decorator_name,
    dotted_name,
    is_shared_function,
    rectangular_literal,
    tensor_update_parts,
)
from ..language.intrinsics_spec import MATH_SIGNATURES as _MATH_SIGNATURES
from ..language.slicing import (
    AxisIndex,
    AxisRange,
    AxisSelection,
    AxisWindow,
    SelectionError,
    is_slicing,
    plan_selection,
    selection_shape,
)
from ..language.stage_registry import ENTRY_DECORATOR_STAGES, ENTRY_DECORATORS
from ..language.syntax import VALUE_CONSTRUCTORS
from ..shader_contracts import (
    FRAGMENT_DISCARD_OPERATION,
    GENERATED_INTERFACE_CONTRACTS,
    TypeContract,
    resource_stage_error,
)
from ..struct_methods import method_tables
from .activity import analyze_storage_activity
from .model import (
    AccessMode,
    AtomicEffect,
    BarrierEffect,
    BranchMerge,
    ConcreteType,
    FragmentDiscardEffect,
    InterfaceMetadata,
    LiteralType,
    LValue,
    ResourceEffect,
    StorageEffect,
    StorageOwner,
    StorageOwnerKind,
    Termination,
    TypedEffect,
    TypedExpression,
    TypedFunctionInstance,
    TypedParameter,
    TypedStatement,
    resource_sampler_modes,
    variant_member_label,
)
from .tensor_shapes import matmul_shape
from .type_parser import extract_union_alias, split_union_operands
from .type_rules import is_pure_ssa_value
from .type_solver import (
    InferenceType,
    can_convert,
    common_type,
    contextualize,
    default_type,
    describe,
    element_type,
    literal,
    resolve_variant_member,
    scalar,
)

ParseType = Callable[[ast.AST], ConcreteType]
ParseInterface = Callable[[ast.AST], tuple[InterfaceMetadata, ...]]
Error = Callable[[ast.AST, str], Exception]

_COUNTS = {1: "one", 2: "two", 3: "three"}


def _scalar(name: str) -> ConcreteType:
    return scalar(name)


def _is_fragment_discard(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and call_name(statement.value.func) == FRAGMENT_DISCARD_OPERATION
    )


def _first_statement_with_effect(statements: tuple[TypedStatement, ...], effect: TypedEffect) -> ast.stmt | None:
    for statement in statements:
        if effect in statement.effects:
            return statement.source
        nested = _first_statement_with_effect(statement.children, effect)
        if nested is not None:
            return nested
    return None


def _contract_type(contract: TypeContract) -> ConcreteType:
    if contract.kind == "tensor":
        return ConcreteType("tensor", "Tensor", (_scalar(contract.name), *contract.shape))
    return ConcreteType(contract.kind, contract.name)


def _element(value_type: InferenceType) -> InferenceType:
    return element_type(value_type)


def _shape_rank(value_type: InferenceType) -> int | None:
    if not isinstance(value_type, ConcreteType):
        return None
    if value_type.kind == "tensor":
        return len(value_type.arguments) - 1
    if value_type.kind == "tensor_view":
        shape = value_type.arguments[1]
        return len(shape) if isinstance(shape, tuple) else None
    return None


def _annotation(value_type: ConcreteType) -> ast.expr:
    if value_type.kind == "scalar":
        return ast.Name(id=value_type.name, ctx=ast.Load())
    if value_type.kind in {"struct", "handle", "enum", "variant", "str"}:
        return ast.Name(id=value_type.name, ctx=ast.Load())
    if value_type.kind == "optional":
        inner = value_type.arguments[0]
        assert isinstance(inner, ConcreteType)
        return ast.Subscript(
            value=ast.Name(id="Optional", ctx=ast.Load()),
            slice=_annotation(inner),
            ctx=ast.Load(),
        )
    if value_type.kind == "list":
        element = value_type.arguments[0]
        assert isinstance(element, ConcreteType)
        return ast.Subscript(
            value=ast.Name(id="list", ctx=ast.Load()),
            slice=_annotation(element),
            ctx=ast.Load(),
        )
    if value_type.kind == "dict":
        key_ty, val_ty = value_type.arguments
        assert isinstance(key_ty, ConcreteType) and isinstance(val_ty, ConcreteType)
        return ast.Subscript(
            value=ast.Name(id="dict", ctx=ast.Load()),
            slice=ast.Tuple(elts=[_annotation(key_ty), _annotation(val_ty)], ctx=ast.Load()),
            ctx=ast.Load(),
        )
    if value_type.kind == "tensor_storage":
        element, shape = value_type.arguments[:2]
        assert isinstance(element, ConcreteType)
        assert isinstance(shape, tuple)
        return ast.Subscript(
            value=ast.Name(id="TensorStorage", ctx=ast.Load()),
            slice=ast.Tuple(
                elts=[
                    _annotation(element),
                    ast.Tuple(
                        elts=[
                            ast.Name(id="dyn", ctx=ast.Load()) if extent == "?" else ast.Constant(value=extent)
                            for extent in shape
                        ],
                        ctx=ast.Load(),
                    ),
                ],
                ctx=ast.Load(),
            ),
            ctx=ast.Load(),
        )
    if value_type.kind == "tensor":
        element = value_type.arguments[0]
        assert isinstance(element, ConcreteType)
        shape = ast.Tuple(
            elts=[ast.Constant(value=value) for value in value_type.arguments[1:]],
            ctx=ast.Load(),
        )
        return ast.Subscript(
            value=ast.Name(id="Tensor", ctx=ast.Load()),
            slice=ast.Tuple(elts=[_annotation(element), shape], ctx=ast.Load()),
            ctx=ast.Load(),
        )
    if value_type.kind == "tuple":
        elements = [element for element in value_type.arguments if isinstance(element, ConcreteType)]
        return ast.Subscript(
            value=ast.Name(id="Tuple", ctx=ast.Load()),
            slice=ast.Tuple(elts=[_annotation(element) for element in elements], ctx=ast.Load()),
            ctx=ast.Load(),
        )
    if value_type.kind == "tensor_view":
        element, shape, access, address_space = value_type.arguments
        assert isinstance(element, ConcreteType)
        assert isinstance(shape, tuple)
        annotation = ast.Subscript(
            value=ast.Name(id="TensorView", ctx=ast.Load()),
            slice=ast.Tuple(
                elts=[
                    _annotation(element),
                    ast.Tuple(
                        elts=[
                            ast.Name(id="dyn", ctx=ast.Load()) if extent == "?" else ast.Constant(value=extent)
                            for extent in shape
                        ],
                        ctx=ast.Load(),
                    ),
                    ast.Name(id=str(access), ctx=ast.Load()),
                ],
                ctx=ast.Load(),
            ),
            ctx=ast.Load(),
        )
        # Source spells no address space, so a helper specialized for workgroup storage keeps it on the node.
        annotation._vernon_address_space = address_space
        return annotation
    if value_type.kind == "texture":
        dimension, element, format_name, access = value_type.arguments
        assert isinstance(element, ConcreteType)
        elements = [ast.Constant(value=dimension), _annotation(element)]
        if access != "sampled":
            elements = [
                ast.Constant(value=dimension),
                ast.Name(id=str(format_name), ctx=ast.Load()),
                ast.Name(id=str(access), ctx=ast.Load()),
            ]
        return ast.Subscript(
            value=ast.Name(id="Texture", ctx=ast.Load()),
            slice=ast.Tuple(
                elts=elements,
                ctx=ast.Load(),
            ),
            ctx=ast.Load(),
        )
    if value_type.kind == "sampler":
        return ast.Name(id="Sampler", ctx=ast.Load())
    raise ValueError(f"cannot render inferred type {value_type.kind}")


class CoreInference:
    def __init__(
        self,
        module: ast.Module,
        parse_type: ParseType,
        parse_interface: ParseInterface,
        error: Error,
        enabled_features: tuple[str, ...],
        *,
        host: bool = False,
    ):
        self.host = host
        self.module = module
        self.parse_type = parse_type
        self.parse_interface = parse_interface
        self.error = error
        self.enabled_features = enabled_features
        self.functions = {node.name: node for node in module.body if isinstance(node, ast.FunctionDef)}
        # Extern declarations have only a signature: calls type-check against it, and their bodies are never typed.
        self.externs = {
            name for name, node in self.functions.items() if decorator_name(node.decorator_list[0]) == "extern"
        }
        # Value-bound generic externs, declared only as their per-Struct specializations `name__Struct`: a call
        # resolves to the specialization of its value's Struct type. Maps the name to the value's index.
        self.value_generics: dict[str, int] = getattr(module, "_vernon_value_generics", {})
        self.methods = method_tables(module)
        self.handles = {
            node.name
            for node in module.body
            if isinstance(node, ast.ClassDef) and any(decorator_name(item) == "handle" for item in node.decorator_list)
        }
        # Host enum name -> its member names; the Host frontend has checked the declarations.
        self.enums = {
            node.name: {
                target.id
                for statement in node.body
                if isinstance(statement, ast.Assign)
                for target in statement.targets
                if isinstance(target, ast.Name)
            }
            for node in module.body
            if host
            and isinstance(node, ast.ClassDef)
            and any(decorator_name(item) == "enum" for item in node.decorator_list)
        }
        self.variants: dict[str, tuple[tuple[str, ConcreteType], ...]] = {}
        self.variant_tags: dict[str, dict[str, int]] = {}
        union_alias_nodes: list[tuple[str, ast.expr, ast.stmt]] = []
        if host:
            for node in module.body:
                extracted = extract_union_alias(node)
                if extracted is not None:
                    alias_name, rhs = extracted
                    union_alias_nodes.append((alias_name, rhs, node))
                    self.variants[alias_name] = ()
                    self.variant_tags[alias_name] = {}
        struct_nodes = [
            node
            for node in module.body
            if isinstance(node, ast.ClassDef)
            and node.name not in self.handles
            and node.name not in self.enums
            and node.name not in self.variants
        ]
        # Register struct names first so forward references between structs and unions resolve.
        self.structs = {node.name: () for node in struct_nodes}
        for node in struct_nodes:
            self.structs[node.name] = tuple(
                (field.target.id, self.parse_type(field.annotation))
                for field in node.body
                if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)
            )
        raw_union_map = {alias_name: (rhs, stmt) for alias_name, rhs, stmt in union_alias_nodes}
        resolved_unions: dict[str, tuple[ConcreteType, ...]] = {}
        resolving_unions: list[str] = []

        def resolve_union_members(alias_name: str) -> tuple[ConcreteType, ...]:
            if alias_name in resolved_unions:
                return resolved_unions[alias_name]
            if alias_name in resolving_unions:
                _, stmt = raw_union_map[alias_name]
                raise self.error(stmt, f"union '{alias_name}' cannot contain itself by value")
            resolving_unions.append(alias_name)
            try:
                rhs, stmt = raw_union_map[alias_name]
                operands = split_union_operands(rhs) or []
                flat: list[ConcreteType] = []
                seen: set[ConcreteType] = set()
                for op in operands:
                    if (isinstance(op, ast.Constant) and op.value is None) or (
                        isinstance(op, ast.Name) and op.id == "None"
                    ):
                        raise self.error(
                            op,
                            f"union '{alias_name}' cannot include None; use '{alias_name} | None' or "
                            f"'Optional[{alias_name}]' instead",
                        )
                    nested = split_union_operands(op)
                    if nested is not None:
                        sub_types: list[ConcreteType] = []
                        for sub in nested:
                            sub_t = self.parse_type(sub)
                            if sub_t.kind == "variant" and sub_t.name in raw_union_map:
                                sub_types.extend(resolve_union_members(sub_t.name))
                            else:
                                sub_types.append(sub_t)
                    else:
                        member_t = self.parse_type(op)
                        if member_t.kind == "variant" and member_t.name in raw_union_map:
                            sub_types = list(resolve_union_members(member_t.name))
                        else:
                            sub_types = [member_t]
                    for item in sub_types:
                        if item in seen:
                            raise self.error(
                                op,
                                f"union '{alias_name}' contains duplicate member type '{item.spelling}'",
                            )
                        seen.add(item)
                        flat.append(item)
                if len(flat) < 2:
                    raise self.error(stmt, f"union '{alias_name}' must declare at least two distinct member types")
                resolved_unions[alias_name] = tuple(flat)
                return resolved_unions[alias_name]
            finally:
                resolving_unions.pop()

        for alias_name, _, _ in union_alias_nodes:
            members = resolve_union_members(alias_name)
            arms = tuple((variant_member_label(m), m) for m in members)
            self.variants[alias_name] = arms
            self.variant_tags[alias_name] = {label: tag for tag, (label, _) in enumerate(arms)}
        # The layouts of Host classes, whose `Name()` creates an instance from the field defaults.
        self.host_classes = {
            node.name
            for node in module.body
            if isinstance(node, ast.ClassDef) and getattr(node, "_vernon_host_class", False)
        }
        self.host_only_structs = frozenset(self.host_classes)
        self.const_tables: dict[str, ConcreteType] = {}
        if host:
            for node in module.body:
                if (
                    isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and isinstance(node.annotation, ast.Subscript)
                    and (dotted_name(node.annotation.value) or "").split(".")[-1] == "Final"
                ):
                    self.const_tables[node.target.id] = self.parse_type(node.annotation.slice)
        self.protocols: Mapping[str, Any] = getattr(module, "_vernon_protocols", {})
        self.generic = {
            name
            for name, node in self.functions.items()
            if (
                decorator_name(node.decorator_list[0]) == "func"
                and (
                    any(argument.annotation is None for argument in node.args.args)
                    or node.returns is None
                    or bool(getattr(node, "_vernon_generic_typevars", ()))
                )
            )
            or (
                host
                and decorator_name(node.decorator_list[0]) == "host"
                and bool(getattr(node, "_vernon_generic_typevars", ()))
            )
        }
        self.instances: dict[tuple[str, tuple[ConcreteType, ...], tuple[str, ...]], ast.FunctionDef] = {}
        self.instance_results: dict[tuple[str, tuple[ConcreteType, ...], tuple[str, ...]], ConcreteType | None] = {}
        self.specialized_signatures: dict[str, tuple[tuple[ConcreteType, ...], ConcreteType | None]] = {}
        self.active: list[tuple[str, tuple[ConcreteType, ...], tuple[str, ...]]] = []
        self.expression_records: dict[int, tuple[ast.expr, InferenceType, str | None]] = {}
        self.statement_merges: dict[int, tuple[BranchMerge, ...]] = {}
        self.exhaustive_matches: set[int] = set()
        self.match_bindings: dict[int, tuple[tuple[str, ConcreteType], ...]] = {}
        # Each reached `return`'s value type, by node, so a return a declaration rejects is the one diagnosed.
        self.return_types: dict[int, InferenceType | None] = {}
        self.workgroup_storage_bytes = 0
        # Host enum name -> {member_name: int_value} for duplicate case detection in match.
        self.enum_values: dict[str, dict[str, int]] = {}
        for node in module.body:
            if (
                host
                and isinstance(node, ast.ClassDef)
                and any(decorator_name(item) == "enum" for item in node.decorator_list)
            ):
                members: dict[str, int] = {}
                for stmt in node.body:
                    if isinstance(stmt, ast.Assign):
                        value = self._const_int_literal(stmt.value)
                        if value is not None:
                            for target in stmt.targets:
                                if isinstance(target, ast.Name):
                                    members[target.id] = value
                self.enum_values[node.name] = members

    def _reached_returns(self, function: ast.FunctionDef) -> list[tuple[ast.Return, InferenceType | None]]:
        statements = sorted(
            (node for node in ast.walk(function) if isinstance(node, ast.Return) and id(node) in self.return_types),
            key=lambda node: (node.lineno, node.col_offset),
        )
        return [(statement, self.return_types[id(statement)]) for statement in statements]

    def run(self) -> ast.Module:
        retained: list[ast.stmt] = []
        roots: list[ast.FunctionDef] = []
        for statement in self.module.body:
            if isinstance(statement, ast.FunctionDef) and statement.name in self.generic:
                continue
            retained.append(statement)
            if isinstance(statement, ast.FunctionDef) and statement.name not in self.externs:
                roots.append(statement)
        self._declared_return: ConcreteType | None = None
        for function in roots:
            self.workgroup_storage_bytes = 0
            self._validate_direct_fragment_discard(function)
            self._declared_return = (
                None
                if function.returns is None
                or (isinstance(function.returns, ast.Constant) and function.returns.value is None)
                else self.parse_type(function.returns)
            )
            environment = {
                argument.arg: self.parse_type(argument.annotation)
                for argument in function.args.args
                if argument.annotation is not None
            }
            if self.host and function.args.defaults:
                first_default = len(function.args.args) - len(function.args.defaults)
                for offset, default_expr in enumerate(function.args.defaults):
                    param = function.args.args[first_default + offset]
                    expected = environment[param.arg]
                    inferred = self._expression(default_expr, {})
                    if not self._can_convert(inferred, expected):
                        raise self.error(
                            default_expr,
                            f"default for '{param.arg}' has type {describe(inferred)}, expected {expected.spelling}",
                        )
                    self._constrain_literal(default_expr, expected)
            returns = self._statements(function.body, environment)
            self._declared_return = None
            self._validate_declared_returns(function, returns)
            if (
                function.returns is not None
                and not (isinstance(function.returns, ast.Constant) and function.returns.value is None)
                and not self._block_always_returns(function.body)
            ):
                raise self.error(function, f"function '{function.name}' may exit without returning a value")
        reachable = self._reachable_instance_symbols(roots)
        type_key = (lambda value: value.spelling) if self.host else (lambda value: value.mlir)
        specialization_keys = tuple(
            (key[0], tuple(type_key(value) for value in key[1]), key[2])
            for key in sorted(
                self.instances,
                key=lambda value: (value[0], tuple(type_key(item) for item in value[1]), value[2]),
            )
            if self.instances[key].name in reachable
        )
        self.module._vernon_helper_specializations = specialization_keys
        specializations = [
            self.instances[key]
            for key in sorted(
                self.instances,
                key=lambda value: (value[0], tuple(type_key(item) for item in value[1]), value[2]),
            )
            if self.instances[key].name in reachable
        ]
        self.module.body = [
            *[statement for statement in retained if not isinstance(statement, ast.FunctionDef)],
            *specializations,
            *[statement for statement in retained if isinstance(statement, ast.FunctionDef)],
        ]
        self.module._vernon_typed_functions = self._build_typed_functions()
        return fix_missing_locations(self.module)

    def _validate_declared_returns(
        self,
        function: ast.FunctionDef,
        returns: list[InferenceType | None],
    ) -> None:
        if function.returns is None:
            return
        expected = (
            None
            if isinstance(function.returns, ast.Constant) and function.returns.value is None
            else self.parse_type(function.returns)
        )
        reached = self._reached_returns(function)
        if expected is None:
            for statement, value in reached:
                if value is not None:
                    raise self.error(statement, f"void function '{function.name}' returns a value")
            return
        if not returns and not self._block_always_returns(function.body):
            raise self.error(function, f"function '{function.name}' requires a return value")
        for statement, value in reached:
            if statement.value is None or value is None:
                raise self.error(statement, f"function '{function.name}' requires a return value")
            if not self._can_convert(value, expected):
                raise self.error(
                    statement.value, f"unsafe implicit conversion from {describe(value)} to {expected.spelling}"
                )
            self._constrain_literal(statement.value, expected)

    @staticmethod
    def _const_int_literal(node: ast.expr) -> int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int)
            and not isinstance(node.operand.value, bool)
        ):
            return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
        return None

    def _block_always_exits(self, statements: list[ast.stmt]) -> bool:
        for statement in statements:
            if isinstance(statement, (ast.Return, ast.Break, ast.Continue, ast.Raise)) or _is_fragment_discard(
                statement
            ):
                return True
            if isinstance(statement, ast.With) and self._block_always_exits(statement.body):
                return True
            if (
                isinstance(statement, ast.Try)
                and statement.handlers
                and self._block_always_exits(statement.body)
                and all(self._block_always_exits(h.body) for h in statement.handlers)
            ):
                return True
            if (
                isinstance(statement, ast.If)
                and statement.orelse
                and self._block_always_exits(statement.body)
                and self._block_always_exits(statement.orelse)
            ):
                return True
            if (
                isinstance(statement, ast.Match)
                and id(statement) in self.exhaustive_matches
                and statement.cases
                and all(self._block_always_exits(case.body) for case in statement.cases)
            ):
                return True
        return False

    def _block_always_returns(self, statements: list[ast.stmt]) -> bool:
        for statement in statements:
            if isinstance(statement, (ast.Return, ast.Raise)) or _is_fragment_discard(statement):
                return True
            if isinstance(statement, ast.With) and self._block_always_returns(statement.body):
                return True
            if (
                isinstance(statement, ast.Try)
                and statement.handlers
                and self._block_always_returns(statement.body)
                and all(self._block_always_returns(h.body) for h in statement.handlers)
            ):
                return True
            if (
                isinstance(statement, ast.If)
                and statement.orelse
                and self._block_always_returns(statement.body)
                and self._block_always_returns(statement.orelse)
            ):
                return True
            if (
                isinstance(statement, ast.Match)
                and id(statement) in self.exhaustive_matches
                and statement.cases
                and all(self._block_always_returns(case.body) for case in statement.cases)
            ):
                return True
        return False

    def _reachable_instance_symbols(self, roots: list[ast.FunctionDef]) -> set[str]:
        by_symbol = {instance.name: instance for instance in self.instances.values()}
        reachable: set[str] = set()
        pending = [call_name(node.func) for root in roots for node in ast.walk(root) if isinstance(node, ast.Call)]
        while pending:
            symbol = pending.pop()
            if symbol in reachable or symbol not in by_symbol:
                continue
            reachable.add(symbol)
            pending.extend(call_name(node.func) for node in ast.walk(by_symbol[symbol]) if isinstance(node, ast.Call))
        return reachable

    def _build_typed_functions(self) -> tuple[TypedFunctionInstance, ...]:
        functions: list[TypedFunctionInstance] = []
        for function in self.module.body:
            if not isinstance(function, ast.FunctionDef) or function.name in self.externs:
                continue
            parameters: list[TypedParameter] = []
            for argument in function.args.args:
                argument_type = self.parse_type(argument.annotation)
                access = AccessMode.READ
                if argument_type.kind == "tensor_view":
                    access = AccessMode(str(argument_type.arguments[2]))
                elif argument_type.kind == "texture" and argument_type.arguments[3] != "sampled":
                    access = AccessMode(str(argument_type.arguments[3]))
                parameters.append(
                    TypedParameter(
                        argument.arg,
                        argument_type,
                        access,
                        self.parse_interface(argument.annotation),
                    )
                )
            result_type = (
                None
                if function.returns is None
                or (isinstance(function.returns, ast.Constant) and function.returns.value is None)
                else self.parse_type(function.returns)
            )
            parameter_map = {parameter.name: parameter for parameter in parameters}
            body = self._typed_block(function.body, parameter_map)
            functions.append(
                TypedFunctionInstance(
                    getattr(function, "_vernon_qualified_name", function.name),
                    function.name,
                    tuple(parameter.type for parameter in parameters),
                    result_type,
                    self.enabled_features,
                    function,
                    body,
                    tuple(parameters),
                )
            )
        by_symbol = {function.symbol: function for function in functions}
        resolved: dict[str, TypedFunctionInstance] = {}
        active: list[str] = []

        def resolve(symbol: str) -> TypedFunctionInstance:
            existing = resolved.get(symbol)
            if existing is not None:
                return existing
            function = by_symbol[symbol]
            if symbol in active:
                # Host functions may recurse. They take no device resources, so they carry no storage effects
                # for a caller to map, and the unresolved instance stands for the one being resolved.
                if self.host and decorator_name(function.source.decorator_list[0]) == "host":
                    return function
                raise self.error(function.source, f"recursive typed effect propagation for '{function.qualified_name}'")
            active.append(symbol)
            body = tuple(resolve_statement(statement, function) for statement in function.body)
            active.pop()
            effects = self._function_effects(body)
            result = replace(function, body=body, effects=effects)
            result = replace(result, storage_activity=analyze_storage_activity(result))
            resolved[symbol] = result
            return result

        def resolve_statement(statement: TypedStatement, caller: TypedFunctionInstance) -> TypedStatement:
            children = tuple(resolve_statement(child, caller) for child in statement.children)
            effects = list(statement.effects)
            caller_parameters = {parameter.name: parameter for parameter in caller.parameters}
            for expression in statement.expressions:
                call = expression.source
                if not isinstance(call, ast.Call):
                    continue
                callee = by_symbol.get(expression.operation or "")
                if callee is None:
                    continue
                callee = resolve(callee.symbol)
                formal_indices = {parameter.name: index for index, parameter in enumerate(callee.parameters)}
                mapped: list[tuple[str, StorageEffect]] = []
                for effect in callee.effects:
                    if isinstance(effect, FragmentDiscardEffect):
                        if effect not in effects:
                            effects.append(effect)
                        continue
                    if isinstance(effect, ResourceEffect):
                        formal_index = formal_indices.get(effect.owner)
                        if formal_index is None or formal_index >= len(call.args):
                            raise self.error(call, f"cannot bind resource effect owner '{effect.owner}'")
                        actual = call.args[formal_index]
                        if not isinstance(actual, ast.Name) or actual.id not in caller_parameters:
                            raise self.error(actual, "resource helper arguments must be Resource parameters")
                        parameter = caller_parameters[actual.id]
                        if parameter.type.kind != "texture":
                            raise self.error(actual, "resource helper owner must bind to a Texture parameter")
                        mapped_effect = replace(effect, owner=parameter.name)
                        if mapped_effect not in effects:
                            effects.append(mapped_effect)
                        continue
                    if isinstance(effect, BarrierEffect):
                        if effect not in effects:
                            effects.append(effect)
                        continue
                    if not isinstance(effect, (StorageEffect, AtomicEffect)):
                        continue
                    if effect.owner.kind is not StorageOwnerKind.PARAMETER:
                        raise self.error(
                            call,
                            f"cannot propagate {effect.owner.kind.value} effect owner '{effect.owner.name}'",
                        )
                    formal_index = formal_indices.get(effect.owner.name)
                    if formal_index is None or formal_index >= len(call.args):
                        raise self.error(call, f"cannot bind effect owner '{effect.owner.name}'")
                    actual = call.args[formal_index]
                    if (
                        isinstance(actual, ast.Name)
                        and actual.id not in caller_parameters
                        and self._is_workgroup_storage(actual)
                    ):
                        local = replace(effect, owner=StorageOwner(StorageOwnerKind.WORKGROUP_LOCAL, actual.id))
                        if isinstance(local, AtomicEffect):
                            if local not in effects:
                                effects.append(local)
                        else:
                            mapped.append((effect.owner.name, local))
                        continue
                    if not isinstance(actual, ast.Name) or actual.id not in caller_parameters:
                        raise self.error(
                            actual, "effectful helper arguments must be TensorView parameters or workgroup storage"
                        )
                    parameter = caller_parameters[actual.id]
                    if parameter.type.kind != "tensor_view":
                        raise self.error(actual, "effectful helper owner must bind to a TensorView parameter")
                    owned = replace(effect, owner=StorageOwner(StorageOwnerKind.PARAMETER, parameter.name))
                    if isinstance(owned, AtomicEffect):
                        # The atomic's write is validated through the StorageEffect recorded beside it.
                        if owned not in effects:
                            effects.append(owned)
                        continue
                    self._validate_effect_access(effect, parameter, actual)
                    mapped.append((effect.owner.name, owned))
                self._validate_call_aliases(call, mapped)
                for _, effect in mapped:
                    if effect not in effects:
                        effects.append(effect)
            return replace(statement, effects=tuple(effects), children=children)

        typed_functions = tuple(resolve(function.symbol) for function in functions)
        for function in typed_functions:
            for effect in function.effects:
                if not isinstance(effect, StorageEffect):
                    continue
                if effect.owner.kind is StorageOwnerKind.WORKGROUP_LOCAL:
                    if decorator_name(function.source.decorator_list[0]) != "kernel":
                        raise self.error(
                            function.source,
                            f"workgroup-local effect owner '{effect.owner.name}' is valid only in compute kernels",
                        )
                    continue
                parameter = next(
                    (parameter for parameter in function.parameters if parameter.name == effect.owner.name),
                    None,
                )
                if parameter is None:
                    raise self.error(
                        function.source,
                        f"parameter effect owner '{effect.owner.name}' does not name a function parameter",
                    )
                self._validate_effect_access(effect, parameter, function.source)
            function_kind = decorator_name(function.source.decorator_list[0])
            # Helper effects propagate to their callers, so each entry checks what it reaches.
            synchronization = next(
                (effect for effect in function.effects if isinstance(effect, (AtomicEffect, BarrierEffect))), None
            )
            if function_kind in ENTRY_DECORATORS and function_kind != "kernel" and synchronization is not None:
                raise self.error(
                    _first_statement_with_effect(function.body, synchronization) or function.source,
                    "workgroup synchronization is supported only in compute kernels",
                )
            if (
                function_kind in ENTRY_DECORATORS
                and ENTRY_DECORATOR_STAGES[function_kind] != "fragment"
                and FragmentDiscardEffect() in function.effects
            ):
                raise self.error(
                    _first_statement_with_effect(function.body, FragmentDiscardEffect()) or function.source,
                    f"{FRAGMENT_DISCARD_OPERATION}() is not available in this shader stage",
                )
            invalid_resource = next(
                (
                    effect
                    for effect in function.effects
                    if isinstance(effect, ResourceEffect)
                    and effect.stages
                    and function_kind in ENTRY_DECORATORS
                    and ENTRY_DECORATOR_STAGES[function_kind] not in effect.stages
                ),
                None,
            )
            if invalid_resource is not None:
                raise self.error(
                    _first_statement_with_effect(function.body, invalid_resource) or function.source,
                    resource_stage_error(
                        invalid_resource.operation,
                        invalid_resource.stages,
                        has_lod=invalid_resource.has_lod,
                    ),
                )
            _, mixed_sampler = resource_sampler_modes(function.effects)
            if mixed_sampler is not None:
                raise self.error(
                    _first_statement_with_effect(function.body, mixed_sampler) or function.source,
                    f"texture parameter '{mixed_sampler.owner}' cannot be sampled through both "
                    "implicit and explicit sampler forms in the same stage",
                )
            if function_kind not in ENTRY_DECORATORS | {"func"} and function.effects:
                raise self.error(
                    function.source,
                    f"function stage '{function_kind}' does not allow Storage effects",
                )
        return typed_functions

    def _typed_statement(
        self,
        statement: ast.stmt,
        parameters: dict[str, TypedParameter],
        loop_depth: int = 0,
    ) -> TypedStatement:
        typed_expressions: list[TypedExpression] = []
        for expression in self._statement_expressions(statement):
            record = self.expression_records.get(id(expression))
            if record is None:
                continue
            _, inferred, operation = record
            value_type = default_type(inferred)
            access = AccessMode.READ
            if isinstance(expression, ast.Name) and expression.id in parameters:
                parameter = parameters[expression.id]
                access = parameter.access
            typed_expressions.append(
                TypedExpression(
                    expression,
                    value_type,
                    operation,
                    self._typed_operand_types(expression, value_type),
                    access,
                )
            )
        lvalues = self._statement_lvalues(statement, parameters)
        children: list[TypedStatement] = []
        if isinstance(statement, ast.If):
            children.extend(self._typed_block(statement.body, parameters, loop_depth))
            children.extend(self._typed_block(statement.orelse, parameters, loop_depth))
        elif isinstance(statement, ast.Match):
            for case in statement.cases:
                children.extend(self._typed_block(case.body, parameters, loop_depth))
        elif isinstance(statement, (ast.For, ast.While)):
            children.extend(self._typed_block(statement.body, parameters, loop_depth + 1))
            children.extend(self._typed_block(statement.orelse, parameters, loop_depth))
        elif isinstance(statement, ast.With):
            children.extend(self._typed_block(statement.body, parameters, loop_depth))
        elif isinstance(statement, ast.Try):
            children.extend(self._typed_block(statement.body, parameters, loop_depth))
            for handler in statement.handlers:
                children.extend(self._typed_block(handler.body, parameters, loop_depth))
        effects = (
            *self._storage_effects(statement, typed_expressions, parameters),
            *self._resource_effects(typed_expressions, parameters),
            *self._synchronization_effects(typed_expressions, parameters),
            *((FragmentDiscardEffect(),) if _is_fragment_discard(statement) else ()),
        )
        termination = (
            Termination.RETURN
            if isinstance(statement, ast.Return)
            else Termination.BREAK
            if isinstance(statement, ast.Break)
            else Termination.CONTINUE
            if isinstance(statement, ast.Continue)
            else Termination.DISCARD
            if _is_fragment_discard(statement)
            else Termination.FALLTHROUGH
        )
        return_type = None
        if isinstance(statement, ast.Return) and statement.value is not None:
            record = self.expression_records.get(id(statement.value))
            if record is not None:
                return_type = default_type(record[1])
        return TypedStatement(
            statement,
            termination,
            effects,
            tuple(typed_expressions),
            lvalues,
            self.statement_merges.get(id(statement), ()),
            tuple(children),
            loop_depth,
            return_type,
        )

    def _typed_block(
        self,
        statements: list[ast.stmt],
        parameters: dict[str, TypedParameter],
        loop_depth: int = 0,
    ) -> tuple[TypedStatement, ...]:
        typed: list[TypedStatement] = []
        for statement in statements:
            item = self._typed_statement(statement, parameters, loop_depth)
            typed.append(item)
            if item.termination is not Termination.FALLTHROUGH:
                break
        return tuple(typed)

    def _reject_bool_tensor(self, node: ast.expr, value_type: InferenceType) -> None:
        value_type = default_type(value_type)
        if (
            isinstance(value_type, ConcreteType)
            and value_type.kind == "tensor"
            and _element(value_type) == _scalar("bool")
        ):
            raise self.error(node, "a bool Tensor has no single truth value; reduce it with any() or all()")

    def _require_bool(self, node: ast.expr, value_type: InferenceType, message: str) -> None:
        self._reject_bool_tensor(node, value_type)
        if default_type(value_type) != _scalar("bool"):
            raise self.error(node, message)

    def _typed_operand_types(
        self,
        expression: ast.expr,
        result_type: ConcreteType,
    ) -> tuple[ConcreteType, ...]:
        if isinstance(expression, ast.BinOp):
            return (result_type, result_type)
        if isinstance(expression, ast.BoolOp):
            return tuple(result_type for _ in expression.values)
        if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, ast.Not):
            return (_scalar("bool"),)
        if isinstance(expression, ast.IfExp):
            return (_scalar("bool"), result_type, result_type)
        if isinstance(expression, ast.Compare) and expression.comparators:
            left = self.expression_records.get(id(expression.left))
            right = self.expression_records.get(id(expression.comparators[0]))
            if left is not None and right is not None:
                common = self._common_type(left[1], right[1])
                if common is not None:
                    concrete = default_type(common)
                    return (concrete, concrete)
        if isinstance(expression, ast.Subscript):
            value = self.expression_records.get(id(expression.value))
            if value is not None:
                return (default_type(value[1]),)
        return ()

    @staticmethod
    def _statement_expressions(statement: ast.stmt) -> list[ast.expr]:
        result: list[ast.expr] = []

        def visit(node: ast.AST) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.stmt):
                    continue
                if isinstance(child, ast.expr):
                    result.append(child)
                visit(child)

        visit(statement)
        return result

    def _statement_lvalues(
        self,
        statement: ast.stmt,
        parameters: dict[str, TypedParameter],
    ) -> tuple[LValue, ...]:
        target: ast.expr | None = None
        value: ast.expr | None = None
        if isinstance(statement, ast.Match):
            bound_match: list[LValue] = []
            for case in statement.cases:
                for var_name, var_type in self.match_bindings.get(id(case), ()):
                    bound_match.append(LValue("local", var_name, var_type))
            return tuple(bound_match)
        if isinstance(statement, ast.With):
            bound: list[LValue] = []
            for item in statement.items:
                record = self.expression_records.get(id(item.context_expr))
                if isinstance(item.optional_vars, ast.Name) and record is not None:
                    bound.append(LValue("local", item.optional_vars.id, default_type(record[1])))
            return tuple(bound)
        if isinstance(statement, ast.Try):
            bound_err: list[LValue] = []
            for handler in statement.handlers:
                if handler.name is not None:
                    bound_err.append(LValue("local", handler.name, ConcreteType("host_error", "HostError")))
            return tuple(bound_err)
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            value = statement.value
        elif isinstance(statement, ast.AnnAssign):
            if isinstance(statement.target, ast.Name):
                return (LValue("local", statement.target.id, self.parse_type(statement.annotation)),)
            target = statement.target
            value = statement.value
        elif isinstance(statement, ast.AugAssign):
            target = statement.target
            value = statement.value
        if target is None:
            return ()
        if isinstance(target, ast.Name):
            record = self.expression_records.get(id(value)) if value is not None else None
            value_type = default_type(record[1]) if record is not None else ConcreteType("void", "void")
            return (LValue("local", target.id, value_type),)
        if isinstance(target, (ast.Tuple, ast.List)):
            record = self.expression_records.get(id(value)) if value is not None else None
            value_type = default_type(record[1]) if record is not None else ConcreteType("void", "void")

            def destructured_lvalues(node: ast.expr, node_type: ConcreteType) -> tuple[LValue, ...]:
                if isinstance(node, ast.Name):
                    return (LValue("local", node.id, node_type),)
                if not isinstance(node, (ast.Tuple, ast.List)) or node_type.kind != "tuple":
                    return ()
                return tuple(
                    lvalue
                    for item, element in zip(node.elts, node_type.arguments, strict=True)
                    if isinstance(element, ConcreteType)
                    for lvalue in destructured_lvalues(item, element)
                )

            return destructured_lvalues(target, value_type)
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            parameter = parameters.get(target.value.id)
            if parameter is not None:
                element = parameter.type.arguments[0]
                if parameter.type.kind == "tensor_view":
                    element = self._view_subtensor_type(target, parameter.type) or element
                assert isinstance(element, ConcreteType)
                return (
                    LValue(
                        "index",
                        target.value.id,
                        element,
                        parameter.access,
                    ),
                )
        return ()

    def _variant_members(self, name: str) -> tuple[ConcreteType, ...]:
        return tuple(member_type for _, member_type in self.variants.get(name, ()))

    def _can_convert(self, value_type: InferenceType, target: ConcreteType) -> bool:
        return can_convert(value_type, target, variant_members=self._variant_members)

    def _common_type(
        self, left: InferenceType, right: InferenceType, *, division: bool = False
    ) -> InferenceType | None:
        return common_type(left, right, division=division, variant_members=self._variant_members)

    def _match_variant_arm(
        self,
        pattern: ast.pattern,
        variant_name: str,
        *,
        allow_captures: bool,
    ) -> tuple[int, str, list[tuple[str, int | None, ConcreteType]]]:
        """Parses one union match arm pattern.
        Returns `(tag, arm_label, bindings)` where each binding is `(var_name, field_index_or_None, var_type)`."""
        as_name: str | None = None
        inner = pattern
        if isinstance(pattern, ast.MatchAs):
            if pattern.pattern is None and pattern.name is None:
                raise self.error(pattern, "wildcard '_' cannot appear inside an OR pattern")
            if isinstance(pattern.pattern, ast.MatchClass):
                as_name = pattern.name
                inner = pattern.pattern
            else:
                raise self.error(
                    pattern,
                    f"match on union '{variant_name}' requires member type patterns like Type(...) or Type() as x",
                )
        if not isinstance(inner, ast.MatchClass):
            raise self.error(
                pattern,
                f"match on union '{variant_name}' requires member type patterns like Type(...) or Type() as x",
            )
        matched_type = self.parse_type(inner.cls)
        arms = self.variants[variant_name]
        found = next(((idx, label) for idx, (label, mtype) in enumerate(arms) if mtype == matched_type), None)
        if found is None:
            raise self.error(
                pattern,
                f"type '{matched_type.spelling}' is not a member of union '{variant_name}'",
            )
        tag, arm_label = found
        bindings: list[tuple[str, int | None, ConcreteType]] = []
        bound_vars: set[str] = set()

        def record_binding(node: ast.AST, var_name: str, field_index: int | None, var_type: ConcreteType) -> None:
            if not allow_captures:
                raise self.error(node, "OR patterns over union members cannot bind variables; use '_'")
            if var_name in bound_vars:
                raise self.error(node, f"duplicate pattern binding '{var_name}'")
            bound_vars.add(var_name)
            bindings.append((var_name, field_index, var_type))

        if matched_type.kind == "struct":
            fields = self.structs[matched_type.name]
            field_index_map = {fname: (idx, ftype) for idx, (fname, ftype) in enumerate(fields)}
            if len(inner.patterns) > len(fields):
                raise self.error(
                    inner,
                    f"'{matched_type.name}' has {len(fields)} field(s), got {len(inner.patterns)} positional pattern(s)",
                )
            bound_fields: set[str] = set()

            def bind_sub(sub: ast.pattern, fname: str, fidx: int, ftype: ConcreteType) -> None:
                if not (isinstance(sub, ast.MatchAs) and sub.pattern is None):
                    raise self.error(
                        sub,
                        f"nested patterns inside '{matched_type.name}' are not supported; bind a variable name or '_'",
                    )
                if sub.name is not None:
                    record_binding(sub, sub.name, fidx, ftype)

            for fidx, ((fname, ftype), sub) in enumerate(zip(fields, inner.patterns, strict=False)):
                bound_fields.add(fname)
                bind_sub(sub, fname, fidx, ftype)
            for attr, sub in zip(inner.kwd_attrs, inner.kwd_patterns, strict=True):
                if attr not in field_index_map:
                    raise self.error(sub, f"'{matched_type.name}' has no field '{attr}'")
                if attr in bound_fields:
                    raise self.error(sub, f"field '{attr}' matched more than once in '{matched_type.name}'")
                bound_fields.add(attr)
                fidx, ftype = field_index_map[attr]
                bind_sub(sub, attr, fidx, ftype)
        else:
            if inner.kwd_attrs:
                raise self.error(inner, f"type '{matched_type.spelling}' has no fields to match by keyword")
            if inner.patterns:
                cls_spelling = dotted_name(inner.cls) or ""
                if len(inner.patterns) == 1 and cls_spelling in {"str", "int", "float", "bool"}:
                    sub = inner.patterns[0]
                    if not (isinstance(sub, ast.MatchAs) and sub.pattern is None):
                        raise self.error(
                            sub,
                            f"nested patterns inside '{cls_spelling}(...)' are not supported; bind a variable name or '_'",
                        )
                    if sub.name is not None:
                        record_binding(sub, sub.name, None, matched_type)
                else:
                    raise self.error(
                        inner,
                        f"'{ast.unparse(inner.cls)}' takes no positional sub-patterns in Python 3.11; "
                        f"use 'case {ast.unparse(inner.cls)}() as x:'",
                    )

        if as_name is not None:
            record_binding(pattern, as_name, None, matched_type)
        return tag, arm_label, bindings

    def _match_pattern_value(
        self,
        pattern: ast.pattern,
        subject_type: ConcreteType,
        environment: dict[str, InferenceType],
    ) -> int:
        if isinstance(pattern, ast.MatchAs):
            if pattern.pattern is None and pattern.name is None:
                raise self.error(pattern, "wildcard '_' cannot appear inside an OR pattern")
            raise self.error(pattern, "match capture patterns are not supported; use value patterns or '_'")
        if subject_type.kind == "enum":
            if (
                isinstance(pattern, ast.MatchValue)
                and isinstance(pattern.value, ast.Attribute)
                and isinstance(pattern.value.value, ast.Name)
                and pattern.value.value.id in self.enums
                and pattern.value.value.id not in environment
            ):
                enum_name = pattern.value.value.id
                member = pattern.value.attr
                if enum_name != subject_type.name:
                    raise self.error(
                        pattern,
                        f"match case uses enum '{enum_name}', expected '{subject_type.name}'",
                    )
                if member not in self.enums[enum_name]:
                    raise self.error(pattern, f"enum '{enum_name}' has no member '{member}'")
                self.expression_records[id(pattern.value)] = (pattern.value, subject_type, None)
                return self.enum_values[enum_name][member]
            raise self.error(pattern, f"match on enum '{subject_type.name}' requires enum members or '_'")
        if isinstance(pattern, ast.MatchValue):
            literal = self._const_int_literal(pattern.value)
            if literal is not None:
                bounds = {
                    "i32": (-(1 << 31), (1 << 31) - 1),
                    "u32": (0, (1 << 32) - 1),
                    "i64": (-(1 << 63), (1 << 63) - 1),
                    "u64": (0, (1 << 64) - 1),
                }
                low, high = bounds[subject_type.name]
                if not (low <= literal <= high):
                    raise self.error(pattern, f"match case value {literal} does not fit {subject_type.name}")
                self.expression_records[id(pattern.value)] = (pattern.value, subject_type, None)
                return literal
        raise self.error(pattern, f"match on {subject_type.name} requires integer literal patterns or '_'")

    # Virtual hooks overridden by DeviceInferenceMixin / HostInferenceMixin.
    def _validate_direct_fragment_discard(self, function: ast.FunctionDef) -> None:
        return None

    @staticmethod
    def _none_guard(test: ast.expr, environment: dict[str, InferenceType]) -> tuple[str, ConcreteType, bool] | None:
        return None

    @staticmethod
    def _function_effects(body: tuple[TypedStatement, ...]) -> tuple[TypedEffect, ...]:
        return ()

    def _validate_effect_access(self, effect: StorageEffect, parameter: TypedParameter, source: ast.AST) -> None:
        return None

    def _is_workgroup_storage(self, expression: ast.expr) -> bool:
        return False

    def _validate_call_aliases(self, call: ast.Call, effects: list[tuple[str, StorageEffect]]) -> None:
        return None

    @classmethod
    def _storage_effects(
        cls,
        statement: ast.stmt,
        expressions: list[TypedExpression],
        parameters: dict[str, TypedParameter],
    ) -> tuple[StorageEffect, ...]:
        return ()

    def _resource_effects(
        self, expressions: list[TypedExpression], parameters: dict[str, TypedParameter]
    ) -> tuple[ResourceEffect, ...]:
        return ()

    def _synchronization_effects(
        self, expressions: list[TypedExpression], parameters: dict[str, TypedParameter]
    ) -> tuple[AtomicEffect | BarrierEffect | StorageEffect, ...]:
        return ()

    def _view_subtensor_type(self, node: ast.Subscript, view: ConcreteType) -> ConcreteType | None:
        return None

    def _infer_target_statement(
        self,
        statement: ast.stmt,
        environment: dict[str, InferenceType],
        loop_depth: int,
        returns: list[InferenceType | None],
    ) -> tuple[bool, bool]:
        return False, False

    def _infer_target_assign_target(
        self, statement: ast.Assign, value_type: InferenceType, environment: dict[str, InferenceType]
    ) -> bool:
        return False

    def _infer_target_return(
        self, statement: ast.Return, environment: dict[str, InferenceType]
    ) -> tuple[bool, InferenceType | None]:
        return False, None

    def _infer_target_for_loop(
        self,
        statement: ast.For,
        environment: dict[str, InferenceType],
        loop_depth: int,
        returns: list[InferenceType | None],
    ) -> bool:
        return False

    def _infer_target_expression(self, node: ast.expr, environment: dict[str, InferenceType]) -> InferenceType | None:
        return None

    def _infer_target_subscript(
        self, node: ast.Subscript, value_type: ConcreteType, environment: dict[str, InferenceType]
    ) -> InferenceType | None:
        return None

    def _infer_target_pre_call(self, node: ast.Call, environment: dict[str, InferenceType]) -> InferenceType | None:
        return None

    def _infer_target_leading_intrinsic(
        self, node: ast.Call, environment: dict[str, InferenceType], name: str
    ) -> InferenceType | None:
        return None

    def _infer_target_call_arguments(
        self, node: ast.Call, name: str, environment: dict[str, InferenceType]
    ) -> list[InferenceType] | None:
        return None

    def _infer_target_scalar_cast(
        self, node: ast.Call, name: str, arguments: list[InferenceType]
    ) -> InferenceType | None:
        return None

    def _infer_target_builtin_call(
        self, node: ast.Call, name: str, arguments: list[InferenceType]
    ) -> InferenceType | None:
        return None

    def _statements(
        self,
        statements: list[ast.stmt],
        environment: dict[str, InferenceType],
        loop_depth: int = 0,
    ) -> list[InferenceType | None]:
        returns: list[InferenceType | None] = []
        for statement in statements:
            handled, should_break = self._infer_target_statement(statement, environment, loop_depth, returns)
            if handled:
                if should_break:
                    break
                continue
            if isinstance(statement, ast.Assign):
                value_type = self._expression(statement.value, environment)
                if len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
                    name = statement.targets[0].id
                    previous = environment.get(name)
                    environment[name] = self._common_type(previous, value_type) if previous is not None else value_type
                    if environment[name] is None:
                        raise self.error(statement, f"local '{name}' has incompatible assignment types")
                    if previous is not None:
                        self._constrain_literal(statement.value, environment[name])
                elif len(statement.targets) == 1 and isinstance(statement.targets[0], (ast.Tuple, ast.List)):
                    self._bind_destructuring(statement.targets[0], value_type, environment)
                elif self._infer_target_assign_target(statement, value_type, environment):
                    pass
                elif len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Subscript):
                    target_type = self._expression(statement.targets[0].value, environment)
                    self._infer_indices(statement.targets[0].slice, environment)
                    self._reject_value_write(statement.targets[0], target_type)
                    if not isinstance(target_type, ConcreteType) or target_type.kind not in {
                        "tensor_view",
                        *({"list"} if self.host else ()),
                    }:
                        raise self.error(statement.targets[0], "indexed assignment requires writable Storage")
                    if target_type.kind == "list" and isinstance(statement.targets[0].slice, ast.Tuple):
                        raise self.error(statement.targets[0].slice, "a list takes one index")
                    if target_type.kind == "tensor_view" and target_type.arguments[2] == "read":
                        raise self.error(statement.targets[0], "cannot assign through a read-only TensorView")
                    block = self._view_subtensor_type(statement.targets[0], target_type)
                    expected = target_type.arguments[0] if block is None else block
                    assert isinstance(expected, ConcreteType)
                    if block is not None:
                        self._require_block(statement.value, value_type, block, "store")
                    elif not self._can_convert(value_type, expected):
                        raise self.error(statement.value, f"cannot store {describe(value_type)} as {expected.spelling}")
                    else:
                        self._constrain_literal(statement.value, expected)
                else:
                    raise self.error(statement, "assignment target must be a local name or TensorView element")
            elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                expected = self.parse_type(statement.annotation)
                value_type = self._expression(statement.value, environment, expected=expected)
                if not self._can_convert(value_type, expected):
                    raise self.error(statement.value, f"cannot infer assignment as {expected.spelling}")
                self._constrain_literal(statement.value, expected)
                if isinstance(statement.target, ast.Name):
                    environment[statement.target.id] = expected
            elif isinstance(statement, ast.AugAssign):
                if isinstance(statement.target, ast.Subscript):
                    self._reject_value_write(statement.target, self._expression(statement.target.value, environment))
                target_type = self._expression(statement.target, environment)
                value_type = self._expression(statement.value, environment)
                division = isinstance(statement.op, ast.Div)
                common = self._common_type(target_type, value_type, division=division)
                if common is None:
                    raise self.error(statement, "augmented assignment has incompatible types")
                if division and default_type(common) != default_type(target_type):
                    raise self.error(
                        statement, f"'/=' makes a float, but the target is {describe(target_type)}; use '//='"
                    )
                self._constrain_literal(statement.value, common)
                if isinstance(statement.target, ast.Name) and statement.target.id in environment:
                    environment[statement.target.id] = common
            elif isinstance(statement, ast.Expr):
                self._expression(statement.value, environment)
                if _is_fragment_discard(statement):
                    break
            elif isinstance(statement, ast.Break):
                if loop_depth == 0:
                    raise self.error(statement, "break is only valid inside a loop")
                break
            elif isinstance(statement, ast.Continue):
                if loop_depth == 0:
                    raise self.error(statement, "continue is only valid inside a loop")
                break
            elif isinstance(statement, ast.Return):
                handled_ret, returned = self._infer_target_return(statement, environment)
                if not handled_ret:
                    returned = (
                        None
                        if statement.value is None
                        else self._expression(statement.value, environment, expected=self._declared_return)
                    )
                self.return_types[id(statement)] = returned
                returns.append(returned)
                break
            elif isinstance(statement, ast.If):
                self._reject_bool_tensor(statement.test, self._expression(statement.test, environment))
                before = environment.copy()
                then_environment = before.copy()
                else_environment = before.copy()
                then_guards: dict[str, ConcreteType] = {}
                else_guards: dict[str, ConcreteType] = {}
                guard = self._none_guard(statement.test, before)
                if guard is not None:
                    guard_name, guard_inner, narrows_then = guard
                    if narrows_then:
                        then_guards[guard_name] = guard_inner
                    else:
                        else_guards[guard_name] = guard_inner
                elif isinstance(statement.test, ast.BoolOp) and isinstance(statement.test.op, ast.And):
                    for conjunct in statement.test.values:
                        sub = self._none_guard(conjunct, before)
                        if sub is not None and sub[2]:
                            then_guards[sub[0]] = sub[1]
                elif isinstance(statement.test, ast.BoolOp) and isinstance(statement.test.op, ast.Or):
                    for disjunct in statement.test.values:
                        sub = self._none_guard(disjunct, before)
                        if sub is not None and not sub[2]:
                            else_guards[sub[0]] = sub[1]
                then_environment.update(then_guards)
                else_environment.update(else_guards)
                returns.extend(self._statements(statement.body, then_environment, loop_depth))
                returns.extend(self._statements(statement.orelse, else_environment, loop_depth))
                branch_merges: list[BranchMerge] = []
                assigned = assigned_names((*statement.body, *statement.orelse))
                common_names = set(then_environment.keys()) & set(else_environment.keys()) & assigned
                for name in sorted(common_names):
                    merged = self._common_type(then_environment[name], else_environment[name])
                    if merged is None:
                        raise self.error(statement, f"branch local '{name}' has incompatible types")
                    environment[name] = merged
                    branch_merges.append(BranchMerge(name, default_type(merged)))
                if else_guards and not statement.orelse and self._block_always_exits(statement.body):
                    for guard_name, guard_inner in else_guards.items():
                        if guard_name not in assigned:
                            environment[guard_name] = guard_inner
                if then_guards and statement.orelse and self._block_always_exits(statement.orelse):
                    for guard_name, guard_inner in then_guards.items():
                        if guard_name not in assigned:
                            environment[guard_name] = guard_inner
                self.statement_merges[id(statement)] = tuple(branch_merges)
            elif isinstance(statement, ast.Match):
                if not self.host:
                    raise self.error(statement, "match statements are supported only in Host code")
                subject_inferred = self._expression(statement.subject, environment)
                subject_type = default_type(subject_inferred)
                if subject_type.kind == "scalar" and subject_type.name == "bool":
                    raise self.error(
                        statement.subject,
                        "match on bool is not supported (Python matches True/False by identity while Host bool "
                        "values are np.bool_); use if/else",
                    )
                if not (
                    subject_type.kind in {"enum", "variant"}
                    or (subject_type.kind == "scalar" and subject_type.name in {"i32", "u32", "i64", "u64"})
                ):
                    raise self.error(
                        statement.subject,
                        f"match subject must be an enum, variant, or integer, not {subject_type.spelling}",
                    )
                if subject_type.kind == "variant":
                    vname = subject_type.name
                    all_arms = [label for label, _ in self.variants[vname]]
                    seen_arms: set[str] = set()
                    has_wildcard = False
                    for case in statement.cases:
                        if case.guard is not None:
                            raise self.error(case.guard, "match case guards are not supported")
                        if has_wildcard:
                            raise self.error(case.pattern, "wildcard case '_' must be the last case in match")
                        if (
                            isinstance(case.pattern, ast.MatchAs)
                            and case.pattern.pattern is None
                            and case.pattern.name is None
                        ):
                            has_wildcard = True
                            self.match_bindings[id(case)] = ()
                            case._vernon_variant_match = ((), ())  # type: ignore[attr-defined]
                            continue
                        if isinstance(case.pattern, ast.MatchOr):
                            tags: list[int] = []
                            for alt in case.pattern.patterns:
                                tag, arm_label, _ = self._match_variant_arm(alt, vname, allow_captures=False)
                                if arm_label in seen_arms:
                                    raise self.error(alt, f"duplicate match arm '{arm_label}' in union '{vname}'")
                                seen_arms.add(arm_label)
                                tags.append(tag)
                            self.match_bindings[id(case)] = ()
                            case._vernon_variant_match = (tuple(tags), ())  # type: ignore[attr-defined]
                        else:
                            tag, arm_label, bindings = self._match_variant_arm(case.pattern, vname, allow_captures=True)
                            if arm_label in seen_arms:
                                raise self.error(case.pattern, f"duplicate match arm '{arm_label}' in union '{vname}'")
                            seen_arms.add(arm_label)
                            self.match_bindings[id(case)] = tuple((vn, vt) for vn, _, vt in bindings)
                            case._vernon_variant_match = ((tag,), tuple(bindings))  # type: ignore[attr-defined]
                    missing_arms = [arm for arm in all_arms if arm not in seen_arms]
                    if not has_wildcard and missing_arms:
                        raise self.error(
                            statement,
                            f"non-exhaustive match on union '{vname}'; missing arm(s): {', '.join(missing_arms)}",
                        )
                    exhaustive = True
                    self.exhaustive_matches.add(id(statement))
                else:
                    seen_values: set[int] = set()
                    has_wildcard = False
                    for case in statement.cases:
                        if case.guard is not None:
                            raise self.error(case.guard, "match case guards are not supported")
                        if has_wildcard:
                            raise self.error(case.pattern, "wildcard case '_' must be the last case in match")
                        if (
                            isinstance(case.pattern, ast.MatchAs)
                            and case.pattern.pattern is None
                            and case.pattern.name is None
                        ):
                            has_wildcard = True
                            continue
                        alternatives = (
                            list(case.pattern.patterns) if isinstance(case.pattern, ast.MatchOr) else [case.pattern]
                        )
                        for alt in alternatives:
                            matched = self._match_pattern_value(alt, subject_type, environment)
                            if matched in seen_values:
                                raise self.error(alt, f"duplicate match case value {matched}")
                            seen_values.add(matched)
                    exhaustive = has_wildcard
                    if exhaustive:
                        self.exhaustive_matches.add(id(statement))
                before = environment.copy()
                case_envs: list[dict[str, InferenceType]] = []
                all_bodies: list[ast.stmt] = []
                bound_in_match: set[str] = set()
                for case in statement.cases:
                    case_env = before.copy()
                    for var_name, var_type in self.match_bindings.get(id(case), ()):
                        case_env[var_name] = var_type
                        bound_in_match.add(var_name)
                    returns.extend(self._statements(case.body, case_env, loop_depth))
                    case_envs.append(case_env)
                    all_bodies.extend(case.body)
                if not exhaustive:
                    case_envs.append(before.copy())
                branch_merges = []
                assigned = assigned_names(all_bodies) | bound_in_match
                common_names = set.intersection(*(set(env.keys()) for env in case_envs)) if case_envs else set()
                for name in sorted(common_names & assigned):
                    merged_type = case_envs[0][name]
                    for env in case_envs[1:]:
                        next_merged = self._common_type(merged_type, env[name])
                        if next_merged is None:
                            raise self.error(statement, f"match local '{name}' has incompatible types")
                        merged_type = next_merged
                    environment[name] = merged_type
                    branch_merges.append(BranchMerge(name, default_type(merged_type)))
                self.statement_merges[id(statement)] = tuple(branch_merges)
            elif isinstance(statement, ast.While):
                self._reject_bool_tensor(statement.test, self._expression(statement.test, environment))
                before = environment.copy()
                loop_environment = before.copy()
                loop_returns: list[InferenceType | None] = []
                assigned = assigned_names(statement.body)
                for _ in range(8):
                    candidate = loop_environment.copy()
                    loop_returns = self._statements(statement.body, candidate, loop_depth + 1)
                    merged_environment = before.copy()
                    for name in sorted(before.keys() & candidate.keys() & assigned):
                        merged = self._common_type(before[name], candidate[name])
                        if merged is None:
                            raise self.error(statement, f"loop local '{name}' has incompatible types")
                        merged_environment[name] = merged
                    if merged_environment == loop_environment:
                        break
                    loop_environment = merged_environment
                else:
                    raise self.error(statement, "loop-carried type inference did not converge")
                else_returns = self._merge_loop_else(statement, before, loop_environment, loop_depth)
                environment.update(loop_environment)
                self.statement_merges[id(statement)] = tuple(
                    BranchMerge(name, default_type(loop_environment[name]))
                    for name in sorted(before.keys() & loop_environment.keys() & assigned)
                )
                returns.extend((*loop_returns, *else_returns))
            elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                raise self.error(statement, "nested function definitions are not supported")
            elif isinstance(statement, ast.For):
                if self._infer_target_for_loop(statement, environment, loop_depth, returns):
                    continue
                if not isinstance(statement.target, ast.Name):
                    raise self.error(statement.target, "for loop target must be a local name")
                is_range = (
                    isinstance(statement.iter, ast.Call)
                    and dotted_name(statement.iter.func) == "range"
                    and 1 <= len(statement.iter.args) <= 3
                    and not statement.iter.keywords
                )
                calls_range = isinstance(statement.iter, ast.Call) and dotted_name(statement.iter.func) == "range"
                iterated = None if calls_range or not self.host else self._expression(statement.iter, environment)
                if isinstance(iterated, ConcreteType) and iterated.kind == "list":
                    element = iterated.arguments[0]
                    assert isinstance(element, ConcreteType)
                    range_type = element
                elif not is_range:
                    if (
                        isinstance(statement.iter, ast.Call)
                        and call_name(statement.iter.func) == "static"
                        and "static" not in self.functions
                    ):
                        raise self.error(
                            statement.iter,
                            "vd.static loops expand when a module is loaded; compile the file, not a source string",
                        )
                    raise self.error(
                        statement.iter,
                        "for loops require range(stop), range(start, stop), or range(start, stop, step)"
                        + (", or a list" if self.host else ""),
                    )
                else:
                    range_type = ConcreteType("scalar", "i32")
                for argument in statement.iter.args if is_range else ():  # type: ignore[union-attr]
                    inferred_argument = self._expression(argument, environment)
                    concrete_argument = default_type(inferred_argument)
                    if concrete_argument.kind != "scalar" or not concrete_argument.is_integer:
                        raise self.error(argument, "range arguments must be i32 Values or integer literals")
                    if concrete_argument.name == "u32":
                        raise self.error(argument, "range u32 arguments require an explicit i32 conversion")
                    self._constrain_literal(argument, range_type)
                if is_range and len(statement.iter.args) == 3 and self._is_literal_zero(statement.iter.args[2]):  # type: ignore[union-attr]
                    raise self.error(statement.iter.args[2], "range step must not be zero")
                before = environment.copy()
                loop_environment = {**before, statement.target.id: range_type}
                loop_returns: list[InferenceType | None] = []
                assigned = assigned_names(statement.body)
                for _ in range(8):
                    candidate = loop_environment.copy()
                    loop_returns = self._statements(statement.body, candidate, loop_depth + 1)
                    merged_environment = before.copy()
                    for name in sorted(before.keys() & candidate.keys() & assigned):
                        merged = self._common_type(before[name], candidate[name])
                        if merged is None:
                            raise self.error(statement, f"loop local '{name}' has incompatible types")
                        merged_environment[name] = merged
                    next_environment = {**merged_environment, statement.target.id: range_type}
                    if next_environment == loop_environment:
                        break
                    loop_environment = next_environment
                else:
                    raise self.error(statement, "loop-carried type inference did not converge")
                else_returns = self._merge_loop_else(
                    statement, before, loop_environment, loop_depth, excluded_name=statement.target.id
                )
                environment.update(
                    {name: value for name, value in loop_environment.items() if name != statement.target.id}
                )
                self.statement_merges[id(statement)] = tuple(
                    BranchMerge(name, default_type(loop_environment[name]))
                    for name in sorted(before.keys() & loop_environment.keys() & assigned)
                )
                returns.extend((*loop_returns, *else_returns))
        return returns

    def _merge_loop_else(
        self,
        statement: ast.While | ast.For,
        before: dict[str, InferenceType],
        loop_environment: dict[str, InferenceType],
        loop_depth: int,
        *,
        excluded_name: str | None = None,
    ) -> list[InferenceType | None]:
        else_environment = {name: value for name, value in loop_environment.items() if name != excluded_name}
        else_returns = self._statements(statement.orelse, else_environment, loop_depth)
        for name in sorted(before.keys() & else_environment.keys() & assigned_names(statement.orelse)):
            merged = self._common_type(loop_environment[name], else_environment[name])
            if merged is None:
                raise self.error(statement, f"loop-else local '{name}' has incompatible types")
            loop_environment[name] = merged
        return else_returns

    @staticmethod
    def _is_literal_zero(node: ast.expr) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, int) and not isinstance(node.value, bool) and node.value == 0
        return (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, (ast.UAdd, ast.USub))
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int)
            and not isinstance(node.operand.value, bool)
            and node.operand.value == 0
        )

    def _bind_destructuring(
        self,
        target: ast.Tuple | ast.List,
        value_type: InferenceType,
        environment: dict[str, InferenceType],
    ) -> None:
        if not isinstance(value_type, ConcreteType) or value_type.kind != "tuple":
            raise self.error(target, "assignment target destructuring requires a Tuple value")
        if len(target.elts) != len(value_type.arguments):
            raise self.error(target, "Tuple destructuring arity does not match the value")
        for item, element in zip(target.elts, value_type.arguments, strict=True):
            assert isinstance(element, ConcreteType)
            if isinstance(item, ast.Name):
                previous = environment.get(item.id)
                merged = self._common_type(previous, element) if previous is not None else element
                if merged is None:
                    raise self.error(item, f"local '{item.id}' has incompatible assignment types")
                environment[item.id] = merged
            elif isinstance(item, (ast.Tuple, ast.List)):
                self._bind_destructuring(item, element, environment)
            else:
                raise self.error(item, "Tuple destructuring targets must be local names")

    def _expression(
        self,
        node: ast.expr,
        environment: dict[str, InferenceType],
        *,
        expected: ConcreteType | None = None,
    ) -> InferenceType:
        result = self._infer_expression(node, environment, expected=expected)
        operation = self._operation(node)
        self.expression_records[id(node)] = (node, result, operation)
        if isinstance(result, ConcreteType) and isinstance(node, ast.BinOp):
            self._constrain_literal(node.left, element_type(result))
            self._constrain_literal(node.right, element_type(result))
        return result

    def _infer_expression(
        self,
        node: ast.expr,
        environment: dict[str, InferenceType],
        *,
        expected: ConcreteType | None = None,
    ) -> InferenceType:
        if isinstance(node, ast.Name):
            if node.id in environment:
                return environment[node.id]
            if node.id in self.const_tables:
                return self.const_tables[node.id]
            raise self.error(node, f"cannot infer unknown value '{node.id}'")
        if (target_type := self._infer_target_expression(node, environment)) is not None:
            return target_type
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bool, int, float)):
                return literal(node.value)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.MatMult):
                left = self._expression(node.left, environment)
                right = self._expression(node.right, environment)
                return self._matmul_types(node, left, right)
            left = self._expression(node.left, environment)
            right = self._expression(node.right, environment)
            if (isinstance(left, ConcreteType) and left.kind in {"optional", "none"}) or (
                isinstance(right, ConcreteType) and right.kind in {"optional", "none"}
            ):
                raise self.error(
                    node,
                    f"cannot apply operator to {describe(left)} and {describe(right)}; narrow with 'is not None' first",
                )
            common = self._common_type(left, right, division=isinstance(node.op, ast.Div))
            if common is None:
                raise self.error(node, f"no safe common type for {describe(left)} and {describe(right)}")
            return common
        if isinstance(node, ast.UnaryOp):
            operand = self._expression(node.operand, environment)
            if isinstance(node.op, ast.Not):
                self._require_bool(node.operand, operand, "not operand must be a bool Value")
                return _scalar("bool")
            if isinstance(operand, ConcreteType) and operand.kind in {"optional", "none"}:
                raise self.error(
                    node, f"cannot apply unary operator to {describe(operand)}; narrow with 'is not None' first"
                )
            return operand
        if isinstance(node, ast.BoolOp):
            cur_env = environment
            for value in node.values:
                self._require_bool(value, self._expression(value, cur_env), "and/or operands must be bool Values")
                guard = self._none_guard(value, cur_env)
                if guard is not None:
                    g_name, g_inner, narrows_then = guard
                    if (isinstance(node.op, ast.And) and narrows_then) or (
                        isinstance(node.op, ast.Or) and not narrows_then
                    ):
                        cur_env = {**cur_env, g_name: g_inner}
            return _scalar("bool")
        if isinstance(node, ast.IfExp):
            self._require_bool(
                node.test,
                self._expression(node.test, environment),
                "conditional expression condition must be a bool Value",
            )
            then_env = environment
            else_env = environment
            guard = self._none_guard(node.test, environment)
            if guard is not None:
                guard_name, guard_inner, narrows_then = guard
                if narrows_then:
                    then_env = {**environment, guard_name: guard_inner}
                else:
                    else_env = {**environment, guard_name: guard_inner}
            then_type = self._expression(node.body, then_env)
            else_type = self._expression(node.orelse, else_env)
            result = self._common_type(then_type, else_type)
            if (
                result is None
                and expected is not None
                and expected.kind == "variant"
                and self._can_convert(then_type, expected)
                and self._can_convert(else_type, expected)
            ):
                result = expected
            if result is None:
                raise self.error(node, "conditional expression branches have incompatible types")
            result = default_type(result)
            self._constrain_literal(node.body, result)
            self._constrain_literal(node.orelse, result)
            return result
        if isinstance(node, ast.Compare):
            left = self._expression(node.left, environment)
            result = _scalar("bool")
            for value in node.comparators:
                right = self._expression(value, environment)
                common = self._common_type(left, right)
                if common is None:
                    raise self.error(node, f"no safe common type for {describe(left)} and {describe(right)}")
                self._constrain_literal(node.left, common)
                self._constrain_literal(value, common)
                left = right
                common = default_type(common)
                # Tensors compare element by element, as in numpy, WGSL and HLSL.
                if isinstance(common, ConcreteType) and common.kind == "tensor":
                    if len(node.ops) != 1:
                        raise self.error(node, "Tensor comparisons cannot be chained")
                    result = ConcreteType("tensor", "Tensor", (_scalar("bool"), *common.arguments[1:]))
            return result
        if isinstance(node, ast.Tuple):
            if not node.elts:
                raise self.error(node, "Tuple values must contain at least one element")
            return ConcreteType(
                "tuple",
                "Tuple",
                tuple(default_type(self._expression(element, environment)) for element in node.elts),
            )
        if isinstance(node, ast.Subscript):
            value_type = self._expression(node.value, environment)
            if isinstance(value_type, ConcreteType) and value_type.kind == "tuple":
                index = self._const_int_literal(node.slice)
                if index is None:
                    raise self.error(node.slice, "Tuple indexing requires an integer literal")
                if index < 0:
                    index += len(value_type.arguments)
                if index < 0 or index >= len(value_type.arguments):
                    raise self.error(node.slice, "Tuple index is out of bounds")
                element = value_type.arguments[index]
                assert isinstance(element, ConcreteType)
                return element
            if (
                isinstance(value_type, ConcreteType)
                and (target_sub := self._infer_target_subscript(node, value_type, environment)) is not None
            ):
                return target_sub
            if isinstance(value_type, ConcreteType) and value_type.kind == "tensor":
                indices = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                rank = len(value_type.arguments) - 1
                scalar = isinstance(value_type.arguments[0], ConcreteType) and value_type.arguments[0].kind == "scalar"
                if scalar or is_slicing(indices, rank) or len(indices) > rank:
                    return self._selection_type(node, indices, value_type, environment)
            self._infer_indices(node.slice, environment)
            if (
                isinstance(value_type, ConcreteType)
                and value_type.kind == "tensor_view"
                and value_type.arguments[2] == "write"
            ):
                raise self.error(node, "cannot load through a write-only TensorView")
            if isinstance(value_type, ConcreteType) and value_type.kind == "tensor_view":
                block = self._view_subtensor_type(node, value_type)
                if block is not None:
                    return block
            if isinstance(value_type, ConcreteType) and value_type.kind in {"tensor", "tensor_view", "list"}:
                if value_type.kind == "list" and isinstance(node.slice, ast.Tuple):
                    raise self.error(node.slice, "a list takes one index")
                element = value_type.arguments[0]
                assert isinstance(element, ConcreteType)
                return element
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in self.enums
            and node.value.id not in environment
        ):
            if node.attr not in self.enums[node.value.id]:
                raise self.error(node, f"enum '{node.value.id}' has no member '{node.attr}'")
            return ConcreteType("enum", node.value.id)
        if isinstance(node, ast.Attribute):
            value_type = self._expression(node.value, environment)
            if isinstance(value_type, ConcreteType) and value_type.kind == "host_error":
                if node.attr != "status":
                    raise self.error(node, f"HostError has no attribute '{node.attr}' (only '.status')")
                return _scalar("i32")
            if isinstance(value_type, ConcreteType) and value_type.kind == "storage":
                if node.attr != "shape":
                    raise self.error(node, f"TensorStorage has no attribute '{node.attr}'")
                extents = value_type.arguments[1]
                assert isinstance(extents, tuple)
                return ConcreteType("tuple", "Tuple", (_scalar("i32"),) * len(extents))
            if isinstance(value_type, ConcreteType) and value_type.kind == "struct":
                fields = dict(self.structs.get(value_type.name, ()))
                if node.attr in fields:
                    return fields[node.attr]
            if node.attr == "shape":
                rank = _shape_rank(value_type)
                if rank is None:
                    raise self.error(node, "shape requires a Tensor or TensorView")
                if rank < 1:
                    raise self.error(node, "shape requires rank >= 1")
                return ConcreteType("tensor", "Tensor", (_scalar("u32"), rank))
            if (
                isinstance(value_type, ConcreteType)
                and value_type.kind == "tensor"
                and set(node.attr) <= set("xyzwrgba")
            ):
                element = _element(value_type)
                return element if len(node.attr) == 1 else ConcreteType("tensor", "Tensor", (element, len(node.attr)))
        if isinstance(node, ast.Call):
            return self._call(node, environment)
        raise self.error(node, f"cannot infer expression syntax: {type(node).__name__}")

    def _value_constructor(self, node: ast.Call, environment: dict[str, InferenceType], name: str) -> ConcreteType:
        """The Tensor of `vd.tensor.zeros(T, shape)`, `vd.tensor.full(T, shape, value)` or `vd.tensor.eye(T, n)`."""

        arity, spelling = VALUE_CONSTRUCTORS[name]
        if len(node.args) != arity or node.keywords:
            raise self.error(node, f"a Tensor constructor is spelled vd.{spelling}")
        name = f"vd.{name}"
        element = self.parse_type(node.args[0])
        if element.kind != "scalar":
            raise self.error(node.args[0], f"{name} needs a scalar element type; {element.spelling} is not one")

        def extent(item: ast.expr) -> int:
            if not isinstance(item, ast.Constant) or type(item.value) is not int or item.value <= 0:
                raise self.error(item, f"{name} extents must be positive compile-time integers")
            return item.value

        if name == "vd.tensor.eye":
            size = extent(node.args[1])
            return ConcreteType("tensor", "Tensor", (element, size, size))
        shape_node = node.args[1]
        items = shape_node.elts if isinstance(shape_node, ast.Tuple) else [shape_node]
        shape = tuple(extent(item) for item in items)
        if name == "vd.tensor.full":
            value = self._expression(node.args[2], environment)
            if not self._can_convert(value, element):
                raise self.error(node.args[2], f"cannot fill a Tensor of {element.spelling} with {describe(value)}")
            self._constrain_literal(node.args[2], element)
        return ConcreteType("tensor", "Tensor", (element, *shape))

    def _selection_type(
        self,
        node: ast.Subscript,
        indices: list[ast.expr],
        container: ConcreteType,
        environment: dict[str, InferenceType],
    ) -> ConcreteType:
        """The type `v[...]` selects from a Tensor value or a TensorStorage with slices among its indices: the
        element for no kept axis, otherwise a Tensor of the kept lengths."""

        element = container.arguments[0]
        assert isinstance(element, ConcreteType)
        extents = (
            [int(extent) for extent in container.arguments[1:]]  # type: ignore[arg-type]
            if container.kind == "tensor"
            else [extent if isinstance(extent, int) else None for extent in container.arguments[1]]  # type: ignore[union-attr]
        )
        if element.kind != "scalar":
            raise self.error(node, f"slicing selects scalar elements; {container.spelling} has {element.spelling}")
        shape = selection_shape(self._selection_plan(node, indices, extents, environment))
        return ConcreteType("tensor", "Tensor", (element, *shape)) if shape else element

    def _selection_plan(
        self,
        node: ast.Subscript,
        indices: list[ast.expr],
        extents: list[int | None],
        environment: dict[str, InferenceType],
    ) -> list[AxisSelection]:
        try:
            plan = plan_selection(node, indices, extents)
        except SelectionError as error:
            raise self.error(error.node, str(error)) from None
        for axis in plan:
            if isinstance(axis, AxisRange):
                continue
            index_node = axis.node if isinstance(axis, AxisIndex) else axis.start
            if isinstance(axis, AxisWindow) and any(isinstance(part, ast.Call) for part in ast.walk(index_node)):
                # Python evaluates the start twice, once in each bound, so it must not call anything.
                raise self.error(index_node, "a window start has no calls; bind the start to a local first")
            if not default_type(self._expression(index_node, environment)).is_integer:
                raise self.error(index_node, "Tensor index must be an integer")
        starts = {id(axis.start) for axis in plan if isinstance(axis, AxisWindow)}
        for index in indices:
            if isinstance(index, ast.Slice):
                for bound in (index.lower, index.upper, index.step):
                    if bound is not None and id(bound) not in starts:
                        self._expression(bound, environment)
        return plan

    def _require_block(self, node: ast.expr, value: InferenceType, block: ConcreteType, what: str) -> None:
        """A value written into a selection of type `block`: a scalar for every element, or a Tensor of the
        selection's shape."""

        element = block.arguments[0] if block.kind == "tensor" else block
        assert isinstance(element, ConcreteType)
        if block.kind == "tensor" and isinstance(value, ConcreteType) and value.kind == "tensor":
            if value.arguments[1:] != block.arguments[1:]:
                raise self.error(node, f"cannot {what} {describe(value)} into a selection of {block.spelling}")
            value_element = value.arguments[0]
            assert isinstance(value_element, ConcreteType)
            if not self._can_convert(value_element, element):
                raise self.error(node, f"cannot {what} {describe(value)} into a selection of {block.spelling}")
            return
        if not self._can_convert(value, element):
            raise self.error(node, f"cannot {what} {describe(value)} into {block.spelling}")
        self._constrain_literal(node, element)

    def _infer_indices(self, node: ast.expr, environment: dict[str, InferenceType]) -> None:
        indices = list(node.elts) if isinstance(node, ast.Tuple) else [node]
        for index in indices:
            if isinstance(index, ast.Slice):
                raise self.error(index, "slices select from a Tensor value or a TensorStorage")
            index_type = self._expression(index, environment)
            concrete = default_type(index_type)
            if not concrete.is_integer:
                raise self.error(index, "index must be an integer")

    @staticmethod
    def _operation(node: ast.expr) -> str | None:
        if isinstance(node, ast.BinOp):
            return {
                ast.Add: "add",
                ast.Sub: "sub",
                ast.Mult: "mul",
                ast.Div: "div",
                ast.FloorDiv: "floordiv",
                ast.Mod: "mod",
                ast.Pow: "pow",
                ast.BitAnd: "bitand",
                ast.BitOr: "bitor",
                ast.BitXor: "bitxor",
                ast.LShift: "lshift",
                ast.RShift: "rshift",
            }.get(type(node.op))
        if isinstance(node, ast.UnaryOp):
            return {ast.Not: "not", ast.USub: "neg", ast.Invert: "invert"}.get(type(node.op), "identity")
        if isinstance(node, ast.BoolOp):
            return "and" if isinstance(node.op, ast.And) else "or"
        if isinstance(node, ast.IfExp):
            return "conditional"
        if isinstance(node, ast.Compare):
            return type(node.ops[0]).__name__.lower() if node.ops else "compare"
        if isinstance(node, ast.Subscript):
            return "index"
        if isinstance(node, ast.Attribute):
            return "attribute"
        if isinstance(node, ast.Call):
            return call_name(node.func)
        if isinstance(node, ast.Tuple):
            return "tuple"
        if isinstance(node, ast.Constant):
            return "constant"
        if isinstance(node, ast.Name):
            return "name"
        return None

    def _constrain_literal(self, node: ast.expr, expected: InferenceType) -> None:
        if not isinstance(expected, ConcreteType):
            return
        if expected.kind == "optional":
            inner = expected.arguments[0]
            assert isinstance(inner, ConcreteType)
            self._constrain_literal(node, inner)
            return
        if expected.kind == "variant":
            record = self.expression_records.get(id(node))
            if record is not None:
                member = resolve_variant_member(record[1], expected.name, self._variant_members)
                if member is not None:
                    self._constrain_literal(node, member)
            return
        tuple_elements = (
            node.elts
            if isinstance(node, ast.Tuple)
            else node.args
            if isinstance(node, ast.Call) and call_name(node.func) == "Tuple"
            else None
        )
        if tuple_elements is not None and expected.kind == "tuple" and len(tuple_elements) == len(expected.arguments):
            for element, element_expected in zip(tuple_elements, expected.arguments, strict=True):
                assert isinstance(element_expected, ConcreteType)
                self._constrain_literal(element, element_expected)
            self.expression_records[id(node)] = (node, expected, "Tuple" if isinstance(node, ast.Call) else "tuple")
            return
        record = self.expression_records.get(id(node))
        if record is None:
            return
        source, inferred, operation = record
        if not isinstance(inferred, ConcreteType):
            concrete = contextualize(inferred, expected)
            self.expression_records[id(node)] = (source, concrete, operation)
            # A literal-typed operator takes its type from its literal operands, which lowering emits with their
            # own records, so the context has to reach them too.
            if isinstance(node, ast.BinOp):
                self._constrain_literal(node.left, element_type(concrete))
                self._constrain_literal(node.right, element_type(concrete))
            elif isinstance(node, ast.UnaryOp) and not isinstance(node.op, ast.Not):
                self._constrain_literal(node.operand, concrete)

    def _receiver(self, node: ast.expr, environment: dict[str, InferenceType]) -> bool:
        """Whether `node` is a value expression rather than a module path such as `vd.texture_sample`."""
        while isinstance(node, ast.Attribute):
            node = node.value
        return not isinstance(node, ast.Name) or node.id in environment or node.id in self.const_tables

    def _resolve_method(self, node: ast.Call, environment: dict[str, InferenceType]) -> bool:
        if not isinstance(node.func, ast.Attribute) or not self._receiver(node.func.value, environment):
            return False
        receiver = self._expression(node.func.value, environment)
        if not isinstance(receiver, ConcreteType) or receiver.kind not in {"struct", "handle"}:
            return False
        # A handle's methods are the externs its class body declares, which take it first.
        helper = self.methods.get(receiver.name, {}).get(node.func.attr)
        if helper is None:
            chain = " -> ".join(key[0] for key in self.active)
            suffix = f" (in helper specialization {chain})" if chain else ""
            raise self.error(node.func, f"'{receiver.name}' has no method '{node.func.attr}'{suffix}")
        # A generic extern method was specialized for its type argument, which the call then drops.
        specialized = getattr(node, "_vernon_method_generics", {}).get(helper)
        if specialized is not None:
            helper, position = specialized
            del node.args[position]
        node.args = [node.func.value, *node.args]
        node.func = copy_location(ast.Name(id=helper, ctx=ast.Load()), node.func)
        return True

    def _reject_value_write(self, target: ast.Subscript, container: InferenceType) -> None:
        if isinstance(container, ConcreteType) and container.kind == "tensor":
            name = ast.unparse(target.value)
            index = ast.unparse(target.slice)
            raise self.error(
                target,
                f"{name} is a Tensor value, which is never written into; build a new one with "
                f"{name} = {name}.at[{index}].set(x), or hold the elements in a TensorStorage",
            )

    def _tensor_update(self, node: ast.Call, environment: dict[str, InferenceType]) -> InferenceType | None:
        """The type of `v.at[...].set(x)` or `.add(x)`, a new Tensor with the selected elements replaced; None when
        `node` is not one. The `at` attribute and its subscript are syntax only and get no type of their own."""

        update = tensor_update_parts(node)
        if update is None:
            return None
        tensor_node, index_nodes, method = update
        tensor = self._expression(tensor_node, environment)
        if not isinstance(tensor, ConcreteType) or tensor.kind != "tensor":
            raise self.error(tensor_node, f"only a Tensor value has .at[...]; {describe(tensor)} is not one")
        if method not in {"set", "add"}:
            raise self.error(node.func, f".at[...] has set(x) and add(x), not {method}")
        if len(node.args) != 1 or node.keywords:
            raise self.error(node, f".at[...].{method} takes one value")
        element = tensor.arguments[0]
        assert isinstance(element, ConcreteType)
        if element.kind != "scalar":
            raise self.error(tensor_node, f".at[...] updates scalar elements; {tensor.spelling} has {element.spelling}")
        if method == "add" and element.name == "bool":
            raise self.error(node.func, ".at[...].add needs numeric elements")
        assert isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Subscript)
        extents = [int(extent) for extent in tensor.arguments[1:]]  # type: ignore[arg-type]
        shape = selection_shape(self._selection_plan(node.func.value, index_nodes, extents, environment))
        block = ConcreteType("tensor", "Tensor", (element, *shape)) if shape else element
        self._require_block(node.args[0], self._expression(node.args[0], environment), block, method)
        return tensor

    def _struct_replace(self, node: ast.Call, environment: dict[str, InferenceType]) -> InferenceType:
        if len(node.args) != 1 or not node.keywords or any(keyword.arg is None for keyword in node.keywords):
            raise self.error(node, "replace takes a Struct and the fields to change, as in replace(p, x=1.0)")
        struct = self._expression(node.args[0], environment)
        if not isinstance(struct, ConcreteType) or struct.kind != "struct" or struct.name not in self.structs:
            raise self.error(node.args[0], f"replace takes a Struct value; {describe(struct)} is not one")
        fields = dict(self.structs[struct.name])
        for keyword in node.keywords:
            expected = fields.get(keyword.arg or "")
            if expected is None:
                raise self.error(keyword.value, f"{struct.name} has no field '{keyword.arg}'")
            value = self._expression(keyword.value, environment)
            if not self._can_convert(value, expected):
                raise self.error(keyword.value, f"cannot pass {describe(value)} as {expected.spelling}")
            self._constrain_literal(keyword.value, expected)
        return struct

    def _field_keywords(
        self, node: ast.Call, name: str, environment: dict[str, InferenceType], positional: set[str]
    ) -> set[str]:
        """Types the `field=value` keywords of a constructor of `name`; `positional` are the fields set before."""

        fields = dict(self.structs[name])
        named: set[str] = set()
        for keyword in node.keywords:
            if keyword.arg is None:
                raise self.error(keyword.value, f"{name}(...) names each field it sets")
            expected = fields.get(keyword.arg)
            if expected is None:
                raise self.error(keyword.value, f"{name} has no field '{keyword.arg}'")
            if keyword.arg in positional or keyword.arg in named:
                raise self.error(keyword.value, f"{name}(...) sets field '{keyword.arg}' twice")
            named.add(keyword.arg)
            value = self._expression(keyword.value, environment)
            if not self._can_convert(value, expected):
                raise self.error(keyword.value, f"cannot pass {describe(value)} as {expected.spelling}")
            self._constrain_literal(keyword.value, expected)
        return named

    def _leading_intrinsic(
        self, node: ast.Call, environment: dict[str, InferenceType], name: str
    ) -> InferenceType | None:
        """The type of the intrinsics that type their arguments themselves; None for any other call."""

        if name in {"Tensor", "Vector", "Matrix"}:
            return self._aggregate(node, environment, name)
        if name in VALUE_CONSTRUCTORS:
            return self._value_constructor(node, environment, name)
        return self._infer_target_leading_intrinsic(node, environment, name)

    def _matmul_types(self, node: ast.AST, left: InferenceType, right: InferenceType) -> InferenceType:
        if not isinstance(left, ConcreteType) or left.kind != "tensor":
            raise self.error(node, "matmul left operand must be a non-scalar Tensor")
        if not isinstance(right, ConcreteType) or right.kind != "tensor":
            raise self.error(node, "matmul right operand must be a non-scalar Tensor")
        result_shape = matmul_shape(left.arguments[1:], right.arguments[1:])
        element = common_type(_element(left), _element(right))
        if result_shape is None:
            raise self.error(node, "matmul operands have incompatible core or batch dimensions")
        if not isinstance(element, ConcreteType) or element.kind != "scalar":
            raise self.error(node, "matmul operands have incompatible element types")
        if result_shape:
            return ConcreteType("tensor", "Tensor", (element, *result_shape))
        return element

    def _call(self, node: ast.Call, environment: dict[str, InferenceType]) -> InferenceType:
        if (update := self._tensor_update(node, environment)) is not None:
            return update
        if (container := self._infer_target_pre_call(node, environment)) is not None:
            return container
        self._resolve_method(node, environment)
        name = getattr(node, "_vernon_generic_name", call_name(node.func))
        defined = name in self.functions or name in self.generic or name in self.value_generics
        # Python mode runs `vd.X` as the intrinsic even where the module defines its own `X`, while compiled calls
        # resolve by name, so the qualified spelling of a shadowed intrinsic would mean two different functions.
        if defined and isinstance(node.func, ast.Attribute) and not self._receiver(node.func, environment):
            raise self.error(
                node, f"this module's function '{name}' shadows '{ast.unparse(node.func)}'; rename the function"
            )
        if not defined and (intrinsic := self._leading_intrinsic(node, environment, name)) is not None:
            return intrinsic
        target_args = self._infer_target_call_arguments(node, name, environment)
        if target_args is not None:
            arguments = target_args
        else:
            arguments = [self._expression(argument, environment) for argument in node.args]
        if name == "Tuple":
            if not arguments:
                raise self.error(node, "Tuple values must contain at least one element")
            return ConcreteType("tuple", "Tuple", tuple(default_type(argument) for argument in arguments))
        if (
            isinstance(node.func, ast.Attribute)
            and name in {"norm", "normalize"}
            and (
                not isinstance(node.func.value, ast.Name)
                or node.func.value.id in environment
                or node.func.value.id in self.const_tables
            )
        ):
            arguments.insert(0, self._expression(node.func.value, environment))
        if name in self.value_generics:
            index = self.value_generics[name]
            if index >= len(arguments):
                raise self.error(node, f"'{name}' takes a @struct value at position {index}")
            value = arguments[index]
            if (
                not isinstance(value, ConcreteType)
                or value.kind != "struct"
                or f"{name}__{value.name}" not in self.functions
            ):
                raise self.error(node.args[index], f"'{name}' takes a @struct value, not {describe(value)}")
            name = f"{name}__{value.name}"
            node.func = copy_location(ast.Name(id=name, ctx=ast.Load()), node.func)
        if name in self.generic:
            symbol, result = self._specialize(name, tuple(arguments), node)
            node._vernon_generic_name = name
            node.func = copy_location(ast.Name(id=symbol, ctx=ast.Load()), node.func)
            if result is None:
                return ConcreteType("void", "void")
            return result
        if name in self.specialized_signatures:
            parameter_types, result = self.specialized_signatures[name]
            if len(arguments) != len(parameter_types):
                raise self.error(node, f"function '{name}' expects {len(parameter_types)} arguments")
            for source, inferred, expected in zip(node.args, arguments, parameter_types, strict=True):
                if not self._can_convert(inferred, expected):
                    raise self.error(node, f"cannot pass {describe(inferred)} as {expected.spelling}")
                self._constrain_literal(source, expected)
            return ConcreteType("void", "void") if result is None else result
        if name in self.functions:
            function = self.functions[name]
            if len(arguments) != len(function.args.args):
                raise self.error(node, f"function '{name}' expects {len(function.args.args)} arguments")
            for source, argument, parameter in zip(node.args, arguments, function.args.args, strict=True):
                if parameter.annotation is None:
                    raise self.error(
                        parameter, f"function '{name}' parameter {parameter.arg!r} requires a type annotation"
                    )
                expected = self.parse_type(parameter.annotation)
                if not self._can_convert(argument, expected):
                    if (
                        isinstance(argument, ConcreteType)
                        and argument.kind == "tensor_view"
                        and argument.arguments[3] == "workgroup"
                        and expected.kind == "tensor_view"
                    ):
                        raise self.error(
                            node,
                            f"cannot pass workgroup storage to '{name}' parameter {parameter.arg!r}: an annotated "
                            "TensorView parameter is device memory; leave the parameter unannotated",
                        )
                    raise self.error(node, f"cannot pass {describe(argument)} as {expected.spelling}")
                self._constrain_literal(source, expected)
            result = function.returns
            return (
                ConcreteType("void", "void")
                if result is None or (isinstance(result, ast.Constant) and result.value is None)
                else self.parse_type(result)
            )
        if name in self.variants:
            first_arm = self.variants[name][0][0] if self.variants[name] else "Member"
            raise self.error(
                node,
                f"union '{name}' cannot be constructed directly; construct one of its member types (e.g. {first_arm})",
            )
        if name in self.handles:
            if arguments:
                raise self.error(node, f"handle '{name}' constructs only the null handle and takes no arguments")
            return ConcreteType("handle", name)
        if name in {"int", "i32"}:
            return _scalar("i32")
        if name == "u32" and len(arguments) == 1 and isinstance(arguments[0], LiteralType):
            # Literals beyond i32 are only writable as the argument of a wider cast.
            self._constrain_literal(node.args[0], _scalar(name))
        if name == "u32":
            return _scalar(name)
        if (cast := self._infer_target_scalar_cast(node, name, arguments)) is not None:
            return cast
        if name in {"float", "f32"}:
            return _scalar("f32")
        if name in {"f16", "f64"}:
            return _scalar(name)
        if name in GENERATED_INTERFACE_CONTRACTS:
            if arguments:
                raise self.error(node, f"{name} does not accept arguments")
            return _contract_type(GENERATED_INTERFACE_CONTRACTS[name].type)
        if name == "replace" and name not in self.structs:
            return self._struct_replace(node, environment)
        if name in self.host_classes:
            if arguments:
                raise self.error(
                    node, f"{name}() names the fields it sets, as in {name}(field=value); the rest take their defaults"
                )
            self._field_keywords(node, name, environment, set())
            return ConcreteType("struct", name)
        if name in self.structs:
            fields = self.structs[name]
            if len(arguments) > len(fields):
                raise self.error(node, f"{name} constructor requires {len(fields)} arguments")
            for source, inferred, (_, expected) in zip(node.args, arguments, fields, strict=False):
                if not self._can_convert(inferred, expected):
                    raise self.error(node, f"cannot pass {describe(inferred)} as {expected.spelling}")
                self._constrain_literal(source, expected)
            if node.keywords and not self.host:
                raise self.error(node, f"device code constructs {name} from positional field values")
            positional = {field for field, _ in fields[: len(arguments)]}
            named = self._field_keywords(node, name, environment, positional)
            missing = [field for field, _ in fields if field not in positional and field not in named]
            if missing:
                raise self.error(node, f"{name} constructor requires {len(fields)} arguments; '{missing[0]}' is unset")
            return ConcreteType("struct", name)
        if name == "matmul":
            if len(arguments) != 2:
                raise self.error(node, "matmul requires two arguments")
            return self._matmul_types(node, arguments[0], arguments[1])
        if (builtin := self._infer_target_builtin_call(node, name, arguments)) is not None:
            return builtin
        if name in {"any", "all"}:
            if len(arguments) != 1 or default_type(_element(arguments[0])) != _scalar("bool"):
                raise self.error(node, f"{name} requires one bool or bool Tensor argument")
            return _scalar("bool")
        if name == "select":
            if len(arguments) != 3:
                raise self.error(node, "select requires a condition and two values")
            condition = default_type(arguments[0])
            if default_type(_element(condition)) != _scalar("bool"):
                raise self.error(node.args[0], "select condition must be a bool or bool Tensor")
            result = self._common_type(arguments[1], arguments[2])
            if result is None:
                raise self.error(node, "select values have incompatible types")
            result = default_type(result)
            if isinstance(condition, ConcreteType) and condition.kind == "tensor":
                shape = condition.arguments[1:]
                if isinstance(result, ConcreteType) and result.kind == "scalar":
                    result = ConcreteType("tensor", "Tensor", (result, *shape))
                elif not isinstance(result, ConcreteType) or result.kind != "tensor" or result.arguments[1:] != shape:
                    raise self.error(node, "select with a bool Tensor condition needs values of its shape")
            self._constrain_literal(node.args[1], _element(result))
            self._constrain_literal(node.args[2], _element(result))
            return result
        if name in {"isnan", "isfinite"}:
            if len(arguments) != 1:
                raise self.error(node, f"{name} requires one floating-point argument")
            operand = default_type(arguments[0])
            if (
                not isinstance(operand, ConcreteType)
                or operand.kind not in {"scalar", "tensor"}
                or not default_type(_element(operand)).is_float
            ):
                raise self.error(node, f"{name} requires one floating-point argument")
            if operand.kind == "scalar":
                return _scalar("bool")
            return ConcreteType("tensor", "Tensor", (_scalar("bool"), *operand.arguments[1:]))
        if name in _MATH_SIGNATURES:
            return self._math(node, name, arguments)
        if name in self.enums:
            raise self.error(node, f"an enum is not constructed from an integer; name a member, {name}.<member>")
        raise self.error(node, f"cannot infer call to '{name}'")

    def _math(self, node: ast.Call, name: str, arguments: list[InferenceType]) -> InferenceType:
        count, floating, operand = _MATH_SIGNATURES[name]
        requirement = f"{name} requires {_COUNTS[count]} {'floating-point' if floating else 'numeric'} {operand}"
        if len(arguments) != count:
            raise self.error(node, requirement)
        result = arguments[0]
        for argument in arguments[1:]:
            common = self._common_type(result, argument)
            if common is None:
                raise self.error(node, f"{name} arguments have incompatible types")
            result = common
        resolved = default_type(result)
        if not isinstance(resolved, ConcreteType):
            return result
        element = default_type(_element(resolved))
        if (
            resolved.kind not in ({"scalar", "tensor"} if operand.startswith("argument") else {"tensor"})
            or not isinstance(element, ConcreteType)
            or not (element.is_float or (not floating and element.is_integer))
            or (name == "cross" and resolved.arguments[1:] != (3,))
        ):
            raise self.error(node, requirement)
        return element if name in {"dot", "norm"} else result

    def _aggregate(
        self,
        node: ast.Call,
        environment: dict[str, InferenceType],
        name: str,
    ) -> ConcreteType:
        if len(node.args) != 1:
            raise self.error(node, f"{name} requires one sequence literal")
        if name == "Vector":
            sequence = node.args[0]
            if not isinstance(sequence, (ast.List, ast.Tuple)) or not sequence.elts:
                raise self.error(node, "Vector requires a non-empty sequence literal")
            values = [default_type(self._expression(value, environment)) for value in sequence.elts]
            all_scalar_or_vec = all(
                isinstance(value, ConcreteType)
                and (
                    value.kind == "scalar"
                    or (value.kind == "tensor" and len(value.arguments) == 2 and _element(value).kind == "scalar")
                )
                for value in values
            )
            if all_scalar_or_vec:
                element = _element(values[0])
                count = 0
                for value in values:
                    common = self._common_type(element, _element(value))
                    if common is None:
                        raise self.error(node, "Vector elements have incompatible types")
                    element = common
                    count += 1 if value.kind == "scalar" else int(value.arguments[1])
                element = default_type(element)
                for source, value in zip(sequence.elts, values, strict=True):
                    expected = (
                        element
                        if value.kind == "scalar"
                        else ConcreteType("tensor", "Tensor", (element, value.arguments[1]))
                    )
                    self._constrain_literal(source, expected)
                return ConcreteType("tensor", "Tensor", (element, count))
            # Non-scalar Pure SSA Vector (e.g., Vector[Struct, N], Vector[Tuple, N], Vector[Enum, N]).
            element = values[0]
            for value in values[1:]:
                common = self._common_type(element, value)
                if common is None:
                    raise self.error(node, "Vector elements have incompatible types")
                element = common
            element = default_type(element)
            if not is_pure_ssa_value(
                element,
                lambda struct: tuple(value for _, value in self.structs[struct]),
                host_only_structs=self.host_only_structs,
                allow_f16=not self.host,
            ):
                raise self.error(node, "Vector elements have incompatible types")
            for source in sequence.elts:
                self._constrain_literal(source, element)
            return ConcreteType("tensor", "Tensor", (element, len(sequence.elts)))
        if name == "Tensor" and not isinstance(node.args[0], (ast.List, ast.Tuple)):
            element = default_type(self._expression(node.args[0], environment))
            if not is_pure_ssa_value(
                element,
                lambda struct: tuple(value for _, value in self.structs[struct]),
                host_only_structs=self.host_only_structs,
                allow_f16=not self.host,
            ):
                raise self.error(node, "Tensor element has an incompatible type")
            self._constrain_literal(node.args[0], element)
            return ConcreteType("tensor", "Tensor", (element,))
        literal = rectangular_literal(node.args[0])
        if literal is None:
            raise self.error(node, f"{name} requires a non-empty rectangular sequence literal")
        elements, shape = literal
        expected_rank = {"Vector": 1, "Matrix": 2}.get(name)
        if expected_rank is not None and len(shape) != expected_rank:
            raise self.error(node, f"{name} requires a rank-{expected_rank} sequence literal")
        element = self._expression(elements[0], environment)
        for value in elements[1:]:
            common = self._common_type(element, self._expression(value, environment))
            if common is None:
                raise self.error(node, f"{name} elements have incompatible types")
            element = common
        element = default_type(element)
        if not is_pure_ssa_value(
            element,
            lambda struct: tuple(value for _, value in self.structs[struct]),
            host_only_structs=self.host_only_structs,
            allow_f16=not self.host,
        ):
            raise self.error(node, f"{name} elements have incompatible types")
        for value in elements:
            self._constrain_literal(value, element)
        return ConcreteType("tensor", "Tensor", (element, *shape))

    def _unify_typevar(
        self,
        annotation: ast.expr,
        inferred: InferenceType,
        tv_names: frozenset[str],
        bindings: dict[str, ConcreteType],
        call: ast.Call,
        allow_literal: bool,
    ) -> None:
        while (
            isinstance(annotation, ast.Subscript)
            and (dotted_name(annotation.value) or "").split(".")[-1] == "Annotated"
        ):
            if isinstance(annotation.slice, ast.Tuple) and annotation.slice.elts:
                annotation = annotation.slice.elts[0]
            else:
                break
        if isinstance(annotation, ast.Name) and annotation.id in tv_names:
            tv = annotation.id
            if isinstance(inferred, ConcreteType):
                existing = bindings.get(tv)
                if existing is None:
                    bindings[tv] = inferred
                elif not self._can_convert(inferred, existing):
                    raise self.error(
                        call, f"type variable '{tv}' bound to {existing.spelling}, cannot pass {describe(inferred)}"
                    )
            else:
                existing = bindings.get(tv)
                if existing is not None:
                    if not self._can_convert(inferred, existing):
                        raise self.error(
                            call, f"type variable '{tv}' bound to {existing.spelling}, cannot pass {describe(inferred)}"
                        )
                elif allow_literal:
                    bindings[tv] = default_type(inferred)
            return
        if not isinstance(inferred, ConcreteType):
            return
        if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
            left_none = isinstance(annotation.left, ast.Constant) and annotation.left.value is None
            right_none = isinstance(annotation.right, ast.Constant) and annotation.right.value is None
            if (left_none or right_none) and inferred.kind == "optional":
                inner_ann = annotation.right if left_none else annotation.left
                inner_ty = inferred.arguments[0]
                assert isinstance(inner_ty, ConcreteType)
                self._unify_typevar(inner_ann, inner_ty, tv_names, bindings, call, allow_literal)
            return
        if isinstance(annotation, ast.Subscript):
            head = (dotted_name(annotation.value) or "").split(".")[-1]
            items = list(annotation.slice.elts) if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
            if head == "Optional" and len(items) == 1 and inferred.kind == "optional":
                inner_ty = inferred.arguments[0]
                assert isinstance(inner_ty, ConcreteType)
                self._unify_typevar(items[0], inner_ty, tv_names, bindings, call, allow_literal)
            elif head == "list" and len(items) == 1 and inferred.kind == "list":
                elem_ty = inferred.arguments[0]
                assert isinstance(elem_ty, ConcreteType)
                self._unify_typevar(items[0], elem_ty, tv_names, bindings, call, allow_literal)
            elif head == "dict" and len(items) == 2 and inferred.kind == "dict":
                k_ty, v_ty = inferred.arguments
                assert isinstance(k_ty, ConcreteType) and isinstance(v_ty, ConcreteType)
                self._unify_typevar(items[0], k_ty, tv_names, bindings, call, allow_literal)
                self._unify_typevar(items[1], v_ty, tv_names, bindings, call, allow_literal)
            elif head in {"Vector", "Matrix", "Tensor"} and items and inferred.kind == "tensor":
                elem_ty = inferred.arguments[0]
                assert isinstance(elem_ty, ConcreteType)
                self._unify_typevar(items[0], elem_ty, tv_names, bindings, call, allow_literal)
            elif (
                head in {"TensorView", "TensorStorage"} and items and inferred.kind in {"tensor_view", "tensor_storage"}
            ):
                elem_ty = inferred.arguments[0]
                assert isinstance(elem_ty, ConcreteType)
                self._unify_typevar(items[0], elem_ty, tv_names, bindings, call, allow_literal)
            elif head == "Tuple" and inferred.kind == "tuple" and len(items) == len(inferred.arguments):
                for item, arg_ty in zip(items, inferred.arguments, strict=True):
                    assert isinstance(arg_ty, ConcreteType)
                    self._unify_typevar(item, arg_ty, tv_names, bindings, call, allow_literal)

    @staticmethod
    def _substitute_typevars(node: ast.AST, bindings: Mapping[str, ConcreteType]) -> ast.AST:
        class _Rewriter(ast.NodeTransformer):
            def visit_Name(self, item: ast.Name) -> ast.expr:
                if isinstance(item.ctx, ast.Load) and item.id in bindings:
                    return copy_location(_annotation(bindings[item.id]), item)
                return item

        return _Rewriter().visit(node)

    def _specialize(
        self,
        name: str,
        call_types: tuple[InferenceType, ...],
        call: ast.Call,
    ) -> tuple[str, ConcreteType | None]:
        function = self.functions[name]
        if len(call_types) != len(function.args.args):
            raise self.error(call, f"function '{name}' expects {len(function.args.args)} arguments")
        tv_names = frozenset(getattr(function, "_vernon_generic_typevars", ()))
        tv_bounds: Mapping[str, str] = getattr(function, "_vernon_typevar_bounds", {})
        tv_bindings: dict[str, ConcreteType] = {}
        if tv_names:
            for allow_literal in (False, True):
                for argument, inferred in zip(function.args.args, call_types, strict=True):
                    if argument.annotation is not None:
                        self._unify_typevar(argument.annotation, inferred, tv_names, tv_bindings, call, allow_literal)
            missing_tvs = sorted(tv for tv in tv_names if tv not in tv_bindings)
            if missing_tvs:
                raise self.error(call, f"cannot infer type variable '{missing_tvs[0]}' in call to '{name}'")
            if tv_bounds:
                from .protocol_check import check_protocol_typed

                for tv_name, proto_name in tv_bounds.items():
                    if tv_name in tv_bindings and proto_name in self.protocols:
                        check_protocol_typed(
                            self.protocols[proto_name],
                            tv_bindings[tv_name],
                            at=call,
                            parse_type=self.parse_type,
                            structs=self.structs,
                            method_tables=self.methods,
                            functions=self.functions,
                            error=self.error,
                        )
        resolved_arguments: list[ConcreteType] = []
        for argument, inferred in zip(function.args.args, call_types, strict=True):
            ann = argument.annotation
            if ann is not None and tv_bindings:
                ann = self._substitute_typevars(clone_tree(ann), tv_bindings)  # type: ignore[assignment]
            expected = self.parse_type(ann) if ann is not None else None
            concrete = contextualize(inferred, expected)
            if expected is not None:
                if not self._can_convert(concrete, expected):
                    raise self.error(call, f"cannot pass {describe(inferred)} as {expected.spelling}")
                concrete = expected
            resolved_arguments.append(concrete)
        argument_types = tuple(resolved_arguments)
        for source, argument_type in zip(call.args, argument_types, strict=True):
            self._constrain_literal(source, argument_type)
        key = (name, argument_types, self.enabled_features)
        if key in self.active:
            raise self.error(call, f"recursive helper specialization for '{name}'")
        existing = self.instances.get(key)
        if existing is not None:
            return existing.name, self.instance_results[key]
        type_key = (lambda value: value.spelling) if self.host else (lambda value: value.mlir)
        digest = hashlib.sha256(
            repr((name, tuple(type_key(value) for value in argument_types), self.enabled_features)).encode("utf-8")
        ).hexdigest()[:12]
        clone = clone_tree(function)
        if tv_bindings:
            self._substitute_typevars(clone, tv_bindings)
        clone.name = f"{name}__{digest}"
        clone._vernon_qualified_name = name
        if decorator_name(function.decorator_list[0]) == "host":
            clone.decorator_list = [clone_tree(function.decorator_list[0])]
        else:
            shared = [ast.keyword("shared", ast.Constant(True))] if is_shared_function(function) else []
            clone.decorator_list = [
                ast.Call(ast.Name(id="func", ctx=ast.Load()), [], shared)
                if shared
                else ast.Name(id="func", ctx=ast.Load())
            ]
        for argument, value_type in zip(clone.args.args, argument_types, strict=True):
            argument.annotation = copy_location(_annotation(value_type), argument)
        self.instances[key] = clone
        self.active.append(key)
        environment = {
            argument.arg: value_type for argument, value_type in zip(clone.args.args, argument_types, strict=True)
        }
        returns = self._statements(clone.body, environment)
        self.active.pop()
        if clone.returns is not None:
            result = (
                None
                if isinstance(clone.returns, ast.Constant) and clone.returns.value is None
                else self.parse_type(clone.returns)
            )
            if result is not None:
                for statement, inferred in self._reached_returns(clone):
                    if statement.value is None or inferred is None:
                        raise self.error(statement, f"helper '{name}' mixes value and empty returns")
                    if not self._can_convert(inferred, result):
                        raise self.error(
                            statement.value,
                            f"helper '{name}' cannot return {describe(inferred)} as {result.spelling}",
                        )
        elif not returns or all(value is None for value in returns):
            result = None
            clone.returns = ast.Constant(value=None)
        elif any(value is None for value in returns):
            raise self.error(function, f"helper '{name}' mixes value and empty returns")
        else:
            result = returns[0]
            assert result is not None
            for value in returns[1:]:
                assert value is not None
                common = self._common_type(result, value)
                if common is None:
                    raise self.error(function, f"helper '{name}' has incompatible return types")
                result = common
            result = default_type(result)
            clone.returns = copy_location(_annotation(result), function)
        self.instance_results[key] = result
        self.specialized_signatures[clone.name] = (argument_types, result)
        return clone.name, result
