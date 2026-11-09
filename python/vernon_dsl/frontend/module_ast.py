"""Partial evaluation of Module.forward from AST, with Module instance as comptime."""

from __future__ import annotations

import ast
import dataclasses
import operator
from collections.abc import Iterator, Mapping
from typing import Any

from .._markers import dsl_kind
from .._params import expand_params_arguments, is_params
from ..host_values import declared_fields
from ..module import Module
from ..operation_graph import (
    GraphBuffer,
    GraphControlInput,
    GraphResourceInput,
    GraphValueInput,
)
from ..storage import TensorStorage, _logical_collection_shape
from ..storage import empty as storage_empty
from ..storage import empty_like as storage_empty_like
from ..storage import from_numpy as storage_from_numpy
from ..storage import from_values as storage_from_values
from ..storage import tangent_zeros as storage_tangent_zeros
from ..storage import zeros as storage_zeros
from ..storage import zeros_like as storage_zeros_like
from ..types import specialization_key
from .runtime_types import RuntimeParameterDescriptor

_COMPARE = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda left, right: left in right,
    ast.NotIn: lambda left, right: left not in right,
}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.BitAnd: operator.and_,
}

_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}

_PROGRAM_ALLOCS = {
    id(storage_empty): "empty",
    id(storage_empty_like): "empty_like",
    id(storage_zeros): "zeros",
    id(storage_zeros_like): "zeros_like",
    id(storage_from_values): "from_values",
}
_HOST_STORAGE = {
    id(storage_from_numpy),
    id(storage_tangent_zeros),
    id(TensorStorage.from_numpy),
    id(TensorStorage.tangent_zeros),
}


class _ForwardReturn(Exception):
    def __init__(self, value: Any) -> None:
        super().__init__()
        self.value = value


def interpret_module_forward(
    module: Module,
    parameter_types: Mapping[str, RuntimeParameterDescriptor],
) -> tuple[Any, Any]:
    from ..program import ProgramCapture, _symbolic_program_inputs

    inputs = _symbolic_program_inputs(parameter_types)
    capture = ProgramCapture(module, inputs)
    interpreter = _ForwardInterpreter(capture, module)
    outputs = interpreter.interpret(module, type(module)._module_definition.assemble_arguments(inputs))
    _drop_unused_allocations(capture, outputs)
    return capture, outputs


def _graph_buffers(value: Any) -> Iterator[GraphBuffer]:
    if isinstance(value, GraphBuffer):
        yield value
    elif isinstance(value, (tuple, list)):
        for member in value:
            yield from _graph_buffers(member)
    elif isinstance(value, Mapping):
        for member in value.values():
            yield from _graph_buffers(member)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _graph_buffers(getattr(value, field.name))
    elif is_params(type(value)):
        for field in declared_fields(type(value)):
            yield from _graph_buffers(getattr(value, field))


def _drop_unused_allocations(capture: Any, outputs: Any) -> None:
    """Removes the transients that no call, output or used transient's `like=` reaches. A Program plans storage only
    for values an operation produces or consumes, and a child Module may allocate scratch that its configuration
    never touches, such as a one-pass `RadixSort`'s spare buffers."""
    from ..program import CapturedAlloc

    used = {id(buffer) for op in capture.ops if not isinstance(op, CapturedAlloc) for buffer in _graph_buffers(op)}
    used.update(id(buffer) for buffer in _graph_buffers(outputs))
    allocations = [op for op in capture.ops if isinstance(op, CapturedAlloc)]
    grown = True
    while grown:
        grown = False
        for op in allocations:
            if id(op.result) in used and op.like is not None and id(op.like) not in used:
                used.add(id(op.like))
                grown = True
    capture.ops = [op for op in capture.ops if not isinstance(op, CapturedAlloc) or id(op.result) in used]


def _is_graph(value: Any) -> bool:
    return isinstance(value, GraphBuffer)


def _is_program_argument(value: Any) -> bool:
    return isinstance(value, (GraphBuffer, GraphControlInput, GraphResourceInput, GraphValueInput))


def _require_graph(value: Any, *, what: str) -> GraphBuffer:
    if not isinstance(value, GraphBuffer):
        raise TypeError(f"{what} requires a Program buffer")
    return value


def _contains_graph(value: Any) -> bool:
    if _is_program_argument(value):
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_graph(member) for member in value)
    if isinstance(value, Mapping):
        return any(_contains_graph(member) for member in value.values())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(_contains_graph(getattr(value, field.name)) for field in dataclasses.fields(value))
    if is_params(type(value)):
        return any(_contains_graph(getattr(value, field)) for field in declared_fields(type(value)))
    return False


def _require_comptime(value: Any, *, what: str) -> Any:
    if _contains_graph(value):
        raise TypeError(f"Module.forward() {what} must be host-static; got a Program invocation argument")
    return value


def _forward_function(module: Module) -> Any:
    return type(module)._module_definition.original_function


def _parse_forward(module: Module) -> ast.FunctionDef:
    definition = type(module)._module_definition
    if definition.forward_ast is None:
        raise TypeError(definition.forward_ast_error or f"cannot parse {type(module).__name__}.forward")
    return definition.forward_ast


def _is_kernel(value: Any) -> bool:
    kind = dsl_kind(value)
    return kind == "compute" and hasattr(value, "_lower") and hasattr(value, "_function")


def _is_pipeline(value: Any) -> bool:
    return bool(getattr(value, "__vernon_pipeline__", False))


class _ForwardInterpreter:
    def __init__(self, capture: Any, root: Module) -> None:
        self.capture = capture
        self.root = root

    def interpret(self, owner: Module, inputs: Mapping[str, Any]) -> Any:
        function = _parse_forward(owner)
        locals_: dict[str, Any] = dict(inputs)
        try:
            self._body(function.body, owner, locals_, _forward_function(owner).__globals__)
        except _ForwardReturn as returned:
            return returned.value
        return None

    def _body(
        self,
        statements: list[ast.stmt],
        owner: Module,
        locals_: dict[str, Any],
        globals_: Mapping[str, Any],
    ) -> None:
        for statement in statements:
            self._statement(statement, owner, locals_, globals_)

    def _statement(
        self,
        statement: ast.stmt,
        owner: Module,
        locals_: dict[str, Any],
        globals_: Mapping[str, Any],
    ) -> None:
        if isinstance(statement, ast.Return):
            if statement.value is None:
                raise _ForwardReturn(None)
            raise _ForwardReturn(self._expr(statement.value, owner, locals_, globals_))
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            if isinstance(statement, ast.AnnAssign):
                if statement.value is None or not isinstance(statement.target, ast.Name):
                    raise TypeError("Module.forward() annotated assignment must bind a name")
                self._assign(statement.target, self._expr(statement.value, owner, locals_, globals_), locals_)
                return
            value = self._expr(statement.value, owner, locals_, globals_)
            for target in statement.targets:
                self._assign(target, value, locals_)
            return
        if isinstance(statement, ast.AugAssign):
            raise TypeError("Module.forward() does not support augmented assignment")
        if isinstance(statement, ast.If):
            test = _require_comptime(self._expr(statement.test, owner, locals_, globals_), what="if condition")
            branch = statement.body if test else statement.orelse
            self._body(branch, owner, locals_, globals_)
            return
        if isinstance(statement, ast.For):
            iterable = _require_comptime(self._expr(statement.iter, owner, locals_, globals_), what="for iterable")
            if statement.orelse:
                raise TypeError("Module.forward() for-loops cannot have else clauses")
            try:
                sequence = list(iterable)
            except TypeError as error:
                raise TypeError("Module.forward() for-loops require a host-static iterable") from error
            for item in sequence:
                self._assign(statement.target, item, locals_)
                self._body(statement.body, owner, locals_, globals_)
            return
        if isinstance(statement, ast.Expr):
            if isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
                return
            self._expr(statement.value, owner, locals_, globals_)
            return
        if isinstance(statement, ast.Pass):
            return
        if isinstance(statement, ast.Assert):
            test = _require_comptime(self._expr(statement.test, owner, locals_, globals_), what="assert")
            if test:
                return
            message = ""
            if statement.msg is not None:
                message = str(
                    _require_comptime(self._expr(statement.msg, owner, locals_, globals_), what="assert message")
                )
            raise AssertionError(message)
        if isinstance(statement, ast.Raise):
            exception = (
                self._expr(statement.exc, owner, locals_, globals_) if statement.exc is not None else RuntimeError()
            )
            _require_comptime(exception, what="raise")
            if isinstance(exception, BaseException):
                raise exception
            raise exception
        raise TypeError(f"Module.forward() does not support {type(statement).__name__} statements")

    def _assign(self, target: ast.expr, value: Any, locals_: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            locals_[target.id] = value
            return
        if isinstance(target, ast.Tuple):
            if any(isinstance(element, ast.Starred) for element in target.elts):
                raise TypeError("Module.forward() does not support starred assignment")
            values = tuple(value)
            if len(target.elts) != len(values):
                raise TypeError("Module.forward() tuple assignment length mismatch")
            for element, member in zip(target.elts, values, strict=True):
                self._assign(element, member, locals_)
            return
        raise TypeError("Module.forward() can only assign to names and tuples")

    def _expr(
        self,
        expression: ast.expr,
        owner: Module,
        locals_: dict[str, Any],
        globals_: Mapping[str, Any],
    ) -> Any:
        if isinstance(expression, ast.Constant):
            return expression.value
        if isinstance(expression, ast.Name):
            if expression.id in locals_:
                return locals_[expression.id]
            if expression.id == "self":
                return owner
            if expression.id in globals_:
                return globals_[expression.id]
            if expression.id in ("range", "len", "tuple", "list", "int", "bool", "float"):
                return getattr(__import__("builtins"), expression.id)
            raise NameError(f"Module.forward() name {expression.id!r} is not defined")
        if isinstance(expression, ast.Attribute):
            if isinstance(expression.value, ast.Name) and expression.value.id == "self":
                return getattr(owner, expression.attr)
            base = self._expr(expression.value, owner, locals_, globals_)
            if _is_program_argument(base):
                raise TypeError(
                    f"Module.forward() cannot read attribute {expression.attr!r} from a Program argument; "
                    "use it in a Kernel call or use a host-static Module attribute"
                )
            return getattr(base, expression.attr)
        if isinstance(expression, ast.Tuple):
            return tuple(self._expr(element, owner, locals_, globals_) for element in expression.elts)
        if isinstance(expression, ast.List):
            return [self._expr(element, owner, locals_, globals_) for element in expression.elts]
        if isinstance(expression, ast.Dict):
            if any(key is None for key in expression.keys):
                raise TypeError("Module.forward() does not support dictionary unpacking")
            return {
                _require_comptime(self._expr(key, owner, locals_, globals_), what="dictionary key"): _require_comptime(
                    self._expr(value, owner, locals_, globals_), what="dictionary value"
                )
                for key, value in zip(expression.keys, expression.values, strict=True)
            }
        if isinstance(expression, ast.UnaryOp):
            operation = _UNARY.get(type(expression.op))
            if operation is None:
                raise TypeError(f"Module.forward() does not support {type(expression.op).__name__}")
            operand = _require_comptime(self._expr(expression.operand, owner, locals_, globals_), what="unary operand")
            return operation(operand)
        if isinstance(expression, ast.BinOp):
            operation = _BINOPS.get(type(expression.op))
            if operation is None:
                raise TypeError(f"Module.forward() does not support {type(expression.op).__name__}")
            left = _require_comptime(self._expr(expression.left, owner, locals_, globals_), what="binary operand")
            right = _require_comptime(self._expr(expression.right, owner, locals_, globals_), what="binary operand")
            return operation(left, right)
        if isinstance(expression, ast.Compare):
            left = _require_comptime(self._expr(expression.left, owner, locals_, globals_), what="comparison")
            for operation, comparator in zip(expression.ops, expression.comparators, strict=True):
                compare = _COMPARE.get(type(operation))
                if compare is None:
                    raise TypeError(f"Module.forward() does not support {type(operation).__name__} comparisons")
                right = _require_comptime(self._expr(comparator, owner, locals_, globals_), what="comparison")
                if not compare(left, right):
                    return False
                left = right
            return True
        if isinstance(expression, ast.BoolOp):
            values = [self._expr(value, owner, locals_, globals_) for value in expression.values]
            for value in values:
                _require_comptime(value, what="boolean operand")
            if isinstance(expression.op, ast.And):
                result: Any = True
                for value in values:
                    result = result and value
                    if not result:
                        return result
                return result
            result = False
            for value in values:
                result = result or value
                if result:
                    return result
            return result
        if isinstance(expression, ast.IfExp):
            test = _require_comptime(self._expr(expression.test, owner, locals_, globals_), what="ternary condition")
            return self._expr(expression.body if test else expression.orelse, owner, locals_, globals_)
        if isinstance(expression, ast.Subscript):
            value = self._expr(expression.value, owner, locals_, globals_)
            index = self._expr(expression.slice, owner, locals_, globals_)
            if _is_program_argument(value):
                raise TypeError("Module.forward() cannot index a Program argument; use a Kernel")
            _require_comptime(index, what="subscript")
            return value[index]
        if isinstance(expression, ast.Slice):
            lower = None if expression.lower is None else self._expr(expression.lower, owner, locals_, globals_)
            upper = None if expression.upper is None else self._expr(expression.upper, owner, locals_, globals_)
            step = None if expression.step is None else self._expr(expression.step, owner, locals_, globals_)
            return slice(lower, upper, step)
        if isinstance(expression, ast.Call):
            return self._call(expression, owner, locals_, globals_)
        raise TypeError(f"Module.forward() does not support {type(expression).__name__} expressions")

    def _call(
        self,
        expression: ast.Call,
        owner: Module,
        locals_: dict[str, Any],
        globals_: Mapping[str, Any],
    ) -> Any:
        if any(isinstance(argument, ast.Starred) for argument in expression.args) or any(
            keyword.arg is None for keyword in expression.keywords
        ):
            raise TypeError("Module.forward() does not support *args or **kwargs")
        attr_name = (
            expression.func.attr
            if isinstance(expression.func, ast.Attribute)
            and isinstance(expression.func.value, ast.Name)
            and expression.func.value.id == "self"
            else None
        )
        callee = self._expr(expression.func, owner, locals_, globals_)
        args = [self._expr(argument, owner, locals_, globals_) for argument in expression.args]
        keywords = {
            keyword.arg: self._expr(keyword.value, owner, locals_, globals_)
            for keyword in expression.keywords
            if keyword.arg is not None
        }
        if id(callee) in _HOST_STORAGE:
            raise TypeError(
                "vd.storage.from_numpy() and vd.storage.tangent_zeros() are host session operations and cannot "
                "appear in Module.forward(); pass Storage as a forward argument or use vd.storage.from_values for "
                "constants"
            )
        allocator = _PROGRAM_ALLOCS.get(id(callee))
        if allocator is not None:
            return self._allocate(allocator, args, keywords)
        if isinstance(callee, Module):
            child_name = attr_name if attr_name is not None else type(callee).__name__
            bound = type(callee)._module_definition.signature.bind(*args, **keywords)
            bound.apply_defaults()
            self.capture.enter_module(child_name)
            try:
                return self.interpret(callee, dict(bound.arguments))
            finally:
                self.capture.leave_module()
        if _is_kernel(callee):
            grid = keywords.pop("grid", None)
            specializations = keywords.pop("specializations", None)
            if keywords:
                raise TypeError(f"{callee.__name__} got unexpected Module.forward() keywords {sorted(keywords)}")
            specialization_value = _require_comptime(specializations, what="specializations")
            assignments = specialization_key(specialization_value)
            lowered = callee._lower(assignments)
            leaves = callee._launch_leaves(lowered, tuple(args))
            grid_value = None
            if isinstance(grid, GraphBuffer):
                grid_value = callee._device_grid(lowered, leaves, grid)
            elif grid is not None:
                if (
                    not isinstance(grid, tuple)
                    or len(grid) != 3
                    or any(
                        not isinstance(component, GraphValueInput)
                        and (isinstance(component, bool) or not isinstance(component, int) or component <= 0)
                        for component in grid
                    )
                ):
                    raise TypeError("grid must contain three positive compile-time integers or scalar Program values")
                grid_value = grid
            self.capture.capture_kernel(callee, tuple(value for _, value in leaves), grid_value, assignments)
            return None
        if _is_pipeline(callee):
            if args:
                raise TypeError("Pipeline calls in Module.forward() accept keyword arguments only")
            render_pass = keywords.pop("render_pass", None)
            draw = keywords.pop("draw", None)
            dynamic_state = keywords.pop("dynamic_state", None)
            if not (isinstance(render_pass, GraphControlInput) and render_pass.kind == "render_pass"):
                from ..render import RenderPass

                if not isinstance(render_pass, RenderPass):
                    raise TypeError("Pipeline calls in Module.forward() require render_pass=RenderPass")
            if isinstance(draw, GraphControlInput):
                if draw.kind != "draw":
                    raise TypeError("draw requires a DrawCommand Program control")
            elif draw is not None:
                from ..render import DrawCommand

                if not isinstance(draw, DrawCommand):
                    raise TypeError("draw must be a DrawCommand or None")
            if isinstance(dynamic_state, GraphControlInput):
                if dynamic_state.kind != "dynamic_state":
                    raise TypeError("dynamic_state requires a DynamicState Program control")
            elif dynamic_state is not None:
                from ..render import DynamicState

                if not isinstance(dynamic_state, DynamicState):
                    raise TypeError("dynamic_state must be a DynamicState or None")
            self.capture.capture_graphics(
                callee,
                expand_params_arguments(keywords),
                render_pass,
                draw,
                dynamic_state,
                callee._variant,
            )
            return None
        attachment_aspect = getattr(callee, "__vernon_attachment_output__", None)
        if attachment_aspect is not None:
            if len(args) != 1 or not isinstance(args[0], GraphControlInput) or args[0].kind != "render_pass":
                raise TypeError(f"{callee.__name__} requires a RenderPass Program control")
            if attachment_aspect == "color":
                location = keywords.pop("location", 0)
                if keywords or not isinstance(location, int) or isinstance(location, bool) or location < 0:
                    raise TypeError("color_output location must be a non-negative compile-time integer")
                return self.capture.attachment_output(args[0], "color", location)
            if keywords:
                raise TypeError("depth_output does not accept keyword arguments")
            return self.capture.attachment_output(args[0], "depth", None)
        if (dataclasses.is_dataclass(callee) and isinstance(callee, type)) or is_params(callee):
            return callee(*args, **keywords)
        if any(_contains_graph(value) for value in (*args, *keywords.values())):
            raise TypeError(
                f"{getattr(callee, '__name__', type(callee).__name__)} cannot take Program invocation arguments "
                "in Module.forward(); call a Kernel, child Module, or vd.storage.empty/zeros/from_values"
            )
        if not callable(callee):
            raise TypeError(f"Module.forward() tried to call non-callable {callee!r}")
        return callee(*args, **keywords)

    def _allocate(self, kind: str, args: list[Any], keywords: dict[str, Any]) -> GraphBuffer:
        if kind in {"empty_like", "zeros_like"}:
            if keywords:
                raise TypeError(f"vd.storage.{kind}() does not take keywords")
            if len(args) != 1:
                raise TypeError(f"vd.storage.{kind}() takes one Storage argument")
            source = _require_graph(args[0], what=f"vd.storage.{kind}()")
            return self.capture.capture_allocation(kind, source.dtype, source.shape, like=source)
        if kind in {"empty", "zeros"}:
            if args:
                raise TypeError(f"vd.storage.{kind}() takes only dtype= and shape=")
            dtype = _require_comptime(keywords.pop("dtype", None), what="dtype")
            shape = _require_comptime(keywords.pop("shape", None), what="shape")
            if keywords or dtype is None or shape is None:
                raise TypeError(f"vd.storage.{kind}() requires dtype= and shape=")
            return self.capture.capture_allocation(kind, dtype, tuple(shape))
        if kind == "from_values":
            if len(args) != 1:
                raise TypeError("vd.storage.from_values() takes values and dtype=")
            values = _require_comptime(args[0], what="from_values values")
            dtype = _require_comptime(keywords.pop("dtype", None), what="dtype")
            if keywords or dtype is None:
                raise TypeError("vd.storage.from_values() requires dtype=")
            shape = tuple(_logical_collection_shape(values, dtype))
            return self.capture.capture_allocation("from_values", dtype, shape, values=values)
        raise RuntimeError(f"unknown Program allocation {kind!r}")


__all__ = ["interpret_module_forward"]
