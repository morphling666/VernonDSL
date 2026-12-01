from __future__ import annotations

import ast
from typing import Protocol

from .lowering_types import DslType, ModuleContext, Value
from .model import AccessMode
from .scatter import is_distinct_store


class StorageEmitter(Protocol):
    context: ModuleContext

    def _expression(self, node: ast.expr, expected: DslType | None = None) -> Value: ...

    def _fresh(self) -> str: ...

    def _line(self, text: str) -> None: ...

    def _coerce_implicit(self, node: ast.AST, value: Value, target: DslType) -> Value: ...

    def _subtensor_elements(
        self, node: ast.Subscript, view: Value, leading: list[ast.expr], value: Value
    ) -> list[tuple[list[str], Value]]: ...


def lower_buffer_index(emitter: StorageEmitter, node: ast.AST) -> Value:
    if isinstance(node, ast.Tuple):
        raise emitter.context.error(node, "buffers require exactly one index")
    index = emitter._expression(node)
    if not index.type.is_integer:
        raise emitter.context.error(node, "buffer index must be an integer")
    if index.canonical_index is not None:
        return Value(index.canonical_index, DslType("index", "index"))
    if index.type.mlir == "index":
        return index
    cast = emitter._fresh()
    emitter._line(f"{cast} = arith.index_cast {index.name} : {index.type.mlir} to index")
    return Value(cast, DslType("index", "index"))


def lower_tensor_view_indices(
    emitter: StorageEmitter,
    node: ast.Subscript,
    value: Value,
) -> tuple[Value, ...]:
    shape = value.type.arguments[1]
    assert isinstance(shape, tuple)
    rank = len(shape)
    index_nodes = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
    if len(index_nodes) != rank:
        raise emitter.context.error(node, "TensorView indexing requires one index per dimension")
    return tuple(lower_buffer_index(emitter, index_node) for index_node in index_nodes)


def lower_shape_attribute(emitter: StorageEmitter, node: ast.Attribute, value: Value) -> Value:
    if value.type.kind == "tensor":
        rank = len(value.type.arguments) - 1
        source_type = value.type.mlir
    elif value.type.kind == "tensor_view":
        shape = value.type.arguments[1]
        assert isinstance(shape, tuple)
        rank = len(shape)
        source_type = value.abi_type.mlir
    else:
        raise emitter.context.error(node, "shape requires a Tensor or TensorView")
    if rank < 1:
        raise emitter.context.error(node, "shape requires rank >= 1")
    result_type = DslType("tensor", "Tensor", (DslType("scalar", "u32"), rank))
    result = emitter._fresh()
    emitter._line(f'{result} = "vernon.get_shape"({value.name}) : ({source_type}) -> {result_type.mlir}')
    return Value(result, result_type)


def lower_storage_store(emitter: StorageEmitter, target: ast.Subscript, value: Value) -> None:
    buffer = emitter._expression(target.value)
    if buffer.type.kind != "tensor_view":
        raise emitter.context.error(target, "indexed assignment requires TensorView storage")
    element = buffer.type.arguments[0]
    assert isinstance(element, DslType)
    if buffer.access is AccessMode.READ:
        raise emitter.context.error(target, "cannot assign through a read-only TensorView")
    distinct = is_distinct_store(target)
    if distinct and buffer.type.arguments[3] != "device":
        raise emitter.context.error(target, "scatter requires device TensorView storage")
    shape = buffer.type.arguments[1]
    leading = list(target.slice.elts) if isinstance(target.slice, ast.Tuple) else [target.slice]
    if isinstance(shape, tuple) and len(leading) < len(shape):
        for indices, item in emitter._subtensor_elements(target, buffer, leading, value):
            _store(emitter, buffer, element, item, indices, distinct)
        return
    value = emitter._coerce_implicit(target, value, element)
    indices = lower_tensor_view_indices(emitter, target, buffer)
    _store(emitter, buffer, element, value, [index.name for index in indices], distinct)


def _store(
    emitter: StorageEmitter,
    buffer: Value,
    element: DslType,
    value: Value,
    indices: list[str],
    distinct: bool = False,
) -> None:
    operands = ", ".join((value.name, buffer.name, *indices))
    operand_types = ", ".join((element.mlir, buffer.abi_type.mlir, *(["index"] * len(indices))))
    attributes = " {distinct}" if distinct else ""
    emitter._line(f'"vernon.store"({operands}){attributes} : ({operand_types}) -> ()')
