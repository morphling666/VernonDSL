"""A NumPy interpreter over the typed model of a compute kernel, the oracle that runtime tests compare every backend
against ([`plans/compiler_correctness.md`](../../../plans/compiler_correctness.md) Phase 1).

It runs the specialized source that the kernel's frontend analysis types, with the types and operations that analysis
records, before any lowering pass. Semantics follow `specs/language/contract.md`; nothing here is shared with the
lowering code, so a lowering bug cannot produce the same wrong answer here. Specialization folds literal expressions
before typing, so constant folding is the one step the reference shares with the compiler.

Undefined behavior is an error rather than a value: a data race, an access out of range, a barrier not every
invocation of the workgroup reaches, an integer division by zero and a read of unwritten workgroup memory raise
`ReferenceViolation`, so a test can never compare a backend against an arbitrary result.
"""

from __future__ import annotations

import ast
import itertools
from collections.abc import Generator, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..compiler import Compiler
from ..frontend.model import ConcreteType, LValue, TypedFunctionInstance, TypedStatement


class ReferenceUnsupported(Exception):
    """The kernel uses a construct the reference does not model, so no oracle exists for it."""


class ReferenceViolation(Exception):
    """The kernel's behavior is undefined for these arguments."""


_DTYPES: dict[str, type[np.generic]] = {
    "bool": np.bool_,
    "i32": np.int32,
    "u32": np.uint32,
    "f16": np.float16,
    "f32": np.float32,
    "f64": np.float64,
}
_BUILTINS = ("global_invocation_id", "local_invocation_id", "workgroup_id")
_SWIZZLE = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3}


@dataclass(frozen=True)
class StructValue:
    name: str
    fields: tuple[tuple[str, Any], ...]

    def field(self, name: str) -> Any:
        for field_name, value in self.fields:
            if field_name == name:
                return value
        raise ReferenceUnsupported(f"Struct {self.name} has no field {name!r}")


@dataclass(frozen=True)
class Tolerance:
    """How far a backend's float result may be from the reference's. Integers and bools always compare exactly."""

    ulps: int = 0
    absolute: float = 0.0


EXACT = Tolerance()
# Graphics drivers implement division, `sqrt` and conversions to a few ULP of the correctly rounded result.
ARITHMETIC = Tolerance(ulps=4)
# The Vulkan bound on `sin` and `cos` in [-pi, pi]; the other transcendental functions derive from them.
TRANSCENDENTAL = Tolerance(ulps=4, absolute=2.0**-11)


def run_kernel(
    kernel: Any,
    *arguments: Any,
    grid: tuple[int, int, int] | None = None,
    specializations: Mapping[Any, object] | None = None,
) -> dict[str, np.ndarray]:
    """Runs `kernel` as `kernel(*arguments, grid=grid)` would, over NumPy copies of its storage arguments, and returns
    every storage parameter's final contents by name. Storage arguments are NumPy arrays or TensorStorage."""
    from ..types import specialization_key

    request = kernel._frontend_request(specialization_key(specializations))
    analysis = Compiler().analyze_request(request)
    program = _Program(analysis.typed_functions, analysis.result.structs)
    entry = program.function(request.entry)
    workgroup = request.workgroup_size or analysis.result.entry_workgroup_size or (1, 1, 1)
    return program.dispatch(entry, arguments, grid, tuple(int(value) for value in workgroup))


def first_mismatch(actual: np.ndarray, expected: np.ndarray, tolerance: Tolerance = EXACT) -> str | None:
    """The first element where `actual` differs from `expected` beyond `tolerance`, described with its index and both
    values; None when they match."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        return f"shape {actual.shape} differs from the reference's {expected.shape}"
    if expected.dtype.kind == "f":
        both_nan = np.isnan(actual) & np.isnan(expected)
        close = (actual == expected) | both_nan
        if tolerance.ulps:
            close |= _ulp_distance(actual.astype(expected.dtype), expected) <= tolerance.ulps
        if tolerance.absolute:
            with np.errstate(invalid="ignore"):
                close |= np.abs(actual.astype(np.float64) - expected.astype(np.float64)) <= tolerance.absolute
    else:
        close = actual == expected
    wrong = np.argwhere(~np.asarray(close))
    if wrong.size == 0:
        return None
    index = tuple(int(value) for value in wrong[0])
    return f"element {index} is {actual[index]!r} but the reference computes {expected[index]!r}"


def _ulp_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    signed = {2: np.int16, 4: np.int32, 8: np.int64}[left.dtype.itemsize]

    def ordered(values: np.ndarray) -> np.ndarray:
        bits = values.view(signed).astype(np.int64)
        return np.where(bits < 0, np.int64(np.iinfo(signed).min) - bits, bits)

    return np.abs(ordered(left) - ordered(right))


def _dtype(value_type: ConcreteType) -> type[np.generic]:
    if value_type.kind != "scalar":
        raise ReferenceUnsupported(f"{value_type.spelling} has no scalar dtype")
    return _DTYPES[value_type.name]


def _shape(value_type: ConcreteType) -> tuple[int, ...]:
    return tuple(int(extent) for extent in value_type.arguments[1:])  # type: ignore[arg-type]


def _convert(value: Any, value_type: ConcreteType) -> Any:
    """`value` as a Value of `value_type`: numpy scalars of the exact dtype, read-only arrays for Tensors."""
    kind = value_type.kind
    if kind == "scalar":
        array = np.asarray(value)
        if array.shape != ():
            raise ReferenceUnsupported(f"a {array.shape} value where {value_type.spelling} is expected")
        with np.errstate(all="ignore"):
            return array.astype(_dtype(value_type))[()]
    if kind == "tensor":
        element = value_type.arguments[0]
        assert isinstance(element, ConcreteType)
        if element.kind != "scalar":
            raise ReferenceUnsupported(f"Tensors of {element.spelling} are not modelled")
        with np.errstate(all="ignore"):
            array = np.broadcast_to(np.asarray(value).astype(_dtype(element)), _shape(value_type)).copy()
        array.setflags(write=False)
        return array
    if kind == "tuple":
        if not isinstance(value, tuple) or len(value) != len(value_type.arguments):
            raise ReferenceUnsupported(f"{value!r} is not a {value_type.spelling}")
        return tuple(_convert(item, item_type) for item, item_type in zip(value, value_type.arguments, strict=True))  # type: ignore[arg-type]
    if kind == "struct":
        if not isinstance(value, StructValue) or value.name != value_type.name:
            raise ReferenceUnsupported(f"{value!r} is not a {value_type.spelling}")
        return value
    if kind in {"tensor_view", "tensor_view_abi"}:
        if not isinstance(value, _Storage):
            raise ReferenceUnsupported(f"{value!r} is not a TensorView")
        return value
    if kind == "index":
        return int(value)
    raise ReferenceUnsupported(f"{value_type.spelling} values are not modelled")


def _python_int(value: Any) -> int:
    array = np.asarray(value)
    if array.shape != () or array.dtype.kind not in "iub":
        raise ReferenceUnsupported(f"{value!r} is not an integer index")
    return int(array)


@dataclass
class _Access:
    """Who last touched each element of a storage: an invocation, -1 for none, or -2 for several readers. An access
    is ordered after an earlier one only within one workgroup and across a barrier, whose count is the epoch."""

    invocation: np.ndarray
    group: np.ndarray
    epoch: np.ndarray

    @classmethod
    def empty(cls, shape: tuple[int, ...]) -> _Access:
        return cls(np.full(shape, -1, np.int64), np.full(shape, -1, np.int64), np.full(shape, -1, np.int64))

    def conflicts(self, where: tuple[slice, ...], invocation: int, group: int, epoch: int) -> bool:
        others = self.invocation[where]
        unordered = (self.group[where] != group) | (self.epoch[where] >= epoch)
        return bool(np.any((others != -1) & (others != invocation) & unordered))

    def record(self, where: tuple[slice, ...], invocation: int, group: int, epoch: int, shared: bool) -> None:
        if shared:
            previous = self.invocation[where]
            several = (previous != -1) & (previous != invocation)
            self.invocation[where] = np.where(several, -2, invocation)
            self.group[where] = np.where(several & (self.group[where] != group), -2, group)
            self.epoch[where] = np.maximum(self.epoch[where], epoch)
        else:
            self.invocation[where] = invocation
            self.group[where] = group
            self.epoch[where] = epoch

    def clear(self, where: tuple[slice, ...]) -> None:
        self.invocation[where] = -1


class _Storage:
    """A TensorView's elements and the accesses that decide whether the dispatch races on them."""

    def __init__(self, name: str, array: np.ndarray, *, workgroup: bool = False) -> None:
        self.name = name
        self.array = array
        self.workgroup = workgroup
        self.written = np.full(array.shape, not workgroup)
        self.writes = _Access.empty(array.shape)
        self.reads = _Access.empty(array.shape)
        self.atomics = _Access.empty(array.shape)

    def region(self, indices: tuple[int, ...]) -> tuple[slice, ...]:
        if len(indices) > self.array.ndim:
            raise ReferenceUnsupported(f"{len(indices)} indices into the rank-{self.array.ndim} view {self.name}")
        where = []
        for axis, index in enumerate(indices):
            extent = self.array.shape[axis]
            resolved = index + extent if index < 0 else index
            if not 0 <= resolved < extent:
                raise ReferenceViolation(f"{self.name}{list(indices)} is outside the extent {self.array.shape}")
            where.append(slice(resolved, resolved + 1))
        return tuple(where)

    def read(self, indices: tuple[int, ...], invocation: _Invocation) -> Any:
        where = self.region(indices)
        epoch = invocation.epoch(self.workgroup)
        if self.writes.conflicts(where, invocation.id, invocation.group, epoch) or self.atomics.conflicts(
            where, invocation.id, invocation.group, epoch
        ):
            raise ReferenceViolation(f"{self.name}{list(indices)} is read while another invocation writes it")
        if not np.all(self.written[where]):
            raise ReferenceViolation(f"{self.name}{list(indices)} is read before any invocation writes it")
        self.reads.record(where, invocation.id, invocation.group, epoch, shared=True)
        value = self.array[where].reshape(self.array.shape[len(indices) :])
        return value[()] if value.ndim == 0 else value.copy()

    def write(self, indices: tuple[int, ...], value: Any, invocation: _Invocation) -> None:
        where = self.region(indices)
        epoch = invocation.epoch(self.workgroup)
        for access in (self.writes, self.reads, self.atomics):
            if access.conflicts(where, invocation.id, invocation.group, epoch):
                raise ReferenceViolation(f"{self.name}{list(indices)} is written while another invocation accesses it")
        if self.array.dtype == object:
            if len(where) != self.array.ndim:
                raise ReferenceUnsupported(f"a partial store into the Struct storage {self.name}")
            self.array[tuple(axis.start for axis in where)] = value
        else:
            with np.errstate(all="ignore"):
                self.array[where] = np.asarray(value).astype(self.array.dtype).reshape(self.array[where].shape)
        self.written[where] = True
        self.writes.record(where, invocation.id, invocation.group, epoch, shared=False)
        self.reads.clear(where)
        self.atomics.clear(where)

    def atomic(self, indices: tuple[int, ...], invocation: _Invocation) -> tuple[slice, ...]:
        where = self.region(indices)
        if len(where) != self.array.ndim:
            raise ReferenceUnsupported(f"an atomic on {self.name} needs an index per axis")
        epoch = invocation.epoch(self.workgroup)
        if self.writes.conflicts(where, invocation.id, invocation.group, epoch) or self.reads.conflicts(
            where, invocation.id, invocation.group, epoch
        ):
            raise ReferenceViolation(f"an atomic on {self.name}{list(indices)} races a plain access")
        self.atomics.record(where, invocation.id, invocation.group, epoch, shared=True)
        return where


@dataclass
class _Group:
    index: int
    workgroup_epoch: int = 0
    storage_epoch: int = 0
    # Workgroup storage, one array per declaring call, shared by the workgroup's invocations.
    storage: dict[int, _Storage] | None = None


@dataclass
class _Invocation:
    id: int
    group_state: _Group
    builtins: dict[str, np.ndarray]

    @property
    def group(self) -> int:
        return self.group_state.index

    def epoch(self, workgroup: bool) -> int:
        return self.group_state.workgroup_epoch if workgroup else self.group_state.storage_epoch


class _Break:
    pass


class _Continue:
    pass


@dataclass
class _Return:
    value: Any


_BREAK = _Break()
_CONTINUE = _Continue()
_Signal = _Break | _Continue | _Return | None
_Execution = Generator[str, None, _Signal]


def _shift(left: Any, amount: Any, op: type[ast.operator]) -> Any:
    """Shifts as the contract defines them: by the bit width or more, or a negative amount, a left or unsigned right
    shift is 0 and a signed right shift fills with the sign."""
    left = np.asarray(left)
    amount = np.asarray(amount).astype(np.int64)
    bits = left.dtype.itemsize * 8
    outside = (amount < 0) | (amount >= bits)
    safe = np.where(outside, 0, amount).astype(left.dtype)
    with np.errstate(all="ignore"):
        if op is ast.LShift:
            return np.where(outside, np.zeros_like(left), np.left_shift(left, safe)).astype(left.dtype)
        fill = np.right_shift(left, left.dtype.type(bits - 1)) if left.dtype.kind == "i" else np.zeros_like(left)
        return np.where(outside, fill, np.right_shift(left, safe)).astype(left.dtype)


def _binary(op: type[ast.operator], left: Any, right: Any) -> Any:
    if op in {ast.LShift, ast.RShift}:
        return _shift(left, right, op)
    if op in {ast.FloorDiv, ast.Mod} and np.asarray(right).dtype.kind in "iu" and np.any(np.asarray(right) == 0):
        raise ReferenceViolation("integer division by zero")
    operations = {
        ast.Add: np.add,
        ast.Sub: np.subtract,
        ast.Mult: np.multiply,
        ast.Div: np.true_divide,
        ast.FloorDiv: np.floor_divide,
        ast.Mod: np.mod,
        ast.Pow: np.power,
        ast.BitAnd: np.bitwise_and,
        ast.BitOr: np.bitwise_or,
        ast.BitXor: np.bitwise_xor,
        ast.MatMult: np.matmul,
    }
    if op not in operations:
        raise ReferenceUnsupported(f"the operator {op.__name__} is not modelled")
    with np.errstate(all="ignore"):
        return operations[op](left, right)


_COMPARISONS = {
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
}


def _sign(value: Any) -> Any:
    value = np.asarray(value)
    one = value.dtype.type(1)
    if value.dtype.kind == "u":
        return np.where(value > 0, one, value.dtype.type(0))
    signed = np.where(value > 0, one, np.where(value < 0, -one, value.dtype.type(0)))
    return np.where(np.isnan(value), value, signed) if value.dtype.kind == "f" else signed


def _fma(left: Any, right: Any, addend: Any) -> Any:
    dtype = np.asarray(left).dtype
    if dtype.itemsize >= 8:
        return np.asarray(left) * right + addend
    wide = np.asarray(left, np.float64) * np.asarray(right, np.float64) + np.asarray(addend, np.float64)
    return wide.astype(dtype)


def _norm(value: Any) -> Any:
    value = np.asarray(value)
    return np.sqrt(np.sum(value * value)).astype(value.dtype)


# The contract's math surface. `min`, `max` and `clamp` select as written there, so NaN and equal operands pick the
# second operand.
_MATH = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "atan2": np.arctan2,
    "tanh": np.tanh,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "rsqrt": lambda value: np.asarray(value).dtype.type(1) / np.sqrt(value),
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.rint,
    "trunc": np.trunc,
    "sign": _sign,
    "fma": _fma,
    "abs": np.abs,
    "min": lambda left, right: np.where(left < right, left, right),
    "max": lambda left, right: np.where(left > right, left, right),
    "clamp": lambda value, low, high: (lambda raised: np.where(raised < high, raised, high))(
        np.where(value > low, value, low)
    ),
    "pow": np.power,
    "isnan": np.isnan,
    "isfinite": np.isfinite,
    "dot": lambda left, right: np.sum(np.asarray(left) * np.asarray(right)),
    "cross": np.cross,
    "norm": _norm,
    "normalize": lambda value: np.asarray(value) / _norm(value),
    "reflect": lambda direction, normal: (
        np.asarray(direction) - 2 * np.sum(np.asarray(normal) * direction) * np.asarray(normal)
    ),
    "matmul": np.matmul,
    "any": np.any,
    "all": np.all,
    "select": np.where,
    "workgroup_uniform": lambda value: value,
}
_ATOMICS = {
    "atomic_add": lambda old, value: old + value,
    "atomic_min": lambda old, value: np.where(value < old, value, old),
    "atomic_max": lambda old, value: np.where(value > old, value, old),
    "atomic_exchange": lambda old, value: value,
}
_BARRIERS = {"workgroup_barrier": "workgroup", "storage_barrier": "storage"}


class _Program:
    def __init__(
        self,
        functions: Iterable[TypedFunctionInstance],
        structs: tuple[tuple[str, tuple[tuple[str, ConcreteType], ...]], ...],
    ) -> None:
        self._functions = {function.symbol: function for function in functions}
        self._structs = dict(structs)
        self._expressions: dict[int, Any] = {}
        self._statements: dict[int, TypedStatement] = {}
        for function in self._functions.values():
            self._index(function.body)

    def _index(self, statements: Iterable[TypedStatement]) -> None:
        for statement in statements:
            self._statements[id(statement.source)] = statement
            for expression in statement.expressions:
                self._expressions[id(expression.source)] = expression
            self._index(statement.children)

    def function(self, symbol: str) -> TypedFunctionInstance:
        if symbol not in self._functions:
            raise ReferenceUnsupported(f"no typed function {symbol!r}")
        return self._functions[symbol]

    def dispatch(
        self,
        entry: TypedFunctionInstance,
        arguments: tuple[Any, ...],
        grid: tuple[int, int, int] | None,
        workgroup: tuple[int, int, int],
    ) -> dict[str, np.ndarray]:
        user = [parameter for parameter in entry.parameters if parameter.builtin is None]
        unknown = [parameter.builtin for parameter in entry.parameters if parameter.builtin not in (None, *_BUILTINS)]
        if unknown:
            raise ReferenceUnsupported(f"the builtin {unknown[0]!r} is not modelled")
        if len(arguments) != len(user):
            raise ReferenceUnsupported(f"{entry.symbol} takes {len(user)} arguments, not {len(arguments)}")
        bound: dict[str, Any] = {}
        for parameter, argument in zip(user, arguments, strict=True):
            if parameter.type.kind in {"tensor_view", "tensor_view_abi"}:
                array = np.array(argument.to_numpy() if hasattr(argument, "to_numpy") else argument)
                element = parameter.type.arguments[0]
                assert isinstance(element, ConcreteType)
                bound[parameter.name] = _Storage(parameter.name, array.astype(_dtype(element)))
            else:
                bound[parameter.name] = _convert(argument, parameter.type)
        if grid is None:
            grid = self._inferred_grid(entry, bound, workgroup)
        for group_index, group_id in enumerate(_lexicographic(grid)):
            self._run_group(entry, bound, group_index, group_id, workgroup)
        return {name: value.array for name, value in bound.items() if isinstance(value, _Storage)}

    @staticmethod
    def _inferred_grid(
        entry: TypedFunctionInstance, bound: Mapping[str, Any], workgroup: tuple[int, int, int]
    ) -> tuple[int, int, int]:
        writable = entry.storage_activity.writable_roots if entry.storage_activity is not None else frozenset()
        shapes = {
            value.array.shape for name, value in bound.items() if name in writable and isinstance(value, _Storage)
        }
        if len(shapes) != 1 or len(next(iter(shapes))) > 3:
            raise ReferenceUnsupported("the grid cannot be inferred; pass grid=")
        extent = (*reversed(next(iter(shapes))), 1, 1, 1)[:3]
        return tuple((extent[axis] + workgroup[axis] - 1) // workgroup[axis] for axis in range(3))  # type: ignore[return-value]

    def _run_group(
        self,
        entry: TypedFunctionInstance,
        bound: Mapping[str, Any],
        group_index: int,
        group_id: tuple[int, int, int],
        workgroup: tuple[int, int, int],
    ) -> None:
        group = _Group(group_index, storage={})
        size = workgroup[0] * workgroup[1] * workgroup[2]
        running: list[tuple[_Invocation, _Execution]] = []
        for local_index, local_id in enumerate(_lexicographic(workgroup)):
            global_id = tuple(group_id[axis] * workgroup[axis] + local_id[axis] for axis in range(3))
            invocation = _Invocation(
                group_index * size + local_index,
                group,
                {
                    "global_invocation_id": np.array(global_id, np.uint32),
                    "local_invocation_id": np.array(local_id, np.uint32),
                    "workgroup_id": np.array(group_id, np.uint32),
                },
            )
            frame = dict(bound)
            for parameter in entry.parameters:
                if parameter.builtin is not None:
                    frame[parameter.name] = _convert(invocation.builtins[parameter.builtin], parameter.type)
            running.append((invocation, self._body(entry, frame, invocation)))
        # Invocations run in turn up to the next barrier, which every one of them must reach before any continues.
        while running:
            barriers: list[str] = []
            finished = 0
            for _, execution in running:
                try:
                    barriers.append(next(execution))
                except StopIteration:
                    finished += 1
            if finished and barriers:
                raise ReferenceViolation("a barrier is not reached by every invocation of the workgroup")
            if not barriers:
                return
            if len(set(barriers)) != 1:
                raise ReferenceViolation("invocations of one workgroup wait at different barriers")
            kind = barriers[0].split(":")[0]
            if kind == "workgroup":
                group.workgroup_epoch += 1
            else:
                group.storage_epoch += 1

    def _body(self, function: TypedFunctionInstance, frame: dict[str, Any], invocation: _Invocation) -> _Execution:
        signal = yield from self._block(function.source.body, frame, invocation)
        if function.result_type is None:
            return None
        if not isinstance(signal, _Return):
            raise ReferenceUnsupported(f"{function.symbol} ends without returning a value")
        return _Return(_convert(signal.value, function.result_type))

    def _call(self, function: TypedFunctionInstance, arguments: list[Any], invocation: _Invocation) -> _Execution:
        frame = {
            parameter.name: _convert(argument, parameter.type)
            for parameter, argument in zip(function.parameters, arguments, strict=True)
        }
        return self._body(function, frame, invocation)

    def _block(self, statements: list[ast.stmt], frame: dict[str, Any], invocation: _Invocation) -> _Execution:
        for statement in statements:
            signal = yield from self._statement(statement, frame, invocation)
            if signal is not None:
                return signal
        return None

    def _typed_statement(self, node: ast.stmt) -> TypedStatement:
        statement = self._statements.get(id(node))
        if statement is None:
            raise ReferenceUnsupported(f"no typed record for `{ast.unparse(node)}`")
        return statement

    def _statement(self, node: ast.stmt, frame: dict[str, Any], invocation: _Invocation) -> _Execution:
        if isinstance(node, ast.Pass):
            return None
        if isinstance(node, ast.Break):
            return _BREAK
        if isinstance(node, ast.Continue):
            return _CONTINUE
        if isinstance(node, ast.Return):
            return _Return(None if node.value is None else self._value(node.value, frame, invocation))
        if isinstance(node, ast.Expr):
            yield from self._expression_statement(node.value, frame, invocation)
            return None
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            if node.value is None:
                raise ReferenceUnsupported("a declaration without a value")
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            name = targets[0].id if isinstance(targets[0], ast.Name) else ast.unparse(node.value)
            value = self._workgroup_storage(node.value, name, invocation) or self._value(node.value, frame, invocation)
            lvalues = self._typed_statement(node).lvalues
            for target in targets:
                self._assign(target, value, lvalues, frame, invocation)
            return None
        if isinstance(node, ast.AugAssign):
            return self._augmented(node, frame, invocation)
        if isinstance(node, ast.If):
            branch = node.body if self._condition(node.test, frame, invocation) else node.orelse
            return (yield from self._block(branch, frame, invocation))
        if isinstance(node, ast.For):
            return (yield from self._for(node, frame, invocation))
        if isinstance(node, ast.While):
            while self._condition(node.test, frame, invocation):
                signal = yield from self._block(node.body, frame, invocation)
                if isinstance(signal, _Return):
                    return signal
                if signal is _BREAK:
                    return None
            return (yield from self._block(node.orelse, frame, invocation))
        raise ReferenceUnsupported(f"the statement `{ast.unparse(node)}` is not modelled")

    def _expression_statement(self, node: ast.expr, frame: dict[str, Any], invocation: _Invocation) -> _Execution:
        record = self._expressions.get(id(node))
        if isinstance(node, ast.Call) and record is not None:
            if record.operation in _BARRIERS:
                yield f"{_BARRIERS[record.operation]}:{id(node)}"
                return None
            if record.operation in self._functions:
                arguments = self._arguments(node, self._functions[record.operation], frame, invocation)
                yield from self._call(self._functions[record.operation], arguments, invocation)
                return None
        self._value(node, frame, invocation)
        return None

    def _for(self, node: ast.For, frame: dict[str, Any], invocation: _Invocation) -> _Execution:
        call = node.iter
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "static":
            call = call.args[0]
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "range"):
            raise ReferenceUnsupported(f"the loop `for ... in {ast.unparse(node.iter)}` is not modelled")
        if not isinstance(node.target, ast.Name):
            raise ReferenceUnsupported("a loop target other than a name")
        bounds = [_python_int(self._value(argument, frame, invocation)) for argument in call.args]
        start, stop, step = (0, bounds[0], 1) if len(bounds) == 1 else (*bounds, 1)[:3]
        if step == 0:
            raise ReferenceViolation("a range step of zero")
        target_type = self._loop_variable_type(node)
        for value in range(start, stop, step):
            frame[node.target.id] = _convert(value, target_type)
            signal = yield from self._block(node.body, frame, invocation)
            if isinstance(signal, _Return):
                return signal
            if signal is _BREAK:
                return None
        return (yield from self._block(node.orelse, frame, invocation))

    def _loop_variable_type(self, node: ast.For) -> ConcreteType:
        assert isinstance(node.target, ast.Name)
        statement = self._typed_statement(node)
        for lvalue in statement.lvalues:
            if lvalue.name == node.target.id:
                return lvalue.type
        return ConcreteType("scalar", "i32")

    def _augmented(self, node: ast.AugAssign, frame: dict[str, Any], invocation: _Invocation) -> None:
        lvalues = self._typed_statement(node).lvalues
        if isinstance(node.target, ast.Name):
            target_type = self._lvalue(lvalues, node.target.id).type
            current = frame[node.target.id]
        elif isinstance(node.target, ast.Subscript):
            storage, indices = self._storage_target(node.target, frame, invocation)
            target_type = _scalar_type(storage.array.dtype)
            current = storage.read(indices, invocation)
        else:
            raise ReferenceUnsupported(f"the target `{ast.unparse(node.target)}` is not modelled")
        operand = _convert(self._value(node.value, frame, invocation), target_type)
        result = _convert(_binary(type(node.op), _convert(current, target_type), operand), target_type)
        if isinstance(node.target, ast.Name):
            frame[node.target.id] = result
        else:
            storage.write(indices, result, invocation)

    @staticmethod
    def _lvalue(lvalues: tuple[LValue, ...], name: str) -> LValue:
        for lvalue in lvalues:
            if lvalue.name == name:
                return lvalue
        raise ReferenceUnsupported(f"no typed target {name!r}")

    def _assign(
        self,
        target: ast.expr,
        value: Any,
        lvalues: tuple[LValue, ...],
        frame: dict[str, Any],
        invocation: _Invocation,
    ) -> None:
        if isinstance(target, ast.Name):
            lvalue = self._lvalue(lvalues, target.id)
            frame[target.id] = value if isinstance(value, _Storage) else _convert(value, lvalue.type)
        elif isinstance(target, ast.Subscript):
            storage, indices = self._storage_target(target, frame, invocation)
            storage.write(indices, value, invocation)
        elif isinstance(target, ast.Tuple):
            items = tuple(value) if isinstance(value, tuple) else tuple(np.asarray(value))
            if len(items) != len(target.elts):
                raise ReferenceUnsupported(f"`{ast.unparse(target)}` unpacks {len(items)} values")
            for element, item in zip(target.elts, items, strict=True):
                self._assign(element, item, lvalues, frame, invocation)
        else:
            raise ReferenceUnsupported(f"the target `{ast.unparse(target)}` is not modelled")

    def _storage_target(
        self, target: ast.Subscript, frame: dict[str, Any], invocation: _Invocation
    ) -> tuple[_Storage, tuple[int, ...]]:
        if not isinstance(target.value, ast.Name):
            raise ReferenceUnsupported(f"the store `{ast.unparse(target)}` does not go through a named TensorView")
        storage = self._value(target.value, frame, invocation)
        if not isinstance(storage, _Storage):
            raise ReferenceUnsupported(f"`{ast.unparse(target)}` updates a Value; only TensorViews take stores")
        return storage, self._indices(target.slice, frame, invocation)

    def _workgroup_storage(self, node: ast.expr, name: str, invocation: _Invocation) -> _Storage | None:
        record = self._expressions.get(id(node))
        if record is None or record.operation != "workgroup_storage":
            return None
        storage = invocation.group_state.storage
        assert storage is not None
        if id(node) not in storage:
            element = record.type.arguments[0]
            assert isinstance(element, ConcreteType)
            shape = tuple(int(extent) for extent in record.type.arguments[1])  # type: ignore[union-attr]
            # Struct elements are StructValues in an object array; stores replace a whole element.
            array = np.full(shape, None, object) if element.kind == "struct" else np.zeros(shape, _dtype(element))
            storage[id(node)] = _Storage(name, array, workgroup=True)
        return storage[id(node)]

    def _condition(self, node: ast.expr, frame: dict[str, Any], invocation: _Invocation) -> bool:
        value = np.asarray(self._value(node, frame, invocation))
        if value.shape != () or value.dtype != np.bool_:
            raise ReferenceUnsupported(f"the condition `{ast.unparse(node)}` is not a bool")
        return bool(value)

    def _indices(self, node: ast.expr, frame: dict[str, Any], invocation: _Invocation) -> tuple[int, ...]:
        elements = node.elts if isinstance(node, ast.Tuple) else [node]
        if any(isinstance(element, ast.Slice) for element in elements):
            raise ReferenceUnsupported(f"the slice `{ast.unparse(node)}` is not modelled")
        # Constant Tuple indices carry no typed record; any literal index is a compile-time integer.
        return tuple(
            element.value
            if isinstance(element, ast.Constant) and type(element.value) is int
            else _python_int(self._value(element, frame, invocation))
            for element in elements
        )

    def _arguments(
        self, node: ast.Call, function: TypedFunctionInstance, frame: dict[str, Any], invocation: _Invocation
    ) -> list[Any]:
        values = [self._value(argument, frame, invocation) for argument in node.args]
        names = [parameter.name for parameter in function.parameters]
        by_keyword = {keyword.arg: self._value(keyword.value, frame, invocation) for keyword in node.keywords}
        return [*values, *(by_keyword[name] for name in names[len(values) :])]

    def _value(self, node: ast.expr, frame: dict[str, Any], invocation: _Invocation) -> Any:
        record = self._expressions.get(id(node))
        if isinstance(node, ast.Name):
            if node.id not in frame:
                raise ReferenceUnsupported(f"the name {node.id!r} has no value")
            return frame[node.id]
        if record is None:
            raise ReferenceUnsupported(f"no typed record for `{ast.unparse(node)}`")
        if isinstance(node, ast.Constant):
            return _convert(node.value, record.type)
        if isinstance(node, ast.BinOp):
            left = self._value(node.left, frame, invocation)
            right = self._value(node.right, frame, invocation)
            left_type, right_type = record.operand_types if len(record.operand_types) == 2 else (record.type,) * 2
            return _convert(_binary(type(node.op), _convert(left, left_type), _convert(right, right_type)), record.type)
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise ReferenceUnsupported("chained comparisons are not in the language")
            left = self._value(node.left, frame, invocation)
            right = self._value(node.comparators[0], frame, invocation)
            left_type, right_type = record.operand_types
            with np.errstate(invalid="ignore"):
                result = _COMPARISONS[type(node.ops[0])](_convert(left, left_type), _convert(right, right_type))
            return _convert(result, record.type)
        if isinstance(node, ast.BoolOp):
            want = isinstance(node.op, ast.Or)
            for operand in node.values:
                if self._condition(operand, frame, invocation) == want:
                    return np.bool_(want)
            return np.bool_(not want)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return np.bool_(not self._condition(node.operand, frame, invocation))
            operand = self._value(node.operand, frame, invocation)
            with np.errstate(all="ignore"):
                result = {ast.USub: np.negative, ast.UAdd: np.positive, ast.Invert: np.invert}[type(node.op)](
                    _convert(operand, record.type)
                )
            return _convert(result, record.type)
        if isinstance(node, ast.IfExp):
            branch = node.body if self._condition(node.test, frame, invocation) else node.orelse
            return _convert(self._value(branch, frame, invocation), record.type)
        if isinstance(node, ast.Tuple):
            return _convert(tuple(self._value(element, frame, invocation) for element in node.elts), record.type)
        if isinstance(node, ast.Subscript):
            return _convert(self._subscript(node, frame, invocation), record.type)
        if isinstance(node, ast.Attribute):
            return _convert(self._attribute(node, frame, invocation), record.type)
        if isinstance(node, ast.Call):
            return self._call_value(node, record, frame, invocation)
        raise ReferenceUnsupported(f"the expression `{ast.unparse(node)}` is not modelled")

    def _subscript(self, node: ast.Subscript, frame: dict[str, Any], invocation: _Invocation) -> Any:
        base = self._value(node.value, frame, invocation)
        indices = self._indices(node.slice, frame, invocation)
        if isinstance(base, _Storage):
            return base.read(indices, invocation)
        if isinstance(base, tuple):
            return base[indices[0]]
        array = np.asarray(base)
        resolved = []
        for axis, index in enumerate(indices):
            extent = array.shape[axis]
            position = index + extent if index < 0 else index
            if not 0 <= position < extent:
                raise ReferenceViolation(f"`{ast.unparse(node)}` reads index {index} of an extent {extent}")
            resolved.append(position)
        return array[tuple(resolved)]

    def _attribute(self, node: ast.Attribute, frame: dict[str, Any], invocation: _Invocation) -> Any:
        base = self._value(node.value, frame, invocation)
        if isinstance(base, StructValue):
            return base.field(node.attr)
        if node.attr == "shape":
            return tuple(np.int32(extent) for extent in (base.array if isinstance(base, _Storage) else base).shape)
        if all(letter in _SWIZZLE for letter in node.attr):
            array = np.asarray(base)
            selected = array[[_SWIZZLE[letter] for letter in node.attr]]
            return selected[0] if len(node.attr) == 1 else selected
        raise ReferenceUnsupported(f"the attribute `{ast.unparse(node)}` is not modelled")

    def _call_value(self, node: ast.Call, record: Any, frame: dict[str, Any], invocation: _Invocation) -> Any:
        operation = record.operation
        if operation in self._functions:
            function = self._functions[operation]
            execution = self._call(function, self._arguments(node, function, frame, invocation), invocation)
            try:
                next(execution)
            except StopIteration as stop:
                signal = stop.value
                return None if signal is None else signal.value
            raise ReferenceUnsupported(f"{operation} waits at a barrier inside an expression")
        if record.type.kind == "struct" and operation == record.type.name:
            return self._construct_struct(node, record.type, frame, invocation)
        if operation in _DTYPES:
            (argument,) = node.args
            return _convert(self._value(argument, frame, invocation), record.type)
        if operation in {"Vector", "Matrix", "Tensor"}:
            (argument,) = node.args
            return _convert(self._literal(argument, frame, invocation), record.type)
        if operation in _ATOMICS:
            storage = self._value(node.args[0], frame, invocation)
            if not isinstance(storage, _Storage):
                raise ReferenceUnsupported("an atomic on a Value")
            indices = self._indices(node.args[1], frame, invocation)
            value = _convert(self._value(node.args[2], frame, invocation), record.type)
            where = storage.atomic(indices, invocation)
            old = _convert(storage.array[where].reshape(()), record.type)
            with np.errstate(all="ignore"):
                storage.array[where] = _convert(_ATOMICS[operation](old, value), record.type)
            return old
        if operation == "scatter":
            storage = self._value(node.args[0], frame, invocation)
            if not isinstance(storage, _Storage):
                raise ReferenceUnsupported("a scatter into a Value")
            indices = self._indices(node.args[1], frame, invocation)
            value = _convert(self._value(node.args[2], frame, invocation), _scalar_type(storage.array.dtype))
            storage.write(indices, value, invocation)
            return None
        if operation in _MATH:
            values = [self._value(argument, frame, invocation) for argument in node.args]
            with np.errstate(all="ignore"):
                return _convert(_MATH[operation](*values), record.type)
        raise ReferenceUnsupported(f"the call `{ast.unparse(node)}` ({operation}) is not modelled")

    def _literal(self, node: ast.expr, frame: dict[str, Any], invocation: _Invocation) -> Any:
        if isinstance(node, (ast.List, ast.Tuple)) and id(node) not in self._expressions:
            return [self._literal(element, frame, invocation) for element in node.elts]
        return self._value(node, frame, invocation)

    def _construct_struct(
        self, node: ast.Call, struct_type: ConcreteType, frame: dict[str, Any], invocation: _Invocation
    ) -> StructValue:
        fields = self._structs.get(struct_type.name)
        if fields is None:
            raise ReferenceUnsupported(f"no declaration of Struct {struct_type.name}")
        values = [self._value(argument, frame, invocation) for argument in node.args]
        by_keyword = {keyword.arg: self._value(keyword.value, frame, invocation) for keyword in node.keywords}
        ordered = [*values, *(by_keyword[name] for name, _ in fields[len(values) :])]
        return StructValue(
            struct_type.name,
            tuple(
                (name, _convert(value, field_type)) for (name, field_type), value in zip(fields, ordered, strict=True)
            ),
        )


def _scalar_type(dtype: np.dtype) -> ConcreteType:
    for name, scalar in _DTYPES.items():
        if np.dtype(scalar) == dtype:
            return ConcreteType("scalar", name)
    raise ReferenceUnsupported(f"{dtype} storage is not modelled")


def _lexicographic(extent: tuple[int, int, int]) -> Iterable[tuple[int, int, int]]:
    """Every id in the extent, x varying fastest."""
    for z, y, x in itertools.product(range(extent[2]), range(extent[1]), range(extent[0])):
        yield (x, y, z)
