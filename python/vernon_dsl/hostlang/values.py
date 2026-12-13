"""Host Values at the Python boundary: what Host functions accept from and return to Python callers and bindings."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..frontend.model import ConcreteType
from .layout import StructFields, members, tensor_count

_INTEGER_RANGES = {
    "i32": (-(1 << 31), (1 << 31) - 1),
    "u32": (0, (1 << 32) - 1),
    "i64": (-(1 << 63), (1 << 63) - 1),
    "u64": (0, (1 << 64) - 1),
}
_FLOATS = {"f32": np.float32, "f64": np.float64}


class HostError(RuntimeError):
    """Structured Host error layered on the C `int32_t` status ABI (`VH_STATUS_*`)."""

    def __init__(self, status: int = -8, message: str | None = None):
        code = int(status)
        if code == 0:
            code = -8
        self.status = code
        text = message if message is not None else f"HostError (status {code})"
        super().__init__(text)


class HostExecutionError(HostError):
    """A Host function returned a nonzero status: an extern's status, or a negative HostStatus of its own."""

    def __init__(self, status: int, message: str):
        super().__init__(status, f"{message} (status {status})")


def scalar_value(raw: Any, name: str) -> Any:
    """A scalar read from native memory or a ctypes result, as Python holds it."""

    if name == "bool":
        return bool(raw)
    if name in _FLOATS:
        return _FLOATS[name](raw)
    low, high = _INTEGER_RANGES[name]
    return (int(raw) - low) % (high - low + 1) + low


def literal_value(value: bool | int | float, name: str) -> Any:
    """A source literal at the type inference gave it; the emitter prints exactly this value."""

    if name == "bool":
        return bool(value)
    if name in _FLOATS:
        with np.errstate(over="ignore"):
            converted = _FLOATS[name](value)
        if math.isfinite(value) and not np.isfinite(converted):
            raise OverflowError(f"literal {value!r} does not fit in {name}")
        return converted
    low, high = _INTEGER_RANGES[name]
    if isinstance(value, bool):
        return int(value)
    if not isinstance(value, int) or not low <= value <= high:
        raise OverflowError(f"literal {value!r} does not fit in {name}")
    return value


def element_of(value_type: ConcreteType) -> ConcreteType:
    """The element of a Tensor, list, optional or TensorStorage, the value type of a dict, or a scalar itself."""

    if value_type.kind in {"tensor", "list", "dict", "storage", "optional"}:
        element = value_type.arguments[-1 if value_type.kind == "dict" else 0]
        assert isinstance(element, ConcreteType)
        return element
    return value_type


def key_of(value_type: ConcreteType) -> ConcreteType:
    key = value_type.arguments[0]
    assert value_type.kind == "dict" and isinstance(key, ConcreteType)
    return key


def _matches_concrete(value: Any, value_type: ConcreteType) -> bool:
    if value_type.kind == "str":
        return isinstance(value, str)
    if value_type.kind in {"struct", "enum", "handle"}:
        return type(value).__name__ == value_type.name
    if value_type.kind == "scalar":
        if value_type.name == "bool":
            return isinstance(value, (bool, np.bool_))
        if value_type.name == "i32":
            return type(value) is int or isinstance(value, np.int32)
        if value_type.name == "u32":
            return isinstance(value, np.uint32)
        if value_type.name == "i64":
            return isinstance(value, np.int64)
        if value_type.name == "u64":
            return isinstance(value, np.uint64)
        if value_type.name == "f32":
            return type(value) is float or isinstance(value, np.float32)
        if value_type.name == "f64":
            return isinstance(value, np.float64)
    if value_type.kind == "tensor" and isinstance(value, np.ndarray):
        element = element_of(value_type)
        shape = tuple(int(extent) for extent in value_type.arguments[1:])  # type: ignore[arg-type]
        return value.shape == shape and str(value.dtype) == {
            "bool": "bool",
            "i32": "int32",
            "u32": "uint32",
            "i64": "int64",
            "u64": "uint64",
            "f32": "float32",
            "f64": "float64",
        }.get(element.name, "")
    return False


def from_python(value: Any, value_type: ConcreteType, fields: StructFields) -> Any:
    """Checks and flattens a Python argument: scalars stay scalars, Tensors become flat tuples, and Structs and
    Tuples become member tuples. Structs may be given as mappings, sequences, or objects with the field names. An
    enum is its int32_t value: an IntEnum member is an int, and values are not checked against the members, as in
    C."""

    if value_type.kind == "str":
        if not isinstance(value, str):
            raise TypeError(f"str expects str, got {type(value).__name__}")
        return value
    if value_type.kind == "optional":
        if value is None:
            return None
        inner = element_of(value_type)
        if inner.kind == "str":
            if not isinstance(value, str):
                raise TypeError(f"{value_type.spelling} expects str or None, got {type(value).__name__}")
            return value
        return from_python(value, inner, fields)
    if value_type.kind == "enum":
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{value_type.spelling} expects an IntEnum member or int, got {type(value).__name__}")
        value_type = ConcreteType("scalar", "i32")
    if value_type.kind == "scalar":
        if value_type.name == "bool":
            return bool(value)
        if value_type.name in _FLOATS:
            return _FLOATS[value_type.name](value)
        integer = int(value)
        low, high = _INTEGER_RANGES[value_type.name]
        if not low <= integer <= high:
            raise OverflowError(f"{integer} is out of range for {value_type.name}")
        return integer
    if value_type.kind == "handle":
        integer = int(getattr(value, "bits", value))
        if not 0 <= integer < 1 << 64:
            raise OverflowError(f"handle bits {integer} do not fit in 64 bits")
        return integer
    if value_type.kind == "tensor":
        element = element_of(value_type)
        shape = tuple(int(extent) for extent in value_type.arguments[1:])  # type: ignore[arg-type]
        if element.kind == "scalar":
            flat = np.asarray(value).reshape(-1).tolist()
        else:
            flat = _flatten_ndim(value, len(shape))
        if len(flat) != tensor_count(value_type):
            raise ValueError(f"{value_type.spelling} requires {tensor_count(value_type)} elements")
        return tuple(from_python(item, element, fields) for item in flat)
    if value_type.kind == "struct":
        names = [name for name, _ in fields(value_type.name)]
        if isinstance(value, Mapping):
            items: Sequence[Any] = [value[name] for name in names]
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            items = value
        else:
            items = [getattr(value, name) for name in names]
        return tuple(
            from_python(item, member, fields) for item, member in zip(items, members(value_type, fields), strict=True)
        )
    if value_type.kind == "variant":
        arms = fields.variant_arms(value_type.name)
        if isinstance(value, Mapping) and len(value) == 1:
            (arm_name, payload_val) = next(iter(value.items()))
            for idx, (aname, mtype) in enumerate(arms):
                if aname == arm_name:
                    return (idx, from_python(payload_val, mtype, fields))
            raise ValueError(f"union '{value_type.name}' has no member '{arm_name}'")
        for idx, (_aname, mtype) in enumerate(arms):
            if _matches_concrete(value, mtype):
                return (idx, from_python(value, mtype, fields))
        raise TypeError(
            f"{value_type.spelling} expects a member of union '{value_type.name}', got {type(value).__name__}"
        )
    if value_type.kind == "tuple":
        return tuple(
            from_python(item, member, fields) for item, member in zip(value, members(value_type, fields), strict=True)
        )
    raise TypeError(f"{value_type.spelling} cannot cross the Python boundary")


def to_python(value: Any, value_type: ConcreteType, fields: StructFields) -> Any:
    """Structs become dicts in field order, Vectors tuples, Matrices tuples of rows; f32 keeps numpy.float32 so its
    rounding stays visible."""

    if value_type.kind == "optional":
        if value is None:
            return None
        inner = element_of(value_type)
        return value if inner.kind == "str" else to_python(value, inner, fields)
    if value_type.kind in {"scalar", "handle", "enum"}:
        return value
    if value_type.kind == "tensor":
        element = element_of(value_type)
        shape = tuple(int(extent) for extent in value_type.arguments[1:])  # type: ignore[arg-type]
        return _nested(tuple(to_python(item, element, fields) for item in value), shape)
    if value_type.kind == "struct":
        return {
            name: to_python(item, member, fields)
            for (name, member), item in zip(fields(value_type.name), value, strict=True)
        }
    if value_type.kind == "variant":
        tag, payload = value
        arms = fields.variant_arms(value_type.name)
        arm_name, mtype = arms[tag]
        return {arm_name: payload if mtype.kind == "str" else to_python(payload, mtype, fields)}
    if value_type.kind == "tuple":
        return tuple(
            to_python(item, member, fields) for item, member in zip(value, members(value_type, fields), strict=True)
        )
    raise TypeError(f"{value_type.spelling} cannot cross the Python boundary")


def _flatten_ndim(value: Any, ndim: int) -> list[Any]:
    if ndim <= 1:
        return list(value)
    result: list[Any] = []
    for item in value:
        result.extend(_flatten_ndim(item, ndim - 1))
    return result


def _nested(flat: tuple[Any, ...], shape: tuple[int, ...]) -> tuple[Any, ...]:
    if len(shape) <= 1:
        return flat
    step = len(flat) // shape[0]
    return tuple(_nested(flat[row * step : (row + 1) * step], shape[1:]) for row in range(shape[0]))
