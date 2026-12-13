"""Host code in development: the source runs as ordinary CPython, with no rewriting.

Scalars are numpy scalars (`f32(x)` is `numpy.float32(x)`), Vectors and Matrices are the immutable numpy Tensors of
`vernon_dsl.types`, Structs are `@struct` values, and an `@extern` call dispatches to the binding of the
registry the outermost Host call runs with. Arithmetic follows numpy, not the compiled code's rules, so results may
differ where the two disagree (`specs/host/design.md` lists where); the type checker still runs before Host code
first runs, so code the compiler would reject fails in development too.

A Host class instance keeps its state in a ctypes Structure with the class's C layout. The reflection table, C
callers, and state migration therefore see the same bytes in development as in packaged builds.
"""

from __future__ import annotations

import ctypes
import functools
import inspect
import sys
import types
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, TypeVar, Union, get_args, get_origin, get_type_hints

import numpy as np

from .._markers import dsl_kind, is_struct_class
from ..frontend.model import ConcreteType
from ..host_values import _matches_union_member, flatten_runtime_union
from ..types import Matrix, Tensor, TypeExpr, Vector, _Scalar
from .externs import ExternRegistry, HostSpan, HostStr
from .layout import layout, storage_rank, variant_layout
from .model import ExternAbi, HostProgram, HostStatus
from .reflect import BuiltTable, VhType, describe
from .values import HostError, HostExecutionError, element_of, key_of

if TYPE_CHECKING:
    from .function import ExternFunction

_ACTIVE: ContextVar[HostRuntime | None] = ContextVar("vernon_host_runtime", default=None)

_SCALARS: dict[str, tuple[Any, Any]] = {
    "bool": (np.bool_, ctypes.c_bool),
    "i32": (np.int32, ctypes.c_int32),
    "u32": (np.uint32, ctypes.c_uint32),
    "i64": (np.int64, ctypes.c_int64),
    "u64": (np.uint64, ctypes.c_uint64),
    "f32": (np.float32, ctypes.c_float),
    "f64": (np.float64, ctypes.c_double),
}
_ALIASES: dict[Any, str] = {bool: "bool", int: "i32", float: "f32"}
_TENSORS: dict[str, type[Tensor]] = {"Vector": Vector, "Matrix": Matrix, "Tensor": Tensor}


def _structure(name: str, fields: list[tuple[str, Any]]) -> Any:
    # A memberless Struct still occupies a byte, as `layout` gives it.
    return type(name, (ctypes.Structure,), {"_fields_": fields or [("_vh_empty", ctypes.c_uint8)]})


def _nested(array: np.ndarray) -> Any:
    if array.ndim <= 1:
        return tuple(array)
    return tuple(_nested(row) for row in array)


# Codecs: how one Host type moves between Python values, Host code's values, and its C layout.


class Codec:
    """`value` accepts what a Python caller or binding may give and returns what Host code holds; `boundary` is what
    Python extern bindings receive; `read` and `write` convert a ctypes field's value, which is a Python scalar when
    `simple` and a ctypes object sharing the field's memory otherwise."""

    ctype: Any
    simple = False

    def value(self, item: Any) -> Any:
        raise NotImplementedError

    def boundary(self, item: Any) -> Any:
        return item

    def read(self, raw: Any) -> Any:
        raise NotImplementedError

    def write(self, item: Any) -> Any:
        raise NotImplementedError

    def get(self, state: Any, name: str, owner: Any) -> Any:
        return self.read(getattr(state, name))

    def set(self, state: Any, name: str, item: Any, owner: Any = None) -> None:
        setattr(state, name, self.write(item))

    def release(self, address: int, allocator: int | None) -> None:
        """Frees the memory a value at `address` owns; only containers, and classes holding them, own any."""

    def read_at(self, address: int) -> Any:
        raw = self.ctype.from_address(address)
        return self.read(raw.value if self.simple else raw)

    def write_at(self, address: int, item: Any) -> None:
        if self.simple:
            self.ctype.from_address(address).value = self.write(self.value(item))
        else:
            converted = self.write(item)
            ctypes.memmove(address, ctypes.addressof(converted), ctypes.sizeof(converted))


class _ScalarCodec(Codec):
    simple = True

    def __init__(self, name: str):
        self.name = name
        self.type, self.ctype = _SCALARS[name]
        self.convert: Callable[[Any], Any] = (
            float if name in {"f32", "f64"} else (lambda item: bool(item)) if name == "bool" else int
        )

    def value(self, item: Any) -> Any:
        return self.type(item)

    def boundary(self, item: Any) -> Any:
        return item if self.name in {"f32", "f64"} else self.convert(item)

    def read(self, raw: Any) -> Any:
        return self.type(raw)

    def write(self, item: Any) -> Any:
        return self.convert(item)


class _HandleCodec(Codec):
    """Host code holds a handle as a value of its class; C and Python bindings receive its 64 bits."""

    simple = True
    ctype = ctypes.c_uint64

    def __init__(self, cls: type[Any]):
        self.cls = cls

    def value(self, item: Any) -> Any:
        return item if type(item) is self.cls else self.cls(item)

    read = value

    def boundary(self, item: Any) -> Any:
        return int(getattr(item, "bits", item))

    write = boundary


class _EnumCodec(Codec):
    """Enums are their int32_t value. Host code holds the IntEnum member, or the plain int for a value that names
    none, which compiled code passes along unchecked and which equals no member there either."""

    simple = True
    ctype = ctypes.c_int32

    def __init__(self, cls: type[Any]):
        self.cls = cls

    def value(self, item: Any) -> Any:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise TypeError(f"{self.cls.__name__} expects a member or int, got {type(item).__name__}")
        number = int(item)
        if not -(1 << 31) <= number < 1 << 31:
            raise OverflowError(f"{number} is out of range for the int32_t of {self.cls.__name__}")
        return self.cls._value2member_map_.get(number, number)

    read = value

    def boundary(self, item: Any) -> Any:
        return int(item)

    write = boundary


class _StrView(ctypes.Structure):
    """A VhStrArg whose data is read as an address: the bytes are `size` long and need no terminating NUL."""

    _fields_ = [("data", ctypes.c_void_p), ("size", ctypes.c_uint64)]


class _StrCodec(Codec):
    ctype = HostStr

    def value(self, item: Any) -> Any:
        return str(item)


class _TensorCodec(Codec):
    def __init__(self, kind: type[Tensor], scalar: str, shape: tuple[int, ...]):
        self.kind = kind
        self.shape = shape
        self.dtype = np.dtype(_SCALARS[scalar][0])
        self.ctype = _SCALARS[scalar][1] * int(np.prod(shape))

    def value(self, item: Any) -> Any:
        if (
            isinstance(item, self.kind)
            and item.dtype == self.dtype
            and item.shape == self.shape
            and not item.flags.writeable
        ):
            return item
        array = np.array(item, dtype=self.dtype)
        if array.shape != self.shape:
            if array.size != int(np.prod(self.shape)):
                raise TypeError(f"{self.kind.__name__} of shape {self.shape} cannot hold shape {array.shape}")
            array = array.reshape(self.shape)
        return self.kind._result(array)

    def boundary(self, item: Any) -> Any:
        return _nested(np.asarray(item))

    def read(self, raw: Any) -> Any:
        return self.kind._result(np.ctypeslib.as_array(raw).reshape(self.shape).copy())

    def write(self, item: Any) -> Any:
        return self.ctype.from_buffer_copy(np.ascontiguousarray(self.value(item)).tobytes())


class _StructCodec(Codec):
    def __init__(self, cls: type[Any]):
        from ..host_values import declared_fields

        self.cls = cls
        self.fields = [(name, codec_of(annotation)) for name, annotation in declared_fields(cls).items()]
        self.ctype = _structure(f"{cls.__name__}_C", [(name, codec.ctype) for name, codec in self.fields])

    def value(self, item: Any) -> Any:
        if isinstance(item, self.cls):
            return item
        if isinstance(item, Mapping):
            items: Sequence[Any] = [item[name] for name, _ in self.fields]
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            items = item
        else:
            items = [getattr(item, name) for name, _ in self.fields]
        return self.cls(*(codec.value(part) for (_, codec), part in zip(self.fields, items, strict=True)))

    def boundary(self, item: Any) -> Any:
        item = self.value(item)
        return {name: codec.boundary(getattr(item, name)) for name, codec in self.fields}

    def read(self, raw: Any) -> Any:
        return self.cls(*(codec.read(getattr(raw, name)) for name, codec in self.fields))

    def write(self, item: Any) -> Any:
        item = self.value(item)
        return self.ctype(*(codec.write(getattr(item, name)) for name, codec in self.fields))


class _TupleCodec(Codec):
    def __init__(self, items: list[Codec]):
        self.items = items
        self.ctype = _structure("Tuple_C", [(f"item{index}", codec.ctype) for index, codec in enumerate(items)])

    def value(self, item: Any) -> Any:
        return tuple(codec.value(part) for codec, part in zip(self.items, item, strict=True))

    def boundary(self, item: Any) -> Any:
        return tuple(codec.boundary(part) for codec, part in zip(self.items, item, strict=True))

    def read(self, raw: Any) -> Any:
        return tuple(codec.read(getattr(raw, f"item{index}")) for index, codec in enumerate(self.items))

    def write(self, item: Any) -> Any:
        return self.ctype(*(codec.write(part) for codec, part in zip(self.items, item, strict=True)))


# Containers: a list or str field is a VhList record, {data, size, capacity}, and a dict field a VhDict record. Their
# memory VernonRuntime allocates through the allocator of the module's table, as compiled code does, so either may
# free what the other grew, and dicts change only through VernonRuntime's functions, so both share one hash table.


class VhListRecord(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64), ("size", ctypes.c_uint64), ("capacity", ctypes.c_uint64)]


_POINTER, _U64 = ctypes.c_void_p, ctypes.c_uint64
_RUNTIME_SIGNATURES: dict[str, tuple[Any, ...]] = {
    "vernonRuntimeHostListReserve": (ctypes.c_int32, _POINTER, _U64, _U64, _U64, _POINTER),
    "vernonRuntimeHostListRelease": (None, _POINTER, _U64, _U64, _POINTER),
    "vernonRuntimeHostDefaultAllocator": (_POINTER,),
    "vernonRuntimeHostDictFind": (ctypes.c_int64, _POINTER, _POINTER, _POINTER),
    "vernonRuntimeHostDictInsert": (ctypes.c_int32, _POINTER, _POINTER, _POINTER, _POINTER, _POINTER),
    "vernonRuntimeHostDictRemove": (ctypes.c_int32, _POINTER, _POINTER, _POINTER, _POINTER),
    "vernonRuntimeHostDictClear": (None, _POINTER, _POINTER, _POINTER),
    "vernonRuntimeHostDictRelease": (None, _POINTER, _POINTER, _POINTER),
    "vernonRuntimeHostStorageAllocate": (ctypes.c_int32, _POINTER, ctypes.c_uint32, _POINTER, _U64, _U64, _POINTER),
    "vernonRuntimeHostStorageRelease": (None, _POINTER, ctypes.c_uint32, _U64, _U64, _POINTER),
}


@functools.cache
def _container_runtime() -> dict[str, Any]:
    from .. import _native

    symbols = _native._host_runtime_symbols()
    return {
        name[len("vernonRuntimeHost") :]: ctypes.CFUNCTYPE(*signature)(symbols[name])
        for name, signature in _RUNTIME_SIGNATURES.items()
    }


def reserve_record(record: VhListRecord, capacity: int, size: int, alignment: int, allocator: int | None) -> None:
    status = _container_runtime()["ListReserve"](ctypes.addressof(record), capacity, size, alignment, allocator)
    if status != 0:
        raise HostExecutionError(status, "the allocator could not grow a container")


def transfer_allocator(allocator: int | None) -> int:
    """The allocator an extern fills an owned result through: the module's, or VernonRuntime's default as an
    object, never NULL, so a library linking another C runtime allocates from the heap that frees the result."""

    return allocator or _container_runtime()["DefaultAllocator"]()


def release_record(address: int, size: int, alignment: int, allocator: int | None) -> None:
    _container_runtime()["ListRelease"](address, size, alignment, allocator)


class VhDictRecord(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("entries", "size", "used", "capacity", "slots", "slot_count")]


class DictLayout(ctypes.Structure):
    """VernonRuntime's `VernonHostDictLayout`."""

    _fields_ = [
        (name, ctypes.c_uint64)
        for name in ("entry_size", "entry_alignment", "key_offset", "key_size", "value_offset", "key_kind")
    ]


_REMOVED = (1 << 64) - 1


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def dict_layout(key: tuple[int, int], value: tuple[int, int], str_key: bool) -> DictLayout:
    """The entry layout of a dict from its key's and value's (size, alignment), as `vh_dict_layout` gives it."""

    key_offset = _align(8, key[1])
    value_offset = _align(key_offset + key[0], value[1])
    entry_size = _align(value_offset + value[0], max(8, key[1], value[1]))
    return DictLayout(entry_size, max(8, key[1], value[1]), key_offset, key[0], value_offset, int(str_key))


def release_dict(address: int, entry: DictLayout, allocator: int | None) -> None:
    _container_runtime()["DictRelease"](address, ctypes.addressof(entry), allocator)


def clear_dict(address: int, entry: DictLayout, allocator: int | None) -> None:
    _container_runtime()["DictClear"](address, ctypes.addressof(entry), allocator)


def insert_dict_entry(record: VhDictRecord, key: int, entry: DictLayout, allocator: int | None) -> int:
    """Finds or inserts the key at address `key`, returning its entry's address."""

    index = ctypes.c_uint64()
    status = _container_runtime()["DictInsert"](
        ctypes.addressof(record), key, ctypes.addressof(entry), allocator, ctypes.addressof(index)
    )
    if status != 0:
        raise HostExecutionError(status, "the allocator could not grow a dict")
    return record.entries + index.value * entry.entry_size


def _missing(key: Any) -> HostExecutionError:
    return HostExecutionError(HostStatus.KEY_NOT_FOUND, f"key {key!r} is not in the dict")


class HostDict:
    """A dict field of a Host class instance, over the instance's memory; it is never copied. Its order is insertion
    order, and like Python's dict iterators, a step fails once the dict's size changed since the loop began."""

    __slots__ = ("_record", "_codec", "_owner")

    def __init__(self, record: VhDictRecord, codec: _DictCodec, owner: type[Any]):
        self._record = record
        self._codec = codec
        self._owner = owner

    def _call(self, function: str, key: int, *rest: Any) -> Any:
        """A runtime call taking a key: the record, the key, the layout, then `rest`."""

        return _container_runtime()[function](
            ctypes.addressof(self._record), key, ctypes.addressof(self._codec.layout), *rest
        )

    def _find(self, key: Any) -> int:
        pointer, alive = self._codec.key_argument(key)
        index = int(self._call("DictFind", pointer))
        del alive
        return index

    def _entry(self, index: int) -> int:
        return self._record.entries + index * self._codec.layout.entry_size

    def _read_key(self, entry: int) -> Any:
        return self._codec.key.read_at(entry + self._codec.layout.key_offset)

    def _read_value(self, entry: int) -> Any:
        return self._codec.item.read_at(entry + self._codec.layout.value_offset)

    def _entries(self) -> Iterator[int]:
        size, position = self._record.size, 0
        while True:
            if self._record.size != size:
                raise HostExecutionError(HostStatus.CONTAINER_CHANGED, "dict changed size during iteration")
            if position >= self._record.used:
                return
            entry = self._entry(position)
            position += 1
            if ctypes.c_uint64.from_address(entry).value != _REMOVED:
                yield entry

    def __len__(self) -> int:
        return self._record.size

    def __contains__(self, key: Any) -> bool:
        return self._find(key) >= 0

    def __getitem__(self, key: Any) -> Any:
        index = self._find(key)
        if index < 0:
            raise _missing(key)
        return self._read_value(self._entry(index))

    def __setitem__(self, key: Any, item: Any) -> None:
        value = self._codec.item.value(item)
        pointer, alive = self._codec.key_argument(key)
        entry = insert_dict_entry(self._record, pointer, self._codec.layout, _allocator(self._owner))
        del alive
        instances = _instance_codec(self._codec.item)
        if instances is not None:
            # A new entry's value is zeroed, so releasing it is a no-op.
            instances.replace(entry + self._codec.layout.value_offset, value, _allocator(self._owner))
            return
        if isinstance(self._codec.item, _OwnedStrCodec):
            self._codec.item.write_str_at(entry + self._codec.layout.value_offset, value, _allocator(self._owner))
            return
        if _is_owned_value_codec(self._codec.item):
            self._codec.item.write_owned_at(entry + self._codec.layout.value_offset, value, _allocator(self._owner))
            return
        self._codec.item.write_at(entry + self._codec.layout.value_offset, value)

    def __delitem__(self, key: Any) -> None:
        instances = _instance_codec(self._codec.item)
        if (
            instances is not None
            or isinstance(self._codec.item, _OwnedStrCodec)
            or _is_owned_value_codec(self._codec.item)
        ):
            index = self._find(key)
            if index < 0:
                raise _missing(key)
            self._codec.item.release(self._entry(index) + self._codec.layout.value_offset, _allocator(self._owner))
        pointer, alive = self._codec.key_argument(key)
        removed = self._call("DictRemove", pointer, _allocator(self._owner))
        del alive
        if not removed:
            raise _missing(key)

    def __iter__(self) -> Iterator[Any]:
        return self.keys()

    def keys(self) -> Iterator[Any]:
        for entry in self._entries():
            yield self._read_key(entry)

    def values(self) -> Iterator[Any]:
        for entry in self._entries():
            yield self._read_value(entry)

    def items(self) -> Iterator[tuple[Any, Any]]:
        for entry in self._entries():
            yield self._read_key(entry), self._read_value(entry)

    def get(self, key: Any, default: Any) -> Any:
        index = self._find(key)
        return self._read_value(self._entry(index)) if index >= 0 else self._codec.item.value(default)

    def pop(self, key: Any, *default: Any) -> Any:
        index = self._find(key)
        if index < 0:
            if default:
                return self._codec.item.value(default[0])
            raise _missing(key)
        instances = _instance_codec(self._codec.item)
        if instances is not None:
            # The value moves out, so removing the zeroed entry releases nothing.
            value = instances.take(self._entry(index) + self._codec.layout.value_offset)
        else:
            value = self._read_value(self._entry(index))
        del self[key]
        return value

    def clear(self) -> None:
        self._codec.release_values(ctypes.addressof(self._record), _allocator(self._owner))
        clear_dict(ctypes.addressof(self._record), self._codec.layout, _allocator(self._owner))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, (Mapping, HostDict)):
            return NotImplemented
        return dict(self.items()) == dict(other.items())

    def __repr__(self) -> str:
        return repr(dict(self.items()))

    def copy(self) -> dict[Any, Any]:
        return dict(self.items())

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[Any, Any]:
        return {key: deepcopy(item, memo) for key, item in self.items()}


def _out_of_range(index: int, size: int) -> HostExecutionError:
    return HostExecutionError(HostStatus.INDEX_OUT_OF_RANGE, f"list index {index} is out of range for size {size}")


class HostList:
    """A list field of a Host class instance, over the instance's memory; it is never copied. Like Python's list
    iterator, iteration reads the current size at every step, so the loop body may change the list."""

    __slots__ = ("_record", "_codec", "_owner")

    def __init__(self, record: VhListRecord, codec: Codec, owner: type[Any]):
        self._record = record
        self._codec = codec
        self._owner = owner

    def _address(self, index: int) -> int:
        size = self._record.size
        position = index + size if index < 0 else index
        if not 0 <= position < size:
            raise _out_of_range(index, size)
        return self._record.data + position * ctypes.sizeof(self._codec.ctype)

    def _read(self, address: int) -> Any:
        return self._codec.read_at(address)

    def _write(self, address: int, item: Any) -> None:
        self._codec.write_at(address, item)

    def __len__(self) -> int:
        return self._record.size

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            if index.step == 0:
                raise HostExecutionError(HostStatus.INVALID_RANGE_STEP, "slice step cannot be zero")
            start, stop, step = index.indices(self._record.size)
            return [self._read(self._address(i)) for i in range(start, stop, step)]
        return self._read(self._address(int(index)))

    def __setitem__(self, index: int, item: Any) -> None:
        instances = _instance_codec(self._codec)
        if instances is not None:
            instances.replace(self._address(int(index)), item, _allocator(self._owner))
            return
        if isinstance(self._codec, _OwnedStrCodec):
            self._codec.write_str_at(self._address(int(index)), item, _allocator(self._owner))
            return
        if _is_owned_value_codec(self._codec):
            self._codec.write_owned_at(self._address(int(index)), item, _allocator(self._owner))
            return
        self._write(self._address(int(index)), item)

    def __iter__(self) -> Iterator[Any]:
        position = 0
        while position < self._record.size:
            yield self[position]
            position += 1

    def __eq__(self, other: object) -> bool:
        try:
            return len(self) == len(other) and all(a == b for a, b in zip(self, other, strict=False))  # type: ignore[arg-type]
        except TypeError:
            return NotImplemented

    def __repr__(self) -> str:
        return repr(list(self))

    def copy(self) -> list[Any]:
        """A Python list of the elements, which are values: Host code takes `copy.deepcopy` for instances."""

        return list(self)

    def __deepcopy__(self, memo: dict[int, Any]) -> list[Any]:
        return [deepcopy(item, memo) for item in self]

    def append(self, item: Any) -> None:
        codec = self._codec
        value = codec.value(item)
        size = self._record.size
        reserve_record(
            self._record, size + 1, ctypes.sizeof(codec.ctype), ctypes.alignment(codec.ctype), _allocator(self._owner)
        )
        address = self._record.data + size * ctypes.sizeof(codec.ctype)
        instances = _instance_codec(codec)
        if instances is not None:
            instances.move_in(address, value)
        elif isinstance(codec, _OwnedStrCodec):
            ctypes.memset(address, 0, ctypes.sizeof(VhListRecord))
            codec.write_str_at(address, value, _allocator(self._owner))
        elif _is_owned_value_codec(codec):
            ctypes.memset(address, 0, ctypes.sizeof(codec.ctype))
            codec.write_owned_at(address, value, _allocator(self._owner))
        else:
            self._write(address, value)
        self._record.size = size + 1

    def pop(self, index: int = -1) -> Any:
        size = self._record.size
        if size == 0:
            raise HostExecutionError(HostStatus.INDEX_OUT_OF_RANGE, "pop from an empty list")
        idx = int(index)
        if idx < 0:
            idx += size
        if idx < 0 or idx >= size:
            raise HostExecutionError(HostStatus.INDEX_OUT_OF_RANGE, "pop index out of range")
        stride = ctypes.sizeof(self._codec.ctype)
        address = self._record.data + idx * stride
        instances = _instance_codec(self._codec)
        if instances is not None:
            value = instances.take(address)
        elif isinstance(self._codec, _OwnedStrCodec) or _is_owned_value_codec(self._codec):
            value = self._read(address)
            self._codec.release(address, _allocator(self._owner))
        else:
            value = self._read(address)
        if idx < size - 1:
            ctypes.memmove(address, address + stride, (size - 1 - idx) * stride)
        self._record.size = size - 1
        return value

    def clear(self) -> None:
        instances = _instance_codec(self._codec)
        if instances is not None:
            stride = ctypes.sizeof(instances.ctype)
            instances.release_elements(self._record.data, self._record.size, stride, _allocator(self._owner))
        elif isinstance(self._codec, _OwnedStrCodec) or _is_owned_value_codec(self._codec):
            stride = ctypes.sizeof(self._codec.ctype)
            allocator = _allocator(self._owner)
            for index in range(self._record.size):
                self._codec.release(self._record.data + index * stride, allocator)
        self._record.size = 0

    def extend(self, items: Any) -> None:
        for item in list(items):
            self.append(item)


def _allocator(owner: Any) -> int | None:
    if owner is None or isinstance(owner, int):
        return owner
    return class_runtime(owner).allocator.value


class _ListCodec(Codec):
    ctype = VhListRecord

    def __init__(self, element: Codec):
        self.element = element

    def value(self, item: Any) -> Any:
        return [self.element.value(part) for part in item]

    def get(self, state: Any, name: str, owner: Any) -> Any:
        return HostList(getattr(state, name), self.element, type(owner))

    def write_into(self, address: int, item: Any, allocator: int | None) -> None:
        items = self.value(item)
        built = VhListRecord()
        try:
            HostList(built, self.element, allocator).extend(items)
        except BaseException:
            self.release(ctypes.addressof(built), allocator)
            raise
        ctypes.memmove(address, ctypes.addressof(built), ctypes.sizeof(VhListRecord))

    def set(self, state: Any, name: str, item: Any, owner: Any = None) -> None:
        # Built in a record of its own before the field's is released, as compiled code assigns a copy, so a failed
        # allocation leaves the field as it was.
        items = self.value(item)
        allocator = _allocator(type(owner))
        built = VhListRecord()
        try:
            HostList(built, self.element, type(owner)).extend(items)
        except BaseException:
            self.release(ctypes.addressof(built), allocator)
            raise
        address = ctypes.addressof(getattr(state, name))
        self.release(address, allocator)
        ctypes.memmove(address, ctypes.addressof(built), ctypes.sizeof(VhListRecord))

    def release(self, address: int, allocator: int | None) -> None:
        instances = _instance_codec(self.element)
        if instances is not None:
            record = VhListRecord.from_address(address)
            instances.release_elements(record.data, record.size, ctypes.sizeof(instances.ctype), allocator)
        elif isinstance(self.element, _OwnedStrCodec) or _is_owned_value_codec(self.element):
            record = VhListRecord.from_address(address)
            stride = ctypes.sizeof(self.element.ctype)
            for index in range(record.size):
                self.element.release(record.data + index * stride, allocator)
        release_record(address, ctypes.sizeof(self.element.ctype), ctypes.alignment(self.element.ctype), allocator)

    def copy_at(self, target: int, source: int, allocator: int | None) -> None:
        """The compiled `vh.copy`: deep-copies the record at `source` into the zeroed record at `target`. Each
        owning element is counted in the target's size before it is copied into, so a failure leaves what the
        target's release frees."""

        stride = ctypes.sizeof(self.element.ctype)
        copied, record = VhListRecord.from_address(source), VhListRecord.from_address(target)
        size = copied.size
        reserve_record(record, size, stride, ctypes.alignment(self.element.ctype), allocator)
        instances = _instance_codec(self.element)
        owned_element = (
            isinstance(self.element, _OwnedStrCodec)
            or _is_owned_value_codec(self.element)
            or (instances is not None and instances.layout.owned)
        )
        if not owned_element:
            if size:
                ctypes.memmove(record.data, copied.data, size * stride)
            record.size = size
            return
        for index in range(size):
            ctypes.memset(record.data + index * stride, 0, stride)
            record.size = index + 1
            self.element.copy_at(record.data + index * stride, copied.data + index * stride, allocator)  # type: ignore[attr-defined]


class _OwnedStrCodec(Codec):
    """A str field: UTF-8 bytes in a VhList record. A read is a Python str, a copy."""

    ctype = VhListRecord

    def value(self, item: Any) -> Any:
        return str(item)

    def get(self, state: Any, name: str, owner: Any) -> Any:
        return self.read(getattr(state, name))

    def read(self, raw: Any) -> Any:
        return ctypes.string_at(raw.data, raw.size).decode("utf-8") if raw.size else ""

    def write_str_at(self, address: int, item: Any, allocator: int | None) -> None:
        data = str(item).encode("utf-8")
        record = VhListRecord.from_address(address)
        reserve_record(record, len(data), 1, 1, allocator)
        if data:
            ctypes.memmove(record.data, data, len(data))
        record.size = len(data)

    def set(self, state: Any, name: str, item: Any, owner: Any = None) -> None:
        self.write_str_at(ctypes.addressof(getattr(state, name)), item, _allocator(type(owner)))

    def release(self, address: int, allocator: int | None) -> None:
        release_record(address, 1, 1, allocator)

    def copy_at(self, target: int, source: int, allocator: int | None) -> None:
        copied, record = VhListRecord.from_address(source), VhListRecord.from_address(target)
        reserve_record(record, copied.size, 1, 1, allocator)
        if copied.size:
            ctypes.memmove(record.data, copied.data, copied.size)
        record.size = copied.size


class _DictCodec(Codec):
    """A dict field: a VhDict record whose entries hold the key as `key` lays it out, a str key as an owned
    VhList."""

    ctype = VhDictRecord

    def __init__(self, key: Codec, item: Codec):
        self.key = key
        self.item = item
        self.str_key = isinstance(key, _OwnedStrCodec)

    @functools.cached_property
    def layout(self) -> Any:
        # Built at first use, since the values may be instances of the class declaring the dict.
        key, item = self.key, self.item
        return dict_layout(
            (ctypes.sizeof(key.ctype), ctypes.alignment(key.ctype)),
            (ctypes.sizeof(item.ctype), ctypes.alignment(item.ctype)),
            self.str_key,
        )

    def release_values(self, address: int, allocator: int | None) -> None:
        instances = _instance_codec(self.item)
        owned = (
            isinstance(self.item, _OwnedStrCodec)
            or _is_owned_value_codec(self.item)
            or (instances is not None and instances.layout.owned)
        )
        if not owned:
            return
        record = VhDictRecord.from_address(address)
        for index in range(record.used):
            entry = record.entries + index * self.layout.entry_size
            if ctypes.c_uint64.from_address(entry).value != _REMOVED:
                self.item.release(entry + self.layout.value_offset, allocator)

    def key_argument(self, key: Any) -> tuple[int, Any]:
        """The pointer the runtime takes for `key`, and what must stay alive while it is used."""

        if self.str_key:
            data = str(key).encode("utf-8")
            buffer = ctypes.create_string_buffer(data, len(data))
            view = (ctypes.c_uint64 * 2)(ctypes.addressof(buffer) if data else 0, len(data))
            return ctypes.addressof(view), (buffer, view)
        raw = self.key.write(self.key.value(key))
        held = self.key.ctype(raw) if self.key.simple else raw
        return ctypes.addressof(held), held

    def value(self, item: Any) -> Any:
        return {self.key.value(key): self.item.value(part) for key, part in dict(item.items()).items()}

    def get(self, state: Any, name: str, owner: Any) -> Any:
        return HostDict(getattr(state, name), self, type(owner))

    def write_into(self, address: int, item: Any, allocator: int | None) -> None:
        items = self.value(item)
        built = VhDictRecord()
        try:
            placed = HostDict(built, self, allocator)
            for key, part in items.items():
                placed[key] = part
        except BaseException:
            self.release(ctypes.addressof(built), allocator)
            raise
        ctypes.memmove(address, ctypes.addressof(built), ctypes.sizeof(VhDictRecord))

    def set(self, state: Any, name: str, item: Any, owner: Any = None) -> None:
        # Built in a record of its own first, as `_ListCodec.set` is.
        items = self.value(item)
        allocator = _allocator(type(owner))
        built = VhDictRecord()
        try:
            placed = HostDict(built, self, type(owner))
            for key, part in items.items():
                placed[key] = part
        except BaseException:
            self.release(ctypes.addressof(built), allocator)
            raise
        address = ctypes.addressof(getattr(state, name))
        self.release(address, allocator)
        ctypes.memmove(address, ctypes.addressof(built), ctypes.sizeof(VhDictRecord))

    def release(self, address: int, allocator: int | None) -> None:
        self.release_values(address, allocator)
        release_dict(address, self.layout, allocator)

    def copy_at(self, target: int, source: int, allocator: int | None) -> None:
        """Inserts each live entry's key in insertion order, then copies its value into the entry the insert
        zeroed. A str key's VhList record starts with the `{data, size}` view the insert takes."""

        entry_layout = self.layout
        copied, record = VhDictRecord.from_address(source), VhDictRecord.from_address(target)
        instances = _instance_codec(self.item)
        owned = (
            isinstance(self.item, _OwnedStrCodec)
            or _is_owned_value_codec(self.item)
            or (instances is not None and instances.layout.owned)
        )
        size = ctypes.sizeof(self.item.ctype)
        for index in range(copied.used):
            entry = copied.entries + index * entry_layout.entry_size
            if ctypes.c_uint64.from_address(entry).value == _REMOVED:
                continue
            placed = insert_dict_entry(record, entry + entry_layout.key_offset, entry_layout, allocator)
            value, source_value = placed + entry_layout.value_offset, entry + entry_layout.value_offset
            if owned:
                self.item.copy_at(value, source_value, allocator)  # type: ignore[attr-defined]
            else:
                ctypes.memmove(value, source_value, size)


class _TransferCodec(Codec):
    """A list or dict of plain values crossing to an extern: a borrowed `VhSpan` of its items as an argument, and
    a VhList of them, filled by the extern, as an owned result. A dict's items are `{K key; V value;}` entries in
    insertion order. Python bindings receive and return a new Python list or dict."""

    ctype = HostSpan

    def __init__(self, element: Codec, key: Codec | None = None):
        self.element, self.key = element, key
        self.item = element if key is None else _TupleCodec([key, element])

    def value(self, item: Any) -> Any:
        if self.key is None:
            return [self.element.value(part) for part in item]
        return {self.key.value(key): self.element.value(part) for key, part in item.items()}

    def boundary(self, item: Any) -> Any:
        if self.key is None:
            return [self.element.boundary(part) for part in item]
        return {self.key.boundary(key): self.element.boundary(part) for key, part in item.items()}

    def items(self, item: Any) -> Any:
        """A ctypes array of the items, which the span points into while it lives."""

        values = self.value(item)
        parts = values if self.key is None else list(values.items())
        written = [self.item.write(self.item.value(part)) for part in parts]
        return (self.item.ctype * len(written))(*written)

    def received(self, record: VhListRecord) -> Any:
        """What Host code holds for a result the extern filled `record` with; a repeated dict key keeps its last
        value."""

        stride = ctypes.sizeof(self.item.ctype)
        parts = [self.item.read_at(record.data + index * stride) for index in range(record.size)]
        return parts if self.key is None else dict(parts)

    @property
    def item_layout(self) -> tuple[int, int]:
        return ctypes.sizeof(self.item.ctype), ctypes.alignment(self.item.ctype)


def extern_codec_of(annotation: Any) -> Codec:
    """The codec of an extern parameter or result, which, unlike a Host function's, may be a list or dict."""

    annotation = _base(annotation)
    if get_origin(annotation) is list:
        (element,) = get_args(annotation)
        return _TransferCodec(codec_of(element))
    if get_origin(annotation) is dict:
        key, element = get_args(annotation)
        return _TransferCodec(codec_of(element), codec_of(key))
    return codec_of(annotation)


@functools.cache
def _storage_record(rank: int) -> type[ctypes.Structure]:
    return _structure(f"VhStorage{rank}", [("data", ctypes.c_uint64), ("shape", ctypes.c_uint64 * rank)])


# The TensorStorage a storage field last read as, by record address: (data, shape, storage). A read returns it while
# the record still holds that allocation, so Python code holding it sees Host code's writes and its residency state
# carries over between reads.
_STORAGE_VIEWS: dict[int, tuple[int, tuple[int, ...], Any]] = {}


class _StorageCodec(Codec):
    """A TensorStorage field: a `{data, shape[rank]}` record whose dense elements the module's allocator holds. A
    read is a `vd.TensorStorage` over those elements, never a copy."""

    def __init__(self, element: Any, extents: tuple[int | None, ...]):
        self.element = element
        self.extents = extents
        scalar_name = getattr(element, "name", None)
        if isinstance(scalar_name, str) and scalar_name in _SCALARS:
            self.dtype = np.dtype(_SCALARS[scalar_name][0])
            self.element_type = None
            self.element_layout = None
            self.element_size = self.dtype.itemsize
            self.element_alignment = self.dtype.itemsize
        else:
            from .._runtime.tensor import _storage_array_dtype
            from ..host_values import host_abi_layout

            abi = host_abi_layout(element)
            self.dtype = _storage_array_dtype(abi)
            self.element_type = element
            self.element_layout = abi
            self.element_size = abi.size
            self.element_alignment = abi.alignment
        self.ctype = _storage_record(len(extents))

    @property
    def static(self) -> bool:
        return all(extent is not None for extent in self.extents)

    def get(self, state: Any, name: str, owner: Any) -> Any:
        from .._runtime.tensor import TensorStorage

        record = getattr(state, name)
        address = ctypes.addressof(record)
        shape = tuple(int(extent) for extent in record.shape)
        cached = _STORAGE_VIEWS.get(address)
        if cached is not None and cached[:2] == (record.data, shape):
            return cached[2]
        count = int(np.prod(shape))
        if count:
            buffer = (ctypes.c_char * (count * self.element_size)).from_address(record.data)
            array = np.frombuffer(buffer, dtype=self.dtype).reshape(shape)
        else:
            array = np.zeros(shape, dtype=self.dtype)
        storage = TensorStorage(array, element_type=self.element_type, element_layout=self.element_layout)
        _STORAGE_VIEWS[address] = (record.data, shape, storage)
        return storage

    def set(self, state: Any, name: str, item: Any, owner: Any = None) -> None:
        from .._runtime.tensor import TensorStorage

        if not isinstance(item, TensorStorage) or len(item.shape) != len(self.extents):
            raise TypeError(f"'{name}' holds a {self.dtype} TensorStorage of rank {len(self.extents)}")
        if self.element_layout is None:
            if item.dtype != self.dtype:
                raise TypeError(f"'{name}' holds a {self.dtype} TensorStorage of rank {len(self.extents)}")
        elif item._array.dtype != self.dtype:
            raise TypeError(f"'{name}' holds a {self.element} TensorStorage of rank {len(self.extents)}")
        if any(extent is not None and extent != size for extent, size in zip(self.extents, item.shape, strict=True)):
            raise ValueError(f"'{name}' has extents {self.extents}; a storage of shape {item.shape} does not fit")
        raw = item._array if self.element_layout is not None else item.to_numpy()
        self.store(ctypes.addressof(getattr(state, name)), raw, _allocator(type(owner)))

    def store(self, address: int, elements: np.ndarray, allocator: int | None) -> None:
        elements = np.ascontiguousarray(elements, dtype=self.dtype)
        replace_storage(
            address,
            elements.shape,
            self.element_size,
            elements.ctypes.data,
            allocator,
            self.element_alignment,
        )

    def allocate_zeros(self, address: int, allocator: int | None) -> None:
        self.store(address, np.zeros(tuple(self.extents), dtype=self.dtype), allocator)  # type: ignore[arg-type]

    def release(self, address: int, allocator: int | None) -> None:
        release_storage(address, len(self.extents), self.element_size, allocator, self.element_alignment)

    def copy_at(self, target: int, source: int, allocator: int | None) -> None:
        record = self.ctype.from_address(source)
        shape = tuple(int(extent) for extent in record.shape)
        replace_storage(target, shape, self.element_size, record.data, allocator, self.element_alignment)


def replace_storage(
    address: int,
    shape: Sequence[int],
    element_size: int,
    source: int | None,
    allocator: int | None,
    element_alignment: int | None = None,
) -> None:
    """Replaces the storage record at `address` with one of `shape` holding the elements at `source`, as compiled
    code does: the new allocation is made first, so a failed one leaves the record as it was."""

    align = element_size if element_alignment is None else element_alignment
    rank = len(shape)
    created = _storage_record(rank)()
    extents = (ctypes.c_int64 * rank)(*shape)
    status = _container_runtime()["StorageAllocate"](
        ctypes.addressof(created), rank, ctypes.addressof(extents), element_size, align, allocator
    )
    if status != 0:
        raise HostExecutionError(status, f"a TensorStorage of shape {tuple(shape)} cannot be allocated")
    count = int(np.prod(shape))
    if count and source:
        ctypes.memmove(created.data, source, count * element_size)
    release_storage(address, rank, element_size, allocator, align)
    ctypes.memmove(address, ctypes.addressof(created), ctypes.sizeof(created))


def release_storage(
    address: int,
    rank: int,
    element_size: int,
    allocator: int | None,
    element_alignment: int | None = None,
) -> None:
    """Frees the storage record at `address`. A `vd.TensorStorage` Python mode read it as first copies the
    elements, so Python code holding it keeps them."""

    align = element_size if element_alignment is None else element_alignment
    cached = _STORAGE_VIEWS.pop(address, None)
    if cached is not None:
        cached[2]._detach_host_array()
    _container_runtime()["StorageRelease"](address, rank, element_size, align, allocator)


class _HandleOptionalCodec(Codec):
    """`Optional[Handle]`: zero-cost niche over `uint64_t` where `0` is `None`."""

    ctype = ctypes.c_uint64
    simple = True

    def __init__(self, inner: _HandleCodec):
        self.inner = inner

    def value(self, item: Any) -> Any:
        return None if item is None else self.inner.value(item)

    def read(self, raw: Any) -> Any:
        bits = int(raw)
        return None if bits == 0 else self.inner.read(bits)

    def write(self, item: Any) -> Any:
        return 0 if item is None else self.inner.write(self.inner.value(item))


def _is_owned_value_codec(codec: Codec) -> bool:
    return isinstance(codec, (_OptionalCodec, _VariantCodec)) and codec.owns


class _VariantCodec(Codec):
    """A named tagged union (`A | B`): `{ int32_t tag; union { ... } payload; }`."""

    def __init__(self, member_annotations: tuple[Any, ...]):
        self.member_annotations = member_annotations
        self.arms: list[tuple[Any, Codec, bool]] = []
        union_fields: list[tuple[str, Any]] = []
        owns = False
        for tag, member_ann in enumerate(member_annotations):
            mbase = _base(member_ann)
            mc: Codec = _OwnedStrCodec() if mbase is str else codec_of(mbase)
            is_empty = isinstance(mc, _StructCodec) and not mc.fields
            if not is_empty:
                union_fields.append((f"arm_{tag}", mc.ctype))
            if isinstance(mc, (_OwnedStrCodec, _PlaceCodec)) or _is_owned_value_codec(mc):
                owns = True
            self.arms.append((mbase, mc, is_empty))
        self.owns = owns
        if not union_fields:
            self.ctype = _structure("VhUnion", [("tag", ctypes.c_int32)])
            self.payload_offset = 0
        else:
            payload_union = type("VhUnionPayload", (ctypes.Union,), {"_fields_": union_fields})
            self.ctype = _structure(
                "VhUnion",
                [("tag", ctypes.c_int32), ("payload", payload_union)],
            )
            self.payload_offset = self.ctype.payload.offset

    def _match_arm(self, item: Any) -> tuple[int, Codec, bool]:
        for tag, (member_ann, mc, is_empty) in enumerate(self.arms):
            if _matches_union_member(member_ann, item):
                return tag, mc, is_empty
        for tag, (_, mc, is_empty) in enumerate(self.arms):
            if isinstance(mc, _PlaceCodec):
                continue
            try:
                mc.value(item)
                return tag, mc, is_empty
            except (TypeError, ValueError, OverflowError):
                continue
        raise TypeError(f"value of type {type(item).__name__} does not match any union member")

    def value(self, item: Any) -> Any:
        tag, mc, _ = self._match_arm(item)
        return item if isinstance(mc, _PlaceCodec) else mc.value(item)

    def read(self, raw: Any) -> Any:
        return self.read_at(ctypes.addressof(raw))

    def read_at(self, address: int) -> Any:
        tag = int(ctypes.c_int32.from_address(address).value)
        if not (0 <= tag < len(self.arms)):
            raise ValueError(f"invalid union tag {tag}")
        _, mc, is_empty = self.arms[tag]
        if is_empty:
            assert isinstance(mc, _StructCodec)
            return mc.cls()
        paddr = address + self.payload_offset
        if isinstance(mc, (_PlaceCodec, _OwnedStrCodec)) or _is_owned_value_codec(mc):
            return mc.read_at(paddr)
        return mc.read(mc.ctype.from_address(paddr))

    def write(self, item: Any) -> Any:
        tag, mc, is_empty = self._match_arm(item)
        raw = self.ctype()
        raw.tag = tag
        if not is_empty:
            written = mc.write(mc.value(item))
            setattr(raw.payload, f"arm_{tag}", written)
        return raw

    def write_owned_at(self, address: int, item: Any, allocator: int | None) -> None:
        if not self.owns:
            raw = self.write(item)
            ctypes.memmove(address, ctypes.addressof(raw), ctypes.sizeof(self.ctype))
            return
        tag, mc, is_empty = self._match_arm(item)
        if isinstance(mc, _PlaceCodec):
            mc.require_owner(item)
        self.release(address, allocator)
        ctypes.c_int32.from_address(address).value = tag
        if is_empty:
            return
        paddr = address + self.payload_offset
        if isinstance(mc, _PlaceCodec):
            mc.move_in(paddr, item)
        elif isinstance(mc, _OwnedStrCodec):
            mc.write_str_at(paddr, item, allocator)
        elif _is_owned_value_codec(mc):
            mc.write_owned_at(paddr, item, allocator)
        else:
            written = mc.write(mc.value(item))
            held = mc.ctype(written) if mc.simple else written
            ctypes.memmove(paddr, ctypes.addressof(held), ctypes.sizeof(mc.ctype))

    def get(self, state: Any, name: str, owner: Any) -> Any:
        return self.read_at(ctypes.addressof(getattr(state, name)))

    def set(self, state: Any, name: str, item: Any, owner: Any = None) -> None:
        if self.owns:
            self.write_owned_at(ctypes.addressof(getattr(state, name)), item, _allocator(type(owner)))
        else:
            setattr(state, name, self.write(item))

    def release(self, address: int, allocator: int | None) -> None:
        if self.owns:
            tag = int(ctypes.c_int32.from_address(address).value)
            if 0 <= tag < len(self.arms):
                _, mc, is_empty = self.arms[tag]
                if not is_empty and (isinstance(mc, (_OwnedStrCodec, _PlaceCodec)) or _is_owned_value_codec(mc)):
                    mc.release(address + self.payload_offset, allocator)
        ctypes.memset(address, 0, ctypes.sizeof(self.ctype))

    def copy_at(self, target: int, source: int, allocator: int | None) -> None:
        ctypes.memmove(target, source, ctypes.sizeof(self.ctype))
        if not self.owns:
            return
        tag = int(ctypes.c_int32.from_address(source).value)
        if 0 <= tag < len(self.arms):
            _, mc, is_empty = self.arms[tag]
            if not is_empty and (isinstance(mc, (_OwnedStrCodec, _PlaceCodec)) or _is_owned_value_codec(mc)):
                p_target = target + self.payload_offset
                p_source = source + self.payload_offset
                ctypes.memset(p_target, 0, ctypes.sizeof(mc.ctype))
                mc.copy_at(p_target, p_source, allocator)  # type: ignore[attr-defined]


class _OptionalCodec(Codec):
    """`Optional[T]` for value types, `str`, and unions: `{ uint8_t has_value; T value; }`."""

    def __init__(self, inner: Codec):
        self.inner = inner
        self.owns = isinstance(inner, _OwnedStrCodec) or _is_owned_value_codec(inner)
        self.ctype = _structure(
            f"VhOpt_{inner.ctype.__name__}",
            [("has_value", ctypes.c_uint8), ("value", inner.ctype)],
        )
        self.value_offset = self.ctype.value.offset

    def value(self, item: Any) -> Any:
        return None if item is None else self.inner.value(item)

    def read(self, raw: Any) -> Any:
        return self.read_at(ctypes.addressof(raw))

    def read_at(self, address: int) -> Any:
        if ctypes.c_uint8.from_address(address).value == 0:
            return None
        if isinstance(self.inner, (_OwnedStrCodec, _PlaceCodec)) or _is_owned_value_codec(self.inner):
            return self.inner.read_at(address + self.value_offset)
        return self.inner.read(self.inner.ctype.from_address(address + self.value_offset))

    def write(self, item: Any) -> Any:
        if item is None:
            return self.ctype()
        return self.ctype(1, self.inner.write(self.inner.value(item)))

    def write_owned_at(self, address: int, item: Any, allocator: int | None) -> None:
        if not self.owns:
            raw = self.write(item)
            ctypes.memmove(address, ctypes.addressof(raw), ctypes.sizeof(self.ctype))
            return
        if item is None:
            self.release(address, allocator)
            return
        if isinstance(self.inner, _OwnedStrCodec):
            self.inner.write_str_at(address + self.value_offset, item, allocator)
        else:
            assert isinstance(self.inner, _VariantCodec)
            self.inner.write_owned_at(address + self.value_offset, item, allocator)
        ctypes.c_uint8.from_address(address).value = 1

    write_opt_at = write_owned_at

    def get(self, state: Any, name: str, owner: Any) -> Any:
        return self.read_at(ctypes.addressof(getattr(state, name)))

    def set(self, state: Any, name: str, item: Any, owner: Any = None) -> None:
        if self.owns:
            self.write_owned_at(ctypes.addressof(getattr(state, name)), item, _allocator(type(owner)))
        else:
            setattr(state, name, self.write(item))

    def release(self, address: int, allocator: int | None) -> None:
        if self.owns:
            if ctypes.c_uint8.from_address(address).value != 0:
                self.inner.release(address + self.value_offset, allocator)
        ctypes.c_uint8.from_address(address).value = 0

    def copy_at(self, target: int, source: int, allocator: int | None) -> None:
        if not self.owns:
            ctypes.memmove(target, source, ctypes.sizeof(self.ctype))
            return
        has = ctypes.c_uint8.from_address(source).value
        ctypes.c_uint8.from_address(target).value = has
        if has != 0:
            self.inner.copy_at(target + self.value_offset, source + self.value_offset, allocator)  # type: ignore[attr-defined]


def _optional_inner(annotation: Any) -> Any | None:
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = get_args(annotation)
        if type(None) in args:
            non_none = tuple(a for a in args if a is not type(None))
            if len(non_none) == 1:
                return non_none[0]
            if len(non_none) >= 2:
                return TypeExpr("Union", non_none)
    if isinstance(annotation, TypeExpr) and annotation.name == "Union":
        if any(a is type(None) or a is None for a in annotation.arguments):
            non_none = tuple(a for a in annotation.arguments if a is not type(None) and a is not None)
            if len(non_none) == 1:
                return non_none[0]
            if len(non_none) >= 2:
                return TypeExpr("Union", non_none)
    return None


def _optional_codec(inner_annotation: Any) -> Codec:
    inner_base = _base(inner_annotation)
    inner = _OwnedStrCodec() if inner_base is str else codec_of(inner_base)
    if isinstance(inner, _HandleCodec):
        return _HandleOptionalCodec(inner)
    return _OptionalCodec(inner)


def _storage_codec(annotation: Any) -> _StorageCodec | None:
    if not isinstance(annotation, TypeExpr) or annotation.name != "TensorStorage" or len(annotation.arguments) != 2:
        return None
    element, extents = annotation.arguments
    if not isinstance(extents, tuple):
        return None
    return _StorageCodec(element, tuple(extent if isinstance(extent, int) else None for extent in extents))


def field_codec_of(annotation: Any) -> Codec:
    """The codec of a Host class field, which, unlike a parameter or local, may own a list, str, dict or
    TensorStorage."""

    annotation = _base(annotation)
    storage = _storage_codec(annotation)
    if storage is not None:
        return storage
    if annotation is str:
        return _OwnedStrCodec()
    if (opt_inner := _optional_inner(annotation)) is not None:
        return _optional_codec(opt_inner)
    if get_origin(annotation) is list:
        (element,) = get_args(annotation)
        return _ListCodec(_OwnedStrCodec() if _base(element) is str else codec_of(element))
    if get_origin(annotation) is dict:
        key, item = get_args(annotation)
        return _DictCodec(
            _OwnedStrCodec() if _base(key) is str else codec_of(key),
            _OwnedStrCodec() if _base(item) is str else codec_of(item),
        )
    return codec_of(annotation)


class _PlaceCodec(Codec):
    """A Host class: never copied. A field or element of this type reads as a view of the memory holding it, and
    an instance stored into one moves there, leaving the Python object it came from empty, as compiled code leaves
    a moved local zeroed. The layout is built at first use, so a class may hold a list or dict of itself."""

    def __init__(self, cls: type[Any]):
        self.cls = cls

    @functools.cached_property
    def layout(self) -> ClassLayout:
        return class_layout(self.cls)

    @property
    def ctype(self) -> Any:  # type: ignore[override]
        return self.layout.ctype

    def value(self, item: Any) -> Any:
        if isinstance(item, self.cls):
            return item
        return self.at(int(getattr(item, "address", item)))

    def at(self, address: int) -> Any:
        return self.layout.view(self.ctype.from_address(address))

    def read_at(self, address: int) -> Any:
        return self.at(address)

    def get(self, state: Any, name: str, owner: Any) -> Any:
        return self.layout.view(getattr(state, name))

    def set(self, state: Any, name: str, item: Any, owner: Any = None) -> None:
        self.replace(ctypes.addressof(getattr(state, name)), item, _allocator(type(owner)))

    def release(self, address: int, allocator: int | None) -> None:
        self.layout.release(address, allocator)

    def copy_at(self, target: int, source: int, allocator: int | None) -> None:
        self.layout.copy_at(target, source, allocator)

    def require_owner(self, item: Any) -> None:
        if not isinstance(item, self.cls) or not item.__dict__.get("_vh_owned", False):
            raise TypeError(
                f"a {self.cls.__name__} place takes a new {self.cls.__name__} instance, which moves in; "
                f"got {type(item).__name__}{' viewing another place' if isinstance(item, self.cls) else ''}"
            )

    def move_in(self, address: int, item: Any) -> None:
        """Moves `item`'s state to `address`, which holds no instance, and zeroes the state it leaves."""

        self.require_owner(item)
        source = address_of(item)
        if source == address:
            return
        size = ctypes.sizeof(self.ctype)
        ctypes.memmove(address, source, size)
        ctypes.memset(source, 0, size)

    def replace(self, address: int, item: Any, allocator: int | None) -> None:
        self.require_owner(item)
        self.release(address, allocator)
        self.move_in(address, item)

    def take(self, address: int) -> Any:
        """An instance owning the state at `address`, which is moved out and left zeroed."""

        built = self.layout
        instance = self.cls.__new__(self.cls)
        instance._vh_owned = True
        instance._vh_state = state = built.ctype()
        size = ctypes.sizeof(state)
        ctypes.memmove(ctypes.addressof(state), address, size)
        ctypes.memset(address, 0, size)
        if built.owned:
            weakref.finalize(instance, _finalize, state, built, class_runtime(self.cls))
        return instance

    def release_elements(self, data: int, count: int, stride: int, allocator: int | None) -> None:
        if self.layout.owned:
            for index in range(count):
                self.release(data + index * stride, allocator)


def _instance_codec(codec: Codec) -> _PlaceCodec | None:
    return codec if isinstance(codec, _PlaceCodec) else None


_CODECS: dict[Any, Codec] = {}


def _base(annotation: Any) -> Any:
    return get_args(annotation)[0] if get_origin(annotation) is Annotated else annotation


def codec_of(annotation: Any) -> Codec:
    """The codec of a Host type annotation as Python evaluates it."""

    annotation = _base(annotation)
    codec = _CODECS.get(annotation)
    if codec is None:
        codec = _CODECS[annotation] = _make_codec(annotation)
    return codec


def _make_codec(annotation: Any) -> Codec:
    if (opt_inner := _optional_inner(annotation)) is not None:
        return _optional_codec(opt_inner)
    if (union_members := flatten_runtime_union(annotation)) is not None:
        return _VariantCodec(union_members)
    if annotation is str:
        return _StrCodec()
    if annotation in _ALIASES:
        return _ScalarCodec(_ALIASES[annotation])
    if isinstance(annotation, _Scalar):
        return _ScalarCodec(annotation.name)
    if isinstance(annotation, TypeExpr):
        arguments = annotation.arguments
        if annotation.name == "Tuple":
            return _TupleCodec([codec_of(item) for item in arguments])
        if annotation.name in {"Vector", "Matrix"} and isinstance(arguments[0], _Scalar):
            return _TensorCodec(
                _TENSORS[annotation.name], arguments[0].name, tuple(int(item) for item in arguments[1:])
            )
        if annotation.name == "Tensor" and len(arguments) >= 2 and isinstance(arguments[0], _Scalar):
            # Extents are written either flat, Tensor[f32, 2, 3], or as one tuple, Tensor[f32, (2, 3)].
            shape = arguments[1] if len(arguments) == 2 and isinstance(arguments[1], tuple) else arguments[1:]
            return _TensorCodec(Tensor, arguments[0].name, tuple(int(item) for item in shape))
    if isinstance(annotation, type):
        kind = dsl_kind(annotation)
        if kind == "handle":
            return _HandleCodec(annotation)
        if kind == "enum":
            return _EnumCodec(annotation)
        if is_struct_class(annotation):
            return _StructCodec(annotation)
        if kind == "host":
            return _PlaceCodec(annotation)
    raise TypeError(f"{annotation!r} is not a Host type")


# Host classes.


class _Field:
    """A Host class field. Accessors are installed when the class's layout is first built, which happens before any
    instance exists."""

    __slots__ = ("name", "codec")

    def __init__(self, name: str):
        self.name = name
        self.codec: Codec | None = None

    def __get__(self, instance: Any, owner: type[Any]) -> Any:
        if instance is None:
            return self
        return self.codec.get(instance._vh_state, self.name, instance)  # type: ignore[union-attr]

    def __set__(self, instance: Any, item: Any) -> None:
        self.codec.set(instance._vh_state, self.name, item, instance)  # type: ignore[union-attr]


class ClassLayout:
    """The C layout of a Host class and how its instances initialize."""

    def __init__(self, cls: type[Any]):
        self.cls = cls
        hints = get_type_hints(cls, include_extras=True)
        names = list(cls.__dict__.get("__annotations__", {}))
        self.fields = [(name, field_codec_of(hints[name])) for name in names]
        self.ctype = _structure(f"{cls.__name__}State", [(name, codec.ctype) for name, codec in self.fields])
        # (offset, codec) of each field owning memory, directly or through a class field.
        self.owned = [
            (getattr(self.ctype, name).offset, codec)
            for name, codec in self.fields
            if isinstance(codec, (_ListCodec, _OwnedStrCodec, _DictCodec, _StorageCodec))
            or _is_owned_value_codec(codec)
            or (isinstance(codec, _PlaceCodec) and codec.layout.owned)
        ]
        defaults = cls.__dict__.get("__vernon_defaults__", {})
        # Field order is initialization order, as the compiled initializer writes it: zeroed memory, then each field's
        # default or, for a class field, that class's own initialization, and for a storage of static extents with
        # no default, zeroed elements.
        self.steps: list[tuple[str, Codec, Any]] = [
            (name, codec, defaults[name] if isinstance(codec, _StorageCodec) else codec.value(defaults[name]))
            if name in defaults
            else (name, codec, None)
            for name, codec in self.fields
            if name in defaults or isinstance(codec, _PlaceCodec) or (isinstance(codec, _StorageCodec) and codec.static)
        ]
        for name, codec in self.fields:
            cls.__dict__[name].codec = codec

    def view(self, state: Any) -> Any:
        instance = self.cls.__new__(self.cls)
        instance._vh_state = state
        return instance

    def initialize(self, instance: Any) -> None:
        state = instance._vh_state
        ctypes.memset(ctypes.addressof(state), 0, ctypes.sizeof(state))
        for name, codec, default in self.steps:
            if isinstance(codec, _PlaceCodec):
                codec.layout.initialize(getattr(instance, name))
            elif isinstance(codec, _StorageCodec) and default is None:
                codec.allocate_zeros(ctypes.addressof(getattr(state, name)), _allocator(self.cls))
            else:
                setattr(instance, name, default)

    def release(self, address: int, allocator: int | None) -> None:
        """The compiled fini: frees what the instance at `address` owns and zeroes those records."""

        for offset, codec in self.owned:
            codec.release(address + offset, allocator)

    def copy_at(self, target: int, source: int, allocator: int | None) -> None:
        """The compiled `vh.copy` of a class: its bytes, then each field owning memory copied into, after every
        such field is emptied, since until then it holds the source's memory."""

        ctypes.memmove(target, source, ctypes.sizeof(self.ctype))
        for offset, codec in self.owned:
            ctypes.memset(target + offset, 0, ctypes.sizeof(codec.ctype))
        for offset, codec in self.owned:
            codec.copy_at(target + offset, source + offset, allocator)  # type: ignore[attr-defined]


def _finalize(state: Any, built: ClassLayout, runtime: HostRuntime) -> None:
    built.release(ctypes.addressof(state), runtime.allocator.value)


_BUILDING: set[type[Any]] = set()


def class_layout(cls: type[Any]) -> ClassLayout:
    built = cls.__dict__.get("__vernon_layout__")
    if built is None:
        if cls in _BUILDING:
            raise TypeError(f"Host class '{cls.__name__}' contains itself")
        _BUILDING.add(cls)
        try:
            built = ClassLayout(cls)
        finally:
            _BUILDING.discard(cls)
        cls.__vernon_layout__ = built
    return built


def address_of(instance: Any) -> int:
    """The address of a Host class instance's state, which C callers and the reflection table's methods take."""

    return ctypes.addressof(instance._vh_state)


def _initialize_new(self: Any, **fields: Any) -> None:
    """`Cls(field=value, ...)`: the defaults, then each named field assigned in order, as compiled code does."""

    built = class_layout(type(self))
    unknown = [name for name in fields if name not in dict(built.fields)]
    if unknown:
        raise TypeError(f"{type(self).__name__} has no field '{unknown[0]}'")
    # An instance Python creates owns its state, which may move into a place; a view only reads a place.
    self._vh_owned = True
    self._vh_state = built.ctype()
    if built.owned:
        # An instance Python creates owns its containers; one C creates is freed by C through the table's fini.
        # The finalizer holds the state, not the instance, so views of the state outliving the instance read
        # zeroed, empty records.
        weakref.finalize(self, _finalize, self._vh_state, built, class_runtime(type(self)))
    built.initialize(self)
    for name, item in fields.items():
        setattr(self, name, item)


def _deepcopy(self: Any, memo: dict[int, Any]) -> Any:
    """`copy.deepcopy` of an instance or a view: a new instance owning a copy of everything the state holds."""

    cls = type(self)
    built = class_layout(cls)
    instance = cls.__new__(cls)
    instance._vh_owned = True
    instance._vh_state = state = built.ctype()
    if built.owned:
        weakref.finalize(instance, _finalize, state, built, class_runtime(cls))
    built.copy_at(ctypes.addressof(state), address_of(self), _allocator(cls))
    return instance


def _repr(self: Any) -> str:
    names = [name for name, _ in class_layout(type(self)).fields]
    return f"{type(self).__name__}(" + ", ".join(f"{name}={getattr(self, name)!r}" for name in names) + ")"


def _method(cls: type[Any], function: Callable[..., Any]) -> Callable[..., Any]:
    entry: list[Entry] = []
    signature = inspect.signature(function)

    @functools.wraps(function)
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _ACTIVE.get() is not None:
            return function(self, *args, **kwargs)
        if kwargs or len(args) + 1 != len(signature.parameters):
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            call_args = bound.args
        else:
            call_args = (self, *args)
        if not entry:
            entry.append(Entry.of(function, cls))
        return class_runtime(cls).invoke(entry[0], call_args)

    method.__vernon_function__ = function  # type: ignore[attr-defined]
    return method


def make_host_class(cls: type[Any]) -> type[Any]:
    """Turns a `@host` class into one whose instances hold their fields in C memory. Field defaults are evaluated
    once, when the class body runs, and copied into each new instance."""

    from .function import HostFunction

    if "__init__" in cls.__dict__:
        raise TypeError(f"Host class '{cls.__name__}' defines no '__init__'; fields initialize from defaults")
    names = list(cls.__dict__.get("__annotations__", {}))
    defaults: dict[str, Any] = {}
    for name in names:
        if name in cls.__dict__:
            defaults[name] = cls.__dict__[name]
        setattr(cls, name, _Field(name))
    for name, member in list(cls.__dict__.items()):
        function = member.function if isinstance(member, HostFunction) else member
        if inspect.isfunction(function) and name not in names:
            setattr(cls, name, _method(cls, function))
    cls.__match_args__ = tuple(names)  # type: ignore[attr-defined]
    cls.__vernon_defaults__ = defaults
    cls.__init__ = _initialize_new  # type: ignore[misc]
    cls.__repr__ = _repr  # type: ignore[method-assign]
    cls.__deepcopy__ = _deepcopy  # type: ignore[attr-defined]
    return cls


def class_runtime(cls: type[Any]) -> HostRuntime:
    """The runtime a class's methods run with when called from Python: its HostModule's, or, for a class imported
    as an ordinary module, a HostModule attached to that module with the default registry. That one binds each
    extern at its first call, so methods calling no extern run without bindings for the module's other externs."""

    runtime = cls.__dict__.get("__vernon_runtime__")
    if runtime is None:
        from .module import HostModule

        HostModule.attach(sys.modules[cls.__module__], eager=False)
        runtime = cls.__dict__["__vernon_runtime__"]
    return runtime


def check_layout(cls: type[Any], program: HostProgram) -> None:
    """Fails when ctypes lays a class out differently from the compiler, which would make C callers and packaged
    builds read other bytes than development writes."""

    built = class_layout(cls)
    expected = layout(ConcreteType("struct", cls.__name__), program.type_lookup())
    offsets = tuple(getattr(built.ctype, name).offset for name, _ in built.fields)
    if ctypes.sizeof(built.ctype) != expected.size or offsets != expected.offsets:
        raise RuntimeError(
            f"Host class '{cls.__name__}' has ctypes layout size {ctypes.sizeof(built.ctype)} offsets {offsets}, "
            f"but the compiler's is size {expected.size} offsets {expected.offsets}"
        )


# Calls.


def entry_codec_of(annotation: Any) -> Codec:
    """The codec of a `@host` function/method parameter or result (supports `list` and `dict`)."""
    annotation = _base(annotation)
    if get_origin(annotation) is list:
        (element,) = get_args(annotation)
        return _ListCodec(_OwnedStrCodec() if _base(element) is str else codec_of(element))
    if get_origin(annotation) is dict:
        key, item = get_args(annotation)
        return _DictCodec(
            _OwnedStrCodec() if _base(key) is str else codec_of(key),
            _OwnedStrCodec() if _base(item) is str else codec_of(item),
        )
    return codec_of(annotation)


@dataclass(frozen=True)
class Entry:
    """A Python function Host code runs, with the codecs of its parameters and result."""

    function: Callable[..., Any]
    parameters: tuple[Codec, ...]
    result: Codec | None

    @classmethod
    def of(cls, function: Callable[..., Any], owner: type[Any] | None = None) -> Entry:
        hints = get_type_hints(function, include_extras=True)
        names = list(inspect.signature(function).parameters)
        parameters = tuple(
            _PlaceCodec(owner) if owner is not None and index == 0 else entry_codec_of(hints[name])
            for index, name in enumerate(names)
        )
        returned = hints.get("return", type(None))
        return cls(function, parameters, None if returned is type(None) else entry_codec_of(returned))


@dataclass(frozen=True)
class _ExternShape:
    """An extern declaration's annotations. A generic extern's type parameter is where Host code passes the Struct
    class, and its TypeVar stands for that class in the other annotations. Without one, the first parameter
    annotated with a TypeVar binds it to the class of the value passed there (`passed` is false)."""

    type_index: int | None
    variable: Any
    parameters: tuple[Any, ...]
    result: Any
    passed: bool = True

    @classmethod
    def of(cls, declaration: ExternFunction) -> _ExternShape:
        hints = get_type_hints(declaration.function, include_extras=True)
        names = list(inspect.signature(declaration.function).parameters)
        if declaration.receiver is not None and names:
            hints.setdefault(names[0], declaration.receiver)
        type_index, variable, parameters = None, None, []
        for index, name in enumerate(names):
            annotation = hints[name]
            if get_origin(annotation) is type:
                type_index, variable = index, get_args(annotation)[0]
            else:
                parameters.append(annotation)
        returned = hints.get("return", type(None))
        result = None if returned is type(None) else returned
        if type_index is None:
            for index, annotation in enumerate(parameters):
                if isinstance(annotation, TypeVar):
                    return cls(index, annotation, tuple(parameters), result, passed=False)
        return cls(type_index, variable, tuple(parameters), result)

    def codecs(self, bound: type[Any] | None) -> tuple[tuple[Codec, ...], Codec | None]:
        def resolve(annotation: Any) -> Any:
            return bound if isinstance(annotation, TypeVar) and annotation is self.variable else annotation

        parameters = tuple(extern_codec_of(resolve(annotation)) for annotation in self.parameters)
        return parameters, None if self.result is None else extern_codec_of(resolve(self.result))


def _taken(parameters: Sequence[Codec], values: Sequence[Any]) -> list[tuple[int, int]]:
    """The (address, size) of each instance an extern call takes, checked to be one its caller owns."""

    taken = []
    for codec, item in zip(parameters, values, strict=True):
        if isinstance(codec, _PlaceCodec):
            codec.require_owner(item)
            taken.append((address_of(item), ctypes.sizeof(codec.ctype)))
    return taken


def _forget(taken: list[tuple[int, int]]) -> None:
    """Zeroes the instances a callee took, whatever its status, as compiled code leaves a moved local."""

    for address, size in taken:
        ctypes.memset(address, 0, size)


def _ctype_argument(codec: Codec) -> Any:
    return codec.ctype if codec.simple or isinstance(codec, (_StrCodec, _TransferCodec)) else ctypes.c_void_p


class HostRuntime:
    """Runs the Host code of `programs` in this process: the registry its extern calls dispatch to, and the
    reflection table through which C callers reach it. `entries` maps a function symbol to the Python function that
    runs it. With `eager`, every extern the programs can call binds before any code runs, so a missing symbol fails
    before any effect happens; otherwise each binds at its first call."""

    def __init__(
        self,
        programs: list[HostProgram],
        registry: ExternRegistry,
        entries: Callable[[str], Entry],
        prefix: str = "vernon_host_",
        *,
        eager: bool = True,
        module_name: str | None = None,
    ):
        self.programs = programs
        self.eager = eager
        self.registry = registry
        self.prefix = prefix
        self.module_name = module_name
        self.errors: list[BaseException] = []
        self._entries = entries
        self._shapes: dict[int, _ExternShape] = {}
        self._externs: dict[tuple[int, Any], Callable[..., Any]] = {}
        self._table: BuiltTable | None = None
        self._trampolines: dict[str, Any] = {}
        self._finis: dict[ConcreteType, Any] = {}
        # The allocator slot of the module's table, which `vh_set_allocator` writes; null is VernonRuntime's default.
        self.allocator = ctypes.c_void_p()
        self._revision = -1
        self._bind()

    def _bind(self) -> None:
        for program in self.programs if self.eager else ():
            for extern in program.reachable_externs():
                self.registry.resolve(extern.symbol, extern.schema, extern.binding)
        self._externs.clear()
        self._revision = self.registry.revision

    @contextmanager
    def active(self) -> Iterator[None]:
        if self.registry.revision != self._revision:
            self._bind()
        token = _ACTIVE.set(self)
        try:
            yield
        finally:
            _ACTIVE.reset(token)

    def invoke(self, entry: Entry, args: Sequence[Any]) -> Any:
        """Runs `entry` for a Python caller: arguments become Host values, and so does the result."""

        if len(args) != len(entry.parameters):
            raise TypeError(f"'{entry.function.__name__}' takes {len(entry.parameters)} arguments, got {len(args)}")
        values = [
            item
            if (isinstance(codec, _ListCodec) and isinstance(item, (list, HostList)))
            or (isinstance(codec, _DictCodec) and isinstance(item, (dict, HostDict)))
            else codec.value(item)
            for codec, item in zip(entry.parameters, args, strict=True)
        ]
        with self.active():
            returned = entry.function(*values)
        return None if entry.result is None else entry.result.value(returned)

    # Externs.

    def call_extern(self, declaration: ExternFunction, args: tuple[Any, ...]) -> Any:
        shape = self._shapes.get(id(declaration))
        if shape is None:
            shape = self._shapes[id(declaration)] = _ExternShape.of(declaration)
        bound = None
        if shape.type_index is not None:
            bound = args[shape.type_index] if shape.passed else type(args[shape.type_index])
        key = (id(declaration), bound)
        call = self._externs.get(key)
        if call is None:
            call = self._externs[key] = self._extern(declaration, shape, bound)
        return call(*args)

    def _extern(self, declaration: ExternFunction, shape: _ExternShape, bound: Any) -> Callable[..., Any]:
        library = declaration.library
        binding = self.registry.resolve(
            declaration.symbol, declaration.schema, library.binding if library is not None else None
        )
        parameters, result = shape.codecs(bound)
        index = shape.type_index
        # Where Host code passes the type, the call's arguments hold it; a value-bound call passes only values. Either
        # way the binding, like the C function, receives the descriptor at `index`.
        passed = index if shape.passed else None
        descriptor = None if bound is None else self.descriptor(bound.__name__)

        if binding.python is not None:
            python = binding.python

            def call_python(*args: Any) -> Any:
                values = list(args)
                if passed is not None:
                    del values[passed]
                taken = _taken(parameters, values)
                converted = [
                    address_of(item) if isinstance(codec, _PlaceCodec) else codec.boundary(codec.value(item))
                    for codec, item in zip(parameters, values, strict=True)
                ]
                if index is not None:
                    converted.insert(index, descriptor)
                try:
                    returned = python(*converted)
                finally:
                    _forget(taken)
                return None if result is None else result.value(returned)

            return call_python

        status = declaration.abi == ExternAbi.STATUS
        owned = isinstance(result, (_StrCodec, _TransferCodec))
        argument_types = [_ctype_argument(codec) for codec in parameters]
        if index is not None:
            argument_types.insert(index, ctypes.c_void_p)
        if status:
            if result is not None:
                argument_types.append(ctypes.c_void_p)
            if owned:
                argument_types.append(ctypes.c_void_p)
            result_type: Any = ctypes.c_int32
        else:
            result_type = None if result is None else result.ctype
        native = ctypes.CFUNCTYPE(result_type, *argument_types)(binding.native)
        symbol = declaration.symbol
        last_error = binding.last_error

        def call_native(*args: Any) -> Any:
            values = list(args)
            if passed is not None:
                del values[passed]
            alive: list[Any] = []
            arguments: list[Any] = []
            taken = _taken(parameters, values)
            for codec, item in zip(parameters, values, strict=True):
                if isinstance(codec, _PlaceCodec):
                    arguments.append(address_of(item))
                elif isinstance(codec, _StrCodec):
                    data = str(item).encode("utf-8")
                    alive.append(data)
                    arguments.append(HostStr(data, len(data)))
                elif isinstance(codec, _TransferCodec):
                    items = codec.items(item)
                    alive.append(items)
                    arguments.append(HostSpan(ctypes.addressof(items) if len(items) else None, len(items)))
                elif codec.simple:
                    arguments.append(codec.write(codec.value(item)))
                else:
                    converted = codec.write(item)
                    alive.append(converted)
                    arguments.append(ctypes.addressof(converted))
            if index is not None:
                arguments.insert(index, ctypes.addressof(descriptor))
            if not status:
                try:
                    returned = native(*arguments)
                finally:
                    _forget(taken)
                return None if result is None else result.value(returned)
            if owned:
                try:
                    return self._receive(native, arguments, result, symbol, last_error)
                finally:
                    _forget(taken)
            out = None if result is None else result.ctype()
            if out is not None:
                arguments.append(ctypes.addressof(out))
            try:
                code = native(*arguments)
            finally:
                _forget(taken)
            if code != 0:
                detail = f": {last_error()}" if last_error is not None else ""
                raise HostExecutionError(code, f"extern '{symbol}' failed{detail}")
            if out is None or result is None:
                return None
            return result.read(out.value if result.simple else out)

        return call_native

    def _receive(
        self, native: Any, arguments: list[Any], result: Codec, symbol: str, last_error: Callable[[], str] | None
    ) -> Any:
        """Calls a native extern returning a str, list or dict: it fills an empty VhList through the module's
        allocator, which is read into a Python value and released, whatever the status."""

        out = VhListRecord()
        allocator = self.allocator.value
        size, alignment = result.item_layout if isinstance(result, _TransferCodec) else (1, 1)
        try:
            code = native(*arguments, ctypes.addressof(out), transfer_allocator(allocator))
            if code != 0:
                detail = f": {last_error()}" if last_error is not None else ""
                raise HostExecutionError(code, f"extern '{symbol}' failed{detail}")
            if isinstance(result, _TransferCodec):
                return result.received(out)
            return ctypes.string_at(out.data, out.size).decode("utf-8") if out.size else ""
        finally:
            release_record(ctypes.addressof(out), size, alignment, allocator)

    # The C face: the reflection table and trampolines.

    @property
    def built_table(self) -> BuiltTable:
        if self._table is None:
            self._table = BuiltTable(
                describe(self.programs, self.prefix, self.module_name),
                self._trampoline_address,
                self._fini_address,
                self.allocator,
            )
        return self._table

    def _type_lookup(self) -> Any:
        runtime = self

        class _Lookup:
            def __call__(self, name: str) -> tuple[tuple[str, ConcreteType], ...]:
                return next(program.structs[name].fields for program in runtime.programs if name in program.structs)

            def variant_arms(self, name: str) -> tuple[tuple[str, ConcreteType], ...]:
                hv = next(program.variants[name] for program in runtime.programs if name in program.variants)
                return tuple((arm.name, arm.type) for arm in hv.arms)

        return _Lookup()

    def _struct_fields(self, name: str) -> tuple[tuple[str, ConcreteType], ...]:
        return next(program.structs[name].fields for program in self.programs if name in program.structs)

    def _is_class(self, value_type: ConcreteType) -> bool:
        return value_type.kind == "struct" and any(value_type.name in program.classes for program in self.programs)

    def _owns_memory(self, value_type: ConcreteType) -> bool:
        if value_type.kind in {"str", "list", "dict", "storage"}:
            return True
        if value_type.kind == "optional":
            return self._owns_memory(element_of(value_type))
        if value_type.kind == "variant":
            hv = next(
                program.variants[value_type.name] for program in self.programs if value_type.name in program.variants
            )
            return any(self._owns_memory(arm.type) for arm in hv.arms)
        return self._is_class(value_type)

    def release(self, address: int, value_type: ConcreteType) -> None:
        """What the table's fini of `value_type` does: frees the memory the value at `address` owns."""

        fields = self._type_lookup()
        if value_type.kind == "str":
            release_record(address, 1, 1, self.allocator.value)
        elif value_type.kind == "optional":
            inner = element_of(value_type)
            if self._owns_memory(inner):
                if ctypes.c_uint8.from_address(address).value != 0:
                    opt_lay = layout(value_type, fields)
                    self.release(address + opt_lay.offsets[1], inner)
                ctypes.c_uint8.from_address(address).value = 0
        elif value_type.kind == "variant":
            vl = variant_layout(value_type.name, fields)
            tag = int(ctypes.c_int32.from_address(address).value)
            hv = next(
                program.variants[value_type.name] for program in self.programs if value_type.name in program.variants
            )
            if 0 <= tag < len(hv.arms):
                arm = hv.arms[tag]
                if self._owns_memory(arm.type):
                    self.release(address + vl.payload_offset, arm.type)
            ctypes.memset(address, 0, vl.size)
        elif value_type.kind == "dict":
            key, item = (layout(part, fields) for part in value_type.arguments)  # type: ignore[arg-type]
            str_key = key_of(value_type).kind == "str"
            entry = dict_layout((key.size, key.alignment), (item.size, item.alignment), str_key)
            element_type = element_of(value_type)
            if self._owns_memory(element_type):
                record = VhDictRecord.from_address(address)
                for index in range(record.used):
                    at = record.entries + index * entry.entry_size
                    if ctypes.c_uint64.from_address(at).value != _REMOVED:
                        self.release(at + entry.value_offset, element_type)
            release_dict(address, entry, self.allocator.value)
        elif value_type.kind == "list":
            element_type = element_of(value_type)
            element = layout(element_type, fields)
            if self._owns_memory(element_type):
                record = VhListRecord.from_address(address)
                for index in range(record.size):
                    self.release(record.data + index * element.size, element_type)
            release_record(address, element.size, element.alignment, self.allocator.value)
        elif value_type.kind == "storage":
            element = layout(element_of(value_type), fields)
            release_storage(address, storage_rank(value_type), element.size, self.allocator.value, element.alignment)
        elif value_type.kind == "struct":
            sfields = fields(value_type.name)
            offsets = layout(value_type, fields).offsets
            for (_, member), offset in zip(sfields, offsets, strict=True):
                self.release(address + offset, member)

    def _fini_address(self, value_type: ConcreteType) -> int:
        trampoline = self._finis.get(value_type)
        if trampoline is None:

            def fini(address: int) -> None:
                try:
                    self.release(address, value_type)
                except BaseException as error:  # noqa: BLE001 - fini returns nothing; reported through `errors`.
                    self.errors.append(error)

            trampoline = self._finis[value_type] = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(fini)
        return ctypes.cast(trampoline, ctypes.c_void_p).value or 0

    @property
    def table(self) -> Any:
        return self.built_table.module

    def descriptor(self, struct_name: str) -> VhType:
        return self.built_table.descriptor(ConcreteType("struct", struct_name))

    def address(self, symbol: str) -> int:
        """The address of an exported symbol, its prefix included, as the packaged object would export it."""

        if symbol == self.prefix + "module":
            return self.built_table.address
        for program in self.programs:
            for name, function in program.exports:
                if self.prefix + name == symbol:
                    return self._trampoline_address(function)
        raise KeyError(f"the module exports no symbol '{symbol}'")

    def _trampoline_address(self, symbol: str) -> int:
        trampoline = self._trampolines.get(symbol)
        if trampoline is None:
            trampoline = self._trampolines[symbol] = self._trampoline(self._entries(symbol))
        return ctypes.cast(trampoline, ctypes.c_void_p).value or 0

    def _trampoline(self, entry: Entry) -> Any:
        """A C function with the Host convention, `int32_t (params..., Result *out)`, that runs `entry`. An exception
        other than a Host status cannot unwind into C, so it is kept in `errors` and the call returns 1."""

        # A str parameter is a `const VhStrArg *`, unlike an extern's by-value one.
        argument_types = [
            ctypes.c_void_p if isinstance(codec, (_StrCodec, _ListCodec, _DictCodec)) else _ctype_argument(codec)
            for codec in entry.parameters
        ]
        if entry.result is not None:
            argument_types.append(ctypes.c_void_p)

        def run(*raw: Any) -> int:
            try:
                values = []
                for codec, item in zip(entry.parameters, raw, strict=False):
                    if isinstance(codec, _PlaceCodec):
                        values.append(codec.at(item))
                    elif isinstance(codec, _ListCodec):
                        values.append(HostList(VhListRecord.from_address(item), codec.element, self.allocator.value))
                    elif isinstance(codec, _DictCodec):
                        values.append(HostDict(VhDictRecord.from_address(item), codec, self.allocator.value))
                    elif isinstance(codec, _StrCodec):
                        view = _StrView.from_address(item)
                        values.append(ctypes.string_at(view.data, view.size).decode("utf-8") if view.size else "")
                    elif codec.simple:
                        values.append(codec.read(item))
                    else:
                        values.append(codec.read(codec.ctype.from_address(item)))
                with self.active():
                    returned = entry.function(*values)
                result = entry.result
                if result is not None:
                    if isinstance(result, _PlaceCodec):
                        # The out pointer holds no instance, as for a compiled callee.
                        result.move_in(raw[-1], returned)
                    elif isinstance(result, (_ListCodec, _DictCodec)):
                        result.write_into(raw[-1], returned, self.allocator.value)
                    elif _is_owned_value_codec(result):
                        result.write_owned_at(raw[-1], returned, self.allocator.value)
                    elif isinstance(result, _StrCodec):
                        data = str(returned).encode("utf-8")
                        record = VhListRecord.from_address(raw[-1])
                        reserve_record(record, len(data), 1, 1, self.allocator.value)
                        if data:
                            ctypes.memmove(record.data, data, len(data))
                        record.size = len(data)
                    elif result.simple:
                        result.ctype.from_address(raw[-1]).value = result.write(result.value(returned))
                    else:
                        converted = result.write(returned)
                        ctypes.memmove(raw[-1], ctypes.addressof(converted), ctypes.sizeof(converted))
                return 0
            except HostError as error:
                return error.status
            except BaseException as error:  # noqa: BLE001 - reported to the caller through `errors`.
                self.errors.append(error)
                return 1

        return ctypes.CFUNCTYPE(ctypes.c_int32, *argument_types)(run)


def initializer(cls: type[Any]) -> Entry:
    """The entry the reflection table's `init` runs: the compiled initializer's convention over zeroed memory."""

    built = class_layout(cls)

    def initialize(instance: Any) -> None:
        built.initialize(instance)

    return Entry(initialize, (_PlaceCodec(cls),), None)


def active_runtime() -> HostRuntime | None:
    return _ACTIVE.get()


__all__ = [
    "ClassLayout",
    "Codec",
    "Entry",
    "HostRuntime",
    "active_runtime",
    "address_of",
    "check_layout",
    "class_layout",
    "class_runtime",
    "codec_of",
    "initializer",
    "make_host_class",
]
