from __future__ import annotations

import builtins
import math
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, Self, TypeAlias, TypeVar, overload

import numpy as np

from ._dtypes import NUMPY_DTYPE_BY_SCALAR
from ._markers import declaration_source, is_declared_type
from ._texture_format import TextureFormat
from .language.slicing import runtime_key
from .source_identity import module_identity

_ConstT = TypeVar("_ConstT")
_NO_DEFAULT: Any = object()


def _host_dtype(values: tuple[Any, ...]) -> np.dtype[Any]:
    dtypes: list[np.dtype[Any]] = []
    for value in values:
        if not isinstance(value, (bool, int, float, np.generic, np.ndarray)):
            return np.dtype(object)
        array = np.asarray(value)
        if isinstance(value, float) and not isinstance(value, np.generic):
            dtypes.append(np.dtype(np.float32))
        elif isinstance(value, int) and not isinstance(value, np.generic):
            dtypes.append(np.dtype(np.int32))
        else:
            dtypes.append(array.dtype)
    return np.result_type(*dtypes) if dtypes else np.dtype(np.float32)


def _host_tensor(name: str, values: tuple[Any, ...], shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    if not values:
        raise TypeError(f"{name} requires component arguments")
    dtype = _host_dtype(values)
    expected = int(np.prod(shape))
    if dtype == np.dtype(object):
        if len(values) != expected:
            raise TypeError(f"{name} requires exactly {expected} elements")
        result = np.empty(expected, dtype=object)
        for index, value in enumerate(values):
            result[index] = value
        result = result.reshape(shape)
        result.setflags(write=False)
        return result
    components = [np.asarray(value, dtype=dtype).reshape(-1) for value in values]
    result = np.concatenate(components)
    if result.size != expected:
        raise TypeError(f"{name} requires exactly {expected} scalar components")
    result = result.reshape(shape)
    result.setflags(write=False)
    return result


def _flatten_type_expr_union(item: Any) -> tuple[Any, ...]:
    from types import UnionType
    from typing import Annotated, Union, get_args, get_origin

    origin = get_origin(item)
    if origin is Annotated:
        item = get_args(item)[0]
        origin = get_origin(item)
    if origin in {Union, UnionType}:
        result: list[Any] = []
        for sub in get_args(item):
            result.extend(_flatten_type_expr_union(sub))
        return tuple(result)
    if isinstance(item, TypeExpr) and item.name == "Union":
        result = []
        for sub in item.arguments:
            result.extend(_flatten_type_expr_union(sub))
        return tuple(result)
    return (item,)


@dataclass(frozen=True)
class TypeExpr:
    name: str
    arguments: tuple[Any, ...] = ()

    def __or__(self, other: Any) -> TypeExpr:
        return TypeExpr("Union", (*_flatten_type_expr_union(self), *_flatten_type_expr_union(other)))

    def __ror__(self, other: Any) -> TypeExpr:
        return TypeExpr("Union", (*_flatten_type_expr_union(other), *_flatten_type_expr_union(self)))

    def __instancecheck__(self, instance: Any) -> builtins.bool:
        if self.name == "Union":
            return any(isinstance(instance, member) for member in self.arguments)
        if self.name in {"Vector", "Matrix", "Tensor"} and self.arguments:
            element = self.arguments[0]
            dtype = NUMPY_DTYPE_BY_SCALAR.get(getattr(element, "name", ""))
            if dtype is None or not isinstance(instance, np.ndarray):
                return False
            if self.name == "Vector":
                shape = (int(self.arguments[1]),)
            elif self.name == "Matrix":
                shape = (int(self.arguments[1]), int(self.arguments[2]))
            else:
                raw = (
                    self.arguments[1]
                    if len(self.arguments) == 2 and isinstance(self.arguments[1], tuple)
                    else self.arguments[1:]
                )
                shape = tuple(int(dim) for dim in raw)
            return instance.dtype == dtype and instance.shape == shape
        return False


class _TypeConstructor:
    def __init__(self, name: str):
        self.name = name

    def __class_getitem__(cls, arguments: Any) -> TypeExpr:
        if not isinstance(arguments, tuple):
            arguments = (arguments,)
        return TypeExpr(cls.__name__, arguments)


@dataclass(frozen=True)
class _Access:
    name: str


read = _Access("read")
write = _Access("write")
read_write = _Access("read_write")


@dataclass(frozen=True)
class _DynamicExtent:
    def __repr__(self) -> str:
        return "dyn"


dyn = _DynamicExtent()


class When(_TypeConstructor):
    pass


class Tuple(_TypeConstructor):
    def __new__(cls, *values: Any) -> builtins.tuple[Any, ...]:
        return builtins.tuple(values)


class Tensor(np.ndarray[Any, Any]):
    """Construct an immutable rectangular host Tensor Value."""

    @classmethod
    def __class_getitem__(cls, arguments: Any) -> Any:
        if not isinstance(arguments, tuple):
            arguments = (arguments,)
        return TypeExpr(cls.__name__, arguments)

    def __new__(cls, values: Any) -> Tensor:
        shape, components = cls._shape_and_values(values)
        return cls._from_components(components, shape)

    def __array_finalize__(self, source: np.ndarray[Any, Any] | None) -> None:
        del source

    @classmethod
    def _shape_and_values(cls, current: Any) -> tuple[tuple[int, ...], tuple[Any, ...]]:
        if isinstance(current, np.ndarray):
            if current.ndim == 0:
                return (), (current[()],)
            return current.shape, tuple(current.reshape(-1))
        if not isinstance(current, (list, builtins.tuple)):
            return (), (current,)
        if not current:
            raise TypeError(f"{cls.__name__} requires a non-empty rectangular sequence")
        children = tuple(cls._shape_and_values(value) for value in current)
        child_shape = children[0][0]
        if any(shape != child_shape for shape, _ in children[1:]):
            raise TypeError(f"{cls.__name__} requires a non-empty rectangular sequence")
        return (len(current), *child_shape), tuple(component for _, components in children for component in components)

    @classmethod
    def _from_components(cls, components: tuple[Any, ...], shape: tuple[int, ...]) -> Self:
        return _host_tensor(cls.__name__, components, shape).view(cls)

    @classmethod
    def _result(cls, value: Any) -> Self:
        result = np.asarray(value).view(cls)
        result.setflags(write=False)
        return result

    def __getitem__(self, index: Any) -> Any:
        return super().__getitem__(runtime_key(index, self.shape, clamp=True))

    @property
    def at(self) -> _TensorAt:
        """The functional update, as in JAX: `v.at[i].set(x)` is a new Tensor with element `i` replaced, and
        `v.at[1:3, :].set(b)` one with a block replaced."""

        return _TensorAt(self)

    def _updated(self, index: Any, value: Any, combine: Any) -> Self:
        result = np.array(self)
        key = runtime_key(index, result.shape, clamp=True)
        result[key] = combine(result[key], value)
        return self._result(result)

    def __repr__(self) -> str:
        def components(array: np.ndarray[Any, Any]) -> str:
            if array.ndim == 0:
                return str(array[()])
            return "[" + ", ".join(components(row) for row in array) + "]"

        kind = next(cls for cls in type(self).__mro__ if cls.__module__ == __name__)
        return f"{kind.__name__}({components(np.asarray(self))})"

    def __add__(self, other: Any) -> Any:
        return self._result(np.asarray(self) + other)

    def __radd__(self, other: Any) -> Any:
        return self._result(other + np.asarray(self))

    def __sub__(self, other: Any) -> Any:
        return self._result(np.asarray(self) - other)

    def __rsub__(self, other: Any) -> Any:
        return self._result(other - np.asarray(self))

    def __mul__(self, other: Any) -> Any:
        return self._result(np.asarray(self) * other)

    def __rmul__(self, other: Any) -> Any:
        return self._result(other * np.asarray(self))

    def __truediv__(self, other: Any) -> Any:
        return self._result(np.asarray(self) / other)

    def __neg__(self) -> Any:
        return self._result(-np.asarray(self))

    # A Tensor is a value: `t += x` rebinds `t` (and `s[1:3] += x` writes the sum back) instead of mutating.
    __iadd__ = __add__
    __isub__ = __sub__
    __imul__ = __mul__
    __itruediv__ = __truediv__


class _TensorAt:
    __slots__ = ("_tensor",)

    def __init__(self, tensor: Tensor) -> None:
        self._tensor = tensor

    def __getitem__(self, index: Any) -> _TensorUpdate:
        return _TensorUpdate(self._tensor, index)


class _TensorUpdate:
    __slots__ = ("_index", "_tensor")

    def __init__(self, tensor: Tensor, index: Any) -> None:
        self._tensor = tensor
        self._index = index

    def set(self, value: Any) -> Any:
        return self._tensor._updated(self._index, value, lambda _, new: new)

    def add(self, value: Any) -> Any:
        return self._tensor._updated(self._index, value, lambda old, new: old + new)


class Vector(Tensor):
    """Construct an immutable rank-one host value from an iterable."""

    def __new__(cls, values: Any) -> Vector:
        components = tuple(values)
        if any(not isinstance(component, (bool, int, float, np.generic, np.ndarray)) for component in components):
            return cls._from_components(components, (len(components),))
        size = sum(np.asarray(component).size for component in components)
        return cls._from_components(components, (size,))

    @property
    def x(self) -> Any:
        return self[0]

    @property
    def y(self) -> Any:
        return self[1]

    @property
    def z(self) -> Any:
        return self[2]

    @property
    def w(self) -> Any:
        return self[3]

    @property
    def xy(self) -> Vector:
        return self._result(self[:2])

    @property
    def xyz(self) -> Vector:
        return self._result(self[:3])

    @property
    def xyzw(self) -> Vector:
        return self._result(self[:4])


class Matrix(Tensor):
    """Construct an immutable rank-two host value from nested iterables."""

    def __new__(cls, values: Any) -> Matrix:
        rows = tuple(tuple(row) for row in values)
        if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise TypeError("Matrix requires a non-empty rectangular sequence")
        return cls._from_components(
            tuple(value for row in rows for value in row),
            (len(rows), len(rows[0])),
        )


class _Scalar(type):
    name: str

    def __new__(
        cls,
        class_name: str,
        bases: tuple[type[Any], ...] = (),
        namespace: dict[str, Any] | None = None,
    ) -> _Scalar:
        resolved_namespace = {"name": class_name} if namespace is None else namespace
        return super().__new__(cls, class_name, bases, resolved_namespace)

    def __init__(
        cls,
        class_name: str,
        bases: tuple[type[Any], ...] = (),
        namespace: dict[str, Any] | None = None,
    ) -> None:
        resolved_namespace = {"name": class_name} if namespace is None else namespace
        super().__init__(class_name, bases, resolved_namespace)

    def __call__(cls, value: Any) -> Any:
        dtype = NUMPY_DTYPE_BY_SCALAR.get(cls.name)
        return (dtype.type if dtype is not None else cls.__mro__[1])(value)

    def __instancecheck__(cls, instance: Any) -> builtins.bool:
        if super().__instancecheck__(instance):
            return True
        dtype = NUMPY_DTYPE_BY_SCALAR.get(cls.name)
        if dtype is not None and isinstance(instance, dtype.type):
            return True
        if cls.name == "bool":
            return isinstance(instance, builtins.bool)
        if cls.name == "i32":
            return type(instance) is builtins.int
        if cls.name == "f32":
            return type(instance) is builtins.float
        return False


class bool(np.bool_, metaclass=_Scalar):
    name = "bool"


class i32(np.int32, metaclass=_Scalar):
    name = "i32"


class u32(np.uint32, metaclass=_Scalar):
    name = "u32"


class f16(np.float16, metaclass=_Scalar):
    name = "f16"


class f32(np.float32, metaclass=_Scalar):
    name = "f32"


class f64(np.float64, metaclass=_Scalar):
    name = "f64"


class i64(np.int64, metaclass=_Scalar):
    """A Host-only 64-bit signed integer."""

    name = "i64"


class u64(np.uint64, metaclass=_Scalar):
    """A Host-only 64-bit unsigned integer, the representation of engine ids and handles."""

    name = "u64"


Sampler = TypeExpr("Sampler")
"""A UTF-8 string literal a Host function passes to an extern, borrowed for the call."""


class _TypeKind:
    """The kind of a specialization whose value is a `@struct` class, a `@params` class, or a scalar type."""

    name = "type"

    def __repr__(self) -> str:
        return "vernon_dsl.type"


type_kind = _TypeKind()


class _FormatKind:
    """The kind of a specialization whose value is a texture format; it selects a pipeline's color target format."""

    name = "format"

    def __repr__(self) -> str:
        return "vernon_dsl.format"


format_kind = _FormatKind()


@dataclass(frozen=True)
class Specialization:
    name: str
    type: _Scalar | _TypeKind | _FormatKind
    default: Any = field(default=_NO_DEFAULT, compare=False)
    explicit_key: builtins.bool = field(default=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("specialization name must be a non-empty string")
        if self.type not in {bool, i32, u32, f32, f64, type_kind, format_kind}:
            raise TypeError("specialization type must be bool, i32, u32, f32, f64, vd.type, or vd.format")

    @property
    def has_default(self) -> builtins.bool:
        return self.default is not _NO_DEFAULT

    def _compile_time_only(self, *_: object) -> NoReturn:
        raise TypeError(
            "Vernon specializations are compile-time-only values; a module that uses them in annotation "
            "expressions such as When[MODE > 1, T] needs `from __future__ import annotations`"
        )

    # `==` stays the dataclass identity comparison because specializations are mapping keys.
    __bool__ = __lt__ = __le__ = __gt__ = __ge__ = _compile_time_only
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _compile_time_only
    __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = __neg__ = __pos__ = _compile_time_only


ConstSpec = Specialization
Feature = Specialization
SpecializationKey: TypeAlias = Specialization | TypeVar
SpecializationValue: TypeAlias = builtins.bool | int | float | str


@dataclass(frozen=True, order=True)
class SpecializationAssignment:
    """One canonical key entry. A `type` assignment's `value` is the canonical type identity.

    `type_value` is the host class or scalar type the identity names. It is absent when the assignment was read
    statically, and it never takes part in comparison: the identity alone decides which variant a key selects.

    `type_source` is the file that declares a type value. An identity names its module relative to that file's own
    project root, which need not be the root of the program it specializes, so the module graph resolves the
    identity through this file when it is known.
    """

    name: str
    type: str
    value: SpecializationValue
    type_value: Any = field(default=None, compare=False, repr=False)
    type_source: Path | None = field(default=None, compare=False, repr=False)

    @property
    def manifest(self) -> dict[str, object]:
        return {"name": self.name, "value": {"tag": self.type, "value": self.value}}

    @property
    def host_value(self) -> object:
        """The value annotations see: the class or scalar type for a `type` assignment, otherwise the scalar."""

        return self.type_value if self.type == "type" else self.value


def specialization_key_data(key: tuple[SpecializationAssignment, ...]) -> list[dict[str, object]]:
    return [assignment.manifest for assignment in key]


def source_key(key: tuple[SpecializationAssignment, ...]) -> tuple[SpecializationAssignment, ...]:
    """The part of a key the source module graph binds; `format` assignments select pipeline state only."""

    return tuple(assignment for assignment in key if assignment.type != "format")


def enabled_features(key: tuple[SpecializationAssignment, ...]) -> tuple[str, ...]:
    return tuple(assignment.name for assignment in key if assignment.type == "bool" and assignment.value is True)


def check_type_identity_sources(keys: Iterable[tuple[SpecializationAssignment, ...]]) -> None:
    """Rejects one type identity naming classes from two files among a Program's variant keys.

    Identities are relative to each type's own project root, so two projects with the same module path collide.
    Variant keys are scoped to one Program, so only collisions within its keys can select the wrong variant.
    """

    sources: dict[str, Path] = {}
    for key in keys:
        for assignment in key:
            if assignment.type != "type" or assignment.type_source is None:
                continue
            source = assignment.type_source.resolve()
            known = sources.setdefault(str(assignment.value), source)
            if known != source:
                raise ValueError(
                    f"types declared in {known.as_posix()} and {source.as_posix()} share the identity "
                    f"'{assignment.value}'; give their modules distinct project module paths"
                )


def _canonical_module_id_for_file(file: str | Path | None, fallback: str | None = None) -> str:
    if file:
        path = Path(file).resolve()
        mod_id = module_identity(path)
        if mod_id is not None:
            return mod_id
        return path.stem
    return fallback or "__main__"


def typevar_key(parameter: TypeVar) -> str:
    """The canonical `<module>:<Name>` specialization key of a `typing.TypeVar`."""

    module = sys.modules.get(parameter.__module__)
    file = getattr(module, "__file__", None) if module is not None else None
    mod_id = _canonical_module_id_for_file(file, parameter.__module__)
    return f"{mod_id}:{parameter.__name__}"


def is_specialization_key(value: object) -> builtins.bool:
    return isinstance(value, (Specialization, TypeVar))


def specialization(name: str, type: _Scalar | _TypeKind | _FormatKind) -> Specialization:
    return Specialization(name, type)


def feature(name: str) -> Feature:
    return Specialization(name, bool, default=False)


if TYPE_CHECKING:

    @overload
    def const(name: str, type: type[_ConstT], default: _ConstT = ..., *, key: str | None = None) -> _ConstT: ...

    @overload
    def const(name: str, type: Any, default: Any = ..., *, key: str | None = None) -> Any: ...


def const(
    name: str,
    type: Any,
    default: Any = _NO_DEFAULT,
    *,
    key: str | None = None,
) -> Any:
    """Declare a compile-time specialization constant with canonical `<module>:<Name>` identity.

    Supports `bool`, `vd.i32`, `vd.u32`, `vd.f32`, `vd.f64`, and `vd.format`. Type parameters use `typing.TypeVar`.
    """

    if not isinstance(name, str) or not name:
        raise ValueError("const name must be a non-empty string")
    if type is type_kind:
        raise TypeError("type parameters use typing.TypeVar, not vd.const")
    kind = bool if type is builtins.bool else type
    if kind not in {bool, i32, u32, f32, f64, format_kind}:
        raise TypeError("const type must be bool, i32, u32, f32, f64, or vd.format")
    if key is not None:
        if not isinstance(key, str) or not key:
            raise ValueError("const key must be a non-empty string")
        spec_name = key
        explicit = True
    else:
        frame = sys._getframe(1)
        mod_id = _canonical_module_id_for_file(
            frame.f_globals.get("__file__"),
            frame.f_globals.get("__name__"),
        )
        spec_name = f"{mod_id}:{name}"
        explicit = False
    spec = Specialization(spec_name, kind, default=default, explicit_key=explicit)
    if default is not _NO_DEFAULT:
        # Validate default value eagerly using the exact same coercion/range checks as variant assignment.
        canonical = specialization_assignment(spec, default).value
        return Specialization(spec_name, kind, default=canonical, explicit_key=explicit)
    return spec


def type_identity(value: object) -> str:
    """The canonical identity of a type specialization value.

    A declared type is `<module>:<Class>`, its defining module named relative to the nearest `pyproject.toml` the
    way the source module graph names it, so the identity does not depend on the checkout location.
    """

    if isinstance(value, _Scalar):
        return value.name
    if value is builtins.bool:
        return "bool"
    if value is str:
        return "str"
    if not is_declared_type(value):
        raise TypeError(f"type specialization requires a declared type or scalar type, not {value!r}")
    assert isinstance(value, builtins.type)
    source = declaration_source(value)
    module = module_identity(source) if source is not None else None
    if module is None or value.__qualname__ != value.__name__:
        raise TypeError(
            f"type value has no portable identity: '{value.__qualname__}' must be a module-level class of a regular "
            "package or in a source file under a project root (the nearest directory containing pyproject.toml)"
        )
    return f"{module}:{value.__name__}"


def specialization_assignment(parameter: Specialization | TypeVar, value: object) -> SpecializationAssignment:
    if isinstance(parameter, TypeVar):
        source = declaration_source(value) if is_declared_type(value) else None
        return SpecializationAssignment(typevar_key(parameter), "type", type_identity(value), value, source)
    if parameter.type is type_kind:
        source = declaration_source(value) if is_declared_type(value) else None
        return SpecializationAssignment(parameter.name, "type", type_identity(value), value, source)
    if parameter.type is format_kind:
        if not isinstance(value, TextureFormat) or "color" not in value.aspects:
            raise TypeError(f"specialization {parameter.name!r} requires a color texture format")
        return SpecializationAssignment(parameter.name, "format", value.name)
    if parameter.type is bool:
        if type(value) is not builtins.bool:
            raise TypeError(f"specialization {parameter.name!r} requires a bool value")
        return SpecializationAssignment(parameter.name, "bool", value)
    if parameter.type is i32:
        if type(value) is not int or not -(1 << 31) <= value < (1 << 31):
            raise TypeError(f"specialization {parameter.name!r} requires an i32 value")
        return SpecializationAssignment(parameter.name, "i32", value)
    if parameter.type is u32:
        if type(value) is not int or not 0 <= value < (1 << 32):
            raise TypeError(f"specialization {parameter.name!r} requires a u32 value")
        return SpecializationAssignment(parameter.name, "u32", value)
    if parameter.type is f32:
        if type(value) not in {int, float} or not math.isfinite(float(value)):
            raise TypeError(f"specialization {parameter.name!r} requires a finite f32 value")
        with np.errstate(over="ignore"):
            canonical = float(np.float32(value))
        if not math.isfinite(canonical):
            raise TypeError(f"specialization {parameter.name!r} is outside the finite f32 range")
        if canonical == 0.0:
            canonical = 0.0
        return SpecializationAssignment(parameter.name, "f32", canonical)
    if parameter.type is f64:
        if type(value) not in {int, float} or not math.isfinite(float(value)):
            raise TypeError(f"specialization {parameter.name!r} requires a finite f64 value")
        canonical = float(value)
        return SpecializationAssignment(parameter.name, "f64", 0.0 if canonical == 0.0 else canonical)
    raise TypeError(f"specialization {parameter.name!r} has an unsupported type")


def specialization_key(
    supplied: Mapping[Specialization | TypeVar, object] | None,
) -> tuple[SpecializationAssignment, ...]:
    values = {} if supplied is None else supplied
    if not isinstance(values, Mapping) or any(not is_specialization_key(parameter) for parameter in values):
        raise TypeError(
            "specializations must map vd.const(...), TypeVar, or vd.specialization(...) declarations to values"
        )
    assignments = tuple(sorted(specialization_assignment(parameter, value) for parameter, value in values.items()))
    if len({assignment.name for assignment in assignments}) != len(assignments):
        raise ValueError("specializations contain duplicate names")
    return assignments


@dataclass(frozen=True)
class Annotation:
    kind: str
    arguments: tuple[Any, ...]


def _annotation(kind: str, *arguments: Any) -> Annotation:
    return Annotation(kind, arguments)


def attribute(location: int | None = None, divisor: int = 0) -> Annotation:
    return _annotation("attribute", -1 if location is None else location, divisor)


def builtin(name: str) -> Annotation:
    return _annotation("builtin", name)


def uniform(set: int | None = None, binding: int | None = None) -> Annotation:
    return _annotation("uniform", -1 if set is None else set, -1 if binding is None else binding)


class Interpolation(Enum):
    """How a varying is interpolated across a primitive; values are the manifest spellings."""

    PERSPECTIVE = "smooth"
    LINEAR = "noperspective"
    FLAT = "flat"


def varying(interpolation: Interpolation | None = None) -> Annotation:
    """Mark a fragment input or vertex output field as a varying.

    Without `interpolation`, integer varyings are flat and all others perspective-correct.
    """

    if interpolation is None:
        return _annotation("varying")
    if not isinstance(interpolation, Interpolation):
        raise TypeError("varying interpolation must be a vd.Interpolation")
    return _annotation("varying", interpolation.value)


def resource(set: int | None = None, binding: int | None = None) -> Annotation:
    return _annotation("resource", -1 if set is None else set, -1 if binding is None else binding)
