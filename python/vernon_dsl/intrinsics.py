"""Editor-visible declarations for compiler-recognized DSL intrinsics."""

import builtins
from typing import Any, overload

import numpy as np

from .shader_contracts import DEVICE_ONLY_OPERATION_NAMES
from .types import Tensor


def _like(result: Any, *operands: Any) -> Any:
    """A Tensor result as the Tensor class of its operands, immutable like them; numpy returns a bare array."""

    if isinstance(result, np.ndarray) and result.ndim:
        for operand in operands:
            if isinstance(operand, Tensor):
                return type(operand)._result(result)
    return result


def _raise_device_only(name: str) -> Any:
    assert name in DEVICE_ONLY_OPERATION_NAMES
    raise TypeError(f"{name} is device-only and cannot execute on host")


def sin(value: Any) -> Any:
    return _like(np.sin(value), value)


def cos(value: Any) -> Any:
    return _like(np.cos(value), value)


def acos(value: Any) -> Any:
    return _like(np.arccos(value), value)


def atan2(y: Any, x: Any) -> Any:
    return _like(np.arctan2(y, x), y, x)


def tan(value: Any) -> Any:
    return _like(np.tan(value), value)


def asin(value: Any) -> Any:
    return _like(np.arcsin(value), value)


def atan(value: Any) -> Any:
    return _like(np.arctan(value), value)


def tanh(value: Any) -> Any:
    return _like(np.tanh(value), value)


def ceil(value: Any) -> Any:
    return _like(np.ceil(value), value)


def round(value: Any) -> Any:
    """The nearest integer value as a float, half-way cases to even."""

    return _like(np.rint(value), value)


def trunc(value: Any) -> Any:
    return _like(np.trunc(value), value)


def sign(value: Any) -> Any:
    """1 above zero, -1 below it, and the operand itself for a zero or NaN."""

    return _like(np.sign(value), value)


def fma(left: Any, right: Any, addend: Any) -> Any:
    """`left * right + addend`; fused on the CPU and CUDA, unfused here."""

    return _like(np.add(np.multiply(left, right), addend), left, right, addend)


def rsqrt(value: Any) -> Any:
    return _like(1.0 / np.sqrt(value), value)


def isnan(value: Any) -> Any:
    return _like(np.isnan(value), value)


def isfinite(value: Any) -> Any:
    return _like(np.isfinite(value), value)


def exp(value: Any) -> Any:
    return _like(np.exp(value), value)


def log(value: Any) -> Any:
    return _like(np.log(value), value)


def sqrt(value: Any) -> Any:
    return _like(np.sqrt(value), value)


def floor(value: Any) -> Any:
    return _like(np.floor(value), value)


def abs(value: Any) -> Any:
    return _like(np.abs(value), value)


def dot(left: Any, right: Any) -> Any:
    return np.sum(np.asarray(left) * np.asarray(right))


def cross(left: Any, right: Any) -> Any:
    return _like(np.cross(left, right), left, right)


def normalize(value: Any) -> Any:
    return _like(np.asarray(value) / np.linalg.norm(value), value)


def norm(value: Any) -> Any:
    return np.linalg.norm(value)


def reflect(direction: Any, normal: Any) -> Any:
    return _like(np.asarray(direction) - 2 * np.dot(direction, normal) * np.asarray(normal), direction, normal)


def min(left: Any, right: Any) -> Any:
    return _like(np.minimum(left, right), left, right)


def max(left: Any, right: Any) -> Any:
    return _like(np.maximum(left, right), left, right)


def pow(left: Any, right: Any) -> Any:
    return _like(np.power(left, right), left, right)


def clamp(value: Any, minimum: Any, maximum: Any) -> Any:
    return _like(np.clip(value, minimum, maximum), value, minimum, maximum)


def matmul(left: Any, right: Any) -> Any:
    return np.matmul(left, right)


def any(value: Any) -> Any:
    """Whether any element of a bool or bool Tensor holds; other iterables keep Python's any()."""

    if isinstance(value, (bool, np.bool_, np.ndarray)):
        return bool(np.any(value))
    return builtins.any(value)


def all(value: Any) -> Any:
    """Whether every element of a bool or bool Tensor holds; other iterables keep Python's all()."""

    if isinstance(value, (bool, np.bool_, np.ndarray)):
        return bool(np.all(value))
    return builtins.all(value)


def static(values: range) -> range:
    """Marks a `for` loop over `values` for compile-time expansion; Python iterates `values` unchanged."""

    return values


def select(condition: Any, true_value: Any, false_value: Any) -> Any:
    """`true_value` where `condition` holds, else `false_value`; element by element for a bool Tensor condition."""

    return _like(np.where(condition, true_value, false_value), true_value, false_value)


@overload
def texture_sample(texture: Any, coordinates: Any) -> Any: ...


@overload
def texture_sample(texture: Any, coordinates: Any, lod: Any) -> Any: ...


@overload
def texture_sample(texture: Any, sampler: Any, coordinates: Any) -> Any: ...


@overload
def texture_sample(texture: Any, sampler: Any, coordinates: Any, lod: Any) -> Any: ...


def texture_sample(texture: Any, *arguments: Any) -> Any:
    del texture, arguments
    return _raise_device_only("texture_sample")


def texture_sample_bias(texture: Any, sampler: Any, coordinates: Any, bias: Any) -> Any:
    """Samples with implicit derivatives, offsetting the mip level they select by `bias` levels; fragment only."""
    del texture, sampler, coordinates, bias
    return _raise_device_only("texture_sample_bias")


def texture_size(texture: Any, lod: Any | None = None) -> Any:
    del texture, lod
    return _raise_device_only("texture_size")


def texture_load(texture: Any, coordinates: Any) -> Any:
    del texture, coordinates
    return _raise_device_only("texture_load")


def texture_store(texture: Any, coordinates: Any, value: Any) -> None:
    del texture, coordinates, value
    _raise_device_only("texture_store")


def workgroup_storage(element_type: Any, *, shape: tuple[int, ...]) -> Any:
    del element_type, shape
    return _raise_device_only("workgroup_storage")


def atomic_add(storage: Any, index: int | tuple[int, ...], value: Any) -> Any:
    del storage, index, value
    return _raise_device_only("atomic_add")


def atomic_min(storage: Any, index: int | tuple[int, ...], value: Any) -> Any:
    del storage, index, value
    return _raise_device_only("atomic_min")


def atomic_max(storage: Any, index: int | tuple[int, ...], value: Any) -> Any:
    del storage, index, value
    return _raise_device_only("atomic_max")


def atomic_exchange(storage: Any, index: int | tuple[int, ...], value: Any) -> Any:
    del storage, index, value
    return _raise_device_only("atomic_exchange")


def scatter(storage: Any, index: int | tuple[int, ...], value: Any) -> None:
    """`storage[index] = value` at an index the compiler cannot prove is the invocation's own, such as a destination
    from a scan or a sort. The caller asserts that no two invocations of a launch store to the same element; if two
    do, the element holds one of their values, which one is unspecified. `vernon_dsl.lib.Distinct` counts such
    collisions."""
    del storage, index, value
    _raise_device_only("scatter")


def workgroup_barrier() -> None:
    _raise_device_only("workgroup_barrier")


def storage_barrier() -> None:
    _raise_device_only("storage_barrier")


def workgroup_uniform(value: Any) -> Any:
    """`value`, which the caller asserts every invocation of the workgroup holds alike, so that loops and branches on
    it may contain `workgroup_barrier()`. A value that differs between invocations makes such a barrier undefined."""
    del value
    return _raise_device_only("workgroup_uniform")


# The subgroup operations are reached, like `workgroup_barrier()`, by every invocation of the workgroup under
# workgroup-uniform control flow, and only from kernels whose workgroup holds a multiple of 32 invocations.


def subgroup_size() -> Any:
    """The number of invocations in a subgroup, as u32: 32 on CPU and CUDA, and what the device reports elsewhere."""
    return _raise_device_only("subgroup_size")


def subgroup_lane() -> Any:
    """The invocation's index within its subgroup, as u32."""
    return _raise_device_only("subgroup_lane")


def subgroup_add(value: Any) -> Any:
    """The sum of an i32, u32, f32 or f64 `value` over the subgroup, received by every invocation of it."""
    del value
    return _raise_device_only("subgroup_add")


def subgroup_min(value: Any) -> Any:
    """The least `value` over the subgroup."""
    del value
    return _raise_device_only("subgroup_min")


def subgroup_max(value: Any) -> Any:
    """The greatest `value` over the subgroup."""
    del value
    return _raise_device_only("subgroup_max")


def subgroup_shuffle(value: Any, lane: Any) -> Any:
    """`value` as held by the invocation of the subgroup at `lane`; a lane outside the subgroup gives an unspecified
    value."""
    del value, lane
    return _raise_device_only("subgroup_shuffle")


def subgroup_count(flag: Any) -> Any:
    """The number of invocations of the subgroup whose bool `flag` is set, as u32."""
    del flag
    return _raise_device_only("subgroup_count")


def subgroup_exclusive_count(flag: Any) -> Any:
    """The number of invocations at lower lanes of the subgroup whose bool `flag` is set, as u32: an invocation's slot
    among the flagged ones."""
    del flag
    return _raise_device_only("subgroup_exclusive_count")


def discard_fragment() -> None:
    _raise_device_only("discard_fragment")


def resolution() -> Any:
    return _raise_device_only("resolution")


def fragment_coord() -> Any:
    return _raise_device_only("fragment_coord")


def front_facing() -> Any:
    return _raise_device_only("front_facing")


def vertex_id() -> Any:
    return _raise_device_only("vertex_id")


def instance_id() -> Any:
    return _raise_device_only("instance_id")
