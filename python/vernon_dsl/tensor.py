"""Tensor Value constructors: `vd.tensor.zeros(T, shape)`, `vd.tensor.full(T, shape, value)`, `vd.tensor.eye(T, n)`.

Each builds an immutable Tensor Value, in device code and in Python mode alike. Storage is allocated by `vd.storage`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .types import Tensor


def zeros(element_type: Any, shape: int | tuple[int, ...]) -> Any:
    """The Tensor of `element_type` and `shape` whose elements are all zero."""

    return Tensor._result(np.zeros(shape, dtype=np.dtype(element_type)))


def full(element_type: Any, shape: int | tuple[int, ...], value: Any) -> Any:
    """The Tensor of `element_type` and `shape` whose elements are all `value`."""

    return Tensor._result(np.full(shape, value, dtype=np.dtype(element_type)))


def eye(element_type: Any, size: int) -> Any:
    """The `size` x `size` identity Tensor of `element_type`."""

    return Tensor._result(np.eye(size, dtype=np.dtype(element_type)))


__all__ = ["eye", "full", "zeros"]
