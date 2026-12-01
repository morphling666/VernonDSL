"""Differential execution: a kernel's storage after a dispatch on the active backend against the reference
interpreter's ([`plans/compiler_correctness.md`](../../../plans/compiler_correctness.md) Phase 2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .reference import EXACT, Tolerance, first_mismatch, run_kernel


def reference_mismatch(
    kernel: Any,
    *arguments: Any,
    grid: tuple[int, int, int] | None = None,
    specializations: Mapping[Any, object] | None = None,
    tolerance: Tolerance = EXACT,
) -> tuple[dict[str, np.ndarray], str | None]:
    """Dispatches `kernel` on the active backend with every NumPy array argument uploaded as storage. Returns the
    reference's storage contents by name, and the first storage element where the backend leaves them, or None."""
    from .. import storage

    expected = run_kernel(kernel, *arguments, grid=grid, specializations=specializations)
    storages = [storage.from_numpy(argument) for argument in arguments if isinstance(argument, np.ndarray)]
    if len(storages) != len(expected):
        raise ValueError(f"pass every one of the {len(expected)} storage arguments as a NumPy array")
    uploaded = iter(storages)
    kernel(
        *(next(uploaded) if isinstance(argument, np.ndarray) else argument for argument in arguments),
        grid=grid,
        specializations=specializations,
    )
    for (name, reference), uploaded_storage in zip(expected.items(), storages, strict=True):
        mismatch = first_mismatch(uploaded_storage.to_numpy(), reference, tolerance)
        if mismatch is not None:
            return expected, f"{name} {mismatch}"
    return expected, None
