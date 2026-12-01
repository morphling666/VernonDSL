"""Differential execution: a kernel's storage after a dispatch on the active backend must match the reference
interpreter's ([`plans/compiler_correctness.md`](../../plans/compiler_correctness.md) Phases 2 and 3)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from vernon_dsl.testing import EXACT, Tolerance, first_mismatch, metamorphic, run_kernel
from vernon_dsl.testing.differential import reference_mismatch


def assert_matches_reference(
    kernel: Any,
    *arguments: Any,
    grid: tuple[int, int, int] | None = None,
    specializations: Mapping[Any, object] | None = None,
    tolerance: Tolerance = EXACT,
) -> dict[str, np.ndarray]:
    """Dispatches `kernel` on the active backend with every NumPy array argument uploaded as storage, and raises
    AssertionError naming the storage and element where the result leaves the reference's. Returns the reference's
    storage contents so a test can also pin a property the reference cannot know, such as an expected value."""
    expected, mismatch = reference_mismatch(
        kernel, *arguments, grid=grid, specializations=specializations, tolerance=tolerance
    )
    if mismatch is not None:
        raise AssertionError(f"{getattr(kernel, '__name__', kernel)}: {mismatch}")
    return expected


def assert_rewrite_keeps_results(
    kernel: Any,
    rewrite: metamorphic.Rewrite,
    *arguments: Any,
    grid: tuple[int, int, int],
    directory: Path,
) -> bool:
    """Rewrites `kernel`'s module and asserts that the variant's reference results equal the original's and that the
    active backend reproduces them. False when the rewrite finds no site in the module."""
    variant = rewrite(metamorphic.kernel_module(kernel))
    if variant is None:
        return False
    entry = metamorphic.load_variant(variant, kernel.__name__, directory)
    expected = run_kernel(kernel, *arguments, grid=grid)
    rewritten = assert_matches_reference(
        entry, *arguments, *metamorphic.unused_arguments(variant, kernel.__name__), grid=grid
    )
    for name, values in expected.items():
        mismatch = first_mismatch(rewritten[name], values)
        if mismatch is not None:
            raise AssertionError(f"{kernel.__name__}: the rewritten kernel's reference {name} {mismatch}")
    return True
