"""Oracles for testing the compiler: what a kernel must compute, decided without compiling it, and in
`metamorphic`, source rewrites that must not change it. `check_vjp` checks a pullback against central differences
of its own primal."""

from .gradients import central_difference_jacobian, check_vjp
from .reference import (
    ARITHMETIC,
    EXACT,
    TRANSCENDENTAL,
    ReferenceUnsupported,
    ReferenceViolation,
    Tolerance,
    first_mismatch,
    run_kernel,
)

__all__ = [
    "ARITHMETIC",
    "EXACT",
    "TRANSCENDENTAL",
    "ReferenceUnsupported",
    "ReferenceViolation",
    "Tolerance",
    "central_difference_jacobian",
    "check_vjp",
    "first_mismatch",
    "run_kernel",
]
