"""A finite-difference oracle for VJPs ([`plans/compiler_correctness.md`](../../../plans/compiler_correctness.md)
Phase 6).

`check_vjp` builds the Jacobian of the program's own forward by central differences, one input coordinate at a time,
and requires every pullback of a random output cotangent `u` to equal `J^T u`. Over the full basis that is the
dot-product identity `<u, J v> = <J^T u, v>` for every direction `v`, and the input coordinate a wrong rule reaches is
named in the failure. Nothing here models the program, so a derivative rule cannot agree with itself by construction.

The forward must run in f64: a central difference with step `h` is off by about `h^2 |f'''|` plus `eps / h`, so the
default step agrees with the derivative to about 1e-9 at a smooth point. Callers evaluate away from branch switches,
kinks and rounding steps, where the derivative the contract defines is not the difference quotient.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

Forward = Callable[[Mapping[str, np.ndarray]], Mapping[str, np.ndarray]]
"""Runs the primal at a point, keyed by `wrt` path, and returns the differentiated outputs, keyed by output path."""

Pullback = Callable[[Mapping[str, np.ndarray]], Mapping[str, np.ndarray]]
"""Applies the pullback of the forward run at the checked point to output cotangents and returns `wrt` gradients."""


def central_difference_jacobian(
    forward: Forward, point: Mapping[str, np.ndarray], *, step: float = 1.0e-6
) -> dict[tuple[str, str], np.ndarray]:
    """The Jacobian blocks `d output / d input`, each of shape `output.shape + input.shape`.

    The step is relative to each coordinate's magnitude, at least `step`, so large and small inputs keep the same
    balance of truncation and rounding error.
    """

    base = {name: np.asarray(value, dtype=np.float64) for name, value in point.items()}
    outputs = {name: np.asarray(value, dtype=np.float64) for name, value in forward(base).items()}
    blocks = {
        (output, name): np.zeros(value.shape + base[name].shape, dtype=np.float64)
        for output, value in outputs.items()
        for name in base
    }
    for name, value in base.items():
        for index in np.ndindex(value.shape):
            delta = step * max(1.0, abs(float(value[index])))
            shifted = []
            for sign in (1.0, -1.0):
                moved = {key: array.copy() for key, array in base.items()}
                moved[name][index] += sign * delta
                shifted.append(forward(moved))
            for output in outputs:
                difference = np.asarray(shifted[0][output], np.float64) - np.asarray(shifted[1][output], np.float64)
                blocks[(output, name)][(Ellipsis, *index)] = difference / (2.0 * delta)
    return blocks


def check_vjp(
    forward: Forward,
    pullback: Pullback,
    point: Mapping[str, np.ndarray],
    *,
    cotangents: int = 3,
    seed: int = 0,
    step: float = 1.0e-6,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
) -> None:
    """Assert `pullback(u) == J^T u` for `cotangents` random standard-normal `u`, `J` from `forward` around `point`.

    `pullback` is applied repeatedly to one forward run, so the check also covers its reuse. The absolute tolerance
    scales with the largest expected component, as the difference quotient's error does.
    """

    blocks = central_difference_jacobian(forward, point, step=step)
    output_shapes = {
        output: block.shape[: block.ndim - np.ndim(point[name])] for (output, name), block in blocks.items()
    }
    rng = np.random.default_rng(seed)
    for sample in range(cotangents):
        cotangent = {output: rng.standard_normal(shape) for output, shape in output_shapes.items()}
        gradients = pullback(cotangent)
        for name, value in point.items():
            expected = sum(
                np.tensordot(cotangent[output], blocks[(output, name)], axes=len(shape))
                for output, shape in output_shapes.items()
            )
            actual = np.asarray(gradients[name], dtype=np.float64).reshape(np.shape(value))
            scale = max(1.0, float(np.max(np.abs(expected), initial=0.0)))
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=rtol,
                atol=atol * scale,
                err_msg=f"gradient of {name!r} for cotangent sample {sample}",
            )


__all__ = ["Forward", "Pullback", "central_difference_jacobian", "check_vjp"]
