from __future__ import annotations

import sys


def main() -> None:
    sys.path[:0] = [sys.argv[1], sys.argv[2]]

    import numpy as np
    import vernon_dsl as vd  # pyright: ignore[reportMissingImports]
    from autodiff_structured_scalar_asset import (  # pyright: ignore[reportMissingImports]
        asset,
        boundary_division_program,
        boundary_power_program,
        boundary_unary_program,
        dynamic_program,
        half_program,
    )

    vd.init(arch=vd.cpu)

    def run(program, *arguments, dtype=vd.f32, grid=(1, 1, 1), objective_shape=(1,)):
        objective = vd.storage.zeros(dtype=dtype, shape=objective_shape)
        result, pullback = program(*arguments, objective, grid=grid)
        assert result is None
        output = objective.to_numpy()
        return (output.flat[0] if objective_shape == (1,) else output), pullback

    def lane_output_shape(grid=(1, 1, 1)) -> tuple[int, int, int]:
        grid_x, grid_y, grid_z = grid
        return (grid_z * 1, grid_y * 3, grid_x * 2)

    def scalar_cotangent(value) -> np.ndarray:
        return np.asarray([value], dtype=np.float32)

    def cooperative_scalar_cotangent(value, grid=(1, 1, 1)) -> np.ndarray:
        return np.full(lane_output_shape(grid), value, dtype=np.float32)

    def reference(x: float, y: float, z: float) -> float:
        linear = x + y
        difference = x - y
        return float(
            linear * difference / y
            - z
            + np.sin(x)
            + np.cos(y)
            + np.exp(z)
            + np.log(x)
            + np.sqrt(y)
            + np.arccos(z)
            + np.arctan2(y, x)
            + np.abs(y - z)
            + x**y
        )

    def analytic_gradients(x: float, y: float, z: float) -> dict[str, float]:
        radius = x * x + y * y
        return {
            "x": 2 * x / y + np.cos(x) + 1 / x - y / radius + y * x ** (y - 1),
            "y": -(x * x) / (y * y) - 1 - np.sin(y) + 0.5 / np.sqrt(y) + x / radius + np.sign(y - z) + x**y * np.log(x),
            "z": -1 + np.exp(z) - 1 / np.sqrt(1 - z * z) - np.sign(y - z),
        }

    gradient_tolerance = {"rtol": 1.0e-4, "atol": 1.0e-5}
    rng = np.random.default_rng(0xAD2026)
    for x, y, z in ((1.2, 0.7, 0.2), (0.8, 0.3, 0.6)):
        expected = analytic_gradients(x, y, z)
        output, pullback = run(
            asset.program,
            np.float32(x),
            np.float32(y),
            np.float32(z),
            grid=(1, 1, 1),
            objective_shape=lane_output_shape(),
        )
        np.testing.assert_allclose(output, np.float32(reference(x, y, z)), rtol=2.0e-5, atol=2.0e-5)

        gradients = pullback(cooperative_scalar_cotangent(1.0))
        assert set(gradients) == {"x", "y", "z"}
        for name in expected:
            np.testing.assert_allclose(gradients[name], 6.0 * expected[name], **gradient_tolerance)

        seed = np.float32(rng.uniform(-2.0, 2.0))
        reused = pullback(cooperative_scalar_cotangent(seed))
        for name in expected:
            np.testing.assert_allclose(reused[name], 6.0 * seed * expected[name], **gradient_tolerance)

    def assert_scalar_classification(actual: object, expected: float) -> None:
        value = float(np.asarray(actual))
        if np.isnan(expected):
            assert np.isnan(value), value
        elif np.isinf(expected):
            assert np.isinf(value), value
            assert np.signbit(value) == np.signbit(expected), value
        else:
            np.testing.assert_allclose(value, expected, rtol=5.0e-5, atol=2.0e-6)

    unary_boundaries = (
        (0.0, 0, -np.inf, np.inf),
        (-1.0, 0, np.nan, -1.0),
        (0.0, 1, 0.0, np.inf),
        (-1.0, 1, np.nan, np.nan),
        (1.0, 2, 0.0, -np.inf),
        (1.01, 2, np.nan, np.nan),
        (0.0, 3, 0.0, 0.0),
        (-0.0, 3, 0.0, 0.0),
    )
    boundary_seed = np.float32(-1.5)
    for x, mode, expected_output, expected_gradient in (
        (1.0e-4, 0, float(np.log(np.float32(1.0e-4))), 1.0e4),
        (1.0e-4, 1, 1.0e-2, 50.0),
        (0.9999, 2, float(np.arccos(np.float32(0.9999))), -1.0 / np.sqrt(1.0 - np.float32(0.9999) ** 2)),
        (1.0e-7, 3, 1.0e-7, 1.0),
        (-1.0e-7, 3, 1.0e-7, -1.0),
    ):
        boundary_output, boundary_pullback = run(
            boundary_unary_program,
            np.float32(x),
            np.int32(mode),
            grid=(1, 1, 1),
        )
        assert_scalar_classification(boundary_output, expected_output)
        assert_scalar_classification(boundary_pullback()["x"], float(expected_gradient))
        assert_scalar_classification(
            boundary_pullback(scalar_cotangent(boundary_seed))["x"],
            float(boundary_seed) * float(expected_gradient),
        )

    for x, mode, expected_output, expected_gradient in unary_boundaries:
        boundary_output, boundary_pullback = run(
            boundary_unary_program,
            np.float32(x),
            np.int32(mode),
            grid=(1, 1, 1),
        )
        assert_scalar_classification(boundary_output, expected_output)
        assert_scalar_classification(boundary_pullback()["x"], expected_gradient)
        assert_scalar_classification(
            boundary_pullback(scalar_cotangent(boundary_seed))["x"],
            float(boundary_seed) * expected_gradient,
        )

    division_output, division_pullback = run(
        boundary_division_program,
        np.float32(2.0),
        np.float32(0.0),
        grid=(1, 1, 1),
    )
    assert_scalar_classification(division_output, np.inf)
    assert_scalar_classification(division_pullback()["x"], np.inf)
    assert_scalar_classification(division_pullback()["y"], -np.inf)
    division_seeded = division_pullback(scalar_cotangent(boundary_seed))
    assert_scalar_classification(division_seeded["x"], -np.inf)
    assert_scalar_classification(division_seeded["y"], np.inf)

    for base, exponent, expected_output, expected_base, expected_exponent in (
        (-2.0, 3.0, -8.0, 12.0, np.nan),
        (-2.0, 0.5, np.nan, np.nan, np.nan),
        (0.0, 2.0, 0.0, 0.0, np.nan),
    ):
        power_output, power_pullback = run(
            boundary_power_program,
            np.float32(base),
            np.float32(exponent),
            grid=(1, 1, 1),
        )
        assert_scalar_classification(power_output, expected_output)
        power_gradients = power_pullback()
        assert_scalar_classification(power_gradients["base"], expected_base)
        assert_scalar_classification(power_gradients["exponent"], expected_exponent)
        seeded_power_gradients = power_pullback(scalar_cotangent(boundary_seed))
        assert_scalar_classification(seeded_power_gradients["base"], float(boundary_seed) * expected_base)
        assert_scalar_classification(seeded_power_gradients["exponent"], float(boundary_seed) * expected_exponent)

    del pullback
    vd.init(arch=vd.cpu)
    output, _ = run(
        asset.program,
        np.float32(1.2),
        np.float32(0.7),
        np.float32(0.2),
        grid=(1, 1, 1),
        objective_shape=lane_output_shape(),
    )
    np.testing.assert_allclose(output, np.float32(reference(1.2, 0.7, 0.2)), rtol=2.0e-5, atol=2.0e-5)

    expected = analytic_gradients(1.2, 0.7, 0.2)
    output, pullback = run(
        asset.program,
        np.float32(1.2),
        np.float32(0.7),
        np.float32(0.2),
        grid=(2, 1, 1),
        objective_shape=lane_output_shape((2, 1, 1)),
    )
    np.testing.assert_allclose(output, np.float32(reference(1.2, 0.7, 0.2)), rtol=2.0e-5, atol=2.0e-5)
    gradients = pullback(
        cooperative_scalar_cotangent(
            np.arange(1.0, 13.0, dtype=np.float32).reshape(1, 3, 4),
            grid=(2, 1, 1),
        )
    )
    for name in expected:
        np.testing.assert_allclose(gradients[name], 78.0 * expected[name], **gradient_tolerance)

    half_output, half_pullback = run(
        half_program,
        np.float16(1.5),
        np.float16(0.25),
        dtype=vd.f16,
        grid=(1, 1, 1),
    )
    np.testing.assert_array_equal(half_output, np.float16(1.875))
    half_gradients = half_pullback()
    np.testing.assert_array_equal(half_gradients["x"], np.float32(1.25))
    np.testing.assert_array_equal(half_gradients["y"], np.float32(1.5))

    for count in (0, 1, 32, 1500):
        dynamic_output, dynamic_pullback = run(
            dynamic_program,
            np.float32(1.25),
            np.int32(count),
            grid=(1, 1, 1),
        )
        expected_scale = np.float32(1 + 2 * count)
        np.testing.assert_array_equal(dynamic_output, expected_scale * np.float32(1.25))
        np.testing.assert_array_equal(dynamic_pullback()["x"], expected_scale)
        np.testing.assert_array_equal(dynamic_pullback(scalar_cotangent(2))["x"], 2 * expected_scale)

    mutable_x = np.array(1.25, dtype=np.float32)
    _, stable_pullback = run(dynamic_program, mutable_x, np.int32(1), grid=(1, 1, 1))
    mutable_x[...] = np.float32(100)
    np.testing.assert_array_equal(stable_pullback()["x"], np.float32(3))

    assert not hasattr(asset.program, "_direct_runtime")

    vd.Kernel.clear_cache()
    output, _ = run(
        asset.program,
        np.float32(1.2),
        np.float32(0.7),
        np.float32(0.2),
        grid=(1, 1, 1),
        objective_shape=lane_output_shape(),
    )
    np.testing.assert_allclose(output, np.float32(reference(1.2, 0.7, 0.2)), rtol=2.0e-5, atol=2.0e-5)


if __name__ == "__main__":
    main()
