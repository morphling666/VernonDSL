"""Program VJPs against the central-difference Jacobian of their own primal, in f64 on the CPU
([`plans/compiler_correctness.md`](../../plans/compiler_correctness.md) Phase 6).

Each case differentiates one part of the transform the others do not: the scalar rules, structured control flow,
the dynamic tape, helpers and local values, gathers and scatters, asserted scatters, an in-place update, vectors and
matrices, Struct
Storage, workgroup storage and a Module graph. Points stay away from branch switches, kinks and rounding steps.
"""

from __future__ import annotations

import unittest
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import vernon_dsl as vd
from vernon_dsl.testing import check_vjp


@vd.kernel(workgroup_size=(2, 1, 1))
def scalar_rules(
    x: vd.f64,
    y: vd.f64,
    z: vd.f64,
    output: vd.TensorView[vd.f64, (4, 3), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    row = gid[0]
    lane = vd.f64(row + 1)
    output[row, 0] = lane * (
        (x + y) * (x - y) / y
        - z
        + vd.sin(x)
        + vd.cos(y)
        + vd.exp(z)
        + vd.log(x)
        + vd.sqrt(y)
        + vd.acos(z)
        + vd.atan2(y, x)
        + vd.abs(y - z)
        + x**y
    )
    output[row, 1] = (
        vd.tan(x) + vd.asin(z) * lane + vd.atan(y * lane) + vd.tanh(x - y) + vd.fma(x, y, z * lane) + vd.rsqrt(y)
    ) + vd.pow(x, lane)
    steps = vd.floor(x * lane) + vd.ceil(y) + vd.round(z * lane) + vd.trunc(x) + vd.sign(y - z)
    output[row, 2] = (
        vd.min(x, y * lane) + vd.max(z, y) + vd.clamp(x * lane, 0.5, 2.5) + vd.select(x > y, x * z, y) + steps * x
    )


@vd.kernel(workgroup_size=(4, 1, 1))
def domain_shaped(
    x: vd.f64,
    values: vd.TensorView[vd.f64, (4,), vd.read],
    output: vd.TensorView[vd.f64, (1, 1, 4), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    output[0, 0, lane] = values[lane] * values[lane] * x


@vd.kernel(workgroup_size=(4, 1, 1))
def overwrite_loop(
    x: vd.f64,
    values: vd.TensorView[vd.f64, (4,), vd.read],
    output: vd.TensorView[vd.f64, (4,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    for step in range(3):
        output[lane] = vd.sin(values[lane] * x * vd.f64(step + 1))


@vd.kernel(workgroup_size=(4, 1, 1))
def overwrite_accumulation(
    x: vd.f64,
    values: vd.TensorView[vd.f64, (4,), vd.read],
    output: vd.TensorView[vd.f64, (4,), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    vd.atomic_add(output, lane, values[lane] * x)
    output[lane] = vd.sin(values[lane] * x)


@vd.kernel
def control_flow(
    x: vd.f64, y: vd.f64, limit: vd.i32, mode: vd.i32, output: vd.TensorView[vd.f64, (1,), vd.write]
) -> None:
    result = x + y
    index = 0
    while index < limit:
        index += 1
        inner = 0
        while inner < 3:
            inner += 1
            if inner < 2:
                continue
            result = result * x + y
            if mode == 1:
                if index == 2:
                    output[0] = result
                    return
        if mode == 2:
            if index > 2:
                break
    else:
        result += x * y
    output[0] = result


@vd.kernel
def nested_loops(
    x: vd.f64,
    y: vd.f64,
    outer_limit: vd.i32,
    middle_limit: vd.i32,
    inner_limit: vd.i32,
    output: vd.TensorView[vd.f64, (1,), vd.write],
) -> None:
    result = x + y
    for _ in range(outer_limit):
        for middle in range(middle_limit):
            for inner in range(inner_limit):
                if inner < middle:
                    result = result * x + y
                else:
                    result = result + x * y
    output[0] = result


@vd.kernel
def dynamic_tape(x: vd.f64, y: vd.f64, count: vd.i32, output: vd.TensorView[vd.f64, (1,), vd.write]) -> None:
    result = y
    index = 0
    while index < count:
        result = 0.5 * vd.sin(result) * x + y
        index += 1
    output[0] = result * x


@vd.func
def smooth_step(value: vd.f64, width: vd.f64) -> vd.f64:
    scaled = value / width
    return scaled * scaled * (3.0 - 2.0 * scaled)


@vd.kernel(workgroup_size=(4, 1, 1))
def helpers_and_local_values(
    scale: vd.f64,
    output: vd.TensorView[vd.f64, (4,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = vd.i32(gid[0])
    values = vd.tensor.zeros(vd.f64, (8,))
    for i in range(8):
        values = values.at[(i + lane) % 8].set(smooth_step(scale * vd.f64(i + 1), 9.0))
    for i in range(8):
        values = values.at[i].add(values[(i + 1) % 8] * scale)
    output[lane] = values[lane] + smooth_step(values[(lane + 3) % 8], 4.0)


@vd.kernel(workgroup_size=(4, 1, 1))
def gather_and_scatter(
    values: vd.TensorView[vd.f64, (5,), vd.read],
    indices: vd.TensorView[vd.i32, (8,), vd.read],
    weights: vd.TensorView[vd.f64, (8,), vd.read],
    output: vd.TensorView[vd.f64, (8,), vd.write],
    totals: vd.TensorView[vd.f64, (5,), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    a = values[indices[lane]]
    b = values[(indices[lane] + 1) % 5]
    output[lane] = a * b * weights[lane] + vd.exp(a - b)
    vd.atomic_add(totals, indices[lane], a * a * weights[lane])


@vd.kernel(workgroup_size=(4, 1, 1))
def scatter_through_permutation(
    values: vd.TensorView[vd.f64, (8,), vd.read],
    destinations: vd.TensorView[vd.i32, (8,), vd.read],
    output: vd.TensorView[vd.f64, (8,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    vd.scatter(output, destinations[lane], values[lane] * values[lane] + vd.sin(values[lane]))


@vd.kernel(workgroup_size=(4, 1, 1))
def scatter_inside_loop(
    values: vd.TensorView[vd.f64, (8,), vd.read],
    destinations: vd.TensorView[vd.i32, (8,), vd.read],
    output: vd.TensorView[vd.f64, (8,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    total = values[lane]
    for step in range(3):
        total = total * values[(lane + vd.u32(step)) % vd.u32(8)] + 0.25
        if step == destinations[lane] % 3:
            vd.scatter(output, destinations[lane], vd.sin(total))


@vd.kernel(workgroup_size=(4, 1, 1))
def in_place_update(
    state: vd.TensorView[vd.f64, (8,), vd.read_write],
    rate: vd.f64,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    value = state[lane]
    state[lane] = value + rate * vd.sin(value) * value


@vd.kernel
def vector_and_matrix(
    vectors: vd.TensorView[vd.f64, (2, 3), vd.read],
    matrix: vd.TensorView[vd.f64, (3, 3), vd.read],
    output: vd.TensorView[vd.f64, (4,), vd.write],
) -> None:
    a = vd.Vector([vectors[0, 0], vectors[0, 1], vectors[0, 2]])
    b = vd.Vector([vectors[1, 0], vectors[1, 1], vectors[1, 2]])
    m = vd.Matrix(
        [
            [matrix[0, 0], matrix[0, 1], matrix[0, 2]],
            [matrix[1, 0], matrix[1, 1], matrix[1, 2]],
            [matrix[2, 0], matrix[2, 1], matrix[2, 2]],
        ]
    )
    reflected = vd.reflect(a, vd.normalize(b))
    transformed = vd.matmul(m, a)
    output[0] = vd.dot(a, b)
    output[1] = vd.norm(vd.cross(a, b))
    output[2] = reflected.x + reflected.y * reflected.z
    output[3] = transformed.x * transformed.y + vd.dot(vd.matmul(m, transformed), b)


@vd.struct
class Body:
    position: vd.Vector[vd.f64, 2]
    mass: vd.f64
    tag: vd.i32


@vd.kernel(workgroup_size=(3, 1, 1))
def struct_storage(
    bodies: vd.TensorView[Body, (3,), vd.read],
    energy: vd.TensorView[vd.f64, (3,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    body = bodies[lane]
    other = bodies[(lane + 1) % 3]
    offset = body.position - other.position
    energy[lane] = body.mass * other.mass / vd.norm(offset) + body.mass * vd.dot(body.position, body.position)


@vd.kernel(workgroup_size=(4, 1, 1))
def workgroup_reduction(
    values: vd.TensorView[vd.f64, (8,), vd.read],
    output: vd.TensorView[vd.f64, (2,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    local: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    shared = vd.workgroup_storage(vd.f64, shape=(4,))
    shared[local[0]] = values[gid[0]] * values[gid[0]]
    vd.workgroup_barrier()
    if local[0] == 0:
        total = vd.f64(0.0)
        for k in range(4):
            total = total + vd.sin(shared[k]) * shared[(k + 1) % 4]
        output[group[0]] = total


@vd.kernel(workgroup_size=(4, 1, 1))
def neighbors(
    source: vd.TensorView[vd.f64, (8,), vd.read],
    output: vd.TensorView[vd.f64, (8,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    output[lane] = source[lane] * source[(lane + 1) % 8]


@vd.kernel(workgroup_size=(4, 1, 1))
def blend(
    left: vd.TensorView[vd.f64, (8,), vd.read],
    right: vd.TensorView[vd.f64, (8,), vd.read],
    weight: vd.f64,
    output: vd.TensorView[vd.f64, (8,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    lane = gid[0]
    output[lane] = vd.tanh(left[lane] * weight) * right[lane] + left[lane]


@dataclass
class Blended:
    first: vd.TensorStorage
    second: vd.TensorStorage


class BlendGraph(vd.Module):
    """Fans `source` out to two consumers, feeds one storage to both operands of a node, and reuses a kernel whose
    nodes share the scalar `weight`, so its gradient sums both nodes' contributions."""

    def forward(self, source: vd.TensorStorage, weight: vd.f64) -> Blended:
        products = vd.storage.empty_like(source)
        first = vd.storage.empty_like(source)
        second = vd.storage.empty_like(source)
        neighbors(source, products, grid=(2, 1, 1))
        blend(source, products, weight, first, grid=(2, 1, 1))
        blend(first, first, weight, second, grid=(2, 1, 1))
        return Blended(first, second)


Bind = Callable[[Mapping[str, np.ndarray]], tuple[tuple[Any, ...], Callable[[Any], dict[str, np.ndarray]]]]


@dataclass(frozen=True)
class Case:
    """A program, its `wrt` and `outputs`, and `bind`, which turns a point into call arguments and a reader of the
    differentiated outputs. A Kernel case has a grid; a Module owns its launches."""

    program: Any
    wrt: tuple[str, ...]
    outputs: tuple[str, ...]
    bind: Bind
    grid: tuple[int, int, int] | None = None

    def _call(self, program: Any, arguments: tuple[Any, ...]) -> Any:
        return program(*arguments) if self.grid is None else program(*arguments, grid=self.grid)

    def primal(self, point: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        arguments, read = self.bind(point)
        return read(self._call(self.program, arguments))

    def check(self, point: Mapping[str, np.ndarray], **tolerances: float) -> None:
        arguments, read = self.bind(point)
        transform = vd.ad.vjp(self.program, wrt=self.wrt, outputs=self.outputs)
        result, pullback = self._call(transform, arguments)
        expected = self.primal(point)
        for name, value in read(result).items():
            np.testing.assert_array_equal(value, expected[name], err_msg=f"VJP forward of {name!r}")
        check_vjp(self.primal, lambda cotangent: _gradients(pullback(dict(cotangent))), point, **tolerances)


def _gradients(gradients: Mapping[str, Any]) -> dict[str, np.ndarray]:
    flat: dict[str, np.ndarray] = {}
    for name, value in gradients.items():
        array = np.asarray(value.to_numpy() if hasattr(value, "to_numpy") else value)
        if array.dtype.names:
            flat.update({f"{name}.{field}": array[field] for field in array.dtype.names})
        else:
            flat[name] = array
    return flat


def _storage(array: np.ndarray) -> vd.TensorStorage:
    return vd.storage.from_numpy(np.ascontiguousarray(array, dtype=np.float64))


def _outputs(**storages: vd.TensorStorage) -> Callable[[Any], dict[str, np.ndarray]]:
    return lambda _: {name: storage.to_numpy() for name, storage in storages.items()}


def _scalars(kernel: Any, wrt: tuple[str, ...], *fixed: Any, shape: tuple[int, ...] = (1,), grid=(1, 1, 1)) -> Case:
    def bind(point: Mapping[str, np.ndarray]):
        output = vd.storage.zeros(dtype=vd.f64, shape=shape)
        return (*(np.float64(point[name]) for name in wrt), *fixed, output), _outputs(output=output)

    return Case(kernel, wrt, ("output",), bind, grid)


def _point(**values: Any) -> dict[str, np.ndarray]:
    return {name: np.asarray(value, dtype=np.float64) for name, value in values.items()}


class VjpGradientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        vd.init(arch=vd.cpu)

    def test_scalar_rules(self) -> None:
        case = _scalars(scalar_rules, ("x", "y", "z"), shape=(4, 3), grid=(2, 1, 1))
        for x, y, z in ((1.2, 0.7, 0.2), (0.8, 0.3, 0.6)):
            with self.subTest(x=x, y=y, z=z):
                case.check(_point(x=x, y=y, z=z))

    def test_output_shaped_like_the_invocation_domain(self) -> None:
        def bind(point: Mapping[str, np.ndarray]):
            output = vd.storage.zeros(dtype=vd.f64, shape=(1, 1, 4))
            return (np.float64(point["x"]), _storage(point["values"]), output), _outputs(output=output)

        case = Case(domain_shaped, ("x", "values"), ("output",), bind, (1, 1, 1))
        case.check(_point(x=0.7, values=[0.4, -1.1, 0.9, 1.6]))

    def test_overwritten_output(self) -> None:
        def bind(point: Mapping[str, np.ndarray]):
            output = vd.storage.zeros(dtype=vd.f64, shape=(4,))
            return (np.float64(point["x"]), _storage(point["values"]), output), _outputs(output=output)

        for kernel in (overwrite_loop, overwrite_accumulation):
            with self.subTest(kernel=kernel.__name__):
                case = Case(kernel, ("x", "values"), ("output",), bind, (1, 1, 1))
                case.check(_point(x=0.7, values=[0.4, -1.1, 0.9, 0.3]))

    def test_structured_control_flow(self) -> None:
        for limit, mode in ((0, 0), (1, 0), (4, 0), (5, 1), (8, 2)):
            with self.subTest(limit=limit, mode=mode):
                case = _scalars(control_flow, ("x", "y"), np.int32(limit), np.int32(mode))
                case.check(_point(x=0.8, y=0.3))

    def test_nested_loops(self) -> None:
        for limits in ((0, 2, 3), (1, 1, 1), (2, 3, 4)):
            with self.subTest(limits=limits):
                case = _scalars(nested_loops, ("x", "y"), *(np.int32(limit) for limit in limits))
                case.check(_point(x=0.7, y=0.2))

    def test_dynamic_tape(self) -> None:
        for count in (0, 1, 32, 1500):
            with self.subTest(count=count):
                _scalars(dynamic_tape, ("x", "y"), np.int32(count)).check(_point(x=0.9, y=0.4))

    def test_helpers_and_local_values(self) -> None:
        _scalars(helpers_and_local_values, ("scale",), shape=(4,), grid=(1, 1, 1)).check(_point(scale=0.6))

    def test_gathers_and_scatters(self) -> None:
        indices = np.array([0, 3, 3, 1, 4, 0, 2, 3], dtype=np.int32)

        def bind(point: Mapping[str, np.ndarray]):
            output = vd.storage.zeros(dtype=vd.f64, shape=(8,))
            totals = vd.storage.zeros(dtype=vd.f64, shape=(5,))
            arguments = (_storage(point["values"]), vd.storage.from_numpy(indices), _storage(point["weights"]))
            return (*arguments, output, totals), _outputs(output=output, totals=totals)

        case = Case(gather_and_scatter, ("values", "weights"), ("output", "totals"), bind, (2, 1, 1))
        case.check(_point(values=[0.3, -0.5, 0.9, 0.1, -0.2], weights=np.linspace(-1.0, 1.4, 8)))

    def test_asserted_scatters(self) -> None:
        """A loaded destination is reloaded in reverse, also when nothing else needs a tape; a store inside a loop
        carries the adjoint of the loop's value back through earlier iterations, though the loop's result is dead."""
        destinations = np.array([3, 0, 7, 1, 6, 2, 5, 4], dtype=np.int32)

        def bind(point: Mapping[str, np.ndarray]):
            output = vd.storage.zeros(dtype=vd.f64, shape=(8,))
            arguments = (_storage(point["values"]), vd.storage.from_numpy(destinations), output)
            return arguments, _outputs(output=output)

        for kernel in (scatter_through_permutation, scatter_inside_loop):
            with self.subTest(kernel=kernel.__name__):
                Case(kernel, ("values",), ("output",), bind, (2, 1, 1)).check(_point(values=np.linspace(-1.0, 1.2, 8)))

    def test_in_place_update(self) -> None:
        def bind(point: Mapping[str, np.ndarray]):
            state = _storage(point["state"])
            return (state, np.float64(point["rate"])), _outputs(state=state)

        case = Case(in_place_update, ("state", "rate"), ("state",), bind, (2, 1, 1))
        case.check(_point(state=np.linspace(-1.5, 2.0, 8), rate=0.35))

    def test_vectors_and_matrices(self) -> None:
        def bind(point: Mapping[str, np.ndarray]):
            output = vd.storage.zeros(dtype=vd.f64, shape=(4,))
            return (_storage(point["vectors"]), _storage(point["matrix"]), output), _outputs(output=output)

        rng = np.random.default_rng(7)
        case = Case(vector_and_matrix, ("vectors", "matrix"), ("output",), bind, (1, 1, 1))
        case.check(_point(vectors=rng.uniform(-1.0, 1.0, (2, 3)), matrix=rng.uniform(-1.0, 1.0, (3, 3))))

    def test_struct_storage(self) -> None:
        def bind(point: Mapping[str, np.ndarray]):
            bodies = vd.storage.zeros(dtype=Body, shape=(3,))
            records = bodies.to_numpy()
            records["position"] = point["bodies.position"]
            records["mass"] = point["bodies.mass"]
            records["tag"] = (5, 6, 7)
            bodies.copy_from_numpy(records)
            energy = vd.storage.zeros(dtype=vd.f64, shape=(3,))
            return (bodies, energy), _outputs(energy=energy)

        case = Case(struct_storage, ("bodies",), ("energy",), bind, (1, 1, 1))
        case.check(
            _point(**{"bodies.position": [[0.1, 0.4], [1.2, -0.3], [-0.6, 0.9]], "bodies.mass": [1.5, 0.7, 2.2]})
        )

    def test_workgroup_storage(self) -> None:
        def bind(point: Mapping[str, np.ndarray]):
            output = vd.storage.zeros(dtype=vd.f64, shape=(2,))
            return (_storage(point["values"]), output), _outputs(output=output)

        case = Case(workgroup_reduction, ("values",), ("output",), bind, (2, 1, 1))
        case.check(_point(values=np.linspace(-1.2, 1.1, 8)))

    def test_module_graph(self) -> None:
        def bind(point: Mapping[str, np.ndarray]):
            read = lambda result: {"first": result.first.to_numpy(), "second": result.second.to_numpy()}  # noqa: E731
            arguments = (_storage(point["source"]), np.float64(point["weight"]))
            return arguments, read

        case = Case(BlendGraph(), ("source", "weight"), ("first", "second"), bind)
        case.check(_point(source=np.linspace(-0.9, 1.3, 8), weight=0.8))


if __name__ == "__main__":
    unittest.main()
