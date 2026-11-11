from __future__ import annotations

import importlib.util
import runpy
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Annotated
from unittest import mock

import numpy as np
import vernon_dsl as vd
from aggregate_vertex_shader import (
    AggregateVertexPayload,
    ComplexAggregateVertex,
    copy_complex_aggregate_tensor_view,
    inspect_multidimensional_aggregate_tensor_value,
)
from backend_test_matrix import (
    BackendRequirements,
    BackendRow,
    backend_matrix_test,
    expand_backend_matrix_tests,
)
from language_contract_cases import case_by_id
from language_contract_runner import contract_oracle
from language_contract_traceability import covers_case
from vernon_dsl.host_values import host_abi_layout

from python.tests.compiler_test_support import compile_kernel_artifact


def _load_fractal() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "examples" / "fractal.py"
    spec = importlib.util.spec_from_file_location("vernon_test_fractal", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load test module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fractal = _load_fractal()


@vd.kernel(workgroup_size=(1, 1, 1))
def rank_zero_round_trip(
    value: vd.TensorView[vd.f32, (), vd.read_write],
) -> None:
    value[()] = value[()] * 2.0


@vd.kernel(workgroup_size=(4, 2, 1))
def tensor_operators(
    output: vd.TensorView[vd.f32, (vd.dyn, vd.dyn, vd.dyn), vd.write],
    left: vd.TensorView[vd.f32, (vd.dyn, vd.dyn, vd.dyn), vd.read],
    right: vd.TensorView[vd.f32, (vd.dyn, vd.dyn, vd.dyn), vd.read],
    scale: vd.f32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    y = gid[1]
    z = gid[2]
    output[z, y, x] = ((left[z, y, x] + right[z, y, x]) * scale - right[z, y, x]) / scale


@vd.kernel(workgroup_size=(8, 1, 1))
def bitwise_operators(
    signed: vd.TensorView[vd.i32, (vd.dyn, 2), vd.read],
    unsigned: vd.TensorView[vd.u32, (vd.dyn, 2), vd.read],
    signed_out: vd.TensorView[vd.i32, (vd.dyn, 6), vd.write],
    unsigned_out: vd.TensorView[vd.u32, (vd.dyn, 4), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    a = signed[i, 0]
    b = signed[i, 1]
    signed_out[i, 0] = a & b
    signed_out[i, 1] = a | b
    signed_out[i, 2] = a ^ b
    signed_out[i, 3] = ~a
    signed_out[i, 4] = a << b
    signed_out[i, 5] = a >> b
    x = unsigned[i, 0]
    y = unsigned[i, 1]
    unsigned_out[i, 0] = x << y
    unsigned_out[i, 1] = x >> y
    unsigned_out[i, 2] = ~x
    mixed = x
    mixed ^= mixed >> 3
    unsigned_out[i, 3] = mixed


@vd.kernel(workgroup_size=(8, 1, 1))
def vector_while(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    phase: vd.f32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    c = vd.Vector([-0.8, vd.cos(phase) * 0.2])
    z = vd.Vector([vd.f32(x) * 0.01, 0.1])
    iterations = 0
    running = vd.norm(z) < 20.0
    while running:
        z = (
            vd.Vector(
                [
                    z[0] * z[0] - z[1] * z[1],
                    z[1] * z[0] * 2.0,
                ]
            )
            + c
        )
        iterations += 1
        running = vd.norm(z) < 20.0
        if iterations >= 8:
            running = False
    output[x] = vd.f32(iterations)


def vector_while_reference(phase: float, count: int) -> np.ndarray:
    result = np.empty(count, dtype=np.float32)
    c = np.array([-0.8, np.cos(np.float32(phase)) * 0.2], dtype=np.float32)
    for x in range(count):
        z = np.array([np.float32(x) * 0.01, 0.1], dtype=np.float32)
        iterations = 0
        while np.linalg.norm(z) < 20.0 and iterations < 8:
            z = np.array([z[0] * z[0] - z[1] * z[1], z[1] * z[0] * 2.0], dtype=np.float32) + c
            iterations += 1
        result[x] = iterations
    return result


@vd.kernel(workgroup_size=(2, 2, 2))
def storage_texture_round_trip(
    image: vd.Texture["3d", vd.rgba32_float, vd.read_write],  # noqa: F722
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    coordinate = vd.Vector([vd.i32(gid[0]), vd.i32(gid[1]), vd.i32(gid[2])])
    value = vd.texture_load(image, coordinate)
    vd.texture_store(image, coordinate, value + vd.Vector([1.0, 2.0, 3.0, 4.0]))


class StorageTextureRoundTrip(vd.Module):
    def forward(
        self,
        image: vd.Texture["3d", vd.rgba32_float, vd.read_write],  # noqa: F722
    ) -> vd.Texture["3d", vd.rgba32_float, vd.read_write]:  # noqa: F722
        storage_texture_round_trip(image, grid=(2, 2, 1))
        return image


@vd.kernel(workgroup_size=(4, 1, 1))
def read_only_storage_texture(
    image: vd.Texture["2d", vd.rgba32_float, vd.read],  # noqa: F722
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    texel = vd.texture_load(image, vd.Vector([vd.i32(gid[0]), vd.i32(0)]))
    output[gid[0]] = texel[0] + texel[3]


@vd.kernel(workgroup_size=(4, 1, 1))
def compute_texture_sample(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    image: vd.Texture["2d", vd.f32],  # noqa: F722
    image_sampler: vd.Sampler,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    u = (vd.f32(gid[0]) + 0.5) / 4.0 + (0.5 if gid[0] == 3 else 0.0)
    output[gid[0]] = vd.texture_sample(image, image_sampler, vd.Vector([u, 0.5]), 0.0)[0]


@vd.struct(shared=True)
class SampleCoordinate:
    u: vd.f32
    scale: vd.f32


@vd.kernel(workgroup_size=(4, 1, 1))
def compute_texture_sample_after_records(
    coordinates: vd.TensorView[SampleCoordinate, (vd.dyn,), vd.read],
    image: vd.Texture["2d", vd.f32],  # noqa: F722
    image_sampler: vd.Sampler,
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    coordinate = coordinates[gid[0]]
    texel = vd.texture_sample(image, image_sampler, vd.Vector([coordinate.u, 0.5]), 0.0)
    output[gid[0]] = texel[0] * coordinate.scale


@vd.kernel(workgroup_size=(2, 1, 1))
def matrix_vector(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    matrix = vd.Matrix([[1.0, 2.0], [3.0, 4.0]])
    value = vd.matmul(matrix, vd.Vector([5.0, 6.0]))
    output[x] = value[x]


@vd.kernel(workgroup_size=(4, 1, 1))
def multi_group_objective(
    scale: vd.f32,
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    output[gid[0]] = scale * vd.f32(gid[0])


multi_group_objective_vjp = vd.ad.vjp(multi_group_objective, wrt=("scale",), outputs=("output",))


@vd.kernel(workgroup_size=(4, 1, 1))
def multi_group_storage_objective(
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    index = gid[0]
    output[index] = values[index] * values[index]


multi_group_storage_objective_vjp = vd.ad.vjp(
    multi_group_storage_objective,
    wrt=("values",),
    outputs=("output",),
)


@vd.kernel(workgroup_size=(4, 1, 1))
def cooperative_shared_objective(
    scale: vd.f32,
    carriers: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
) -> None:
    shared = vd.workgroup_storage(vd.f32, shape=(1,))
    if lane_id[0] == 0:
        shared[0] = scale
    vd.workgroup_barrier()
    output[gid[0]] = shared[0] * carriers[gid[0]]


cooperative_shared_objective_vjp = vd.ad.vjp(
    cooperative_shared_objective,
    wrt=("scale",),
    outputs=("output",),
)


@vd.kernel(workgroup_size=(8, 1, 1))
def floating_power(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    exponent: vd.f32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    output[x] = values[x] ** 2.5 + values[x] ** exponent


@vd.kernel(workgroup_size=(1, 1, 1))
def copy_tensor_view(
    output: vd.TensorView[vd.f32, (vd.dyn, vd.dyn), vd.read_write],
    source: vd.TensorView[vd.f32, (vd.dyn, vd.dyn), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    output[gid[1], gid[0]] = source[gid[1], gid[0]]


@vd.kernel(workgroup_size=(4, 1, 1))
def short_circuit_boolean(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    left: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    right: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    if left[x] > 0 and right[x] > 0:
        output[x] = 1
    else:
        output[x] = 0


@vd.kernel(workgroup_size=(4, 1, 1))
def conditional_select(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    left: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    right: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    output[x] = left[x] if x % 2 == 0 else right[x]


@vd.kernel(workgroup_size=(4, 1, 1))
def unsigned_comparisons(
    output: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    left: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    right: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    base = x * vd.u32(6)
    output[base] = vd.u32(1) if left[x] < right[x] else vd.u32(0)
    output[base + vd.u32(1)] = vd.u32(1) if left[x] <= right[x] else vd.u32(0)
    output[base + vd.u32(2)] = vd.u32(1) if left[x] > right[x] else vd.u32(0)
    output[base + vd.u32(3)] = vd.u32(1) if left[x] >= right[x] else vd.u32(0)
    output[base + vd.u32(4)] = vd.u32(1) if left[x] == right[x] else vd.u32(0)
    output[base + vd.u32(5)] = vd.u32(1) if left[x] != right[x] else vd.u32(0)


@vd.kernel(workgroup_size=(4, 1, 1))
def unsigned_multiply_overflow_checks(
    output: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    counts: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    strides: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    count = counts[x] if counts[x] != vd.u32(0) else vd.u32(1)
    stride = strides[x]
    output[x * vd.u32(2)] = vd.u32(1) if (count * stride) // count == stride else vd.u32(0)
    output[x * vd.u32(2) + vd.u32(1)] = vd.u32(1) if stride <= vd.u32(4294967295) // count else vd.u32(0)


@vd.kernel(workgroup_size=(4, 1, 1))
def signed_multiply_overflow_check(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    counts: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    strides: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    count = counts[x] if counts[x] != 0 else 1
    stride = strides[x]
    output[x] = 1 if (count * stride) // count == stride else 0


@vd.kernel(workgroup_size=(4, 1, 1))
def signed_floor_division(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    dividends: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    divisors: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    remainder = dividends[x]
    remainder %= divisors[x]
    output[x * vd.u32(2)] = dividends[x] // divisors[x]
    output[x * vd.u32(2) + vd.u32(1)] = remainder


@vd.kernel(workgroup_size=(4, 1, 1))
def floored_float_remainder(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    dividends: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    divisors: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    output[x] = dividends[x] % divisors[x]


@vd.func
def sum_odds_until_break(limit: vd.i32) -> vd.i32:
    index = 0
    total = 0
    while index < limit:
        index += 1
        if index % 2 == 0:
            continue
        if index > 7:
            break
        total += index
    return total


@vd.kernel
def loop_control(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    limit: vd.i32,
) -> None:
    output[0] = sum_odds_until_break(limit)


@vd.kernel
def bool_after_break(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    limit: vd.i32,
) -> None:
    total = 0
    for i in range(8):
        if i == limit:
            break
        odd = i % 2 == 1
        if odd:
            total += i
    output[0] = total


@vd.func
def nested_loop_control_value() -> vd.i32:
    outer = 0
    total = 0
    while outer < 3:
        outer += 1
        inner = 0
        while inner < 5:
            inner += 1
            if inner == 2:
                break
            total += 10
        if outer == 2:
            continue
        total += 1
    return total


@vd.kernel
def nested_loop_control(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
) -> None:
    output[0] = nested_loop_control_value()


@vd.func
def early_return_from_loop(limit: vd.i32) -> vd.i32:
    index = 0
    while index < limit:
        index += 1
        if index == 3:
            return index * 10
    return -1


@vd.kernel
def loop_early_return(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    source: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
) -> None:
    output[0] = early_return_from_loop(source[0])


@vd.func
def dynamic_range_sum(start: vd.i32, stop: vd.i32, step: vd.i32) -> vd.i32:
    total = 0
    for index in range(start, stop, step):
        total += index
    return total


@vd.kernel
def dynamic_range(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    controls: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
) -> None:
    output[0] = dynamic_range_sum(controls[0], controls[1], controls[2])


@vd.kernel
def range_i32_expressions(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    controls: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
) -> None:
    width = controls[0]
    for index in range(width):
        if index % 2 == 0:
            output[index] = index + 1
        else:
            output[index] = width - index


@vd.func
def signed_literal_step_range_sum(
    start: vd.i32,
    stop: vd.i32,
    direction: vd.i32,
) -> vd.i32:
    total = 0
    if direction > 0:
        for index in range(start, stop, 2):
            total += index
    else:
        for index in range(start, stop, -3):
            total += index
    return total


@vd.kernel
def signed_literal_step_range(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    controls: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
) -> None:
    output[0] = signed_literal_step_range_sum(controls[0], controls[1], controls[2])


@vd.func
def range_loop_control_value(stop: vd.i32) -> vd.i32:
    total = 0
    for index in range(0, stop):
        value = vd.i32(index)
        if value == 2:
            continue
        if value == 6:
            break
        total += value
    return total


@vd.func
def range_early_return_value(stop: vd.i32) -> vd.i32:
    for index in range(0, stop):
        value = vd.i32(index)
        if value == 3:
            return value * 10
    return -1


@vd.kernel
def range_control_flow(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    controls: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
) -> None:
    output[0] = range_loop_control_value(controls[0])
    output[1] = range_early_return_value(controls[0])


@vd.func
def assignments_after_early_return(stop: vd.i32, threshold: vd.i32) -> vd.i32:
    if stop < 0:
        return -1
    last = 0
    for index in range(stop):
        if index >= threshold:
            last = index
    if last > threshold:
        last = last * 10
    return last


@vd.kernel
def guarded_nested_assignments(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    controls: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
) -> None:
    output[0] = assignments_after_early_return(controls[0], controls[1])


@vd.struct(shared=True)
class AggregateRecord:
    vector: vd.Tensor[vd.f32, (2,)]
    pair: vd.Tuple[vd.i32, vd.f32]


@vd.struct(shared=True)
class RuntimeParameters:
    scale: vd.f32
    bias: vd.f32


@vd.struct(shared=True)
class OtherRuntimeParameters:
    scale: vd.f32
    bias: vd.f32


@vd.kernel
def use_runtime_parameters(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    parameters: RuntimeParameters,
) -> None:
    output[0] = parameters.scale + parameters.bias


@vd.struct
class PaddedWorkgroupRecord:
    valid: vd.bool
    payload: AggregateRecord


@vd.kernel(workgroup_size=(4, 1, 1))
def aggregate_workgroup_values(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    shared = vd.workgroup_storage(PaddedWorkgroupRecord, shape=(2, 3))
    lane = lane_id[0]
    group = group_id[0]
    if lane == 0:
        for column in range(0, 3):
            value = vd.i32(group) * 100 + vd.i32(column)
            shared[1, column] = PaddedWorkgroupRecord(
                True,
                AggregateRecord(
                    vd.Vector([vd.f32(value), vd.f32(value) + 0.5]),
                    (value + 10, vd.f32(value) + 0.25),
                ),
            )
    vd.workgroup_barrier()
    column = lane
    if lane == 3:
        column = vd.u32(0)
    loaded = shared[1, column]
    payload = loaded.payload
    offset = (group * 4 + lane) * 4
    if loaded.valid:
        output[offset] = payload.vector[0]
        output[offset + 1] = payload.vector[1]
        output[offset + 2] = vd.f32(payload.pair[0])
        output[offset + 3] = payload.pair[1]


@vd.func
def early_record(flag: vd.bool) -> AggregateRecord:
    if flag:
        return AggregateRecord(vd.Vector([5.0, 6.0]), (7, 2.5))
    return AggregateRecord(vd.Vector([10.0, 11.0]), (9, 4.5))


@vd.func
def early_tuple(flag: vd.bool) -> vd.Tuple[vd.i32, vd.f32]:
    if flag:
        return (3, 4.5)
    return (8, 9.5)


@vd.kernel
def early_return_values(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    flag: vd.i32,
) -> None:
    record = early_record(flag != 0)
    pair = early_tuple(flag != 0)
    output[0] = vd.f32(record.pair[0])
    output[1] = record.pair[1]
    output[2] = vd.f32(pair[0])
    output[3] = pair[1]
    output[4] = record.vector[0]
    output[5] = record.vector[1]


@vd.kernel(workgroup_size=(2, 1, 1))
def copy_tuple_tensor_view(
    output: vd.TensorView[vd.Tuple[vd.i32, vd.f32], (vd.dyn,), vd.write],
    source: vd.TensorView[vd.Tuple[vd.i32, vd.f32], (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    output[gid[0]] = source[gid[0]]


@vd.kernel(workgroup_size=(2, 1, 1))
def copy_value_tensor_view(
    output: vd.TensorView[vd.Tensor[vd.f32, (2,)], (vd.dyn,), vd.write],
    source: vd.TensorView[vd.Tensor[vd.f32, (2,)], (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    output[gid[0]] = source[gid[0]]


@vd.func
def load_vector_element(
    source: vd.TensorView[vd.Vector[vd.f32, 2], (vd.dyn,), vd.read],
    index: vd.i32,
) -> vd.Vector[vd.f32, 2]:
    return source[index]


@vd.kernel(workgroup_size=(2, 1, 1))
def copy_vector_tensor_view_through_helper(
    output: vd.TensorView[vd.Vector[vd.f32, 2], (vd.dyn,), vd.write],
    source: vd.TensorView[vd.Vector[vd.f32, 2], (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    index = vd.i32(gid[0])
    output[index] = load_vector_element(source, index)


@vd.kernel(workgroup_size=(64, 1, 1))
def global_atomic_increment(
    values: vd.TensorView[vd.i32, (vd.dyn,), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    vd.atomic_add(values, 0, 1)


@vd.kernel(workgroup_size=(1, 1, 1))
def atomic_fill(
    values: vd.TensorView[vd.i32, (vd.dyn,), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    vd.atomic_add(values, gid[0], 1)


@vd.kernel(workgroup_size=(1, 1, 1))
def global_atomic_operations(values: vd.TensorView[vd.i32, (vd.dyn,), vd.read_write]) -> None:
    vd.atomic_exchange(values, 0, 5)
    vd.atomic_add(values, 1, 3)
    vd.atomic_min(values, 2, 7)
    vd.atomic_max(values, 3, 9)


@vd.kernel(workgroup_size=(1, 1, 1))
def floating_atomic_add(
    values: vd.TensorView[vd.f32, (1,), vd.read_write],
    additions: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    vd.atomic_add(values, 0, additions[gid[0]])


@vd.kernel(workgroup_size=(4, 1, 1))
def workgroup_atomic_lanes(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.read_write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    shared = vd.workgroup_storage(vd.i32, shape=(1,))
    lane = lane_id[0]
    group = group_id[0]
    if lane == 0:
        shared[0] = vd.i32(group) * 100
    vd.workgroup_barrier()
    previous = vd.atomic_add(shared, 0, 1)
    vd.workgroup_barrier()
    if lane == 0:
        vd.atomic_exchange(output, 8 + group, shared[0])
    output[group * 4 + lane] = previous


SPECIALIZED_LANES = vd.specialization("SPECIALIZED_LANES", vd.i32)


@vd.kernel(workgroup_size=(SPECIALIZED_LANES, 1, 1))
def reversed_within_workgroup(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    """Each lane writes the lane opposite it in its workgroup, through storage of one entry per lane."""
    shared = vd.workgroup_storage(vd.i32, shape=(SPECIALIZED_LANES,))
    lane = vd.i32(lane_id[0])
    shared[lane] = lane
    vd.workgroup_barrier()
    output[vd.i32(group_id[0]) * SPECIALIZED_LANES + lane] = shared[SPECIALIZED_LANES - 1 - lane]


DECORATOR_LANES = vd.specialization("DECORATOR_LANES", vd.u32)


@vd.kernel(workgroup_size=(DECORATOR_LANES, 1, 1))
def group_of_each_invocation(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    group_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    output[gid[0]] = vd.i32(group_id[0])


class ReversedAtTwoWidths(vd.Module):
    def forward(
        self, narrow: vd.TensorView[vd.i32, (vd.dyn,), vd.write], wide: vd.TensorView[vd.i32, (vd.dyn,), vd.write]
    ) -> None:
        reversed_within_workgroup(narrow, grid=(4, 1, 1), specializations={SPECIALIZED_LANES: 4})
        reversed_within_workgroup(wide, grid=(2, 1, 1), specializations={SPECIALIZED_LANES: 8})


@vd.kernel(workgroup_size=(4, 1, 1))
def workgroup_uniform_chunks(
    totals: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.read_write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    shared = vd.workgroup_storage(vd.i32, shape=(2,))
    lane = vd.i32(lane_id[0])
    group = vd.i32(group_id[0])
    if lane == 0:
        shared[0] = 0
        shared[1] = 3
    vd.workgroup_barrier()
    total = vd.workgroup_uniform(totals[group])
    done = 0
    while done < total:
        if lane == 0:
            shared[0] = shared[0] + 1
        vd.workgroup_barrier()
        done = vd.workgroup_uniform(done + shared[1])
        vd.workgroup_barrier()
    output[group * 4 + lane] = shared[0]


@vd.func
def stage_lane(values, lane, value):
    values[lane] = value


@vd.func
def total_of(values):
    total = 0
    for index in range(4):
        total += values[index]
    return total


@vd.func
def forwarded_total(values):
    return total_of(values)


@vd.func
def annotated_stage(values: vd.TensorView[vd.i32, (4,), vd.read_write], lane: vd.i32) -> None:
    values[lane] = lane


@vd.func
def rounds_for(total: vd.i32) -> vd.i32:
    return total // 2 + 1


@vd.kernel(workgroup_size=(4, 1, 1))
def workgroup_storage_through_helpers(
    totals: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    shared = vd.workgroup_storage(vd.i32, shape=(4,))
    lane = vd.i32(lane_id[0])
    group = vd.i32(group_id[0])
    stage_lane(shared, lane, lane + 10 * group)
    vd.workgroup_barrier()
    total = forwarded_total(shared)
    rounds = 0
    for _ in range(rounds_for(vd.workgroup_uniform(totals[group]))):
        vd.workgroup_barrier()
        rounds += 1
    output[group * 4 + lane] = total + 100 * rounds


@vd.kernel(workgroup_size=(64, 1, 1))
def device_rounds_across_lanes(
    scratch: vd.TensorView[vd.i32, (vd.dyn,), vd.read_write],
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    index = gid[0]
    neighbor = group_id[0] * 64 + (lane_id[0] + 1) % 64
    value = vd.i32(index)
    for _ in range(8):
        scratch[index] = value
        vd.storage_barrier()
        value = value + scratch[neighbor]
        vd.storage_barrier()
    output[index] = value


@vd.kernel(workgroup_size=(4, 1, 1))
def workgroup_storage_to_annotated_helper(
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
) -> None:
    shared = vd.workgroup_storage(vd.i32, shape=(4,))
    lane = vd.i32(lane_id[0])
    annotated_stage(shared, lane)
    output[lane] = lane


@vd.kernel(workgroup_size=(4, 1, 1))
def lane_varying_chunks(
    totals: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.read_write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    shared = vd.workgroup_storage(vd.i32, shape=(1,))
    lane = vd.i32(lane_id[0])
    group = vd.i32(group_id[0])
    done = 0
    while done < totals[group]:
        vd.workgroup_barrier()
        done = done + 1
    shared[0] = done
    output[group * 4 + lane] = done


@vd.kernel(workgroup_size=(4, 1, 1))
def branch_chain_uniformity(
    limits: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.i32, (vd.dyn,), vd.read_write],
    lane_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
    group_id: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("workgroup_id")],
) -> None:
    shared = vd.workgroup_storage(vd.i32, shape=(1,))
    lane = vd.i32(lane_id[0])
    limit = vd.workgroup_uniform(limits[0])
    # Each branch's result depends on both arms of the previous one, so the uniformity of `count` is a chain of 48
    # branches whose paths double at every link.
    count = 0
    for k in vd.static(range(48)):
        if k < limit:
            count = count + 1
    if lane == 0:
        shared[0] = 0
    if count > 0:
        vd.workgroup_barrier()
        if lane == 0:
            shared[0] = count
    vd.workgroup_barrier()
    output[vd.i32(group_id[0]) * 4 + lane] = shared[0]


@expand_backend_matrix_tests
class KernelTensorRuntimeTests(unittest.TestCase):
    @staticmethod
    def _run_tensor_operators(arch: object) -> np.ndarray:
        vd.init(arch=arch)  # type: ignore[arg-type]
        shape = (2, 4, 4)
        left_array = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        right_array = np.linspace(0.25, 2.5, np.prod(shape), dtype=np.float32).reshape(shape)
        output = vd.storage.zeros(dtype=vd.f32, shape=shape)
        tensor_operators(
            output,
            vd.storage.from_numpy(left_array),
            vd.storage.from_numpy(right_array),
            2.0,
            grid=(1, 2, 2),
        )
        return output.to_numpy()

    @staticmethod
    def _run_vector_while(arch: object) -> np.ndarray:
        vd.init(arch=arch)  # type: ignore[arg-type]
        output = vd.storage.zeros(dtype=vd.f32, shape=(16,))
        vector_while(output, 0.35, grid=(2, 1, 1))
        return output.to_numpy()

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_bitwise_operators_follow_numpy_at_every_shift_amount(self, backend: BackendRow) -> None:
        # Shift amounts at and past the bit width, and negative ones, are poison in LLVM, SPIR-V and MSL; the
        # language defines them as numpy does.
        signed = np.array(
            [[-8, 2], [1, 31], [5, 32], [-5, 40], [7, -1], [-7, -1], [0x1234, 0], [-1, 1]], dtype=np.int32
        )
        unsigned = np.array(
            [[1, 31], [3, 32], [0x80000000, 31], [0xDEADBEEF, 4], [7, 0xFFFFFFFF], [5, 0], [9, 33], [1, 1]],
            dtype=np.uint32,
        )
        signed_out = vd.storage.zeros(dtype=vd.i32, shape=(8, 6))
        unsigned_out = vd.storage.zeros(dtype=vd.u32, shape=(8, 4))
        bitwise_operators(
            vd.storage.from_numpy(signed),
            vd.storage.from_numpy(unsigned),
            signed_out,
            unsigned_out,
            grid=(1, 1, 1),
        )
        a, b = signed[:, 0], signed[:, 1]
        x, y = unsigned[:, 0], unsigned[:, 1]
        np.testing.assert_array_equal(
            signed_out.to_numpy(), np.stack([a & b, a | b, a ^ b, ~a, a << b, a >> b], axis=1)
        )
        np.testing.assert_array_equal(
            unsigned_out.to_numpy(), np.stack([x << y, x >> y, ~x, x ^ (x >> np.uint32(3))], axis=1)
        )

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_rank_zero_tensor_view_backend_parity(self, backend: BackendRow) -> None:
        value = vd.storage.from_numpy(np.array(3.0, dtype=np.float32))
        rank_zero_round_trip(value)
        self.assertEqual(value.to_numpy()[()], 6.0)

    @backend_matrix_test(
        BackendRequirements(
            gpu=True,
            compute=True,
            storage_texture=True,
            non_r32_read_write_storage_images=True,
        )
    )
    def test_module_returns_the_storage_texture_it_writes(self, backend: BackendRow) -> None:
        source = np.arange(2 * 4 * 4 * 4, dtype=np.float32).reshape(2, 4, 4, 4)
        image = vd.Texture.from_numpy(
            source,
            dimension="3d",
            format=vd.rgba32_float,
            usage=("storage", "transfer_source", "transfer_destination"),
        )
        self.assertIs(StorageTextureRoundTrip()(image), image)
        np.testing.assert_array_equal(image.download(), source + np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    @backend_matrix_test(
        BackendRequirements(
            gpu=True,
            compute=True,
            storage_texture=True,
            non_r32_read_write_storage_images=True,
        )
    )
    def test_storage_texture_backend_parity(self, backend: BackendRow) -> None:
        source = np.arange(2 * 4 * 4 * 4, dtype=np.float32).reshape(2, 4, 4, 4)
        device_result = source + np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        image = vd.Texture.from_numpy(
            source,
            dimension="3d",
            format=vd.rgba32_float,
            usage=("storage", "transfer_source", "transfer_destination"),
        )
        storage_texture_round_trip(image, grid=(2, 2, 1))
        replacement = np.full((1, 1, 1, 4), 42.0, dtype=np.float32)
        image.upload(replacement, origin=(0, 1, 1))
        expected = device_result.copy()
        expected[0:1, 1:2, 1:2] = replacement
        np.testing.assert_array_equal(
            image.download(origin=(0, 1, 1), shape=(1, 2, 2)),
            expected[0:1, 1:3, 1:3],
        )
        np.testing.assert_array_equal(image.download(), expected)

    @backend_matrix_test(BackendRequirements(gpu=True, compute=True, storage_texture=True))
    def test_read_only_storage_texture_binds_as_storage(self, backend: BackendRow) -> None:
        texels = np.zeros((1, 4, 4), dtype=np.float32)
        texels[0, :, 0] = [1.0, 2.0, 3.0, 4.0]
        texels[0, :, 3] = [10.0, 20.0, 30.0, 40.0]
        image = vd.Texture.from_numpy(
            texels, dimension="2d", format=vd.rgba32_float, usage=("storage", "transfer_destination")
        )
        output = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        read_only_storage_texture(image, output, grid=(1, 1, 1))
        np.testing.assert_array_equal(output.to_numpy(), [11.0, 22.0, 33.0, 44.0])

    @backend_matrix_test(BackendRequirements(gpu=True, compute=True, texture_sampler_operations=True))
    def test_compute_samples_texture_through_bound_sampler(self, backend: BackendRow) -> None:
        texels = np.zeros((1, 4, 4), dtype=np.uint8)
        texels[0, :, 0] = [0, 51, 102, 255]
        image = vd.Texture.from_numpy(texels, format=vd.rgba8_unorm)
        output = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        compute_texture_sample(output, image, vd.sampler(address="clamp_to_edge"), grid=(1, 1, 1))
        # The last invocation samples past the right edge, which only clamp_to_edge maps to the edge texel.
        np.testing.assert_allclose(output.to_numpy(), [0.0, 0.2, 0.4, 1.0], atol=1e-6)

    @backend_matrix_test(BackendRequirements(gpu=True, compute=True, texture_sampler_operations=True))
    def test_compute_sampler_pairs_after_multi_leaf_storage(self, backend: BackendRow) -> None:
        """A struct view takes one binding per field, so the image's binding differs from its parameter index."""
        texels = np.zeros((1, 4, 4), dtype=np.uint8)
        texels[0, :, 0] = [0, 51, 102, 255]
        image = vd.Texture.from_numpy(texels, format=vd.rgba8_unorm)
        records = vd.storage.from_values(
            tuple(SampleCoordinate(vd.f32((index + 0.5) / 4.0), vd.f32(index + 1.0)) for index in range(4)),
            dtype=SampleCoordinate,
        )
        output = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        compute_texture_sample_after_records(
            records.view(access="read"), image, vd.sampler(address="clamp_to_edge"), output, grid=(1, 1, 1)
        )
        np.testing.assert_allclose(output.to_numpy(), [0.0, 0.4, 1.2, 4.0], atol=1e-6)

    @backend_matrix_test(BackendRequirements(gpu=True, graphics=True))
    def test_three_dimensional_texture_mipmap_backend_parity(self, backend: BackendRow) -> None:
        source = np.broadcast_to(
            np.array([32, 64, 96, 128], dtype=np.uint8),
            (2, 4, 4, 4),
        ).copy()
        image = vd.Texture.from_numpy(
            source,
            dimension="3d",
            format=vd.rgba8_unorm,
            mip_levels=2,
            usage=("sampled", "transfer_source", "transfer_destination"),
        )
        image.generate_mipmaps()
        np.testing.assert_array_equal(
            image.download(mip_level=1),
            np.broadcast_to(source[0, 0, 0], (1, 2, 2, 4)),
        )

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True, device_atomics=True))
    def test_global_tensor_view_atomic_backend_parity(self, backend: BackendRow) -> None:
        values = vd.storage.zeros(dtype=vd.i32, shape=(1,))
        global_atomic_increment(values, grid=(4, 1, 1))
        self.assertEqual(values.to_numpy()[0], 256)

        inferred = vd.storage.zeros(dtype=vd.i32, shape=(8,))
        atomic_fill(inferred)
        np.testing.assert_array_equal(inferred.to_numpy(), np.ones(8, dtype=np.int32))

        operations = vd.storage.from_numpy(np.array([0, 10, 10, 1], dtype=np.int32))
        global_atomic_operations(operations)
        np.testing.assert_array_equal(operations.to_numpy(), np.array([5, 22, 7, 9], dtype=np.int32))

    @backend_matrix_test(
        BackendRequirements(compute=True, storage_buffers=True, device_atomics=True, f32_atomic_add=True)
    )
    def test_floating_atomic_nan_signed_zero_and_contention(self, backend: BackendRow) -> None:
        nan_value = vd.storage.from_numpy(np.array([0.0], dtype=np.float32))
        floating_atomic_add(
            nan_value,
            vd.storage.from_numpy(np.array([np.nan], dtype=np.float32)),
            grid=(1, 1, 1),
        )
        self.assertTrue(np.isnan(nan_value.to_numpy()[0]))

        negative_zero = vd.storage.from_numpy(np.array([-0.0], dtype=np.float32))
        floating_atomic_add(
            negative_zero,
            vd.storage.from_numpy(np.array([-0.0], dtype=np.float32)),
            grid=(1, 1, 1),
        )
        self.assertTrue(np.signbit(negative_zero.to_numpy()[0]))

        contended = vd.storage.from_numpy(np.array([0.0], dtype=np.float32))
        floating_atomic_add(
            contended,
            vd.storage.from_numpy(np.ones(256, dtype=np.float32)),
            grid=(256, 1, 1),
        )
        self.assertEqual(contended.to_numpy()[0], 256.0)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_workgroup_atomic_lane_backend_parity(self, backend: BackendRow) -> None:
        output = vd.storage.zeros(dtype=vd.i32, shape=(10,))
        workgroup_atomic_lanes(output, grid=(2, 1, 1))
        result = output.to_numpy()
        for group in range(2):
            base = group * 100
            previous = np.sort(result[group * 4 : group * 4 + 4])
            np.testing.assert_array_equal(previous, np.arange(base, base + 4, dtype=np.int32))
            self.assertEqual(result[8 + group], base + 4)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_a_specialization_sets_the_workgroup_size(self, backend: BackendRow) -> None:
        narrow = vd.storage.zeros(dtype=vd.i32, shape=(16,))
        wide = vd.storage.zeros(dtype=vd.i32, shape=(16,))
        reversed_within_workgroup(narrow, grid=(4, 1, 1), specializations={SPECIALIZED_LANES: 4})
        np.testing.assert_array_equal(narrow.to_numpy(), np.tile(np.arange(3, -1, -1, dtype=np.int32), 4))
        narrow = vd.storage.zeros(dtype=vd.i32, shape=(16,))
        ReversedAtTwoWidths()(narrow, wide)
        np.testing.assert_array_equal(narrow.to_numpy(), np.tile(np.arange(3, -1, -1, dtype=np.int32), 4))
        np.testing.assert_array_equal(wide.to_numpy(), np.tile(np.arange(7, -1, -1, dtype=np.int32), 2))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_a_specialization_only_the_decorator_names_sets_the_workgroup_size(self, backend: BackendRow) -> None:
        for lanes, groups in ((4, 2), (2, 4)):
            output = vd.storage.zeros(dtype=vd.i32, shape=(8,))
            group_of_each_invocation(output, grid=(groups, 1, 1), specializations={DECORATOR_LANES: lanes})
            np.testing.assert_array_equal(output.to_numpy(), np.repeat(np.arange(groups, dtype=np.int32), lanes))

    def test_a_workgroup_size_specialization_needs_its_value(self) -> None:
        vd.init(arch=vd.cpu)
        with self.assertRaisesRegex(ValueError, "workgroup size from specialization 'SPECIALIZED_LANES'"):
            reversed_within_workgroup(vd.storage.zeros(dtype=vd.i32, shape=(4,)), grid=(1, 1, 1))
        with self.assertRaisesRegex(ValueError, "positive integers or integer specializations"):
            vd.kernel(workgroup_size=(vd.specialization("FLOAT_LANES", vd.f32), 1, 1))(
                reversed_within_workgroup._function
            )

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_helpers_take_workgroup_storage_and_bound_barrier_loops(self, backend: BackendRow) -> None:
        totals = vd.storage.from_numpy(np.array((7, 0, 9), dtype=np.int32))
        output = vd.storage.zeros(dtype=vd.i32, shape=(12,))
        workgroup_storage_through_helpers(totals, output, grid=(3, 1, 1))
        expected = [6 + 40 * group + 100 * (total // 2 + 1) for group, total in enumerate((7, 0, 9))]
        np.testing.assert_array_equal(output.to_numpy(), np.repeat(np.array(expected, dtype=np.int32), 4))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_a_storage_barrier_shows_lanes_the_workgroups_device_writes(self, backend: BackendRow) -> None:
        scratch = vd.storage.zeros(dtype=vd.i32, shape=(192,))
        output = vd.storage.zeros(dtype=vd.i32, shape=(192,))
        device_rounds_across_lanes(scratch, output, grid=(3, 1, 1))
        expected = np.arange(192, dtype=np.int32).reshape(3, 64)
        for _ in range(8):
            expected = expected + np.roll(expected, -1, axis=1)
        np.testing.assert_array_equal(output.to_numpy(), expected.reshape(-1))

    def test_an_annotated_tensor_view_parameter_refuses_workgroup_storage(self) -> None:
        vd.init(arch=vd.cpu)
        with self.assertRaisesRegex(Exception, "an annotated TensorView parameter is device memory"):
            workgroup_storage_to_annotated_helper(vd.storage.zeros(dtype=vd.i32, shape=(4,)), grid=(1, 1, 1))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_aggregate_workgroup_backend_parity(self, backend: BackendRow) -> None:
        expected = np.empty(32, dtype=np.float32)
        for group in range(2):
            for lane in range(4):
                column = lane if lane < 3 else 0
                value = group * 100 + column
                offset = (group * 4 + lane) * 4
                expected[offset : offset + 4] = (value, value + 0.5, value + 10, value + 0.25)

        output = vd.storage.zeros(dtype=vd.f32, shape=(32,))
        aggregate_workgroup_values(output, grid=(2, 1, 1))
        np.testing.assert_allclose(output.to_numpy(), expected, rtol=0.0, atol=0.0)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_rank_three_tensor_operators(self, backend: BackendRow) -> None:
        actual = self._run_tensor_operators(backend.architecture)
        shape = (2, 4, 4)
        left = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        right = np.linspace(0.25, 2.5, np.prod(shape), dtype=np.float32).reshape(shape)
        expected = ((left + right) * 2.0 - right) / 2.0
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-6)

    def test_autodiff_grid_counts_multiple_cooperative_workgroups(self) -> None:
        vd.init(arch=vd.cpu)
        output = vd.storage.zeros(dtype=vd.f32, shape=(8,))
        result, pullback = multi_group_objective_vjp(np.float32(2.0), output, grid=(2, 1, 1))
        self.assertIsNone(result)
        np.testing.assert_array_equal(output.to_numpy(), np.arange(8, dtype=np.float32) * 2.0)
        cotangent = np.zeros((1, 1, 8, 8), dtype=np.float32)
        cotangent[0, 0, np.arange(8), np.arange(8)] = np.arange(1, 9, dtype=np.float32)
        gradient = pullback(cotangent)["scale"]
        np.testing.assert_allclose(gradient, np.array(168.0, dtype=np.float32), rtol=0.0, atol=0.0)

    def test_autodiff_storage_gradient_keeps_every_cooperative_lane(self) -> None:
        vd.init(arch=vd.cpu)
        values_array = np.linspace(0.5, 4.0, 8, dtype=np.float32)
        weights = np.arange(1, 9, dtype=np.float32)
        values = vd.storage.from_numpy(values_array)
        output = vd.storage.zeros(dtype=vd.f32, shape=(8,))
        _, pullback = multi_group_storage_objective_vjp(values, output, grid=(2, 1, 1))

        cotangent = np.zeros((1, 1, 8, 8), dtype=np.float32)
        cotangent[0, 0, np.arange(8), np.arange(8)] = weights
        expected = 2.0 * values_array * weights
        first = pullback(cotangent)["values"].to_numpy()
        second = pullback(cotangent * np.float32(-0.25))["values"].to_numpy()
        np.testing.assert_allclose(first, expected, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(second, expected * -0.25, rtol=1.0e-6, atol=1.0e-6)

        epsilon = np.float32(1.0e-3)
        for index in (0, 3, 7):
            positive = values_array.copy()
            negative = values_array.copy()
            positive[index] += epsilon
            negative[index] -= epsilon
            finite_difference = (
                weights[index]
                * (np.float64(positive[index]) ** 2 - np.float64(negative[index]) ** 2)
                / np.float64(positive[index] - negative[index])
            )
            np.testing.assert_allclose(first[index], finite_difference, rtol=2.0e-3, atol=2.0e-3)

    def test_autodiff_joint_reverse_of_workgroup_shared_storage(self) -> None:
        vd.init(arch=vd.cpu)
        carriers_array = np.linspace(0.25, 2.0, 8, dtype=np.float32)
        weights = np.arange(1, 9, dtype=np.float32)
        carriers = vd.storage.from_numpy(carriers_array)
        output = vd.storage.zeros(dtype=vd.f32, shape=(8,))
        _, pullback = cooperative_shared_objective_vjp(
            np.float32(1.5),
            carriers,
            output,
            grid=(2, 1, 1),
        )
        cotangent = np.zeros((1, 1, 8, 8), dtype=np.float32)
        cotangent[0, 0, np.arange(8), np.arange(8)] = weights
        expected = np.sum(carriers_array * weights, dtype=np.float32)
        gradient = pullback(cotangent)["scale"]
        np.testing.assert_allclose(gradient, expected, rtol=1.0e-6, atol=1.0e-6)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_lazy_short_circuit_boolean_backend_parity(self, backend: BackendRow) -> None:
        left_values = np.array((1, 0, -1, 2), dtype=np.int32)
        right_values = np.array((1, 1, 1, -2), dtype=np.int32)
        expected = np.array((1, 0, 0, 0), dtype=np.int32)
        output = vd.storage.zeros(dtype=vd.i32, shape=(4,))
        short_circuit_boolean(
            output,
            vd.storage.from_numpy(left_values),
            vd.storage.from_numpy(right_values),
            grid=(1, 1, 1),
        )
        np.testing.assert_array_equal(output.to_numpy(), expected)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_conditional_expression_backend_parity(self, backend: BackendRow) -> None:
        left_values = np.array((10, 20, 30, 40), dtype=np.int32)
        right_values = np.array((1, 2, 3, 4), dtype=np.int32)
        expected = np.array((10, 2, 30, 4), dtype=np.int32)
        output = vd.storage.zeros(dtype=vd.i32, shape=(4,))
        conditional_select(
            output,
            vd.storage.from_numpy(left_values),
            vd.storage.from_numpy(right_values),
            grid=(1, 1, 1),
        )
        np.testing.assert_array_equal(output.to_numpy(), expected)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_unsigned_comparisons_backend_parity(self, backend: BackendRow) -> None:
        values = np.array((0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF), dtype=np.uint32)
        left, right = (axis.ravel() for axis in np.meshgrid(values, values))
        left = np.concatenate((left, left[:3]))
        right = np.concatenate((right, right[:3]))
        expected = np.stack(
            (left < right, left <= right, left > right, left >= right, left == right, left != right), axis=1
        ).astype(np.uint32)
        output = vd.storage.zeros(dtype=vd.u32, shape=(expected.size,))
        unsigned_comparisons(
            output,
            vd.storage.from_numpy(left),
            vd.storage.from_numpy(right),
            grid=(left.size // 4, 1, 1),
        )
        np.testing.assert_array_equal(output.to_numpy(), expected.ravel())

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_unsigned_multiply_overflow_checks_backend_parity(self, backend: BackendRow) -> None:
        edges = np.array(
            (1, 2, 3, 0xFFFE, 0xFFFF, 0x10000, 0x10001, 0x2E000000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFE, 0xFFFFFFFF),
            dtype=np.uint32,
        )
        edge_counts, edge_strides = (axis.ravel() for axis in np.meshgrid(edges, edges))
        generator = np.random.default_rng(20261011)
        bit_lengths = generator.integers(1, 33, size=(2, 256 - edge_counts.size), dtype=np.uint64)
        random_pairs = generator.integers(1, np.left_shift(np.uint64(1), bit_lengths), dtype=np.uint64)
        counts = np.concatenate((edge_counts, random_pairs[0].astype(np.uint32)))
        strides = np.concatenate((edge_strides, random_pairs[1].astype(np.uint32)))
        fits = (counts.astype(np.uint64) * strides <= np.iinfo(np.uint32).max).astype(np.uint32)
        output = vd.storage.zeros(dtype=vd.u32, shape=(2 * counts.size,))
        unsigned_multiply_overflow_checks(
            output,
            vd.storage.from_numpy(counts),
            vd.storage.from_numpy(strides),
            grid=(counts.size // 4, 1, 1),
        )
        np.testing.assert_array_equal(output.to_numpy(), np.repeat(fits, 2))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_signed_multiply_overflow_check_backend_parity(self, backend: BackendRow) -> None:
        limits = np.iinfo(np.int32)
        edges = np.array(
            (1, -1, 2, -2, 0xFFFF, -0xFFFF, 0x10000, -0x10000, 46340, 46341, -46341, limits.max, limits.min),
            dtype=np.int32,
        )
        edge_counts, edge_strides = (axis.ravel() for axis in np.meshgrid(edges, edges))
        defined = ~((edge_counts == -1) & (edge_strides == limits.min))
        edge_counts, edge_strides = edge_counts[defined], edge_strides[defined]
        generator = np.random.default_rng(20261011)
        bit_lengths = generator.integers(1, 32, size=(2, 256 - edge_counts.size), dtype=np.int64)
        magnitudes = generator.integers(1, np.left_shift(np.int64(1), bit_lengths), dtype=np.int64)
        signs = generator.choice(np.array((-1, 1), dtype=np.int64), size=magnitudes.shape)
        counts = np.concatenate((edge_counts, (magnitudes[0] * signs[0]).astype(np.int32)))
        strides = np.concatenate((edge_strides, (magnitudes[1] * signs[1]).astype(np.int32)))
        products = counts.astype(np.int64) * strides
        fits = ((products >= limits.min) & (products <= limits.max)).astype(np.int32)
        output = vd.storage.zeros(dtype=vd.i32, shape=(counts.size,))
        signed_multiply_overflow_check(
            output,
            vd.storage.from_numpy(counts),
            vd.storage.from_numpy(strides),
            grid=(counts.size // 4, 1, 1),
        )
        np.testing.assert_array_equal(output.to_numpy(), fits)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_signed_floor_division_matches_python(self, backend: BackendRow) -> None:
        limits = np.iinfo(np.int32)
        dividends_edges = np.array((0, 1, -1, 6, -6, 7, -7, limits.max, limits.min, limits.min + 1), dtype=np.int32)
        divisor_edges = np.array((1, -1, 2, -2, 3, -3, 7, -7, limits.max, limits.min), dtype=np.int32)
        dividends, divisors = (axis.ravel() for axis in np.meshgrid(dividends_edges, divisor_edges))
        defined = ~((dividends == limits.min) & (divisors == -1))
        dividends, divisors = dividends[defined], divisors[defined]
        generator = np.random.default_rng(20261011)
        random_count = 256 - dividends.size
        random_divisors = generator.integers(1, 1 << 16, size=random_count) * generator.choice((-1, 1), random_count)
        dividends = np.concatenate((dividends, generator.integers(limits.min + 1, limits.max, size=random_count)))
        divisors = np.concatenate((divisors, random_divisors)).astype(np.int32)
        dividends = dividends.astype(np.int32)
        wide_dividends, wide_divisors = dividends.astype(np.int64), divisors.astype(np.int64)
        expected = np.stack((wide_dividends // wide_divisors, wide_dividends % wide_divisors), axis=1)
        output = vd.storage.zeros(dtype=vd.i32, shape=(2 * dividends.size,))
        signed_floor_division(
            output,
            vd.storage.from_numpy(dividends),
            vd.storage.from_numpy(divisors),
            grid=(dividends.size // 4, 1, 1),
        )
        np.testing.assert_array_equal(output.to_numpy(), expected.astype(np.int32).ravel())

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_floored_float_remainder_matches_python(self, backend: BackendRow) -> None:
        # Shading-language fmod goes through approximate division (D3D12 even computes frac(x / y) * y), so
        # non-power-of-two divisors only pair with small quotients far from an integer; the sign rules are what
        # must agree on every backend.
        dividend_edges = np.array((7.5, -7.5, 0.0, -0.0, 0.25, -0.25), dtype=np.float32)
        exact = np.meshgrid(np.append(dividend_edges, (6.0, -6.0, 1.0e6, -1.0e6)), np.array((2.0, -2.0, 0.5, -0.5)))
        inexact = np.meshgrid(dividend_edges, np.array((3.0, -3.0, 5.0, -5.0)))
        dividends, divisors = (
            np.concatenate((exact[axis].ravel(), inexact[axis].ravel())).astype(np.float32) for axis in range(2)
        )
        output = vd.storage.zeros(dtype=vd.f32, shape=(dividends.size,))
        floored_float_remainder(
            output,
            vd.storage.from_numpy(dividends),
            vd.storage.from_numpy(divisors),
            grid=(dividends.size // 4, 1, 1),
        )
        actual = output.to_numpy()
        expected = np.mod(dividends, divisors)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_break_continue_backend_parity(self, backend: BackendRow) -> None:
        output = vd.storage.zeros(dtype=vd.i32, shape=(1,))
        loop_control(output, 20)
        np.testing.assert_array_equal(output.to_numpy(), np.array((16,), dtype=np.int32))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_bool_first_assigned_after_break_backend_parity(self, backend: BackendRow) -> None:
        output = vd.storage.zeros(dtype=vd.i32, shape=(1,))
        bool_after_break(output, 5)
        np.testing.assert_array_equal(output.to_numpy(), np.array((4,), dtype=np.int32))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_nested_loop_control_targets_nearest_loop(self, backend: BackendRow) -> None:
        output = vd.storage.zeros(dtype=vd.i32, shape=(1,))
        nested_loop_control(output)
        np.testing.assert_array_equal(output.to_numpy(), np.array((32,), dtype=np.int32))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_early_return_aggregate_payload_backend_parity(self, backend: BackendRow) -> None:
        for flag, expected in (
            (True, np.array((7.0, 2.5, 3.0, 4.5, 5.0, 6.0), dtype=np.float32)),
            (False, np.array((9.0, 4.5, 8.0, 9.5, 10.0, 11.0), dtype=np.float32)),
        ):
            with self.subTest(flag=flag):
                output = vd.storage.zeros(dtype=vd.f32, shape=(6,))
                early_return_values(output, 1 if flag else 0, grid=(1, 1, 1))
                np.testing.assert_array_equal(output.to_numpy(), expected)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_loop_early_return_backend_parity(self, backend: BackendRow) -> None:
        for limit, expected in ((2, -1), (8, 30)):
            with self.subTest(limit=limit):
                output = vd.storage.zeros(dtype=vd.i32, shape=(1,))
                source = vd.storage.from_numpy(np.array((limit,), dtype=np.int32))
                loop_early_return(output, source)
                np.testing.assert_array_equal(output.to_numpy(), np.array((expected,), dtype=np.int32))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True, dynamic_range_step=True))
    def test_dynamic_signed_range_step_backend_parity(self, backend: BackendRow) -> None:
        cases = (
            ((0, 10, 2), 20),
            ((10, 0, -3), 22),
            ((5, 5, 1), 0),
            ((0, 5, -1), 0),
            ((2_147_483_646, 2_147_483_647, 2), 2_147_483_646),
            ((-2_147_483_647, -2_147_483_648, -2), -2_147_483_647),
        )
        for controls, expected in cases:
            with self.subTest(controls=controls):
                output = vd.storage.zeros(dtype=vd.i32, shape=(1,))
                control_values = vd.storage.from_numpy(np.array(controls, dtype=np.int32))
                dynamic_range(output, control_values, grid=(1, 1, 1))
                np.testing.assert_array_equal(output.to_numpy(), np.array((expected,), dtype=np.int32))

    def test_range_induction_is_i32_until_tensor_view_indexing(self) -> None:
        vd.init(arch=vd.cpu)
        output = vd.storage.zeros(dtype=vd.i32, shape=(6,))
        controls = vd.storage.from_numpy(np.array((6,), dtype=np.int32))
        range_i32_expressions(output, controls, grid=(1, 1, 1))
        np.testing.assert_array_equal(output.to_numpy(), np.array((1, 5, 3, 3, 5, 1), dtype=np.int32))

    def test_workgroup_uniform_values_carry_barriers_through_loops(self) -> None:
        vd.init(arch=vd.cpu)
        totals = vd.storage.from_numpy(np.array((7, 0, 9), dtype=np.int32))
        output = vd.storage.zeros(dtype=vd.i32, shape=(12,))
        workgroup_uniform_chunks(totals, output, grid=(3, 1, 1))
        np.testing.assert_array_equal(output.to_numpy(), np.repeat(np.array((3, 0, 3), dtype=np.int32), 4))

        with self.assertRaisesRegex(Exception, "workgroup barrier is nested in a lane-varying loop"):
            lane_varying_chunks(totals, vd.storage.zeros(dtype=vd.i32, shape=(12,)), grid=(3, 1, 1))

    def test_barrier_uniformity_of_a_long_branch_chain_is_linear(self) -> None:
        vd.init(arch=vd.cpu)
        output = vd.storage.zeros(dtype=vd.i32, shape=(4,))
        branch_chain_uniformity(vd.storage.from_numpy(np.array((30,), dtype=np.int32)), output, grid=(1, 1, 1))
        np.testing.assert_array_equal(output.to_numpy(), np.full(4, 30, dtype=np.int32))

    def test_shared_struct_value_parameter_executes_on_cpu(self) -> None:
        vd.init(arch=vd.cpu)
        output = vd.storage.zeros(dtype=vd.f32, shape=(1,))
        use_runtime_parameters(
            output,
            RuntimeParameters(np.float32(2.5), np.float32(1.25)),
            grid=(1, 1, 1),
        )
        np.testing.assert_array_equal(output.to_numpy(), np.array((3.75,), dtype=np.float32))
        use_runtime_parameters(
            output,
            {"scale": np.float32(4.0), "bias": np.float32(-1.5)},
            grid=(1, 1, 1),
        )
        np.testing.assert_array_equal(output.to_numpy(), np.array((2.5,), dtype=np.float32))
        with self.assertRaisesRegex(TypeError, "is missing field 'bias'"):
            use_runtime_parameters(
                output,
                {"scale": np.float32(2.5)},
                grid=(1, 1, 1),
            )
        with self.assertRaisesRegex(TypeError, "has type OtherRuntimeParameters, expected RuntimeParameters"):
            use_runtime_parameters(
                output,
                OtherRuntimeParameters(np.float32(2.5), np.float32(1.25)),
                grid=(1, 1, 1),
            )

    def test_dynamic_zero_range_step_is_runtime_contract_violation(self) -> None:
        import os
        import subprocess
        import sys

        project = Path(__file__).resolve().parents[2]
        script = (
            "import sys; "
            "sys.path.insert(0, 'python/tests'); "
            "import numpy as np, test_kernel_runtime as tests, vernon_dsl as vd; "
            "vd.init(arch=vd.cpu); "
            "output = vd.storage.zeros(dtype=vd.i32, shape=(1,)); "
            "controls = vd.storage.from_numpy(np.array((0, 4, 0), dtype=np.int32)); "
            "tests.dynamic_range(output, controls, grid=(1, 1, 1))"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=project,
            env={**os.environ, "PYTHONPATH": "python"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_dynamic_range_bounds_all_backend_parity(self, backend: BackendRow) -> None:
        cases = (((0, 10, 1), 20), ((10, 0, -1), 22), ((5, 5, 1), 0))
        for controls, expected in cases:
            with self.subTest(controls=controls):
                output = vd.storage.zeros(dtype=vd.i32, shape=(1,))
                control_values = vd.storage.from_numpy(np.array(controls, dtype=np.int32))
                signed_literal_step_range(output, control_values, grid=(1, 1, 1))
                np.testing.assert_array_equal(output.to_numpy(), np.array((expected,), dtype=np.int32))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_range_break_continue_and_early_return_backend_parity(self, backend: BackendRow) -> None:
        output = vd.storage.zeros(dtype=vd.i32, shape=(2,))
        controls = vd.storage.from_numpy(np.array((10,), dtype=np.int32))
        range_control_flow(output, controls, grid=(1, 1, 1))
        np.testing.assert_array_equal(output.to_numpy(), np.array((13, 30), dtype=np.int32))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_nested_assignments_after_early_return_backend_parity(self, backend: BackendRow) -> None:
        cases = (((10, 3), 90), ((3, 2), 2), ((-1, 0), -1))
        for controls, expected in cases:
            with self.subTest(controls=controls):
                output = vd.storage.zeros(dtype=vd.i32, shape=(1,))
                control_values = vd.storage.from_numpy(np.array(controls, dtype=np.int32))
                guarded_nested_assignments(output, control_values, grid=(1, 1, 1))
                np.testing.assert_array_equal(output.to_numpy(), np.array((expected,), dtype=np.int32))

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_loop_carried_vector_norm(self, backend: BackendRow) -> None:
        actual = self._run_vector_while(backend.architecture)
        expected = vector_while_reference(0.35, 16)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-6)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_matrix_specialization(self, backend: BackendRow) -> None:
        output = vd.storage.zeros(dtype=vd.f32, shape=(2,))
        matrix_vector(output, grid=(1, 1, 1))
        np.testing.assert_allclose(output.to_numpy(), np.array((17.0, 39.0), dtype=np.float32), rtol=0.0, atol=1e-6)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_literal_and_dynamic_floating_power(self, backend: BackendRow) -> None:
        values = np.linspace(0.25, 2.0, 16, dtype=np.float32)
        exponent = 1.75
        expected = values ** np.float32(2.5) + values ** np.float32(exponent)
        output = vd.storage.zeros(dtype=vd.f32, shape=values.shape)
        floating_power(
            output,
            vd.storage.from_numpy(values),
            exponent,
            grid=(2, 1, 1),
        )
        np.testing.assert_allclose(output.to_numpy(), expected, rtol=2e-6, atol=2e-6)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_strided_tensor_view_dispatch(self, backend: BackendRow) -> None:
        expected = np.array([[2.0, 1.0, 0.0], [8.0, 7.0, 6.0]], dtype=np.float32)
        source_bytes = bytearray(np.arange(12, dtype=np.float32).tobytes())
        output_bytes = bytearray(12 * np.dtype(np.float32).itemsize)
        source = vd.interop.RawBuffer.from_buffer(source_bytes, alignment=4).typed_view(
            dtype=vd.f32,
            shape=(2, 3),
            byte_strides=(24, -4),
            byte_offset=8,
            access="read",
            layout_units="bytes",
        )
        output = vd.interop.RawBuffer.from_buffer(output_bytes, alignment=4).typed_view(
            dtype=vd.f32,
            shape=(2, 3),
            byte_strides=(20, 4),
            byte_offset=4,
            access="read_write",
            layout_units="bytes",
        )
        copy_tensor_view(output, source)
        np.testing.assert_array_equal(output.to_numpy(), expected)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_dynamic_tensor_view_artifact_reuses_transposed_dispatch(self, backend: BackendRow) -> None:
        copy_tensor_view.compile_count = 0
        type(copy_tensor_view).clear_cache()

        first_source = vd.storage.from_numpy(np.arange(4, dtype=np.float32).reshape(2, 2))
        first_output = vd.storage.zeros(dtype=vd.f32, shape=(2, 2))
        copy_tensor_view(first_output, first_source)
        np.testing.assert_array_equal(first_output.to_numpy(), first_source.to_numpy())

        owner = vd.storage.from_numpy(np.arange(6, dtype=np.float32).reshape(3, 2))
        transposed_reversed = owner.view(shape=(2, 3), strides=(-1, 2), offset=1, access="read")
        second_output = vd.storage.zeros(dtype=vd.f32, shape=(8,)).view(
            shape=(2, 3), strides=(4, 1), offset=1, access="read_write"
        )
        copy_tensor_view(second_output, transposed_reversed)
        np.testing.assert_array_equal(second_output.to_numpy(), owner.to_numpy().T[::-1])
        self.assertEqual(copy_tensor_view.compile_count, 1)
        self.assertEqual(len(type(copy_tensor_view)._cache._partition(vd.current_session()).snapshot), 1)

    @backend_matrix_test(BackendRequirements(gpu=True, compute=True, storage_buffers=True))
    def test_gpu_written_storage_survives_runtime_reinitialization(self, backend: BackendRow) -> None:
        output = vd.storage.zeros(dtype=vd.f32, shape=(2, 3))
        fill(output, 4.0)
        vd.init(arch=vd.cpu)
        np.testing.assert_array_equal(
            output.to_numpy(),
            np.array([[0.0, 1.0, 2.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        )

    def test_cached_tensor_view_dispatch_revalidates_abi(self) -> None:
        vd.init(arch=vd.cpu)
        copy_tensor_view.compile_count = 0
        type(copy_tensor_view).clear_cache()
        output = vd.storage.zeros(dtype=vd.f32, shape=(2, 2))
        source = vd.storage.zeros(dtype=vd.f32, shape=(2, 2))
        copy_tensor_view(output, source)

        invalid_rank = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        with self.assertRaisesRegex(TypeError, "rank 1, expected 2"):
            copy_tensor_view(output, invalid_rank)

        invalid_dtype = vd.storage.zeros(dtype=vd.i32, shape=(2, 2))
        with self.assertRaisesRegex(TypeError, "dtype int32 does not match f32"):
            copy_tensor_view(output, invalid_dtype)

        invalid_access = vd.storage.zeros(dtype=vd.f32, shape=(2, 2)).view(access="write")
        with self.assertRaisesRegex(TypeError, "access 'write' does not satisfy 'read'"):
            copy_tensor_view(output, invalid_access)

        self.assertEqual(copy_tensor_view.compile_count, 1)
        self.assertEqual(len(type(copy_tensor_view)._cache._partition(vd.current_session()).snapshot), 1)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_aggregate_tensor_view_dispatch(self, backend: BackendRow) -> None:
        values = tuple(
            ComplexAggregateVertex(
                np.array((float(index), float(index) + 0.5), dtype=np.float32),
                AggregateVertexPayload(
                    vd.i32(index * 3),
                    np.array((index + 0.25, index + 0.75), dtype=np.float32),
                    np.array((index + 1.0, index + 2.0), dtype=np.float32),
                ),
                np.array(((index + 3.0, index + 4.0), (index + 5.0, index + 6.0)), dtype=np.float32),
            )
            for index in range(4)
        )
        source = vd.storage.from_values(values, dtype=ComplexAggregateVertex).view(
            shape=(4,), strides=(-1,), offset=3, access="read"
        )
        output_storage = vd.storage.zeros(dtype=ComplexAggregateVertex, shape=(4,))
        self.assertEqual(host_abi_layout(ComplexAggregateVertex).size, 44)
        self.assertEqual(output_storage._native_host_array().nbytes, 4 * 44)
        output = output_storage.view(access="write")
        copy_complex_aggregate_tensor_view(output, source, grid=(1, 1, 1))
        actual = output_storage.to_values()
        for result, expected in zip(actual, reversed(values), strict=True):
            np.testing.assert_array_equal(result.position, expected.position)
            self.assertEqual(result.payload.object_id, expected.payload.object_id)
            np.testing.assert_array_equal(result.payload.uv, expected.payload.uv)
            np.testing.assert_array_equal(result.payload.weights, expected.payload.weights)
            np.testing.assert_array_equal(result.basis, expected.basis)

        tuple_type = vd.Tuple[vd.i32, vd.f32]
        tuple_values = ((vd.i32(2), vd.f32(3.5)), (vd.i32(5), vd.f32(7.5)))
        tuple_source = vd.storage.from_values(tuple_values, dtype=tuple_type)
        tuple_output = vd.storage.zeros(dtype=tuple_type, shape=(2,))
        copy_tuple_tensor_view(
            tuple_output.view(access="write"),
            tuple_source.view(access="read"),
            grid=(1, 1, 1),
        )
        self.assertEqual(tuple_output.to_values(), tuple_values)

        tensor_type = vd.Tensor[vd.f32, (2,)]
        tensor_values = (
            np.array([1.0, 2.0], dtype=np.float32),
            np.array([3.0, 4.0], dtype=np.float32),
        )
        tensor_source_bytes = bytearray(np.asarray(tensor_values, dtype=np.float32).tobytes())
        tensor_output_bytes = bytearray(4 * np.dtype(np.float32).itemsize)
        tensor_source = vd.interop.RawBuffer.from_buffer(tensor_source_bytes, alignment=4).typed_view(
            dtype=tensor_type,
            shape=(2,),
            byte_strides=(8,),
            access="read",
            layout_units="bytes",
        )
        tensor_output_buffer = vd.interop.RawBuffer.from_buffer(tensor_output_bytes, alignment=4)
        tensor_output = tensor_output_buffer.typed_view(
            dtype=tensor_type,
            shape=(2,),
            byte_strides=(8,),
            access="write",
            layout_units="bytes",
        )
        copy_value_tensor_view(tensor_output, tensor_source, grid=(1, 1, 1))
        tensor_output_read = tensor_output_buffer.typed_view(
            dtype=tensor_type,
            shape=(2,),
            byte_strides=(8,),
            access="read",
            layout_units="bytes",
        )
        np.testing.assert_array_equal(
            tensor_output_read.to_numpy(),
            np.asarray(tensor_values),
        )

        vector_type = vd.Vector[vd.f32, 2]
        vector_source = vd.storage.from_values(tensor_values, dtype=vector_type)
        vector_output = vd.storage.zeros(dtype=vector_type, shape=(2,))
        vector_source.view(access="read_write").copy_from_numpy(np.ascontiguousarray(tensor_values, dtype=np.float32))
        copy_vector_tensor_view_through_helper(vector_output, vector_source, grid=(1, 1, 1))
        np.testing.assert_array_equal(
            vector_output.to_numpy(),
            np.asarray(tensor_values),
        )
        for actual, expected in zip(vector_output.to_values(), tensor_values, strict=True):
            np.testing.assert_array_equal(actual, expected)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_multidimensional_aggregate_tensor_dispatch(self, backend: BackendRow) -> None:
        values = tuple(
            ComplexAggregateVertex(
                np.array((float(index), float(index) + 0.5), dtype=np.float32),
                AggregateVertexPayload(
                    vd.i32(index * 3),
                    np.array((index + 0.25, index + 0.75), dtype=np.float32),
                    np.array((index + 1.0, index + 2.0), dtype=np.float32),
                ),
                np.array(((index + 3.0, index + 4.0), (index + 5.0, index + 6.0)), dtype=np.float32),
            )
            for index in range(2 * 4 * 3)
        )
        expected = np.array((23.0, 23.5, 69.0, 23.75, 24.0, 28.0), dtype=np.float32)

        output = vd.storage.zeros(dtype=vd.f32, shape=(6,))
        tensor = vd.storage.from_values(
            tuple(
                tuple(tuple(values[plane * 12 + row * 4 + column] for column in range(4)) for row in range(3))
                for plane in range(2)
            ),
            dtype=ComplexAggregateVertex,
        )
        self.assertEqual(tensor._native_host_array().nbytes, 2 * 3 * 4 * 44)
        inspect_multidimensional_aggregate_tensor_value(output, tensor, grid=(1, 1, 1))
        np.testing.assert_array_equal(output.to_numpy(), expected)


@vd.kernel(workgroup_size=(1, 1, 1))
def fill(
    output: vd.TensorView[vd.f32, (vd.dyn, vd.dyn), vd.write],
    scale: vd.f32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    y = gid[1]
    if x < 3:
        if y < 2:
            output[y, x] = vd.f32(x) + vd.f32(y) * scale


class TensorTests(unittest.TestCase):
    def test_numpy_copy_contract(self) -> None:
        source = np.arange(6, dtype=np.float32).reshape(2, 3)
        tensor = vd.storage.from_numpy(source)
        source.fill(0)
        np.testing.assert_array_equal(tensor.to_numpy(), np.arange(6, dtype=np.float32).reshape(2, 3))
        result = tensor.to_numpy()
        result.fill(0)
        self.assertNotEqual(float(tensor.to_numpy()[1, 2]), 0.0)

    def test_copy_validates_layout(self) -> None:
        tensor = vd.storage.zeros(dtype=vd.f32, shape=(2, 3))
        with self.assertRaises(ValueError):
            tensor.copy_from_numpy(np.zeros((3, 2), dtype=np.float32))


class KernelTests(unittest.TestCase):
    def setUp(self) -> None:
        vd.init(arch=vd.cpu)
        fill.compile_count = 0
        fill._frontend_cache.clear()
        type(fill).clear_cache()

    def test_explicit_grid_and_cache(self) -> None:
        output = vd.storage.zeros(dtype=vd.f32, shape=(2, 3))
        self.assertIsNone(fill(output, 10.0, grid=(3, 2, 1)))
        np.testing.assert_array_equal(
            output.to_numpy(),
            np.array([[0, 1, 2], [10, 11, 12]], dtype=np.float32),
        )
        self.assertEqual(fill.compile_count, 1)
        fill(output, 20.0, grid=(3, 2, 1))
        self.assertEqual(fill.compile_count, 1)

    def test_concurrent_specialize_publishes_one_native_executable(self) -> None:
        with mock.patch.object(fill, "_lower_uncached", wraps=fill._lower_uncached) as lower:
            with ThreadPoolExecutor(max_workers=4) as executor:
                specializations = tuple(executor.map(lambda _: fill.specialize(), range(4)))

        self.assertTrue(all(specialization is specializations[0] for specialization in specializations))
        self.assertEqual(lower.call_count, 1)
        self.assertEqual(fill.compile_count, 1)

    def test_kernel_uses_program_control_boundaries_and_access(self) -> None:
        compiled = fill.specialize()
        parameters = {parameter.name: parameter for parameter in compiled.specialization.executable.parameters}
        self.assertEqual(
            set(parameters),
            {"output", "scale", "__grid_x", "__grid_y", "__grid_z"},
        )
        self.assertEqual(parameters["output"].access, vd._native.ACCESS_WRITE)
        self.assertEqual(tuple(parameters["output"].shape), (0, 0))

    def test_dynamic_kernel_reuses_one_artifact_across_shapes(self) -> None:
        small = vd.storage.zeros(dtype=vd.f32, shape=(2, 3))
        large = vd.storage.zeros(dtype=vd.f32, shape=(4, 5))
        self.assertIsNone(fill(small, 10.0, grid=(3, 2, 1)))
        self.assertIsNone(fill(large, 2.0, grid=(5, 4, 1)))
        self.assertEqual(fill.compile_count, 1)
        np.testing.assert_array_equal(
            small.to_numpy(),
            np.array([[0, 1, 2], [10, 11, 12]], dtype=np.float32),
        )

    def test_warm_dispatch_reuses_specialized_artifact(self) -> None:
        output = vd.storage.zeros(dtype=vd.f32, shape=(2, 3))
        fill(output, 10.0, grid=(3, 2, 1))
        fill(output, 20.0, grid=(3, 2, 1))
        self.assertEqual(fill.compile_count, 1)

    def test_cpu_kernel_uses_in_process_owning_compiler(self) -> None:
        output = vd.storage.zeros(dtype=vd.f32, shape=(2, 3))
        with mock.patch("subprocess.run", side_effect=AssertionError("subprocess prohibited")):
            fill(output, 1.0)
        np.testing.assert_array_equal(
            output.to_numpy(),
            np.array([[0, 1, 2], [1, 2, 3]], dtype=np.float32),
        )

    def test_compiler_test_utility_uses_in_process_owning_compiler(self) -> None:
        with mock.patch("subprocess.run", side_effect=AssertionError("subprocess prohibited")):
            artifact, reflection = compile_kernel_artifact(fill, "vulkan")
        self.assertTrue(artifact)
        self.assertIn('"target":"vulkan"', reflection)

    def test_runtime_reinit_reloads_without_recompiling(self) -> None:
        output = vd.storage.zeros(dtype=vd.f32, shape=(2, 3))
        fill(output, 1.0)
        self.assertEqual(fill.compile_count, 1)
        vd.init(arch=vd.cpu)
        fill(output, 2.0)
        self.assertEqual(fill.compile_count, 1)

    def test_dynamic_tensor_view_shape_reuses_cache(self) -> None:
        first = vd.storage.zeros(dtype=vd.f32, shape=(2, 3))
        second = vd.storage.zeros(dtype=vd.f32, shape=(3, 3))
        fill(first, 1.0, grid=(3, 2, 1))
        fill(second, 1.0, grid=(3, 2, 1))
        self.assertEqual(fill.compile_count, 1)

    def test_device_and_workgroup_float_atomics_contend_in_one_dispatch(self) -> None:
        case = case_by_id("LANG-PAIR-007/workgroup-atomic-contention")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"{case.name}.py"
            path.write_text(case.source, encoding="utf-8")
            kernel = runpy.run_path(path)["main"]
            assert callable(kernel)
            output = vd.storage.zeros(dtype=vd.f32, shape=(2,))
            kernel(output, grid=(4, 1, 1))
        np.testing.assert_array_equal(output.to_numpy(), np.array([16.0, 16.0], dtype=np.float32))

    @covers_case("LANG-DISPATCH-001/zero-grid-axis", layers="F")
    def test_grid_is_inferred_and_validated(self) -> None:
        case = case_by_id("LANG-PAIR-014/injectivity-dynamic-launch")
        dispatch_case = case_by_id("LANG-DISPATCH-001/dynamic-grid")
        invalid_dispatch_case = case_by_id("LANG-DISPATCH-001/zero-grid-axis")
        assert isinstance(dispatch_case.expected, tuple)
        output = vd.storage.zeros(dtype=vd.f32, shape=(2, 3))
        fill(output, 1.0, grid=dispatch_case.expected)
        np.testing.assert_array_equal(
            output.to_numpy(),
            np.array([[0, 1, 2], [1, 2, 3]], dtype=np.float32),
        )
        assert invalid_dispatch_case.expected_diagnostic is not None
        with (
            contract_oracle(invalid_dispatch_case),
            self.assertRaisesRegex(ValueError, invalid_dispatch_case.expected_diagnostic),
        ):
            fill(output, 1.0, grid=(3, 0, 1))
        overlapping = output.view(shape=(2, 2), strides=(1, 1), access="write")
        with self.subTest(case=case.id), self.assertRaisesRegex(ValueError, "overlap|injective"):
            fill(overlapping, 1.0, grid=(2, 2, 1))

    def test_cpu_host_tensor_avoids_device_residency(self) -> None:
        output = vd.storage.zeros(dtype=vd.f32, shape=(2, 3))
        with mock.patch.object(output, "_resident_buffer", side_effect=AssertionError("unexpected residency")):
            fill(output, 2.0)
            fill(output, 3.0)
            output.to_numpy()

    def test_fractal_matches_vectorized_numpy_reference(self) -> None:
        width, height = 4, 3
        time = 0.2
        output = vd.storage.zeros(dtype=vd.f32, shape=(fractal.HEIGHT, fractal.WIDTH))
        fractal.paint(output, time, grid=(width, height, 1))

        y, x = np.mgrid[:height, :width]
        z = np.stack(
            (
                (x.astype(np.float32) / fractal.HEIGHT - 1.0) * 2.0,
                (y.astype(np.float32) / fractal.HEIGHT - 0.5) * 2.0,
            ),
            axis=-1,
        )
        c = np.array((-0.8, np.cos(time) * 0.2), dtype=np.float32)
        iterations = np.zeros((height, width), dtype=np.int32)
        for _ in range(50):
            active = (np.linalg.norm(z, axis=-1) < 20.0) & (iterations < 50)
            squared = np.stack(
                (
                    z[..., 0] * z[..., 0] - z[..., 1] * z[..., 1],
                    z[..., 1] * z[..., 0] * 2.0,
                ),
                axis=-1,
            )
            z = np.where(active[..., None], squared + c, z)
            iterations += active
        expected = 1.0 - iterations.astype(np.float32) * 0.02
        np.testing.assert_allclose(output.to_numpy()[:height, :width], expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
