from __future__ import annotations

from typing import Annotated

import vernon_dsl as vd

REAL = vd.specialization("REAL", vd.type)
N = vd.specialization("N", vd.i32)


@vd.kernel(workgroup_size=(1, 1, 1))
def packed_lower_sums(
    matrices: vd.TensorView[REAL, (vd.dyn, N, N), vd.read],
    sums: vd.TensorView[REAL, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    w = gid[0]
    packed = vd.tensor.zeros(REAL, (N * (N + 1) // 2,))
    for i in range(N):
        for j in range(i + 1):
            packed = packed.at[i * (i + 1) // 2 + j].set(matrices[w, i, j])
    total = REAL(0.0)
    for k in vd.static(range(N * (N + 1) // 2)):
        total = total + packed[k]
    sums[w] = total


@vd.params
class RowInputs:
    rows: vd.TensorView[REAL, (vd.dyn, N), vd.read]
    scale: vd.TensorView[REAL, (vd.dyn,), vd.read]


@vd.params
class RowOutputs:
    sums: vd.TensorView[REAL, (vd.dyn,), vd.write]


@vd.kernel(workgroup_size=(1, 1, 1))
def scaled_row_sums(
    inputs: RowInputs,
    outputs: RowOutputs,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    w = gid[0]
    total = REAL(0.0)
    for k in range(N):
        total = total + inputs.rows[w, k]
    outputs.sums[w] = total * inputs.scale[w]


class ScaledRowSums(vd.Module):
    def __init__(self, real, size: int) -> None:
        super().__init__()
        self.real = real
        self.size = size

    def forward(self, inputs: RowInputs, outputs: RowOutputs, count: vd.u32) -> None:
        scaled_row_sums(inputs, outputs, grid=(count, 1, 1), specializations={REAL: self.real, N: self.size})


scaled_row_sums_asset = vd.program_asset(id="tests/scaled_row_sums", program=ScaledRowSums(vd.f64, 4))


class RepeatedSums(vd.Module):
    def __init__(self, real, size: int) -> None:
        super().__init__()
        self.real = real
        self.size = size

    def forward(self, matrices, sums, count: vd.u32) -> None:
        for _ in range(2):
            packed_lower_sums(matrices, sums, grid=(count, 1, 1), specializations={REAL: self.real, N: self.size})


class HeldSpecializations(vd.Module):
    def __init__(self, real, size: int) -> None:
        super().__init__()
        self.specializations = {REAL: real, N: size}

    def forward(self, matrices, sums, count: vd.u32) -> None:
        packed_lower_sums(matrices, sums, grid=(count, 1, 1), specializations=self.specializations)


class LocalSpecializations(vd.Module):
    def __init__(self, real, size: int) -> None:
        super().__init__()
        self.real = real
        self.size = size

    def forward(self, matrices, sums, count: vd.u32) -> None:
        specializations = {REAL: self.real, N: self.size}
        packed_lower_sums(matrices, sums, grid=(count, 1, 1), specializations=specializations)


local_specializations_asset = vd.program_asset(
    id="tests/local_specializations", program=LocalSpecializations(vd.f32, 5)
)
