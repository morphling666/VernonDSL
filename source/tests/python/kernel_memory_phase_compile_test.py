from __future__ import annotations

from vernon_dsl import _native as native
from vernon_dsl.frontend.compiler import compile_source

SOURCE = """
from typing import Annotated
from vernon_dsl import *

@kernel(workgroup_size=(8, 1, 1))
def cross_lane_device_epoch(
    scratch: TensorView[f32, (dyn,), read_write],
    output: TensorView[f32, (dyn,), write],
    gid: Annotated[Tensor[u32, (3,)], builtin("global_invocation_id")],
    lid: Annotated[Tensor[u32, (3,)], builtin("local_invocation_id")],
) -> None:
    index = gid[0]
    scratch[index] = 1.0
    BARRIER()
    neighbor = index - lid[0] + (lid[0] + 1) % 8
    output[index] = scratch[neighbor]
"""


def _compile(barrier: str):
    module = compile_source(SOURCE.replace("BARRIER", barrier), "kernel_memory_phase_compile_fixture.py")
    return native.Compiler().compile_program_result(module, native.Target.CPU)


def main() -> None:
    result = _compile("workgroup_barrier")
    assert not result.ok, "cross-lane device communication across a workgroup barrier unexpectedly compiled"
    assert "storage_barrier()" in result.diagnostics, result.diagnostics
    assert "multi-kernel graph" in result.diagnostics, result.diagnostics
    result = _compile("storage_barrier")
    assert result.ok, result.diagnostics


if __name__ == "__main__":
    main()
