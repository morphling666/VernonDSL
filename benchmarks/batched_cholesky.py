"""Batched 18x18 Cholesky: one factorization per invocation, against numpy's batched `np.linalg.cholesky`.

Run from the repository root with `python benchmarks/batched_cholesky.py [cpu cuda vulkan directx]`. GPU backends on
a Windows SSH session need the logged-in desktop (`run_on_desktop.ps1`). The timed loop issues `--reps` launches and
waits by reading back one row, so it measures device time plus launch cost, not the readback of the whole output.
"""

from __future__ import annotations

import argparse
import time
from typing import Annotated, Any

import numpy as np
import vernon_dsl as vd

SIZE = 18


@vd.kernel(workgroup_size=(64, 1, 1))
def cholesky_dynamic(
    a: vd.TensorView[vd.f32, (vd.dyn, 18, 18), vd.read],
    out: vd.TensorView[vd.f32, (vd.dyn, 18, 18), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    e = gid[0]
    if e < count:
        m = a[e]
        for j in range(18):
            s = m[j, j]
            for k in range(j):
                s = s - m[j, k] * m[j, k]
            m = m.at[j, j].set(vd.sqrt(s))
            for i in range(j + 1, 18):
                t = m[i, j]
                for k in range(j):
                    t = t - m[i, k] * m[j, k]
                m = m.at[i, j].set(t / m[j, j])
        for i in range(18):
            for j in range(18):
                out[e, i, j] = m[i, j] if j <= i else 0.0


@vd.kernel(workgroup_size=(64, 1, 1))
def cholesky_static(
    a: vd.TensorView[vd.f32, (vd.dyn, 18, 18), vd.read],
    out: vd.TensorView[vd.f32, (vd.dyn, 18, 18), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    e = gid[0]
    if e < count:
        m = a[e]
        lower = vd.tensor.zeros(vd.f32, (18, 18))
        for j in vd.static(range(18)):
            s = m[j, j]
            for k in vd.static(range(j)):
                s = s - lower[j, k] * lower[j, k]
            d = vd.sqrt(s)
            lower = lower.at[j, j].set(d)
            r = 1.0 / d
            for i in vd.static(range(j + 1, 18)):
                t = m[i, j]
                for k in vd.static(range(j)):
                    t = t - lower[i, k] * lower[j, k]
                lower = lower.at[i, j].set(t * r)
        out[e] = lower


@vd.kernel(workgroup_size=(64, 1, 1))
def launch_only(
    a: vd.TensorView[vd.f32, (vd.dyn, 18, 18), vd.read],
    out: vd.TensorView[vd.f32, (vd.dyn, 18, 18), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    e = gid[0]
    if e < count:
        out[e, 0, 0] = a[e, 0, 0]


ARCHITECTURES: dict[str, Any] = {"cpu": vd.cpu, "cuda": vd.cuda, "vulkan": vd.vulkan, "directx": vd.directx}
KERNELS = {"dynamic": cholesky_dynamic, "static": cholesky_static, "launch_only": launch_only}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("backends", nargs="*", default=list(ARCHITECTURES))
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--reps", type=int, default=20)
    arguments = parser.parse_args()
    count, reps = arguments.count, arguments.reps
    rng = np.random.default_rng(0)
    b = rng.standard_normal((count, SIZE, SIZE)).astype(np.float32)
    a = (b @ b.transpose(0, 2, 1) + SIZE * np.eye(SIZE, dtype=np.float32)).astype(np.float32)
    start = time.perf_counter()
    for _ in range(reps):
        reference = np.linalg.cholesky(a)
    print(f"numpy {1e3 * (time.perf_counter() - start) / reps:.3f} ms")
    grid = ((count + 63) // 64, 1, 1)
    for backend in arguments.backends:
        vd.init(arch=ARCHITECTURES[backend])
        source = vd.storage.from_numpy(a)
        out = vd.storage.zeros(dtype=vd.f32, shape=(count, SIZE, SIZE))
        for name, kernel in KERNELS.items():
            kernel(source, out, count, grid=grid)
            error = np.abs(out.to_numpy() - reference).max() if name != "launch_only" else 0.0
            start = time.perf_counter()
            for _ in range(reps):
                kernel(source, out, count, grid=grid)
            out.view(shape=(1, SIZE, SIZE)).to_numpy()
            elapsed = 1e3 * (time.perf_counter() - start) / reps
            print(f"{backend} {name} {elapsed:.3f} ms  max error {error:.2e}")


if __name__ == "__main__":
    main()
