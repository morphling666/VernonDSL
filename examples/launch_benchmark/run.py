"""Per-launch cost of dependent kernel launches: eager calls of one kernel, and Modules that chain N calls of it.

Usage: python examples/launch_benchmark/run.py {cpu,cuda,vulkan,directx} [N ...]
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile
import time
from typing import Any

import numpy as np
import vernon_dsl as vd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from kernels import bump  # noqa: E402

ARCHES = {"cpu": vd.cpu, "cuda": vd.cuda, "vulkan": vd.vulkan, "directx": vd.directx}
SIZE = 4096
GRID = (SIZE // 64, 1, 1)
VIEW = "vd.TensorView[vd.f32, (vd.dyn,), vd.read_write]"


def chain(directory: pathlib.Path, nodes: int) -> Any:
    """A Module whose forward makes `nodes` dependent calls of `bump`, loaded from a generated source file."""
    body = "\n".join(f"        bump(a, grid={GRID})" for _ in range(nodes))
    path = directory / f"chain_{nodes}.py"
    path.write_text(
        "import vernon_dsl as vd\nfrom kernels import bump\n\n\nclass Chain(vd.Module):\n"
        f"    def forward(self, a: {VIEW}) -> None:\n{body}\n"
    )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Chain()


def per_call(call: Any, a: vd.TensorStorage, reps: int) -> tuple[float, float]:
    """Microseconds per call to issue `reps` calls, and per call including the final readback."""
    start = time.perf_counter()
    for _ in range(reps):
        call()
    issued = time.perf_counter() - start
    a.view(shape=(1,)).to_numpy()
    total = time.perf_counter() - start
    return 1e6 * issued / reps, 1e6 * total / reps


def main() -> None:
    name = sys.argv[1]
    counts = [int(value) for value in sys.argv[2:]] or [1, 8, 64]
    vd.init(arch=ARCHES[name])
    a = vd.storage.from_numpy(np.zeros(SIZE, np.float32))
    calls = 0

    def eager() -> None:
        bump(a, grid=GRID)

    for _ in range(5):
        eager()
    issued, total = per_call(eager, a, 200)
    calls += 205
    print(f"{name} eager: issue {issued:.1f} us/launch, with sync {total:.1f}, linked {bump._linked is not None}")

    with tempfile.TemporaryDirectory() as directory:
        for nodes in counts:
            step = chain(pathlib.Path(directory), nodes)
            for _ in range(3):
                step(a)
            reps = max(20, 2000 // nodes)
            issued, total = per_call(lambda step=step: step(a), a, reps)
            idle = []
            for _ in range(20):
                start = time.perf_counter()
                step(a)
                a.view(shape=(1,)).to_numpy()
                idle.append(time.perf_counter() - start)
            calls += nodes * (3 + reps + 20)
            print(
                f"{name} module {nodes} nodes: issue {issued:.1f} us/call, back to back {total:.1f} us/call "
                f"({total / nodes:.2f} us/node), idle call and sync {1e6 * float(np.median(idle)):.1f} us"
            )

    value = float(a.view(shape=(1,)).to_numpy()[0])
    print(f"value {value:.0f}, expected {calls}")
    if value != calls:
        sys.exit(1)


if __name__ == "__main__":
    main()
