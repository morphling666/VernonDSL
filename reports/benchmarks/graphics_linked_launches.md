# Linked kernel launches on Vulkan and D3D12

The cost of a dependent compute launch on Vulkan and D3D12 after eager kernel
calls link as their executable's pass schedule
([`specs/runtime/graphics_linked_kernels.md`](../../specs/runtime/graphics_linked_kernels.md)),
against CUDA, which links them over the kernel fragment
([`linked_schedules_cuda.md`](linked_schedules_cuda.md)).

## Provenance

- Source revision: VernonDSL `44c80d5` with uncommitted work (`-dirty`);
  compiler contract 1, Program version 2, release 0.1.2. Release build of
  `windows_build`.
- Command: `python examples/launch_benchmark/run.py <arch> 1 8 64` from the
  repository root with `PYTHONPATH=python`, for `cuda`, `vulkan` and
  `directx`, each run on the interactive desktop.
- "Before": the same command on the same build with `Kernel._link` replaced by
  a no-op, so every eager call runs the Program path (wrapper script, not
  saved).
- Platform: Windows 11 (10.0.26300), AMD Ryzen 9 9950X, NVIDIA GeForce RTX
  4090, driver 610.88 (WDDM), used by all three backends; Python 3.11.9,
  numpy 1.26.4.
- Workload: `bump`, a 64-wide kernel that adds 1 to each of 4096 f32
  elements of one read-write view, so each launch depends on the previous one.
- Method: eager rows issue 200 launches after 5 warm-up launches, then read one
  element back; the time per launch includes that readback. Module rows call a
  Module whose `forward` makes N calls of `bump`, back to back,
  `max(20, 2000 / N)` times after 3 warm-up calls, then read back. "Idle" is the
  median of 20 calls, each followed by its own readback. Every run checks the
  final element against the number of launches made.

## Results (µs)

| path | Vulkan | D3D12 | CUDA |
|---|---:|---:|---:|
| eager launch, before | 425 | 434 | |
| eager launch | 22.3 | 31.1 | 6.3 |
| Module, 1 node | 51.7 | 52.2 | 11.7 |
| Module, 8 nodes, per node | 8.10 | 7.31 | 7.85 |
| Module, 64 nodes, per node | 3.26 | 2.69 | 2.14 |
| Module, 1 node, idle call and readback | 241 | 167 | 38.3 |

- **Eager launches.** They are about 19x cheaper on Vulkan and 14x on D3D12
  than on the Program path, but still 3.5x and 4.9x CUDA's. Timed with probes
  in the Vulkan device (not saved), `vkQueueSubmit` takes about 8 µs of each
  launch, under one fence per submission; packing the argument record,
  planning the pass and collecting the submission take the rest.
- **Dependent launches in one Module** cost about as much as on CUDA: at 64
  nodes, 3.3 µs per node on Vulkan and 2.7 µs on D3D12 against 2.1 µs.

## What remains

- **Submission per eager launch.** Each eager launch is one queue submission
  with its own fence. Deferring submissions until a readback, a wait or
  another queue's use would let one submission carry many launches, as one
  Module call already does.
- **Idle round trip.** One Module call followed by a readback takes 167 to
  241 µs on the graphics devices against 38 µs on CUDA; the readback, not the
  launch, dominates it.
