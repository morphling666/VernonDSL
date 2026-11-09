# Batched 18x18 Cholesky

Gate for the local-value foundations (dynamically indexed local Tensors promoted
to private arrays, static loops, sub-tensor loads and stores, device
`vd.tensor.zeros`/`eye`): an 18x18 Cholesky for each of 4096 environments under 0.1 ms on
CUDA and faster than numpy's batched Cholesky on the CPU backend.

## Provenance

- Source: VernonDSL `44c80d5` plus the uncommitted local-value change set
  (`VernonPromoteLocalTensors`, `tensor.insert` lowering of `.at`, `vd.static`,
  sub-tensor values, device `vd.tensor.zeros`/`full`/`eye`).
- Command: `python benchmarks/batched_cholesky.py cpu cuda vulkan directx`
  (defaults `--count 4096 --reps 20`), launched on the desktop session through
  `scripts/run_on_desktop.ps1` of the Vernon repository.
- Workload: f32 SPD matrices `b @ b.T + 18 I`, `b` standard normal, seed 0; one
  invocation per matrix, workgroup 64.
- Platform: Windows 11 (10.0.26300), AMD Ryzen 9 9950X, NVIDIA GeForce RTX 4090,
  driver 610.88. Release build with Visual Studio 2022.
- Method: one warm-up call, then 20 eager launches; the clock stops after
  reading back one 18x18 row, which waits for the last launch without
  downloading the output. numpy times `np.linalg.cholesky` on the same batch.
  `dynamic` keeps runtime loops and `m.at[i, j].set(...)`; `static` expands the
  loops with `vd.static` and stores the factor with `out[e] = lower`;
  `launch_only` copies one element per invocation.

## Results (ms per launch)

| Backend | dynamic | static | launch_only |
|---------|--------:|-------:|------------:|
| numpy   | 5.958   |        |             |
| CPU     | 1.803   | 0.790  | 0.007       |
| CUDA    | 0.090   | 0.050  | 0.014       |
| Vulkan  | 0.642   | 0.651  | 0.604       |
| D3D12   | 0.645   | 0.647  | 0.641       |

Maximum absolute error against numpy is at most 1.43e-06 everywhere.

Before the change the same factorization (runtime loops and `.at`) took
CUDA 9.4 ms, Vulkan 23 ms, D3D12 15.6 ms and CPU 255 ms.

Both gates hold. The Vulkan and D3D12 times equal their `launch_only` times, so
their remaining cost is the per-launch overhead that the launch-cost foundation
item addresses, not the factorization.
