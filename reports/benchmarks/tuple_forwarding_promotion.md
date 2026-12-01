# Tuple forwarding before private-array promotion

This report measures forwarding Tuple elements before private-array promotion
(`specs/compiler/local_value_lowering.md` 3.1) on the Vernon physics narrowphase, whose EPA keeps its facet arrays in
a Tuple that `put_facet` returns.

## Provenance

- Source revision: VernonDSL `44c80d5` with uncommitted work; Vernon with uncommitted work.
- Platform: Windows 11 (10.0.26300), AMD Ryzen 9 9950X, NVIDIA GeForce RTX 4090.
- Workload: Vernon `frontend/python/engine/physics/tests/test_narrowphase.py`'s random pairs (seed 7), 400 pairs of
  two random shapes (sphere, capsule, box, cylinder), one pair per world, f32.
- Method: Python-mode `NarrowPhase` calls (kind sort and contact kernel), mean over 10 calls after one warm-up,
  synchronized by a readback of the contact counts.

## Results

Time per call at 400 pairs (ms):

| Backend | Before forwarding | After forwarding |
|---|---|---|
| CUDA | 41.4 | 1.20 |
| DirectX 12 | 94 | 11.2 |
| Vulkan | 259 | 8.39 |

Before forwarding, the facet arrays stayed in registers because `put_facet` returns them in a Tuple. The cost then
grew with the arrays' capacity rather than the iterations run: at the same 128-iteration cap, 72 facet slots took
6.4 ms on CUDA and 264 slots took 41 ms. In the CUDA PTX, each extra facet slot added 12 local stores and 8 selects
for the alive flags alone, which is the register form's copy at each dynamic read and its rebuild at each update.
