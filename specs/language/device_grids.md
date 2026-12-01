# Device grids

Status: implemented on CPU, CUDA, Vulkan, D3D12, OpenGL and OpenGL ES (tests in `python/tests/test_device_grid.py`
and `python/tests/test_device_library.py`). The Metal path is written but has not run.

A launch normally takes its workgroup counts from the host: `kernel(..., grid=(x, y, z))`. A launch whose counts
come from an earlier launch takes them from a device tensor instead:

```python
groups = self.counts(count)                    # lib.WorkgroupCounts: (3,) u32 on the device
gather(count, indices, values, output, grid=groups)
```

`grid` names a TensorStorage or TensorView holding (x, y, z) workgroup counts; any other `grid` is a host grid. The
kernel bounds its own work against the count it was given, as with any grid that rounds up, and declares no capacity
and no parameter for the counts.

## Rules

- **The counts are an operand of the dispatch, not of the kernel.** Any u32 (3,) buffer or view may be the `grid`.
  A kernel may also take the same buffer as a read argument when it needs the counts; nothing requires it.
- **The counts are read-only for the call.** No parameter the call writes binds the buffer the counts are read
  from. Counts that are not three u32, or that the call writes, raise `TypeError`, both eagerly and in a Module; a
  cooked Program whose node reads other counts fails to load.
- **The counts are three contiguous u32.** A view with another stride or an unaligned offset fails the call.
- **A zero count dispatches nothing.** Host grids still require three positive integers; device counts of zero
  are the normal empty case and launch no workgroup on any backend.
- **Not supported with device counts:** reverse mode (Program VJP rejects the node), tapes, kernel results,
  element grids, linearized grids, and arguments that broadcast over the dispatch's invocations, all of which are
  sized before the counts exist.
- **Bounds are the caller's.** The device counts are trusted. `lib.WorkgroupCounts(per_group, capacity)` clamps to
  the workgroups that cover `capacity`, so a count past what the storages hold launches nothing outside them. The
  counts are 1 on every axis of the kernel's `unit_grid_axes`, which its lane-exclusive stores rely on; the CPU
  fails the call otherwise, and the GPUs dispatch them as given.

## Per backend

| Backend | Dispatch |
|---|---|
| Vulkan | `vkCmdDispatchIndirect` from the counts' buffer and byte offset |
| D3D12 | `ExecuteIndirect` with the dispatch signature, buffer in `INDIRECT_ARGUMENT` state |
| OpenGL, OpenGL ES | `glDispatchComputeIndirect` with the buffer bound to `GL_DISPATCH_INDIRECT_BUFFER` |
| Metal | `dispatchThreadgroupsWithIndirectBuffer` (untested) |
| CPU | reads the three counts from the record when the dispatch runs |
| CUDA | launches the kernel's compiler-generated `__vernon_counted` twin over a fixed resident grid (SMs × occupancy), whose blocks loop over the workgroups of the device counts; the launch is graph-capturable. A kernel without the twin reads the counts back and syncs the stream |
| Eager call (outside a Module) | reads the counts back on the host and launches with them |

## Design

The kernel ABI carries nothing for device grids. A program node's counts are a trailing unnamed operand of
`vernon_program.compute` after the operands its `operand_names` name, and its `grid` is then [1, 1, 1]. The cooked
manifest operation's `workgroup_counts` indexes a read access of the node, which the lowering shares with a kernel
argument reading the same value or appends. Being an access lets every backend track the buffer through the
existing paths (barriers, resource states, liveness, cooking) with nothing added for it, while leaving the kernel's
signature free of a parameter only its launch needs; a kernel that is also launched with host grids does not change.

The pass planner resolves the counts through a trailing entry of the pass parameter tables, after the Stage
parameters, and each graphics runtime turns the buffer and offset into its indirect dispatch. The counts are part
of a recording's cache key, so a recording is never replayed against another counts buffer. A linked fragment
(CPU, CUDA) gives the counts a record region of their own (address, offset, extent, stride), which the dispatch
reads like any binding. This mirrors draw streams, whose records and counts are device buffers passed at the call
with no shader involvement: an indirect dispatch changes only how the command is recorded, so it belongs to the
runtime. Declaring a device grid on the kernel would tie a kernel to one way of being launched and add a capacity
the dispatch does not need, since the indirect command already bounds the launch and the kernel bounds its own work.

CUDA has no indirect launch. The counted twin keeps the launch on the device at the cost of a resident grid whose
idle blocks exit after one read of the counts, about 3 µs per launch against 25 µs for a readback and sync.
Dynamic parallelism would need the device runtime linked into every module.
