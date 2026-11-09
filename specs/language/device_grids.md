# Device grids

Status: implemented on CPU, CUDA, Vulkan, D3D12, OpenGL and OpenGL ES (tests in `python/tests/test_device_grid.py`
and `python/tests/test_device_library.py`). The Metal path is written but has not run.

A launch normally takes its workgroup counts from the host: `kernel(..., grid=(x, y, z))`. A launch whose counts
come from an earlier launch takes them from a device tensor instead:

```python
groups = self.counts(count)                           # lib.WorkgroupCounts: (3,) u32 on the device
gather(groups, count, indices, values, output, grid=groups)
```

`grid` names a TensorStorage or TensorView holding (x, y, z) workgroup counts; any other `grid` is a host grid. The
kernel bounds its own work against the count it was given, as with any grid that rounds up, and declares no capacity.

## Rules

- **The counts are an argument of the same call**, bound to a `TensorView[u32, (3,), read]` parameter. Being an
  argument lets every backend bind and track the buffer through the existing binding path (barriers, resource
  states, liveness, cooking) with nothing added for it. The parameter is part of the kernel's signature by design: a
  kernel that is also launched with host grids declares it and need not read it.
- **The counts are read-only for the call.** Every parameter the counts are bound to reads them, so the call writes
  no buffer its dispatch reads its counts from. A `grid` that is not one of the call's arguments, or is bound to a
  parameter of another type or access, raises `TypeError`, both eagerly and in a Module; a cooked Program whose node
  names other counts fails to load.
- **The counts are three contiguous u32.** A view with another stride or an unaligned offset fails the call.
- **A zero count dispatches nothing.** Host grids still require three positive integers; device counts of zero
  are the normal empty case and launch no workgroup on any backend.
- **Not supported with device counts:** reverse mode (Program VJP rejects the node), tapes, kernel results,
  element grids, linearized grids, and arguments that broadcast over the dispatch's invocations, all of which are
  sized before the counts exist.
- **Bounds are the caller's.** The device counts are trusted. `lib.WorkgroupCounts(per_group, capacity)` clamps to
  the workgroups that cover `capacity`, so a count past what the storages hold launches nothing outside them. The
  counts are 1 on every axis of the kernel's `unit_grid_axes`, which its lane-exclusive stores rely on; the CPU and
  CUDA, which read the counts on the host, fail the call otherwise, and a graphics device dispatches them as given.

## Per backend

| Backend | Dispatch |
|---|---|
| Vulkan | `vkCmdDispatchIndirect` from the argument's buffer and byte offset |
| D3D12 | `ExecuteIndirect` with the dispatch signature, buffer in `INDIRECT_ARGUMENT` state |
| OpenGL, OpenGL ES | `glDispatchComputeIndirect` with the buffer bound to `GL_DISPATCH_INDIRECT_BUFFER` |
| Metal | `dispatchThreadgroupsWithIndirectBuffer` (untested) |
| CPU | reads the three counts from the argument when the dispatch runs |
| CUDA | copies the counts device-to-host and syncs the stream before the launch; recordings with device counts are not captured into CUDA graphs |
| Eager call (outside a Module) | reads the counts back on the host and launches with them |

## Design

The compiler and kernel ABI carry nothing for device grids. A program node records only which of its arguments
holds the counts (the `grid_counts` attribute of `vernon_program.compute`, whose `grid` is then [1, 1, 1], cooked as
the manifest operation's `workgroup_counts` argument index). The pass planner resolves that argument's buffer and
offset once, and each graphics runtime turns them into its indirect dispatch. This mirrors draw streams, whose
records and counts are device buffers passed at the call with no shader involvement: an indirect dispatch changes
only how the command is recorded, so it belongs to the runtime. Declaring a device grid on the kernel would tie a
kernel to one way of being launched and add a capacity the dispatch does not need, since the indirect command
already bounds the launch and the kernel bounds its own work.

CUDA has no indirect launch, so it reads the counts back. A device-side launch (dynamic parallelism) or a kernel
over the capacity that exits early would avoid the sync, at the cost of a second CUDA-only launch path.
