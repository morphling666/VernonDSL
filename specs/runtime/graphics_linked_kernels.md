# Linked kernel launches on graphics devices

Status: accepted design. It extends the one-node linked launch of
[`architecture_v2.md`](architecture_v2.md) from the CPU and CUDA to every
graphics device (Vulkan, D3D12, OpenGL, Metal), so that an eager kernel
call costs about the same on every GPU backend.

## Problem

On the CPU and CUDA, a kernel called with an explicit grid and no
specializations links after its first call as a one-node schedule over its
kernel fragment (`_ScheduleKernel`). Later calls pack Python values into
the schedule's record natively and submit it. On a graphics device that
fragment does not exist: Stages there are passes, not functions with a
parameter list. So every call takes the Program path instead. Python
normalizes the arguments, resolves the boundary values, takes a borrow
lease, prepares each argument through a `ProgramInvocationBuilder`, and
then calls the executable's linked forward schedule. Most of a launch's
host time is spent in that work, not in the submission.

## Design

The executable's forward graph already links on a graphics device as a
pass schedule. Its record holds one `VernonProgramArgument` per ARGUMENT
slot, and `_ProgramSchedule` calls it. A linked graphics kernel is that
schedule plus a native argument record, `_ProgramKernel`:

- **Slot descriptions.** When a schedule is linked from an executable on a
  graphics device, the runtime describes each ARGUMENT slot by its Program
  boundary (`vernonScheduleArgumentSlot`, `vernonScheduleSlotShape`):
  - a buffer StorageView boundary is a BUFFER slot with its element dtype,
    element size, rank and declared extents (dynamic ones as -1);
  - a scalar Value boundary is a SCALAR slot with its dtype and size.

  A BUFFER slot's access is the boundary's access, not the fragment slot's.
  The fragment gives every input slot read access. A read_write view that a
  pass rewrites is an input, and its write still has to be published. If
  any slot is of another kind (a Struct or Tensor value, a texture, a
  sampler, a tape) or has no boundary, the schedule describes no slots and
  the kernel stays on the Program path.
- **Argument order.** At link time, each slot's boundary path is mapped to
  a kernel parameter, or to a grid axis for `__grid_x`, `__grid_y` and
  `__grid_z`. A call takes the kernel's own arguments and grid, as
  `_ScheduleKernel.call` does, so `Kernel.__call__` is the same on every
  backend.
- **Packing and publication** are those of the CPU and CUDA linked call.
  A buffer argument binds the owner's residency in the session by its HAL
  buffer reference. The residency must hold the owner's current version,
  with no host writes pending. A written owner bound twice makes the call
  fall back, because the Program path rejects such a call and reports why.
  After submission, each written owner's version advances, and its
  residency records the call's timeline point. Any value outside these
  rules makes `call` return false without running anything. The caller
  then runs the kernel as a Program, which reports the error or makes the
  data current, so a kernel's first call on fresh data falls back once.
- **Lifetime.** A linked schedule keeps its executable, and so the
  session's device, alive. The session's partition of the kernel artifact
  cache owns the link, and the kernel holds only a weak reference to it.
  A link therefore ends with its session; it does not keep the device of
  every session the kernel ran in alive. This applies to the CPU and CUDA
  links as well.

Nothing here is specific to one graphics API. The pass schedule, its
recording cache and its submission are the HAL device's, so Vulkan, D3D12,
OpenGL and Metal take the same path.

## Limits

- As on the CPU and CUDA, these kernels stay on the Program path: those
  with Struct, Tensor-by-value or texture arguments, results, autodiff
  tapes, specializations, or `grid=None`.
- A call still costs one submission. A schedule with many dependent
  dispatches is one Program call: its passes are recorded once and
  submitted together, so a chain of launches costs one submission, not one
  per launch.
