# Sharing storages with DLPack consumers

A `TensorStorage` exports its CUDA buffer through the
[DLPack](https://dmlc.github.io/dlpack/latest/) protocol, so
`torch.from_dlpack(storage)` (or CuPy, JAX) views Vernon memory without a copy.
Reinforcement learning is the user: a training loop keeps observations, rewards
and actions in Vernon storages that the simulator's Program reads and writes,
and the policy reads and writes the same bytes through torch views.

## Surface

- `TensorStorage.__dlpack_device__()` returns `(2, index)`, the CUDA device
  of the current session, and raises `BufferError` when that session is not
  CUDA. The capsule carries the same index.
- `TensorStorage.__dlpack__(*, stream=None, max_version=None, dl_device=None,
  copy=None)` returns a `dltensor` capsule over the storage's buffer in the
  current session. The capsule is the unversioned one; consumers that request
  `max_version` accept it.

Export is the only direction. Vernon has no `from_dlpack`: the state a
simulation owns lives in Vernon storages, and a consumer writes into a
shared storage instead of handing Vernon its own memory. Importing would add
foreign-allocation lifetimes and stream ownership to every residency for no
workload that needs it.

## What exports

- The current session is CUDA. Other backends raise `BufferError`: a Vulkan,
  D3D12, Metal or OpenGL buffer has no address a CUDA consumer can use without
  external-memory interop, and a CPU session keeps its elements in the host
  array, which NumPy already shares through the buffer protocol.
- The element is a scalar: `f16`, `f32`, `f64`, signed and unsigned integers,
  or `bool` (DLPack's 8-bit bool). Struct and tangent storages raise
  `BufferError`, as DLPack has no record type.
- The storage is not empty, so it has a device buffer.
- `copy=True` and a `dl_device` other than the session's raise `BufferError`.

The tensor has the storage's shape, row-major, with no strides (contiguous).

## Leases

Each export starts a lease that the capsule's owner object holds; it ends when
the consumer frees the tensor. The lease keeps the storage, its device buffer
and the session alive.

Vernon versions a storage's copies, and a consumer's writes bypass that
versioning, so while any lease lives the CUDA buffer is the storage's only
valid copy:

- Export materializes the CUDA residency with read-write access first: host
  writes not yet uploaded are uploaded, and a newer copy on another session
  migrates.
- Vernon kernels and Programs on the same session read and write the buffer as
  usual and publish their writes.
- Use from another session raises, as it would migrate a copy the consumer may
  be changing.
- Host reads and writes raise. Read through the consumer instead
  (`tensor.cpu()`), or drop the views first.
- A write that a live pullback must preserve raises, because preserving moves
  the storage to new memory and the views would keep the old memory.
- When a lease ends, the CUDA buffer is published as the latest write over the
  whole storage, so the next host read downloads what the consumer wrote. An
  export that fails before the capsule exists ends its lease without
  publishing, since no consumer could have written.

## Ordering

The CUDA HAL retains the primary context and submits on a blocking stream.
Work on the legacy default stream, which torch uses unless told otherwise,
orders after Vernon's earlier submissions and before its later ones without a
host wait, and Vernon's launches are submitted when they are called. So
`stream=None` and `stream=1` need nothing.

For any other stream, export waits for Vernon's pending writes to the storage,
and a consumer that writes on its own stream synchronizes it before Vernon's
next launch reads the storage. Vernon does not record CUDA events into foreign
streams; doing so would put a per-call dependency on the consumer's stream
handle into every launch.

## Dependencies

nanobind's `nb::ndarray` builds the capsule over `HalBuffer::address()`, so
export adds no dependency. torch is only a test dependency, the
`dlpack-tests` dependency group (`uv sync --group dlpack-tests`, from the
PyTorch CUDA index on Windows and Linux); the DLPack tests skip without it or
without CUDA.
