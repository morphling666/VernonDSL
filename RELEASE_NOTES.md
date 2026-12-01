# VernonDSL 0.1.3 release notes

VernonDSL 0.1.3 uses Compiler Contract 1 and Program Version 2. The previous
release is 0.1.2, whose cooked assets used Program Version 1; they are rejected
and must be recooked.

## Runtime

- Programs execute as linked schedules over one hardware abstraction layer
  (`VernonHal.h`, `VernonSchedule.h`) with CPU, CUDA, Vulkan, OpenGL, DirectX 12
  and Metal devices.
- The RHI, RuntimeCore and Program invocation runtime were removed, together
  with `VernonRHI.h`, `VernonRHI.hpp`, `VernonRuntimeCore.h` and
  `VernonRuntimeRHIAdapter.h`. `VernonRuntime.h` and `VernonRuntimeProvider.h`
  changed accordingly; embedders must port to the schedule API.
- Composed Programs take their ABI from their nodes and link node by node on
  every device.
- Graphics gained stored scopes, packet batches and draw payloads that replay
  recorded native commands; an `instance_count` of 0 draws nothing.
- More texture formats, including block-compressed formats.

## Language and compiler

- Host language: `@vd.host` functions and classes run as Python in development
  and compile ahead of time to native or wasm32 objects.
- Values are updated functionally: `v.at[...].set/add` for Tensors and
  `vd.replace` for Structs. Numpy-style selections work on Tensors and
  TensorStorages.
- Workgroup kernels: barriers (CPU lanes run as coroutines), workgroup storage
  validation, and workgroup sizes from specializations.
- `vd.param`, type specialization and new intrinsics.
- Device library: radix sort, counted sorts and block sort.
- A process and on-disk Stage cache keyed by entry, target, layout and MLIR.
- Shared helpers stay functions until LLVM, which cuts compile time on large
  kernels without slowing generated code.

## Autodiff

- Several nodes can accumulate into one Value gradient, for every Value type on
  CPU and GPU.
- An output written more than once in a loop consumes its cotangent once per
  element.
- Cotangents bind at their logical shape on every backend.

## Testing

- `vernon_dsl.testing` provides a reference interpreter, differential and
  metamorphic testing, a program generator, frontend fuzzing and VJP gradient
  checks. Minimized compiler-bug regressions run on every backend.

## Distribution

The release target is wheel-only:

- CPython 3.11 through 3.14;
- Windows x64;
- Linux x86_64 and aarch64, manylinux2014 (glibc 2.17 or newer);
- Apple Silicon macOS 15 or newer.

Linux wheels were previously tagged `manylinux_2_35` and did not install on
older distributions. They are now built against glibc 2.17 and are tested on
Ubuntu 18.04 (glibc 2.27, the JetPack 4 base) and Rocky Linux 8 (glibc 2.28).
NumPy's own wheels set the effective floor at glibc 2.27 for Python 3.13 and
3.14.

GPU drivers, Vulkan loaders/ICDs, and window-system contexts are not bundled.
Runtime availability depends on the selected backend and host capabilities.
CUDA kernels are PTX ISA 6.0 for `sm_50` and newer, which CUDA 9.0 and newer
drivers accept; this covers JetPack 4 (CUDA 10.2, `sm_53`), although no
Jetson hardware is part of the release gates.

The Runtime provides offscreen graphics and host readback. Swapchain/window
presentation, CPU rasterization, CUDA image/sampler support, GPU f16, graphics
VJP, and guaranteed concurrent multi-frame execution are outside the current
contract.

## Compatibility

0.1.3 changes the public Runtime C API listed above. Artifacts from older
compiler or Program contracts are rejected rather than translated. Runtime
embedders rebuild the bundled Runtime source together with each VernonDSL
release.

Public API, compatibility, support, and security policies are documented in:

- [`PUBLIC_API.md`](PUBLIC_API.md)
- [`COMPATIBILITY.md`](COMPATIBILITY.md)
- [`SUPPORT.md`](SUPPORT.md)
- [`SECURITY.md`](SECURITY.md)

Current contracts and architecture are indexed by
[`specs/README.md`](specs/README.md).
