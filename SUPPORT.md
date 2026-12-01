# Support policy

## Supported installations

Published VernonDSL releases provide wheels for:

- Windows x64;
- Linux x86_64 and aarch64 with glibc 2.17 or newer (manylinux2014);
- Apple Silicon macOS 15 or newer;
- CPython 3.11 through 3.14.

Linux wheels are built in the manylinux2014 image and repaired with
`auditwheel`, which rejects any symbol newer than glibc 2.17. Every release
installs and runs them on Ubuntu 18.04 (glibc 2.27) and Rocky Linux 8 (glibc
2.28). NumPy for Python 3.13 and 3.14 needs glibc 2.27, which makes that the
practical floor for those Python versions.

Python 3.11 and 3.12 installations require NumPy 1.26 or newer but below 2.0.
Python 3.13 and 3.14 installations require NumPy 2.1 or newer but below 3.0.
Intel macOS, 32-bit platforms, source distributions, PyPy, and unsupported
Python versions are outside the published wheel matrix.

## Runtime backends

CPU compute requires no external GPU runtime. CUDA requires a compatible NVIDIA
driver. Vulkan requires a Vulkan loader, ICD, and usable device; macOS users
must install a Vulkan loader and MoltenVK separately. DirectX 12 requires
Windows and a compatible adapter. OpenGL/OpenGL ES require a compatible owned
or externally supplied context. Metal requires a supported Apple Silicon
device and the system Metal framework.

GPU availability is discovered at runtime. A compiled backend is not a promise
that the host has a usable device. Unsupported capabilities fail explicitly;
they do not silently select a different backend.

## Bundled Runtime deployment profiles

Every wheel includes the complete, platform-independent `VernonRuntime` source
project with the same release version:

- `desktop` is the supported native embedding profile and builds only
  backends available to the selected host toolchain;
- `mobile` currently covers the CI-validated iOS 15 or newer arm64 Runtime
  source build and smoke application; it is an embedding profile, not an iOS
  Python wheel or a promise of every desktop backend;
- `web` is the WebAssembly-oriented Runtime source profile validated by the
  independent wasm32 build/runtime gate; it is not a browser Python runtime,
  dynamic loader, or general browser package.

Cross-compilers, SDKs, system frameworks, loaders, GPU drivers, and application
linking remain deployment prerequisites. A profile being present in the source
payload does not claim that every backend or capability is available on that
target.

## Getting help

Use GitHub Issues for reproducible defects and support questions. Include the
VernonDSL version, Python version, operating system and architecture, selected
backend, device/driver information, complete diagnostic text, and a minimal
reproducer. Security reports must follow [`SECURITY.md`](SECURITY.md), not a
public issue.

The latest published stable release receives correctness and security fixes.
Users of older releases may be asked to upgrade before investigation.
