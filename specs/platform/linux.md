# Linux wheels

Status: current Linux distribution design.

Linux wheels are `manylinux2014` (glibc 2.17) for x86_64 and aarch64. The
oldest distributions they must serve are Ubuntu 18.04 (glibc 2.27, the base of
JetPack 4 on Jetson Nano) and RHEL/Rocky 8 (glibc 2.28); wheels built on a
current distribution carry that distribution's glibc tag and do not install
there.

## Build

`.github/workflows/linux-ci.yml` builds in the pinned
`quay.io/pypa/manylinux2014_<arch>` image, through `docker run` from the host
runner rather than a job `container:` because the runner's JavaScript actions
need a newer glibc than CentOS 7 provides. aarch64 runs natively on an Arm
runner; emulating a multi-hour LLVM build is impractical.

- LLVM is built in the same image (`scripts/manylinux/build_llvm.sh`) and
  cached per architecture and image tag. Its static libraries are linked into
  the wheel, so an LLVM built on the host would pull in the host's glibc and
  libstdc++ symbols.
- The image's devtoolset GCC links newer libstdc++ features statically against
  the system libstdc++ of CentOS 7, so the wheel needs no newer libstdc++
  than glibc 2.17 systems have.
- The repository is mounted at the same path in every job, because the
  installed MLIR CMake package records absolute paths.
- `auditwheel repair --plat manylinux2014_<arch>` fails the build if any
  symbol needs a newer glibc, which makes the baseline a build-time guarantee.

## Verification

Each wheel runs the installed-wheel checks on the host runner, including the
bundled Runtime source build. CPython 3.11 and 3.14 wheels also install into
bare `ubuntu:18.04` and `rockylinux:8` images on both architectures, with
Python from uv and no compiler or graphics stack, the way a headless server or
a Jetson board runs them. Those two versions cover both NumPy lines the
package resolves to: 1.26 (manylinux2014 wheels) and 2.x, whose wheels need
glibc 2.27.
