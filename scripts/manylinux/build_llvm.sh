#!/usr/bin/env bash
# Builds and installs the pinned LLVM inside a manylinux2014 image, whose glibc and devtoolset compiler the Linux wheels
# are built against. Run from the repository root, mounted at the same path as for build_wheel.sh: the installed MLIR
# CMake package records absolute paths.
set -euo pipefail

libdevice="$1"
python=/opt/python/cp311-cp311/bin/python
"$python" -m pip install --quiet --disable-pip-version-check ninja
export PATH="/opt/python/cp311-cp311/bin:$PATH"

"$python" scripts/configure_llvm.py \
    --generator Ninja \
    --cuda on \
    --libdevice "$libdevice" \
    --targets X86,AArch64,NVPTX,WebAssembly \
    --build \
    --parallel 3
