#!/usr/bin/env bash
# Builds one VernonDSL wheel inside a manylinux2014 image and repairs it to the manylinux2014 (glibc 2.17) tag;
# auditwheel refuses the repair if any symbol needs a newer glibc. Usage: build_wheel.sh cp311-cp311
set -euo pipefail

python="/opt/python/$1/bin/python"
yum install -y -q \
    libX11-devel libXrandr-devel libXinerama-devel libXcursor-devel libXi-devel \
    libxkbcommon-devel wayland-devel mesa-libGL-devel mesa-libEGL-devel
git config --global --add safe.directory '*'
"$python" -m pip install --quiet --disable-pip-version-check ninja "uv==${UV_VERSION}"
export PATH="/opt/python/$1/bin:$PATH"

rm -rf dist
"$python" -m uv build --wheel --no-cache --python "$python" --out-dir dist
auditwheel repair --plat "manylinux2014_$(uname -m)" --wheel-dir wheelhouse dist/*.whl
