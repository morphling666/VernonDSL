# Minimal external engine

[Run the live WebAssembly demo](https://morphling666.github.io/VernonDSL/)

This C++ engine embeds three cooked bundles and displays two panels in one
DPI-aware GLFW window or WebGL canvas. Each Program is linked once as a
schedule on a HAL device (`VernonHal.h`, `VernonSchedule.h`); a frame
rewrites the arguments that change and calls it. The left panel runs
`examples/fractal.py` on a CPU device and uploads its pixels to an image on the
OpenGL device; the right panel draws the Mandelbulb Program into its own image
there. The `panel_pipeline.py` compositor then samples each panel image into
its aspect-fit half of the window surface's acquired image, which the surface
presents.

Python and nanobind are used only by the host-side cooking step. Browser builds
perform no filesystem or dynamic-library access.

Install a VernonDSL wheel in the active Python environment before configuring
this example. CMake asks that host Python for
`python -m vernon_dsl.runtime_source --cmake-dir` and builds only the Runtime
sources delivered inside the wheel. It does not fall back to the VernonDSL
repository's `source/` tree. When multiple Python installations are present,
pass the wheel environment's interpreter as `-DPython_EXECUTABLE=...`.

```sh
python -m pip install path/to/vernon_lang-*.whl
```

For cross-compilation, install the wheel for the build host; its portable
Runtime source payload is compiled for the target toolchain.

The build cooks the three Programs from their DSL sources with
`vernon_add_program_asset`, which the wheel's Runtime CMake project provides.
Linking the CPU asset target links the cooked objects whole-archive; each
object registers its entries from a static constructor, so the engine needs no
generated registration code.

## Desktop split screen

```sh
cmake -S examples/external_engine -B split-desktop-build -DCMAKE_BUILD_TYPE=Release
cmake --build split-desktop-build --config Release
ctest --test-dir split-desktop-build -C Release --output-on-failure
./split-desktop-build/vernon-external-engine
```

The same CMake project and C++ sources build on Windows, macOS, and Linux.
On Linux, GLFW needs the Wayland, X11 and OpenGL development packages, for
example on Debian and Ubuntu:

```sh
sudo apt-get install pkg-config libgl1-mesa-dev libegl1-mesa-dev libwayland-dev libxkbcommon-dev xorg-dev
```

`ctest` runs the common CPU Program path headlessly; the interactive executable
adds the OpenGL device and its window surface.

## WebAssembly split screen

```sh
emcmake cmake -S examples/external_engine -B split-wasm-build -DCMAKE_BUILD_TYPE=Release
cmake --build split-wasm-build --config Release
ctest --test-dir split-wasm-build -C Release --output-on-failure
python3 -m http.server 8003 --directory split-wasm-build
```

Open <http://localhost:8003/>. Cooked GLSL ES stages are integrity-checked and
embedded alongside the CPU manifest and statically linked wasm object.

The CTest above runs the same executable's CPU-only headless Node smoke:

```sh
node split-wasm-build/vernon-external-engine.js
```

Cooking always runs with the desktop Python toolchain, and Emscripten builds
cook the wasm CPU and OpenGL ES targets. Only the Runtime and external engine
are cross-compiled. Emscripten builds copy `browser.html` to
`index.html` next to the generated JavaScript and WebAssembly files.

The `External Engine Pages` workflow builds the browser application on pull requests, pushes to `master`, and manual runs. Every run
executes the headless Node checksum and an explicitly installed headless Chrome
startup smoke. Non-PR runs also deploy the three static files to GitHub Pages.
The repository's Pages source must be set to **GitHub Actions**.
