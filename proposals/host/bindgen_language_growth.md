# Extern ABI growth for native libraries

Status: proposed. It extends the bindings of
[`../../specs/host/bindgen.md`](../../specs/host/bindgen.md); each item moves
into that document and [`../../specs/host/design.md`](../../specs/host/design.md)
as it lands.

Library APIs need more of the extern ABI than gameplay code has used:

- **TensorStorage spans.** A borrowed `{data, shape}` parameter for buffers
  handed to physics, image and audio libraries. Until then, a function
  taking a storage has no Host extern, and its nanobind function takes a
  numpy array.
- **Callbacks.** A function pointer and a context pointer, for libraries
  that call back into Host code.
- **Triples.** Android (`aarch64-linux-android`) and macOS arm64
  (`aarch64-apple-darwin`) objects in the tested targets.
