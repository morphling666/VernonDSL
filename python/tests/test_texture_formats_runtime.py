from __future__ import annotations

import functools
import importlib.util
import math
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, BackendRow, backend_matrix_test, expand_backend_matrix_tests
from pipeline_shader import (
    colored_fragment,
    depth_fragment,
    depth_vertex,
    f32x1_fragment,
    f32x2_fragment,
    f32x3_fragment,
    float_fetch_fragment,
    i32x1_fragment,
    i32x2_fragment,
    i32x4_fragment,
    sint_fetch_fragment,
    triangle_vertex,
    u32x1_fragment,
    u32x2_fragment,
    u32x4_fragment,
    uint_fetch_fragment,
)
from vernon_dsl._formats import TEXTURE_FORMATS

SIZE = 4
COLOR_FORMATS = tuple(format for format in TEXTURE_FORMATS if format.aspects == {"color"} and not format.compressed)
COMPRESSED_FORMATS = tuple(format for format in TEXTURE_FORMATS if format.compressed)
DEPTH_FORMATS = tuple(format for format in TEXTURE_FORMATS if "depth" in format.aspects)
STORAGE_FORMATS = tuple(format for format in TEXTURE_FORMATS if format.storage)
GRAPHICS = BackendRequirements(graphics=True)

# Read back through a 32-bit target of the format's result class, so every component a format holds survives.
_FETCH = {
    "uint": (vd.rgba32_uint, uint_fetch_fragment, np.uint32),
    "sint": (vd.rgba32_sint, sint_fetch_fragment, np.int32),
}
_FLOAT_FETCH = (vd.rgba32_float, float_fetch_fragment, np.float32)
# A fragment writes exactly the components its target holds; no integer format has three.
_WRITE = {
    ("float", 1): f32x1_fragment,
    ("float", 2): f32x2_fragment,
    ("float", 3): f32x3_fragment,
    ("float", 4): colored_fragment,
    ("uint", 1): u32x1_fragment,
    ("uint", 2): u32x2_fragment,
    ("uint", 4): u32x4_fragment,
    ("sint", 1): i32x1_fragment,
    ("sint", 2): i32x2_fragment,
    ("sint", 4): i32x4_fragment,
}
_WRITE_DTYPE = {"uint": np.uint32, "sint": np.int32}


def _covering() -> vd.TensorStorage:
    return vd.storage.from_numpy(np.array(((-1.0, -1.0), (3.0, -1.0), (-1.0, 3.0)), dtype=np.float32))


def _component_bits(format: vd.TextureFormat) -> tuple[int, ...]:
    if format.integer:
        return format.integer_bits
    if format.name == "rgb10a2_unorm":
        return (10, 10, 10, 2)
    return (8 * np.dtype(format.element).itemsize,) * format.components


def _values(format: vd.TextureFormat) -> np.ndarray:
    """One exactly representable value per component, spanning the format's range."""
    count = format.components
    if format.component_class == "float":
        return np.array((0.25, 0.5, 1.0, 2.0)[:count])
    bits = np.array(_component_bits(format), dtype=np.int64)
    if format.component_class == "unorm":
        top = 2**bits - 1
        return np.array((top[0] // 4, 1, top[2 % count], top[-1] // 2)[:count]) / top
    if format.component_class == "snorm":
        top = 2 ** (bits - 1) - 1
        return np.array((-top[0], 1, top[2 % count], -(top[-1] // 2))[:count]) / top
    if format.component_class == "uint":
        top = 2**bits - 1
        return np.array((top[0], 1, top[2 % count] // 2, min(7, top[-1]))[:count])
    low, high = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return np.array((low[0], high[1 % count], -1, min(5, high[-1]))[:count])


def _small_float(value: float, mantissa_bits: int) -> int:
    exponent = math.floor(math.log2(value))
    mantissa = round((value / 2.0**exponent - 1.0) * 2**mantissa_bits)
    return ((exponent + 15) << mantissa_bits) | mantissa


def _texel(format: vd.TextureFormat, values: np.ndarray) -> np.ndarray:
    """The host bytes of one texel holding `values`."""
    name = format.name
    if name in ("rgb10a2_unorm", "rgb10a2_uint"):
        codes = np.round(values * (1023, 1023, 1023, 3)) if name == "rgb10a2_unorm" else values
        red, green, blue, alpha = (int(code) for code in codes)
        return np.array(red | green << 10 | blue << 20 | alpha << 30, dtype=np.uint32)
    if name == "r11g11b10_float":
        red, green, blue = values
        word = _small_float(red, 6) | _small_float(green, 6) << 11 | _small_float(blue, 5) << 22
        return np.array(word, dtype=np.uint32)
    if name == "rgb9e5_ufloat":
        exponent = math.floor(math.log2(max(values))) + 1
        red, green, blue = (round(value / 2.0 ** (exponent - 9)) for value in values)
        return np.array(red | green << 9 | blue << 18 | (exponent + 15) << 27, dtype=np.uint32)
    if format.component_class in ("unorm", "snorm"):
        bits = np.array(_component_bits(format))
        top = 2**bits - 1 if format.component_class == "unorm" else 2 ** (bits - 1) - 1
        values = np.round(values * top)
    texel = values.astype(format.dtype)
    return texel[[2, 1, 0, 3]] if name.startswith("bgra") else texel


def _texels(format: vd.TextureFormat, values: np.ndarray) -> np.ndarray:
    texel = _texel(format, values).reshape(() if format.channels == 1 else (format.channels,))
    return np.ascontiguousarray(np.broadcast_to(texel, (SIZE, SIZE, *texel.shape)))


def _decoded(format: vd.TextureFormat, values: np.ndarray) -> np.ndarray:
    """What a shader reads from a texel holding `values`: missing components read as 0 and alpha as 1."""
    if format.name.endswith("srgb"):
        color = values[:3]
        values = np.concatenate(
            (np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4), values[3:])
        )
    result = np.array((0.0, 0.0, 0.0, 1.0))
    result[: format.components] = values
    return result


def _fetch(texture: vd.Texture, format: vd.TextureFormat) -> np.ndarray:
    target_format, fragment, _ = _FETCH.get(format.component_class, _FLOAT_FETCH)
    target = vd.Texture.zeros(shape=(SIZE, SIZE), format=target_format)
    vd.pipeline(triangle_vertex, fragment)(
        position=_covering(),
        source=texture,
        render_pass=vd.render_pass(vd.RenderTarget.from_attachments(colors={0: target}), color=vd.clear((0, 0, 0, 0))),
    )
    return target.to_numpy().reshape(SIZE * SIZE, 4)


def _assert_fetched(
    test: unittest.TestCase, format: vd.TextureFormat, fetched: np.ndarray, expected: np.ndarray
) -> None:
    if format.integer:
        np.testing.assert_array_equal(fetched, np.broadcast_to(expected.astype(fetched.dtype), fetched.shape))
        return
    tolerance = 2e-3 if format.name.endswith("srgb") else 1e-6
    np.testing.assert_allclose(fetched, np.broadcast_to(expected, fetched.shape), rtol=0, atol=tolerance)


def _literal(format: vd.TextureFormat, value: float) -> str:
    if not format.integer:
        return repr(float(value))
    # -2**31 has no i32 literal: its magnitude is not an i32.
    if int(value) == -(2**31):
        return "(vd.i32(-2147483647) - vd.i32(1))"
    return f"vd.{format.shader_scalar}({int(value)})"


def _bits(*fields: tuple[int, int]) -> bytes:
    """A little-endian bit stream of (value, width) fields, the first field in the lowest bits."""
    stream = position = 0
    for value, width in fields:
        stream |= (value & ((1 << width) - 1)) << position
        position += width
    return stream.to_bytes(-(-position // 8), "little")


def _bc1(index_one_rows: int = 1) -> tuple[bytes, np.ndarray]:
    """Red endpoint 0 and blue endpoint 1 in four-color mode; the first `index_one_rows` rows pick endpoint 1."""
    indices = sum(1 << (2 * texel) for texel in range(4 * index_one_rows))
    expected = np.tile((1.0, 0.0, 0.0, 1.0), (4, 4, 1))
    expected[:index_one_rows] = (0.0, 0.0, 1.0, 1.0)
    return _bits((0xF800, 16), (0x001F, 16), (indices, 32)), expected


def _bc4(first: int, second: int, signed: bool) -> tuple[bytes, np.ndarray]:
    """Endpoints `first` > `second` in eight-value mode; the first row picks `second`, the others `first`."""
    scale = 127.0 if signed else 255.0
    values = np.full((4, 4), max(first / scale, -1.0))
    values[0] = max(second / scale, -1.0)
    return _bits((first, 8), (second, 8), (sum(1 << (3 * texel) for texel in range(4)), 48)), values


def _bc6h(red: int, green: int, blue: int, signed: bool) -> tuple[bytes, np.ndarray]:
    """Mode 11, ten untransformed bits an endpoint, with every index 0 so texels are endpoint 0 exactly."""

    def half(code: int) -> float:
        if signed:
            magnitude = abs(code)
            if magnitude == 0:
                value = 0
            elif magnitude >= 511:
                value = 0x7FFF
            else:
                value = ((magnitude << 15) + 0x4000) >> 9
            bits = (value * 31) >> 5
            return float(np.array(bits | (0x8000 if code < 0 else 0), dtype=np.uint16).view(np.float16))
        value = 0 if code == 0 else 0xFFFF if code == 1023 else ((code << 16) + 0x8000) >> 10
        return float(np.array((value * 31) >> 6, dtype=np.uint16).view(np.float16))

    endpoint = ((red, 10), (green, 10), (blue, 10))
    color = (half(red), half(green), half(blue), 1.0)
    return _bits((0b00011, 5), *endpoint, *endpoint, (0, 63)), np.tile(color, (4, 4, 1))


def _bc7(red: int, green: int, blue: int, alpha: int) -> tuple[bytes, np.ndarray]:
    """Mode 6 with equal endpoints of odd components, whose P-bit is 1, and every index 0."""
    endpoint = tuple((value >> 1, 7) for value in (red, green, blue, alpha))
    fields = [field for pair in zip(endpoint, endpoint, strict=True) for field in pair]
    block = _bits((1 << 6, 7), *fields, (1, 1), (1, 1), (0, 63))
    return block, np.tile(np.array((red, green, blue, alpha)) / 255.0, (4, 4, 1))


def _eac(base: int, signed: bool) -> tuple[bytes, np.ndarray]:
    """Multiplier 0, which counts as 1/8, with table 0 and every index 0, whose modifier is -3."""
    if signed:
        value = max(-1023, min(1023, base * 8 - 3)) / 1023.0
    else:
        value = max(0, min(2047, base * 8 + 4 - 3)) / 2047.0
    return bytes((base & 0xFF, 0, 0, 0, 0, 0, 0, 0)), np.full((4, 4), value)


def _etc2() -> tuple[bytes, np.ndarray]:
    """Differential mode without overflow, both subblocks one color plus modifier table 0's +2 at index 0."""
    red, green, blue = 255, 2, (16 << 3 | 16 >> 2) + 2
    expected = np.tile((red / 255.0, green / 255.0, min(blue, 255) / 255.0, 1.0), (4, 4, 1))
    return bytes((31 << 3, 0, 16 << 3, 0b10, 0, 0, 0, 0)), expected


def _compressed_block(format: vd.TextureFormat) -> tuple[bytes, np.ndarray]:
    """One hand-encoded block of `format` and the RGBA its top-left 4x4 texels decode to."""
    name = format.name
    if name.startswith("bc1"):
        block, expected = _bc1()
    elif name.startswith("bc2"):
        color, expected = _bc1()
        block = b"\xff" * 8 + color
    elif name.startswith("bc3"):
        color, expected = _bc1()
        alpha, values = _bc4(128, 0, signed=False)
        block = alpha + color
        expected[..., 3] = values
    elif name.startswith("bc4") or name.startswith("bc5"):
        signed = name.endswith("snorm")
        red, reds = _bc4(64, -127 if signed else 0, signed)
        green, greens = _bc4(-64 if signed else 192, -127 if signed else 0, signed)
        greens[:] = greens[1, 0]
        green = green[:2] + bytes(6)
        expected = np.zeros((4, 4, 4))
        expected[..., 3] = 1.0
        expected[..., 0] = reds
        if name.startswith("bc5"):
            block = red + green
            expected[..., 1] = greens
        else:
            block = red
    elif name.startswith("bc6h"):
        signed = name == "bc6h_rgb_float"
        block, expected = _bc6h(495, -247 if signed else 0, 462, signed)
    elif name.startswith("bc7"):
        block, expected = _bc7(255, 1, 129, 255)
    elif name.startswith("eac"):
        signed = name.endswith("snorm")
        red, reds = _eac(64 if signed else 128, signed)
        green, greens = _eac(-64 if signed else 192, signed)
        expected = np.zeros((4, 4, 4))
        expected[..., 3] = 1.0
        expected[..., 0] = reds
        if name.startswith("eac_rg11"):
            block = red + green
            expected[..., 1] = greens
        else:
            block = red
    elif name.startswith("etc2_rgba8"):
        color, expected = _etc2()
        block = bytes((128, 0, 0, 0, 0, 0, 0, 0)) + color
        expected[..., 3] = 128 / 255.0
    elif name.startswith("etc2"):
        block, expected = _etc2()
    else:
        # A void-extent block: one constant UNORM16 color over the whole block, which LDR decoding narrows to 8 bits.
        color = (255, 0, 128, 64)
        block = _bits((0x1FC, 9), (0, 1), (0b11, 2), ((1 << 52) - 1, 52), *((value * 257, 16) for value in color))
        expected = np.tile(np.array(color) / 255.0, (4, 4, 1))
    assert len(block) == format.channels
    if name.endswith("srgb"):
        color = expected[..., :3]
        expected[..., :3] = np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    return block, expected


_KERNEL_DIRECTORY = tempfile.TemporaryDirectory(prefix="vernon_storage_formats_")


@functools.cache
def _storage_kernels() -> types.ModuleType:
    """One kernel per storage format storing `_values` to every texel; a storage format is named in source."""
    sources = ["from typing import Annotated", "", "import vernon_dsl as vd", ""]
    for format in STORAGE_FORMATS:
        values = list(_values(format)) + [0, 0, 1][format.components - 1 :]
        texel = ", ".join(_literal(format, value) for value in values[:4])
        sources += [
            "",
            "@vd.kernel(workgroup_size=(4, 4, 1))",
            f"def store_{format.name}(",
            f'    image: vd.Texture["2d", vd.{format.name}, vd.write],  # noqa: F722',
            '    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],',
            ") -> None:",
            f"    vd.texture_store(image, vd.Vector([vd.i32(gid[0]), vd.i32(gid[1])]), vd.Vector([{texel}]))",
            "",
        ]
    path = Path(_KERNEL_DIRECTORY.name) / "storage_format_kernels.py"
    path.write_text("\n".join(sources), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _supported(format: vd.TextureFormat, *needed: str) -> bool:
    return set(needed) <= vd.current_session().format_capabilities(format)


def _require_fetch_targets(test: unittest.TestCase) -> None:
    for target_format, _, _ in (*_FETCH.values(), _FLOAT_FETCH):
        if not _supported(target_format, "renderable", "copyable"):
            test.skipTest(f"the device does not render {target_format.name}")


@expand_backend_matrix_tests
class TextureFormatRuntimeTests(unittest.TestCase):
    @backend_matrix_test(GRAPHICS)
    def test_every_copyable_color_format_is_read_as_its_components(self, row: BackendRow) -> None:
        _require_fetch_targets(self)
        for format in COLOR_FORMATS:
            if not _supported(format, "copyable"):
                continue
            with self.subTest(format=format.name):
                values = _values(format)
                texture = vd.Texture.from_numpy(_texels(format, values), format=format)
                _assert_fetched(self, format, _fetch(texture, format), _decoded(format, values))

    @backend_matrix_test(GRAPHICS)
    def test_every_renderable_color_format_holds_what_a_fragment_writes(self, row: BackendRow) -> None:
        _require_fetch_targets(self)
        for format in COLOR_FORMATS:
            if not _supported(format, "renderable", "copyable"):
                continue
            with self.subTest(format=format.name):
                values = _values(format)
                result_class = format.component_class if format.integer else "float"
                written = values.astype(_WRITE_DTYPE.get(result_class, np.float32))
                target = vd.Texture.zeros(shape=(SIZE, SIZE), format=format)
                vd.pipeline(triangle_vertex, _WRITE[result_class, format.components])(
                    position=_covering(),
                    color=vd.storage.from_numpy(written.reshape(()) if format.components == 1 else written),
                    render_pass=vd.render_pass(
                        vd.RenderTarget.from_attachments(colors={0: target}), color=vd.clear((0, 0, 0, 0))
                    ),
                )
                expected = np.array((0.0, 0.0, 0.0, 1.0))
                expected[: format.components] = values
                # sRGB targets encode what the fragment writes and fetches decode it, each within a code.
                tolerance = 1.5 / 255 if format.name.endswith("srgb") else None
                fetched = _fetch(target, format)
                if tolerance is None:
                    _assert_fetched(self, format, fetched, expected)
                else:
                    np.testing.assert_allclose(
                        fetched, np.broadcast_to(expected, fetched.shape), rtol=0, atol=tolerance
                    )

    @backend_matrix_test(GRAPHICS)
    def test_every_renderable_integer_format_clears_to_its_range(self, row: BackendRow) -> None:
        # Every vertex at one point draws nothing, so the target holds only its clear.
        nothing = vd.storage.from_numpy(np.zeros((3, 2), dtype=np.float32))
        for format in COLOR_FORMATS:
            if not format.integer or not _supported(format, "renderable", "copyable"):
                continue
            with self.subTest(format=format.name):
                values = _values(format)
                target = vd.Texture.zeros(shape=(SIZE, SIZE), format=format)
                written = values.astype(_WRITE_DTYPE[format.component_class])
                clear = tuple(int(value) for value in (*values, 0, 0, 1)[:4])
                vd.pipeline(triangle_vertex, _WRITE[format.component_class, format.components])(
                    position=nothing,
                    color=vd.storage.from_numpy(written.reshape(()) if format.components == 1 else written),
                    render_pass=vd.render_pass(
                        vd.RenderTarget.from_attachments(colors={0: target}), color=vd.clear(clear)
                    ),
                )
                np.testing.assert_array_equal(target.download(), _texels(format, values))

    @backend_matrix_test(GRAPHICS)
    def test_every_depth_format_keeps_the_nearest_surface(self, row: BackendRow) -> None:
        triangle = ((-0.75, -0.75), (0.75, -0.75), (0.0, 0.75))
        # The nearer, red triangle draws first, so only the depth test keeps the farther, green one out.
        positions = np.array([(*corner, depth, 1.0) for depth in (0.25, 0.8) for corner in triangle], np.float32)
        colors = np.array(((1.0, 0.0, 0.0, 1.0),) * 3 + ((0.0, 1.0, 0.0, 1.0),) * 3, np.float32)
        render = vd.pipeline(
            depth_vertex,
            depth_fragment,
            state=vd.graphics_state(depth_stencil=vd.DepthStencilState(depth_test=True, depth_write=True)),
        )
        for format in DEPTH_FORMATS:
            if not _supported(format, "renderable", "copyable"):
                continue
            with self.subTest(format=format.name):
                color = vd.Texture.zeros(shape=(32, 32))
                depth = vd.Texture.zeros(
                    shape=(32, 32),
                    format=format,
                    usage=("sampled", "transfer_source", "transfer_destination", "depth_stencil_attachment"),
                )
                render(
                    position=vd.storage.from_numpy(positions),
                    color=vd.storage.from_numpy(colors),
                    render_pass=vd.render_pass(
                        vd.RenderTarget.from_attachments(colors={0: color}, depth=depth),
                        color=vd.clear((0.0, 0.0, 0.0, 0.0)),
                        depth=vd.clear_depth(1.0),
                    ),
                )
                np.testing.assert_array_equal(color.to_numpy()[16, 16], (255, 0, 0, 255))
                depths = depth.to_numpy()
                depths = depths["depth"] if depths.dtype.names else depths
                if depths.dtype == np.uint16:
                    depths = depths / 65535.0
                np.testing.assert_allclose(depths[(16, 0), (16, 0)], (0.25, 1.0), rtol=0, atol=1e-4)

    @backend_matrix_test(BackendRequirements(gpu=True, compute=True, storage_texture=True))
    def test_every_storage_format_holds_what_a_kernel_stores(self, row: BackendRow) -> None:
        kernels = _storage_kernels()
        for format in STORAGE_FORMATS:
            if not _supported(format, "storage", "copyable"):
                continue
            with self.subTest(format=format.name):
                values = _values(format)
                image = vd.Texture.zeros(
                    shape=(SIZE, SIZE), format=format, usage=("storage", "transfer_source", "transfer_destination")
                )
                getattr(kernels, f"store_{format.name}")(image, grid=(1, 1, 1))
                np.testing.assert_array_equal(image.download(), _texels(format, values))

    @backend_matrix_test(GRAPHICS)
    def test_every_compressed_format_decodes_hand_encoded_blocks(self, row: BackendRow) -> None:
        _require_fetch_targets(self)
        for format in COMPRESSED_FORMATS:
            if not _supported(format, "filterable"):
                continue
            with self.subTest(format=format.name):
                block, expected = _compressed_block(format)
                texture = vd.Texture.from_numpy(np.frombuffer(block, np.uint8).reshape(1, 1, -1), format=format)
                # Decoders round half floats and 11-bit EAC values through their own widths.
                np.testing.assert_allclose(_fetch(texture, format), expected.reshape(SIZE * SIZE, 4), rtol=0, atol=2e-3)

    def test_compressed_textures_hold_rows_and_columns_of_blocks(self) -> None:
        format = vd.bc1_rgba_unorm
        texture = vd.Texture.zeros(shape=(8, 12), format=format, mip_levels=3)
        self.assertEqual(texture.shape, (8, 12))
        self.assertEqual(texture.download().shape, (2, 3, 8))
        block = np.arange(8, dtype=np.uint8).reshape(1, 1, 8)
        # The third mip is 3x2 texels, which one partial block holds.
        texture.upload(block, mip_level=2)
        np.testing.assert_array_equal(texture.download(mip_level=2), block)
        texture.upload(block, origin=(4, 8))
        np.testing.assert_array_equal(texture.download(origin=(4, 8), shape=(4, 4)), block)
        np.testing.assert_array_equal(texture.download(origin=(4, 8)), block)
        with self.assertRaisesRegex(ValueError, "aligned to its blocks"):
            texture.upload(block, origin=(1, 0))
        with self.assertRaisesRegex(ValueError, "aligned to its blocks"):
            texture.download(origin=(0, 0), shape=(2, 4))
        with self.assertRaisesRegex(ValueError, "multiple of its 4x4 blocks"):
            vd.Texture.zeros(shape=(6, 8), format=format)
        with self.assertRaisesRegex(ValueError, "uncompressed color"):
            vd.Texture.zeros(shape=(8, 8), format=format, usage=("sampled", "color_attachment"))
        with self.assertRaisesRegex(RuntimeError, "cannot generate its mipmaps"):
            texture.generate_mipmaps()

    @backend_matrix_test(GRAPHICS)
    def test_device_capabilities_narrow_the_table_baseline(self, row: BackendRow) -> None:
        session = vd.current_session()
        for format in TEXTURE_FORMATS:
            with self.subTest(format=format.name):
                self.assertLessEqual(session.format_capabilities(format), format.capabilities)


if __name__ == "__main__":
    unittest.main()
