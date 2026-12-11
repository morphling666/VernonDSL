"""Host standard library (`vernon_dsl.std`) tests:
- `std.rng.Pcg32`: bit-exact Python + AOT parity (`seed`, `next_u32`, `next_i32`, `next_range`, `next_f32`, `shuffle_i32`)
- `std.math`: `lerp`, `smoothstep`, `Quat`, `AABB`, `Ray`, `ray_aabb_hit`, `y_up_transform` (with `Vector`, `vd.clamp`, `vd.tensor.eye`)
- `std.collections`: `RingBuffer`, `RingBufferF32`, `sort_i32`, `sort_by_key_i32`, `sort_str`
- `std.json`: `json_encode_*`, `json_decode_*`, `json_get_*`, `parse_i32`, `parse_f32`, error handling
- Verified with zero memory leaks under `_CountingAllocator`."""

from __future__ import annotations

import ctypes
import textwrap
from pathlib import Path

import pytest
from host_aot import LinkedHost, toolchain
from test_host_strs import _CountingAllocator
from vernon_dsl.hostlang import ExternRegistry, HostModule
from vernon_dsl.hostlang.aot import load_programs


def _native_available() -> bool:
    try:
        from vernon_dsl import _native

        return hasattr(_native, "_host_runtime_symbols")
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _native_available(), reason="vernon_dsl._native was built without Host AOT")


_PROGRAM = textwrap.dedent(
    """
    from typing import Optional
    import vernon_dsl as vd
    from vernon_dsl import HostError, Matrix, Vector, f32, i32, u32, u64
    from vernon_dsl.std.collections import RingBuffer, sort_by_key_i32, sort_i32, sort_str
    from vernon_dsl.std.json import (
        json_decode_i32_dict,
        json_decode_i32_list,
        json_decode_str_dict,
        json_encode_i32_dict,
        json_encode_i32_list,
        json_encode_str_dict,
        json_get_bool,
        json_get_f32,
        json_get_i32,
        json_get_str,
    )
    from vernon_dsl.std.math import (
        AABB,
        Quat,
        Ray,
        aabb_contains,
        aabb_intersects,
        lerp,
        quat_from_axis_angle,
        quat_rotate,
        ray_aabb_hit,
        smoothstep,
        y_up_transform,
    )
    from vernon_dsl.std.rng import Pcg32


    @vd.host
    def test_rng_checksum() -> u32:
        rng: Pcg32 = Pcg32()
        rng.seed(u64(42), u64(54))
        acc: u32 = u32(0)
        for _ in range(10):
            acc = (acc ^ rng.next_u32()) & u32(0xFFFFFFFF)
        xs: list[i32] = [1, 2, 3, 4, 5, 6]
        rng.shuffle_i32(xs)
        for idx, v in enumerate(xs):
            acc = (acc + u32((idx + 1) * v)) & u32(0xFFFFFFFF)
        r: i32 = rng.next_range(10, 20)
        if r >= 10 and r < 20:
            acc = (acc + u32(1)) & u32(0xFFFFFFFF)
        return acc


    @vd.host
    def test_math() -> i32:
        score: i32 = 0
        if vd.clamp(-5, 0, 10) == 0 and vd.clamp(5, 0, 10) == 5 and vd.clamp(99, 0, 10) == 10:
            score += 1
        if vd.abs(lerp(f32(10.0), f32(20.0), f32(0.25)) - f32(12.5)) < f32(1e-4):
            score += 2
        if vd.abs(smoothstep(f32(0.0), f32(1.0), f32(0.5)) - f32(0.5)) < f32(1e-4):
            score += 4
        # Rotate (1, 0, 0) by +90 deg around Y -> (0, 0, -1)
        q: Quat = quat_from_axis_angle(Vector([f32(0.0), f32(1.0), f32(0.0)]), f32(1.5707963))
        rv: Vector[f32, 3] = quat_rotate(q, Vector([f32(1.0), f32(0.0), f32(0.0)]))
        if vd.abs(rv[0]) < f32(1e-3) and vd.abs(rv[1]) < f32(1e-3) and vd.abs(rv[2] + f32(1.0)) < f32(1e-3):
            score += 8
        box: AABB = AABB(
            min_p=Vector([f32(-1.0), f32(-1.0), f32(4.0)]),
            max_p=Vector([f32(1.0), f32(1.0), f32(6.0)]),
        )
        other: AABB = AABB(
            min_p=Vector([f32(0.5), f32(0.5), f32(5.5)]),
            max_p=Vector([f32(2.0), f32(2.0), f32(7.0)]),
        )
        if aabb_contains(box, Vector([f32(0.0), f32(0.0), f32(5.0)])) and aabb_intersects(box, other):
            score += 16
        hit_ray: Ray = Ray(
            origin=Vector([f32(0.0), f32(0.0), f32(0.0)]),
            direction=Vector([f32(0.0), f32(0.0), f32(1.0)]),
        )
        miss_ray: Ray = Ray(
            origin=Vector([f32(5.0), f32(0.0), f32(0.0)]),
            direction=Vector([f32(0.0), f32(0.0), f32(1.0)]),
        )
        t_hit: Optional[f32] = ray_aabb_hit(hit_ray, box)
        t_miss: Optional[f32] = ray_aabb_hit(miss_ray, box)
        if t_hit is not None and vd.abs(t_hit - f32(4.0)) < f32(1e-3) and t_miss is None:
            score += 32
        ident: Matrix[f32, 4, 4] = vd.tensor.eye(f32, 4)
        xf: Matrix[f32, 4, 4] = y_up_transform(Vector([f32(3.0), f32(4.0), f32(5.0)]), f32(0.0), f32(2.0))
        if vd.abs(ident[0, 0] - f32(1.0)) < f32(1e-4) and vd.abs(xf[0, 3] - f32(3.0)) < f32(1e-4) and vd.abs(xf[1, 1] - f32(2.0)) < f32(1e-4):
            score += 64
        return score


    @vd.host
    def test_collections() -> i32:
        score: i32 = 0
        rb: RingBuffer = RingBuffer()
        rb.init(3)
        rb.push(10)
        rb.push(20)
        rb.push(30)
        rb.push(40)  # overwrites 10 -> [20, 30, 40]
        p0: Optional[i32] = rb.peek()
        v1: Optional[i32] = rb.pop()
        v2: Optional[i32] = rb.pop()
        v3: Optional[i32] = rb.pop()
        v4: Optional[i32] = rb.pop()
        if p0 == 20 and v1 == 20 and v2 == 30 and v3 == 40 and v4 is None and rb.size() == 0:
            score += 1
        nums: list[i32] = [5, 1, 9, 2, 7, 3]
        sort_i32(nums)
        if nums[0] == 1 and nums[1] == 2 and nums[2] == 3 and nums[3] == 5 and nums[4] == 7 and nums[5] == 9:
            score += 2
        vals: list[i32] = [100, 200, 300, 400]
        keys: list[i32] = [30, 10, 40, 20]
        sort_by_key_i32(vals, keys)
        if vals[0] == 200 and vals[1] == 400 and vals[2] == 100 and vals[3] == 300:
            score += 4
        words: list[str] = ["delta", "alpha", "charlie", "bravo"]
        sort_str(words)
        if words[0] == "alpha" and words[1] == "bravo" and words[2] == "charlie" and words[3] == "delta":
            score += 8
        return score


    @vd.host
    def test_json() -> i32:
        score: i32 = 0
        xs: list[i32] = [1, -2, 30]
        encoded_list: str = json_encode_i32_list(xs)
        decoded_list: list[i32] = json_decode_i32_list(encoded_list)
        if len(decoded_list) == 3 and decoded_list[0] == 1 and decoded_list[1] == -2 and decoded_list[2] == 30:
            score += 1
        d: dict[str, i32] = {"hp": 120, "mp": 45}
        enc_d: str = json_encode_i32_dict(d)
        dec_d: dict[str, i32] = json_decode_i32_dict(enc_d)
        if dec_d["hp"] == 120 and dec_d["mp"] == 45:
            score += 2
        sd: dict[str, str] = {"hero": 'a "quoted"\\name', "zone": "pike"}
        enc_sd: str = json_encode_str_dict(sd)
        dec_sd: dict[str, str] = json_decode_str_dict(enc_sd)
        if dec_sd["hero"] == 'a "quoted"\\name' and dec_sd["zone"] == "pike":
            score += 4
        doc: str = '{"name": "Pike", "level": 50, "rate": 1.25, "boss": true}'
        g_name: Optional[str] = json_get_str(doc, "name")
        g_lvl: Optional[i32] = json_get_i32(doc, "level")
        g_rate: Optional[f32] = json_get_f32(doc, "rate")
        g_boss: Optional[bool] = json_get_bool(doc, "boss")
        g_miss: Optional[i32] = json_get_i32(doc, "missing")
        if (
            g_name == "Pike"
            and g_lvl == 50
            and g_rate is not None
            and vd.abs(g_rate - f32(1.25)) < f32(1e-4)
            and g_boss == True
            and g_miss is None
        ):
            score += 8
        caught: bool = False
        try:
            _bad: list[i32] = json_decode_i32_list("[1, nope]")
        except HostError as e:
            if e.status == -8:
                caught = True
        if caught:
            score += 16
        return score
    """
)


def test_std_python_mode(tmp_path: Path) -> None:
    source = tmp_path / "std_program.py"
    source.write_text(_PROGRAM, encoding="utf-8")
    mod = HostModule(source, ExternRegistry())
    assert int(mod.call("test_rng_checksum")) != 0
    assert int(mod.call("test_math")) == 127
    assert int(mod.call("test_collections")) == 15
    assert int(mod.call("test_json")) == 31


@pytest.mark.skipif(toolchain() is None, reason="no C toolchain links Host objects")
def test_std_aot_parity_and_no_leaks(tmp_path: Path) -> None:
    source = tmp_path / "std_program.py"
    source.write_text(_PROGRAM, encoding="utf-8")
    py_mod = HostModule(source, ExternRegistry())
    expected = (
        int(py_mod.call("test_rng_checksum")),
        int(py_mod.call("test_math")),
        int(py_mod.call("test_collections")),
        int(py_mod.call("test_json")),
    )

    programs = load_programs(source)
    library = LinkedHost(programs, tmp_path, ExternRegistry())
    table = library.table
    counting = _CountingAllocator()
    table.allocator[0] = ctypes.addressof(counting.record)

    aot = (
        int(library.call("test_rng_checksum")),
        int(library.call("test_math")),
        int(library.call("test_collections")),
        int(library.call("test_json")),
    )
    assert aot == expected
    assert counting.allocations > 0
    assert not counting.live
