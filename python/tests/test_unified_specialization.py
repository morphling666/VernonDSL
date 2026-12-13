"""Tests for unified compile-time specialization (`vd.const`, `TypeVar`, `vd.When`, `vd.static`),
Host multi-instantiation generics (`Generic[T]`, generic `@vd.func`), and static `Protocol` bounds
across Device, Host AOT, and Host Python mode.
"""

from __future__ import annotations

import ctypes
import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import vernon_dsl as vd
from host_aot import LinkedHost, toolchain
from vernon_dsl import CompileError
from vernon_dsl.compiler import compile_file
from vernon_dsl.hostlang import HostModule, load_host_module
from vernon_dsl.hostlang.aot import compile_host
from vernon_dsl.types import SpecializationAssignment, specialization_key, typevar_key


class _CountingAllocator:
    _ALLOCATE = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64)
    _RELEASE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64)

    class Record(ctypes.Structure):
        _fields_ = [
            ("struct_size", ctypes.c_uint32),
            ("user", ctypes.c_void_p),
            ("allocate", ctypes.c_void_p),
            ("release", ctypes.c_void_p),
        ]

    def __init__(self) -> None:
        self.live: dict[int, tuple[Any, int]] = {}
        self.allocations = 0
        self._allocate = self._ALLOCATE(self._on_allocate)
        self._release = self._RELEASE(self._on_release)
        self.record = self.Record(
            ctypes.sizeof(self.Record),
            None,
            ctypes.cast(self._allocate, ctypes.c_void_p).value,
            ctypes.cast(self._release, ctypes.c_void_p).value,
        )

    def _on_allocate(self, _user: Any, size: int, _align: int) -> int:
        buf = ctypes.create_string_buffer(max(size, 1))
        addr = ctypes.addressof(buf)
        self.live[addr] = (buf, size)
        self.allocations += 1
        return addr

    def _on_release(self, _user: Any, ptr: int, _size: int, _align: int) -> None:
        if not ptr:
            return
        assert ptr in self.live, f"free of unknown pointer {ptr:#x}"
        del self.live[ptr]

    def attach(self, linked: LinkedHost) -> None:
        linked.table.allocator[0] = ctypes.cast(ctypes.pointer(self.record), ctypes.c_void_p).value


def _import_from_path(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_project(tmp_path: Path, files: dict[str, str]) -> Path:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "testproj"\n', encoding="utf-8")
    for rel, content in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------------
# 1. vd.const & canonical cross-module identity
# ---------------------------------------------------------------------------


def test_const_validation_and_defaults() -> None:
    flag = vd.const("USE_SHADOW", bool, default=False)
    assert flag.has_default and flag.default is False
    assert flag.name.endswith(":USE_SHADOW")

    cascades = vd.const("CASCADES", vd.i32, default=3)
    assert cascades.has_default and cascades.default == 3

    explicit = vd.const("MODE", vd.u32, default=2, key="custom.mode")
    assert explicit.name == "custom.mode"
    assert explicit.explicit_key is True

    with pytest.raises(TypeError, match="typing.TypeVar"):
        vd.const("M", vd.type)

    with pytest.raises(TypeError, match="requires a u32 value"):
        vd.const("BAD", vd.u32, default=-1)

    with pytest.raises(TypeError, match="requires a bool value"):
        vd.const("BAD_BOOL", bool, default=1)


def test_cross_module_const_collision_free_and_shared_import(tmp_path: Path) -> None:
    _make_project(
        tmp_path,
        {
            "lighting.py": """\
from __future__ import annotations
import vernon_dsl as vd

SCALE = vd.const("SCALE", vd.f32, default=1.0)
USE_SHADOW = vd.const("USE_SHADOW", bool, default=False)
""",
            "post.py": """\
from __future__ import annotations
import vernon_dsl as vd

SCALE = vd.const("SCALE", vd.f32, default=2.0)
""",
            "shader.py": """\
from __future__ import annotations
import vernon_dsl as vd
import lighting
import post
from lighting import USE_SHADOW

@vd.host
def eval_scale(x: vd.f32) -> vd.f32:
    base = x * lighting.SCALE + post.SCALE
    if USE_SHADOW:
        return base + vd.f32(100.0)
    return base
""",
        },
    )
    lighting = _import_from_path(tmp_path / "lighting.py", "_test_unified_lighting")
    post = _import_from_path(tmp_path / "post.py", "_test_unified_post")
    try:
        assert lighting.SCALE.name == "lighting:SCALE"
        assert post.SCALE.name == "post:SCALE"
        assert lighting.SCALE != post.SCALE

        # Defaults: lighting.SCALE=1.0, post.SCALE=2.0, USE_SHADOW=False -> 5*1 + 2 = 7.0
        mod_default = HostModule(tmp_path / "shader.py")
        assert mod_default.call("eval_scale", 5.0) == pytest.approx(7.0)

        # Simultaneous distinct bindings for lighting.SCALE and post.SCALE + shared USE_SHADOW!
        specs = {lighting.SCALE: 10.0, post.SCALE: 3.0, lighting.USE_SHADOW: True}
        mod_spec = HostModule(tmp_path / "shader.py", specializations=specs)
        assert mod_spec.call("eval_scale", 5.0) == pytest.approx(153.0)

        if toolchain() is not None:
            prog = load_host_module(tmp_path / "shader.py", specializations=specs)
            linked = LinkedHost([prog], tmp_path / "aot_cross")
            assert linked.call("eval_scale", 5.0) == pytest.approx(153.0)
    finally:
        sys.modules.pop("_test_unified_lighting", None)
        sys.modules.pop("_test_unified_post", None)


def test_explicit_key_collision_fails_closed(tmp_path: Path) -> None:
    _make_project(
        tmp_path,
        {
            "a.py": 'import vernon_dsl as vd\nX = vd.const("X", vd.i32, default=1, key="shared.key")\n',
            "b.py": 'import vernon_dsl as vd\nY = vd.const("Y", vd.i32, default=2, key="shared.key")\n',
            "main.py": """\
from __future__ import annotations
import vernon_dsl as vd
import a
import b

@vd.host
def run() -> vd.i32:
    return vd.i32(a.X + b.Y)
""",
        },
    )
    with pytest.raises(CompileError, match="duplicate explicit specialization key 'shared.key'"):
        load_host_module(tmp_path / "main.py")


# ---------------------------------------------------------------------------
# 2. Device TypeVar + vd.const + Protocol bounds
# ---------------------------------------------------------------------------


def test_device_typevar_const_and_protocol_execution(tmp_path: Path) -> None:
    _make_project(
        tmp_path,
        {
            "materials.py": """\
from __future__ import annotations
from typing import Annotated, Protocol, TypeVar
import vernon_dsl as vd

class Material(Protocol):
    gain: vd.f32
    def evaluate(self, x: vd.f32) -> vd.f32: ...

@vd.params
class Matte:
    gain: vd.f32

    @vd.func
    def evaluate(self, x: vd.f32) -> vd.f32:
        return x * self.gain

@vd.params
class Glossy:
    gain: vd.f32
    bias: vd.f32

    @vd.func
    def evaluate(self, x: vd.f32) -> vd.f32:
        return x * self.gain + self.bias

M = TypeVar("M", bound=Material)
BOOST = vd.const("BOOST", bool, default=False)
STEPS = vd.const("STEPS", vd.i32, default=2)

@vd.kernel(workgroup_size=(1, 1, 1))
def shade(
    gid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("global_invocation_id")],
    material: M,
    out: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
) -> None:
    i = gid[0]
    acc = vd.f32(0.0)
    for k in vd.static(range(STEPS)):
        acc = acc + material.evaluate(vd.f32(i + vd.u32(k + 1)))
    if BOOST:
        acc = acc + vd.f32(10.0)
    out[i] = acc
""",
        },
    )
    mod = _import_from_path(tmp_path / "materials.py", "_test_unified_device_mat")
    try:
        # Check program_asset accepts TypeVar + vd.const keys!
        asset = vd.program_asset(
            id="tests/unified_mat",
            program=mod.shade,
            variants=[
                {mod.M: mod.Matte},
                {mod.M: mod.Glossy, mod.BOOST: True, mod.STEPS: 3},
            ],
        )
        assert len(asset.variants) == 2

        vd.init(arch=vd.cpu)
        out = vd.storage.zeros(dtype=vd.f32, shape=(3,))
        # Defaults: BOOST=False, STEPS=2 -> for i=0,1,2: sum_{k=0,1} (i+k+1)*2 = (2i+3)*2 = [6, 10, 14]
        mod.shade(mod.Matte(gain=np.float32(2.0)), out, grid=(3, 1, 1), specializations={mod.M: mod.Matte})
        np.testing.assert_allclose(out.to_numpy(), np.array([6.0, 10.0, 14.0], dtype=np.float32))

        # Glossy + BOOST=True + STEPS=3: sum_{k=0,1,2} ((i+k+1)*2 + 0.5) + 10 = (3i+6)*2 + 1.5 + 10 = [23.5, 29.5, 35.5]
        mod.shade(
            mod.Glossy(gain=np.float32(2.0), bias=np.float32(0.5)),
            out,
            grid=(3, 1, 1),
            specializations={mod.M: mod.Glossy, mod.BOOST: True, mod.STEPS: 3},
        )
        np.testing.assert_allclose(out.to_numpy(), np.array([23.5, 29.5, 35.5], dtype=np.float32))
    finally:
        sys.modules.pop("_test_unified_device_mat", None)


@pytest.mark.parametrize(
    ("bad_def", "expected_msg"),
    [
        (
            "@vd.params\nclass Bad:\n    gain: vd.f32\n",
            "does not satisfy protocol 'Material': missing method 'evaluate'",
        ),
        (
            "@vd.params\nclass Bad:\n    @vd.func\n    def evaluate(self, x: vd.f32) -> vd.f32:\n        return x\n",
            "does not satisfy protocol 'Material': missing field 'gain'",
        ),
        (
            "@vd.params\nclass Bad:\n    gain: vd.i32\n    @vd.func\n    def evaluate(self, x: vd.f32) -> vd.f32:\n        return x\n",
            "field 'gain' has type",
        ),
        (
            "@vd.params\nclass Bad:\n    gain: vd.f32\n    @vd.func\n    def evaluate(self, x: vd.f32, y: vd.f32) -> vd.f32:\n        return x + y\n",
            "method 'evaluate' takes 2 parameter\\(s\\), expected 1",
        ),
        (
            "@vd.params\nclass Bad:\n    gain: vd.f32\n    @vd.func\n    def evaluate(self, x: vd.i32) -> vd.f32:\n        return vd.f32(x)\n",
            "method 'evaluate' parameter 1 \\('x'\\) has type",
        ),
        (
            "@vd.params\nclass Bad:\n    gain: vd.f32\n    @vd.func\n    def evaluate(self, x: vd.f32) -> vd.i32:\n        return vd.i32(x)\n",
            "method 'evaluate' returns",
        ),
    ],
)
def test_device_protocol_bound_diagnostics(tmp_path: Path, bad_def: str, expected_msg: str) -> None:
    _make_project(
        tmp_path,
        {
            "bad_mat.py": f"""\
from __future__ import annotations
from typing import Protocol, TypeVar
import vernon_dsl as vd

class Material(Protocol):
    gain: vd.f32
    def evaluate(self, x: vd.f32) -> vd.f32: ...

{bad_def}

M = TypeVar("M", bound=Material)

@vd.fragment
def main(m: M, x: vd.f32) -> vd.f32:
    return m.evaluate(x)
""",
        },
    )
    key = (SpecializationAssignment("bad_mat:M", "type", "bad_mat:Bad"),)
    with pytest.raises(CompileError, match=expected_msg):
        compile_file(tmp_path / "bad_mat.py", specializations=key, entry="main")


def test_device_protocol_rejects_scalar(tmp_path: Path) -> None:
    _make_project(
        tmp_path,
        {
            "scalar_bad.py": """\
from __future__ import annotations
from typing import Protocol, TypeVar
import vernon_dsl as vd

class Material(Protocol):
    def evaluate(self, x: vd.f32) -> vd.f32: ...

M = TypeVar("M", bound=Material)

@vd.fragment
def main(m: M, x: vd.f32) -> vd.f32:
    return x
""",
        },
    )
    key = (SpecializationAssignment("scalar_bad:M", "type", "f32"),)
    with pytest.raises(CompileError, match="type 'f32' does not satisfy protocol 'Material'"):
        compile_file(tmp_path / "scalar_bad.py", specializations=key, entry="main")


# ---------------------------------------------------------------------------
# 3. Host unified specialization: vd.const + vd.When + static if + vd.static + TypeVar
#    (Python Mode & AOT Parity + Layout + C Header + Reflection)
# ---------------------------------------------------------------------------


def test_host_when_fields_params_static_if_and_unroll_parity(tmp_path: Path) -> None:
    src = tmp_path / "host_spec.py"
    _make_project(
        tmp_path,
        {
            "host_spec.py": """\
from __future__ import annotations
import vernon_dsl as vd

USE_EXTRA = vd.const("USE_EXTRA", bool, default=False)
UNROLL_N = vd.const("UNROLL_N", vd.i32, default=3)

@vd.struct
class Packet:
    base: vd.i32
    extra: vd.When[USE_EXTRA, vd.i32]

@vd.host
class Counter:
    value: vd.i32 = 0
    bonus: vd.When[USE_EXTRA, vd.i32] = 10

    def step(self, delta: vd.i32) -> vd.i32:
        for k in vd.static(range(UNROLL_N)):
            self.value = self.value + delta + vd.i32(k)
        if USE_EXTRA:
            self.value = self.value + self.bonus
        else:
            # Discarded branch references an undefined symbol; must not fail!
            self.value = self.value + vd.i32(0)
        return self.value

@vd.host
def compute(
    x: vd.i32,
    extra_arg: vd.When[USE_EXTRA, vd.i32],
) -> vd.i32:
    acc = vd.i32(0)
    for k in vd.static(range(UNROLL_N)):
        acc = acc + x + vd.i32(k)
    if USE_EXTRA:
        p = Packet(base=acc, extra=extra_arg)
        return p.base + p.extra
    else:
        p = Packet(base=acc)
        # Discarded branch may mention undefined names when USE_EXTRA is False:
        return p.base
""",
        },
    )

    # Variant A: defaults (USE_EXTRA=False, UNROLL_N=3)
    mod_off = HostModule(src)
    # Packet has only 1 field (base: i32 -> 4 bytes), Counter has only 1 field (value: i32 -> 4 bytes)
    assert mod_off.type("Packet").field_count == 1
    assert mod_off.type("Packet").size == 4
    assert mod_off.type("Counter").field_count == 1
    assert mod_off.type("Counter").size == 4
    # compute takes 1 arg (extra_arg pruned!): (10+0) + (10+1) + (10+2) = 33
    assert mod_off.call("compute", 10) == 33
    c_off = mod_off.new("Counter")
    assert c_off.step(2) == (2 + 0) + (2 + 1) + (2 + 2)
    assert mod_off.to_json(c_off) == {"value": 9}

    # Variant B: USE_EXTRA=True, UNROLL_N=4
    specs_on = {
        mod_off.namespace.USE_EXTRA: True,
        mod_off.namespace.UNROLL_N: 4,
    }
    mod_on = HostModule(src, specializations=specs_on)
    assert mod_on.type("Packet").field_count == 2
    assert mod_on.type("Packet").size == 8
    assert mod_on.type("Counter").field_count == 2
    assert mod_on.type("Counter").size == 8
    # compute takes 2 args: (10+0)+(10+1)+(10+2)+(10+3) + 5 = 46 + 5 = 51
    assert mod_on.call("compute", 10, 5) == 51
    c_on = mod_on.new("Counter")
    # step(2): (2+0)+(2+1)+(2+2)+(2+3) + bonus(10) = 14 + 10 = 24
    assert c_on.step(2) == 24
    assert mod_on.to_json(c_on) == {"value": 24, "bonus": 10}

    # Verify AOT headers, reflection, and execution match Python mode identically!
    artifacts_off = compile_host(src)
    assert "int32_t extra;" not in artifacts_off.header
    assert "int32_t bonus;" not in artifacts_off.header

    artifacts_on = compile_host(src, specializations=specs_on)
    assert "int32_t extra;" in artifacts_on.header
    assert "int32_t bonus;" in artifacts_on.header

    if toolchain() is not None:
        linked_off = LinkedHost([load_host_module(src)], tmp_path / "aot_off")
        assert linked_off.call("compute", 10) == 33
        linked_on = LinkedHost([load_host_module(src, specializations=specs_on)], tmp_path / "aot_on")
        assert linked_on.call("compute", 10, 5) == 51


def test_host_program_level_typevar_specialization_and_protocol(tmp_path: Path) -> None:
    _make_project(
        tmp_path,
        {
            "scorers.py": """\
from __future__ import annotations
from typing import Protocol, TypeVar
import vernon_dsl as vd

class Scorer(Protocol):
    def score(self, x: vd.f32) -> vd.f32: ...

@vd.struct
class Linear:
    weight: vd.f32

    @vd.func(shared=True)
    def score(self, x: vd.f32) -> vd.f32:
        return self.weight * x

@vd.struct
class Quadratic:
    a: vd.f32
    b: vd.f32

    @vd.func(shared=True)
    def score(self, x: vd.f32) -> vd.f32:
        return self.a * x * x + self.b

@vd.struct
class Broken:
    weight: vd.f32

S = TypeVar("S", bound=Scorer)

@vd.host
def run_scorer(s: S, x: vd.f32) -> vd.f32:
    return s.score(x)
""",
        },
    )
    mod_py = _import_from_path(tmp_path / "scorers.py", "_test_unified_scorers")
    try:
        assert typevar_key(mod_py.S) == "scorers:S"
        key_lin = specialization_key({mod_py.S: mod_py.Linear})
        assert key_lin[0].name == "scorers:S"
        assert key_lin[0].value == "scorers:Linear"

        hm_lin = HostModule(tmp_path / "scorers.py", specializations={mod_py.S: mod_py.Linear})
        assert hm_lin.call("run_scorer", {"weight": 3.0}, 4.0) == pytest.approx(12.0)

        hm_quad = HostModule(tmp_path / "scorers.py", specializations={mod_py.S: mod_py.Quadratic})
        assert hm_quad.call("run_scorer", {"a": 2.0, "b": 1.5}, 3.0) == pytest.approx(19.5)

        if toolchain() is not None:
            linked = LinkedHost(
                [load_host_module(tmp_path / "scorers.py", specializations={mod_py.S: mod_py.Quadratic})],
                tmp_path / "aot_scorer",
            )
            assert linked.call("run_scorer", {"a": 2.0, "b": 1.5}, 3.0) == pytest.approx(19.5)

        with pytest.raises(
            CompileError, match="type 'Broken' does not satisfy protocol 'Scorer': missing method 'score'"
        ):
            load_host_module(tmp_path / "scorers.py", specializations={mod_py.S: mod_py.Broken})
    finally:
        sys.modules.pop("_test_unified_scorers", None)


# ---------------------------------------------------------------------------
# 4. Host Multi-Instantiation Generics: Generic @vd.func & Generic[T] Classes
# ---------------------------------------------------------------------------


def test_host_generic_functions_and_protocol_bounds_aot_and_python(tmp_path: Path) -> None:
    src = tmp_path / "generics_fn.py"
    _make_project(
        tmp_path,
        {
            "generics_fn.py": """\
from __future__ import annotations
from typing import Protocol, Self, TypeVar
import vernon_dsl as vd

T = TypeVar("T")

class Combinable(Protocol):
    def combine(self, other: Self) -> Self: ...

C = TypeVar("C", bound=Combinable)

@vd.struct
class Vec1:
    v: vd.f32

    @vd.func(shared=True)
    def combine(self, other: Vec1) -> Vec1:
        return Vec1(v=self.v + other.v)

@vd.struct
class Tag:
    code: vd.i32

    @vd.func(shared=True)
    def combine(self, other: Tag) -> Tag:
        return Tag(code=self.code * vd.i32(10) + other.code)

@vd.func(shared=True)
def clamp_val(x: T, lo: T, hi: T) -> T:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x

@vd.host
def first_or(xs: list[T], fallback: T) -> T:
    if len(xs) > 0:
        return xs[0]
    return fallback

@vd.func(shared=True)
def combine_twice(a: C, b: C) -> C:
    return a.combine(b).combine(b)

@vd.host
def run_generics() -> vd.f32:
    a = clamp_val(vd.i32(10), vd.i32(0), vd.i32(5))
    b = clamp_val(vd.f32(1.5), vd.f32(0.0), vd.f32(1.0))
    nums: list[vd.i32] = [vd.i32(7), vd.i32(8)]
    empty_s: list[str] = []
    head_n = first_or(nums, vd.i32(-1))
    head_s = first_or(empty_s, "ok")
    v = combine_twice(Vec1(v=vd.f32(1.0)), Vec1(v=vd.f32(2.0)))
    t = combine_twice(Tag(code=vd.i32(1)), Tag(code=vd.i32(2)))
    # a=5, b=1.0, head_n=7, len(head_s)=2, v.v=5.0, t.code=122 -> total = 142.0
    return vd.f32(a + head_n + vd.i32(len(head_s)) + t.code) + b + v.v
""",
        },
    )

    mod = HostModule(src)
    assert mod.call("run_generics") == pytest.approx(142.0)

    if toolchain() is not None:
        linked = LinkedHost([load_host_module(src)], tmp_path / "aot_gen_fn")
        alloc = _CountingAllocator()
        alloc.attach(linked)
        assert linked.call("run_generics") == pytest.approx(142.0)
        assert alloc.live == {}, f"leaked {alloc.live}"


def test_host_generic_function_protocol_bound_rejection(tmp_path: Path) -> None:
    src = tmp_path / "bad_gen_fn.py"
    _make_project(
        tmp_path,
        {
            "bad_gen_fn.py": """\
from __future__ import annotations
from typing import Protocol, TypeVar
import vernon_dsl as vd

class Scorer(Protocol):
    def score(self, x: vd.f32) -> vd.f32: ...

S = TypeVar("S", bound=Scorer)

@vd.struct
class WrongReturn:
    k: vd.i32

    @vd.func(shared=True)
    def score(self, x: vd.f32) -> vd.i32:
        return self.k

@vd.func(shared=True)
def apply_scorer(s: S, x: vd.f32) -> vd.f32:
    return s.score(x)

@vd.host
def main() -> vd.f32:
    return apply_scorer(WrongReturn(k=vd.i32(3)), vd.f32(2.0))
""",
        },
    )
    with pytest.raises(
        CompileError,
        match="type 'WrongReturn' does not satisfy protocol 'Scorer': method 'score' returns i32, expected f32",
    ):
        load_host_module(src)


def test_host_generic_function_typevar_mismatch_rejection(tmp_path: Path) -> None:
    src = tmp_path / "bad_tv_conflict.py"
    _make_project(
        tmp_path,
        {
            "bad_tv_conflict.py": """\
from __future__ import annotations
from typing import TypeVar
import vernon_dsl as vd

T = TypeVar("T")

@vd.func(shared=True)
def pick(a: T, b: T) -> T:
    return a

@vd.host
def main() -> vd.i32:
    return pick(vd.i32(1), vd.f32(2.0))
""",
        },
    )
    with pytest.raises(CompileError, match="type variable 'T' bound to i32, cannot pass f32"):
        load_host_module(src)


def test_host_generic_struct_and_host_class_multi_instantiation(tmp_path: Path) -> None:
    src = tmp_path / "generic_classes.py"
    _make_project(
        tmp_path,
        {
            "generic_classes.py": """\
from __future__ import annotations
from typing import Generic, Protocol, TypeVar
import vernon_dsl as vd

T = TypeVar("T")

class Evaluator(Protocol):
    def eval_at(self, x: vd.f32) -> vd.f32: ...

E = TypeVar("E", bound=Evaluator)

@vd.struct
class ScaleEval:
    k: vd.f32

    @vd.func(shared=True)
    def eval_at(self, x: vd.f32) -> vd.f32:
        return self.k * x

@vd.struct
class Pair(Generic[T]):
    first: T
    second: T

    @vd.func(shared=True)
    def total(self) -> T:
        return self.first + self.second

@vd.host
class Accumulator(Generic[T]):
    acc: T = 0
    extra_f: vd.When[T == vd.f32, vd.f32] = 0.5

    def push(self, v: T) -> T:
        self.acc = self.acc + v
        if T == vd.f32:
            return self.acc + self.extra_f
        return self.acc

@vd.struct
class Wrapper(Generic[E]):
    inner: E

    @vd.func(shared=True)
    def run(self, x: vd.f32) -> vd.f32:
        return self.inner.eval_at(x)

@vd.host
def test_all() -> vd.f32:
    pi: Pair[vd.i32] = Pair[vd.i32](first=vd.i32(3), second=vd.i32(4))
    pf: Pair[vd.f32] = Pair[vd.f32](first=vd.f32(1.5), second=vd.f32(2.5))
    ai = Accumulator[vd.i32]()
    af = Accumulator[vd.f32]()
    ri = ai.push(pi.total())      # 7
    rf = af.push(pf.total())      # 4.0 + 0.5 = 4.5
    w: Wrapper[ScaleEval] = Wrapper[ScaleEval](inner=ScaleEval(k=vd.f32(2.0)))
    rw = w.run(vd.f32(3.0))       # 6.0
    return vd.f32(ri) + rf + rw   # 17.5
""",
        },
    )

    mod = HostModule(src)
    # Both concrete instantiations coexist in VhType reflection with distinct layouts!
    assert mod.type("Accumulator__i32").field_count == 1
    assert mod.type("Accumulator__f32").field_count == 2
    assert mod.type("Pair__i32").size == 8
    assert mod.type("Pair__f32").size == 8
    assert mod.call("test_all") == pytest.approx(17.5)

    # External Python caller can also index mod.namespace.Pair[vd.i32]
    assert mod.namespace.Pair[vd.i32].__name__ == "Pair__i32"
    assert mod.namespace.Pair[vd.f32].__name__ == "Pair__f32"

    if toolchain() is not None:
        linked = LinkedHost([load_host_module(src)], tmp_path / "aot_gen_cls")
        assert linked.call("test_all") == pytest.approx(17.5)


def test_host_generic_class_protocol_bound_rejection(tmp_path: Path) -> None:
    src = tmp_path / "bad_gen_cls.py"
    _make_project(
        tmp_path,
        {
            "bad_gen_cls.py": """\
from __future__ import annotations
from typing import Generic, Protocol, TypeVar
import vernon_dsl as vd

class Evaluator(Protocol):
    def eval_at(self, x: vd.f32) -> vd.f32: ...

E = TypeVar("E", bound=Evaluator)

@vd.struct
class NotAnEvaluator:
    x: vd.f32

@vd.struct
class Wrapper(Generic[E]):
    inner: E

@vd.host
def main() -> vd.f32:
    w = Wrapper[NotAnEvaluator](inner=NotAnEvaluator(x=vd.f32(1.0)))
    return w.inner.x
""",
        },
    )
    with pytest.raises(
        CompileError, match="type 'NotAnEvaluator' does not satisfy protocol 'Evaluator': missing method 'eval_at'"
    ):
        load_host_module(src)


def test_required_const_without_default_is_rejected_when_omitted(tmp_path: Path) -> None:
    src = tmp_path / "req_const.py"
    _make_project(
        tmp_path,
        {
            "req_const.py": """\
from __future__ import annotations
import vernon_dsl as vd

COUNT = vd.const("COUNT", vd.i32)

@vd.host
def get_count() -> vd.i32:
    return vd.i32(COUNT)
""",
        },
    )
    with pytest.raises(CompileError, match="missing specialization 'req_const:COUNT'"):
        load_host_module(src)

    mod_py = _import_from_path(src, "_test_unified_req_const")
    try:
        hm = HostModule(src, specializations={mod_py.COUNT: 42})
        assert hm.call("get_count") == 42
    finally:
        sys.modules.pop("_test_unified_req_const", None)


def test_cross_module_protocol_typevar_and_generic_class(tmp_path: Path) -> None:
    _make_project(
        tmp_path,
        {
            "contracts.py": """\
from __future__ import annotations
from typing import Generic, Protocol, TypeVar
import vernon_dsl as vd

class Metric(Protocol):
    def value(self) -> vd.f32: ...

M = TypeVar("M", bound=Metric)
T = TypeVar("T")

@vd.struct
class Box(Generic[T]):
    item: T
""",
            "impls.py": """\
from __future__ import annotations
import vernon_dsl as vd

@vd.struct
class ConstantMetric:
    v: vd.f32

    @vd.func(shared=True)
    def value(self) -> vd.f32:
        return self.v
""",
            "app.py": """\
from __future__ import annotations
import vernon_dsl as vd
from contracts import Box, M
from impls import ConstantMetric

@vd.host
def measure(m: M) -> vd.f32:
    b: Box[vd.f32] = Box[vd.f32](item=m.value())
    return b.item * vd.f32(2.0)
""",
        },
    )
    contracts = _import_from_path(tmp_path / "contracts.py", "_test_xmod_contracts")
    impls = _import_from_path(tmp_path / "impls.py", "_test_xmod_impls")
    try:
        prog = load_host_module(tmp_path / "app.py", specializations={contracts.M: impls.ConstantMetric})
        if toolchain() is not None:
            linked = LinkedHost([prog], tmp_path / "aot_xmod")
            assert linked.call("measure", {"v": 3.5}) == pytest.approx(7.0)
    finally:
        sys.modules.pop("_test_xmod_contracts", None)
        sys.modules.pop("_test_xmod_impls", None)


def test_variant_with_when_field_pruning_aot_and_python(tmp_path: Path) -> None:
    src = tmp_path / "var_when.py"
    _make_project(
        tmp_path,
        {
            "var_when.py": """\
from __future__ import annotations
from typing import TypeAlias
import vernon_dsl as vd

WITH_TAG = vd.const("WITH_TAG", bool, default=False)

@vd.struct
class Ping:
    pass

@vd.struct
class Data:
    val: vd.i32
    tag: vd.When[WITH_TAG, vd.i32]

Msg: TypeAlias = Ping | Data

@vd.host
def sum_msg(m: Msg) -> vd.i32:
    match m:
        case Ping():
            return vd.i32(0)
        case Data(val=v):
            if WITH_TAG:
                return v + vd.i32(100)
            return v
""",
        },
    )
    hm_off = HostModule(src)
    # Without WITH_TAG: tag(4) + val(4) = 8 bytes
    assert hm_off.type("Msg").size == 8
    assert hm_off.call("sum_msg", hm_off.namespace.Data(val=7)) == 7

    hm_on = HostModule(src, specializations={hm_off.namespace.WITH_TAG: True})
    # With WITH_TAG: tag(4) + val(4) + tag_field(4) = 12 bytes
    assert hm_on.type("Msg").size == 12
    assert hm_on.call("sum_msg", hm_on.namespace.Data(val=7, tag=9)) == 107

    if toolchain() is not None:
        linked_on = LinkedHost(
            [load_host_module(src, specializations={hm_off.namespace.WITH_TAG: True})],
            tmp_path / "aot_var_when",
        )
        assert linked_on.call("sum_msg", {"Data": {"val": 7, "tag": 9}}) == 107
