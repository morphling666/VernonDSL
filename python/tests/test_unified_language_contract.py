"""Unified Language Contract compliance & anti-divergence tests (Python + AOT parity + zero leaks).

Covers:
1. Single authoritative portable intrinsics registry parity across `intrinsics_spec`, `intrinsics`,
   `frontend.inference_core`, and `hostlang.frontend`.
2. Core Pure SSA intrinsics & constructors in HostLang: `vd.reflect`, `vd.matmul`, `@`,
   `vd.tensor.zeros`, `vd.tensor.full`, `vd.tensor.eye`.
3. Pure SSA Value closure: `Vector[Struct, N]`, `Tensor[Tuple, N]`, `TensorStorage[Struct, (N,)]`,
   and `TensorStorage[i64/u64, (N,)]`.
4. `@vd.struct` automatic tier derivation: Pure SSA `@vd.struct` (GPU + `Tensor`/`TensorStorage`) vs
   Host-only Value `@vd.struct` holding `@vd.handle` / `Optional` (`vd.replace`, C ABI header emission,
   rejected in GPU kernels and `Tensor`/`TensorStorage`), plus strict rejection of heap-owning containers
   and mutable `@vd.host` classes inside `@vd.struct`.
"""

from __future__ import annotations

import ctypes
import textwrap
from pathlib import Path

import pytest
import vernon_dsl as vd
from host_aot import LinkedHost, toolchain
from test_host_strs import _CountingAllocator
from vernon_dsl import intrinsics
from vernon_dsl.diagnostics import CompileError
from vernon_dsl.frontend.compiler import Compiler
from vernon_dsl.frontend.inference_core import _MATH_SIGNATURES
from vernon_dsl.hostlang import ExternRegistry, HostModule, load_host_module
from vernon_dsl.hostlang.aot import compile_programs, load_programs
from vernon_dsl.hostlang.frontend import _INTRINSICS as _HOST_INTRINSICS
from vernon_dsl.language.intrinsics_spec import MATH_INTRINSICS, MATH_SIGNATURES, PORTABLE_INTRINSICS


def _native_available() -> bool:
    try:
        from vernon_dsl import _native

        return hasattr(_native, "_host_runtime_symbols")
    except ImportError:
        return False


def test_portable_intrinsics_single_authoritative_registry() -> None:
    """Every compiler frontend, HostLang frontend, and Python runtime module shares one portable intrinsic set."""

    assert _MATH_SIGNATURES is MATH_SIGNATURES
    assert _HOST_INTRINSICS == PORTABLE_INTRINSICS
    assert set(MATH_INTRINSICS) <= PORTABLE_INTRINSICS
    assert {"reflect", "matmul", "clamp", "dot", "cross", "norm", "normalize", "fma"} <= PORTABLE_INTRINSICS
    for name in PORTABLE_INTRINSICS:
        assert hasattr(intrinsics, name), f"vernon_dsl.intrinsics missing portable intrinsic '{name}'"


_PARITY_PROGRAM = textwrap.dedent(
    """
    from typing import Optional
    import vernon_dsl as vd
    from vernon_dsl import Matrix, Tensor, TensorStorage, Tuple, Vector, f32, f64, i32, i64, u64


    @vd.handle(c_type="UnifiedNode")
    class Node:
        pass


    @vd.struct(c_type="UnifiedParticle")
    class Particle:
        pos: Vector[f32, 3]
        id: i32


    @vd.struct(c_type="UnifiedHit", meta=vd.meta(tag="hit"))
    class Hit:
        node: Node
        opt_node: Optional[Node]
        opt_dist: Optional[f32]
        particle: Particle


    @vd.host
    class StorageBag:
        particles: TensorStorage[Particle, (3,)] = vd.storage.zeros(dtype=Particle, shape=(3,))
        ints64: TensorStorage[i64, (2,)] = vd.storage.zeros(dtype=i64, shape=(2,))
        uints64: TensorStorage[u64, (2,)] = vd.storage.zeros(dtype=u64, shape=(2,))

        @vd.host
        def run_storage_check(self) -> i32:
            p0 = Particle(pos=Vector([f32(1.0), f32(2.0), f32(3.0)]), id=11)
            p1 = Particle(pos=Vector([f32(4.0), f32(5.0), f32(6.0)]), id=22)
            self.particles[0] = p0
            self.particles[2] = p1
            self.ints64[0] = i64(-10000000000)
            self.ints64[1] = i64(10000000042)
            self.uints64[0] = u64(7)
            self.uints64[1] = u64(13)
            got0: Particle = self.particles[0]
            got1: Particle = self.particles[1]
            got2: Particle = self.particles[2]
            score: i32 = 0
            if got0.id == 11 and got1.id == 0 and got2.id == 22:
                score += 1
            if vd.abs(got0.pos[2] - f32(3.0)) < f32(1e-5) and vd.abs(got2.pos[0] - f32(4.0)) < f32(1e-5):
                score += 2
            if self.ints64[0] + self.ints64[1] == i64(42) and self.uints64[0] + self.uints64[1] == u64(20):
                score += 4
            return score


    @vd.host(effects="pure")
    def test_portable_intrinsics_and_constructors() -> i32:
        score: i32 = 0
        # vd.reflect(incident, normal) = incident - 2 * dot(normal, incident) * normal
        inc: Vector[f32, 3] = Vector([f32(1.0), f32(-1.0), f32(0.0)])
        nrm: Vector[f32, 3] = Vector([f32(0.0), f32(1.0), f32(0.0)])
        ref: Vector[f32, 3] = vd.reflect(inc, nrm)
        if (
            vd.abs(ref[0] - f32(1.0)) < f32(1e-4)
            and vd.abs(ref[1] - f32(1.0)) < f32(1e-4)
            and vd.abs(ref[2]) < f32(1e-4)
        ):
            score += 1

        # vd.tensor.zeros, vd.tensor.full, vd.tensor.eye
        z: Vector[f32, 3] = vd.tensor.zeros(f32, (3,))
        f: Vector[f32, 3] = vd.tensor.full(f32, (3,), f32(2.5))
        eye3: Matrix[f32, 3, 3] = vd.tensor.eye(f32, 3)
        if vd.abs(z[0] + z[1] + z[2]) < f32(1e-5) and vd.abs(f[0] + f[1] + f[2] - f32(7.5)) < f32(1e-4):
            score += 2

        # vd.matmul and @ operator (mat @ vec, mat @ mat, vec @ vec)
        mv: Vector[f32, 3] = eye3 @ f
        m2: Matrix[f32, 2, 2] = Matrix([[f32(1.0), f32(2.0)], [f32(3.0), f32(4.0)]])
        m3: Matrix[f32, 2, 2] = vd.matmul(m2, vd.tensor.eye(f32, 2))
        vv: f32 = Vector([f32(1.0), f32(2.0), f32(3.0)]) @ Vector([f32(4.0), f32(5.0), f32(6.0)])
        if (
            vd.abs(mv[1] - f32(2.5)) < f32(1e-4)
            and vd.abs(m3[1, 0] - f32(3.0)) < f32(1e-4)
            and vd.abs(vv - f32(32.0)) < f32(1e-4)
        ):
            score += 4

        # Pure SSA closure: Vector[Struct, N] and Tensor[Tuple, N]
        pts: Vector[Particle, 2] = Vector(
            [
                Particle(pos=Vector([f32(1.0), f32(0.0), f32(0.0)]), id=5),
                Particle(pos=Vector([f32(0.0), f32(2.0), f32(0.0)]), id=9),
            ]
        )
        pairs: Vector[Tuple[i32, f32], 2] = Vector([(10, f32(1.5)), (20, f32(2.5))])
        if pts[0].id + pts[1].id == 14 and vd.abs(pts[1].pos[1] - f32(2.0)) < f32(1e-4):
            score += 8
        if pairs[0][0] + pairs[1][0] == 30 and vd.abs(pairs[0][1] + pairs[1][1] - f32(4.0)) < f32(1e-4):
            score += 16
        return score


    @vd.host(effects="pure")
    def test_host_value_structs(n1: Node, n2: Node) -> i32:
        p = Particle(pos=Vector([f32(3.0), f32(4.0), f32(0.0)]), id=7)
        h1 = Hit(node=n1, opt_node=None, opt_dist=f32(5.0), particle=p)
        h2 = vd.replace(h1, opt_node=n2, opt_dist=None)
        score: i32 = 0
        d1: Optional[f32] = h1.opt_dist
        if h1.node == n1 and h1.opt_node is None and d1 is not None and vd.abs(d1 - f32(5.0)) < f32(1e-4):
            score += 1
        if h2.node == n1 and h2.opt_node == n2 and h2.opt_dist is None and h2.particle.id == 7:
            score += 2
        return score


    @vd.host
    def test_storage_bag() -> i32:
        bag: StorageBag = StorageBag()
        return bag.run_storage_check()
    """
)


@pytest.mark.skipif(not _native_available(), reason="vernon_dsl._native was built without Host AOT")
def test_unified_contract_python_and_aot_parity(tmp_path: Path) -> None:
    source = tmp_path / "unified_parity.py"
    source.write_text(_PARITY_PROGRAM, encoding="utf-8")

    py_mod = HostModule(source, ExternRegistry())
    py_results = (
        int(py_mod.call("test_portable_intrinsics_and_constructors")),
        int(py_mod.call("test_host_value_structs", 101, 202)),
        int(py_mod.call("test_storage_bag")),
    )
    assert py_results == (31, 3, 7)

    programs = load_programs(source)
    artifacts = compile_programs(programs)
    assert "typedef struct UnifiedHit" in artifacts.header
    assert "UnifiedNode node;" in artifacts.header

    if toolchain() is None:
        return

    library = LinkedHost(programs, tmp_path, ExternRegistry())
    counting = _CountingAllocator()
    library.table.allocator[0] = ctypes.addressof(counting.record)

    aot_results = (
        int(library.call("test_portable_intrinsics_and_constructors")),
        int(library.call("test_host_value_structs", 101, 202)),
        int(library.call("test_storage_bag")),
    )
    assert aot_results == py_results
    assert counting.allocations > 0
    assert not counting.live


@pytest.mark.parametrize(
    ("snippet", "match"),
    [
        # @vd.struct rejects heap-owning containers, Optional[str], and mutable @vd.host classes
        (
            """
            @vd.struct
            class BadStrInStruct:
                name: str
            """,
            "only mutable @vd.host class instances own memory",
        ),
        (
            """
            @vd.struct
            class BadListInStruct:
                xs: list[i32]
            """,
            "only mutable @vd.host class instances own memory",
        ),
        (
            """
            @vd.struct
            class BadOptStrInStruct:
                s: Optional[str]
            """,
            "only mutable @vd.host class instances own memory",
        ),
        (
            """
            @vd.host
            class MutableObj:
                v: i32 = 0

            @vd.struct
            class BadMutableInStruct:
                m: MutableObj
            """,
            "cannot be held in a Struct",
        ),
        # Non-SSA types (handles, Host-only @vd.struct holding handles or Optional) cannot live inside TensorStorage
        (
            """
            @vd.handle
            class H:
                pass

            @vd.struct
            class HandleStruct:
                h: H

            @vd.host
            class Holder:
                s: TensorStorage[HandleStruct, (2,)] = vd.storage.zeros(dtype=HandleStruct, shape=(2,))
            """,
            "Pure SSA",
        ),
        (
            """
            @vd.struct
            class OptStruct:
                x: Optional[i32]

            @vd.struct
            class NestedOptStruct:
                inner: OptStruct

            @vd.host
            class Holder:
                s: TensorStorage[NestedOptStruct, (2,)] = vd.storage.zeros(dtype=NestedOptStruct, shape=(2,))
            """,
            "Pure SSA",
        ),
        (
            """
            @vd.handle
            class H:
                pass

            @vd.host
            class Holder:
                s: TensorStorage[H, (2,)] = vd.storage.zeros(dtype=H, shape=(2,))
            """,
            "Pure SSA",
        ),
        # Host-only @vd.struct cannot live inside Vector / Tensor
        (
            """
            @vd.handle
            class H:
                pass

            @vd.struct
            class HandleStruct:
                h: H

            @vd.host(effects="pure")
            def run(a: HandleStruct) -> i32:
                t = Vector([a, a])
                return 0
            """,
            "incompatible types",
        ),
        (
            """
            @vd.struct
            class OptStruct:
                x: Optional[i32]

            @vd.host(effects="pure")
            def run(a: OptStruct) -> i32:
                t = Vector([a, a])
                return 0
            """,
            "incompatible types",
        ),
    ],
)
def test_four_tier_type_system_fail_closed_diagnostics(tmp_path: Path, snippet: str, match: str) -> None:
    source = tmp_path / "invalid_tier.py"
    header = textwrap.dedent(
        """
        from typing import Optional
        import vernon_dsl as vd
        from vernon_dsl import TensorStorage, Vector, f32, i32

        """
    )
    source.write_text(header + textwrap.dedent(snippet), encoding="utf-8")
    with pytest.raises(CompileError, match=match):
        load_host_module(source)


def test_device_compiler_rejects_host_only_struct_fields() -> None:
    """GPU kernels reject any @vd.struct containing non-SSA fields such as Optional."""

    source = textwrap.dedent(
        """
        from typing import Optional
        import vernon_dsl as vd
        from vernon_dsl import TensorView, i32, read_write

        @vd.struct
        class HostOnly:
            x: Optional[i32]

        @vd.kernel(workgroup_size=(1, 1, 1))
        def k(out: TensorView[i32, 1, read_write]) -> None:
            out[0] = 0
        """
    )
    with pytest.raises(CompileError):
        Compiler().compile(source)


def test_structured_tensor_storage_indexing_modes() -> None:
    """Struct and subdtype (Vector) TensorStorage support single-element, slice, and advanced indexing."""

    @vd.struct
    class Pair:
        a: vd.i32
        b: vd.f32

    # Structured dtype (subdtype is None): single element, basic slice, advanced index
    pairs = vd.storage.zeros(dtype=Pair, shape=(4,))
    pairs[0] = Pair(a=1, b=vd.f32(1.5))
    pairs[1:3] = [Pair(a=2, b=vd.f32(2.5)), Pair(a=3, b=vd.f32(3.5))]
    pairs[[0, 3]] = [Pair(a=10, b=vd.f32(10.5)), Pair(a=40, b=vd.f32(40.5))]
    assert (int(pairs[0].a), float(pairs[0].b)) == (10, 10.5)
    assert (int(pairs[1].a), float(pairs[1].b)) == (2, 2.5)
    assert (int(pairs[3].a), float(pairs[3].b)) == (40, 40.5)
    sliced = pairs[1:3]
    assert sliced.shape == (2,)
    assert (int(sliced[0].a), float(sliced[0].b)) == (2, 2.5)
    assert (int(sliced[1].a), float(sliced[1].b)) == (3, 3.5)

    # Subdtype element (Vector[f32, 3]): single element, basic slice, advanced index
    vecs = vd.storage.zeros(dtype=vd.Vector[vd.f32, 3], shape=(3,))
    v0 = vd.Vector([vd.f32(1.0), vd.f32(2.0), vd.f32(3.0)])
    v1 = vd.Vector([vd.f32(4.0), vd.f32(5.0), vd.f32(6.0)])
    v2 = vd.Vector([vd.f32(7.0), vd.f32(8.0), vd.f32(9.0)])
    vecs[0] = v0
    vecs[1:3] = [v1, v2]
    assert tuple(float(x) for x in vecs[0]) == (1.0, 2.0, 3.0)
    assert tuple(float(x) for x in vecs[2]) == (7.0, 8.0, 9.0)
    vecs[[0, 2]] = [v2, v0]
    assert tuple(float(x) for x in vecs[0]) == (7.0, 8.0, 9.0)
    assert tuple(float(x) for x in vecs[2]) == (1.0, 2.0, 3.0)
    vslice = vecs[0:2]
    assert vslice.shape == (2, 3)
    assert tuple(float(x) for x in vslice[1]) == (4.0, 5.0, 6.0)
