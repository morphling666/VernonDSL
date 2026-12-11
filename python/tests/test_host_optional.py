"""Host `Optional[T]` / `T | None` semantics:
- Zero-cost handle niche (`Optional[Handle]`, sizeof == 8, no wrapper struct in C header)
- Tagged value optionals (`Optional[i32]`, `Optional[bool]`, `Optional[Point]`, `Optional[Tuple]`, `Optional[Mode]`)
- Owned `Optional[str]` with zero leaks verified under `_CountingAllocator`
- Flow-sensitive narrowing (`if x is not None:`, `if x is None: return/continue`, `IfExp`, reassigning narrowed locals)
- Default `= None` params & class fields, `list[Optional[T]]`, `==` / `!=` / `is None` / `is not None`
- Compile-time diagnostics for unnarrowed use, nested Optional, unsupported inner types, unannotated None, non-None `is`.
"""

from __future__ import annotations

import ctypes
import textwrap
from pathlib import Path
from typing import Any

import pytest
from host_aot import LinkedHost, toolchain
from test_host_strs import _CountingAllocator
from vernon_dsl.diagnostics import CompileError
from vernon_dsl.frontend.model import ConcreteType
from vernon_dsl.hostlang import ExternRegistry, HostModule
from vernon_dsl.hostlang.aot import compile_programs, load_programs
from vernon_dsl.hostlang.layout import Layout, layout


def _native_available() -> bool:
    try:
        from vernon_dsl import _native

        return hasattr(_native, "_host_runtime_symbols")
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _native_available(), reason="vernon_dsl._native was built without Host AOT")


_PROGRAM = textwrap.dedent(
    """
    from enum import IntEnum
    from typing import Optional
    import vernon_dsl as vd
    from vernon_dsl import Tuple, i32


    @vd.handle
    class Entity:
        pass


    @vd.struct
    class Point:
        x: i32
        y: i32


    @vd.enum
    class Mode(IntEnum):
        IDLE = 0
        RUN = 1


    @vd.host
    class Tracker:
        target: Entity | None = None

        @vd.host
        def set_target(self, e: Optional[Entity] = None) -> None:
            self.target = e

        @vd.host
        def has_target(self) -> bool:
            return self.target is not None

        @vd.host
        def same_target(self, e: Optional[Entity]) -> bool:
            return self.target == e


    @vd.host
    class Labelled:
        label: Optional[str] = None
        tags: list[Optional[str]] = []

        @vd.host
        def set_label(self, s: Optional[str] = None) -> None:
            self.label = s

        @vd.host
        def greet(self) -> str:
            lbl: Optional[str] = self.label
            if lbl is None:
                return "anonymous"
            return "hello " + lbl

        @vd.host
        def push_tag(self, s: Optional[str]) -> None:
            self.tags.append(s)

        @vd.host
        def non_empty_tag_chars(self) -> i32:
            total: i32 = 0
            for t in self.tags:
                if t is not None:
                    total += len(t)
            return total


    @vd.host
    def pick_entity(a: Optional[Entity], b: Entity) -> Entity:
        if a is not None:
            return a
        return b


    @vd.host
    def maybe_entity(flag: bool, e: Entity) -> Entity | None:
        if flag:
            return e
        return None


    @vd.host
    def early_guard(e: Optional[Entity], fallback: Entity) -> Entity:
        if e is None:
            return fallback
        return e


    @vd.host
    def unwrap_or(x: Optional[i32] = None, default: i32 = 10) -> i32:
        if x is not None:
            return x + 1
        return default


    @vd.host
    def unwrap_bool(b: bool | None) -> i32:
        if b is None:
            return -1
        return 1 if b else 0


    @vd.host
    def make_point(flag: bool) -> Optional[Point]:
        if flag:
            return Point(x=3, y=4)
        return None


    @vd.host
    def point_sum(p: Optional[Point]) -> i32:
        if p is None:
            return -1
        return p.x + p.y


    @vd.host
    def opt_tuple(flag: bool) -> Optional[Tuple[i32, i32]]:
        if flag:
            return (7, 8)
        return None


    @vd.host
    def sum_opt_tuple(t: Optional[Tuple[i32, i32]]) -> i32:
        return t[0] + t[1] if t is not None else 0


    @vd.host
    def opt_enum_eq(a: Optional[Mode], b: Optional[Mode]) -> bool:
        return a == b


    @vd.host
    def opt_i32_eq(a: Optional[i32], b: Optional[i32]) -> bool:
        return a == b


    @vd.host
    def sum_present(xs: list[Optional[i32]]) -> i32:
        total: i32 = 0
        for item in xs:
            if item is None:
                continue
            total += item
        return total


    @vd.host
    def ifexp_narrow(a: Optional[i32], b: Optional[i32]) -> i32:
        left: i32 = a * 2 if a is not None else 1
        right: i32 = 3 if b is None else b * 3
        return left + right


    @vd.host
    def reassign_narrowed(x: Optional[i32]) -> Optional[i32]:
        if x is not None:
            if x < 0:
                x = None
            else:
                x = x + 10
        return x


    @vd.host
    def else_narrow(x: Optional[i32]) -> i32:
        if x is None:
            return 0
        else:
            return x + 100


    @vd.host
    def make_label(flag: bool, name: str) -> Optional[str]:
        if flag:
            return "tag:" + name
        return None


    @vd.host
    def opt_str_len(s: Optional[str]) -> i32:
        if s is None:
            return -1
        return len(s)


    @vd.host
    def opt_str_eq(a: Optional[str], b: Optional[str]) -> bool:
        return a == b


    @vd.host
    def opt_str_roundtrip(flag: bool) -> Optional[str]:
        s: Optional[str] = make_label(flag, "ok")
        if s is not None:
            if s.startswith("tag:"):
                return s + "!"
        return None


    @vd.host
    def test_handles(e1: Entity, e2: Entity) -> i32:
        score: i32 = 0
        if pick_entity(e1, e2) == e1:
            score += 1
        if pick_entity(None, e2) == e2:
            score += 2
        if maybe_entity(True, e1) == e1:
            score += 4
        if maybe_entity(False, e1) is None:
            score += 8
        if early_guard(e1, e2) == e1:
            score += 16
        if early_guard(None, e2) == e2:
            score += 32
        t: Tracker = Tracker()
        if not t.has_target() and t.same_target(None) and not t.same_target(e1):
            score += 64
        t.set_target(e1)
        if t.has_target() and t.same_target(e1) and not t.same_target(e2):
            score += 128
        t.set_target()
        if not t.has_target():
            score += 256
        return score


    @vd.host
    def test_values() -> i32:
        score: i32 = 0
        if unwrap_or() == 10 and unwrap_or(5) == 6 and unwrap_or(None, 20) == 20:
            score += 1
        if unwrap_bool(None) == -1 and unwrap_bool(False) == 0 and unwrap_bool(True) == 1:
            score += 2
        if point_sum(make_point(True)) == 7 and point_sum(make_point(False)) == -1:
            score += 4
        if sum_opt_tuple(opt_tuple(True)) == 15 and sum_opt_tuple(opt_tuple(False)) == 0:
            score += 8
        if (
            opt_enum_eq(Mode.RUN, Mode.RUN)
            and not opt_enum_eq(Mode.RUN, Mode.IDLE)
            and not opt_enum_eq(Mode.RUN, None)
            and opt_enum_eq(None, None)
        ):
            score += 16
        if (
            opt_i32_eq(5, 5)
            and not opt_i32_eq(5, 6)
            and not opt_i32_eq(5, None)
            and opt_i32_eq(None, None)
        ):
            score += 32
        xs: list[Optional[i32]] = [1, None, 2, None, 3]
        if sum_present(xs) == 6:
            score += 64
        if (
            ifexp_narrow(4, 5) == 23
            and ifexp_narrow(None, 5) == 16
            and ifexp_narrow(4, None) == 11
            and ifexp_narrow(None, None) == 4
        ):
            score += 128
        if (
            reassign_narrowed(5) == 15
            and reassign_narrowed(-2) is None
            and reassign_narrowed(None) is None
        ):
            score += 256
        if else_narrow(7) == 107 and else_narrow(None) == 0:
            score += 512
        return score


    @vd.host
    def test_opt_strings() -> i32:
        score: i32 = 0
        if make_label(True, "abc") == "tag:abc" and make_label(False, "abc") is None:
            score += 1
        if opt_str_len("hello") == 5 and opt_str_len(None) == -1:
            score += 2
        if (
            opt_str_eq("a", "a")
            and not opt_str_eq("a", "b")
            and not opt_str_eq("a", None)
            and opt_str_eq(None, None)
        ):
            score += 4
        if opt_str_roundtrip(True) == "tag:ok!" and opt_str_roundtrip(False) is None:
            score += 8
        obj: Labelled = Labelled()
        if obj.greet() == "anonymous":
            score += 16
        obj.set_label("world")
        if obj.greet() == "hello world":
            score += 32
        obj.set_label()
        if obj.greet() == "anonymous":
            score += 64
        obj.push_tag("ab")
        obj.push_tag(None)
        obj.push_tag("cde")
        if obj.non_empty_tag_chars() == 5:
            score += 128
        return score
    """
)


def _run_python(source: Path) -> list[Any]:
    module = HostModule(source, ExternRegistry())
    e1, e2 = 42, 99
    results: list[Any] = [
        int(module.call("test_handles", e1, e2)),
        int(module.call("test_values")),
        int(module.call("test_opt_strings")),
        module.call("make_label", True, "xyz"),
        module.call("make_label", False, "xyz"),
        module.call("maybe_entity", True, e1),
        module.call("maybe_entity", False, e1),
        module.call("unwrap_or", None, 10),
        module.call("unwrap_or", 5, 10),
    ]
    return results


def test_optional_handle_niche_layout() -> None:
    opt_handle = ConcreteType("optional", "Optional", (ConcreteType("handle", "Entity"),))
    assert layout(opt_handle, lambda _: ()) == Layout(8, 8)


def test_optional_python_mode(tmp_path: Path) -> None:
    source = tmp_path / "optional_program.py"
    source.write_text(_PROGRAM, encoding="utf-8")
    results = _run_python(source)
    assert results[0] == 511
    assert results[1] == 1023
    assert results[2] == 255
    assert results[3] == "tag:xyz"
    assert results[4] is None
    assert results[5] is not None and results[5].bits == 42
    assert results[6] is None
    assert results[7] == 10
    assert results[8] == 6


@pytest.mark.skipif(toolchain() is None, reason="no C toolchain links Host objects")
def test_optional_aot_parity_header_and_no_leaks(tmp_path: Path) -> None:
    source = tmp_path / "optional_program.py"
    source.write_text(_PROGRAM, encoding="utf-8")
    expected = _run_python(source)

    programs = load_programs(source)
    artifacts = compile_programs(programs)
    # Optional[Handle] uses the handle typedef directly (zero-cost niche, no wrapper struct).
    assert "VernonHostEntity a" in artifacts.header
    assert "VernonHostEntity *out" in artifacts.header
    # Tagged Optionals emit `{ bool has_value; T value; }` structs.
    assert "bool has_value;" in artifacts.header

    library = LinkedHost(programs, tmp_path, ExternRegistry())
    table = library.table
    counting = _CountingAllocator()
    table.allocator[0] = ctypes.addressof(counting.record)

    assert int(library.call("test_handles", 42, 99)) == expected[0]
    assert int(library.call("test_values")) == expected[1]
    assert int(library.call("test_opt_strings")) == expected[2]

    assert counting.allocations > 0
    assert not counting.live


@pytest.mark.parametrize(
    "snippet,match",
    [
        (
            """
            from typing import Optional
            import vernon_dsl as vd
            from vernon_dsl import i32

            @vd.host
            def f(x: Optional[i32]) -> i32:
                return x + 1
            """,
            "",
        ),
        (
            """
            from typing import Optional
            import vernon_dsl as vd
            from vernon_dsl import i32

            @vd.host
            def f(x: Optional[Optional[i32]]) -> i32:
                return 0
            """,
            "nest",
        ),
        (
            """
            from typing import Optional
            import vernon_dsl as vd
            from vernon_dsl import i32

            @vd.host
            class Node:
                v: i32 = 0

            @vd.host
            def f(x: Optional[Node]) -> i32:
                return 0
            """,
            "Optional",
        ),
        (
            """
            from typing import Optional
            import vernon_dsl as vd
            from vernon_dsl import i32

            @vd.host
            def f(x: Optional[list[i32]]) -> i32:
                return 0
            """,
            "Optional",
        ),
        (
            """
            import vernon_dsl as vd
            from vernon_dsl import i32

            @vd.host
            def f() -> i32:
                x = None
                return 0
            """,
            "None",
        ),
        (
            """
            import vernon_dsl as vd
            from vernon_dsl import i32

            @vd.host
            def f(a: i32, b: i32) -> bool:
                return a is b
            """,
            "None",
        ),
        (
            """
            from typing import Optional
            import vernon_dsl as vd

            @vd.struct
            class Bad:
                s: Optional[str]
            """,
            "",
        ),
    ],
)
def test_optional_diagnostics(tmp_path: Path, snippet: str, match: str) -> None:
    source = tmp_path / "bad_opt.py"
    source.write_text(textwrap.dedent(snippet), encoding="utf-8")
    with pytest.raises(CompileError) as exc_info:
        load_programs(source)
    if match:
        assert match.lower() in str(exc_info.value).lower()
