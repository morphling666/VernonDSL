"""Host container parameters and returns: borrowed list/dict parameters, owned list/dict returns,
str.split(), and list slicing with full Python + AOT parity and zero memory leaks."""

from __future__ import annotations

import ctypes
import textwrap
from pathlib import Path
from typing import Any

import pytest
from host_aot import LinkedHost, toolchain
from test_host_strs import _CountingAllocator
from vernon_dsl.diagnostics import CompileError
from vernon_dsl.hostlang import ExternRegistry, HostExecutionError, HostModule, load_host_module
from vernon_dsl.hostlang.aot import compile_programs, load_programs
from vernon_dsl.hostlang.model import HostStatus


def _native_available() -> bool:
    try:
        from vernon_dsl import _native

        return hasattr(_native, "_host_runtime_symbols")
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _native_available(), reason="vernon_dsl._native was built without Host AOT")


_PROGRAM = textwrap.dedent(
    """
    import copy
    import vernon_dsl as vd
    from vernon_dsl import i32


    @vd.host
    class Unit:
        name: str = ""
        hp: i32 = 10


    @vd.host
    def sum_list(xs: list[i32]) -> i32:
        total: i32 = 0
        for v in xs:
            total += v
        return total


    @vd.host
    def append_twice(xs: list[i32], v: i32) -> None:
        xs.append(v)
        xs.append(v * 2)


    @vd.host
    def make_squares(n: i32) -> list[i32]:
        out: list[i32] = []
        for i in range(n):
            out.append(i * i)
        return out


    @vd.host
    def filter_positive(xs: list[i32]) -> list[i32]:
        return [v for v in xs if v > 0]


    @vd.host
    def count_words(words: list[str]) -> dict[str, i32]:
        counts: dict[str, i32] = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        return counts


    @vd.host
    def bump_key(table: dict[str, i32], key: str, delta: i32) -> i32:
        table[key] = table.get(key, 0) + delta
        return table[key]


    @vd.host
    def test_container_params_and_returns() -> i32:
        xs: list[i32] = make_squares(5)  # [0, 1, 4, 9, 16]
        append_twice(xs, 10)             # [0, 1, 4, 9, 16, 10, 20]
        pos: list[i32] = filter_positive(xs)
        direct: i32 = sum_list([1, 2, 3, 4])
        comp_sum: i32 = sum_list([v + 1 for v in pos])
        words: list[str] = ["red", "blue", "red", "green", "blue", "red"]
        counts: dict[str, i32] = count_words(words)
        after: i32 = bump_key(counts, "red", 5)
        del counts["green"]
        return sum_list(pos) + direct + comp_sum + after * 100 + len(counts)


    @vd.host
    def test_str_split() -> i32:
        parts: list[str] = "alpha,beta,,gamma,".split(",")
        score: i32 = len(parts) * 1000  # 5 -> 5000
        if parts[0] == "alpha" and parts[1] == "beta" and parts[2] == "" and parts[3] == "gamma" and parts[4] == "":
            score += 1
        empty_sep_split: list[str] = "".split(",")
        if len(empty_sep_split) == 1 and empty_sep_split[0] == "":
            score += 2
        ws: list[str] = "  one\\ttwo\\n  three  ".split()
        if len(ws) == 3 and ws[0] == "one" and ws[1] == "two" and ws[2] == "three":
            score += 4
        blank: list[str] = "   \\t\\n ".split()
        if len(blank) == 0:
            score += 8
        # Direct iteration, indexing, and passing into @host function
        char_total: i32 = 0
        for tok in "a:bb:ccc".split(":"):
            char_total += len(tok)
        if char_total == 6 and "x|yy|zzz".split("|")[-1] == "zzz":
            score += 16
        counts: dict[str, i32] = count_words("a b a c a b".split())
        score += counts["a"] * 100 + counts["b"] * 10 + counts["c"]
        return score


    @vd.host
    def test_str_split_empty_sep() -> i32:
        return len("abc".split(""))


    @vd.host
    def test_list_slicing() -> i32:
        xs: list[i32] = [10, 20, 30, 40, 50, 60]
        mid: list[i32] = xs[1:4]            # [20, 30, 40] -> sum 90
        tail: list[i32] = xs[-2:]           # [50, 60] -> sum 110
        evens: list[i32] = xs[::2]          # [10, 30, 50] -> sum 90
        rev: list[i32] = xs[::-1]           # [60, 50, 40, 30, 20, 10]
        rev_sub: list[i32] = xs[4:1:-1]     # [50, 40, 30] -> sum 120
        clamped: list[i32] = xs[-100:100]   # full copy -> len 6
        empty: list[i32] = xs[4:2]          # [] -> len 0
        # Self-slice replacement
        xs = xs[1:-1]                       # [20, 30, 40, 50] -> sum 140
        # String list slicing
        words: list[str] = ["aa", "bbb", "cccc", "dd"]
        sub_words: list[str] = words[1:3]
        wlen: i32 = 0
        for w in sub_words:
            wlen += len(w)
        # Direct iteration and call argument over slice
        iter_sum: i32 = 0
        for v in rev[0:3]:
            iter_sum += v
        arg_sum: i32 = sum_list(xs[1:3])    # [30, 40] -> 70
        return (
            sum_list(mid)
            + sum_list(tail)
            + sum_list(evens)
            + sum_list(rev_sub)
            + len(clamped)
            + len(empty)
            + sum_list(xs)
            + wlen
            + iter_sum
            + arg_sum
        )


    @vd.host
    def test_slice_zero_step() -> i32:
        xs: list[i32] = [1, 2, 3]
        return len(xs[::0])


    @vd.host
    def heal_all(units: list[Unit], amount: i32) -> i32:
        total: i32 = 0
        for u in units:
            u.hp += amount
            total += u.hp
        return total


    @vd.host
    def spawn_squad(n: i32) -> list[Unit]:
        return [Unit(name=f"u{i}", hp=(i + 1) * 10) for i in range(n)]


    @vd.host
    class Squad:
        members: list[Unit]

        def setup(self) -> None:
            self.members = spawn_squad(3)

        def boost(self, bonus: i32) -> i32:
            return heal_all(self.members, bonus)

        def snapshot(self) -> list[Unit]:
            return copy.deepcopy(self.members)

        def test_squad(self) -> i32:
            s1: i32 = self.boost(5)
            snap: list[Unit] = self.snapshot()
            s2: i32 = heal_all(snap, 100)
            # snap mutation must NOT affect self.members
            s3: i32 = heal_all(self.members, 0)
            return s1 + s2 + s3
    """
)


def _run_python(source_path: Path) -> list[Any]:
    module = HostModule(source_path, ExternRegistry(), eager=False)
    ns = module.namespace
    out: list[Any] = [
        int(module.call("test_container_params_and_returns")),
        int(module.call("test_str_split")),
    ]
    try:
        module.call("test_str_split_empty_sep")
        out.append("no-error")
    except ValueError:
        out.append(("status", HostStatus.INVALID_VALUE))
    out.append(int(module.call("test_list_slicing")))
    try:
        module.call("test_slice_zero_step")
        out.append("no-error")
    except ValueError:
        out.append(("status", HostStatus.INVALID_RANGE_STEP))
    squad = ns.Squad()
    squad.setup()
    out.append(int(squad.test_squad()))
    # Also verify Python caller passing & receiving lists/dicts directly
    py_list = [1, 2, 3]
    module.call("append_twice", py_list, 5)
    assert py_list == [1, 2, 3, 5, 10]
    assert list(module.call("make_squares", 4)) == [0, 1, 4, 9]
    assert dict(module.call("count_words", ["x", "y", "x"])) == {"x": 2, "y": 1}
    return out


def test_container_params_python_mode(tmp_path: Path) -> None:
    source = tmp_path / "containers_v1.py"
    source.write_text(_PROGRAM, encoding="utf-8")
    results = _run_python(source)
    assert results[1] == 5000 + 1 + 2 + 4 + 8 + 16 + 321
    assert results[2] == ("status", HostStatus.INVALID_VALUE)
    assert results[4] == ("status", HostStatus.INVALID_RANGE_STEP)


@pytest.mark.skipif(toolchain() is None, reason="no C toolchain links Host objects")
def test_container_params_aot_parity_header_and_no_leaks(tmp_path: Path) -> None:
    source = tmp_path / "containers_v1.py"
    source.write_text(_PROGRAM, encoding="utf-8")
    expected = _run_python(source)

    programs = load_programs(source)
    artifacts = compile_programs(programs)
    assert "VH_LIST(int32_t) *xs" in artifacts.header
    assert "VH_LIST(int32_t) *out" in artifacts.header
    assert "VH_DICT(VH_STR, int32_t) *table" in artifacts.header
    assert "VH_DICT(VH_STR, int32_t) *out" in artifacts.header

    library = LinkedHost(programs, tmp_path, ExternRegistry())
    table = library.table
    counting = _CountingAllocator()
    table.allocator[0] = ctypes.addressof(counting.record)

    aot: list[Any] = [
        int(library.call("test_container_params_and_returns")),
        int(library.call("test_str_split")),
    ]
    try:
        library.call("test_str_split_empty_sep")
        aot.append("no-error")
    except HostExecutionError as error:
        aot.append(("status", error.status))
    library.errors.clear()
    aot.append(int(library.call("test_list_slicing")))
    try:
        library.call("test_slice_zero_step")
        aot.append("no-error")
    except HostExecutionError as error:
        aot.append(("status", error.status))
    library.errors.clear()

    squad_desc = next(
        table.types[i].contents for i in range(table.type_count) if table.types[i].contents.name == b"Squad"
    )
    squad_buf = ctypes.create_string_buffer(squad_desc.size)
    squad_addr = ctypes.addressof(squad_buf)
    library.call("Squad__init", squad_addr)
    library.call("Squad_setup", squad_addr)
    aot.append(int(library.call("Squad_test_squad", squad_addr)))
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(squad_desc.fini)(squad_addr)
    table.allocator[0] = None

    assert aot == expected
    assert counting.allocations > 30
    assert counting.live == {}, f"leaked allocations: {counting.live}"
    assert counting.mismatched == []


def _compile_error(tmp_path: Path, body: str) -> str:
    source = tmp_path / "bad_containers_v1.py"
    source.write_text(
        textwrap.dedent(
            """
            import vernon_dsl as vd
            from vernon_dsl import i32
            """
        )
        + textwrap.dedent(body),
        encoding="utf-8",
    )
    with pytest.raises(CompileError) as error:
        load_host_module(source)
    return str(error.value)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            """
            @vd.host
            def rebind(xs: list[i32]) -> None:
                xs = [1, 2]
            """,
            "is a container parameter, borrowed from the caller",
        ),
        (
            """
            @vd.host
            def leak(xs: list[i32]) -> list[i32]:
                return xs
            """,
            "cannot return borrowed list 'xs' directly",
        ),
        (
            """
            @vd.host
            class Box:
                xs: list[i32]

                def leak(self) -> list[i32]:
                    return self.xs
            """,
            "cannot return borrowed list 'self.xs' directly",
        ),
        (
            """
            @vd.host
            class Item:
                v: i32 = 0

            @vd.host
            def bad_slice(items: list[Item]) -> list[Item]:
                return items[0:1]
            """,
            "slicing list[Item] would copy Host class instances",
        ),
        (
            """
            @vd.host
            class Item:
                v: i32 = 0

            @vd.host
            def add_one(items: list[Item]) -> None:
                items.append(Item(v=1))

            @vd.host
            def mutate_during_iter(items: list[Item]) -> i32:
                total: i32 = 0
                for it in items:
                    add_one(items)
                    total += it.v
                return total
            """,
            "may replace, grow or shrink",
        ),
    ],
)
def test_container_params_diagnostics(tmp_path: Path, body: str, message: str) -> None:
    assert message in _compile_error(tmp_path, body)
