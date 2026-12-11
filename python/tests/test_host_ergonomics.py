"""Host language ergonomics: negative tuple indexing, nested def diagnostic,
default/keyword args, str methods, list.pop(index), enumerate/zip, and list comprehensions."""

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
from vernon_dsl.hostlang.aot import load_programs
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
    from typing import Tuple
    import vernon_dsl as vd
    from vernon_dsl import f32, i32


    @vd.host
    def make_triple(a: i32, b: i32 = 10, c: i32 = 100) -> Tuple[i32, i32, i32]:
        return (a, b, c)


    @vd.host
    def negative_tuple_index(x: i32) -> i32:
        t: Tuple[i32, i32, i32] = make_triple(x, c=300, b=20)
        return t[-1] * 100 + t[-2] * 10 + t[-3]


    @vd.host
    def default_and_kw_calls() -> i32:
        t1 = make_triple(1)
        t2 = make_triple(2, 20)
        t3 = make_triple(c=5, a=3)
        t4 = make_triple(4, c=9)
        return (t1[0] + t1[1] + t1[2]) + (t2[0] + t2[1] + t2[2]) + (t3[0] + t3[1] + t3[2]) + (t4[0] + t4[1] + t4[2])


    @vd.host
    def test_str_methods(flag: i32) -> i32:
        raw: str = "  \\tHello, World!\\n "
        cleaned: str = raw.strip()
        low: str = cleaned.lower()
        up: str = cleaned.upper()
        score: i32 = 0
        if low.startswith("hello"):
            score += 1
        if low.endswith("world!"):
            score += 2
        if up.startswith("HELLO") and up.endswith("WORLD!"):
            score += 4
        if not low.startswith("world"):
            score += 8
        if low.find("world") == 7:
            score += 16
        if low.find("missing") == -1:
            score += 32
        if low.find("") == 0:
            score += 64
        # UTF-8 codepoint index: "αβγ!" -> 'γ' is at codepoint 2, '!' at 3.
        greek: str = "αβγ!"
        if greek.find("γ") == 2 and greek.find("!") == 3:
            score += 128
        replaced: str = low.replace("l", "LL")
        if replaced == "heLLLLo, worLLd!":
            score += 256
        shrunk: str = replaced.replace("LL", "")
        if shrunk == "heo, word!":
            score += 512
        inserted: str = "ab".replace("", "-")
        if inserted == "-a-b-":
            score += 1024
        if flag == 1:
            chained: str = "  FooBar  ".strip().lower().replace("foo", "baz")
            if chained == "bazbar":
                score += 2048
        return score


    @vd.host
    class Item:
        tag: str = "item"
        weight: i32 = 1

        def scaled(self, factor: i32 = 2, bonus: i32 = 0) -> i32:
            return self.weight * factor + bonus


    @vd.host
    class Bag:
        nums: list[i32]
        words: list[str]
        items: list[Item]

        def setup(self) -> None:
            self.nums = [10, 20, 30, 40, 50]
            self.words = ["a", "bb", "ccc", "dddd"]
            self.items = [Item(tag="x", weight=1), Item(tag="y", weight=2), Item(tag="z", weight=3)]

        def test_pop_index(self) -> i32:
            a: i32 = self.nums.pop(0)       # 10 -> [20, 30, 40, 50]
            b: i32 = self.nums.pop(-2)      # 40 -> [20, 30, 50]
            c: i32 = self.nums.pop()        # 50 -> [20, 30]
            w0: str = self.words.pop(1)     # "bb" -> ["a", "ccc", "dddd"]
            w1: str = self.words.pop(-1)    # "dddd" -> ["a", "ccc"]
            it: Item = self.items.pop(0)    # ("x", 1) -> [("y", 2), ("z", 3)]
            total: i32 = a + b + c + len(w0) + len(w1) + it.scaled(bonus=5)
            # Remaining: nums=[20,30], words=["a","ccc"], items=[("y",2),("z",3)]
            total += self.nums[0] + self.nums[1] + len(self.words[0]) + len(self.words[1])
            total += self.items[0].weight + self.items[1].weight
            return total

        def test_pop_oob(self) -> i32:
            return self.nums.pop(99)

        def test_enumerate_and_zip(self) -> i32:
            xs: list[i32] = [3, 5, 7, 11]
            ys: list[i32] = [10, 20, 30]
            acc: i32 = 0
            for i, v in enumerate(xs, 1):
                acc += i * v
            for a, b, k in zip(xs, ys, range(100, 200)):
                acc += a * b + k
            for idx, it in enumerate(self.items):
                acc += (idx + 1) * it.scaled(factor=3)
            for w, it in zip(self.words, self.items):
                acc += len(w) * it.weight
            return acc

        def test_list_comprehensions(self) -> i32:
            # Comprehension over range with filter
            evens: list[i32] = [i * i for i in range(8) if i % 2 == 0]
            # Self-replacing comprehension over list
            evens = [v + 1 for v in evens if v > 0]
            # Comprehension over enumerate
            indexed: list[i32] = [idx * 10 + val for idx, val in enumerate(evens, 1)]
            # Comprehension over zip
            zipped: list[i32] = [a + b for a, b in zip(evens, indexed)]
            # Comprehension building list[str]
            upper_words: list[str] = [w.upper() for w in self.words if len(w) >= 1]
            # Comprehension building list[HostClass] into field
            self.items = [Item(tag=w, weight=len(w) * 10) for w in upper_words]
            # Comprehension over dict.items()
            counts: dict[str, i32] = {"a": 2, "bb": 5, "ccc": 9}
            picked: list[i32] = [v for k, v in counts.items() if len(k) >= 2]
            total: i32 = 0
            for v in zipped:
                total += v
            for it in self.items:
                total += it.weight + len(it.tag)
            for v in picked:
                total += v
            return total
    """
)


def _run_python(source_path: Path) -> list[Any]:
    module = HostModule(source_path, ExternRegistry(), eager=False)
    ns = module.namespace
    out: list[Any] = [
        int(module.call("negative_tuple_index", 7)),
        int(module.call("default_and_kw_calls")),
        int(module.call("test_str_methods", 0)),
        int(module.call("test_str_methods", 1)),
    ]
    bag = ns.Bag()
    bag.setup()
    out.append(int(bag.test_pop_index()))
    try:
        bag.test_pop_oob()
        out.append("no-error")
    except HostExecutionError as error:
        out.append(("status", error.status))
    out.append(int(bag.test_enumerate_and_zip()))
    out.append(int(bag.test_list_comprehensions()))
    return out


def test_host_ergonomics_python_mode(tmp_path: Path) -> None:
    source = tmp_path / "ergonomics.py"
    source.write_text(_PROGRAM, encoding="utf-8")
    results = _run_python(source)
    assert results[0] == 300 * 100 + 20 * 10 + 7
    assert results[2] == 2047
    assert results[3] == 4095
    assert results[5] == ("status", HostStatus.INDEX_OUT_OF_RANGE)


@pytest.mark.skipif(toolchain() is None, reason="no C toolchain links Host objects")
def test_host_ergonomics_aot_parity_and_no_leaks(tmp_path: Path) -> None:
    source = tmp_path / "ergonomics.py"
    source.write_text(_PROGRAM, encoding="utf-8")
    expected = _run_python(source)

    library = LinkedHost(load_programs(source), tmp_path, ExternRegistry())
    table = library.table
    counting = _CountingAllocator()
    table.allocator[0] = ctypes.addressof(counting.record)

    aot: list[Any] = [
        int(library.call("negative_tuple_index", 7)),
        int(library.call("default_and_kw_calls")),
        int(library.call("test_str_methods", 0)),
        int(library.call("test_str_methods", 1)),
    ]
    bag_desc = next(table.types[i].contents for i in range(table.type_count) if table.types[i].contents.name == b"Bag")
    bag_buf = ctypes.create_string_buffer(bag_desc.size)
    bag_addr = ctypes.addressof(bag_buf)
    library.call("Bag__init", bag_addr)
    library.call("Bag_setup", bag_addr)
    aot.append(int(library.call("Bag_test_pop_index", bag_addr)))
    try:
        library.call("Bag_test_pop_oob", bag_addr)
        aot.append("no-error")
    except HostExecutionError as error:
        aot.append(("status", error.status))
    library.errors.clear()
    aot.append(int(library.call("Bag_test_enumerate_and_zip", bag_addr)))
    aot.append(int(library.call("Bag_test_list_comprehensions", bag_addr)))
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(bag_desc.fini)(bag_addr)
    table.allocator[0] = None

    assert aot == expected
    assert counting.allocations > 20
    assert counting.live == {}, f"leaked allocations: {counting.live}"
    assert counting.mismatched == []


def _compile_error(tmp_path: Path, body: str) -> str:
    source = tmp_path / "bad_ergonomics.py"
    source.write_text(
        textwrap.dedent(
            """
            from typing import Tuple
            import vernon_dsl as vd
            from vernon_dsl import f32, i32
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
            def outer(x: i32) -> i32:
                def inner(y: i32) -> i32:
                    return y + 1
                return inner(x)
            """,
            "nested function definitions are not supported",
        ),
        (
            """
            @vd.host
            def bad_tuple(t: Tuple[i32, i32]) -> i32:
                return t[-3]
            """,
            "Tuple index is out of bounds",
        ),
        (
            """
            @vd.host
            def helper(a: i32, b: i32 = 2) -> i32:
                return a + b

            @vd.host
            def caller() -> i32:
                return helper(1, unknown=3)
            """,
            "unexpected keyword argument",
        ),
        (
            """
            @vd.host
            def helper(a: i32, b: i32 = 2) -> i32:
                return a + b

            @vd.host
            def caller() -> i32:
                return helper(1, a=2)
            """,
            "multiple values for argument",
        ),
        (
            """
            @vd.host
            def helper(a: i32, b: i32 = "bad") -> i32:
                return a + b
            """,
            "has type str, expected i32",
        ),
    ],
)
def test_host_ergonomics_diagnostics(tmp_path: Path, body: str, message: str) -> None:
    assert message in _compile_error(tmp_path, body)
