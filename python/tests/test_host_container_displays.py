"""Host non-empty list/dict displays and `list[str]` / `dict[K, str]`: Python mode, AOT, allocator, JSON & diagnostics."""

from __future__ import annotations

import ctypes
import textwrap
from pathlib import Path
from typing import Any

import pytest
from host_aot import LinkedHost, toolchain
from vernon_dsl.diagnostics import CompileError
from vernon_dsl.hostlang import ExternRegistry, HostModule, load_host_module
from vernon_dsl.hostlang.value_json import from_json, to_json


def _native_available() -> bool:
    try:
        from vernon_dsl import _native

        return hasattr(_native, "_host_runtime_symbols")
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _native_available(), reason="vernon_dsl._native was built without Host AOT")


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
        self._callbacks = (self._ALLOCATE(self._alloc), self._RELEASE(self._free))
        self.struct = self.Record(
            ctypes.sizeof(self.Record),
            None,
            ctypes.cast(self._callbacks[0], ctypes.c_void_p),
            ctypes.cast(self._callbacks[1], ctypes.c_void_p),
        )

    def _alloc(self, _ctx: int | None, size: int, alignment: int) -> int:
        buf = ctypes.create_string_buffer(size + alignment)
        addr = ctypes.addressof(buf)
        addr += -addr % alignment
        self.live[addr] = (buf, size)
        self.allocations += 1
        return addr

    def _free(self, _ctx: int | None, ptr: int | None, _size: int, _align: int) -> None:
        if ptr:
            self.live.pop(ptr, None)


_DISPLAY_AND_STR_CONTAINERS = """
import vernon_dsl as vd
from vernon_dsl import i32, f64


@vd.host
class Item:
    tag: str
    weight: i32


@vd.host
class LogBook:
    lines: list[str]
    labels: dict[i32, str]
    names: dict[str, str]
    nums: list[i32]
    items: list[Item]

    def init_displays(self) -> None:
        self.nums = [10, 20, 30]
        self.nums = [self.nums[2], self.nums[0], self.nums[1]]
        self.lines = ["alpha", "beta"]
        self.lines.append(self.lines[0])
        self.lines[1] = "BETA"
        self.lines[2] += "!"
        self.labels = {1: "one", 2: "two", 1: "ONE"}
        self.names = {"a": "apple", "b": "banana"}
        self.names["c"] = self.names["a"] + "+" + self.names["b"]
        self.items = [Item(tag="first", weight=1), Item(tag="second", weight=2)]

    def mutate_and_summarize(self) -> str:
        popped = self.lines.pop()
        got_hit = self.labels.get(1, "missing")
        got_miss = self.labels.get(99, "missing")
        pop_hit = self.labels.pop(2, "none")
        pop_miss = self.labels.pop(42, "fallback")
        del self.names["b"]
        out = f"{popped}|{got_hit}|{got_miss}|{pop_hit}|{pop_miss}|"
        for s in self.lines:
            out += s + ","
        out += "|"
        for k, v in self.names.items():
            out += f"{k}={v};"
        out += "|"
        total: i32 = 0
        for n in self.nums:
            total += n
        for it in self.items:
            out += f"{it.tag}:{it.weight};"
        return f"{out}|{total}"


@vd.host(effects="pure")
def local_displays_and_str_containers(n: i32) -> str:
    xs: list[i32] = [1, 2, 3]
    for i in range(n):
        xs = [xs[1], xs[2], xs[0] + i]
    words: list[str] = ["hello", "world"]
    words.append(words[0] + "!")
    table: dict[i32, str] = {0: "zero", 1: "one", 0: "ZERO"}
    table[2] = table[0] + "/" + words.pop()
    copied: list[str] = words.copy()
    copied[0] += "?"
    dict_copy: dict[i32, str] = table.copy()
    dict_copy.pop(1)
    acc = f"{xs[0]},{xs[1]},{xs[2]}|"
    for w in copied:
        acc += w + " "
    acc += "|"
    for v in dict_copy.values():
        acc += v + ","
    return acc
"""


def _type(table: object, name: str) -> object:
    raw = name.encode("utf-8")
    return next(table.types[i].contents for i in range(table.type_count) if table.types[i].contents.name == raw)  # type: ignore[attr-defined]


def test_displays_and_str_containers_python_aot_and_json(tmp_path: Path) -> None:
    from vernon_dsl.hostlang.aot import load_programs

    source = tmp_path / "display_prog.py"
    source.write_text(_DISPLAY_AND_STR_CONTAINERS, encoding="utf-8")

    module = HostModule(source, ExternRegistry(), eager=False)
    py_local = module.call("local_displays_and_str_containers", 3)
    book = module.namespace.LogBook()
    book.init_displays()
    py_book = book.mutate_and_summarize()

    assert py_local == "1,3,5|hello? world |ZERO,ZERO/hello!,"
    assert py_book == "alpha!|ONE|missing|two|fallback|alpha,BETA,|a=apple;c=apple+banana;|first:1;second:2;|60"

    # JSON round-trip on LogBook with list[str] and dict[K, str] fields in Python mode
    desc = _type(module.table, "LogBook")
    addr = ctypes.addressof(book._vh_state)
    snap = to_json(desc, addr)
    assert snap["lines"] == ["alpha", "BETA"]
    assert snap["labels"] == {"1": "ONE"}
    assert snap["names"] == {"a": "apple", "c": "apple+banana"}
    from_json(
        desc,
        {"lines": ["x", "y", "z"], "labels": {"7": "seven"}, "names": {"k": "val"}},
        addr,
        allocator=module.runtime.allocator.value,
    )
    assert list(book.lines) == ["x", "y", "z"]
    assert dict(book.labels.items()) == {7: "seven"}
    assert dict(book.names.items()) == {"k": "val"}

    if toolchain() is None:
        return
    allocator = _CountingAllocator()
    library = LinkedHost(load_programs(source), tmp_path / "aot", ExternRegistry())
    library.table.allocator[0] = ctypes.addressof(allocator.struct)

    assert library.call("local_displays_and_str_containers", 3) == py_local
    assert allocator.allocations > 0
    assert allocator.live == {}, f"leaked {len(allocator.live)} allocations in local_displays_and_str_containers"

    # Exercise LogBook class methods through the AOT reflection table + allocator
    cls_desc = _type(library.table, "LogBook")
    init_fn = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)(cls_desc.init)
    fini_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(cls_desc.fini)
    buf = ctypes.create_string_buffer(cls_desc.size)
    buf_addr = ctypes.addressof(buf)
    assert init_fn(buf_addr) == 0

    methods = {cls_desc.methods[i].name.decode("utf-8"): cls_desc.methods[i] for i in range(cls_desc.method_count)}
    init_displays = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)(methods["init_displays"].address)
    assert init_displays(buf_addr) == 0

    from vernon_dsl.hostlang.native import VhListRecord, release_record

    out_str = VhListRecord()
    mutate = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)(methods["mutate_and_summarize"].address)
    assert mutate(buf_addr, ctypes.addressof(out_str)) == 0
    aot_book = ctypes.string_at(out_str.data, out_str.size).decode("utf-8") if out_str.size else ""
    release_record(ctypes.addressof(out_str), 1, 1, library.table.allocator[0])
    assert aot_book == py_book

    # JSON round-trip against the AOT instance + counting allocator
    from_json(
        cls_desc,
        {"lines": ["p", "q"], "labels": {"9": "nine"}, "names": {"m": "n"}},
        buf_addr,
        allocator=library.table.allocator[0],
    )
    assert to_json(cls_desc, buf_addr)["lines"] == ["p", "q"]

    fini_fn(buf_addr)
    library.table.allocator[0] = None
    assert allocator.live == {}, f"leaked {len(allocator.live)} allocations after LogBook fini"
    assert library.errors == []


def _compile_error(tmp_path: Path, body: str) -> str:
    source = tmp_path / "bad_display.py"
    source.write_text(
        "import vernon_dsl as vd\nfrom vernon_dsl import i32, f32\n\n" + textwrap.dedent(body),
        encoding="utf-8",
    )
    with pytest.raises(CompileError) as raised:
        load_host_module(source)
    return str(raised.value)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "@vd.host\ndef f() -> i32:\n    xs: list[i32] = [1, 2.5]\n    return 0\n",
            "expected i32",
        ),
        (
            "@vd.host\ndef f() -> i32:\n    d: dict[i32, str] = {1: 2}\n    return 0\n",
            "expected str",
        ),
        (
            "@vd.host\ndef f() -> i32:\n    a: dict[i32, i32] = {1: 2}\n    b: dict[i32, i32] = {**a}\n    return 0\n",
            "unpacking",
        ),
        (
            "@vd.host\nclass Item:\n    v: i32\n\n"
            "@vd.host\ndef f() -> i32:\n    a = Item(v=1)\n    xs: list[Item] = [a, a]\n    return 0\n",
            "was moved",
        ),
    ],
)
def test_display_diagnostics(tmp_path: Path, body: str, message: str) -> None:
    assert message in _compile_error(tmp_path, body)
