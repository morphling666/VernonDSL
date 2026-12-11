"""Host `match` statements over enums and integers: Python mode and AOT parity + diagnostics."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
from host_aot import LinkedHost, toolchain
from vernon_dsl.diagnostics import CompileError
from vernon_dsl.hostlang import ExternRegistry, HostModule, load_host_module


def _native_available() -> bool:
    try:
        from vernon_dsl import _native

        return hasattr(_native, "_host_runtime_symbols")
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _native_available(), reason="vernon_dsl._native was built without Host AOT")


_MATCH_PROGRAM = """
from enum import IntEnum

import vernon_dsl as vd
from vernon_dsl import i32, i64, u32, u64


@vd.enum
class Elem(IntEnum):
    fire = 0
    water = 1
    grass = 2
    electric = 3


@vd.host(effects="pure")
def elem_name(e: Elem) -> str:
    match e:
        case Elem.fire:
            return "Fire"
        case Elem.water:
            return "Water"
        case Elem.grass | Elem.electric:
            return "Nature"
        case _:
            return "Unknown"


@vd.host(effects="pure")
def classify_i32(x: i32) -> i32:
    out = 0
    match x:
        case -1:
            out = 100
        case 0 | 1 | 2:
            out = x + 10
        case 42:
            return 999
        case _:
            out = -x
    return out


@vd.host(effects="pure")
def non_exhaustive(x: i32) -> i32:
    result = 7
    match x:
        case 1:
            result = 11
        case 2:
            result = 22
    return result


@vd.host(effects="pure")
def match_u64(x: u64) -> i32:
    match x:
        case 0:
            return 0
        case 10000000000:
            return 1
        case _:
            return 2


@vd.host(effects="pure")
def match_in_loop(n: i32) -> i32:
    total = 0
    for i in range(n):
        match i:
            case 2:
                continue
            case 5:
                break
            case _:
                total += i
    return total
"""


def test_match_in_python_mode_and_aot(tmp_path: Path) -> None:
    from vernon_dsl.hostlang.aot import load_programs

    source = tmp_path / "match_prog.py"
    source.write_text(_MATCH_PROGRAM, encoding="utf-8")

    module = HostModule(source, ExternRegistry(), eager=False)
    Elem = module.namespace.Elem

    py_elems = [module.call("elem_name", v) for v in (Elem.fire, Elem.water, Elem.grass, Elem.electric, 99)]
    py_i32 = [int(module.call("classify_i32", x)) for x in (-1, 0, 1, 2, 42, 7)]
    py_non_ex = [int(module.call("non_exhaustive", x)) for x in (0, 1, 2, 3)]
    py_u64 = [int(module.call("match_u64", x)) for x in (0, 10_000_000_000, 5)]
    py_loop = int(module.call("match_in_loop", 10))

    assert py_elems == ["Fire", "Water", "Nature", "Nature", "Unknown"]
    assert py_i32 == [100, 10, 11, 12, 999, -7]
    assert py_non_ex == [7, 11, 22, 7]
    assert py_u64 == [0, 1, 2]
    assert py_loop == 0 + 1 + 3 + 4

    if toolchain() is None:
        return
    library = LinkedHost(load_programs(source), tmp_path / "aot", ExternRegistry())
    assert [library.call("elem_name", int(v)) for v in (0, 1, 2, 3, 99)] == py_elems
    assert [int(library.call("classify_i32", x)) for x in (-1, 0, 1, 2, 42, 7)] == py_i32
    assert [int(library.call("non_exhaustive", x)) for x in (0, 1, 2, 3)] == py_non_ex
    assert [int(library.call("match_u64", x)) for x in (0, 10_000_000_000, 5)] == py_u64
    assert int(library.call("match_in_loop", 10)) == py_loop
    assert library.errors == []


def _compile_error(tmp_path: Path, body: str) -> str:
    source = tmp_path / "bad_match.py"
    source.write_text(
        "from enum import IntEnum\n"
        "import vernon_dsl as vd\n"
        "from vernon_dsl import f32, i32, u32\n\n"
        "@vd.enum\n"
        "class A(IntEnum):\n"
        "    x = 0\n"
        "    y = 1\n\n"
        "@vd.enum\n"
        "class B(IntEnum):\n"
        "    z = 0\n\n" + textwrap.dedent(body),
        encoding="utf-8",
    )
    with pytest.raises(CompileError) as raised:
        load_host_module(source)
    return str(raised.value)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("@vd.host\ndef f(v: f32) -> i32:\n    match v:\n        case _:\n            return 0\n", "match subject"),
        (
            "@vd.host\ndef f(flag: bool) -> i32:\n    match flag:\n        case True:\n            return 1\n"
            "        case False:\n            return 0\n",
            "match on bool is not supported",
        ),
        (
            "@vd.host\ndef f(v: i32) -> i32:\n    match v:\n        case 1:\n            return 1\n"
            "        case 1:\n            return 2\n        case _:\n            return 0\n",
            "duplicate",
        ),
        (
            "@vd.host\ndef f(v: A) -> i32:\n    match v:\n        case B.z:\n            return 1\n"
            "        case _:\n            return 0\n",
            "expected 'A'",
        ),
        (
            "@vd.host\ndef f(v: i32) -> i32:\n    match v:\n        case _:\n            return 0\n"
            "        case 1:\n            return 1\n",
            "last case",
        ),
        (
            "@vd.host\ndef f(v: i32) -> i32:\n    match v:\n        case 1 if v > 0:\n            return 1\n"
            "        case _:\n            return 0\n",
            "guards",
        ),
        (
            "@vd.host\ndef f(v: i32) -> i32:\n    match v:\n        case other:\n            return other\n",
            "capture",
        ),
        (
            "@vd.host\ndef f(v: u32) -> i32:\n    match v:\n        case -1:\n            return 1\n"
            "        case _:\n            return 0\n",
            "does not fit u32",
        ),
        (
            "@vd.host\ndef f(v: A) -> i32:\n    match v:\n        case A.x:\n            return 1\n"
            "        case A.y:\n            return 2\n",
            "without returning",
        ),
    ],
)
def test_match_diagnostics(tmp_path: Path, body: str, message: str) -> None:
    assert message in _compile_error(tmp_path, body)
