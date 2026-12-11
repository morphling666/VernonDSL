"""Structured Host errors: `try / except HostError [as e]:` and `raise HostError([status])`
layered on the C `int32_t` status ABI (`VH_STATUS_*`) with guaranteed cleanup and full Python + AOT parity."""

from __future__ import annotations

import ctypes
import textwrap
from pathlib import Path
from typing import Any

import pytest
from host_aot import LinkedHost, toolchain
from test_host_strs import _CountingAllocator
from vernon_dsl.diagnostics import CompileError
from vernon_dsl.hostlang import ExternRegistry, HostError, HostExecutionError, HostModule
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
    import vernon_dsl as vd
    from vernon_dsl import HostError, i32


    @vd.host
    def always_fails(code: i32) -> i32:
        # Allocate owned containers before failing to verify zero-leak cleanup on error paths.
        temp: list[str] = ["alpha", "beta", "gamma"]
        joined: str = temp[0] + ":" + temp[1]
        if len(joined) > 0:
            raise HostError(code)
        return 0


    @vd.host
    def maybe_divide(a: i32, b: i32) -> i32:
        try:
            return a // b
        except HostError as e:
            return e.status


    @vd.host
    def safe_lookup(key: str) -> i32:
        table: dict[str, i32] = {"hp": 100, "mp": 50}
        try:
            return table[key]
        except HostError as e:
            return e.status


    @vd.host
    def safe_index(idx: i32) -> i32:
        xs: list[i32] = [10, 20, 30]
        try:
            return xs[idx]
        except HostError as e:
            return e.status


    @vd.host
    def safe_split(s: str, sep: str) -> i32:
        try:
            parts: list[str] = s.split(sep)
            return len(parts)
        except HostError as e:
            return e.status


    @vd.host
    def nested_try(outer_code: i32, inner_code: i32, rethrow: bool) -> i32:
        result: i32 = 0
        try:
            try:
                result = always_fails(inner_code)
            except HostError as inner:
                if rethrow:
                    raise HostError(outer_code)
                result = inner.status * 10
        except HostError as outer:
            result = outer.status * 100
        return result


    @vd.host
    def catch_bare_default() -> i32:
        try:
            raise HostError()
        except HostError as e:
            return e.status


    @vd.host
    def catch_without_binding(flag: bool) -> i32:
        out: i32 = 1
        try:
            if flag:
                raise HostError(-99)
            out = 7
        except HostError:
            out = -1
        return out


    @vd.host
    def uncaught_error() -> i32:
        return always_fails(-77)


    @vd.host
    def run_all() -> i32:
        score: i32 = 0
        if maybe_divide(10, 2) == 5 and maybe_divide(10, 0) == -1:
            score += 1
        if safe_lookup("hp") == 100 and safe_lookup("missing") == -5:
            score += 2
        if safe_index(1) == 20 and safe_index(99) == -2:
            score += 4
        if safe_split("a,b,c", ",") == 3 and safe_split("a,b", "") == -8:
            score += 8
        if nested_try(-3, -7, False) == -70 and nested_try(-3, -7, True) == -300:
            score += 16
        if catch_bare_default() == -8:
            score += 32
        if catch_without_binding(False) == 7 and catch_without_binding(True) == -1:
            score += 64
        return score
    """
)


def _run_python(source: Path) -> list[Any]:
    module = HostModule(source, ExternRegistry())
    out: list[Any] = [int(module.call("run_all"))]
    try:
        module.call("uncaught_error")
        out.append("no-error")
    except HostError as exc:
        out.append(("status", exc.status))
    return out


def test_host_errors_python_mode(tmp_path: Path) -> None:
    source = tmp_path / "errors_v1.py"
    source.write_text(_PROGRAM, encoding="utf-8")
    results = _run_python(source)
    assert results == [127, ("status", -77)]


@pytest.mark.skipif(toolchain() is None, reason="no C toolchain links Host objects")
def test_host_errors_aot_parity_and_zero_leaks(tmp_path: Path) -> None:
    source = tmp_path / "errors_v1.py"
    source.write_text(_PROGRAM, encoding="utf-8")
    expected = _run_python(source)

    programs = load_programs(source)
    library = LinkedHost(programs, tmp_path, ExternRegistry())
    table = library.table
    counting = _CountingAllocator()
    table.allocator[0] = ctypes.addressof(counting.record)

    aot: list[Any] = [int(library.call("run_all"))]
    try:
        library.call("uncaught_error")
        aot.append("no-error")
    except HostExecutionError as exc:
        aot.append(("status", exc.status))
    library.errors.clear()

    assert aot == expected
    assert counting.allocations > 0
    assert not counting.live


@pytest.mark.parametrize(
    "snippet",
    [
        """
        import vernon_dsl as vd
        from vernon_dsl import i32

        @vd.host
        def f() -> i32:
            try:
                return 1
            except ValueError:
                return 0
        """,
        """
        import vernon_dsl as vd
        from vernon_dsl import HostError, i32

        @vd.host
        def f() -> i32:
            try:
                return 1
            except HostError:
                return 0
            finally:
                x: i32 = 1
        """,
        """
        import vernon_dsl as vd
        from vernon_dsl import i32

        @vd.host
        def f() -> i32:
            raise ValueError()
        """,
        """
        import vernon_dsl as vd
        from vernon_dsl import HostError, i32

        @vd.host
        def f() -> i32:
            try:
                raise HostError(-1)
            except HostError as e:
                return e.code
        """,
    ],
)
def test_host_errors_diagnostics(tmp_path: Path, snippet: str) -> None:
    source = tmp_path / "bad_err.py"
    source.write_text(textwrap.dedent(snippet), encoding="utf-8")
    with pytest.raises(CompileError):
        load_programs(source)
