"""Module-level read-only `Final` / `const` static tables in Host programs:
- Lowered to `.rodata` (`private unnamed_addr constant`) in AOT with ZERO heap allocations on lookup/iteration
- Supports scalars, structs, tuples, enums, str, `list[T]`, `dict[K, V]`
- Works across multi-module imports (`from tables import ...` and `import tables`)
- Compile-time immutability checks rejecting mutation or passing as mutable container params."""

from __future__ import annotations

import ctypes
import textwrap
from pathlib import Path

import pytest
from host_aot import LinkedHost, toolchain
from test_host_strs import _CountingAllocator
from vernon_dsl.diagnostics import CompileError
from vernon_dsl.hostlang import ExternRegistry, HostModule
from vernon_dsl.hostlang.aot import compile_programs, load_programs


def _native_available() -> bool:
    try:
        from vernon_dsl import _native

        return hasattr(_native, "_host_runtime_symbols")
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _native_available(), reason="vernon_dsl._native was built without Host AOT")


_DATA_MODULE = textwrap.dedent(
    """
    from enum import IntEnum
    from typing import Final
    import vernon_dsl as vd
    from vernon_dsl import Tuple, f32, i32


    @vd.enum
    class Element(IntEnum):
        NORMAL = 0
        FIRE = 1
        WATER = 2


    @vd.struct
    class MoveData:
        power: i32
        accuracy: i32
        elem: Element


    MAX_HP: Final[i32] = 100
    CRIT_MULT: Final[f32] = 1.5
    ORIGIN: Final[Tuple[i32, i32]] = (3, 4)
    TACKLE: Final[MoveData] = MoveData(power=40, accuracy=100, elem=Element.NORMAL)

    MOVES: Final[list[MoveData]] = [
        MoveData(power=40, accuracy=100, elem=Element.NORMAL),
        MoveData(power=90, accuracy=85, elem=Element.FIRE),
        MoveData(power=110, accuracy=80, elem=Element.WATER),
    ]

    LABELS: Final[list[str]] = ["tackle", "flamethrower", "hydro"]

    COSTS: Final[dict[str, i32]] = {
        "potion": 50,
        "elixir": 200,
        "revive": 500,
    }

    BY_ID: Final[dict[i32, MoveData]] = {
        1: MoveData(power=40, accuracy=100, elem=Element.NORMAL),
        2: MoveData(power=90, accuracy=85, elem=Element.FIRE),
    }

    DESC: Final[dict[str, str]] = {
        "potion": "heals hp",
        "elixir": "heals pp",
    }
    """
)


_MAIN_MODULE = textwrap.dedent(
    """
    import vernon_dsl as vd
    from vernon_dsl import HostError, i32
    from data_tables import BY_ID, COSTS, CRIT_MULT, DESC, Element, LABELS, MAX_HP, MOVES, ORIGIN, TACKLE


    @vd.host
    def test_rodata_queries() -> i32:
        score: i32 = 0
        if MAX_HP == 100 and CRIT_MULT > 1.4 and ORIGIN[0] + ORIGIN[1] == 7:
            score += 1
        if TACKLE.power == 40 and TACKLE.elem == Element.NORMAL:
            score += 2
        if len(MOVES) == 3 and MOVES[1].power == 90 and MOVES[-1].elem == Element.WATER:
            score += 4
        total_power: i32 = 0
        for m in MOVES:
            total_power += m.power
        if total_power == 240:
            score += 8
        weighted: i32 = 0
        for idx, m in enumerate(MOVES):
            weighted += (idx + 1) * m.power
        if weighted == 40 + 180 + 330:
            score += 16
        if len(LABELS) == 3 and LABELS[0] == "tackle" and LABELS[-1] == "hydro":
            score += 32
        if (
            len(COSTS) == 3
            and "elixir" in COSTS
            and "missing" not in COSTS
            and COSTS["potion"] == 50
            and COSTS.get("missing", -1) == -1
            and COSTS.get("revive", -1) == 500
        ):
            score += 64
        if 2 in BY_ID and BY_ID[2].accuracy == 85 and BY_ID.get(99, TACKLE).power == 40:
            score += 128
        if DESC["potion"] == "heals hp" and DESC.get("none", "fallback") == "fallback":
            score += 256
        # Missing key & out-of-range index on Final tables trigger HostStatus caught by try/except.
        caught: i32 = 0
        try:
            _x: i32 = COSTS["nope"]
        except HostError as e:
            if e.status == -5:
                caught += 1
        try:
            _y: i32 = MOVES[99].power
        except HostError as e:
            if e.status == -2:
                caught += 2
        if caught == 3:
            score += 512
        return score


    @vd.host
    def test_rodata_iteration_and_comp() -> i32:
        score: i32 = 0
        powers: list[i32] = [m.power for m in MOVES if m.power >= 90]
        if len(powers) == 2 and powers[0] == 90 and powers[1] == 110:
            score += 1
        cost_sum: i32 = 0
        for v in COSTS.values():
            cost_sum += v
        if cost_sum == 750:
            score += 2
        key_chars: i32 = 0
        for k, v in COSTS.items():
            key_chars += len(k) + v
        if key_chars == (6 + 50) + (6 + 200) + (6 + 500):
            score += 4
        label_chars: i32 = 0
        for lbl in LABELS:
            label_chars += len(lbl)
        if label_chars == 6 + 12 + 5:
            score += 8
        return score
    """
)


def _write_project(tmp_path: Path) -> Path:
    (tmp_path / "data_tables.py").write_text(_DATA_MODULE, encoding="utf-8")
    main = tmp_path / "main_app.py"
    main.write_text(_MAIN_MODULE, encoding="utf-8")
    return main


def test_const_tables_python_mode(tmp_path: Path) -> None:
    main = _write_project(tmp_path)
    module = HostModule(main, ExternRegistry())
    assert int(module.call("test_rodata_queries")) == 1023
    assert int(module.call("test_rodata_iteration_and_comp")) == 15


@pytest.mark.skipif(toolchain() is None, reason="no C toolchain links Host objects")
def test_const_tables_aot_rodata_zero_alloc_and_parity(tmp_path: Path) -> None:
    main = _write_project(tmp_path)
    py_mod = HostModule(main, ExternRegistry())
    expected = [
        int(py_mod.call("test_rodata_queries")),
        int(py_mod.call("test_rodata_iteration_and_comp")),
    ]

    programs = load_programs(main)
    artifacts = compile_programs(programs)
    assert "private unnamed_addr constant" in artifacts.ir

    library = LinkedHost(programs, tmp_path, ExternRegistry())
    table = library.table
    counting = _CountingAllocator()
    table.allocator[0] = ctypes.addressof(counting.record)

    # Pure .rodata queries must allocate ZERO bytes on the heap!
    assert int(library.call("test_rodata_queries")) == expected[0]
    assert counting.allocations == 0

    # Comprehensions / str-loop copies allocate & free cleanly with zero leaks.
    assert int(library.call("test_rodata_iteration_and_comp")) == expected[1]
    assert not counting.live


@pytest.mark.parametrize(
    "snippet",
    [
        """
        from typing import Final
        import vernon_dsl as vd
        from vernon_dsl import i32

        XS: Final[list[i32]] = [1, 2, 3]

        @vd.host
        def f() -> None:
            XS.append(4)
        """,
        """
        from typing import Final
        import vernon_dsl as vd
        from vernon_dsl import i32

        XS: Final[list[i32]] = [1, 2, 3]

        @vd.host
        def f() -> None:
            XS[0] = 9
        """,
        """
        from typing import Final
        import vernon_dsl as vd
        from vernon_dsl import i32

        XS: Final[list[i32]] = [1, 2, 3]

        @vd.host
        def mutate(a: list[i32]) -> None:
            a.append(1)

        @vd.host
        def f() -> None:
            mutate(XS)
        """,
        """
        from typing import Final
        import vernon_dsl as vd
        from vernon_dsl import i32

        D: Final[dict[str, i32]] = {"a": 1}

        @vd.host
        def f() -> None:
            D["b"] = 2
        """,
    ],
)
def test_const_tables_immutability_diagnostics(tmp_path: Path, snippet: str) -> None:
    source = tmp_path / "bad_const.py"
    source.write_text(textwrap.dedent(snippet), encoding="utf-8")
    with pytest.raises(CompileError):
        load_programs(source)
