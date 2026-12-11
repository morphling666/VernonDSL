"""Fast `hostlang check` CLI + lints, element-wise container migration, and live hot reload tests."""

from __future__ import annotations

import ctypes
import gc
import subprocess
import sys
import time
from pathlib import Path

from test_host_strs import _CountingAllocator
from vernon_dsl.hostlang import ExternRegistry, HostModule, check_host
from vernon_dsl.hostlang.__main__ import check_main
from vernon_dsl.hostlang.__main__ import main as hostlang_main


def test_host_check_fast_clean_and_lints(tmp_path: Path, capsys) -> None:
    clean = tmp_path / "clean_mod.py"
    clean.write_text(
        """
import vernon_dsl as vd
from vernon_dsl import i32


@vd.struct
class Vec2:
    x: i32
    y: i32


@vd.host
def step(p: Vec2) -> Vec2:
    return vd.replace(p, x=p.x + 1)
""",
        encoding="utf-8",
    )
    report = check_host(clean)
    assert not report.warnings
    assert report.elapsed_ms < 500.0

    assert hostlang_main(["check", str(clean)]) == 0
    out = capsys.readouterr().out
    assert "ok: 1 module(s)" in out
    assert check_main([str(clean), "--quiet"]) == 0

    linted = tmp_path / "lint_mod.py"
    linted.write_text(
        """
import vernon_dsl as vd
from vernon_dsl import i32


@vd.struct
class Vec2:
    x: i32
    y: i32


@vd.host
def buggy(p: Vec2, s: str) -> i32:
    vd.replace(p, x=99)
    s.strip()
    return p.x
    return 0
""",
        encoding="utf-8",
    )
    lint_report = check_host(linted)
    codes = [w.code for w in lint_report.warnings]
    assert "unused-replace" in codes
    assert "unused-pure-expr" in codes
    assert "unreachable-code" in codes

    assert hostlang_main(["check", str(linted)]) == 0
    err = capsys.readouterr().err
    assert "unused-replace" in err
    assert hostlang_main(["check", str(linted), "--deny-warnings"]) == 1

    broken = tmp_path / "broken_mod.py"
    broken.write_text(
        """
import vernon_dsl as vd
from vernon_dsl import i32


@vd.host
def bad() -> i32:
    return "not an int"
""",
        encoding="utf-8",
    )
    assert hostlang_main(["check", str(broken)]) == 1
    assert "unsafe implicit conversion from str to i32" in capsys.readouterr().err


def test_host_check_cli_subprocess(tmp_path: Path) -> None:
    clean = tmp_path / "cli_ok.py"
    clean.write_text(
        """
import vernon_dsl as vd
from vernon_dsl import i32


@vd.host
def answer() -> i32:
    return 42
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "vernon_dsl.hostlang", "check", str(clean)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ok: 1 module(s)" in proc.stdout


def test_element_wise_container_migration_and_hot_reload_zero_leaks(tmp_path: Path) -> None:
    source = tmp_path / "world_game.py"
    v1 = """
from typing import Optional
import vernon_dsl as vd
from vernon_dsl import i32


@vd.host
class Enemy:
    name: str = "slime"
    hp: i32 = 10
    obsolete: str = "old_tag"
    loot: list[i32] = []

    def damage(self, amount: i32) -> i32:
        self.hp = self.hp - amount
        return self.hp


@vd.host
class WorldState:
    turn: i32 = 0
    note: Optional[str] = None
    roster: list[Enemy] = []
    by_name: dict[str, Enemy] = {}
    by_id: dict[i32, Enemy] = {}

    def seed(self) -> None:
        self.turn = 7
        self.note = "checkpoint"

        a = Enemy()
        a.name = "ember"
        a.hp = 42
        a.obsolete = "drop_me_1"
        a.loot.append(10)
        a.loot.append(20)
        self.roster.append(a)

        b = Enemy()
        b.name = "frost"
        b.hp = 99
        b.obsolete = "drop_me_2"
        b.loot.append(77)
        self.roster.append(b)

        c = Enemy()
        c.name = "boss"
        c.hp = 300
        c.obsolete = "drop_me_3"
        c.loot.append(999)
        self.by_name["alpha"] = c

        d = Enemy()
        d.name = "guard"
        d.hp = 55
        d.obsolete = "drop_me_4"
        d.loot.append(5)
        self.by_id[101] = d
"""

    v2 = """
from typing import Optional
import vernon_dsl as vd
from vernon_dsl import i32


@vd.host
class Enemy:
    # Reordered fields, removed `obsolete`, added `shield` with default 25!
    hp: i32 = 10
    shield: i32 = 25
    loot: list[i32] = []
    name: str = "slime"

    def damage(self, amount: i32) -> i32:
        # Updated logic after hot reload: shield absorbs half!
        absorbed = amount // 2
        self.shield = self.shield - absorbed
        self.hp = self.hp - (amount - absorbed)
        return self.hp


@vd.host
class WorldState:
    roster: list[Enemy] = []
    by_name: dict[str, Enemy] = {}
    by_id: dict[i32, Enemy] = {}
    note: Optional[str] = None
    turn: i32 = 0
    stage: i32 = 3
"""

    source.write_text(v1, encoding="utf-8")
    mod1 = HostModule(source, ExternRegistry())
    counting = _CountingAllocator()
    mod1.table.allocator[0] = ctypes.addressof(counting.record)

    state1 = mod1.new("WorldState")
    state1.seed()
    assert counting.allocations > 0
    assert not mod1.stale

    # Edit source on disk -> detect staleness -> hot reload + migrate under 1 second!
    source.write_text(v2, encoding="utf-8")
    assert mod1.stale

    t0 = time.perf_counter()
    mod2 = mod1.reload()
    state2 = mod2.migrate(state1)
    reload_ms = (time.perf_counter() - t0) * 1000.0
    assert reload_ms < 1000.0, f"hot reload took {reload_ms:.1f} ms"

    # Drop old instance and verify its removed fields + old buffers are freed cleanly.
    del state1
    gc.collect()

    assert int(state2.turn) == 7
    assert int(state2.stage) == 3
    assert state2.note == "checkpoint"

    # list[Enemy] migrated element-by-element with preserved fields + new defaults + new methods!
    assert len(state2.roster) == 2
    assert state2.roster[0].name == "ember"
    assert int(state2.roster[0].hp) == 42
    assert int(state2.roster[0].shield) == 25
    assert [int(x) for x in state2.roster[0].loot] == [10, 20]
    assert int(state2.roster[0].damage(10)) == 37
    assert int(state2.roster[0].shield) == 20

    assert state2.roster[1].name == "frost"
    assert int(state2.roster[1].hp) == 99
    assert int(state2.roster[1].shield) == 25
    assert [int(x) for x in state2.roster[1].loot] == [77]

    # dict[str, Enemy] migrated element-by-element!
    assert len(state2.by_name) == 1
    boss = state2.by_name["alpha"]
    assert boss.name == "boss"
    assert int(boss.hp) == 300
    assert int(boss.shield) == 25
    assert [int(x) for x in boss.loot] == [999]

    # dict[i32, Enemy] migrated element-by-element!
    assert len(state2.by_id) == 1
    guard = state2.by_id[101]
    assert guard.name == "guard"
    assert int(guard.hp) == 55
    assert int(guard.shield) == 25
    assert [int(x) for x in guard.loot] == [5]

    # Drop migrated instance and verify ZERO leaked allocations!
    del boss, guard, state2
    gc.collect()
    assert not counting.live, f"leaked allocations: {counting.live}"
