"""Host named tagged `Union`s (`A | B`) + exhaustive `match`: Python 3.11 mode, AOT, move/borrow ownership, memory safety, reflection, JSON, diagnostics."""

from __future__ import annotations

import ctypes
import textwrap
from pathlib import Path
from typing import Any

import pytest
from host_aot import LinkedHost, toolchain
from vernon_dsl.diagnostics import CompileError
from vernon_dsl.hostlang import ExternRegistry, HostModule, load_host_module
from vernon_dsl.hostlang.aot import compile_host, load_programs
from vernon_dsl.hostlang.reflect import CLASS, KIND_CODES, STR, STRUCT, VARIANT
from vernon_dsl.hostlang.value_json import ValueJsonError, from_json, to_json


def _native_available() -> bool:
    try:
        from vernon_dsl import _native

        return hasattr(_native, "_host_runtime_symbols")
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(not _native_available(), reason="vernon_dsl._native was built without Host AOT")


class _CountingAllocator:
    """A `VhAllocator` over Python buffers that counts live allocations."""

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

    @property
    def address(self) -> int:
        return ctypes.addressof(self.record)

    def _on_allocate(self, _user: Any, size: int, _alignment: int) -> int | None:
        if size == 0:
            return None
        buf = ctypes.create_string_buffer(size)
        addr = ctypes.addressof(buf)
        self.live[addr] = (buf, size)
        self.allocations += 1
        return addr

    def _on_release(self, _user: Any, ptr: Any, size: int, _alignment: int) -> None:
        if not ptr:
            return
        addr = int(ptr)
        assert addr in self.live, f"free of unknown pointer {addr:#x}"
        _, recorded = self.live.pop(addr)
        assert recorded == size, f"size mismatch on free: allocated {recorded}, freed {size}"


_NON_OWNING_PROGRAM = """
from enum import IntEnum
from typing import Annotated, Final, Optional, TypeAlias, Union

import vernon_dsl as vd
from vernon_dsl import f32, f64, i32


@vd.enum
class Dir(IntEnum):
    North = 0
    East = 1
    South = 2
    West = 3


@vd.struct
class Vec2:
    x: f32
    y: f32


@vd.struct
class Alpha:
    pass


@vd.struct
class Beta:
    pass


@vd.struct
class Gamma:
    pass


UnitOnly: TypeAlias = Alpha | Beta | Gamma


@vd.struct
class Idle:
    pass


@vd.struct
class MoveData:
    dx: f32
    dy: f32


@vd.struct
class TurnData:
    facing: Dir


@vd.struct
class TeleportData:
    target: Vec2
    urgent: bool


# Named union with vd.meta(...) via Annotated, plus automatic flattening via sub-union BasicAction
BasicAction: TypeAlias = Idle | MoveData
Action = Annotated[BasicAction | TurnData | TeleportData, vd.meta(category="gameplay")]


# Plain scalar + struct union using typing.Union[...]
ScalarOrMove: TypeAlias = Union[i32, f32, MoveData]


@vd.struct
class PrimaryCmd:
    act: Action


@vd.struct
class ScaledCmd:
    act: Action
    factor: f64


Command: TypeAlias = PrimaryCmd | ScaledCmd


@vd.struct
class Envelope:
    seq: i32
    action: Action


PRESETS: Final[list[Action]] = [
    Idle(),
    MoveData(f32(3.0), f32(4.0)),
    TurnData(Dir.East),
]


@vd.host(effects="pure")
def score_unit(u: UnitOnly) -> i32:
    match u:
        case Alpha():
            return 10
        case Beta() | Gamma():
            return 20


@vd.host(effects="pure")
def eval_action(a: Action) -> f32:
    match a:
        case Idle():
            return f32(0.0)
        case MoveData(dx, dy):
            return dx * dx + dy * dy
        case TurnData(facing=d):
            return f32(d) * f32(10.0)
        case TeleportData(urgent=u, target=pos):
            base = pos.x + pos.y
            return base * f32(2.0) if u else base


@vd.host(effects="pure")
def eval_as_binding(a: Action) -> f32:
    match a:
        case MoveData() as m:
            return m.dx + m.dy
        case _:
            return f32(-1.0)


@vd.host(effects="pure")
def eval_wildcard(a: Action) -> f32:
    match a:
        case MoveData(_, dy):
            return dy
        case _:
            return f32(-1.0)


@vd.host(effects="pure")
def upcast_basic(b: BasicAction) -> Action:
    return b


@vd.host(effects="pure")
def eval_scalar_or_move(x: ScalarOrMove) -> f32:
    match x:
        case i32() as n:
            return f32(n) * f32(10.0)
        case f32() as v:
            return v + f32(1.0)
        case MoveData(dx, dy):
            return dx + dy


@vd.host(effects="pure")
def eval_command(c: Command) -> f64:
    match c:
        case PrimaryCmd(act):
            return f64(eval_action(act))
        case ScaledCmd(act, factor):
            return f64(eval_action(act)) * factor


@vd.host(effects="pure")
def make_move(dx: f32, dy: f32) -> Action:
    return MoveData(dy=dy, dx=dx)


@vd.host(effects="pure")
def same_action(a: Action, b: Action) -> bool:
    return a == b


@vd.host(effects="pure")
def diff_action(a: Action, b: Action) -> bool:
    return a != b


@vd.host(effects="pure")
def preset_total() -> f32:
    total = f32(0.0)
    for act in PRESETS:
        total = total + eval_action(act)
    return total


@vd.host(effects="pure")
def list_and_dict_variants() -> f32:
    xs: list[Action] = [Idle(), MoveData(f32(1.0), f32(2.0))]
    xs.append(TurnData(Dir.South))
    xs[0] = TeleportData(Vec2(f32(2.0), f32(3.0)), True)
    d: dict[str, Action] = {"a": xs[0], "b": xs[1]}
    d["c"] = xs[2]
    total = f32(0.0)
    for v in d.values():
        total = total + eval_action(v)
    return total


@vd.host(effects="pure")
def optional_variant(flag: bool) -> f32:
    opt: Optional[Action] = MoveData(f32(3.0), f32(4.0)) if flag else None
    if opt is not None:
        return eval_action(opt)
    return f32(-5.0)


@vd.host(effects="pure")
def envelope_score(env: Envelope) -> f32:
    return f32(env.seq) + eval_action(env.action)


@vd.host
class Agent:
    current: Action = Idle()
    history: list[Action] = []

    @vd.host
    def push(self, act: Action) -> f32:
        self.history.append(self.current)
        self.current = act
        return eval_action(self.current)

    @vd.host
    def total_history(self) -> f32:
        s = eval_action(self.current)
        for item in self.history:
            s = s + eval_action(item)
        return s
"""


def test_non_owning_unions_python_and_aot(tmp_path: Path) -> None:
    source = tmp_path / "non_owning_unions.py"
    source.write_text(_NON_OWNING_PROGRAM, encoding="utf-8")

    module = HostModule(source, ExternRegistry(), eager=False)
    ns = module.namespace
    Alpha, Beta, Gamma = ns.Alpha, ns.Beta, ns.Gamma
    Idle, MoveData, TurnData, TeleportData = ns.Idle, ns.MoveData, ns.TurnData, ns.TeleportData
    PrimaryCmd, ScaledCmd = ns.PrimaryCmd, ns.ScaledCmd
    Dir, Vec2, Envelope = ns.Dir, ns.Vec2, ns.Envelope

    # Python 3.11 isinstance parity with vd.i32 / vd.f32 / unions
    assert isinstance(ns.vd.i32(5), ns.vd.i32)
    assert isinstance(5, ns.vd.i32)
    assert not isinstance(True, ns.vd.i32)
    assert isinstance(MoveData(1.0, 2.0), ns.BasicAction)

    # Python mode checks
    assert [int(module.call("score_unit", u)) for u in (Alpha(), Beta(), Gamma())] == [10, 20, 20]
    a_idle = Idle()
    a_move = MoveData(3.0, 4.0)
    a_turn = TurnData(Dir.West)
    a_tp = TeleportData(Vec2(1.5, 2.5), True)

    assert float(module.call("eval_action", a_idle)) == pytest.approx(0.0)
    assert float(module.call("eval_action", a_move)) == pytest.approx(25.0)
    assert float(module.call("eval_action", a_turn)) == pytest.approx(30.0)
    assert float(module.call("eval_action", a_tp)) == pytest.approx(8.0)

    assert float(module.call("eval_as_binding", a_move)) == pytest.approx(7.0)
    assert float(module.call("eval_as_binding", a_idle)) == pytest.approx(-1.0)
    assert float(module.call("eval_wildcard", a_move)) == pytest.approx(4.0)
    assert float(module.call("eval_wildcard", a_idle)) == pytest.approx(-1.0)

    assert module.call("upcast_basic", a_move) == a_move
    assert float(module.call("eval_scalar_or_move", ns.vd.i32(4))) == pytest.approx(40.0)
    assert float(module.call("eval_scalar_or_move", ns.vd.f32(2.5))) == pytest.approx(3.5)
    assert float(module.call("eval_scalar_or_move", a_move)) == pytest.approx(7.0)

    assert float(module.call("eval_command", PrimaryCmd(a_move))) == pytest.approx(25.0)
    assert float(module.call("eval_command", ScaledCmd(a_tp, 2.5))) == pytest.approx(20.0)

    assert module.call("make_move", 5.0, 6.0) == MoveData(5.0, 6.0)
    assert bool(module.call("same_action", a_move, MoveData(3.0, 4.0))) is True
    assert bool(module.call("same_action", a_move, MoveData(3.0, 5.0))) is False
    assert bool(module.call("same_action", a_idle, a_move)) is False
    assert bool(module.call("diff_action", a_idle, a_move)) is True
    assert bool(module.call("diff_action", a_idle, Idle())) is False

    # PRESETS = [Idle(0), MoveData(3,4 -> 25), TurnData(East=1 -> 10)] => 35.0
    assert float(module.call("preset_total")) == pytest.approx(35.0)
    # list_and_dict = TeleportData(2,3,True -> 10) + MoveData(1,2 -> 5) + TurnData(South=2 -> 20) => 35.0
    assert float(module.call("list_and_dict_variants")) == pytest.approx(35.0)
    assert float(module.call("optional_variant", True)) == pytest.approx(25.0)
    assert float(module.call("optional_variant", False)) == pytest.approx(-5.0)
    assert float(module.call("envelope_score", Envelope(7, a_move))) == pytest.approx(32.0)

    agent = ns.Agent()
    assert float(agent.push(a_move)) == pytest.approx(25.0)
    assert float(agent.push(a_turn)) == pytest.approx(30.0)
    assert float(agent.total_history()) == pytest.approx(55.0)

    # AOT compilation, C header, reflection manifest, and native execution parity
    programs = load_programs(source)
    artifact = compile_host(source, prefix="var_")
    assert (
        "enum { VarAction_Idle = 0, VarAction_MoveData = 1, VarAction_TurnData = 2, VarAction_TeleportData = 3 };"
        in artifact.header
    )
    assert "typedef struct VarUnitOnly { int32_t tag; } VarUnitOnly;" in artifact.header
    assert "typedef struct VarAction { int32_t tag; union {" in artifact.header
    assert "VERNON_HOST_STATIC_ASSERT(offsetof(VarAction, payload) ==" in artifact.header
    assert "Action" in artifact.reflection["variants"]
    assert [arm["name"] for arm in artifact.reflection["variants"]["Action"]["arms"]] == [
        "Idle",
        "MoveData",
        "TurnData",
        "TeleportData",
    ]
    assert artifact.reflection["variants"]["Action"]["meta"] == {"category": "gameplay"}

    if toolchain() is None:
        return
    library = LinkedHost(programs, tmp_path / "aot_non_owning", ExternRegistry())
    assert [int(library.call("score_unit", u)) for u in (Alpha(), Beta(), Gamma())] == [10, 20, 20]
    assert float(library.call("eval_action", a_idle)) == pytest.approx(0.0)
    assert float(library.call("eval_action", a_move)) == pytest.approx(25.0)
    assert float(library.call("eval_action", a_turn)) == pytest.approx(30.0)
    assert float(library.call("eval_action", a_tp)) == pytest.approx(8.0)
    assert float(library.call("eval_as_binding", a_move)) == pytest.approx(7.0)
    assert float(library.call("eval_as_binding", a_idle)) == pytest.approx(-1.0)
    assert float(library.call("eval_wildcard", a_move)) == pytest.approx(4.0)
    assert float(library.call("eval_wildcard", a_idle)) == pytest.approx(-1.0)
    assert library.call("upcast_basic", a_move) == {"MoveData": {"dx": 3.0, "dy": 4.0}}
    assert float(library.call("eval_scalar_or_move", {"i32": 4})) == pytest.approx(40.0)
    assert float(library.call("eval_scalar_or_move", {"f32": 2.5})) == pytest.approx(3.5)
    assert float(library.call("eval_scalar_or_move", a_move)) == pytest.approx(7.0)
    assert float(library.call("eval_command", PrimaryCmd(a_move))) == pytest.approx(25.0)
    assert float(library.call("eval_command", ScaledCmd(a_tp, 2.5))) == pytest.approx(20.0)
    assert library.call("make_move", 5.0, 6.0) == {"MoveData": {"dx": 5.0, "dy": 6.0}}
    assert bool(library.call("same_action", a_move, MoveData(3.0, 4.0))) is True
    assert bool(library.call("same_action", a_move, MoveData(3.0, 5.0))) is False
    assert bool(library.call("same_action", a_idle, a_move)) is False
    assert bool(library.call("diff_action", a_idle, a_move)) is True
    assert float(library.call("preset_total")) == pytest.approx(35.0)
    assert float(library.call("list_and_dict_variants")) == pytest.approx(35.0)
    assert float(library.call("optional_variant", True)) == pytest.approx(25.0)
    assert float(library.call("optional_variant", False)) == pytest.approx(-5.0)
    assert float(library.call("envelope_score", {"seq": 7, "action": a_move})) == pytest.approx(32.0)
    assert library.errors == []


_OWNING_VALUE_PROGRAM = """
from typing import Optional, TypeAlias

import vernon_dsl as vd
from vernon_dsl import i32


@vd.struct
class Ping:
    seq: i32


@vd.struct
class Pong:
    code: i32


# Owning value union: contains `str` directly alongside @vd.struct members (no @vd.host class -> value semantics!)
Msg: TypeAlias = Ping | str | Pong


@vd.host(effects="pure")
def describe_msg(m: Msg) -> str:
    match m:
        case Ping(seq):
            return f"ping:{seq}"
        case str(text):
            return f"say:{text}"
        case Pong(code=c):
            return f"pong:{c}"


@vd.host(effects="pure")
def build_and_match_loop(n: i32) -> str:
    acc = ""
    for i in range(n):
        m: Msg = f"s{i}" if i % 2 == 0 else Pong(i)
        if i == 1:
            m = Ping(i)
        acc = acc + describe_msg(m) + "|"
    return acc


@vd.host(effects="pure")
def owning_equality() -> bool:
    a: Msg = "hello"
    b: Msg = "hel" + "lo"
    c: Msg = Ping(7)
    d: Msg = Ping(7)
    e: Msg = Pong(7)
    return a == b and a != c and c == d and c != e


@vd.host(effects="pure")
def optional_owning(flag: bool) -> str:
    opt: Optional[Msg] = "hi" if flag else None
    if opt is not None:
        return describe_msg(opt)
    return "empty"


@vd.host(effects="pure")
def containers_of_owning() -> str:
    xs: list[Msg] = ["first", Ping(7)]
    xs.append(Pong(9))
    xs[1] = "second"
    d: dict[str, Msg] = {"k1": xs[0], "k2": xs[1]}
    d["k3"] = xs[2]
    d["k1"] = "replaced"
    out = ""
    for item in xs:
        out = out + describe_msg(item) + ";"
    for v in d.values():
        out = out + describe_msg(v) + ","
    return out


@vd.host
class Inbox:
    latest: Msg = Ping(0)
    queue: list[Msg] = []
    by_tag: dict[str, Msg] = {}
    pinned: Optional[Msg] = None

    @vd.host
    def receive(self, tag: str, text: str) -> str:
        msg: Msg = text
        self.queue.append(self.latest)
        self.latest = msg
        self.by_tag[tag] = msg
        self.pinned = msg
        return describe_msg(self.latest)

    @vd.host
    def dump(self) -> str:
        out = describe_msg(self.latest) + "|"
        p = self.pinned
        if p is not None:
            out = out + describe_msg(p) + "|"
        for m in self.queue:
            out = out + describe_msg(m) + ";"
        return out
"""


def test_owning_value_unions_zero_leaks_python_and_aot(tmp_path: Path) -> None:
    source = tmp_path / "owning_value_unions.py"
    source.write_text(_OWNING_VALUE_PROGRAM, encoding="utf-8")

    module = HostModule(source, ExternRegistry(), eager=False)
    ns = module.namespace

    py_loop = module.call("build_and_match_loop", 5)
    py_eq = module.call("owning_equality")
    py_opt_t = module.call("optional_owning", True)
    py_opt_f = module.call("optional_owning", False)
    py_cont = module.call("containers_of_owning")

    assert py_loop == "say:s0|ping:1|say:s2|pong:3|say:s4|"
    assert bool(py_eq) is True
    assert py_opt_t == "say:hi"
    assert py_opt_f == "empty"
    assert py_cont == "say:first;say:second;pong:9;say:replaced,say:second,pong:9,"

    inbox = ns.Inbox()
    assert inbox.receive("a", "one") == "say:one"
    assert inbox.receive("b", "two") == "say:two"
    assert inbox.dump() == "say:two|say:two|ping:0;say:one;"
    assert inbox.latest == "two"
    assert inbox.pinned == "two"

    if toolchain() is None:
        return

    programs = load_programs(source)
    library = LinkedHost(programs, tmp_path / "aot_owning", ExternRegistry())
    allocator = _CountingAllocator()
    library.table.allocator[0] = allocator.address

    assert library.call("build_and_match_loop", 5) == py_loop
    assert allocator.live == {}, f"leaked after build_and_match_loop: {allocator.live}"

    assert library.call("owning_equality") is True
    assert allocator.live == {}, f"leaked after owning_equality: {allocator.live}"

    assert library.call("optional_owning", True) == py_opt_t
    assert library.call("optional_owning", False) == py_opt_f
    assert allocator.live == {}, f"leaked after optional_owning: {allocator.live}"

    assert library.call("containers_of_owning") == py_cont
    assert allocator.live == {}, f"leaked after containers_of_owning: {allocator.live}"
    assert allocator.allocations > 0

    # Exercise AOT Inbox host class lifecycle (init -> receive -> dump -> fini) with zero leaks!
    inbox_type = next(
        library.table.types[i].contents
        for i in range(library.table.type_count)
        if library.table.types[i].contents.name == b"Inbox"
    )
    buf = ctypes.create_string_buffer(inbox_type.size)
    addr = ctypes.addressof(buf)
    init_fn = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)(inbox_type.init)
    fini_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(inbox_type.fini)
    assert init_fn(addr) == 0
    assert library.call("Inbox_receive", addr, "a", "one") == "say:one"
    assert library.call("Inbox_receive", addr, "b", "two") == "say:two"
    assert library.call("Inbox_dump", addr) == "say:two|say:two|ping:0;say:one;"
    assert len(allocator.live) > 0
    fini_fn(addr)
    assert allocator.live == {}, f"leaked after Inbox fini: {allocator.live}"


_PLACE_UNION_PROGRAM = """
import copy
from typing import TypeAlias

import vernon_dsl as vd
from vernon_dsl import f32, i32


@vd.struct
class Idle:
    pass


@vd.struct
class MoveData:
    dx: f32
    dy: f32


@vd.host
class ErrorInfo:
    code: i32 = 0
    message: str = ""
    details: list[i32] = []


# Union containing a mutable @vd.host class => place-union with move/borrow ownership!
Event: TypeAlias = Idle | MoveData | ErrorInfo


@vd.host
def describe_event(ev: Event) -> str:
    match ev:
        case Idle():
            return "idle"
        case MoveData(dx, dy):
            return f"move:{int(dx)},{int(dy)}"
        case ErrorInfo() as err:
            return f"err:{err.code}:{err.message}:{len(err.details)}"


@vd.host
def mutate_in_place(ev: Event, extra: i32) -> i32:
    match ev:
        case ErrorInfo() as err:
            err.code = err.code + extra
            err.details.append(extra)
            return err.code
        case _:
            return 0


@vd.host
def make_error_event(code: i32, msg: str) -> Event:
    err = ErrorInfo(code=code, message=msg)
    err.details.append(10)
    err.details.append(20)
    return err


@vd.host
def run_place_union_lifecycle(flag: bool) -> str:
    ev: Event = make_error_event(404, "missing") if flag else MoveData(f32(2.0), f32(3.0))
    mutate_in_place(ev, 1)
    first = describe_event(ev)
    # Reassigning releases old ErrorInfo (including str + list) cleanly
    ev = Idle()
    second = describe_event(ev)
    # Containers of place-unions
    log: list[Event] = [Idle(), ErrorInfo(code=500, message="boom")]
    log.append(MoveData(f32(5.0), f32(6.0)))
    parts = first + "|" + second
    for item in log:
        parts = parts + "|" + describe_event(item)
    return parts


@vd.host
class Session:
    last: Event = Idle()
    events: list[Event] = []

    @vd.host
    def record_error(self, code: i32, msg: str) -> str:
        err = ErrorInfo(code=code, message=msg)
        err.details.append(code)
        self.events.append(copy.deepcopy(self.last))
        self.last = err
        return describe_event(self.last)

    @vd.host
    def bump_last(self, delta: i32) -> i32:
        return mutate_in_place(self.last, delta)
"""


def test_place_union_with_host_class_python_and_aot_zero_leaks(tmp_path: Path) -> None:
    source = tmp_path / "place_union.py"
    source.write_text(_PLACE_UNION_PROGRAM, encoding="utf-8")

    module = HostModule(source, ExternRegistry(), eager=False)
    ns = module.namespace

    py_true = module.call("run_place_union_lifecycle", True)
    py_false = module.call("run_place_union_lifecycle", False)
    assert py_true == "err:405:missing:3|idle|idle|err:500:boom:0|move:5,6"
    assert py_false == "move:2,3|idle|idle|err:500:boom:0|move:5,6"

    session = ns.Session()
    assert session.record_error(42, "oops") == "err:42:oops:1"
    assert int(session.bump_last(8)) == 50
    assert module.call("describe_event", session.last) == "err:50:oops:2"

    if toolchain() is None:
        return

    programs = load_programs(source)
    library = LinkedHost(programs, tmp_path / "aot_place_union", ExternRegistry())
    allocator = _CountingAllocator()
    library.table.allocator[0] = allocator.address

    assert library.call("run_place_union_lifecycle", True) == py_true
    assert allocator.live == {}, f"leaked after run_place_union_lifecycle(True): {allocator.live}"

    assert library.call("run_place_union_lifecycle", False) == py_false
    assert allocator.live == {}, f"leaked after run_place_union_lifecycle(False): {allocator.live}"
    assert allocator.allocations > 0

    # Exercise AOT Session host class holding Event field + list[Event]
    session_type = next(
        library.table.types[i].contents
        for i in range(library.table.type_count)
        if library.table.types[i].contents.name == b"Session"
    )
    buf = ctypes.create_string_buffer(session_type.size)
    addr = ctypes.addressof(buf)
    init_fn = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)(session_type.init)
    fini_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(session_type.fini)
    assert init_fn(addr) == 0
    assert library.call("Session_record_error", addr, 42, "oops") == "err:42:oops:1"
    assert int(library.call("Session_bump_last", addr, 8)) == 50
    assert len(allocator.live) > 0
    fini_fn(addr)
    assert allocator.live == {}, f"leaked after Session fini: {allocator.live}"


def test_union_reflection_and_json_round_trip(tmp_path: Path) -> None:
    source = tmp_path / "reflect_unions.py"
    source.write_text(_OWNING_VALUE_PROGRAM, encoding="utf-8")

    module = HostModule(source, ExternRegistry(), eager=False)
    table = module.table

    msg_desc = next(table.types[i].contents for i in range(table.type_count) if table.types[i].contents.name == b"Msg")
    assert msg_desc.kind == VARIANT
    assert msg_desc.enumerator_count == 3
    assert [
        (msg_desc.enumerators[i].name.decode(), msg_desc.enumerators[i].value) for i in range(msg_desc.enumerator_count)
    ] == [("Ping", 0), ("str", 1), ("Pong", 2)]
    assert msg_desc.field_count == 3
    assert [msg_desc.fields[i].name.decode() for i in range(msg_desc.field_count)] == ["Ping", "str", "Pong"]
    assert [msg_desc.fields[i].type.contents.kind for i in range(msg_desc.field_count)] == [STRUCT, STR, STRUCT]
    assert msg_desc.fini != 0

    allocator = _CountingAllocator()
    table.allocator[0] = allocator.address

    buf = ctypes.create_string_buffer(msg_desc.size)
    addr = ctypes.addressof(buf)
    fini_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(msg_desc.fini)

    # Round-trip Ping -> str -> Pong -> fini (zero leaks across arm transitions!)
    from_json(msg_desc, {"Ping": {"seq": 42}}, addr, allocator=allocator.address)
    assert to_json(msg_desc, addr) == {"Ping": {"seq": 42}}

    from_json(msg_desc, {"str": "hello world"}, addr, allocator=allocator.address)
    assert to_json(msg_desc, addr) == {"str": "hello world"}
    assert len(allocator.live) == 1

    # Replacing owning str with non-owning Pong frees the string buffer!
    from_json(msg_desc, {"Pong": {"code": 9}}, addr, allocator=allocator.address)
    assert to_json(msg_desc, addr) == {"Pong": {"code": 9}}
    assert allocator.live == {}

    # Reject bad JSON without mutating memory
    with pytest.raises(ValueJsonError, match="has no arm 'Unknown'"):
        from_json(msg_desc, {"Unknown": {}}, addr, allocator=allocator.address)
    assert to_json(msg_desc, addr) == {"Pong": {"code": 9}}

    with pytest.raises(ValueJsonError, match="missing arm field"):
        from_json(msg_desc, {"Ping": {}}, addr, allocator=allocator.address)

    fini_fn(addr)
    assert allocator.live == {}

    # Also check reflection on a place-union containing a @vd.host class arm
    place_source = tmp_path / "reflect_place.py"
    place_source.write_text(_PLACE_UNION_PROGRAM, encoding="utf-8")
    place_mod = HostModule(place_source, ExternRegistry(), eager=False)
    ev_desc = place_mod.type("Event")
    assert ev_desc.kind == VARIANT
    assert [ev_desc.fields[i].type.contents.kind for i in range(ev_desc.field_count)] == [STRUCT, STRUCT, CLASS]

    # And check scalar arm reflection
    scalar_source = tmp_path / "reflect_scalar.py"
    scalar_source.write_text(_NON_OWNING_PROGRAM, encoding="utf-8")
    scalar_mod = HostModule(scalar_source, ExternRegistry(), eager=False)
    sm_desc = scalar_mod.type("ScalarOrMove")
    assert sm_desc.kind == VARIANT
    assert [sm_desc.fields[i].type.contents.kind for i in range(sm_desc.field_count)] == [
        KIND_CODES["i32"],
        KIND_CODES["f32"],
        STRUCT,
    ]


def test_cross_module_union_import_python_and_aot(tmp_path: Path) -> None:
    (tmp_path / "events.py").write_text(
        textwrap.dedent(
            """\
            from typing import TypeAlias
            import vernon_dsl as vd

            @vd.struct
            class Idle:
                pass

            @vd.struct
            class Move:
                dx: vd.f32
                dy: vd.f32

            Event: TypeAlias = Idle | Move
            """
        ),
        encoding="utf-8",
    )
    app = tmp_path / "app.py"
    app.write_text(
        textwrap.dedent(
            """\
            import vernon_dsl as vd
            import events
            from events import Event

            @vd.host(effects="pure")
            def magnitude(ev: Event) -> vd.f32:
                match ev:
                    case events.Idle():
                        return vd.f32(0.0)
                    case events.Move(dx, dy):
                        return dx * dx + dy * dy
            """
        ),
        encoding="utf-8",
    )
    hm = HostModule(app, ExternRegistry(), eager=False)
    ns = hm.namespace
    assert float(hm.call("magnitude", ns.events.Idle())) == pytest.approx(0.0)
    assert float(hm.call("magnitude", ns.events.Move(3.0, 4.0))) == pytest.approx(25.0)

    if toolchain() is not None:
        linked = LinkedHost(load_programs(app), tmp_path / "aot_cross_union", ExternRegistry())
        assert float(linked.call("magnitude", {"Idle": {}})) == pytest.approx(0.0)
        assert float(linked.call("magnitude", {"Move": {"dx": 3.0, "dy": 4.0}})) == pytest.approx(25.0)


def _compile_error(tmp_path: Path, body: str) -> str:
    source = tmp_path / "bad_union.py"
    source.write_text(
        "from typing import Optional, TypeAlias\n"
        "import vernon_dsl as vd\n"
        "from vernon_dsl import f32, i32\n\n"
        "@vd.struct\n"
        "class Idle:\n"
        "    pass\n\n"
        "@vd.struct\n"
        "class Move:\n"
        "    dx: f32\n"
        "    dy: f32\n\n"
        "@vd.struct\n"
        "class Other:\n"
        "    x: i32\n\n"
        "@vd.host\n"
        "class ErrObj:\n"
        "    code: i32 = 0\n"
        "    tags: list[i32] = []\n\n"
        "Action: TypeAlias = Idle | Move | str\n"
        "PlaceEv: TypeAlias = Idle | ErrObj\n\n" + textwrap.dedent(body),
        encoding="utf-8",
    )
    with pytest.raises(CompileError) as raised:
        load_host_module(source)
    return str(raised.value)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "@vd.host\ndef f(a: Action) -> i32:\n    match a:\n        case Idle():\n            return 0\n",
            "non-exhaustive match on union 'Action'; missing arm(s): Move, str",
        ),
        (
            "@vd.host\ndef f(a: Action) -> i32:\n    match a:\n"
            "        case Idle():\n            return 0\n"
            "        case Idle():\n            return 1\n"
            "        case _:\n            return 2\n",
            "duplicate match arm 'Idle'",
        ),
        (
            "@vd.host\ndef f(a: Action) -> i32:\n    match a:\n"
            "        case Other():\n            return 0\n"
            "        case _:\n            return 1\n",
            "not a member of union 'Action'",
        ),
        (
            "@vd.host\ndef f(a: Action) -> i32:\n    match a:\n"
            "        case Move(dz=x):\n            return 0\n"
            "        case _:\n            return 1\n",
            "has no field 'dz'",
        ),
        (
            "@vd.host\ndef f(a: Action) -> i32:\n    match a:\n"
            "        case Move(dx, _) | Idle():\n            return 0\n"
            "        case _:\n            return 1\n",
            "cannot bind variables",
        ),
        (
            "@vd.host\ndef f(a: Action) -> i32:\n    match a:\n"
            "        case _:\n            return 0\n"
            "        case Idle():\n            return 1\n",
            "last case",
        ),
        (
            "@vd.host\ndef f() -> Action:\n    return Action()\n",
            "union 'Action' cannot be constructed directly",
        ),
        (
            "@vd.struct\nclass BadStruct:\n    a: Action\n@vd.host\ndef f(s: BadStruct) -> i32:\n    return 0\n",
            "cannot be owning/place union Action",
        ),
        (
            "InlineBad = Idle | Move | None\n@vd.host\ndef f() -> i32:\n    return 0\n",
            "cannot include None",
        ),
        (
            "Inner: TypeAlias = Idle | Move\n"
            "DupFlat: TypeAlias = Inner | Move\n"
            "@vd.host\ndef f(x: DupFlat) -> i32:\n    return 0\n",
            "duplicate member type 'Move'",
        ),
        (
            "@vd.host\ndef f(x: Idle | Move) -> i32:\n    return 0\n",
            "anonymous union types require a named top-level alias",
        ),
        (
            "NumU: TypeAlias = i32 | f32\n"
            "@vd.host\ndef f(x: NumU) -> i32:\n    match x:\n"
            "        case i32(n):\n            return n\n"
            "        case _:\n            return 0\n",
            "use 'case i32() as x:'",
        ),
        (
            "@vd.host\ndef f(a: Action, b: Action) -> bool:\n    return a < b\n",
            "compare only with == and !=",
        ),
        (
            "@vd.host\ndef f(a: PlaceEv, b: PlaceEv) -> bool:\n    return a == b\n",
            "host class instance",
        ),
        (
            "@vd.host\ndef f(ev: PlaceEv) -> i32:\n    match ev:\n"
            "        case ErrObj(tags=ts):\n            return len(ts)\n"
            "        case _:\n            return 0\n",
            "case Type() as x:",
        ),
        (
            "@vd.host\ndef f(ev: PlaceEv) -> i32:\n    match ev:\n"
            "        case ErrObj() as err:\n"
            "            ev = Idle()\n"
            "            return err.code\n"
            "        case _:\n            return 0\n",
            "cannot",
        ),
        (
            "@vd.host\ndef f(e: ErrObj) -> PlaceEv:\n    return e\n",
            "names an existing instance",
        ),
        (
            "BadListUnion: TypeAlias = Idle | list[i32]\n@vd.host\ndef f(x: BadListUnion) -> i32:\n    return 0\n",
            "not a permitted union member type",
        ),
    ],
)
def test_union_diagnostics(tmp_path: Path, body: str, message: str) -> None:
    assert message.lower() in _compile_error(tmp_path, body).lower()
