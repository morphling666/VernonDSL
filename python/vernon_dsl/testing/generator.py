"""Random well-defined compute kernels, the oracle that judges them, and the reduction of a failing one
([`plans/compiler_correctness.md`](../../../plans/compiler_correctness.md) Phase 4).

`generate(seed)` builds a kernel over `i32`, `u32`, `f32` and `bool` Values: expression trees, `if`/`else`, counted
and parameter-bounded `for` loops with `break` and `continue`, early returns, helper calls with early returns, loads
and lane-exclusive stores. `check` runs it on the reference interpreter and the active backend, and each metamorphic
variant of it on the backend. `reduce` shrinks a failing program while it keeps failing the same way, and
`regression_source` renders it as a module of `python/tests/regressions/`.

Every program is defined by construction, so any difference is a bug:
- indices are masked into the 8-element inputs, divisors are at least 1, and stores index by the invocation;
- an assignment clamps an `i32` or `f32` to [-2^16, 2^16] and masks a `u32` to 16 bits, and operands of `*`, `<<`
  and conversions are clamped or masked first, so no signed value overflows and every `f32` is an integer below
  2^24, which every backend computes exactly whatever it contracts or flushes;
- `u32` arithmetic wraps, as the contract defines.

Run `python -m vernon_dsl.testing.generator --count N` for a long run; it writes each reduced failure into
`--regressions`.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import numpy as np

from . import metamorphic
from .differential import reference_mismatch
from .reference import ReferenceUnsupported, ReferenceViolation, first_mismatch

LANES = 8
GRID = (2, 1, 1)
_WORKGROUP = 4
_NUMERIC = ("i32", "u32", "f32")
_VIEWS = {"i32": "i_values", "u32": "u_values", "f32": "f_values"}
_OUTPUTS = {"i32": "i_out", "u32": "u_out", "f32": "f_out"}
_DTYPES = {"i32": np.int32, "u32": np.uint32, "f32": np.float32}
_LOCALS = {"i32": ("i0", "i1", "i2"), "u32": ("u0", "u1"), "f32": ("f0", "f1", "f2"), "bool": ("b0",)}
_ARITHMETIC = {
    "i32": ("+", "-", "*", "//", "%", "&", "|", "^", "<<", ">>"),
    "u32": ("+", "-", "*", "//", "%", "&", "|", "^", "<<", ">>"),
    "f32": ("+", "-", "*"),
}
_COMPARISONS = ("<", "<=", "==", "!=", ">", ">=")
_CONVERSIONS = {"i32": ("f32", "u32"), "u32": ("i32",), "f32": ("i32", "u32")}


@dataclass(frozen=True)
class Var:
    name: str
    type: str


@dataclass(frozen=True)
class Const:
    value: int | float | bool
    type: str


@dataclass(frozen=True)
class Load:
    type: str
    index: Expr


@dataclass(frozen=True)
class Unary:
    op: str
    operand: Expr
    type: str


@dataclass(frozen=True)
class Binary:
    op: str
    left: Expr
    right: Expr
    type: str


@dataclass(frozen=True)
class Select:
    condition: Expr
    then: Expr
    otherwise: Expr
    type: str


@dataclass(frozen=True)
class Cast:
    type: str
    operand: Expr


@dataclass(frozen=True)
class Extremum:
    op: str
    left: Expr
    right: Expr
    type: str


@dataclass(frozen=True)
class Call:
    helper: str
    arguments: tuple[Expr, ...]
    type: str


Expr = Union[Var, Const, Load, Unary, Binary, Select, Cast, Extremum, Call]


@dataclass(frozen=True)
class Assign:
    name: str
    type: str
    value: Expr


@dataclass(frozen=True)
class Store:
    type: str
    value: Expr


@dataclass(frozen=True)
class If:
    condition: Expr
    body: tuple[Stmt, ...]
    orelse: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class For:
    variable: str
    # None loops `range(n)` over the kernel's `n` parameter.
    count: int | None
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class Break:
    pass


@dataclass(frozen=True)
class Continue:
    pass


@dataclass(frozen=True)
class Return:
    pass


Stmt = Union[Assign, Store, If, For, Break, Continue, Return]


@dataclass(frozen=True)
class Helper:
    name: str
    parameters: tuple[Var, ...]
    type: str
    # `if guard: return early` before `return value`; both None when the helper has no early return.
    guard: Expr | None
    early: Expr | None
    value: Expr


@dataclass(frozen=True)
class Program:
    helpers: tuple[Helper, ...]
    body: tuple[Stmt, ...]
    inputs: tuple[tuple[str, tuple[int | float, ...]], ...]
    n: int

    def arguments(self) -> tuple[Any, ...]:
        """The dispatch arguments in parameter order: the inputs, zeroed outputs, and `n`."""
        values = dict(self.inputs)
        inputs = tuple(np.array(values[kind], _DTYPES[kind]) for kind in _NUMERIC)
        outputs = tuple(np.zeros(LANES, _DTYPES[kind]) for kind in _NUMERIC)
        return (*inputs, *outputs, self.n)


@dataclass(frozen=True)
class Failure:
    # "rejected", "reference", "mismatch" or "<rewrite> mismatch": what a reduction must keep.
    kind: str
    detail: str


class _Generator:
    def __init__(self, seed: int) -> None:
        self.random = np.random.default_rng(seed)
        self.helpers: list[Helper] = []

    def chance(self, probability: float) -> bool:
        return bool(self.random.random() < probability)

    def pick(self, options: Sequence[Any]) -> Any:
        return options[int(self.random.integers(len(options)))]

    def program(self) -> Program:
        for index in range(int(self.random.integers(0, 3))):
            self.helpers.append(self.helper(f"h{index}"))
        body = self.block(depth=0, loops=(), budget=int(self.random.integers(4, 9)))
        stores = tuple(Store(kind, Var(self.pick(_LOCALS[kind]), kind)) for kind in _NUMERIC)
        inputs = (
            ("i32", tuple(int(value) for value in self.random.integers(-(2**15), 2**15, LANES))),
            ("u32", tuple(int(value) for value in self.random.integers(0, 2**32, LANES, dtype=np.uint64))),
            ("f32", tuple(float(value) for value in self.random.integers(-1000, 1001, LANES))),
        )
        return Program(tuple(self.helpers), body + stores, inputs, int(self.random.integers(0, 4)))

    def helper(self, name: str) -> Helper:
        parameters = tuple(Var(f"p{index}", self.pick(_NUMERIC)) for index in range(int(self.random.integers(1, 4))))
        kind = self.pick(_NUMERIC)
        scope = {"vars": parameters, "calls": False}
        guard = early = None
        if self.chance(0.5):
            guard = self.expr("bool", 2, scope)
            early = self.expr(kind, 2, scope)
        return Helper(name, parameters, kind, guard, early, self.expr(kind, 2, scope))

    def block(self, depth: int, loops: tuple[str, ...], budget: int) -> tuple[Stmt, ...]:
        scope = {"vars": self.kernel_vars(loops), "calls": True}
        statements: list[Stmt] = []
        for _ in range(budget):
            choice = self.random.random()
            if choice < 0.45:
                kind = self.pick((*_NUMERIC, "bool"))
                statements.append(Assign(self.pick(_LOCALS[kind]), kind, self.expr(kind, 3, scope)))
            elif choice < 0.55:
                kind = self.pick(_NUMERIC)
                statements.append(Store(kind, self.expr(kind, 2, scope)))
            elif choice < 0.75 and depth < 2:
                body = self.block(depth + 1, loops, int(self.random.integers(1, 4)))
                orelse = self.block(depth + 1, loops, int(self.random.integers(1, 3))) if self.chance(0.4) else ()
                statements.append(If(self.expr("bool", 2, scope), body, orelse))
            elif choice < 0.87 and depth < 2:
                variable = f"k{len(loops)}"
                count = None if self.chance(0.3) else int(self.random.integers(1, 4))
                body = self.block(depth + 1, (*loops, variable), int(self.random.integers(1, 4)))
                statements.append(For(variable, count, body))
            elif loops and choice < 0.95:
                statements.append(If(self.expr("bool", 1, scope), (self.pick((Break(), Continue())),)))
            elif self.chance(0.4):
                statements.append(If(self.expr("bool", 1, scope), (Return(),)))
        return tuple(statements)

    @staticmethod
    def kernel_vars(loops: tuple[str, ...]) -> tuple[Var, ...]:
        locals_ = tuple(Var(name, kind) for kind, names in _LOCALS.items() for name in names)
        return (*locals_, Var("lane", "i32"), Var("n", "i32"), *(Var(name, "i32") for name in loops))

    def leaf(self, kind: str, scope: dict[str, Any]) -> Expr:
        variables = [var for var in scope["vars"] if var.type == kind]
        choice = self.random.random()
        if variables and choice < 0.6:
            return self.pick(variables)
        if not variables and choice < 0.6:
            # A helper may take no parameter of this type; converting one keeps the leaf dynamic.
            if kind == "bool":
                operand = self.pick(scope["vars"])
                return Binary(self.pick(_COMPARISONS), operand, self.constant(operand.type), "bool")
            sources = [var for var in scope["vars"] if var.type in _CONVERSIONS[kind]]
            if sources:
                return Cast(kind, self.pick(sources))
        if kind != "bool" and choice < 0.8 and "lane" in {var.name for var in scope["vars"]}:
            return Load(kind, self.leaf("i32", scope))
        return self.constant(kind)

    def constant(self, kind: str) -> Const:
        if kind == "bool":
            return Const(self.chance(0.5), kind)
        if kind == "u32":
            return Const(int(self.random.integers(0, 40)), kind)
        value = int(self.random.integers(-20, 21))
        return Const(float(value) if kind == "f32" else value, kind)

    def expr(self, kind: str, depth: int, scope: dict[str, Any]) -> Expr:
        if depth == 0 or self.chance(0.25):
            return self.leaf(kind, scope)
        below = depth - 1
        if kind == "bool":
            choice = self.random.random()
            if choice < 0.5:
                operand = self.pick(_NUMERIC)
                return self.binary(self.pick(_COMPARISONS), operand, below, scope, "bool")
            if choice < 0.8:
                return self.binary(self.pick(("and", "or")), "bool", below, scope, "bool")
            if choice < 0.9:
                return Unary("not", self.expr("bool", below, scope), "bool")
            return self.select(kind, below, scope)
        choice = self.random.random()
        if choice < 0.5:
            return self.binary(self.pick(_ARITHMETIC[kind]), kind, below, scope, kind)
        if choice < 0.6:
            return self.select(kind, below, scope)
        if choice < 0.7:
            return Cast(kind, self.expr(self.pick(_CONVERSIONS[kind]), below, scope))
        if choice < 0.8:
            return Extremum(
                self.pick(("min", "max")), self.expr(kind, below, scope), self.expr(kind, below, scope), kind
            )
        if choice < 0.88 and kind != "u32":
            return Unary(self.pick(("-", "abs") if kind == "f32" else ("-",)), self.expr(kind, below, scope), kind)
        helpers = [helper for helper in self.helpers if helper.type == kind] if scope["calls"] else []
        if helpers:
            helper = self.pick(helpers)
            return Call(helper.name, tuple(self.leaf(var.type, scope) for var in helper.parameters), kind)
        return self.leaf(kind, scope)

    def binary(self, op: str, operand: str, depth: int, scope: dict[str, Any], kind: str) -> Binary:
        left = self.expr(operand, depth, scope)
        right = self.expr(operand, depth, scope)
        if isinstance(left, Const) and isinstance(right, Const):
            # The frontend folds literal-only expressions before typing; a variable keeps the operation compiled.
            variables = [var for var in scope["vars"] if var.type == operand]
            left = self.pick(variables) if variables else left
        return Binary(op, left, right, kind)

    def select(self, kind: str, depth: int, scope: dict[str, Any]) -> Select:
        return Select(
            self.expr("bool", depth, scope), self.expr(kind, depth, scope), self.expr(kind, depth, scope), kind
        )


def generate(seed: int) -> Program:
    """The program of `seed`; the same seed always yields the same program."""
    return _Generator(seed).program()


def _literal(value: int | float | bool, kind: str) -> str:
    if kind == "bool":
        return repr(bool(value))
    return f"vd.{kind}({float(value)!r})" if kind == "f32" else f"vd.{kind}({int(value)})"


def _clamped(text: str, kind: str, bound: int) -> str:
    if kind == "u32":
        return f"({text} & {bound - 1})"
    suffix = ".0" if kind == "f32" else ""
    return f"vd.min(vd.max({text}, -{bound}{suffix}), {bound}{suffix})"


def render_expr(node: Expr) -> str:
    if isinstance(node, Var):
        return node.name
    if isinstance(node, Const):
        return _literal(node.value, node.type)
    if isinstance(node, Load):
        return f"{_VIEWS[node.type]}[{render_expr(node.index)} & 7]"
    if isinstance(node, Unary):
        operand = render_expr(node.operand)
        return f"vd.abs({operand})" if node.op == "abs" else f"({node.op} {operand})"
    if isinstance(node, Binary):
        left, right = render_expr(node.left), render_expr(node.right)
        operand = node.left.type
        if node.op == "*":
            return f"({_clamped(left, operand, 1024)} * {_clamped(right, operand, 1024)})"
        if node.op in {"//", "%"}:
            return f"({left} {node.op} (({right} & 7) + 1))"
        if node.op == "<<":
            return f"(({left} & 1023) << ({right} & 15))"
        return f"({left} {node.op} {right})"
    if isinstance(node, Select):
        return f"({render_expr(node.then)} if {render_expr(node.condition)} else {render_expr(node.otherwise)})"
    if isinstance(node, Cast):
        operand = render_expr(node.operand)
        if node.operand.type == "f32":
            return f"vd.{node.type}({operand})" if node.type == "i32" else f"vd.u32(vd.i32({operand}) & 65535)"
        return f"vd.{node.type}({operand} & 65535)"
    if isinstance(node, Extremum):
        return f"vd.{node.op}({render_expr(node.left)}, {render_expr(node.right)})"
    if isinstance(node, Call):
        return f"{node.helper}({', '.join(render_expr(argument) for argument in node.arguments)})"
    raise TypeError(f"not an expression: {node!r}")


def _render_block(statements: tuple[Stmt, ...], indent: int) -> list[str]:
    pad = "    " * indent
    if not statements:
        return [f"{pad}pass"]
    lines: list[str] = []
    for statement in statements:
        if isinstance(statement, Assign):
            lines.append(
                f"{pad}{statement.name} = {_clamped(render_expr(statement.value), statement.type, 65536)}"
                if statement.type != "bool"
                else f"{pad}{statement.name} = {render_expr(statement.value)}"
            )
        elif isinstance(statement, Store):
            lines.append(f"{pad}{_OUTPUTS[statement.type]}[gid[0]] = {render_expr(statement.value)}")
        elif isinstance(statement, If):
            lines.append(f"{pad}if {render_expr(statement.condition)}:")
            lines.extend(_render_block(statement.body, indent + 1))
            if statement.orelse:
                lines.append(f"{pad}else:")
                lines.extend(_render_block(statement.orelse, indent + 1))
        elif isinstance(statement, For):
            count = "n" if statement.count is None else str(statement.count)
            lines.append(f"{pad}for {statement.variable} in range({count}):")
            lines.extend(_render_block(statement.body, indent + 1))
        else:
            lines.append(pad + type(statement).__name__.lower())
    return lines


def render(program: Program) -> str:
    """The program as a module whose kernel is `main`."""
    lines = ["from typing import Annotated", "", "import vernon_dsl as vd", ""]
    for helper in program.helpers:
        parameters = ", ".join(f"{var.name}: vd.{var.type}" for var in helper.parameters)
        lines += ["", "@vd.func", f"def {helper.name}({parameters}) -> vd.{helper.type}:"]
        if helper.guard is not None and helper.early is not None:
            lines += [f"    if {render_expr(helper.guard)}:", f"        return {render_expr(helper.early)}"]
        lines.append(f"    return {render_expr(helper.value)}")
    views = [f"    {_VIEWS[kind]}: vd.TensorView[vd.{kind}, (vd.dyn,), vd.read]," for kind in _NUMERIC]
    outputs = [f"    {_OUTPUTS[kind]}: vd.TensorView[vd.{kind}, (vd.dyn,), vd.write]," for kind in _NUMERIC]
    lines += [
        "",
        "",
        f"@vd.kernel(workgroup_size=({_WORKGROUP}, 1, 1))",
        "def main(",
        *views,
        *outputs,
        "    n: vd.i32,",
        '    gid: Annotated[vd.Vector[vd.u32, 3], vd.builtin("global_invocation_id")],',
        ") -> None:",
        "    lane = vd.i32(gid[0])",
    ]
    for kind in _NUMERIC:
        lines += [f"    {name} = {_VIEWS[kind]}[(lane + {offset}) & 7]" for offset, name in enumerate(_LOCALS[kind])]
    lines.append("    b0 = i0 < i1")
    lines += _render_block(program.body, 1)
    return "\n".join(lines) + "\n"


def check(program: Program, directory: Path, rewrites: Sequence[str] = ()) -> Failure | None:
    """How the program fails on the active backend, or None: its rejection, a reference error, or the first storage
    element where the backend, on the program or on its variant under one of `rewrites`, leaves the reference."""
    arguments = program.arguments()
    try:
        kernel = metamorphic.load_variant(ast.parse(render(program)), "main", directory)
        expected, mismatch = reference_mismatch(kernel, *arguments, grid=GRID)
    except (ReferenceUnsupported, ReferenceViolation) as error:
        return Failure("reference", f"{type(error).__name__}: {error}")
    except Exception as error:  # noqa: BLE001 - a defined program must compile and run; any error is the finding
        return Failure("rejected", f"{type(error).__name__}: {error}")
    if mismatch is not None:
        return Failure("mismatch", mismatch)
    for name in rewrites:
        variant = metamorphic.REWRITES[name](metamorphic.kernel_module(kernel))
        if variant is None:
            continue
        try:
            entry = metamorphic.load_variant(variant, "main", directory)
            rewritten, mismatch = reference_mismatch(
                entry, *arguments, *metamorphic.unused_arguments(variant, "main"), grid=GRID
            )
        except Exception as error:  # noqa: BLE001
            return Failure(f"{name} rejected", f"{type(error).__name__}: {error}")
        if mismatch is None:
            # The variant's own reference must agree with the program's, or the rewrite changed its meaning.
            mismatch = next(
                (
                    f"{storage} {found}"
                    for storage, values in expected.items()
                    if (found := first_mismatch(rewritten[storage], values)) is not None
                ),
                None,
            )
        if mismatch is not None:
            return Failure(f"{name} mismatch", mismatch)
    return None


Node = Union[Expr, Stmt, Helper, Program]


def size(node: Any) -> int:
    """The number of nodes in `node`, which every reduction step lowers."""
    if isinstance(node, tuple):
        return sum(size(item) for item in node)
    if not dataclasses.is_dataclass(node):
        return 0
    return 1 + sum(size(getattr(node, field.name)) for field in dataclasses.fields(node))


def _substitute(node: Any, name: str, value: Expr) -> Any:
    if isinstance(node, tuple):
        return tuple(_substitute(item, name, value) for item in node)
    if isinstance(node, Var) and node.name == name:
        return value
    if not dataclasses.is_dataclass(node):
        return node
    return dataclasses.replace(
        node, **{field.name: _substitute(getattr(node, field.name), name, value) for field in dataclasses.fields(node)}
    )


def _expr_edits(node: Expr) -> Iterator[Expr]:
    for field in dataclasses.fields(node):
        child = getattr(node, field.name)
        if isinstance(child, tuple):
            for index, item in enumerate(child):
                for edited in _expr_edits(item):
                    yield dataclasses.replace(node, **{field.name: (*child[:index], edited, *child[index + 1 :])})
        elif dataclasses.is_dataclass(child):
            if getattr(child, "type", None) == node.type and not isinstance(node, Load):
                yield child
            for edited in _expr_edits(child):
                yield dataclasses.replace(node, **{field.name: edited})
    if not isinstance(node, (Var, Const)):
        yield Const(False if node.type == "bool" else 0.0 if node.type == "f32" else 0, node.type)


def _block_edits(block: tuple[Stmt, ...]) -> Iterator[tuple[Stmt, ...]]:
    for index, statement in enumerate(block):
        before, after = block[:index], block[index + 1 :]
        yield before + after
        if isinstance(statement, If):
            yield before + statement.body + after
            yield before + statement.orelse + after
        if isinstance(statement, For):
            yield before + _substitute(statement.body, statement.variable, Const(0, "i32")) + after
    for index, statement in enumerate(block):
        before, after = block[:index], block[index + 1 :]
        for edited in _stmt_edits(statement):
            yield (*before, edited, *after)


def _stmt_edits(statement: Stmt) -> Iterator[Stmt]:
    for field in dataclasses.fields(statement):
        child = getattr(statement, field.name)
        if isinstance(child, tuple):
            for edited in _block_edits(child):
                yield dataclasses.replace(statement, **{field.name: edited})
        elif dataclasses.is_dataclass(child):
            for edited in _expr_edits(child):
                yield dataclasses.replace(statement, **{field.name: edited})


def _program_edits(program: Program) -> Iterator[Program]:
    rendered_body = render(dataclasses.replace(program, helpers=()))
    for index, helper in enumerate(program.helpers):
        if f"{helper.name}(" not in rendered_body:
            yield dataclasses.replace(program, helpers=program.helpers[:index] + program.helpers[index + 1 :])
    for edited in _block_edits(program.body):
        yield dataclasses.replace(program, body=edited)
    for index, helper in enumerate(program.helpers):
        variants: list[Helper] = []
        if helper.guard is not None:
            variants.append(dataclasses.replace(helper, guard=None, early=None))
            variants += [dataclasses.replace(helper, guard=guard) for guard in _expr_edits(helper.guard)]
        if helper.early is not None:
            variants += [dataclasses.replace(helper, early=early) for early in _expr_edits(helper.early)]
        variants += [dataclasses.replace(helper, value=value) for value in _expr_edits(helper.value)]
        for variant in variants:
            yield dataclasses.replace(
                program, helpers=(*program.helpers[:index], variant, *program.helpers[index + 1 :])
            )


def _exits_in_loops(block: tuple[Stmt, ...], in_loop: bool = False) -> bool:
    for statement in block:
        if isinstance(statement, (Break, Continue)) and not in_loop:
            return False
        if isinstance(statement, If) and not (
            _exits_in_loops(statement.body, in_loop) and _exits_in_loops(statement.orelse, in_loop)
        ):
            return False
        if isinstance(statement, For) and not _exits_in_loops(statement.body, True):
            return False
    return True


def reduce(program: Program, fails: Callable[[Program], bool]) -> Program:
    """A program on which `fails` still holds and no single edit (dropping a statement, helper or branch, inlining a
    branch or one loop iteration, or replacing an expression by a same-typed operand or zero) keeps it holding."""
    current = program
    while True:
        # Inlining a loop body may carry a `break` out of its loop; such a candidate is not a program.
        smaller = (
            candidate
            for candidate in _program_edits(current)
            if size(candidate) < size(current) and _exits_in_loops(candidate.body)
        )
        reduced = next((candidate for candidate in smaller if fails(candidate)), None)
        if reduced is None:
            return current
        current = reduced


_CONTRACTS: tuple[tuple[type, str], ...] = (
    (Binary, "LANG-SCALAR-003"),
    (Cast, "LANG-SCALAR-002"),
    (Select, "LANG-CONTROL-002"),
    (If, "LANG-CONTROL-001"),
    (For, "LANG-CONTROL-003"),
    (Break, "LANG-CONTROL-004"),
    (Continue, "LANG-CONTROL-004"),
    (Return, "LANG-CONTROL-004"),
    (Call, "LANG-HELPER-001"),
    (Extremum, "LANG-MATH-001"),
)


def _kinds(node: Any) -> Iterator[type]:
    if isinstance(node, tuple):
        for item in node:
            yield from _kinds(item)
    elif dataclasses.is_dataclass(node):
        yield type(node)
        for field in dataclasses.fields(node):
            yield from _kinds(getattr(node, field.name))


def contract_ids(program: Program) -> frozenset[str]:
    """The contract IDs whose constructs the program uses."""
    kinds = set(_kinds(program))
    return frozenset({"LANG-VIEW-006", "LANG-DISPATCH-001"} | {cid for kind, cid in _CONTRACTS if kind in kinds})


def regression_source(program: Program, failure: Failure, seed: int) -> str:
    """A `python/tests/regressions/` module reproducing `failure`."""
    detail = (failure.detail.splitlines() or [""])[0].replace("\\", "/").replace('"""', "'''")
    arrays = [f"np.array({list(values)!r}, np.{np.dtype(_DTYPES[kind]).name})" for kind, values in program.inputs]
    arrays += [f"np.zeros({LANES}, np.{np.dtype(_DTYPES[kind]).name})" for kind in _NUMERIC]
    kernel = render(program).replace(
        "import vernon_dsl as vd\n", "import numpy as np\nimport vernon_dsl as vd\n\nfrom . import Regression\n", 1
    )
    return (
        f'"""Reduced from generated program {seed}, which failed with {failure.kind}: {detail}"""\n\n'
        + kernel
        + "\n\nREGRESSIONS = (\n    Regression(\n        main,\n"
        + f"        frozenset({sorted(contract_ids(program))!r}),\n        {GRID!r},\n"
        + f"        ({', '.join(arrays)}, {program.n}),\n    ),\n)\n"
    )


def _main(argv: Sequence[str] | None = None) -> int:
    import vernon_dsl as vd

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="first seed")
    parser.add_argument("--count", type=int, default=100, help="programs to run")
    parser.add_argument("--arch", default="cpu", help="backend, as a `vernon_dsl` architecture name")
    parser.add_argument("--rewrites", action="store_true", help="also run every dispatchable metamorphic variant")
    parser.add_argument("--regressions", type=Path, help="directory to write reduced failures into")
    options = parser.parse_args(argv)
    vd.init(arch=getattr(vd, options.arch))
    rewrites = tuple(metamorphic.DISPATCHABLE) if options.rewrites else ()
    failures = 0
    with tempfile.TemporaryDirectory() as directory:
        for seed in range(options.seed, options.seed + options.count):
            program = generate(seed)
            failure = check(program, Path(directory), rewrites)
            if failure is None:
                continue
            failures += 1
            kind = failure.kind

            def same(candidate: Program, kind: str = kind) -> bool:
                found = check(candidate, Path(directory), rewrites)
                return found is not None and found.kind == kind

            reduced = reduce(program, same)
            print(f"seed {seed}: {failure.kind}: {failure.detail}\n{render(reduced)}", flush=True)
            if options.regressions is not None:
                path = options.regressions / f"generated_{seed}.py"
                path.write_text(regression_source(reduced, check(reduced, Path(directory), rewrites) or failure, seed))
    print(f"{options.count - failures} of {options.count} programs passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_main())
