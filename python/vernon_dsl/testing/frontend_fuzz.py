"""Mutated DSL sources and the oracle that judges how the compiler takes them
([`plans/compiler_correctness.md`](../../../plans/compiler_correctness.md) Phase 7).

`mutate(sources, seed)` takes one of `sources` and applies a few random edits to its syntax tree: replacing,
splicing, deleting or duplicating expressions and statements, swapping operators, and rewriting parameters,
annotations and decorators. Only sources Python itself compiles are produced, since anything else fails at import,
before the DSL sees it. `finding(source, filename)` compiles a source and validates its MLIR: success and located
diagnostics are the only acceptable outcomes, so any other exception, or a native diagnostic without a source
position, is a finding. `reduce_source` shrinks a source while it keeps its finding.

Run `python -m vernon_dsl.testing.frontend_fuzz --count N [--corpus PATH ...]` for a long run.
"""

from __future__ import annotations

import argparse
import ast
import copy
import re
import sys
import tempfile
import traceback
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vernon_dsl.language.ast_utils import dotted_name

_NAMES = ("vd", "range", "len", "min", "abs", "print", "object", "self", "undefined", "i32", "u32", "f32", "bool")
_DECORATORS = ("kernel", "func", "vertex", "fragment", "struct", "params", "module", "program")
_CONSTANTS = (0, 1, -1, 3, 2**31, 2**32, -(2**63), 2**70, 0.5, -0.0, 1e300, 1e309, True, False, None, "x", b"x", ...)
_BINARY = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.LShift, ast.RShift, ast.BitOr,
           ast.BitXor, ast.BitAnd, ast.MatMult)  # fmt: skip
_COMPARE = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn)
_UNARY = (ast.UAdd, ast.USub, ast.Not, ast.Invert)
_NATIVE = re.compile(r"^(?P<file>.+):\d+:\d+: (error|warning|note): ")


@dataclass(frozen=True)
class Finding:
    # The exception type and the innermost DSL frame raising it: what a reduction must keep.
    signature: str
    detail: str


def _accepted(tree: ast.Module) -> str | None:
    try:
        source = ast.unparse(ast.fix_missing_locations(tree))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(source, "<fuzz>", "exec")
    except (SyntaxError, ValueError, RecursionError, TypeError, AttributeError):
        return None
    return source


def _expressions(tree: ast.AST) -> list[ast.expr]:
    return [node for node in ast.walk(tree) if isinstance(node, ast.expr)]


def _bodies(tree: ast.AST) -> list[list[ast.stmt]]:
    return [
        body
        for node in ast.walk(tree)
        for field in ("body", "orelse", "finalbody")
        if isinstance(body := getattr(node, field, None), list) and body and isinstance(body[0], ast.stmt)
    ]


class _Mutator:
    def __init__(self, seed: int, donors: Sequence[ast.Module]) -> None:
        self.random = np.random.default_rng(seed)
        self.donors = donors

    def pick(self, options: Sequence[object]) -> object:
        return options[int(self.random.integers(len(options)))]

    def name(self, tree: ast.AST) -> str:
        names = sorted({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} | set(_NAMES))
        return str(self.pick(names))

    def donor_expression(self, tree: ast.AST) -> ast.expr:
        # Half from the source itself, whose names are in scope; half spliced from another.
        donor = tree if self.random.random() < 0.5 else self.pick(self.donors)
        expressions = [node for node in _expressions(donor) if not isinstance(getattr(node, "ctx", None), ast.Store)]
        return copy.deepcopy(self.pick(expressions)) if expressions else ast.Constant(0)

    def expression(self, tree: ast.AST, depth: int = 2) -> ast.expr:
        # Mostly expressions that already type somewhere, so a source gets past name and type resolution.
        roll = self.random.random()
        if roll < 0.45:
            return self.donor_expression(tree)
        if roll < 0.6:
            return ast.Constant(self.pick((0, 1, -1, 2, 0.5, True)))
        leaf = depth == 0 or self.random.random() < 0.3
        choice = int(self.random.integers(2 if leaf else 13))
        sub = (lambda: self.expression(tree, depth - 1)) if not leaf else (lambda: ast.Constant(0))
        options: list[Callable[[], ast.expr]] = [
            lambda: ast.Constant(self.pick(_CONSTANTS)),
            lambda: ast.Name(self.name(tree), ast.Load()),
            lambda: ast.Attribute(ast.Name("vd", ast.Load()), self.name(tree), ast.Load()),
            lambda: ast.Call(sub(), [sub() for _ in range(int(self.random.integers(4)))], []),
            lambda: ast.Subscript(sub(), self.pick((sub, lambda: ast.Slice(sub(), sub())))(), ast.Load()),
            lambda: ast.Tuple([sub() for _ in range(int(self.random.integers(4)))], ast.Load()),
            lambda: ast.List([sub(), sub()], ast.Load()),
            lambda: ast.BinOp(sub(), self.pick(_BINARY)(), sub()),
            lambda: ast.Compare(sub(), [self.pick(_COMPARE)()], [sub()]),
            lambda: ast.BoolOp(self.pick((ast.And, ast.Or))(), [sub(), sub()]),
            lambda: ast.IfExp(sub(), sub(), sub()),
            lambda: ast.Lambda(ast.arguments([], [ast.arg("q")], None, [], [], None, []), sub()),
            lambda: ast.ListComp(sub(), [ast.comprehension(ast.Name("q", ast.Store()), sub(), [], 0)]),
        ]
        return options[choice]()

    def statement(self, tree: ast.AST) -> ast.stmt:
        target = ast.Name(self.name(tree), ast.Store())
        options: list[Callable[[], ast.stmt]] = [
            ast.Pass,
            ast.Break,
            ast.Continue,
            lambda: ast.Return(self.pick((None, self.expression(tree)))),
            lambda: ast.Assign([target], self.expression(tree)),
            lambda: ast.AugAssign(target, self.pick(_BINARY)(), self.expression(tree)),
            lambda: ast.AnnAssign(target, self.expression(tree), self.expression(tree), 1),
            lambda: ast.Expr(self.expression(tree)),
            lambda: ast.If(self.expression(tree), [ast.Pass()], []),
            lambda: ast.While(self.expression(tree), [ast.Break()], []),
            lambda: ast.For(target, self.expression(tree), [ast.Pass()], []),
            lambda: ast.Assert(self.expression(tree)),
            lambda: ast.Raise(self.expression(tree)),
            lambda: ast.Delete([target]),
            lambda: ast.Global([self.name(tree)]),
            lambda: ast.Import([ast.alias("math")]),
            lambda: ast.With([ast.withitem(self.expression(tree))], [ast.Pass()]),
            lambda: ast.Try([ast.Pass()], [ast.ExceptHandler(None, None, [ast.Pass()])], [], []),
            lambda: ast.FunctionDef("inner", ast.arguments([], [], None, [], [], None, []), [ast.Pass()], []),
        ]
        return self.pick(options)()

    def edit(self, tree: ast.Module) -> None:
        choice = self.random.random()
        expressions = [node for node in _expressions(tree) if not isinstance(getattr(node, "ctx", None), ast.Store)]
        functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        bodies = [body for function in functions for body in _bodies(function)]
        if choice < 0.45 and expressions:
            node = self.pick(expressions)
            replacement = self.expression(tree)
            # Replacing a node's contents in place keeps every parent pointing at it.
            node.__class__ = replacement.__class__
            node.__dict__.clear()
            node.__dict__.update(replacement.__dict__)
        elif choice < 0.6 and bodies:
            body = self.pick(bodies)
            body.insert(int(self.random.integers(len(body) + 1)), self.statement(tree))
        elif choice < 0.72 and bodies:
            body = self.pick(bodies)
            index = int(self.random.integers(len(body)))
            if self.random.random() < 0.5:
                body.insert(int(self.random.integers(len(body) + 1)), copy.deepcopy(body[index]))
            elif len(body) > 1:
                del body[index]
        elif choice < 0.86:
            nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.BinOp, ast.AugAssign, ast.Compare,
                                                                         ast.UnaryOp, ast.BoolOp))]  # fmt: skip
            if nodes:
                node = self.pick(nodes)
                if isinstance(node, (ast.BinOp, ast.AugAssign)):
                    node.op = self.pick(_BINARY)()
                elif isinstance(node, ast.Compare):
                    node.ops = [self.pick(_COMPARE)() for _ in node.ops]
                elif isinstance(node, ast.UnaryOp):
                    node.op = self.pick(_UNARY)()
                else:
                    node.op = self.pick((ast.And, ast.Or))()
        elif choice < 0.94 and functions:
            arguments = self.pick(functions).args
            parameters = arguments.args
            action = int(self.random.integers(5))
            if action == 0 and parameters:
                del parameters[int(self.random.integers(len(parameters)))]
            elif action == 1:
                parameters.append(ast.arg(self.name(tree), self.pick((None, self.expression(tree)))))
            elif action == 2 and parameters:
                self.pick(parameters).annotation = self.expression(tree)
            elif action == 3:
                arguments.vararg = ast.arg("rest", None)
            else:
                arguments.kwarg = ast.arg("options", None)
        elif functions:
            function = self.pick(functions)
            action = int(self.random.integers(3))
            if action == 0 and function.decorator_list:
                del function.decorator_list[int(self.random.integers(len(function.decorator_list)))]
            elif action == 1:
                function.returns = self.expression(tree)
            else:
                decorator = ast.Attribute(ast.Name("vd", ast.Load()), str(self.pick(_DECORATORS)), ast.Load())
                keywords = [ast.keyword(self.pick(("workgroup_size", "shared", "x")), self.expression(tree))]
                function.decorator_list = [self.pick((decorator, ast.Call(decorator, [], keywords)))]


def _parse(source: str) -> ast.Module | None:
    try:
        return ast.parse(source)
    except SyntaxError:
        return None


def mutate(sources: Sequence[str], seed: int) -> str:
    """A source Python compiles, made by a few random edits of one of `sources`; the same seed yields the same one."""
    trees = [tree for source in sources if (tree := _parse(source)) is not None]
    # Snippets without a function (type expressions) only donate expressions.
    targets = [tree for tree in trees if any(isinstance(node, ast.FunctionDef) for node in tree.body)]
    mutator = _Mutator(seed, trees)
    while True:
        tree = copy.deepcopy(mutator.pick(targets))
        for _ in range(1 if mutator.random.random() < 0.7 else 2):
            mutator.edit(tree)
        if (source := _accepted(tree)) is not None:
            return source


def _is_host(tree: ast.Module) -> bool:
    return any(
        (dotted_name(decorator.func if isinstance(decorator, ast.Call) else decorator) or "").split(".")[-1] == "host"
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        for decorator in node.decorator_list
    )


def finding(source: str, path: Path) -> Finding | None:
    """How compiling `source`, written to `path`, goes wrong, or None when it yields a program or located
    diagnostics. A device module's MLIR is validated natively; a host module is lowered to an object, so the native
    LLVM compile checks the IR the Python emitter wrote."""
    from vernon_dsl import CompileError, _native, compile_source
    from vernon_dsl.hostlang.aot import compile_host

    path.write_text(source, encoding="utf-8")
    host = _is_host(ast.parse(source))
    try:
        if host:
            compile_host(path)
            return None
        mlir = compile_source(source, str(path))
    except CompileError as error:
        lines = source.count("\n") + 1
        if Path(error.location.filename).resolve() != path.resolve() or not 1 <= error.location.line <= lines:
            return Finding("CompileError location", f"{error.location} is outside {path} ({lines} lines)")
        return None
    except Exception as error:  # noqa: BLE001 - the finding is any error that is not a diagnostic
        frames = [frame for frame in traceback.extract_tb(error.__traceback__) if "vernon_dsl" in frame.filename]
        where = f"{Path(frames[-1].filename).name}:{frames[-1].name}" if frames else "?"
        return Finding(f"{type(error).__name__} in {where}", "".join(traceback.format_exception(error)))
    result = _native.Compiler().analyze_program_result(mlir)
    unlocated = [
        line
        for line in result.diagnostics.splitlines()
        if line and ((match := _NATIVE.match(line)) is None or Path(match["file"]) != path)
    ]
    if not result.ok and unlocated:
        return Finding("native diagnostic outside the source", unlocated[0])
    return None


def _reductions(tree: ast.Module) -> Iterator[ast.Module]:
    for body_index, _ in enumerate(_bodies(tree)):
        for index in range(len(_bodies(tree)[body_index])):
            candidate = copy.deepcopy(tree)
            body = _bodies(candidate)[body_index]
            if len(body) > 1:
                del body[index]
            elif isinstance(body[index], ast.Pass):
                continue
            else:
                body[index] = ast.Pass()
            yield candidate
    for index, node in enumerate(_expressions(tree)):
        if isinstance(node, ast.Constant) or isinstance(getattr(node, "ctx", None), ast.Store):
            continue
        for replacement in [*(child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)), None]:
            candidate = copy.deepcopy(tree)
            target = _expressions(candidate)[index]
            new = ast.Constant(0) if replacement is None else copy.deepcopy(replacement)
            target.__class__ = new.__class__
            target.__dict__.clear()
            target.__dict__.update(new.__dict__)
            yield candidate


def reduce_source(source: str, keeps: Callable[[str], bool]) -> str:
    """A source on which `keeps` holds from which no single statement removal or expression simplification (to a
    child or to `0`) keeps it holding."""
    current = source
    while True:
        tree = ast.parse(current)
        smaller = (text for candidate in _reductions(tree) if (text := _accepted(candidate)) is not None)
        reduced = next((text for text in smaller if len(text) < len(current) and keeps(text)), None)
        if reduced is None:
            return current
        current = reduced


def _corpus(paths: Sequence[Path]) -> list[str]:
    from . import generator

    sources = [generator.render(generator.generate(seed)) for seed in range(50)]
    for path in paths:
        files = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        sources += [file.read_text(encoding="utf-8") for file in files]
    return sources


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="first seed")
    parser.add_argument("--count", type=int, default=1000, help="sources to compile")
    parser.add_argument("--corpus", type=Path, nargs="*", default=(), help="files or directories of seed sources")
    options = parser.parse_args(argv)
    sources = _corpus(options.corpus)
    signatures: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "fuzz.py"
        for seed in range(options.seed, options.seed + options.count):
            source = mutate(sources, seed)
            found = finding(source, path)
            if found is None or found.signature in signatures:
                continue
            signatures[found.signature] = seed

            def keeps(text: str, signature: str = found.signature) -> bool:
                again = finding(text, path)
                return again is not None and again.signature == signature

            reduced = reduce_source(source, keeps)
            print(f"seed {seed}: {found.signature}\n{found.detail}\n{reduced}\n", flush=True)
    print(f"{options.count} sources, {len(signatures)} distinct findings")
    return 1 if signatures else 0


if __name__ == "__main__":
    sys.exit(_main())
