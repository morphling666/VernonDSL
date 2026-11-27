"""Semantics-preserving rewrites of DSL source, for metamorphic testing
([`plans/compiler_correctness.md`](../../../plans/compiler_correctness.md) Phase 3).

A rewrite takes a module's syntax tree and returns a new tree whose device functions mean exactly what the
originals mean, or None when no site in the module qualifies. A kernel rewritten this way must produce the
original's results on every backend, and a rejected source must keep its diagnostic and the construct it points at.

Each rewrite applies only where the contract makes it an identity:
- a variable first bound inside a block is unknown after it, so a statement is only wrapped when no name it newly
  binds is read later;
- a value typed by its literals alone takes its type from where it is stored, so such values never move into a
  temporary or a helper;
- statements only swap when neither reads what the other binds and neither has an effect.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import itertools
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from ..source_files import parsed_source

Rewrite = Callable[[ast.Module], ast.Module | None]

_DEVICE_DECORATORS = frozenset({"kernel", "func", "vertex", "fragment", "compute"})
_ENTRY_DECORATORS = frozenset({"kernel", "vertex", "fragment", "compute"})
_BARRIERS = frozenset({"workgroup_barrier", "storage_barrier"})
# Calls that must stay in their function: allocation, compile-time loops, assertions valid only in compute entries,
# and fragment control.
_PINNED = frozenset({"workgroup_storage", "static", "discard", "workgroup_uniform"})
_EFFECTS = frozenset(
    {
        "atomic_add",
        "atomic_min",
        "atomic_max",
        "atomic_exchange",
        "atomic_compare_exchange",
        "scatter",
        *_BARRIERS,
        *_PINNED,
    }
)
_INVOCATION_BUILTINS = frozenset({"global_invocation_id", "local_invocation_id", "workgroup_id"})
_SAMPLING = frozenset({"Texture", "Sampler"})
_UNUSED_SCALAR = "metamorphic_unused_scalar"
_UNUSED_VIEW = "metamorphic_unused_view"


def kernel_module(kernel: Any) -> ast.Module:
    """The kernel's file reduced to the kernel and the top-level imports and definitions it reaches."""
    tree = copy.deepcopy(parsed_source(kernel._file).tree)
    return _reachable(tree, kernel.__name__)


def load_variant(module: ast.Module, entry: str, directory: Path) -> Any:
    """Writes `module` into `directory` as a fresh module file, imports it, and returns its `entry`."""
    name = f"metamorphic_variant_{next(_modules)}"
    path = directory / f"{name}.py"
    path.write_text(ast.unparse(ast.fix_missing_locations(module)) + "\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    # Struct declarations resolve their annotations through the module registered under its name.
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return getattr(loaded, entry)


def unused_arguments(module: ast.Module, entry: str) -> tuple[Any, ...]:
    """Arguments for the parameters `add_unused_values` gave `entry`, in order; empty when it added none."""
    function = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == entry)
    values = {_UNUSED_SCALAR: np.float32(0.0), _UNUSED_VIEW: np.zeros(1, np.float32)}
    return tuple(values[argument.arg] for argument in function.args.args if argument.arg in values)


def compose(*rewrites: Rewrite) -> Rewrite:
    """Applies `rewrites` in order, skipping those with no site; None only when none applies."""

    def composed(module: ast.Module) -> ast.Module | None:
        changed = False
        for rewrite in rewrites:
            result = rewrite(module)
            if result is not None:
                module, changed = result, True
        return module if changed else None

    return composed


def hoist_store_values(module: ast.Module) -> ast.Module | None:
    """`view[i] = value` becomes `t = value; view[i] = t`. Python evaluates the value before the index, so the
    order of effects is unchanged."""
    module = copy.deepcopy(module)
    names = _fresh(module, "metamorphic_value")
    changed = False
    for function in _device_functions(module):
        for body in _blocks(function):
            rewritten: list[ast.stmt] = []
            for statement in body:
                if (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Subscript)
                    and not _literal_typed(statement.value)
                ):
                    name = next(names)
                    rewritten.append(ast.Assign([ast.Name(name, ast.Store())], statement.value))
                    statement.value = ast.Name(name, ast.Load())
                    changed = True
                rewritten.append(statement)
            body[:] = rewritten
    return module if changed else None


def swap_independent_assignments(module: ast.Module) -> ast.Module | None:
    """Swaps adjacent `a = x` and `b = y` when neither reads what the other binds and neither has an effect."""
    module = copy.deepcopy(module)
    helpers = _function_names(module)
    changed = False
    for function in _device_functions(module):
        for body in _blocks(function):
            index = 0
            while index + 1 < len(body):
                first, second = body[index], body[index + 1]
                if _independent(first, second, helpers):
                    body[index], body[index + 1] = second, first
                    changed = True
                    index += 2
                else:
                    index += 1
    return module if changed else None


def extract_helpers(module: ast.Module) -> ast.Module | None:
    """Moves the value of each top-level assignment or return into a new generic helper that takes the local
    variables it reads, which exercises helper specialization. The helper keeps the enclosing helper's decorator, so
    a shared function stays callable from the host. Values computed from a texture or sampler stay: implicit
    sampling must name an entry's own parameters."""
    module = copy.deepcopy(module)
    dsl = _dsl(module)
    if dsl is None:
        return None
    names = _fresh(module, "metamorphic_helper")
    changed = False
    for function in list(_device_functions(module)):
        local = set(_parameters(function)) | _bound(function.body)
        sampling = {argument.arg for argument in function.args.args if _mentions(argument.annotation, _SAMPLING)}
        pinned = _static_loop_targets(function) | _derived(function, sampling)
        decorator = next(
            (copy.deepcopy(item) for item in function.decorator_list if _callee(item) == "func"), dsl("func")
        )
        created: list[ast.FunctionDef] = []
        for statement in function.body:
            if not isinstance(statement, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Return)):
                continue
            value = statement.value
            if value is None or _literal_typed(value) or not _movable(value):
                continue
            free = [name for name in _loaded(value) if name in local]
            if not free or pinned.intersection(free):
                continue
            name = next(names)
            created.append(
                ast.FunctionDef(
                    name=name,
                    args=ast.arguments(
                        posonlyargs=[], args=[ast.arg(arg) for arg in free], kwonlyargs=[], kw_defaults=[], defaults=[]
                    ),
                    body=[ast.Return(value)],
                    decorator_list=[copy.deepcopy(decorator)],
                    returns=None,
                    type_params=[],
                )
            )
            statement.value = ast.Call(ast.Name(name, ast.Load()), [ast.Name(item, ast.Load()) for item in free], [])
        if created:
            position = module.body.index(function)
            module.body[position:position] = created
            changed = True
    return module if changed else None


def guard_with_false_return(module: ast.Module) -> ast.Module | None:
    """Starts each device function with `if <never true>: return ...`, a runtime condition the compiler cannot
    decide from the source alone."""
    module = copy.deepcopy(module)
    changed = False
    for function in _device_functions(module):
        condition = _never_true(function)
        early = _early_return(function)
        if condition is None or early is None:
            continue
        start = 1 if function.body and _docstring(function.body[0]) else 0
        function.body.insert(start, ast.If(condition, [early], []))
        changed = True
    return module if changed else None


def wrap_in_true_branch(module: ast.Module) -> ast.Module | None:
    """Wraps each top-level statement that may move into a block in `if True:`."""
    return _wrap(module, lambda statement, _: ast.If(ast.Constant(True), [statement], []))


def wrap_in_single_iteration_loop(module: ast.Module) -> ast.Module | None:
    """Wraps each top-level statement that may move into a block in `for _ in range(1):`. A top-level `break` or
    `continue` belongs to a loop inside the statement, so the new loop never captures one."""
    module_names = _fresh(module, "metamorphic_once")
    return _wrap(
        module,
        lambda statement, _: ast.For(
            ast.Name(next(module_names), ast.Store()),
            ast.Call(ast.Name("range", ast.Load()), [ast.Constant(1)], []),
            [statement],
            [],
        ),
    )


def add_unused_values(module: ast.Module) -> ast.Module | None:
    """Gives each compute kernel an unused f32 parameter and an unused read-only TensorView, after its other
    arguments; `unused_arguments` supplies them."""
    dsl = _dsl(module)
    if dsl is None:
        return None

    def parameters() -> list[ast.arg]:
        view = ast.Subscript(
            dsl("TensorView"),
            ast.Tuple([dsl("f32"), ast.Tuple([dsl("dyn")], ast.Load()), dsl("read")], ast.Load()),
            ast.Load(),
        )
        return [ast.arg(_UNUSED_SCALAR, dsl("f32")), ast.arg(_UNUSED_VIEW, view)]

    return _add_parameters(module, {"kernel"}, parameters)


def add_unused_resources(module: ast.Module) -> ast.Module | None:
    """Gives every entry point an unused sampled 2D texture and an unused Sampler."""
    dsl = _dsl(module)
    if dsl is None:
        return None

    def parameters() -> list[ast.arg]:
        texture = ast.Subscript(dsl("Texture"), ast.Tuple([ast.Constant("2d"), dsl("f32")], ast.Load()), ast.Load())
        return [ast.arg("metamorphic_unused_texture", texture), ast.arg("metamorphic_unused_sampler", dsl("Sampler"))]

    return _add_parameters(module, _ENTRY_DECORATORS, parameters)


REWRITES: dict[str, Rewrite] = {
    "hoist_store_values": hoist_store_values,
    "swap_independent_assignments": swap_independent_assignments,
    "extract_helpers": extract_helpers,
    "guard_with_false_return": guard_with_false_return,
    "wrap_in_true_branch": wrap_in_true_branch,
    "wrap_in_single_iteration_loop": wrap_in_single_iteration_loop,
    "add_unused_values": add_unused_values,
    "add_unused_resources": add_unused_resources,
}
# The rewrites whose variants a dispatch can still run: a texture or sampler parameter needs a graphics binding.
DISPATCHABLE: dict[str, Rewrite] = {
    name: rewrite for name, rewrite in REWRITES.items() if name != "add_unused_resources"
}

_modules = itertools.count()


def _reachable(module: ast.Module, entry: str) -> ast.Module:
    definitions: dict[str, list[ast.stmt]] = {}
    always: list[ast.stmt] = []
    for statement in module.body:
        for name in _top_level_names(statement):
            definitions.setdefault(name, []).append(statement)
        if isinstance(statement, ast.ImportFrom) and (
            statement.module == "__future__" or any(alias.name == "*" for alias in statement.names)
        ):
            always.append(statement)
    kept: set[int] = {id(statement) for statement in always}
    pending = [entry]
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for statement in definitions.get(name, ()):
            if id(statement) not in kept:
                kept.add(id(statement))
                pending.extend(_loaded(statement))
    if entry not in seen or entry not in definitions:
        raise ValueError(f"{entry!r} is not a top-level definition of its file")
    return ast.Module([statement for statement in module.body if id(statement) in kept], type_ignores=[])


def _top_level_names(statement: ast.stmt) -> list[str]:
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [statement.name]
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return [(alias.asname or alias.name).split(".")[0] for alias in statement.names if alias.name != "*"]
    if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        return [node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)]
    return []


def _fresh(module: ast.Module, prefix: str) -> Iterable[str]:
    taken = {node.id for node in ast.walk(module) if isinstance(node, ast.Name)} | _function_names(module)
    return (name for index in itertools.count() if (name := f"{prefix}_{index}") not in taken)


def _dsl(module: ast.Module) -> Callable[[str], ast.expr] | None:
    """Spells a `vernon_dsl` export the way the module imports the package, or None when it does not."""
    for statement in module.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                if alias.name == "vernon_dsl":
                    base = alias.asname or alias.name
                    return lambda name: ast.Attribute(ast.Name(base, ast.Load()), name, ast.Load())
    for statement in module.body:
        if isinstance(statement, ast.ImportFrom) and statement.module == "vernon_dsl":
            if any(alias.name == "*" for alias in statement.names):
                return lambda name: ast.Name(name, ast.Load())
    return None


def _callee(node: ast.expr) -> str:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def _decorators(function: ast.FunctionDef) -> set[str]:
    return {_callee(decorator) for decorator in function.decorator_list}


def _device_functions(module: ast.Module) -> list[ast.FunctionDef]:
    return [
        node for node in module.body if isinstance(node, ast.FunctionDef) and _decorators(node) & _DEVICE_DECORATORS
    ]


def _function_names(module: ast.Module) -> set[str]:
    return {node.name for node in module.body if isinstance(node, ast.FunctionDef)}


def _blocks(function: ast.FunctionDef) -> Iterable[list[ast.stmt]]:
    """Every statement list of `function`, outermost first."""
    pending = [function.body]
    while pending:
        body = pending.pop(0)
        yield body
        for statement in body:
            for field in ("body", "orelse"):
                nested = getattr(statement, field, None)
                if isinstance(nested, list) and nested and isinstance(nested[0], ast.stmt):
                    pending.append(nested)


def _parameters(function: ast.FunctionDef) -> list[str]:
    return [argument.arg for argument in (*function.args.posonlyargs, *function.args.args)]


def _loaded(node: ast.AST | list[ast.stmt]) -> list[str]:
    nodes = node if isinstance(node, list) else [node]
    names: dict[str, None] = {}
    for item in nodes:
        for child in ast.walk(item):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                names[child.id] = None
    return list(names)


def _bound(statements: Iterable[ast.stmt]) -> set[str]:
    return {
        child.id
        for statement in statements
        for child in ast.walk(statement)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
    }


def _static_loop_targets(function: ast.FunctionDef) -> set[str]:
    return {
        child.id
        for node in ast.walk(function)
        if isinstance(node, ast.For) and _callee(node.iter) == "static"
        for child in ast.walk(node.target)
        if isinstance(child, ast.Name)
    }


def _mentions(annotation: ast.expr | None, names: frozenset[str]) -> bool:
    return annotation is not None and any(
        _callee(node) in names for node in ast.walk(annotation) if isinstance(node, (ast.Name, ast.Attribute))
    )


def _derived(function: ast.FunctionDef, seeds: set[str]) -> set[str]:
    """`seeds` and every variable assigned from one of them."""
    derived = set(seeds)
    assignments = [
        node for node in ast.walk(function) if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For))
    ]
    while True:
        grown = set(derived)
        for node in assignments:
            source = node.iter if isinstance(node, ast.For) else node.value
            if source is not None and derived.intersection(_loaded(source)):
                targets = [node.target] if not isinstance(node, ast.Assign) else node.targets
                grown |= _bound_names(targets)
        if grown == derived:
            return derived
        derived = grown


def _bound_names(targets: Iterable[ast.expr]) -> set[str]:
    return {
        node.id
        for target in targets
        for node in ast.walk(target)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


def _calls(node: ast.AST) -> Iterable[ast.Call]:
    return (child for child in ast.walk(node) if isinstance(child, ast.Call))


def _movable(value: ast.expr) -> bool:
    if any(isinstance(child, (ast.Lambda, ast.NamedExpr, ast.comprehension)) for child in ast.walk(value)):
        return False
    # A call with no arguments reads stage or invocation state, which may only be read in the entry point.
    return not any(_callee(call) in _PINNED or not (call.args or call.keywords) for call in _calls(value))


def _effect_free(value: ast.expr, helpers: set[str]) -> bool:
    return not any(
        _callee(call) in _EFFECTS or _callee(call) in helpers or not (call.args or call.keywords)
        for call in _calls(value)
    )


def _independent(first: ast.stmt, second: ast.stmt, helpers: set[str]) -> bool:
    pair = (first, second)
    if not all(
        isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name)
        for statement in pair
    ):
        return False
    first_target = first.targets[0].id  # type: ignore[attr-defined]
    second_target = second.targets[0].id  # type: ignore[attr-defined]
    return (
        first_target != second_target
        and first_target not in _loaded(second.value)  # type: ignore[attr-defined]
        and second_target not in _loaded(first.value)  # type: ignore[attr-defined]
        and all(_effect_free(statement.value, helpers) for statement in pair)  # type: ignore[attr-defined]
    )


def _literal_typed(value: ast.expr) -> bool:
    """Whether only literals decide the value's type, so its type comes from the context it is used in."""
    if isinstance(value, ast.Constant):
        return True
    if isinstance(value, ast.UnaryOp):
        return _literal_typed(value.operand)
    if isinstance(value, ast.BinOp):
        return _literal_typed(value.left) and _literal_typed(value.right)
    if isinstance(value, ast.IfExp):
        return _literal_typed(value.body) and _literal_typed(value.orelse)
    return False


def _docstring(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)


def _wrap(module: ast.Module, wrap: Callable[[ast.stmt, int], ast.stmt]) -> ast.Module | None:
    module = copy.deepcopy(module)
    changed = False
    for function in _device_functions(module):
        body = function.body
        # A name bound inside a block is unknown after it, so only top-level assignments make names visible.
        visible = set(_parameters(function))
        # Returning on every path is checked without folding constant conditions, so a value-returning function
        # keeps its final statement at the top level.
        last = len(body) - 1 if _returns_value(function) else len(body)
        rewritten: list[ast.stmt] = []
        for index, statement in enumerate(body):
            newly_bound = _bound([statement]) - visible
            movable = (
                index != last
                and not (isinstance(statement, (ast.Return, ast.AnnAssign)) or _docstring(statement))
                and not newly_bound.intersection(_loaded(body[index + 1 :]))
            )
            if isinstance(statement, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                visible |= _bound_names(statement.targets if isinstance(statement, ast.Assign) else [statement.target])
            if movable:
                rewritten.append(wrap(statement, index))
                changed = True
            else:
                rewritten.append(statement)
        function.body = rewritten
    return module if changed else None


def _annotation_name(annotation: ast.expr | None) -> str:
    if isinstance(annotation, ast.Subscript):
        return _callee(annotation.value)
    return _callee(annotation) if annotation is not None else ""


def _builtin(annotation: ast.expr | None) -> str | None:
    """The builtin an `Annotated[..., builtin("name")]` parameter receives."""
    if not (isinstance(annotation, ast.Subscript) and _callee(annotation.value) == "Annotated"):
        return None
    for call in _calls(annotation):
        if _callee(call) == "builtin" and call.args and isinstance(call.args[0], ast.Constant):
            return str(call.args[0].value)
    return None


def _indexable_builtin(annotation: ast.expr | None) -> bool:
    if not (isinstance(annotation, ast.Subscript) and isinstance(annotation.slice, ast.Tuple)):
        return False
    received = annotation.slice.elts[0]
    return isinstance(received, ast.Subscript) and _callee(received.value) in {"Vector", "Tensor"}


def _dynamic_first_extent(annotation: ast.expr | None) -> bool:
    if not (isinstance(annotation, ast.Subscript) and _callee(annotation.value) == "TensorView"):
        return False
    arguments = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else []
    return (
        len(arguments) > 1
        and isinstance(arguments[1], ast.Tuple)
        and bool(arguments[1].elts)
        and _callee(arguments[1].elts[0]) == "dyn"
    )


def _never_true(function: ast.FunctionDef) -> ast.expr | None:
    """A condition that is false for every invocation but that only the runtime decides. A function with a barrier
    takes it from a uniform kernel argument, so the guard never makes a barrier lane-varying."""
    synchronizes = any(_callee(call) in _BARRIERS for call in _calls(function))
    entry = bool(_decorators(function) & _ENTRY_DECORATORS)
    candidates: list[tuple[int, ast.expr]] = []
    for argument in function.args.args:
        name = ast.Name(argument.arg, ast.Load())
        annotation = argument.annotation
        if _dynamic_first_extent(annotation) and entry:
            shape = ast.Subscript(ast.Attribute(name, "shape", ast.Load()), ast.Constant(0), ast.Load())
            candidates.append((0, ast.Compare(shape, [ast.Lt()], [ast.Constant(0)])))
        elif _annotation_name(annotation) == "i32" and (entry or not synchronizes):
            candidates.append((1, ast.Compare(name, [ast.NotEq()], [ast.Name(argument.arg, ast.Load())])))
        elif _annotation_name(annotation) == "u32" and (entry or not synchronizes):
            candidates.append((1, ast.Compare(name, [ast.Lt()], [ast.Constant(0)])))
        elif _builtin(annotation) in _INVOCATION_BUILTINS and _indexable_builtin(annotation) and not synchronizes:
            element = ast.Subscript(name, ast.Constant(0), ast.Load())
            candidates.append((2, ast.Compare(element, [ast.Lt()], [ast.Constant(0)])))
    return min(candidates, key=lambda candidate: candidate[0])[1] if candidates else None


def _returns_value(function: ast.FunctionDef) -> bool:
    declared_none = function.returns is None or (
        isinstance(function.returns, ast.Constant) and function.returns.value is None
    )
    return not declared_none or any(
        isinstance(node, ast.Return) and node.value is not None for node in ast.walk(function)
    )


def _early_return(function: ast.FunctionDef) -> ast.Return | None:
    """The guard's return: bare for a function without a result, else a copy of the final `return` when that reads
    no local variable other than a parameter and has no effect. None when neither applies."""
    if not _returns_value(function):
        return ast.Return(None)
    final = function.body[-1] if function.body else None
    if not (isinstance(final, ast.Return) and final.value is not None):
        return None
    if _bound(function.body).intersection(_loaded(final.value)) or not _effect_free(final.value, set()):
        return None
    return ast.Return(copy.deepcopy(final.value))


def _add_parameters(
    module: ast.Module, decorators: set[str] | frozenset[str], parameters: Callable[[], list[ast.arg]]
) -> ast.Module | None:
    module = copy.deepcopy(module)
    changed = False
    for function in _device_functions(module):
        if not _decorators(function) & decorators:
            continue
        arguments = function.args.args
        position = next(
            (index for index, argument in enumerate(arguments) if _builtin(argument.annotation) is not None),
            len(arguments),
        )
        arguments[position:position] = parameters()
        changed = True
    return module if changed else None
