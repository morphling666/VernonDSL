from __future__ import annotations

import ast
import importlib.machinery
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, RLock
from typing import TYPE_CHECKING, Any, NoReturn

from .diagnostics import (
    CompileError,
    SourceLocation,
    copy_location,
    fix_missing_locations,
    mark_source_file,
    node_location,
)
from .frontend.abi import attribute_layout
from .frontend.model import ConcreteType
from .language.ast_utils import call_name, clone_tree, is_shared_function
from .language.ast_utils import decorator_name as _decorator_name
from .language.ast_utils import dotted_name as _dotted_name
from .language.scalar_types import SCALAR_ALIASES, SCALAR_TYPES
from .language.syntax import (
    ENTRY_DECORATORS,
    FUNCTION_DECORATORS,
    HOST_FUNCTION_DECORATORS,
    handle_method_name,
    library_symbol,
    snake_case,
)
from .shader_contracts import DEVICE_ONLY_OPERATION_NAMES, DEVICE_ONLY_TYPE_NAMES
from .source_files import clear_parsed_sources, parsed_source
from .source_identity import (
    import_root,
    package_module_name,
    project_module_name,
    project_module_path,
    project_root,
    source_file_digest,
    source_text_digest,
)
from .struct_methods import method_tables, normalize_struct_methods

if TYPE_CHECKING:
    from .types import SpecializationAssignment

_HOST_MODULES = {
    "__future__",
    "argparse",
    "copy",
    "cv2",
    "enum",
    "importlib",
    "numpy",
    "os",
    "pathlib",
    "sys",
    "typing",
    "types",
    "unittest",
    "vernon_dsl",
}
# The packages of `vernon_dsl` whose functions device/host code imports; the rest of `vernon_dsl` is the language.
_DSL_LIBRARIES = ("vernon_dsl.lib", "vernon_dsl.std")


def _host_module(name: str) -> bool:
    if any(name == lib or name.startswith(lib + ".") for lib in _DSL_LIBRARIES):
        return False
    return name.split(".", 1)[0] in _HOST_MODULES


_STANDARD_FINDERS = (
    importlib.machinery.BuiltinImporter,
    importlib.machinery.FrozenImporter,
    importlib.machinery.PathFinder,
)


def _imports_vernon_dsl(path: Path) -> bool:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return False
    for node in tree.body:
        if isinstance(node, ast.Import) and any(alias.name.split(".")[0] == "vernon_dsl" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").split(".")[0] == "vernon_dsl":
            return True
    return False


_SPECIALIZATION_KINDS = frozenset({"bool", "i32", "u32", "f32", "f64", "type", "format"})
_STAGE_DECORATORS = ENTRY_DECORATORS
_FUNCTION_DECORATORS = FUNCTION_DECORATORS
_CLASS_DECORATORS = frozenset({"struct", "params", "handle", "host", "enum"})


def _unwrap_annotated_expr(node: ast.expr) -> ast.expr:
    if isinstance(node, ast.Subscript) and (_dotted_name(node.value) or "").split(".")[-1] == "Annotated":
        if isinstance(node.slice, ast.Tuple) and node.slice.elts:
            return node.slice.elts[0]
        return node.slice
    return node


def _split_union_operands(node: ast.expr) -> list[ast.expr] | None:
    """Returns the top-level member expressions of `A | B` or `Union[A, B]` (unwrapping `Annotated`), or `None`."""
    inner = _unwrap_annotated_expr(node)
    if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.BitOr):
        parts: list[ast.expr] = []

        def collect_bitor(expr: ast.expr) -> None:
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
                collect_bitor(expr.left)
                collect_bitor(expr.right)
            else:
                parts.append(expr)

        collect_bitor(inner)
        return parts
    if isinstance(inner, ast.Subscript) and (_dotted_name(inner.value) or "").split(".")[-1] == "Union":
        if isinstance(inner.slice, ast.Tuple):
            return list(inner.slice.elts)
        return [inner.slice]
    return None


def _is_none_expr(node: ast.expr) -> bool:
    return (isinstance(node, ast.Constant) and node.value is None) or (isinstance(node, ast.Name) and node.id == "None")


def _extract_union_alias(node: ast.stmt) -> tuple[str, ast.expr] | None:
    """Recognizes a module-level named tagged union alias (`Name = A | B`, `Name: TypeAlias = A | B`,
    `Union[A, B]`, or `Annotated[A | B, ...]`), excluding `Optional[T]` / `T | None` and integer bitwise OR."""
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
        if (_dotted_name(node.annotation) or "").split(".")[-1] != "TypeAlias":
            return None
        operands = _split_union_operands(node.value)
        if operands is None:
            return None
        non_none = [item for item in operands if not _is_none_expr(item)]
        if len(non_none) < 2:
            return None
        return node.target.id, node.value
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        operands = _split_union_operands(node.value)
        if operands is None:
            return None
        non_none = [item for item in operands if not _is_none_expr(item)]
        if len(non_none) < 2:
            return None
        # Distinguish `Event = Idle | MoveData` from integer bitwise OR `FLAGS = 1 | 2`: every non-None operand
        # of a union type expression is a type reference (`Name`, `Attribute`, `Subscript`).
        if not all(isinstance(item, (ast.Name, ast.Attribute, ast.Subscript)) for item in non_none):
            return None
        return node.targets[0].id, node.value
    return None


def _is_host_function(node: ast.AST | None) -> bool:
    return isinstance(node, ast.FunctionDef) and any(
        _decorator_name(item) in HOST_FUNCTION_DECORATORS for item in node.decorator_list
    )


def _apply_library_symbol(node: ast.FunctionDef, name: str, library: tuple[str, int]) -> bool:
    """Gives an extern of a `vd.library` module its default symbol; whether `node` is an extern."""

    for index, decorator in enumerate(node.decorator_list):
        if _decorator_name(decorator) != "extern":
            continue
        if not isinstance(decorator, ast.Call):
            decorator = copy_location(ast.Call(func=decorator, args=[], keywords=[]), decorator)
            node.decorator_list[index] = decorator
        if not any(keyword.arg == "symbol" for keyword in decorator.keywords):
            symbol = ast.Constant(value=library_symbol(library, name))
            decorator.keywords.append(ast.keyword(arg="symbol", value=symbol))
        return True
    return False


def _is_dsl_class(node: ast.AST | None) -> bool:
    return isinstance(node, ast.ClassDef) and any(
        _decorator_name(item) in _CLASS_DECORATORS for item in node.decorator_list
    )


def hoist_handle_methods(tree: ast.Module, error: Callable[[ast.AST, str], Exception]) -> None:
    """Moves the externs a `@handle` class body declares to module level under their C names, as `World.destroy`
    becomes the extern `world_destroy(world: World)`, so everything after sees plain externs. Each class records
    `_vernon_handle_methods`, method -> extern, for those taking the handle first, and `_vernon_handle_statics` for
    its `@staticmethod` externs, called as `World.create()`."""

    body: list[ast.stmt] = []
    for node in tree.body:
        body.append(node)
        if not isinstance(node, ast.ClassDef) or not any(
            _decorator_name(item) == "handle" for item in node.decorator_list
        ):
            continue
        methods: dict[str, str] = {}
        statics: dict[str, str] = {}
        kept: list[ast.stmt] = []
        hoisted: list[ast.FunctionDef] = []
        for member in node.body:
            if not isinstance(member, ast.FunctionDef):
                kept.append(member)
                continue
            decorators = [_decorator_name(item) for item in member.decorator_list]
            if sorted(decorators) not in (["extern"], ["extern", "staticmethod"]):
                raise error(member, f"handle '{node.name}' declares only externs, as methods or @staticmethod ones")
            function = clone_tree(member)
            function.name = handle_method_name(node.name, member.name)
            function.decorator_list = [
                item for item, name in zip(function.decorator_list, decorators, strict=True) if name == "extern"
            ]
            if "staticmethod" in decorators:
                statics[member.name] = function.name
            else:
                if not function.args.args:
                    raise error(member, f"method '{node.name}.{member.name}' takes the handle first, as self")
                receiver = function.args.args[0]
                if receiver.annotation is None:
                    receiver.annotation = copy_location(ast.Name(id=node.name, ctx=ast.Load()), receiver)
                if receiver.arg == "self":
                    receiver.arg = snake_case(node.name)
                methods[member.name] = function.name
            function._vernon_handle_member = (  # type: ignore[attr-defined]
                node.name,
                member.name,
                "staticmethod" in decorators,
            )
            hoisted.append(function)
        siblings = {**methods, **statics}
        for function in hoisted:
            for decorator in function.decorator_list:
                for keyword in decorator.keywords if isinstance(decorator, ast.Call) else ():
                    if keyword.arg == "closed_by" and isinstance(keyword.value, ast.Name):
                        name = siblings.get(keyword.value.id, keyword.value.id)
                        keyword.value = copy_location(ast.Name(id=name, ctx=ast.Load()), keyword.value)
                        keyword.value._vernon_handle_internal = True  # type: ignore[attr-defined]
        node.body = kept or [ast.Pass()]
        node._vernon_handle_methods = methods  # type: ignore[attr-defined]
        node._vernon_handle_statics = statics  # type: ignore[attr-defined]
        body.extend(hoisted)
    tree.body = body


def _handle_method_externs(node: ast.AST) -> dict[str, str]:
    """Method name -> extern name of a `@handle` class's methods, which `hoist_handle_methods` recorded."""

    return dict(getattr(node, "_vernon_handle_methods", {}))


def _handle_externs(node: ast.AST) -> list[str]:
    """Every extern a `@handle` class body declares, methods and static ones."""

    methods = getattr(node, "_vernon_handle_methods", {})
    return [*methods.values(), *getattr(node, "_vernon_handle_statics", {}).values()]


def _handle_member_misuse(definition: ast.AST | None, symbol: str) -> str | None:
    """The diagnostic for naming a handle's extern by its C name, which exists only in C: Host code calls
    `World.create()` and `world.destroy()`, as Python mode does."""

    member = getattr(definition, "_vernon_handle_member", None)
    if member is None:
        return None
    handle, method, static = member
    call = f"{handle}.{method}(...)" if static else f"{snake_case(handle)}.{method}(...) on a {handle}"
    return f"'{symbol}' is the C name of '{handle}.{method}'; Host code calls {call}"


def _is_struct_declaration(node: ast.AST | None) -> bool:
    return isinstance(node, ast.ClassDef) and any(_decorator_name(item) == "struct" for item in node.decorator_list)


def _is_params(node: ast.AST | None) -> bool:
    return isinstance(node, ast.ClassDef) and any(_decorator_name(item) == "params" for item in node.decorator_list)


def _is_protocol_class(node: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.ClassDef)
        and not any(_decorator_name(item) in _CLASS_DECORATORS for item in node.decorator_list)
        and any((_dotted_name(base) or "").split(".")[-1] == "Protocol" for base in node.bases)
    )


def _generic_class_params(node: ast.ClassDef) -> tuple[str, ...]:
    """The `TypeVar` names listed in `class Foo(Generic[T, U]):`, or `()` if non-generic."""

    params: list[str] = []
    for base in node.bases:
        if isinstance(base, ast.Subscript) and (_dotted_name(base.value) or "").split(".")[-1] == "Generic":
            items = list(base.slice.elts) if isinstance(base.slice, ast.Tuple) else [base.slice]
            for item in items:
                if isinstance(item, ast.Name):
                    params.append(item.id)
    return tuple(params)


@dataclass(frozen=True)
class _SpecializationDecl:
    name: str
    kind: str
    has_default: bool = False
    default: bool | int | float | str | None = None
    explicit_key: bool = False
    bound: ast.expr | None = None
    is_typevar: bool = False


@dataclass(frozen=True)
class _ImportSpec:
    node: ast.AST
    module_name: str
    level: int
    local_name: str
    symbol_name: str | None = None


@dataclass
class _Module:
    path: Path
    name: str
    source: str
    tree: ast.Module
    definitions: dict[str, ast.FunctionDef | ast.ClassDef] = field(default_factory=dict)
    host_functions: set[str] = field(default_factory=set)
    # Local name -> specialization declaration (`vd.const`, `vd.feature`, `vd.specialization`, or `TypeVar`).
    specializations: dict[str, _SpecializationDecl] = field(default_factory=dict)
    # Local names bound to `TypeVar(...)` (including those also in `specializations` and `HostClass`-bound ones).
    typevar_assignments: dict[str, ast.Call] = field(default_factory=dict)
    # Module-level `NAME = expression` other than specialization declarations. The ones that fold at compile time
    # are module constants; folding needs the import graph, so `ModuleGraph._constant_value` does it.
    assignments: dict[str, ast.expr] = field(default_factory=dict)
    # Module-level `NAME: Final[T] = ...` read-only Host constants/tables lowered to `.rodata`.
    const_tables: dict[str, ast.AnnAssign] = field(default_factory=dict)
    # Module-level named tagged union aliases (`Name = A | B`, `Name: TypeAlias = A | B`, `Annotated[...]`).
    union_aliases: dict[str, ast.Assign | ast.AnnAssign] = field(default_factory=dict)
    import_specs: dict[str, _ImportSpec] = field(default_factory=dict)
    symbol_imports: dict[str, tuple["_Module", str]] = field(default_factory=dict)
    module_imports: dict[str, "_Module"] = field(default_factory=dict)
    # The `vd.library(name, version)` statement's name and version, which set the default symbol of this module's
    # externs.
    library: tuple[str, int] | None = None
    # Its `binding=`, the Python module Python mode binds the externs from.
    library_binding: str | None = None

    def declares_specialization(self, name: str) -> bool:
        return name in self.specializations

    def declares_symbol(self, name: str) -> bool:
        """Whether this module binds `name` at top level; an assignment only exports a value if it folds."""

        return (
            name in self.definitions
            or name in self.specializations
            or name in self.assignments
            or name in self.const_tables
            or name in self.union_aliases
        )

    def type_variables(self) -> tuple[str, ...]:
        """The names this module binds to `TypeVar(...)`, which its generic externs' annotations use."""

        return tuple(sorted(self.typevar_assignments))

    def instance_type_variables(self) -> tuple[str, ...]:
        """Its type variables bound to `vd.HostClass`, `TypeVar("S", bound=vd.HostClass)`: an extern value of one
        is a Host class instance the call moves into the callee."""

        return tuple(
            name
            for name in self.type_variables()
            if any(
                keyword.arg == "bound" and (_dotted_name(keyword.value) or "").split(".")[-1] == "HostClass"
                for keyword in self.typevar_assignments[name].keywords
            )
        )


@dataclass(frozen=True)
class _TypeValue:
    """A bound type specialization: a scalar type (no declaration) or a declared `@struct`/`@params` class."""

    identity: str
    declaration: tuple[_Module, ast.ClassDef] | None = None


@dataclass(frozen=True)
class _TypeReference:
    """A type in a compile-time expression, where it only compares with `==` and `!=` against another type."""

    identity: str


@dataclass(frozen=True)
class LoadedProject:
    """`module` combines the reachable definitions of every file, each node located in the file it was written in."""

    module: ast.Module
    dependencies: tuple[tuple[str, str], ...]
    features: tuple[str, ...]
    dependency_files: tuple[tuple[Path, str], ...] = ()
    # Emitted extern name -> the file whose `vd.library` declares it, with the library's name, version and binding
    # module.
    library_externs: Mapping[str, tuple[Path, str, int, str | None]] = field(default_factory=dict)
    # Local name -> module of the names imported from modules that are not DSL sources, which stay Python imports.
    python_imports: Mapping[str, str] = field(default_factory=dict)
    # Handle -> method -> emitted extern name, for the externs a `@handle` class body declares.
    handle_methods: Mapping[str, Mapping[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class ProjectEntryResolution:
    name: str
    source_path: Path
    decorators: frozenset[str]


class _AbsentFiles:
    """Source paths a lookup probed and missed. Graphs restored from one snapshot record into it concurrently."""

    def __init__(self) -> None:
        self._paths: set[Path] = set()
        self._lock = Lock()

    def add(self, path: Path) -> None:
        with self._lock:
            self._paths.add(path)

    def any_created(self) -> bool:
        with self._lock:
            paths = tuple(self._paths)
        return any(path.is_file() for path in paths)


@dataclass(frozen=True)
class _ModuleGraphSnapshot:
    modules: dict[Path, _Module]
    order: tuple[_Module, ...]
    abi_structs: dict[str, tuple[_Module, ast.ClassDef]]
    reachable_symbols: frozenset[tuple[Path, str]]
    dependencies: tuple[tuple[Path, str], ...]
    # Shared with the graphs restored from this snapshot, not copied: they keep resolving imports lazily into the
    # same shared modules, so their misses must reach the snapshot too.
    absent_files: _AbsentFiles


_CacheKey = tuple[Path, Path | None, str | None, tuple[tuple[str, str, str], ...], tuple[str, ...]]


class _ModuleGraphCache:
    """Caches discovery; `ModuleGraph.load` applies the specialization key.

    Discovery depends on the key only through its type assignments, whose defining modules join the graph, so the
    type assignments are part of the cache key and scalar values are not. A snapshot is valid while every file it
    read is unchanged and every file a lookup probed and missed is still absent, since such a file would now win
    import or project-root resolution.
    """

    def __init__(self) -> None:
        self._entries: dict[_CacheKey, _ModuleGraphSnapshot] = {}
        self._parsed_modules: dict[Path, tuple[str, _Module]] = {}
        self._lock = RLock()

    @staticmethod
    def _key(graph: "ModuleGraph") -> _CacheKey:
        return (
            graph.input_path,
            graph.project_root,
            graph.entry,
            tuple(
                sorted(
                    (name, identity, str(graph.type_sources.get(name, "")))
                    for name, identity in graph.type_assignments.items()
                )
            ),
            # Imports of other installed packages resolve along it.
            tuple(sys.path),
        )

    def restore(self, graph: "ModuleGraph") -> bool:
        key = self._key(graph)
        with self._lock:
            snapshot = self._entries.get(key)
        if snapshot is None:
            return False
        if (
            not all(source_file_digest(path) == digest for path, digest in snapshot.dependencies)
            or snapshot.absent_files.any_created()
        ):
            with self._lock:
                if self._entries.get(key) is snapshot:
                    self._entries.pop(key)
            return False
        graph.modules = snapshot.modules.copy()
        graph.order = list(snapshot.order)
        graph._abi_structs = snapshot.abi_structs.copy()
        graph.reachable_symbols = set(snapshot.reachable_symbols)
        graph.absent_files = snapshot.absent_files
        return True

    def store(self, graph: "ModuleGraph") -> None:
        dependencies = tuple((module.path, source_text_digest(module.source)) for module in graph.modules.values())
        snapshot = _ModuleGraphSnapshot(
            graph.modules.copy(),
            tuple(graph.order),
            graph._abi_structs.copy(),
            frozenset(graph.reachable_symbols),
            dependencies,
            graph.absent_files,
        )
        key = self._key(graph)
        with self._lock:
            self._entries[key] = snapshot

    def restore_parsed_module(self, path: Path) -> _Module | None:
        with self._lock:
            cached = self._parsed_modules.get(path)
        if cached is None or source_file_digest(path) != cached[0]:
            return None
        return clone_tree(cached[1])

    def store_parsed_module(self, module: _Module) -> None:
        with self._lock:
            self._parsed_modules[module.path] = (source_text_digest(module.source), clone_tree(module))

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._parsed_modules.clear()


_module_graph_cache = _ModuleGraphCache()


_NOT_STATIC = object()
_STATIC_BINARY_OPERATORS = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
    ast.FloorDiv: lambda left, right: left // right,
    ast.Mod: lambda left, right: left % right,
    ast.Pow: lambda left, right: left**right,
}
_STATIC_COMPARISONS = {
    ast.Eq: lambda left, right: left == right,
    ast.NotEq: lambda left, right: left != right,
    ast.Lt: lambda left, right: left < right,
    ast.LtE: lambda left, right: left <= right,
    ast.Gt: lambda left, right: left > right,
    ast.GtE: lambda left, right: left >= right,
}


def _fold_static(
    node: ast.expr,
    leaf: Callable[[ast.Name | ast.Attribute], object],
    fail: Callable[[ast.AST, str], NoReturn],
) -> object:
    """Evaluates a compile-time expression with Python semantics, or returns `_NOT_STATIC`.

    `leaf` gives the value a name stands for, or `_NOT_STATIC`; a `_TypeReference` it returns only compares with
    `==` and `!=` against another one.
    """

    def untyped(at: ast.AST, *values: object) -> None:
        if any(isinstance(value, _TypeReference) for value in values):
            fail(at, "a type specialization compares only with == and != against a type reference")

    def fold(node: ast.expr) -> object:
        if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int, float, str)):
            return node.value
        if isinstance(node, (ast.Name, ast.Attribute)):
            return leaf(node)
        if isinstance(node, ast.UnaryOp):
            operand = fold(node.operand)
            if operand is _NOT_STATIC:
                return _NOT_STATIC
            untyped(node, operand)
            if isinstance(node.op, ast.Not):
                return not operand
            if isinstance(node.op, ast.USub):
                return -operand  # type: ignore[operator]
            if isinstance(node.op, ast.UAdd):
                return operand
            return _NOT_STATIC
        if isinstance(node, ast.BoolOp):
            values = [fold(value) for value in node.values]
            if any(value is _NOT_STATIC for value in values):
                return _NOT_STATIC
            untyped(node, *values)
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.BinOp):
            operator = _STATIC_BINARY_OPERATORS.get(type(node.op))
            left, right = fold(node.left), fold(node.right)
            if operator is None or left is _NOT_STATIC or right is _NOT_STATIC:
                return _NOT_STATIC
            untyped(node, left, right)
            try:
                value = operator(left, right)
            except ZeroDivisionError:
                fail(node, "division by zero in a compile-time expression")
            # A negative base to a fractional power is complex, which no DSL scalar holds.
            return value if isinstance(value, (bool, int, float, str)) else _NOT_STATIC
        if isinstance(node, ast.Compare):
            left = fold(node.left)
            if left is _NOT_STATIC:
                return _NOT_STATIC
            for operator_node, comparator in zip(node.ops, node.comparators, strict=True):
                operator = _STATIC_COMPARISONS.get(type(operator_node))
                right = fold(comparator)
                if operator is None or right is _NOT_STATIC:
                    return _NOT_STATIC
                typed = isinstance(left, _TypeReference), isinstance(right, _TypeReference)
                if any(typed) and (not all(typed) or not isinstance(operator_node, (ast.Eq, ast.NotEq))):
                    untyped(node, left, right)
                if not operator(left, right):
                    return False
                left = right
            return True
        return _NOT_STATIC

    return fold(node)


_STATIC_EXPANSION_BUDGET = 65_536


def _loop_level_nodes(statement: ast.stmt) -> Iterator[ast.AST]:
    """The nodes of `statement` whose `break` or `continue` would leave the loop that holds it."""

    yield statement
    if isinstance(statement, (ast.For, ast.While, ast.FunctionDef, ast.ClassDef, ast.Lambda)):
        return
    for child in ast.iter_child_nodes(statement):
        if isinstance(child, ast.stmt):
            yield from _loop_level_nodes(child)
        elif isinstance(child, ast.excepthandler):
            for nested in child.body:
                yield from _loop_level_nodes(nested)


class _SubstituteName(ast.NodeTransformer):
    def __init__(self, name: str, value: int):
        self.name = name
        self.value = value

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id == self.name and isinstance(node.ctx, ast.Load):
            return copy_location(ast.Constant(value=self.value), node)
        return node


class _Specializer(ast.NodeTransformer):
    """Applies one specialization key to a definition before method resolution, reachability, and typing.

    A test that references a specialization is decided here, so a discarded branch contributes no callees,
    resources, or diagnostics; that only holds because this runs before every later frontend stage.
    """

    def __init__(
        self,
        graph: "ModuleGraph",
        module: _Module,
        emitted_names: dict[tuple[Path, str], str],
        *,
        local_type_bindings: Mapping[str, tuple[str, ast.expr]] | None = None,
    ):
        self.graph = graph
        self.module = module
        self.emitted_names = emitted_names
        self.local_type_bindings = dict(local_type_bindings or {})
        self._expanded_statements = 0
        self._allow_unbound_typevars = False
        self._unbound_typevars: dict[str, tuple[_Module, _SpecializationDecl]] = {}

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        if _is_params(node):
            return self.generic_visit(node)
        is_generic_template = bool(_generic_class_params(node)) and not self.local_type_bindings
        previous_allow = self._allow_unbound_typevars
        if is_generic_template:
            self._allow_unbound_typevars = True
        try:
            new_body: list[ast.stmt] = []
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign):
                    conditional = self._conditional_type(stmt.annotation)
                    if conditional is not None:
                        condition, wrapped_type = conditional
                        if is_generic_template and self._references_unbound_typevar(condition):
                            new_body.append(self.generic_visit(stmt))  # type: ignore[arg-type]
                            continue
                        if self._static_condition(condition, "When condition must be a compile-time expression"):
                            stmt.annotation = self.visit(wrapped_type)
                            if stmt.value is not None:
                                stmt.value = self.visit(stmt.value)
                            new_body.append(stmt)
                        continue
                    stmt.annotation = self.visit(stmt.annotation)
                    if stmt.value is not None:
                        stmt.value = self.visit(stmt.value)
                    new_body.append(stmt)
                elif isinstance(stmt, ast.ClassDef):
                    new_body.append(self.visit_ClassDef(stmt))  # type: ignore[arg-type]
                elif isinstance(stmt, ast.FunctionDef):
                    new_body.append(self.visit_FunctionDef(stmt))  # type: ignore[arg-type]
                else:
                    new_body.extend(self._specialize_statements([stmt]))
            node.body = new_body or [copy_location(ast.Pass(), node)]
            return node
        finally:
            self._allow_unbound_typevars = previous_allow

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        decorators = {_decorator_name(decorator) for decorator in node.decorator_list}
        is_extern = "extern" in decorators
        is_func = "func" in decorators and not (decorators & (_STAGE_DECORATORS | {"host"}))
        is_host = "host" in decorators and not (decorators & _STAGE_DECORATORS)
        allow_generic_host = is_host and self.graph.entry != node.name
        previous_allow = self._allow_unbound_typevars
        previous_unbound = self._unbound_typevars
        self._unbound_typevars = {}
        if is_extern or is_func or allow_generic_host:
            self._allow_unbound_typevars = True
        try:
            self._infer_interface_locations(node)
            kept_arguments: list[ast.arg] = []
            disabled: set[str] = set()
            for argument in node.args.args:
                conditional = self._conditional_type(argument.annotation)
                if conditional is None:
                    kept_arguments.append(argument)
                    continue
                condition, wrapped_type = conditional
                if self._allow_unbound_typevars and self._references_unbound_typevar(condition):
                    kept_arguments.append(argument)
                    continue
                if self._static_condition(condition, "When condition must be a compile-time expression"):
                    argument.annotation = wrapped_type
                    kept_arguments.append(argument)
                else:
                    disabled.add(argument.arg)
            for argument in kept_arguments:
                if argument.annotation is not None:
                    argument.annotation = self.visit(argument.annotation)
            if node.returns is not None:
                node.returns = self.visit(node.returns)
            for decorator in node.decorator_list:
                if isinstance(decorator, ast.Call) and _decorator_name(decorator) == "kernel":
                    for keyword in decorator.keywords:
                        if keyword.arg == "workgroup_size":
                            keyword.value = self.visit(keyword.value)
            node.args.args = kept_arguments
            node.body = self._specialize_statements(node.body)
            for value in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                if isinstance(value, ast.Name) and value.id in disabled:
                    self.graph._error(
                        self.module, value, f"disabled value '{value.id}' is used outside its specialization guard"
                    )
            if (is_func or allow_generic_host) and self._unbound_typevars:
                node._vernon_generic_typevars = tuple(sorted(self._unbound_typevars))  # type: ignore[attr-defined]
                bounds: dict[str, tuple[_Module, ast.expr]] = {}
                for local_tv, (tv_owner, tv_decl) in self._unbound_typevars.items():
                    if tv_decl.bound is not None:
                        bounds[local_tv] = (tv_owner, tv_decl.bound)
                if bounds:
                    node._vernon_typevar_bound_nodes = bounds  # type: ignore[attr-defined]
            return node
        finally:
            self._allow_unbound_typevars = previous_allow
            self._unbound_typevars = previous_unbound

    def _infer_interface_locations(self, node: ast.FunctionDef) -> None:
        stages = {_decorator_name(decorator) for decorator in node.decorator_list} & _STAGE_DECORATORS
        if not stages:
            return
        vertex = "vertex" in stages
        candidates: list[tuple[ast.arg, ast.expr, int, int | None]] = []
        for argument in node.args.args:
            annotation = argument.annotation
            if annotation is None:
                continue
            interface_type = self._unwrap_when(annotation)
            if self._has_metadata(interface_type, {"builtin", "uniform", "resource"}):
                continue
            # Binding-group leaves are uniforms and resources, which never take interface locations.
            declared_class = self.graph._resolve_class(self.module, interface_type)
            if declared_class is not None and _is_params(declared_class[1]):
                continue
            candidates.append(
                (
                    argument,
                    interface_type,
                    self._location_span(interface_type, vertex),
                    self._explicit_location(interface_type),
                )
            )

        occupied: set[int] = set()
        for argument, _, span, explicit in candidates:
            if explicit is None:
                continue
            annotation = argument.annotation
            assert annotation is not None
            slots = set(range(explicit, explicit + span))
            overlap = occupied & slots
            if overlap:
                self.graph._error(self.module, annotation, f"interface location overlap at {min(overlap)}")
            occupied.update(slots)

        next_location = 0
        for argument, interface_type, span, explicit in candidates:
            if explicit is not None:
                continue
            while occupied & set(range(next_location, next_location + span)):
                next_location += 1
            location = next_location
            occupied.update(range(location, location + span))
            next_location = location + span
            annotation = argument.annotation
            assert annotation is not None
            located_type = self._insert_location(interface_type, location)
            if interface_type is annotation:
                argument.annotation = located_type
            else:
                when_items = (
                    list(annotation.slice.elts)
                    if isinstance(annotation, ast.Subscript) and isinstance(annotation.slice, ast.Tuple)
                    else [annotation.slice]
                )
                when_items[1] = located_type
                assert isinstance(annotation, ast.Subscript)
                annotation.slice = ast.Tuple(elts=when_items, ctx=ast.Load())

    def _unwrap_when(self, annotation: ast.expr) -> ast.expr:
        if isinstance(annotation, ast.Subscript) and (_dotted_name(annotation.value) or "").split(".")[-1] == "When":
            items = list(annotation.slice.elts) if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
            if len(items) == 2:
                return items[1]
        return annotation

    @staticmethod
    def _annotated_items(annotation: ast.expr) -> list[ast.expr] | None:
        if (
            not isinstance(annotation, ast.Subscript)
            or (_dotted_name(annotation.value) or "").split(".")[-1] != "Annotated"
        ):
            return None
        return list(annotation.slice.elts) if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]

    def _has_metadata(self, annotation: ast.expr, kinds: set[str]) -> bool:
        items = self._annotated_items(annotation)
        if items is None:
            return False
        return any(
            isinstance(item, ast.Call) and (_dotted_name(item.func) or "").split(".")[-1] in kinds for item in items[1:]
        )

    def _explicit_location(self, annotation: ast.expr) -> int | None:
        items = self._annotated_items(annotation)
        if items is None:
            return None
        for item in items[1:]:
            if not isinstance(item, ast.Call):
                continue
            kind = (_dotted_name(item.func) or "").split(".")[-1]
            if kind == "attribute":
                if item.args and isinstance(item.args[0], ast.Constant) and isinstance(item.args[0].value, int):
                    return item.args[0].value
                for keyword in item.keywords:
                    if (
                        keyword.arg == "location"
                        and isinstance(keyword.value, ast.Constant)
                        and isinstance(keyword.value.value, int)
                    ):
                        return keyword.value.value
        return None

    def _insert_location(self, annotation: ast.expr, location: int) -> ast.expr:
        items = self._annotated_items(annotation)
        location_value = ast.Constant(value=location)
        if items is None:
            return copy_location(
                ast.Subscript(
                    value=ast.Name(id="Annotated", ctx=ast.Load()),
                    slice=ast.Tuple(
                        elts=[
                            clone_tree(annotation),
                            ast.Call(
                                func=ast.Name(id="attribute", ctx=ast.Load()),
                                args=[],
                                keywords=[ast.keyword(arg="location", value=location_value)],
                            ),
                        ],
                        ctx=ast.Load(),
                    ),
                    ctx=ast.Load(),
                ),
                annotation,
            )
        for item in items[1:]:
            if isinstance(item, ast.Call) and (_dotted_name(item.func) or "").split(".")[-1] == "attribute":
                item.keywords.append(ast.keyword(arg="location", value=location_value))
                return annotation
        items.append(
            ast.Call(
                func=ast.Name(id="attribute", ctx=ast.Load()),
                args=[],
                keywords=[ast.keyword(arg="location", value=location_value)],
            )
        )
        annotation.slice = ast.Tuple(elts=items, ctx=ast.Load())
        return annotation

    def _location_span(self, annotation: ast.expr, vertex: bool) -> int:
        items = self._annotated_items(annotation)
        value = items[0] if items else annotation
        try:
            value_type = self.graph._parse_abi_type(self.module, value)
            return attribute_layout(value_type, self.graph._struct_abi_fields).location_span
        except ValueError as error:
            constructor_node = value.value if isinstance(value, ast.Subscript) else value
            spelling = (_dotted_name(constructor_node) or "").split(".")[-1]
            scalar = SCALAR_ALIASES.get(spelling, spelling)
            # Only vertex inputs are attributes; elsewhere a non-attribute Value takes one location, as in lowering.
            if not vertex or spelling in DEVICE_ONLY_TYPE_NAMES or scalar == "bool":
                # These types need typed, stage-specific validation after
                # feature specialization; they never expand recursively here.
                return 1
            self.graph._error(self.module, value, str(error))

    def visit_If(self, node: ast.If) -> ast.AST | list[ast.stmt]:
        if not self._references_specialization(node.test):
            return self.generic_visit(node)
        selected = node.body if self._static_condition(node.test) else node.orelse
        return self._specialize_statements(selected)

    def visit_For(self, node: ast.For) -> ast.AST | list[ast.stmt]:
        bounds = self._static_range(node.iter)
        if bounds is None:
            return self.generic_visit(node)
        if not isinstance(node.target, ast.Name):
            self._fail(node.target, "a static loop variable is a single name")
        if node.orelse:
            self._fail(node, "a static loop has no else clause")
        name = node.target.id
        for statement in node.body:
            for value in _loop_level_nodes(statement):
                if isinstance(value, (ast.Break, ast.Continue)):
                    self._fail(value, "break and continue cannot target a static loop")
            for value in ast.walk(statement):
                if isinstance(value, ast.Name) and value.id == name and not isinstance(value.ctx, ast.Load):
                    self._fail(value, f"static loop variable '{name}' is assigned in its body")
        expanded: list[ast.stmt] = []
        for index in range(*bounds):
            body = [_SubstituteName(name, index).visit(clone_tree(statement)) for statement in node.body]
            expanded.extend(self._specialize_statements(body))
            self._expanded_statements += sum(isinstance(value, ast.stmt) for value in ast.walk(ast.Module(body, [])))
            if self._expanded_statements > _STATIC_EXPANSION_BUDGET:
                self._fail(node, "static expansion exceeds budget")
        return expanded or [copy_location(ast.Pass(), node)]

    def _static_range(self, expression: ast.expr) -> tuple[int, int, int] | None:
        """The `range` arguments of `vd.static(range(...))`; None when `expression` is not a static range."""

        if (
            not isinstance(expression, ast.Call)
            or call_name(expression.func) != "static"
            or "static" in self.module.definitions
        ):
            return None
        message = "vd.static takes one range(...)"
        if len(expression.args) != 1 or expression.keywords:
            self._fail(expression, message)
        inner = expression.args[0]
        if (
            not isinstance(inner, ast.Call)
            or _dotted_name(inner.func) != "range"
            or not 1 <= len(inner.args) <= 3
            or inner.keywords
        ):
            self._fail(expression, message)
        values: list[int] = []
        for argument in inner.args:
            value = _fold_static(self.visit(argument), self._static_leaf, self._fail)
            if type(value) is not int:
                self._fail(argument, "vd.static range bounds must be compile-time expressions")
            values.append(value)
        if len(values) == 3 and values[2] == 0:
            self._fail(inner.args[2], "range step must not be zero")
        start, stop, step = (
            (0, values[0], 1) if len(values) == 1 else (values[0], values[1], 1 if len(values) == 2 else values[2])
        )
        return start, stop, step

    def visit_IfExp(self, node: ast.IfExp) -> ast.expr:
        if not self._references_specialization(node.test):
            return self.generic_visit(node)
        selected = self.visit(node.body if self._static_condition(node.test) else node.orelse)
        assert isinstance(selected, ast.expr)
        return selected

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if isinstance(node.ctx, ast.Load) and node.id in self.local_type_bindings:
            _, replacement = self.local_type_bindings[node.id]
            substituted = clone_tree(replacement)
            copy_location(substituted, node)
            return substituted
        declaration = (
            self.graph._resolve_specialization_decl(self.module, node) if isinstance(node.ctx, ast.Load) else None
        )
        if declaration is not None:
            return self._substituted(node, *declaration)
        return self._inlined_constant(node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        declaration = (
            self.graph._resolve_specialization_decl(self.module, node) if isinstance(node.ctx, ast.Load) else None
        )
        if declaration is not None:
            return self._substituted(node, *declaration)
        inlined = self._inlined_constant(node)
        return inlined if inlined is not node else self.generic_visit(node)

    def _inlined_constant(self, node: ast.Name | ast.Attribute) -> ast.expr:
        if not isinstance(node.ctx, ast.Load):
            return node
        value = self.graph._resolve_constant(self.module, node)
        return node if value is None else copy_location(ast.Constant(value=value), node)

    def _substituted(self, node: ast.expr, owner: _Module, decl: _SpecializationDecl) -> ast.expr:
        if decl.kind != "type":
            return copy_location(ast.Constant(value=self.graph._scalar_value(self.module, node, decl)), node)
        if decl.is_typevar and decl.name not in self.graph.type_assignments and self._allow_unbound_typevars:
            local_tv = node.id if isinstance(node, ast.Name) else (_dotted_name(node) or decl.name).split(".")[-1]
            self._unbound_typevars.setdefault(local_tv, (owner, decl))
            return node
        bound = self.graph._type_value(self.module, node, decl.name)
        if decl.bound is not None:
            self.graph._record_bound_typevar_check(self.module, node, owner, decl, bound)
        symbol = (
            bound.identity
            if bound.declaration is None
            else self.emitted_names[(bound.declaration[0].path, bound.declaration[1].name)]
        )
        substituted = copy_location(ast.Name(id=symbol, ctx=ast.Load()), node)
        # The symbol is already the emitted name, which `_ReferenceRewriter` must not resolve again in this module.
        substituted._vernon_emitted = True  # type: ignore[attr-defined]
        return substituted

    def _specialization_value(self, node: ast.expr, owner: _Module, decl: _SpecializationDecl) -> object:
        if decl.kind == "type":
            bound = self.graph._type_value(self.module, node, decl.name)
            if decl.bound is not None:
                self.graph._record_bound_typevar_check(self.module, node, owner, decl, bound)
            return _TypeReference(bound.identity)
        return self.graph._scalar_value(self.module, node, decl)

    def _references_unbound_typevar(self, expression: ast.expr) -> bool:
        for value in ast.walk(expression):
            if isinstance(value, ast.Name) and value.id in self.local_type_bindings:
                continue
            if isinstance(value, (ast.Name, ast.Attribute)):
                resolved = self.graph._resolve_specialization_decl(self.module, value)
                if resolved is not None:
                    _, decl = resolved
                    if decl.is_typevar and decl.name not in self.graph.type_assignments:
                        return True
        return False

    def _references_specialization(self, expression: ast.expr) -> bool:
        if self._allow_unbound_typevars and self._references_unbound_typevar(expression):
            return False
        for value in ast.walk(expression):
            if isinstance(value, ast.Name) and value.id in self.local_type_bindings:
                return True
            if (
                isinstance(value, (ast.Name, ast.Attribute))
                and self.graph._resolve_specialization_decl(self.module, value) is not None
            ):
                return True
        return False

    def _static_condition(
        self, expression: ast.expr, message: str = "specialization condition mixes runtime values"
    ) -> bool:
        value = _fold_static(expression, self._static_leaf, self._fail)
        if value is _NOT_STATIC:
            self.graph._error(self.module, expression, message)
        if isinstance(value, _TypeReference):
            self._fail(expression, "a type specialization compares only with == and != against a type reference")
        return bool(value)

    def _static_leaf(self, node: ast.Name | ast.Attribute) -> object:
        if isinstance(node, ast.Name) and node.id in self.local_type_bindings:
            identity, _ = self.local_type_bindings[node.id]
            return _TypeReference(identity)
        declaration = self.graph._resolve_specialization_decl(self.module, node)
        if declaration is not None:
            return self._specialization_value(node, *declaration)
        constant = self.graph._resolve_constant(self.module, node)
        if constant is not None:
            return constant
        reference = self.graph._type_reference(self.module, node)
        return _TypeReference(reference[0]) if reference is not None else _NOT_STATIC

    def _fail(self, node: ast.AST, message: str) -> NoReturn:
        self.graph._error(self.module, node, message)

    def _specialize_statements(self, statements: list[ast.stmt]) -> list[ast.stmt]:
        result: list[ast.stmt] = []
        for statement in statements:
            transformed = self.visit(statement)
            if transformed is None:
                continue
            if isinstance(transformed, list):
                result.extend(transformed)
            else:
                assert isinstance(transformed, ast.stmt)
                result.append(transformed)
        return result

    def _conditional_type(self, annotation: ast.expr | None) -> tuple[ast.expr, ast.expr] | None:
        if not isinstance(annotation, ast.Subscript) or (_dotted_name(annotation.value) or "").split(".")[-1] != "When":
            return None
        items = list(annotation.slice.elts) if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
        if len(items) != 2:
            self.graph._error(self.module, annotation, "When requires a condition and a type")
        return items[0], items[1]


class _ReferenceRewriter(ast.NodeTransformer):
    def __init__(self, module: _Module, emitted_names: dict[tuple[Path, str], str]):
        self.module = module
        self.emitted_names = emitted_names
        self._locals: set[str] = set()

    def _resolve(self, node: ast.expr) -> ast.expr:
        if getattr(node, "_vernon_emitted", False):
            return node
        if isinstance(node, ast.Name):
            imported = self.module.symbol_imports.get(node.id)
            if imported:
                target, symbol = imported
                if (target.path, symbol) in self.emitted_names:
                    return copy_location(ast.Name(id=self.emitted_names[(target.path, symbol)], ctx=node.ctx), node)
                return node
            if node.id in self.module.definitions:
                misuse = _handle_member_misuse(self.module.definitions[node.id], node.id)
                if misuse is not None and not getattr(node, "_vernon_handle_internal", False):
                    self._error(node, misuse)
                return copy_location(
                    ast.Name(
                        id=self.emitted_names[(self.module.path, node.id)],
                        ctx=node.ctx,
                    ),
                    node,
                )
            if (node.id in self.module.const_tables or node.id in self.module.union_aliases) and (
                self.module.path,
                node.id,
            ) in self.emitted_names:
                return copy_location(
                    ast.Name(id=self.emitted_names[(self.module.path, node.id)], ctx=node.ctx),
                    node,
                )
            return node
        if isinstance(node, ast.Attribute):
            dotted = _dotted_name(node) or ""
            for alias, target in self.module.module_imports.items():
                prefix = alias + "."
                if not dotted.startswith(prefix):
                    continue
                symbol = dotted.removeprefix(prefix)
                if "." in symbol:
                    continue
                if (symbol in target.const_tables or symbol in target.union_aliases) and (
                    target.path,
                    symbol,
                ) in self.emitted_names:
                    return copy_location(ast.Name(id=self.emitted_names[(target.path, symbol)], ctx=node.ctx), node)
                if symbol not in target.definitions:
                    self._error(node, f"module '{target.name}' has no symbol '{symbol}'")
                misuse = _handle_member_misuse(target.definitions[symbol], symbol)
                if misuse is not None:
                    self._error(node, misuse)
                return copy_location(ast.Name(id=self.emitted_names[(target.path, symbol)], ctx=node.ctx), node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if isinstance(node.ctx, ast.Load) and node.id not in self._locals:
            imported = self.module.symbol_imports.get(node.id)
            if imported is not None:
                target, symbol = imported
                if symbol in target.const_tables and (target.path, symbol) in self.emitted_names:
                    return copy_location(ast.Name(id=self.emitted_names[(target.path, symbol)], ctx=node.ctx), node)
            if node.id in self.module.const_tables and (self.module.path, node.id) in self.emitted_names:
                return copy_location(ast.Name(id=self.emitted_names[(self.module.path, node.id)], ctx=node.ctx), node)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        if isinstance(node.ctx, ast.Load):
            dotted = _dotted_name(node) or ""
            for alias, target in self.module.module_imports.items():
                prefix = alias + "."
                if dotted.startswith(prefix):
                    symbol = dotted.removeprefix(prefix)
                    if (
                        "." not in symbol
                        and symbol in target.const_tables
                        and (target.path, symbol) in self.emitted_names
                    ):
                        return copy_location(ast.Name(id=self.emitted_names[(target.path, symbol)], ctx=node.ctx), node)
        return self.generic_visit(node)

    def _rewrite_annotation(self, node: ast.expr | None) -> ast.expr | None:
        if node is None:
            return None

        class AnnotationRewriter(ast.NodeTransformer):
            def __init__(self, owner: _ReferenceRewriter):
                self.owner = owner

            def visit_Name(self, value: ast.Name) -> ast.expr:
                return self.owner._resolve(value)

            def visit_Attribute(self, value: ast.Attribute) -> ast.expr:
                value = self.generic_visit(value)
                assert isinstance(value, ast.Attribute)
                return self.owner._resolve(value)

        return AnnotationRewriter(self).visit(node)

    def visit_Call(self, node: ast.Call) -> ast.expr:
        static = self._handle_static(node.func)
        node = self.generic_visit(node)
        assert isinstance(node, ast.Call)
        node.func = static if static is not None else self._resolve(node.func)
        return node

    def visit_MatchClass(self, node: ast.MatchClass) -> ast.AST:
        node = self.generic_visit(node)
        assert isinstance(node, ast.MatchClass)
        node.cls = self._resolve(node.cls)
        return node

    def _handle_static(self, func: ast.expr) -> ast.expr | None:
        """`World.create`, a static extern of a handle class, as the extern's emitted name."""

        if not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)):
            return None
        owner, name = self.module, func.value.id
        imported = self.module.symbol_imports.get(name)
        if imported:
            owner, name = imported
        extern = getattr(owner.definitions.get(name), "_vernon_handle_statics", {}).get(func.attr)
        if extern is None:
            return None
        return copy_location(ast.Name(id=self.emitted_names[(owner.path, extern)], ctx=ast.Load()), func)

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.annotation = self._rewrite_annotation(node.annotation)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        original_name = node.name
        node.name = self.emitted_names.get((self.module.path, original_name), original_name)
        previous_locals = self._locals
        self._locals = {arg.arg for arg in node.args.args}
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                self._locals.add(sub.id)
            elif isinstance(sub, ast.MatchAs) and sub.name is not None:
                self._locals.add(sub.name)
        try:
            node.args = self.visit(node.args)
            node.returns = self._rewrite_annotation(node.returns)
            node.body = [self.visit(statement) for statement in node.body]
        finally:
            self._locals = previous_locals
        # The one decorator option naming a definition: a scoped extern's closer.
        for decorator in node.decorator_list:
            for keyword in decorator.keywords if isinstance(decorator, ast.Call) else ():
                if keyword.arg == "closed_by":
                    keyword.value = self._resolve(keyword.value)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        original_name = node.name
        is_top_level = (self.module.path, original_name) in self.emitted_names and any(
            _decorator_name(item) in _CLASS_DECORATORS for item in node.decorator_list
        )
        if is_top_level:
            node.name = self.emitted_names[(self.module.path, original_name)]
        rewritten: list[ast.stmt] = []
        for statement in node.body:
            if isinstance(statement, ast.FunctionDef):
                previous_locals = self._locals
                self._locals = {arg.arg for arg in statement.args.args}
                for sub in ast.walk(statement):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        self._locals.add(sub.id)
                    elif isinstance(sub, ast.MatchAs) and sub.name is not None:
                        self._locals.add(sub.name)
                try:
                    statement.args = self.visit(statement.args)
                    statement.returns = self._rewrite_annotation(statement.returns)
                    statement.body = [self.visit(value) for value in statement.body]
                finally:
                    self._locals = previous_locals
                rewritten.append(statement)
            else:
                rewritten.append(self.visit(statement))
        node.body = rewritten
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        node.annotation = self._rewrite_annotation(node.annotation)
        if node.value is not None:
            node.value = self.visit(node.value)
        return node

    def _error(self, node: ast.AST, message: str) -> None:
        raise CompileError(message, node_location(node, str(self.module.path)))


class ModuleGraph:
    """Loads project-local DSL modules as source without executing Python."""

    def __init__(
        self,
        input_path: str | Path,
        specializations: tuple[SpecializationAssignment, ...] = (),
        entry: str | None = None,
    ):
        self.input_path = Path(input_path).resolve()
        # Type identities are module names relative to the project root, so only a real root makes them portable.
        # Without one, imports and display paths fall back to the input's directory.
        self.project_root = project_root(self.input_path.parent)
        self.search_root = self.project_root or self.input_path.parent
        self.specializations = specializations
        self.specialization_values = {assignment.name: assignment.value for assignment in specializations}
        self.type_assignments = {
            assignment.name: str(assignment.value) for assignment in specializations if assignment.type == "type"
        }
        self.type_sources = {
            assignment.name: assignment.type_source.resolve()
            for assignment in specializations
            if assignment.type == "type" and assignment.type_source is not None
        }
        self.entry = entry
        self.modules: dict[Path, _Module] = {}
        self.order: list[_Module] = []
        self._abi_structs: dict[str, tuple[_Module, ast.ClassDef]] = {}
        self.reachable_symbols: set[tuple[Path, str]] = set()
        self._resolving_symbols: list[tuple[Path, str]] = []
        # A folded value depends on other files' constants, so it is cached per graph and not on the shared module.
        self._constant_values: dict[tuple[Path, str], int | float | bool | str | None] = {}
        self._folding_constants: set[tuple[Path, str]] = set()
        self.absent_files = _AbsentFiles()
        # Program-level TypeVar(..., bound=Protocol) bindings to check once all reachable classes are collected.
        self._bound_typevar_checks: list[tuple[_Module, ast.AST, _Module, _SpecializationDecl, _TypeValue]] = []

    def _canonical_module_id(self, module: _Module) -> str:
        """Canonical module prefix for `vd.const` and `TypeVar`, matching runtime `types._canonical_module_id_for_file`."""

        return self._project_module_name(module.path) or module.path.stem

    def _is_file(self, path: Path) -> bool:
        """Probes a candidate source; a miss is recorded because creating that file would change the resolution."""

        if path.is_file():
            return True
        self.absent_files.add(path.absolute())
        return False

    def _project_root(self, start: Path) -> Path | None:
        """`source_identity.project_root`, with every missed `pyproject.toml` recorded."""

        for candidate in (start, *start.parents):
            if self._is_file(candidate / "pyproject.toml"):
                return candidate.resolve()
        return None

    def _project_module_name(self, path: Path) -> str | None:
        """The module name a type identity uses for `path`, as `source_identity.module_identity` names it."""

        name = package_module_name(path, self._is_file)
        if name is not None:
            return name
        root = self._project_root(path.parent)
        return project_module_name(path, root) if root is not None else None

    def discover(self) -> _Module:
        root = self._load_module(self.input_path, self._module_name(self.input_path))
        if self.entry is not None:
            seeds = (self.entry,)
        else:
            seeds = (
                *tuple(
                    name
                    for name, definition in root.definitions.items()
                    if (
                        isinstance(definition, ast.FunctionDef)
                        and any(_decorator_name(item) in _FUNCTION_DECORATORS for item in definition.decorator_list)
                    )
                    or _is_dsl_class(definition)
                ),
                *root.union_aliases,
            )
        for seed in (*seeds, *root.specializations):
            self._touch_symbol(root, seed)
        # A type value's defining module joins the graph as if imported, so its source is a dependency of the key.
        for name, identity in self.type_assignments.items():
            declaration = self._declared_type(root, root.tree, identity, self.type_sources.get(name)).declaration
            if declaration is not None:
                self._touch_symbol(declaration[0], declaration[1].name)
        return root

    def declared_specializations(self) -> dict[str, str]:
        """Maps every reachable specialization name to its kind; requires `discover`."""
        declared: dict[str, str] = {}
        owners: dict[str, tuple[Path, str, _SpecializationDecl]] = {}
        for module in self.modules.values():
            for local, decl in module.specializations.items():
                if (module.path, local) not in self.reachable_symbols:
                    continue
                previous_owner = owners.get(decl.name)
                if previous_owner is not None:
                    prev_path, prev_local, prev_decl = previous_owner
                    if prev_decl.kind != decl.kind:
                        self._error(
                            module,
                            module.tree,
                            f"specialization '{decl.name}' is declared as {prev_decl.kind} and {decl.kind}",
                        )
                    if (prev_path, prev_local) != (module.path, local) and (
                        prev_decl.explicit_key or decl.explicit_key
                    ):
                        self._error(
                            module,
                            module.tree,
                            f"duplicate explicit specialization key '{decl.name}' declared in "
                            f"{self._display_path(prev_path)} and {self._display_path(module.path)}",
                        )
                else:
                    owners[decl.name] = (module.path, local, decl)
                    declared[decl.name] = decl.kind
        return declared

    def _selected_entry_symbol(self, root: _Module) -> tuple[_Module, str] | None:
        if self.entry is None:
            return None
        if self.entry in root.definitions:
            return root, self.entry
        imported = root.symbol_imports.get(self.entry)
        if imported is None:
            imported = self._materialize_import(root, self.entry)
        if imported is None or imported[1] is None:
            return None
        return imported[0], imported[1]

    def load(self) -> LoadedProject:
        root = self.discover()
        declared = self.declared_specializations()
        declared_features = {name for name, kind in declared.items() if kind == "bool"}
        formats = sorted(assignment.name for assignment in self.specializations if assignment.type == "format")
        if formats:
            self._error(
                root,
                root.tree,
                "format specialization(s) select graphics pipeline color target formats only: " + ", ".join(formats),
            )
        unknown = sorted(assignment.name for assignment in self.specializations if assignment.name not in declared)
        if unknown:
            self._error(root, root.tree, "requested undeclared specialization(s): " + ", ".join(unknown))
        for assignment in self.specializations:
            if declared[assignment.name] != assignment.type:
                self._error(
                    root,
                    root.tree,
                    f"specialization '{assignment.name}' is declared as {declared[assignment.name]}, "
                    f"not {assignment.type}",
                )
        emitted_names = self._emitted_names(root)
        selected_entry_symbol = self._selected_entry_symbol(root)
        selected_entry_key = (
            (selected_entry_symbol[0].path, selected_entry_symbol[1]) if selected_entry_symbol is not None else None
        )
        if selected_entry_symbol is not None and self.entry is not None:
            emitted_names[(selected_entry_symbol[0].path, selected_entry_symbol[1])] = self.entry

        body: list[ast.stmt] = []
        function_sources: dict[str, tuple[_Module, ast.FunctionDef]] = {}
        entry_names: set[str] = set()
        host_function_names: set[str] = set()
        library_externs: dict[str, tuple[Path, str, int, str | None]] = {}
        protocol_defs: dict[str, tuple[_Module, str, ast.ClassDef]] = {}
        generic_templates: dict[str, tuple[_Module, ast.ClassDef, tuple[str, ...]]] = {}
        for module in self.order:
            rewriter = _ReferenceRewriter(module, emitted_names)
            for original_name, const_node in module.const_tables.items():
                if (module.path, original_name) not in self.reachable_symbols:
                    continue
                if self._constant_value(module, original_name) is not None:
                    continue
                transformed_const = clone_tree(const_node)
                transformed_const = _Specializer(self, module, emitted_names).visit(transformed_const)
                transformed_const = rewriter.visit(transformed_const)
                assert isinstance(transformed_const, ast.AnnAssign) and isinstance(transformed_const.target, ast.Name)
                transformed_const.target = copy_location(
                    ast.Name(id=emitted_names[(module.path, original_name)], ctx=ast.Store()),
                    transformed_const.target,
                )
                body.append(transformed_const)
            for original_name, union_node in module.union_aliases.items():
                if (module.path, original_name) not in self.reachable_symbols:
                    continue
                rhs = clone_tree(union_node.value)
                assert rhs is not None
                rhs = _Specializer(self, module, emitted_names).visit(rhs)
                assert isinstance(rhs, ast.expr)
                rhs = rewriter._rewrite_annotation(rhs)
                assert rhs is not None
                emitted_alias = copy_location(
                    ast.AnnAssign(
                        target=copy_location(
                            ast.Name(id=emitted_names[(module.path, original_name)], ctx=ast.Store()),
                            union_node,
                        ),
                        annotation=copy_location(ast.Name(id="TypeAlias", ctx=ast.Load()), union_node),
                        value=rhs,
                        simple=1,
                    ),
                    union_node,
                )
                body.append(emitted_alias)
            for original_name, definition in module.definitions.items():
                if (module.path, original_name) not in self.reachable_symbols:
                    continue
                if isinstance(definition, ast.FunctionDef) and original_name in module.host_functions:
                    emitted_name = emitted_names[(module.path, original_name)]
                    function_sources[emitted_name] = (module, definition)
                    host_function_names.add(emitted_name)
                    continue
                if isinstance(definition, ast.ClassDef) and _is_protocol_class(definition):
                    emitted_name = emitted_names[(module.path, original_name)]
                    transformed_proto = clone_tree(definition)
                    transformed_proto = _Specializer(self, module, emitted_names).visit(transformed_proto)
                    transformed_proto = rewriter.visit(transformed_proto)
                    assert isinstance(transformed_proto, ast.ClassDef)
                    transformed_proto.name = emitted_name
                    protocol_defs[emitted_name] = (module, original_name, transformed_proto)
                    continue
                if isinstance(definition, ast.ClassDef) and not _is_dsl_class(definition):
                    continue
                if isinstance(definition, ast.ClassDef) and _generic_class_params(definition):
                    emitted_name = emitted_names[(module.path, original_name)]
                    generic_templates[emitted_name] = (module, definition, _generic_class_params(definition))
                    continue
                transformed = clone_tree(definition)
                transformed = _Specializer(self, module, emitted_names).visit(transformed)
                assert isinstance(transformed, (ast.FunctionDef, ast.ClassDef))
                if module.library is not None and isinstance(transformed, ast.FunctionDef):
                    if _apply_library_symbol(transformed, original_name, module.library):
                        library_externs[emitted_names[(module.path, original_name)]] = (
                            module.path,
                            *module.library,
                            module.library_binding,
                        )
                if isinstance(transformed, ast.FunctionDef):
                    is_entry = any(
                        _decorator_name(decorator) in _STAGE_DECORATORS for decorator in transformed.decorator_list
                    )
                    is_selected_entry = selected_entry_key == (module.path, original_name)
                    if is_entry:
                        entry_names.add(emitted_names[(module.path, original_name)])
                    if module is not root and not is_selected_entry and not _is_host_function(transformed):
                        # Imported entries are retained as private functions.
                        # The call-graph check still remembers their original
                        # stage identity and rejects calls to them. Host functions
                        # and externs keep their decorators, which carry their ABI.
                        # Shared @func(shared=True) helpers keep shared=True so
                        # Host programs can call imported shared helpers too.
                        if not is_entry and is_shared_function(transformed):
                            transformed.decorator_list = [
                                ast.Call(
                                    func=ast.Name(id="func", ctx=ast.Load()),
                                    args=[],
                                    keywords=[ast.keyword(arg="shared", value=ast.Constant(True))],
                                )
                            ]
                        else:
                            transformed.decorator_list = [ast.Name(id="func", ctx=ast.Load())]
                transformed = rewriter.visit(transformed)
                assert isinstance(transformed, (ast.FunctionDef, ast.ClassDef))
                if isinstance(transformed, ast.FunctionDef):
                    function_sources[transformed.name] = (module, definition)
                    if any(_decorator_name(item) == "extern" for item in transformed.decorator_list):
                        # The combined source drops the module's assignments, so an extern keeps the names its
                        # module binds to TypeVar: a parameter annotated with one makes the extern generic.
                        transformed._vernon_type_variables = module.type_variables()  # type: ignore[attr-defined]
                        transformed._vernon_instance_variables = module.instance_type_variables()  # type: ignore[attr-defined]
                    bound_nodes = getattr(transformed, "_vernon_typevar_bound_nodes", None)
                    if bound_nodes:
                        resolved_bounds: dict[str, str] = {}
                        for tv_local, (tv_owner, bound_expr) in bound_nodes.items():
                            proto_mod, proto_cls = self._resolve_protocol(tv_owner, bound_expr)
                            resolved_bounds[tv_local] = emitted_names[(proto_mod.path, proto_cls.name)]
                        transformed._vernon_typevar_bounds = resolved_bounds  # type: ignore[attr-defined]
                body.append(transformed)

        protocols = self._parse_protocols(protocol_defs)
        handle_methods = {
            emitted_names[(module.path, name)]: {
                method: emitted_names[(module.path, extern)]
                for method, extern in _handle_method_externs(definition).items()
            }
            for module in self.order
            for name, definition in module.definitions.items()
            if (module.path, name) in self.reachable_symbols and _handle_method_externs(definition)
        }
        if generic_templates:
            body = self._monomorphize_generic_classes(body, generic_templates, emitted_names, protocols, handle_methods)
        self._validate_bound_typevars(body, emitted_names, protocols, handle_methods)

        # Analysis runs on hoisted methods so pruning and call-graph checks see calls hidden behind receiver syntax.
        # The emitted source keeps methods inside their classes: the frontend hoists them again and needs the
        # method tables to resolve calls on receivers whose type is known only after inference.
        analysis = normalize_struct_methods(ast.Module(body=clone_tree(body), type_ignores=[]), str(root.path))
        analysis_body = analysis.body
        for statement in analysis_body:
            if isinstance(statement, ast.FunctionDef):
                function_sources.setdefault(statement.name, (root, statement))
        if self.entry is not None:
            reachable = self._reachable_functions(
                analysis_body, self.entry, root, {**method_tables(analysis), **handle_methods}
            )
            analysis_body = [
                statement
                for statement in analysis_body
                if not isinstance(statement, ast.FunctionDef) or statement.name in reachable
            ]
            body = self._prune_emitted(body, reachable)
        self._validate_call_graph(analysis_body, function_sources, entry_names, host_function_names)
        combined = fix_missing_locations(ast.Module(body=body, type_ignores=[]))
        if protocols:
            combined._vernon_protocols = protocols  # type: ignore[attr-defined]
        dependency_records = tuple(
            (
                module.path,
                self._display_path(module.path),
                source_text_digest(module.source),
            )
            for module in sorted(self.modules.values(), key=lambda value: self._display_path(value.path))
        )
        python_imports = {
            spec.local_name: spec.module_name
            for module in self.order
            for spec in module.import_specs.values()
            if not spec.level
            and spec.symbol_name is not None
            and spec.local_name not in module.symbol_imports
            and spec.local_name not in module.module_imports
            # An import of a Host source that no reachable code used stays unresolved but is not a Python import.
            and self._find_local_path(module, spec.module_name, spec.level) is None
        }
        return LoadedProject(
            combined,
            tuple((display_path, digest) for _, display_path, digest in dependency_records),
            tuple(sorted(declared_features)),
            tuple((path, digest) for path, _, digest in dependency_records),
            library_externs,
            python_imports,
            handle_methods,
        )

    def _emitted_names(self, root: _Module) -> dict[tuple[Path, str], str]:
        """Names definitions in the combined source: imported helpers carry their module prefix, while a Struct keeps
        its declared name from any module, because host Values, reflection, and manifests name a Struct by its class
        name. So does a handle, an enum, and a Host class, whose C symbols and table entry carry the bare name, so that
        Host modules compiled into one object agree on it. Two reachable such types with one name therefore conflict."""

        emitted_names: dict[tuple[Path, str], str] = {}
        owners: dict[str, Path] = {}
        for module in self.order:
            prefix = "" if module is root else self._symbol_prefix(module)
            for symbol in module.const_tables:
                emitted_names[(module.path, symbol)] = symbol if not prefix else f"{prefix}{symbol}"
            for symbol, union_node in module.union_aliases.items():
                emitted = symbol
                emitted_names[(module.path, symbol)] = emitted
                if (module.path, symbol) not in self.reachable_symbols:
                    continue
                owner = owners.setdefault(emitted, module.path)
                if owner != module.path:
                    self._error(
                        module,
                        union_node,
                        f"conflicting declarations named '{emitted}' in {self._display_path(owner)} and "
                        f"{self._display_path(module.path)}; Structs, handles, unions, and Host classes keep their "
                        "declared names across modules",
                    )
            for symbol, definition in module.definitions.items():
                keeps_name = _is_struct_declaration(definition) or (
                    isinstance(definition, ast.ClassDef)
                    and any(_decorator_name(item) in {"handle", "host", "enum"} for item in definition.decorator_list)
                )
                emitted = symbol if not prefix or keeps_name else f"{prefix}{symbol}"
                emitted_names[(module.path, symbol)] = emitted
                if (module.path, symbol) not in self.reachable_symbols:
                    continue
                owner = owners.setdefault(emitted, module.path)
                if owner != module.path:
                    self._error(
                        module,
                        definition,
                        f"conflicting declarations named '{emitted}' in {self._display_path(owner)} and "
                        f"{self._display_path(module.path)}; Structs, handles, and Host classes keep their declared "
                        "names across modules",
                    )
        return emitted_names

    def _load_module(self, path: Path, name: str) -> _Module:
        path = path.resolve()
        if path in self.modules:
            return self.modules[path]
        # Module names name emitted symbols, so two projects defining the same module would collide.
        emitted = self._module_name(path)
        clash = next((other for other in self.modules if self._module_name(other) == emitted), None)
        if clash is not None:
            raise CompileError(
                f"modules {clash.as_posix()} and {path.as_posix()} share the project module path "
                f"'{self._display_path(path)}'",
                SourceLocation(str(path), 1, 1),
            )
        cached = _module_graph_cache.restore_parsed_module(path)
        if cached is not None:
            cached.name = name
            self.modules[path] = cached
            self.order.append(cached)
            return cached
        try:
            parsed = parsed_source(path)
        except OSError as error:
            raise CompileError(str(error), SourceLocation(str(path), 1, 1)) from None
        except SyntaxError as error:
            raise CompileError(
                error.msg,
                SourceLocation(str(path), error.lineno or 1, error.offset or 1),
            ) from None
        source = parsed.text
        # The graph rewrites its modules' trees, and the parsed tree is shared.
        tree = clone_tree(parsed.tree)
        mark_source_file(tree, str(path))
        hoist_handle_methods(tree, lambda node, message: CompileError(message, node_location(node, str(path))))

        module = _Module(path, name, source, tree)
        self.modules[path] = module
        self._collect_definitions(module)
        self._index_imports(module)
        self.order.append(module)
        _module_graph_cache.store_parsed_module(module)
        return module

    def _collect_definitions(self, module: _Module) -> None:
        for node in module.tree.body:
            if (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value is not None
                and isinstance(node.annotation, ast.Subscript)
                and (_dotted_name(node.annotation.value) or "").split(".")[-1] == "Final"
            ):
                module.const_tables[node.target.id] = node
                module.assignments[node.target.id] = node.value
                continue
            union_alias = _extract_union_alias(node)
            if union_alias is not None and (
                isinstance(node, ast.AnnAssign)
                or not any(
                    isinstance(op, ast.Name) and (op.id in module.assignments or op.id in module.const_tables)
                    for op in (_split_union_operands(union_alias[1]) or ())
                )
            ):
                alias_name, _ = union_alias
                if (
                    alias_name in module.definitions
                    or alias_name in module.union_aliases
                    or module.declares_specialization(alias_name)
                ):
                    self._error(module, node, f"duplicate DSL symbol '{alias_name}'")
                module.union_aliases[alias_name] = node  # type: ignore[assignment]
                continue
            if isinstance(node, ast.Assign):
                self._collect_specialization(module, node)
                if (
                    len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and not module.declares_specialization(node.targets[0].id)
                ):
                    module.assignments[node.targets[0].id] = node.value
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                if _decorator_name(node.value) == "library":
                    self._collect_library(module, node.value)
                continue
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                continue
            if (
                node.name in module.definitions
                or node.name in module.union_aliases
                or module.declares_specialization(node.name)
            ):
                self._error(module, node, f"duplicate DSL symbol '{node.name}'")
            if isinstance(node, ast.FunctionDef):
                decorators = [_decorator_name(decorator) for decorator in node.decorator_list]
                dsl_decorators = [decorator for decorator in decorators if decorator in _FUNCTION_DECORATORS]
                if not dsl_decorators:
                    module.host_functions.add(node.name)
                elif len(decorators) != 1:
                    self._error(
                        module,
                        node,
                        "DSL functions require exactly one of @func, @vertex, @fragment, or @kernel",
                    )
            module.definitions[node.name] = node

    def _collect_library(self, module: _Module, call: ast.Call) -> None:
        if module.library is not None:
            self._error(module, call, "a module declares at most one vd.library")
        if any(
            isinstance(definition, ast.FunctionDef)
            and any(_decorator_name(item) == "extern" for item in definition.decorator_list)
            for definition in module.definitions.values()
        ):
            self._error(module, call, "vd.library precedes the module's externs, whose symbols it names")
        values: dict[str, ast.expr] = dict(zip(("name", "version"), call.args, strict=False))
        if len(call.args) > 2:
            self._error(module, call, "vd.library takes a name, a version, binding= and meta=")
        for keyword in call.keywords:
            if keyword.arg not in {"name", "version", "binding", "meta"} or keyword.arg in values:
                self._error(module, keyword, f"vd.library does not take '{keyword.arg}'")
            values[keyword.arg] = keyword.value  # type: ignore[index]
        name = values.get("name")
        if not (isinstance(name, ast.Constant) and isinstance(name.value, str) and name.value.isidentifier()):
            self._error(module, call, "vd.library's name is a C identifier string")
        version = values.get("version", ast.Constant(value=0))
        if not (
            isinstance(version, ast.Constant)
            and isinstance(version.value, int)
            and not isinstance(version.value, bool)
            and version.value >= 0
        ):
            self._error(module, version, "vd.library's version is a non-negative integer literal")
        binding = values.get("binding")
        if binding is not None:
            if not (
                isinstance(binding, ast.Constant)
                and isinstance(binding.value, str)
                and all(part.isidentifier() for part in binding.value.split("."))
            ):
                self._error(module, binding, "vd.library's binding is a dotted module name literal")
            module.library_binding = binding.value
        module.library = (name.value, version.value)

    def _parse_const_default(self, module: _Module, expr: ast.expr, kind: str) -> bool | int | float | str:
        if kind == "format":
            dotted = _dotted_name(expr)
            if dotted is None:
                self._error(module, expr, "format const default must name a TextureFormat")
            return dotted.split(".")[-1]
        value: object = _NOT_STATIC
        if isinstance(expr, ast.Constant):
            value = expr.value
        elif (
            isinstance(expr, ast.UnaryOp)
            and isinstance(expr.op, (ast.UAdd, ast.USub))
            and isinstance(expr.operand, ast.Constant)
            and type(expr.operand.value) in {int, float}
        ):
            value = -expr.operand.value if isinstance(expr.op, ast.USub) else +expr.operand.value
        if kind == "bool":
            if type(value) is not bool:
                self._error(module, expr, "bool const default must be True or False")
            return value
        if kind == "i32":
            if type(value) is not int or not -(1 << 31) <= value < (1 << 31):
                self._error(module, expr, "i32 const default must be an i32 integer literal")
            return value
        if kind == "u32":
            if type(value) is not int or not 0 <= value < (1 << 32):
                self._error(module, expr, "u32 const default must be a u32 integer literal")
            return value
        if kind in {"f32", "f64"}:
            if type(value) not in {int, float}:
                self._error(module, expr, f"{kind} const default must be a numeric literal")
            import math

            import numpy as np

            if not math.isfinite(float(value)):
                self._error(module, expr, f"{kind} const default must be finite")
            if kind == "f32":
                with np.errstate(over="ignore"):
                    canonical = float(np.float32(value))
                if not math.isfinite(canonical):
                    self._error(module, expr, "f32 const default is outside finite f32 range")
                return 0.0 if canonical == 0.0 else canonical
            canonical = float(value)
            return 0.0 if canonical == 0.0 else canonical
        self._error(module, expr, f"unsupported const default for {kind}")

    def _collect_specialization(self, module: _Module, node: ast.Assign) -> None:
        if not isinstance(node.value, ast.Call):
            return
        declaration = (_dotted_name(node.value.func) or "").split(".")[-1]
        if declaration == "TypeVar":
            if (
                len(node.targets) != 1
                or not isinstance(node.targets[0], ast.Name)
                or not node.value.args
                or not isinstance(node.value.args[0], ast.Constant)
                or not isinstance(node.value.args[0].value, str)
                or not node.value.args[0].value
            ):
                return
            local_name = node.targets[0].id
            tv_name = node.value.args[0].value
            module.typevar_assignments[local_name] = node.value
            bound_expr: ast.expr | None = None
            for keyword in node.value.keywords:
                if keyword.arg == "bound":
                    bound_expr = keyword.value
            # `TypeVar("S", bound=vd.HostClass)` is an extern instance variable, not a type specialization.
            if bound_expr is not None and (_dotted_name(bound_expr) or "").split(".")[-1] == "HostClass":
                return
            if local_name in module.definitions or module.declares_specialization(local_name):
                self._error(module, node, f"invalid or duplicate specialization declaration '{local_name}'")
            spec_name = f"{self._canonical_module_id(module)}:{tv_name}"
            module.specializations[local_name] = _SpecializationDecl(
                spec_name,
                "type",
                bound=bound_expr,
                is_typevar=True,
            )
            return
        if declaration == "const":
            if (
                len(node.targets) != 1
                or not isinstance(node.targets[0], ast.Name)
                or not 2 <= len(node.value.args) <= 3
                or not isinstance(node.value.args[0], ast.Constant)
                or not isinstance(node.value.args[0].value, str)
                or not node.value.args[0].value
            ):
                self._error(
                    module,
                    node,
                    'const declaration must be NAME = const("NAME", TYPE [, default=...] [, key=...])',
                )
            local_name = node.targets[0].id
            const_name = node.value.args[0].value
            kind = (_dotted_name(node.value.args[1]) or "").split(".")[-1]
            if kind == "type":
                self._error(module, node, "type parameters use typing.TypeVar, not vd.const")
            if kind not in _SPECIALIZATION_KINDS - {"type"}:
                self._error(module, node, "const type must be bool, i32, u32, f32, f64, or vd.format")
            default_expr: ast.expr | None = node.value.args[2] if len(node.value.args) == 3 else None
            key_expr: ast.expr | None = None
            for keyword in node.value.keywords:
                if keyword.arg == "default":
                    if default_expr is not None:
                        self._error(module, keyword, "duplicate 'default' argument to vd.const")
                    default_expr = keyword.value
                elif keyword.arg == "key":
                    if key_expr is not None:
                        self._error(module, keyword, "duplicate 'key' argument to vd.const")
                    key_expr = keyword.value
                else:
                    self._error(module, keyword, f"vd.const does not take keyword argument '{keyword.arg}'")
            if key_expr is not None:
                if not isinstance(key_expr, ast.Constant) or not isinstance(key_expr.value, str) or not key_expr.value:
                    self._error(module, key_expr, "vd.const key must be a non-empty string literal")
                spec_name = key_expr.value
                explicit_key = True
            else:
                spec_name = f"{self._canonical_module_id(module)}:{const_name}"
                explicit_key = False
            has_default = default_expr is not None
            default_val = self._parse_const_default(module, default_expr, kind) if default_expr is not None else None
            if local_name in module.definitions or module.declares_specialization(local_name):
                self._error(module, node, f"invalid or duplicate specialization declaration '{local_name}'")
            module.specializations[local_name] = _SpecializationDecl(
                spec_name,
                kind,
                has_default=has_default,
                default=default_val,
                explicit_key=explicit_key,
            )
            return
        if declaration not in {"feature", "specialization"}:
            return
        expected_arguments = 1 if declaration == "feature" else 2
        if (
            len(node.targets) != 1
            or not isinstance(node.targets[0], ast.Name)
            or len(node.value.args) != expected_arguments
            or node.value.keywords
            or not isinstance(node.value.args[0], ast.Constant)
            or not isinstance(node.value.args[0].value, str)
        ):
            self._error(
                module,
                node,
                'specialization declaration must be NAME = feature("NAME") or NAME = specialization("NAME", TYPE)',
            )
        kind = "bool" if declaration == "feature" else (_dotted_name(node.value.args[1]) or "").split(".")[-1]
        if kind not in _SPECIALIZATION_KINDS:
            self._error(module, node, "specialization type must be bool, i32, u32, f32, f64, vd.type, or vd.format")
        local_name = node.targets[0].id
        specialization_name = node.value.args[0].value
        if not specialization_name or local_name in module.definitions or module.declares_specialization(local_name):
            self._error(module, node, f"invalid or duplicate specialization declaration '{local_name}'")
        module.specializations[local_name] = _SpecializationDecl(
            specialization_name,
            kind,
            has_default=(kind == "bool"),
            default=(False if kind == "bool" else None),
        )

    def _index_imports(self, module: _Module) -> None:
        for node in module.tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _host_module(alias.name):
                        continue
                    local_name = alias.asname or alias.name
                    self._add_import_spec(
                        module,
                        _ImportSpec(node, alias.name, 0, local_name),
                    )
            elif isinstance(node, ast.ImportFrom):
                imported_module = node.module or ""
                if node.level == 0 and _host_module(imported_module):
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        self._error(module, alias, "project-local DSL imports must name symbols explicitly")
                    local_name = alias.asname or alias.name
                    self._add_import_spec(
                        module,
                        _ImportSpec(alias, imported_module, node.level, local_name, alias.name),
                    )

    def _add_import_spec(self, module: _Module, spec: _ImportSpec) -> None:
        if module.declares_symbol(spec.local_name) or spec.local_name in module.import_specs:
            self._error(module, spec.node, f"duplicate imported symbol '{spec.local_name}'")
        module.import_specs[spec.local_name] = spec

    def _materialize_import(self, module: _Module, local_name: str) -> tuple[_Module, str | None] | None:
        imported_symbol = module.symbol_imports.get(local_name)
        if imported_symbol is not None:
            return imported_symbol
        imported_module = module.module_imports.get(local_name)
        if imported_module is not None:
            return imported_module, None
        spec = module.import_specs.get(local_name)
        if spec is None:
            return None
        target_path = self._find_local_path(module, spec.module_name, spec.level)
        if target_path is None:
            if spec.level:
                spelling = "." * spec.level + spec.module_name
                self._error(module, spec.node, f"cannot resolve project-local DSL import '{spelling}'")
            return None
        target_name = spec.module_name or target_path.stem
        target = self._load_module(target_path, target_name)
        if spec.symbol_name is None:
            self._add_module_import(module, local_name, target, spec.node)
            return target, None
        symbol = spec.symbol_name
        if not target.declares_symbol(symbol) and (symbol in target.symbol_imports or symbol in target.import_specs):
            forwarded = self._materialize_import(target, symbol)
            if forwarded is not None and forwarded[1] is not None:
                self._add_symbol_import(module, local_name, forwarded[0], forwarded[1], spec.node)
                return forwarded
        if not target.declares_symbol(symbol):
            self._error(module, spec.node, f"module '{target.name}' has no symbol '{symbol}'")
        misuse = _handle_member_misuse(target.definitions.get(symbol), symbol)
        if misuse is not None:
            self._error(module, spec.node, misuse)
        if (
            symbol not in target.definitions
            and symbol not in target.const_tables
            and symbol not in target.union_aliases
            and not target.declares_specialization(symbol)
            and self._constant_value(target, symbol) is None
        ):
            self._error(
                module,
                spec.node,
                f"module '{target.name}' assigns '{symbol}' a value that is not a compile-time constant",
            )
        self._add_symbol_import(module, local_name, target, spec.symbol_name, spec.node)
        return target, spec.symbol_name

    def _touch_symbol(self, module: _Module, name: str) -> None:
        key = (module.path, name)
        if key in self._resolving_symbols:
            cycle_start = self._resolving_symbols.index(key)
            cycle_keys = self._resolving_symbols[cycle_start:] + [key]
            cycle_paths = [path for path, _ in cycle_keys]
            if len(set(cycle_paths)) > 1:
                cycle = " -> ".join(self._display_path(path) for path in cycle_paths)
                self._error(module, module.tree, f"DSL import cycle: {cycle}")
            return
        if key in self.reachable_symbols:
            return
        self.reachable_symbols.add(key)
        self._resolving_symbols.append(key)
        try:
            definition = module.definitions.get(name)
            if definition is not None:
                if not (isinstance(definition, ast.FunctionDef) and name in module.host_functions) and not (
                    isinstance(definition, ast.ClassDef)
                    and not _is_dsl_class(definition)
                    and not _is_protocol_class(definition)
                ):
                    self._follow_references(module, definition)
                # A method call names no extern, and its receiver's type is known only after inference.
                for extern in _handle_externs(definition):
                    self._touch_symbol(module, extern)
                return
            const_table = module.const_tables.get(name)
            if const_table is not None:
                self._follow_references(module, const_table)
                return
            union_alias = module.union_aliases.get(name)
            if union_alias is not None:
                self._follow_references(module, union_alias)
                return
            spec_decl = module.specializations.get(name)
            if spec_decl is not None:
                if spec_decl.bound is not None:
                    self._follow_references(module, spec_decl.bound)
                return
            if module.declares_symbol(name):
                # Folding during discovery loads the modules a constant's value comes from, so they are hashed.
                return
            imported = self._materialize_import(module, name)
            if imported is not None and imported[1] is not None:
                self._touch_symbol(imported[0], imported[1])
        finally:
            self._resolving_symbols.pop()

    def _follow_references(self, module: _Module, node: ast.AST) -> None:
        for value in ast.walk(node):
            if isinstance(value, ast.Attribute):
                dotted = _dotted_name(value) or ""
                root, separator, remainder = dotted.partition(".")
                if separator and root in module.import_specs:
                    imported = self._materialize_import(module, root)
                    if imported is not None and imported[1] is None:
                        symbol = remainder.split(".", 1)[0]
                        if imported[0].declares_symbol(symbol):
                            self._touch_symbol(imported[0], symbol)
            elif isinstance(value, ast.Name) and isinstance(value.ctx, ast.Load):
                if module.declares_symbol(value.id) or value.id in module.import_specs:
                    self._touch_symbol(module, value.id)

    def _find_local_path(self, module: _Module, dotted: str, level: int) -> Path | None:
        parts = tuple(part for part in dotted.split(".") if part)
        bases: list[Path] = []
        if level:
            base = module.path.parent
            for _ in range(level - 1):
                base = base.parent
            bases.append(base)
        else:
            # A module from another project (a type value's) imports absolutely from its own project root first; a
            # package module also from the directory its package is imported from, as with a `src/` layout.
            own_root = self._project_root(module.path.parent)
            package_root = import_root(module.path, self._is_file)
            bases.extend(
                (
                    module.path.parent,
                    *((package_root,) if package_root is not None else ()),
                    *((own_root,) if own_root is not None else ()),
                    self.search_root,
                )
            )
        for base in dict.fromkeys(bases):
            candidate = base.joinpath(*parts)
            paths = (candidate.with_suffix(".py"), candidate / "__init__.py")
            for path in paths:
                if self._is_file(path):
                    return path.resolve()
        return None if level else self._find_installed(parts)

    def _find_installed(self, parts: tuple[str, ...]) -> Path | None:
        """The source of another installed package's module, found as Python would import it but without running
        anything: on `sys.path`, then through the finders of editable installs. A module that does not import
        vernon_dsl is a Python import Host code does not reach, such as `numpy` or the standard library."""

        if not parts or parts[0] in sys.stdlib_module_names:
            return None
        for entry in sys.path:
            base = Path(entry or ".")
            if not base.is_dir():
                continue
            candidate = base.joinpath(*parts)
            for path in (candidate.with_suffix(".py"), candidate / "__init__.py"):
                if self._is_file(path):
                    return path.resolve() if _imports_vernon_dsl(path) else None
        dotted = ".".join(parts)
        for finder in sys.meta_path:
            if finder in _STANDARD_FINDERS or not hasattr(finder, "find_spec"):
                continue
            try:
                spec = finder.find_spec(dotted, None)
            except (ImportError, ValueError):
                continue
            if spec is not None:
                origin = Path(spec.origin) if spec.origin else None
                if origin is None or origin.suffix != ".py" or not origin.is_file():
                    return None
                return origin.resolve() if _imports_vernon_dsl(origin) else None
        return None

    def _add_symbol_import(self, module: _Module, local_name: str, target: _Module, symbol: str, node: ast.AST) -> None:
        if (
            module.declares_symbol(local_name)
            or local_name in module.symbol_imports
            or local_name in module.module_imports
        ):
            self._error(module, node, f"duplicate imported symbol '{local_name}'")
        module.symbol_imports[local_name] = (target, symbol)

    def _add_module_import(self, module: _Module, local_name: str, target: _Module, node: ast.AST) -> None:
        if (
            module.declares_symbol(local_name)
            or local_name in module.symbol_imports
            or local_name in module.module_imports
        ):
            self._error(module, node, f"duplicate imported symbol '{local_name}'")
        module.module_imports[local_name] = target

    @staticmethod
    def _named_member(module: _Module, node: ast.AST) -> tuple[_Module, str] | None:
        """The declaring module and symbol `node` names: local, imported by name, or a member of an imported module."""

        if isinstance(node, ast.Name):
            return module.symbol_imports.get(node.id, (module, node.id))
        if isinstance(node, ast.Attribute):
            dotted = _dotted_name(node) or ""
            for alias, target in module.module_imports.items():
                prefix = alias + "."
                if dotted.startswith(prefix):
                    return target, dotted.removeprefix(prefix)
        return None

    def _resolve_specialization_decl(
        self, module: _Module, node: ast.AST
    ) -> tuple[_Module, _SpecializationDecl] | None:
        """Returns `(declaring_module, decl)` of the specialization `node` names, if any."""

        member = self._named_member(module, node)
        if member is None:
            return None
        decl = member[0].specializations.get(member[1])
        return (member[0], decl) if decl is not None else None

    def _resolve_specialization(self, module: _Module, node: ast.AST) -> tuple[str, str] | None:
        """Returns the (name, kind) of the specialization `node` names, if any."""

        resolved = self._resolve_specialization_decl(module, node)
        return (resolved[1].name, resolved[1].kind) if resolved is not None else None

    def _resolve_constant(self, module: _Module, node: ast.AST) -> int | float | bool | str | None:
        """Returns the value of the module constant `node` names, if any."""

        member = self._named_member(module, node)
        return self._constant_value(*member) if member is not None else None

    def _constant_value(self, module: _Module, name: str) -> int | float | bool | str | None:
        """The compile-time value of the top-level assignment `name`, or None when it does not fold to a scalar or a
        `str`."""

        expression = module.assignments.get(name)
        if expression is None:
            return None
        key = (module.path, name)
        if key in self._constant_values:
            return self._constant_values[key]
        if key in self._folding_constants:
            self._error(module, expression, f"module constant '{name}' depends on itself")
        self._folding_constants.add(key)
        try:
            value = _fold_static(
                expression,
                lambda leaf: self._constant_leaf(module, leaf),
                lambda at, message: self._error(module, at, message),
            )
        finally:
            self._folding_constants.discard(key)
        folded = value if isinstance(value, (bool, int, float, str)) else None
        self._constant_values[key] = folded
        return folded

    def _constant_leaf(self, module: _Module, node: ast.Name | ast.Attribute) -> object:
        self._materialize_reference(module, node)
        value = self._resolve_constant(module, node)
        return _NOT_STATIC if value is None else value

    def _scalar_value(self, module: _Module, node: ast.AST, decl: _SpecializationDecl) -> bool | int | float:
        if decl.kind == "format":
            self._error(
                module,
                node,
                f"format specialization '{decl.name}' selects a pipeline color target format and is not visible to "
                "device code",
            )
        if decl.name in self.specialization_values:
            value = self.specialization_values[decl.name]
            if decl.kind == "bool":
                return value is True
            assert isinstance(value, (int, float))
            return value
        if decl.has_default:
            assert isinstance(decl.default, (bool, int, float))
            return decl.default
        self._error(module, node, f"missing specialization '{decl.name}'")

    def _record_bound_typevar_check(
        self,
        use_module: _Module,
        use_node: ast.AST,
        decl_module: _Module,
        decl: _SpecializationDecl,
        bound: _TypeValue,
    ) -> None:
        self._bound_typevar_checks.append((use_module, use_node, decl_module, decl, bound))

    def _resolve_protocol(self, module: _Module, node: ast.expr) -> tuple[_Module, ast.ClassDef]:
        self._materialize_reference(module, node)
        resolved = self._resolve_class(module, node)
        if resolved is None or not _is_protocol_class(resolved[1]):
            name = _dotted_name(node) or ast.unparse(node)
            self._error(module, node, f"TypeVar bound '{name}' must be a Protocol class")
        return resolved

    def _type_value(self, module: _Module, node: ast.AST, name: str) -> _TypeValue:
        identity = self.type_assignments.get(name)
        if identity is None:
            self._error(module, node, f"missing type specialization '{name}'")
        return self._declared_type(module, node, identity, self.type_sources.get(name))

    def _bound_type(self, module: _Module, node: ast.AST) -> _TypeValue | None:
        """The type value bound to the type specialization `node` names, if it names one."""

        resolved = self._resolve_specialization_decl(module, node)
        if resolved is None or resolved[1].kind != "type":
            return None
        return self._type_value(module, node, resolved[1].name)

    def _declared_type(
        self, module: _Module, node: ast.AST, identity: str, declared_in: Path | None = None
    ) -> _TypeValue:
        """Resolves a canonical type identity: a scalar name, or `<module>:<Class>` loaded from its defining source.

        `declared_in` is the file the caller found the type in. Without it, the module is looked up under this
        program's project root, which only finds types of the same project.
        """

        if identity in SCALAR_TYPES or identity == "str":
            return _TypeValue(identity)
        module_name, separator, class_name = identity.partition(":")
        if not separator:
            self._error(module, node, f"type value has no portable identity: '{identity}' is not '<module>:<Class>'")
        if declared_in is not None:
            if self._project_module_name(declared_in) != module_name:
                self._error(
                    module,
                    node,
                    f"type value '{identity}' does not name its declaring module {declared_in.as_posix()}",
                )
            source: Path | None = declared_in
        else:
            source = project_module_path(module_name, self.project_root) if self.project_root is not None else None
            if (source is None or not self._is_file(source)) and all(
                part.isidentifier() for part in module_name.split(".")
            ):
                source = self._find_local_path(module, module_name, 0)
        if source is None or not self._is_file(source):
            self._error(module, node, f"type value has no portable identity: '{identity}' names no source module")
        owner = self._load_module(source, module_name)
        declaration = owner.definitions.get(class_name)
        if not isinstance(declaration, ast.ClassDef) or not _is_dsl_class(declaration):
            self._error(
                module, node, f"type specialization requires a declared type or scalar type; '{identity}' is not one"
            )
        return _TypeValue(identity, (owner, declaration))

    def _materialize_reference(self, module: _Module, node: ast.AST) -> str:
        """Materializes the import a dotted reference starts with; returns the spelling after that first name."""

        head, _, member = (_dotted_name(node) or "").partition(".")
        if head in module.import_specs:
            self._materialize_import(module, head)
        return member

    def _type_reference(self, module: _Module, node: ast.AST) -> tuple[str, Path | None] | None:
        """The identity of the scalar type or declared class `node` names and the file declaring a class,
        materializing imports on the way."""

        spelling = _dotted_name(node) or ""
        if spelling.split(".")[-1] in SCALAR_TYPES or spelling.split(".")[-1] == "str":
            return spelling.split(".")[-1], None
        member = self._materialize_reference(module, node)
        resolved = self._resolve_class(module, node) if "." not in member else None
        if resolved is None or not _is_dsl_class(resolved[1]):
            return None
        owner, declaration = resolved
        module_name = self._project_module_name(owner.path)
        if module_name is None:
            self._error(
                module,
                node,
                f"type value has no portable identity: '{declaration.name}' is not defined under a project root",
            )
        return f"{module_name}:{declaration.name}", owner.path

    def _parse_abi_type(self, module: _Module, node: ast.AST) -> ConcreteType:
        if isinstance(node, ast.Subscript) and (_dotted_name(node.value) or "").split(".")[-1] == "Annotated":
            items = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            if not items:
                raise ValueError("Annotated interface type is empty")
            return self._parse_abi_type(module, items[0])

        spelling = (_dotted_name(node) or "").split(".")[-1]
        scalar = SCALAR_ALIASES.get(spelling, spelling)
        if scalar in SCALAR_TYPES:
            return ConcreteType("scalar", scalar)
        bound = self._bound_type(module, node)
        if bound is not None and bound.declaration is None:
            return ConcreteType("scalar", bound.identity)
        structure = self._resolve_struct_type(module, node)
        if structure is not None:
            owner, declaration = structure
            identity = f"{owner.path.as_posix()}::{declaration.name}"
            self._abi_structs[identity] = structure
            return ConcreteType("struct", identity)
        if not isinstance(node, ast.Subscript):
            raise ValueError(f"'{spelling or ast.dump(node)}' is not an ABI-stable interface Value")

        constructor = (_dotted_name(node.value) or "").split(".")[-1]
        arguments = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        if constructor == "Tuple":
            if not arguments:
                raise ValueError("Tuple interface Value requires at least one element")
            return ConcreteType("tuple", "Tuple", tuple(self._parse_abi_type(module, item) for item in arguments))
        if constructor not in {"Tensor", "Vector", "Matrix"}:
            raise ValueError(f"'{constructor}' is not an ABI-stable interface Value")
        rank = {"Vector": 1, "Matrix": 2}.get(constructor)
        if not arguments:
            raise ValueError(f"{constructor} requires an element type")
        element = self._parse_abi_type(module, arguments[0])
        if constructor == "Tensor" and len(arguments) == 2 and isinstance(arguments[1], ast.Tuple):
            dimensions = list(arguments[1].elts)
        else:
            dimensions = arguments[1:]
        if rank is not None and len(dimensions) != rank:
            raise ValueError(f"{constructor} requires {rank} static dimension(s)")
        shape: list[int] = []
        for dimension in dimensions:
            value = self._constant_int(module, dimension)
            if value is None or value <= 0:
                raise ValueError(f"{constructor} interface dimensions must be positive integer literals")
            shape.append(value)
        return ConcreteType("tensor", "Tensor", (element, *shape))

    def _resolve_struct_type(self, module: _Module, node: ast.AST) -> tuple[_Module, ast.ClassDef] | None:
        resolved = self._resolve_class(module, node)
        if resolved is None or not _is_struct_declaration(resolved[1]):
            return None
        return resolved

    def _resolve_class(self, module: _Module, node: ast.AST) -> tuple[_Module, ast.ClassDef] | None:
        bound = self._bound_type(module, node)
        if bound is not None:
            return bound.declaration
        if isinstance(node, ast.Name):
            local = module.definitions.get(node.id)
            if isinstance(local, ast.ClassDef):
                return module, local
            imported = module.symbol_imports.get(node.id)
            if imported is not None:
                owner, name = imported
                declaration = owner.definitions.get(name)
                if isinstance(declaration, ast.ClassDef):
                    return owner, declaration
            return None
        if isinstance(node, ast.Attribute):
            dotted = _dotted_name(node) or ""
            for alias, owner in module.module_imports.items():
                prefix = alias + "."
                if not dotted.startswith(prefix):
                    continue
                name = dotted.removeprefix(prefix)
                declaration = owner.definitions.get(name)
                if isinstance(declaration, ast.ClassDef):
                    return owner, declaration
        return None

    def _struct_abi_fields(self, identity: str) -> tuple[tuple[str, ConcreteType], ...]:
        resolved = self._abi_structs.get(identity)
        if resolved is None:
            raise ValueError(f"unresolved Struct '{identity}'")
        module, declaration = resolved
        fields: list[tuple[str, ConcreteType]] = []
        for statement in declaration.body:
            if not isinstance(statement, ast.AnnAssign) or not isinstance(statement.target, ast.Name):
                continue
            fields.append((statement.target.id, self._parse_abi_type(module, statement.annotation)))
        return tuple(fields)

    def _constant_int(self, module: _Module, node: ast.AST) -> int | None:
        value = node.value if isinstance(node, ast.Constant) else self._resolve_constant(module, node)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    def _reachable_functions(
        self, body: list[ast.stmt], entry: str, root: _Module, methods: dict[str, dict[str, str]]
    ) -> set[str]:
        functions = {statement.name: statement for statement in body if isinstance(statement, ast.FunctionDef)}
        selected = functions.get(entry)
        if selected is None or not any(
            _decorator_name(decorator) in _STAGE_DECORATORS | {"host"} for decorator in selected.decorator_list
        ):
            self._error(root, root.tree, f"unknown shader entry point '{entry}'")
        # A method call left on its receiver resolves only after inference, so it keeps every same-named method.
        helpers_by_method: dict[str, set[str]] = {}
        for table in methods.values():
            for method, helper in table.items():
                helpers_by_method.setdefault(method, set()).add(helper)
        # Host class methods stay in their class until the Host frontend hoists them, under the same helper names.
        for statement in body:
            if isinstance(statement, ast.ClassDef) and any(
                _decorator_name(decorator) == "host" for decorator in statement.decorator_list
            ):
                for member in statement.body:
                    if isinstance(member, ast.FunctionDef):
                        helper = f"{statement.name}__{member.name}"
                        functions.setdefault(helper, member)
                        helpers_by_method.setdefault(member.name, set()).add(helper)
        reachable = {entry}
        pending = [entry]
        while pending:
            current = pending.pop()
            for node in ast.walk(functions[current]):
                # A scoped extern's closer runs where its `with` ends, though no call names it.
                if isinstance(node, ast.keyword) and node.arg == "closed_by" and isinstance(node.value, ast.Name):
                    callees = {node.value.id}
                elif not isinstance(node, ast.Call):
                    continue
                elif isinstance(node.func, ast.Name):
                    callees = {node.func.id}
                elif isinstance(node.func, ast.Attribute):
                    callees = helpers_by_method.get(node.func.attr, set())
                else:
                    continue
                for callee in callees:
                    if callee in functions and callee not in reachable:
                        reachable.add(callee)
                        pending.append(callee)
        return reachable

    @staticmethod
    def _prune_emitted(body: list[ast.stmt], reachable: set[str]) -> list[ast.stmt]:
        pruned: list[ast.stmt] = []
        for statement in body:
            if isinstance(statement, ast.FunctionDef):
                if statement.name in reachable:
                    pruned.append(statement)
            elif _is_dsl_class(statement):
                assert isinstance(statement, ast.ClassDef)
                statement.body = [
                    member
                    for member in statement.body
                    if not isinstance(member, ast.FunctionDef) or f"{statement.name}__{member.name}" in reachable
                ] or [ast.Pass()]
                pruned.append(statement)
        return pruned

    def _validate_call_graph(
        self,
        body: list[ast.stmt],
        function_sources: dict[str, tuple[_Module, ast.FunctionDef]],
        entry_names: set[str],
        host_function_names: set[str],
    ) -> None:
        calls: dict[str, set[str]] = {name: set() for name in function_sources}
        call_nodes: dict[tuple[str, str], ast.Call] = {}
        function_nodes = {statement.name: statement for statement in body if isinstance(statement, ast.FunctionDef)}
        shared_functions = {name for name, node in function_nodes.items() if is_shared_function(node)}
        for statement in body:
            if not isinstance(statement, ast.FunctionDef):
                continue
            if statement.name in shared_functions:
                self._validate_shared_surface(function_sources[statement.name][0], statement)
            for node in ast.walk(statement):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in calls:
                    if node.func.id in host_function_names:
                        module, _ = function_sources[statement.name]
                        self._error(module, node, f"shader helper '{node.func.id}' requires @func")
                    calls[statement.name].add(node.func.id)
                    call_nodes[(statement.name, node.func.id)] = node
                    if statement.name in shared_functions and node.func.id not in shared_functions:
                        module, _ = function_sources[statement.name]
                        self._error(
                            module,
                            node,
                            f"shared function '{statement.name}' cannot call device-only function '{node.func.id}'",
                        )
                    if node.func.id in entry_names:
                        module, _ = function_sources[statement.name]
                        self._error(module, node, f"entry function '{node.func.id}' cannot be called")
                    callee = function_nodes.get(node.func.id)
                    if _is_host_function(callee) and not _is_host_function(statement):
                        module, _ = function_sources[statement.name]
                        kind = _decorator_name(callee.decorator_list[0]) if callee is not None else "host"
                        self._error(
                            module,
                            node,
                            f"device function '{statement.name}' cannot call @{kind} function '{node.func.id}'",
                        )

        states: dict[str, int] = {}
        stack: list[str] = []

        def visit(name: str) -> None:
            states[name] = 1
            stack.append(name)
            for callee in sorted(calls[name]):
                if states.get(callee, 0) == 0:
                    visit(callee)
                elif states.get(callee) == 1:
                    cycle = stack[stack.index(callee) :] + [callee]
                    # Host functions compile to native calls, so they may recurse; device code cannot.
                    if all(_is_host_function(function_nodes.get(member)) for member in cycle):
                        continue
                    module, _ = function_sources[name]
                    self._error(
                        module,
                        call_nodes[(name, callee)],
                        f"recursive DSL call graph: {' -> '.join(cycle)}",
                    )
            stack.pop()
            states[name] = 2

        for name in sorted(calls):
            if states.get(name, 0) == 0:
                visit(name)

    def _validate_shared_surface(self, module: _Module, node: ast.FunctionDef) -> None:
        device_only_names = DEVICE_ONLY_TYPE_NAMES | DEVICE_ONLY_OPERATION_NAMES
        annotations: list[ast.expr] = [
            argument.annotation for argument in node.args.args if argument.annotation is not None
        ]
        if node.returns is not None:
            annotations.append(node.returns)
        for annotation in annotations:
            for value in ast.walk(annotation):
                name = (_dotted_name(value) or "").split(".")[-1]
                if name in device_only_names:
                    self._error(
                        module, value, f"shared function '{node.name}' uses device-only type or annotation '{name}'"
                    )
        for value in ast.walk(node):
            if not isinstance(value, ast.Call):
                continue
            name = (_dotted_name(value.func) or "").split(".")[-1]
            if name in DEVICE_ONLY_OPERATION_NAMES:
                self._error(module, value, f"shared function '{node.name}' uses device-only operation '{name}'")

    def _symbol_prefix(self, module: _Module) -> str:
        normalized = re.sub(r"[^A-Za-z0-9_]", "_", self._module_name(module.path))
        return f"__vernon_{normalized}__"

    def _display_path(self, path: Path) -> str:
        """The checkout-independent name of a module file: relative to this program's root, or for a module of
        another project (a type value's), relative to that project's root."""

        try:
            return path.relative_to(self.search_root).as_posix()
        except ValueError:
            pass
        own_root = self._project_root(path.parent)
        if own_root is not None:
            try:
                return path.relative_to(own_root).as_posix()
            except ValueError:
                pass
        package_root = import_root(path, self._is_file)
        if package_root is not None:
            return path.relative_to(package_root).as_posix()
        return path.as_posix()

    def _parse_protocols(self, protocol_defs: Mapping[str, tuple[_Module, str, ast.ClassDef]]) -> dict[str, Any]:
        from .frontend.protocol_check import parse_protocol

        specs: dict[str, Any] = {}
        for emitted_name, (module, original_name, node) in protocol_defs.items():
            specs[emitted_name] = parse_protocol(
                node,
                lambda at, msg, mod=module: CompileError(msg, node_location(at, str(mod.path))),
                display_name=original_name,
            )
        return specs

    @staticmethod
    def _mangle_type_arg(node: ast.expr) -> str:
        if isinstance(node, ast.Constant):
            return re.sub(r"[^A-Za-z0-9_]", "_", str(node.value))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left = ModuleGraph._mangle_type_arg(node.left)
            right = ModuleGraph._mangle_type_arg(node.right)
            if right == "None":
                return f"Optional_{left}"
            if left == "None":
                return f"Optional_{right}"
            return f"{left}_or_{right}"
        if isinstance(node, ast.Subscript):
            head = (_dotted_name(node.value) or "T").split(".")[-1]
            items = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            return "_".join([head, *(ModuleGraph._mangle_type_arg(item) for item in items)])
        if isinstance(node, ast.Tuple):
            return "_".join(ModuleGraph._mangle_type_arg(elt) for elt in node.elts)
        dotted = _dotted_name(node)
        if dotted is not None:
            tail = dotted.split(".")[-1]
            return SCALAR_ALIASES.get(tail, tail)
        return re.sub(r"[^A-Za-z0-9_]", "_", ast.unparse(node))

    @staticmethod
    def _type_arg_identity(node: ast.expr) -> str:
        dotted = _dotted_name(node)
        if dotted is not None:
            tail = dotted.split(".")[-1]
            return SCALAR_ALIASES.get(tail, tail)
        return ast.unparse(node)

    @staticmethod
    def _strip_generic_bases(bases: list[ast.expr]) -> list[ast.expr]:
        return [
            base
            for base in bases
            if not (
                (isinstance(base, ast.Subscript) and (_dotted_name(base.value) or "").split(".")[-1] == "Generic")
                or (_dotted_name(base) or "").split(".")[-1] == "Generic"
            )
        ]

    def _monomorphize_generic_classes(
        self,
        body: list[ast.stmt],
        templates: Mapping[str, tuple[_Module, ast.ClassDef, tuple[str, ...]]],
        emitted_names: dict[tuple[Path, str], str],
        protocols: Mapping[str, Any],
        handle_methods: Mapping[str, Mapping[str, str]],
    ) -> list[ast.stmt]:
        from .frontend.protocol_check import check_protocol_ast

        class_defs: dict[str, ast.ClassDef] = {stmt.name: stmt for stmt in body if isinstance(stmt, ast.ClassDef)}
        func_defs: dict[str, ast.FunctionDef] = {stmt.name: stmt for stmt in body if isinstance(stmt, ast.FunctionDef)}
        instantiated: dict[str, ast.ClassDef] = {}
        queue: list[ast.AST] = list(body)

        def check_param_bound(tmpl_mod: _Module, param_name: str, arg_node: ast.expr, at: ast.AST) -> None:
            resolved_tv = self._resolve_specialization_decl(tmpl_mod, ast.Name(id=param_name, ctx=ast.Load()))
            if resolved_tv is None or resolved_tv[1].bound is None:
                return
            tv_owner, decl = resolved_tv
            assert decl.bound is not None
            proto_mod, proto_cls = self._resolve_protocol(tv_owner, decl.bound)
            proto_emitted = emitted_names[(proto_mod.path, proto_cls.name)]
            proto_spec = protocols[proto_emitted]
            arg_id = self._type_arg_identity(arg_node)
            concrete_cls = class_defs.get(arg_id) or instantiated.get(arg_id)
            h_methods = (
                {m: func_defs[ext] for m, ext in handle_methods[arg_id].items() if ext in func_defs}
                if arg_id in handle_methods
                else None
            )
            check_protocol_ast(
                proto_spec,
                arg_id,
                concrete_cls,
                at=at,
                error=lambda err_node, msg: CompileError(msg, node_location(err_node, str(self.input_path))),
                handle_methods=h_methods,
            )

        def instantiate(tmpl_name: str, args: list[ast.expr], at: ast.AST) -> str:
            tmpl_mod, tmpl_def, param_names = templates[tmpl_name]
            if len(args) != len(param_names):
                self._error(
                    tmpl_mod,
                    at,
                    f"generic class '{tmpl_name}' expects {len(param_names)} type argument(s), got {len(args)}",
                )
            mangled = f"{tmpl_name}__{'_'.join(self._mangle_type_arg(arg) for arg in args)}"
            if mangled in instantiated:
                return mangled
            local_bindings: dict[str, tuple[str, ast.expr]] = {}
            for param_name, arg_node in zip(param_names, args, strict=True):
                check_param_bound(tmpl_mod, param_name, arg_node, at)
                replacement = clone_tree(arg_node)
                replacement._vernon_emitted = True  # type: ignore[attr-defined]
                local_bindings[param_name] = (self._type_arg_identity(arg_node), replacement)
            clone = clone_tree(tmpl_def)
            clone.bases = self._strip_generic_bases(clone.bases)
            clone = _Specializer(self, tmpl_mod, emitted_names, local_type_bindings=local_bindings).visit(clone)
            assert isinstance(clone, ast.ClassDef)
            clone = _ReferenceRewriter(tmpl_mod, emitted_names).visit(clone)
            assert isinstance(clone, ast.ClassDef)
            clone.name = mangled
            instantiated[mangled] = clone
            class_defs[mangled] = clone
            queue.append(clone)
            return mangled

        class _SubscriptRewriter(ast.NodeTransformer):
            def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
                node.slice = self.visit(node.slice)
                if isinstance(node.value, ast.Name) and node.value.id in templates:
                    raw_args = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                    mangled = instantiate(node.value.id, raw_args, node)
                    return copy_location(ast.Name(id=mangled, ctx=node.ctx), node)
                node.value = self.visit(node.value)
                return node

        rewriter = _SubscriptRewriter()
        cursor = 0
        while cursor < len(queue):
            rewriter.visit(queue[cursor])
            cursor += 1

        if not instantiated:
            return body
        # Place instantiated classes alongside other class definitions before functions.
        classes = [stmt for stmt in body if isinstance(stmt, ast.ClassDef)]
        consts = [stmt for stmt in body if isinstance(stmt, ast.AnnAssign)]
        rest = [stmt for stmt in body if not isinstance(stmt, (ast.ClassDef, ast.AnnAssign))]
        return [*consts, *classes, *instantiated.values(), *rest]

    def _validate_bound_typevars(
        self,
        body: list[ast.stmt],
        emitted_names: dict[tuple[Path, str], str],
        protocols: Mapping[str, Any],
        handle_methods: Mapping[str, Mapping[str, str]],
    ) -> None:
        if not self._bound_typevar_checks:
            return
        from .frontend.protocol_check import check_protocol_ast

        class_defs = {stmt.name: stmt for stmt in body if isinstance(stmt, ast.ClassDef)}
        func_defs = {stmt.name: stmt for stmt in body if isinstance(stmt, ast.FunctionDef)}
        checked: set[tuple[str, str]] = set()
        for use_module, use_node, decl_module, decl, bound in self._bound_typevar_checks:
            assert decl.bound is not None
            proto_mod, proto_cls = self._resolve_protocol(decl_module, decl.bound)
            proto_emitted = emitted_names[(proto_mod.path, proto_cls.name)]
            key = (bound.identity, proto_emitted)
            if key in checked:
                continue
            checked.add(key)
            proto_spec = protocols[proto_emitted]
            if bound.declaration is None:
                concrete_name = bound.identity
                concrete_cls = None
                h_methods = None
            else:
                emitted_cls_name = emitted_names[(bound.declaration[0].path, bound.declaration[1].name)]
                concrete_name = bound.declaration[1].name
                concrete_cls = class_defs.get(emitted_cls_name)
                h_methods = (
                    {m: func_defs[ext] for m, ext in handle_methods[emitted_cls_name].items() if ext in func_defs}
                    if emitted_cls_name in handle_methods
                    else None
                )
            check_protocol_ast(
                proto_spec,
                concrete_name,
                concrete_cls,
                at=use_node,
                error=lambda err_node, msg, mod=use_module: CompileError(msg, node_location(err_node, str(mod.path))),
                handle_methods=h_methods,
            )

    def _module_name(self, path: Path) -> str:
        """A module of a regular package is named by its import name, wherever it is installed."""

        name = package_module_name(path, self._is_file)
        if name is not None:
            return name
        return self._display_path(path).removesuffix(".py").replace("/", ".")

    @staticmethod
    def _error(module: _Module, node: ast.AST, message: str) -> NoReturn:
        raise CompileError(message, node_location(node, str(module.path)))


def _load_project_graph(
    input_path: str | Path, specializations: tuple[SpecializationAssignment, ...], entry: str | None
) -> tuple[ModuleGraph, _Module]:
    graph = ModuleGraph(input_path, specializations, entry)
    if _module_graph_cache.restore(graph):
        return graph, graph.modules[graph.input_path]
    root = graph.discover()
    _module_graph_cache.store(graph)
    return graph, root


def load_project(
    input_path: str | Path,
    specializations: tuple[SpecializationAssignment, ...] = (),
    entry: str | None = None,
) -> LoadedProject:
    graph, _ = _load_project_graph(input_path, specializations, entry)
    return graph.load()


def specialize_module_ast(
    input_path: str | Path,
    specializations: tuple[SpecializationAssignment, ...] = (),
) -> tuple[ast.Module | None, dict[str, Any]]:
    """Specializes `input_path`'s Python AST for Host Python mode parity (§4.5).

    Returns `(None, {})` when the module has no active specializations, `vd.const`/`vd.When`/`vd.static`, or
    `Generic[...]` classes to transform, letting Python mode execute the unmodified AST.
    Otherwise runs the same `_Specializer` pass (static `if` pruning, `When` field/parameter removal, `vd.static`
    unrolling, `vd.const`/`TypeVar` substitution) and monomorphizes `Generic[...]` classes into concrete classes.
    """

    graph = ModuleGraph(input_path, specializations, None)
    root = graph.discover()
    has_work = bool(specializations) or any(m.specializations for m in graph.modules.values())
    if not has_work:
        for node in ast.walk(root.tree):
            if isinstance(node, ast.ClassDef) and _generic_class_params(node):
                has_work = True
                break
            if isinstance(node, ast.Subscript) and (_dotted_name(node.value) or "").split(".")[-1] == "When":
                has_work = True
                break
            if isinstance(node, ast.Call) and call_name(node.func) == "static":
                has_work = True
                break
    if not has_work:
        return None, {}

    # Build emitted names mapping for Python mode: local classes keep their name; bound external type values are
    # injected into the module's globals under `_vh_spec_type_N` so annotations and calls resolve to the exact class.
    extra_globals: dict[str, Any] = {}
    emitted_names: dict[tuple[Path, str], str] = {}
    for module in graph.order:
        for sym in module.definitions:
            emitted_names[(module.path, sym)] = sym
        for sym in module.const_tables:
            emitted_names[(module.path, sym)] = sym
        for sym in module.union_aliases:
            emitted_names[(module.path, sym)] = sym
    for idx, assignment in enumerate(specializations):
        if assignment.type != "type":
            continue
        bound = graph._declared_type(root, root.tree, str(assignment.value), graph.type_sources.get(assignment.name))
        if assignment.type_value is not None:
            alias = f"_vh_spec_type_{idx}"
            extra_globals[alias] = assignment.type_value
            if bound.declaration is not None:
                emitted_names[(bound.declaration[0].path, bound.declaration[1].name)] = alias
            else:
                # For scalar type specializations (e.g. vd.i32), bind scalar name in extra_globals if needed.
                extra_globals.setdefault(bound.identity, assignment.type_value)

    tree = clone_tree(root.tree)
    specializer = _Specializer(graph, root, emitted_names)
    templates: dict[str, tuple[ast.ClassDef, tuple[str, ...]]] = {}
    new_body: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and _is_dsl_class(stmt) and _generic_class_params(stmt):
            templates[stmt.name] = (stmt, _generic_class_params(stmt))
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
            if isinstance(stmt, ast.ClassDef) and not _is_dsl_class(stmt):
                new_body.append(stmt)
                continue
            transformed = specializer.visit(stmt)
            if isinstance(transformed, list):
                new_body.extend(transformed)
            elif transformed is not None:
                assert isinstance(transformed, ast.stmt)
                new_body.append(transformed)
        elif isinstance(stmt, ast.AnnAssign) or _extract_union_alias(stmt) is not None:
            transformed = specializer.visit(stmt)
            if isinstance(transformed, ast.stmt):
                new_body.append(transformed)
        else:
            new_body.append(stmt)

    if templates:
        instantiated: dict[str, ast.ClassDef] = {}
        by_template: dict[str, list[tuple[tuple[str, ...], str]]] = {name: [] for name in templates}
        queue: list[ast.AST] = list(new_body)

        def instantiate_py(tmpl_name: str, args: list[ast.expr]) -> str:
            tmpl_def, param_names = templates[tmpl_name]
            mangled = f"{tmpl_name}__{'_'.join(ModuleGraph._mangle_type_arg(a) for a in args)}"
            if mangled in instantiated:
                return mangled
            local_bindings = {
                p: (ModuleGraph._type_arg_identity(a), clone_tree(a)) for p, a in zip(param_names, args, strict=True)
            }
            clone = clone_tree(tmpl_def)
            clone.bases = ModuleGraph._strip_generic_bases(clone.bases)
            clone = _Specializer(graph, root, emitted_names, local_type_bindings=local_bindings).visit(clone)
            assert isinstance(clone, ast.ClassDef)
            clone.name = mangled
            instantiated[mangled] = clone
            by_template[tmpl_name].append((tuple(ModuleGraph._mangle_type_arg(a) for a in args), mangled))
            queue.append(clone)
            return mangled

        class _PyGenericRewriter(ast.NodeTransformer):
            def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
                node.slice = self.visit(node.slice)
                if isinstance(node.value, ast.Name) and node.value.id in templates:
                    raw_args = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                    mangled = instantiate_py(node.value.id, raw_args)
                    return copy_location(ast.Name(id=mangled, ctx=node.ctx), node)
                node.value = self.visit(node.value)
                return node

        py_rewriter = _PyGenericRewriter()
        cursor = 0
        while cursor < len(queue):
            py_rewriter.visit(queue[cursor])
            cursor += 1

        # Insert concrete monomorphized classes right before functions (after existing class declarations).
        insert_at = len(new_body)
        for index, stmt in enumerate(new_body):
            if isinstance(stmt, ast.FunctionDef):
                insert_at = index
                break
        dispatchers: list[ast.stmt] = []
        for tmpl_name, entries in by_template.items():
            # Keep a lightweight Python dispatcher `Tmpl[vd.i32] -> Tmpl__i32` for external callers in Python mode.
            mapping_keys = [ast.Tuple(elts=[ast.Constant(k) for k in key], ctx=ast.Load()) for key, _ in entries]
            mapping_vals = [ast.Name(id=mangled, ctx=ast.Load()) for _, mangled in entries]
            dispatch_src = (
                f"class {tmpl_name}:\n"
                "    _vernon_instances = {}\n"
                "    @classmethod\n"
                "    def __class_getitem__(cls, item):\n"
                "        items = item if isinstance(item, tuple) else (item,)\n"
                "        key = tuple(getattr(x, 'name', getattr(x, '__name__', str(x))) for x in items)\n"
                "        key = tuple({'int': 'i32', 'float': 'f32'}.get(k, k) for k in key)\n"
                "        return cls._vernon_instances[key]\n"
            )
            dispatch_cls = ast.parse(dispatch_src).body[0]
            assert isinstance(dispatch_cls, ast.ClassDef)
            assert isinstance(dispatch_cls.body[0], ast.Assign)
            dispatch_cls.body[0].value = ast.Dict(keys=mapping_keys, values=mapping_vals)
            dispatchers.append(dispatch_cls)
        new_body[insert_at:insert_at] = [*instantiated.values(), *dispatchers]

    tree.body = new_body
    return fix_missing_locations(tree), extra_globals


def project_declared_specializations(
    input_path: str | Path, specializations: tuple[SpecializationAssignment, ...], entry: str
) -> dict[str, str]:
    """Maps every specialization reachable from `entry` to its kind, without checking `specializations` against
    them."""

    graph, _ = _load_project_graph(input_path, specializations, entry)
    return graph.declared_specializations()


def _private_project_root(input_path: str | Path) -> tuple[ModuleGraph, _Module]:
    """A graph that only `input_path` has joined; resolving through it materializes imports, so it never touches
    cached discovery state."""

    graph = ModuleGraph(input_path)
    return graph, graph._load_module(graph.input_path, graph._module_name(graph.input_path))


def project_specialization(input_path: str | Path, expression: ast.expr) -> tuple[str, str] | None:
    """The (name, kind) of the specialization a module-level expression of `input_path` names, local or imported."""

    graph, root = _private_project_root(input_path)
    graph._materialize_reference(root, expression)
    return graph._resolve_specialization(root, expression)


def project_type_reference(input_path: str | Path, expression: ast.expr) -> tuple[str, Path | None] | None:
    """The canonical identity of the type a module-level expression of `input_path` names and the file declaring it,
    read without running it."""

    graph, root = _private_project_root(input_path)
    return graph._type_reference(root, expression)


def resolve_project_entry(input_path: str | Path, entry: str) -> ProjectEntryResolution | None:
    graph, root = _load_project_graph(input_path, (), entry)
    selected = graph._selected_entry_symbol(root)
    if selected is None:
        return None
    definition = selected[0].definitions.get(selected[1])
    if not isinstance(definition, ast.FunctionDef):
        return None
    decorators = frozenset(_decorator_name(decorator) for decorator in definition.decorator_list)
    return ProjectEntryResolution(entry, selected[0].path, decorators)


def clear_project_cache() -> None:
    _module_graph_cache.clear()
    clear_parsed_sources()
