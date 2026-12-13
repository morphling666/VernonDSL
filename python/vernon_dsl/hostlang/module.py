"""A Host module loaded in-process: the development counterpart of linking the AOT object.

The source file runs as an ordinary Python module, and its `@host` classes keep their instances' state in C memory
with the compiled layout. The module's reflection table points at C trampolines into the Python code, so a C++
application reaches development code exactly as it reaches the packaged object.
"""

from __future__ import annotations

import ast
import ctypes
import importlib
import itertools
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..language.ast_utils import dotted_name
from ..source_identity import import_root, package_module_name, source_file_digest
from .aot import HostSources, load_programs, source_paths
from .externs import ExternRegistry, default_registry
from .model import HostProgram, HostStatus
from .native import (
    Entry,
    HostRuntime,
    VhDictRecord,
    VhListRecord,
    address_of,
    check_layout,
    dict_layout,
    initializer,
    insert_dict_entry,
    reserve_record,
)
from .reflect import CLASS, DICT, LIST, OPTIONAL, STORAGE, STR, VARIANT, VhType
from .values import HostError

_HOST_ERROR_CAUGHT = (HostError, ZeroDivisionError, IndexError, KeyError, ValueError, RuntimeError, MemoryError)


def _normalize_host_error(exc: BaseException) -> HostError:
    if isinstance(exc, HostError):
        return exc
    if isinstance(exc, ZeroDivisionError):
        return HostError(int(HostStatus.DIVISION_BY_ZERO), str(exc))
    if isinstance(exc, IndexError):
        return HostError(int(HostStatus.INDEX_OUT_OF_RANGE), str(exc))
    if isinstance(exc, KeyError):
        return HostError(int(HostStatus.KEY_NOT_FOUND), str(exc))
    if isinstance(exc, MemoryError):
        return HostError(int(HostStatus.OUT_OF_MEMORY), str(exc))
    if isinstance(exc, ValueError):
        if "step" in str(exc).lower():
            return HostError(int(HostStatus.INVALID_RANGE_STEP), str(exc))
        return HostError(int(HostStatus.INVALID_VALUE), str(exc))
    if isinstance(exc, RuntimeError):
        return HostError(int(HostStatus.CONTAINER_CHANGED), str(exc))
    return HostError(int(HostStatus.INVALID_VALUE), str(exc))


class _HostTryRewriter(ast.NodeTransformer):
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        self.generic_visit(node)
        name = dotted_name(node.type) if node.type is not None else None
        if name is not None and (name == "HostError" or name.endswith(".HostError")):
            node.type = ast.Name(id="_vh_host_error_types", ctx=ast.Load())
            if node.name is not None:
                normalize = ast.Assign(
                    targets=[ast.Name(id=node.name, ctx=ast.Store())],
                    value=ast.Call(
                        func=ast.Name(id="_vh_normalize_host_error", ctx=ast.Load()),
                        args=[ast.Name(id=node.name, ctx=ast.Load())],
                        keywords=[],
                    ),
                )
                node.body = [normalize, *node.body]
        return node


_MODULE_NAMES = itertools.count()
_ATTACHED: dict[str, HostModule] = {}


def _execute(path: Path, specializations: tuple[Any, ...] = ()) -> types.ModuleType:
    """Runs `path` as a new module. It is registered in `sys.modules` under a unique name, because type annotations
    resolve through the module of the class that declares them; its directory is importable while it runs, as it is
    for a script. A module of a regular package runs in that package, its import root importable, so its relative
    imports and those of its own package import what an ordinary import of it would."""

    from ..module_graph import specialize_module_ast

    name = f"_vernon_host_{path.stem}_{next(_MODULE_NAMES)}"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    package_name = package_module_name(path)
    roots = [str(path.parent)]
    if package_name is not None:
        module.__package__ = package_name if path.name == "__init__.py" else package_name.rpartition(".")[0]
        roots.append(str(import_root(path)))
    sys.modules[name] = module
    added = [root for root in dict.fromkeys(roots) if root not in sys.path]
    sys.path[0:0] = added
    try:
        # Compiled from the text, not through the bytecode cache, which keys on whole-second modification times.
        specialized_tree, extra_globals = specialize_module_ast(path, specializations)
        if specialized_tree is None:
            source_text = path.read_text(encoding="utf-8")
            tree = ast.parse(source_text, filename=str(path))
        else:
            tree = specialized_tree
        tree = _HostTryRewriter().visit(tree)
        ast.fix_missing_locations(tree)
        module.__dict__.update(extra_globals)
        module.__dict__["_vh_host_error_types"] = _HOST_ERROR_CAUGHT
        module.__dict__["_vh_normalize_host_error"] = _normalize_host_error
        exec(compile(tree, str(path), "exec"), module.__dict__)  # noqa: S102
    except BaseException:
        del sys.modules[name]
        raise
    finally:
        for root in added:
            sys.path.remove(root)
    return module


def _execute_all(paths: list[Path], specializations: tuple[Any, ...] = ()) -> list[types.ModuleType]:
    """Runs the sources of one Host module in order. While a later source runs, an import of an earlier one by its
    plain name finds the module run here, so a class one source imports from another is the class this Host module
    binds to its runtime, not a second copy."""

    executed: list[types.ModuleType] = []
    shadowed: dict[str, types.ModuleType | None] = {}
    try:
        for path in paths:
            executed.append(_execute(path, specializations))
            if len(paths) > 1 and path.stem not in shadowed:
                shadowed[path.stem] = sys.modules.get(path.stem)
                sys.modules[path.stem] = executed[-1]
    finally:
        for name, previous in shadowed.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return executed


@dataclass(frozen=True)
class _Source:
    path: Path
    program: HostProgram
    namespace: types.ModuleType

    def defined_classes(self) -> list[str]:
        exported = {symbol for _, symbol in self.program.exports}
        return [name for name, host_class in self.program.classes.items() if host_class.init in exported]

    def resolve_class(self, class_name: str) -> type[Any] | None:
        candidate = getattr(self.namespace, class_name, None)
        if isinstance(candidate, type) and "__vernon_defaults__" in candidate.__dict__:
            return candidate
        dep_paths = {path.resolve() for path, _ in self.program.dependencies}
        for mod in list(sys.modules.values()):
            mod_file = getattr(mod, "__file__", None)
            if mod_file is None:
                continue
            try:
                if Path(mod_file).resolve() not in dep_paths:
                    continue
            except OSError:
                continue
            candidate = getattr(mod, class_name, None)
            if isinstance(candidate, type) and "__vernon_defaults__" in candidate.__dict__:
                return candidate
        return None


def _reload_dependencies(programs: list[HostProgram]) -> None:
    """Re-imports the project modules the programs import whose source changed, so a reload sees their edits."""

    own = {program.source_path for program in programs}
    changed = {
        path.resolve()
        for program in programs
        for path, digest in program.dependencies
        if path.resolve() not in own and source_file_digest(path) != digest
    }
    if not changed:
        return
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve() in changed:
            importlib.reload(module)


class HostModule:
    """Every `@host` function and class of one or more source files, with the externs `registry` binds, behind one
    reflection table as one AOT object holds them. The constructor type-checks the files, then runs each as a new
    Python module; `attach` adopts a module Python already imported."""

    def __init__(
        self,
        sources: HostSources,
        registry: ExternRegistry | None = None,
        *,
        namespace: types.ModuleType | None = None,
        eager: bool = True,
        prefix: str = "vernon_host_",
        name: str | None = None,
        specializations: Any = None,
    ):
        from .frontend import _canonical_specializations

        paths = source_paths(sources)
        if namespace is not None and len(paths) != 1:
            raise ValueError("a namespace is adopted for a single source file")
        self.asset_id: str | None = None
        self.name = name
        self.specializations = _canonical_specializations(specializations)
        self.registry = registry or default_registry()
        programs = load_programs(paths, specializations=self.specializations)
        namespaces = [namespace] if namespace is not None else _execute_all(paths, self.specializations)
        self.sources = [
            _Source(path, program, module) for path, program, module in zip(paths, programs, namespaces, strict=True)
        ]
        self.runtime = HostRuntime(programs, self.registry, self._entry, eager=eager, prefix=prefix, module_name=name)
        defined: set[str] = set()
        for source in self.sources:
            for class_name in source.defined_classes():
                defined.add(class_name)
                cls = getattr(source.namespace, class_name)
                check_layout(cls, source.program)
                cls.__vernon_runtime__ = self.runtime
        for source in self.sources:
            for class_name in source.program.classes:
                if class_name in defined:
                    continue
                cls = source.resolve_class(class_name)
                if cls is not None:
                    check_layout(cls, source.program)
                    if "__vernon_runtime__" not in cls.__dict__:
                        cls.__vernon_runtime__ = self.runtime

    def _single(self) -> _Source:
        if len(self.sources) != 1:
            raise AttributeError("a Host module of several source files has no single program or namespace")
        return self.sources[0]

    @property
    def source_path(self) -> Path:
        return self._single().path

    @property
    def program(self) -> HostProgram:
        return self._single().program

    @property
    def namespace(self) -> types.ModuleType:
        return self._single().namespace

    @classmethod
    def load(
        cls,
        sources: HostSources,
        registry: ExternRegistry | None = None,
        *,
        prefix: str = "vernon_host_",
        specializations: Any = None,
    ) -> HostModule:
        """`prefix` names the table's symbols as an AOT build with the same `--prefix` exports them."""

        return cls(sources, registry, prefix=prefix, specializations=specializations)

    @classmethod
    def from_asset(cls, asset: Any, registry: ExternRegistry | None = None) -> HostModule:
        """Python mode of a Host module Program Asset (`vd.program_asset(program=<module or modules>)`): its sources
        loaded with the asset's prefix and named by its id, so the table matches the cooked object's. An application
        registers `table` under `asset_id` (`vernonRuntimeRegisterStaticHostModule`) to shadow the linked object."""

        if not getattr(asset, "is_host", False):
            raise TypeError("from_asset takes a Host module Program Asset declaration")
        loaded = cls(asset.host_sources, registry, prefix=asset.prefix, name=asset.id)
        loaded.asset_id = asset.id
        return loaded

    @classmethod
    def attach(
        cls, module: types.ModuleType, registry: ExternRegistry | None = None, *, eager: bool = True
    ) -> HostModule:
        """The HostModule of an imported Python module, created once per module; `eager` as for `HostRuntime`."""

        attached = _ATTACHED.get(module.__name__)
        if attached is None or attached.namespace is not module:
            attached = cls(module.__file__, registry, namespace=module, eager=eager)  # type: ignore[arg-type]
            _ATTACHED[module.__name__] = attached
        return attached

    @property
    def table(self) -> Any:
        """The `VhModule` reflection table (`vernon_host/reflect.h`)."""

        return self.runtime.table

    @property
    def errors(self) -> list[BaseException]:
        """Exceptions raised under the table's C entry points, which cannot unwind into their C callers."""

        return self.runtime.errors

    def take_error(self) -> BaseException | None:
        """The exception behind the most recent nonzero status a C caller received, clearing the kept ones, so an
        application reporting that status can chain the Python traceback onto its own error."""

        errors = self.runtime.errors
        error = errors[-1] if errors else None
        errors.clear()
        return error

    @property
    def stale(self) -> bool:
        """Whether a source file the module was built from changed since."""

        return any(
            source_file_digest(path) != digest
            for source in self.sources
            for path, digest in source.program.dependencies
        )

    def reload(self) -> HostModule:
        """The module built and run again from its sources; this one stays usable while its instances are alive."""

        _reload_dependencies([source.program for source in self.sources])
        reloaded = HostModule(
            [source.path for source in self.sources],
            self.registry,
            prefix=self.runtime.prefix,
            name=self.name,
            specializations=self.specializations,
        )
        reloaded.asset_id = self.asset_id
        reloaded.runtime.allocator.value = self.runtime.allocator.value
        return reloaded

    def call(self, name: str, *args: Any) -> Any:
        """Calls the module's `@host` function `name` from Python."""

        for source in self.sources:
            if name in dict(source.program.exports) and name in source.program.functions:
                return self.runtime.invoke(self._entry(name), args)
        raise KeyError(f"the module exports no @host function '{name}'")

    def type(self, name: str) -> VhType:
        table = self.table
        for index in range(table.type_count):
            descriptor = table.types[index].contents
            if descriptor.name.decode() == name:
                return descriptor
        raise KeyError(f"the module has no type '{name}'")

    def new(self, class_name: str) -> Any:
        """A new instance of the class, its fields at their defaults."""

        for source in self.sources:
            if class_name in source.defined_classes():
                return getattr(source.namespace, class_name)()
        raise KeyError(f"the module defines no Host class '{class_name}'")

    def to_json(self, instance: Any) -> dict[str, Any]:
        """The fields of a Host class instance in their JSON form (`value_json`)."""

        from .native import class_runtime
        from .value_json import to_json

        return to_json(class_runtime(type(instance)).descriptor(type(instance).__name__), address_of(instance))

    def from_json(self, instance: Any, value: dict[str, Any]) -> None:
        """Writes the fields `value` names into a Host class instance, checking all of them before writing any."""

        from .native import class_runtime
        from .value_json import from_json

        name = type(instance).__name__
        runtime = class_runtime(type(instance))
        from_json(runtime.descriptor(name), value, address_of(instance), path=name, allocator=runtime.allocator.value)

    def migrate(self, instance: Any) -> Any:
        """A new instance of this module's class of the same name, carrying over the fields of `instance` that kept
        their name and layout, as `vh_migrate` does. Containers and storages move, leaving those of `instance`
        empty."""

        from .native import class_runtime

        name = type(instance).__name__
        migrated = self.new(name)
        _migrate(
            class_runtime(type(instance)).descriptor(name),
            address_of(instance),
            self.runtime.descriptor(name),
            address_of(migrated),
            self.runtime.allocator.value,
        )
        return migrated

    def migrate_from_address(self, from_type_address: int, source_address: int, class_name: str) -> Any:
        """A new instance of this module's class `class_name`, migrating fields directly from a live C instance
        described by the `VhType` at `from_type_address` (such as a Host system owned by an engine schedule)."""

        migrated = self.new(class_name)
        _migrate(
            VhType.from_address(from_type_address),
            source_address,
            self.runtime.descriptor(class_name),
            address_of(migrated),
            self.runtime.allocator.value,
        )
        return migrated

    def entry(self, symbol: str) -> Entry:
        """The Python entry behind the table's symbol `symbol`, unprefixed: a function, a method or an initializer."""

        return self._entry(symbol)

    def _entry(self, symbol: str) -> Entry:
        for source in self.sources:
            for class_name in source.defined_classes():
                host_class = source.program.classes[class_name]
                cls = getattr(source.namespace, class_name)
                if symbol == host_class.init:
                    return initializer(cls)
                for method in host_class.methods:
                    if method.symbol == symbol:
                        return Entry.of(getattr(cls, method.name).__vernon_function__, cls)
        for source in self.sources:
            for class_name, host_class in source.program.classes.items():
                cls = source.resolve_class(class_name)
                if cls is None:
                    continue
                if symbol == host_class.init:
                    return initializer(cls)
                for method in host_class.methods:
                    if method.symbol == symbol:
                        return Entry.of(getattr(cls, method.name).__vernon_function__, cls)
        # A source's own exports first: another source may import a function of the same name.
        owners = sorted(self.sources, key=lambda source: symbol not in dict(source.program.exports))
        for source in owners:
            function = getattr(source.namespace, symbol, None)
            if function is not None and hasattr(function, "function"):
                return Entry.of(function.function)
        raise KeyError(f"the module has no @host function '{symbol}'")


_FINI = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_INIT = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
_DICT_REMOVED = 0xFFFFFFFFFFFFFFFF


def _forget(value_type: VhType, address: int) -> None:
    """Zeroes the container records of a value whose memory moved elsewhere, as `vh_forget` does."""

    if value_type.kind in {LIST, STR, DICT, STORAGE}:
        ctypes.memset(address, 0, value_type.size)
    elif value_type.kind in {OPTIONAL, VARIANT} and value_type.fini:
        ctypes.memset(address, 0, value_type.size)
    elif value_type.kind == CLASS and value_type.fini:
        for index in range(value_type.field_count):
            field = value_type.fields[index]
            _forget(field.type.contents, address + field.offset)


def _can_migrate(old: VhType, new: VhType) -> bool:
    if old.layout_hash == new.layout_hash:
        return True
    if old.kind == CLASS and new.kind == CLASS:
        return True
    if old.kind == LIST and new.kind == LIST:
        return _can_migrate(old.element.contents, new.element.contents)
    if old.kind == DICT and new.kind == DICT:
        return old.key.contents.layout_hash == new.key.contents.layout_hash and _can_migrate(
            old.element.contents, new.element.contents
        )
    return False


def _migrate(from_type: VhType, source: int, to_type: VhType, target: int, allocator: int | None = None) -> None:
    """`vh_migrate`: containers move, releasing the target's defaults and zeroing the source's records; lists and
    dicts of Host classes whose layout changed migrate element-by-element into newly allocated target containers."""

    if from_type.layout_hash == to_type.layout_hash:
        if to_type.fini:
            _FINI(to_type.fini)(target)
        ctypes.memmove(target, source, to_type.size)
        _forget(from_type, source)
        return
    if from_type.kind == CLASS and to_type.kind == CLASS:
        sources = {from_type.fields[index].name: from_type.fields[index] for index in range(from_type.field_count)}
        for index in range(to_type.field_count):
            field = to_type.fields[index]
            previous = sources.get(field.name)
            if previous is None:
                continue
            old, new = previous.type.contents, field.type.contents
            if _can_migrate(old, new):
                _migrate(old, source + previous.offset, new, target + field.offset, allocator)
        return
    if from_type.kind == LIST and to_type.kind == LIST:
        old_elem, new_elem = from_type.element.contents, to_type.element.contents
        if to_type.fini:
            _FINI(to_type.fini)(target)
        src_rec = VhListRecord.from_address(source)
        dst_rec = VhListRecord.from_address(target)
        count = int(src_rec.size)
        if count == 0:
            return
        reserve_record(dst_rec, count, new_elem.size, new_elem.alignment, allocator)
        ctypes.memset(dst_rec.data, 0, count * new_elem.size)
        dst_rec.size = count
        init_fn = _INIT(new_elem.init) if new_elem.init else None
        for index in range(count):
            src_item = src_rec.data + index * old_elem.size
            dst_item = dst_rec.data + index * new_elem.size
            if init_fn is not None:
                status = int(init_fn(dst_item))
                if status != 0:
                    raise HostError(
                        status, f"element initializer failed during migration of '{new_elem.name.decode()}'"
                    )
            _migrate(old_elem, src_item, new_elem, dst_item, allocator)
        return
    if from_type.kind == DICT and to_type.kind == DICT:
        old_key, new_key = from_type.key.contents, to_type.key.contents
        old_val, new_val = from_type.element.contents, to_type.element.contents
        if old_key.layout_hash != new_key.layout_hash:
            return
        if to_type.fini:
            _FINI(to_type.fini)(target)
        src_rec = VhDictRecord.from_address(source)
        dst_rec = VhDictRecord.from_address(target)
        if src_rec.size == 0:
            return
        old_layout = dict_layout(
            (old_key.size, old_key.alignment), (old_val.size, old_val.alignment), old_key.kind == STR
        )
        new_layout = dict_layout(
            (new_key.size, new_key.alignment), (new_val.size, new_val.alignment), new_key.kind == STR
        )
        init_fn = _INIT(new_val.init) if new_val.init else None
        for index in range(int(src_rec.used)):
            src_entry = src_rec.entries + index * old_layout.entry_size
            if ctypes.c_uint64.from_address(src_entry).value == _DICT_REMOVED:
                continue
            src_key = src_entry + old_layout.key_offset
            src_val = src_entry + old_layout.value_offset
            # For str keys, VhListRecord starts with {data, size}, matching VhStrArg.
            dst_entry = insert_dict_entry(dst_rec, src_key, new_layout, allocator)
            dst_val = dst_entry + new_layout.value_offset
            ctypes.memset(dst_val, 0, new_val.size)
            if init_fn is not None:
                status = int(init_fn(dst_val))
                if status != 0:
                    raise HostError(
                        status, f"dict value initializer failed during migration of '{new_val.name.decode()}'"
                    )
            _migrate(old_val, src_val, new_val, dst_val, allocator)


__all__ = ["HostModule", "address_of"]
