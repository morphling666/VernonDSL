"""Host-specific inference mixin (`HostInferenceMixin`).

Handles HostLang-only constructs defined in `specs/language/unified_contract.md` §3:
  - TensorStorage (with Pure SSA elements) and `vd.storage.*` constructors/methods
  - Containers (`list`, `dict`, `str`), comprehensions, f-strings, `deepcopy`, `len`
  - `@vd.host` mutable places, `@vd.handle`, `Optional[T]` & `None` narrowing
  - Host statements (`del`, `with`, `try`/`except HostError`, `raise`), `enumerate`/`zip`/`dict`/`list` loops
  - Host default/keyword call argument binding and 64-bit / bool scalar casts
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ..diagnostics import copy_location
from ..language.ast_utils import assigned_names, call_name, clone_tree, dotted_name
from ..language.slicing import is_slicing
from ..language.syntax import STORAGE_CREATIONS
from .model import HOST_STORAGE_MAX_RANK, BranchMerge, ConcreteType, LiteralType
from .type_solver import InferenceType, default_type, describe, scalar

if TYPE_CHECKING:
    from .inference_core import CoreInference

    _Base = CoreInference
else:
    _Base = object


class HostInferenceMixin(_Base):
    """HostLang-only inference behavior layered over `CoreInference`."""

    host: bool = True

    @staticmethod
    def _none_guard(test: ast.expr, environment: dict[str, InferenceType]) -> tuple[str, ConcreteType, bool] | None:
        """Recognizes `x is not None` / `x is None` / `not (x is None)` on an Optional[T] local.
        Returns `(name, inner_type, narrows_then)`."""
        negated = False
        expr = test
        while isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
            negated = not negated
            expr = expr.operand
        if not isinstance(expr, ast.Compare) or len(expr.ops) != 1 or len(expr.comparators) != 1:
            return None
        op = expr.ops[0]
        if not isinstance(op, (ast.Is, ast.IsNot)):
            return None
        left, right = expr.left, expr.comparators[0]
        if isinstance(right, ast.Constant) and right.value is None and isinstance(left, ast.Name):
            target = left.id
        elif isinstance(left, ast.Constant) and left.value is None and isinstance(right, ast.Name):
            target = right.id
        else:
            return None
        current = environment.get(target)
        if not isinstance(current, ConcreteType) or current.kind != "optional":
            return None
        inner = current.arguments[0]
        assert isinstance(inner, ConcreteType)
        narrows_then = isinstance(op, ast.IsNot)
        if negated:
            narrows_then = not narrows_then
        return (target, inner, narrows_then)

    def _check_container_display(
        self,
        node: ast.List | ast.Dict,
        container_type: ConcreteType,
        environment: dict[str, InferenceType],
    ) -> None:
        if isinstance(node, ast.List):
            element = container_type.arguments[0]
            assert isinstance(element, ConcreteType)
            for item in node.elts:
                item_type = self._expression(item, environment)
                if not self._can_convert(item_type, element):
                    raise self.error(
                        item,
                        f"list element has type {describe(item_type)}, expected {element.spelling}",
                    )
                self._constrain_literal(item, element)
            return
        value = container_type.arguments[1]
        assert isinstance(value, ConcreteType)
        for key_node, val_node in zip(node.keys, node.values, strict=True):
            if key_node is None:
                raise self.error(node, "dict unpacking (**d) is not supported")
            self._dict_key(key_node, container_type, environment)
            val_type = self._expression(val_node, environment)
            if not self._can_convert(val_type, value):
                raise self.error(
                    val_node,
                    f"dict value has type {describe(val_type)}, expected {value.spelling}",
                )
            self._constrain_literal(val_node, value)

    def _check_listcomp(
        self,
        node: ast.ListComp,
        list_type: ConcreteType,
        environment: dict[str, InferenceType],
    ) -> None:
        if len(node.generators) != 1:
            raise self.error(node, "Host list comprehensions support a single 'for' clause")
        gen = node.generators[0]
        if gen.is_async:
            raise self.error(node, "async comprehensions are not supported")
        element = list_type.arguments[0]
        assert isinstance(element, ConcreteType)
        bound = self._generator_bindings(gen.target, gen.iter, environment)
        inner = {**environment, **bound}
        for cond in gen.ifs:
            self._reject_bool_tensor(cond, self._expression(cond, inner))
        elt_type = self._expression(node.elt, inner)
        if not self._can_convert(elt_type, element):
            raise self.error(
                node.elt,
                f"list comprehension element has type {describe(elt_type)}, expected {element.spelling}",
            )
        self._constrain_literal(node.elt, element)

    def _generator_bindings(
        self,
        target: ast.expr,
        iter_node: ast.expr,
        environment: dict[str, InferenceType],
    ) -> dict[str, ConcreteType]:
        if self._is_enumerate_or_zip(iter_node):
            return self._enum_zip_bindings(target, iter_node, environment)
        view = self._dict_view(iter_node, environment)
        if view is not None:
            kind, dict_type = view
            key, value = dict_type.arguments
            assert isinstance(key, ConcreteType) and isinstance(value, ConcreteType)
            if kind == "items":
                if not (
                    isinstance(target, ast.Tuple)
                    and len(target.elts) == 2
                    and all(isinstance(item, ast.Name) for item in target.elts)
                ):
                    raise self.error(target, "a loop over dict.items() binds two local names")
                return {target.elts[0].id: key, target.elts[1].id: value}  # type: ignore[attr-defined]
            if not isinstance(target, ast.Name):
                raise self.error(target, "for loop target must be a local name")
            return {target.id: key if kind == "keys" else value}
        if not isinstance(target, ast.Name):
            raise self.error(target, "for loop target must be a local name")
        elem_type = self._iterable_element(iter_node, environment)
        return {target.id: elem_type}

    @staticmethod
    def _is_enumerate_or_zip(node: ast.expr) -> bool:
        return isinstance(node, ast.Call) and dotted_name(node.func) in {"enumerate", "zip"}

    def _iterable_element(self, node: ast.expr, environment: dict[str, InferenceType]) -> ConcreteType:
        if isinstance(node, ast.Call) and dotted_name(node.func) == "range":
            if not (1 <= len(node.args) <= 3) or node.keywords:
                raise self.error(node, "range takes 1 to 3 positional arguments")
            i32 = ConcreteType("scalar", "i32")
            for argument in node.args:
                inferred = self._expression(argument, environment)
                concrete = default_type(inferred)
                if concrete.kind != "scalar" or not concrete.is_integer:
                    raise self.error(argument, "range arguments must be i32 Values or integer literals")
                if concrete.name == "u32":
                    raise self.error(argument, "range u32 arguments require an explicit i32 conversion")
                self._constrain_literal(argument, i32)
            if len(node.args) == 3 and self._is_literal_zero(node.args[2]):
                raise self.error(node.args[2], "range step must not be zero")
            return i32
        iterated = self._expression(node, environment)
        if isinstance(iterated, ConcreteType) and iterated.kind == "list":
            element = iterated.arguments[0]
            assert isinstance(element, ConcreteType)
            return element
        raise self.error(node, "iterable must be a list or range(...)")

    def _enum_zip_bindings(
        self,
        target: ast.expr,
        iter_node: ast.expr,
        environment: dict[str, InferenceType],
    ) -> dict[str, ConcreteType]:
        assert isinstance(iter_node, ast.Call)
        kind = dotted_name(iter_node.func)
        i32 = ConcreteType("scalar", "i32")
        if kind == "enumerate":
            if not (1 <= len(iter_node.args) <= 2) or iter_node.keywords:
                raise self.error(iter_node, "enumerate takes an iterable and an optional start integer")
            elem = self._iterable_element(iter_node.args[0], environment)
            if len(iter_node.args) == 2:
                start_t = default_type(self._expression(iter_node.args[1], environment))
                if start_t.kind != "scalar" or not start_t.is_integer:
                    raise self.error(iter_node.args[1], "enumerate start must be an i32 integer")
                self._constrain_literal(iter_node.args[1], i32)
            if not (
                isinstance(target, ast.Tuple)
                and len(target.elts) == 2
                and all(isinstance(item, ast.Name) for item in target.elts)
            ):
                raise self.error(target, "enumerate loop binds two local names, as in for i, x in enumerate(...)")
            names = [item.id for item in target.elts]  # type: ignore[attr-defined]
            if names[0] == names[1]:
                raise self.error(target, f"duplicate loop target '{names[0]}'")
            return {names[0]: i32, names[1]: elem}
        if len(iter_node.args) < 2 or iter_node.keywords:
            raise self.error(iter_node, "zip takes two or more positional iterables")
        elems = [self._iterable_element(arg, environment) for arg in iter_node.args]
        if not (
            isinstance(target, ast.Tuple)
            and len(target.elts) == len(elems)
            and all(isinstance(item, ast.Name) for item in target.elts)
        ):
            raise self.error(target, f"zip loop binds {len(elems)} local names")
        names = [item.id for item in target.elts]  # type: ignore[attr-defined]
        if len(set(names)) != len(names):
            raise self.error(target, "duplicate loop target in zip")
        return dict(zip(names, elems, strict=True))

    def _enum_zip_loop(
        self,
        statement: ast.For,
        environment: dict[str, InferenceType],
        loop_depth: int,
    ) -> list[InferenceType | None]:
        bound = self._enum_zip_bindings(statement.target, statement.iter, environment)
        before = environment.copy()
        loop_environment = {**before, **bound}
        loop_returns: list[InferenceType | None] = []
        assigned = assigned_names(statement.body)
        for _ in range(8):
            candidate = loop_environment.copy()
            loop_returns = self._statements(statement.body, candidate, loop_depth + 1)
            merged_environment = before.copy()
            for name in sorted(before.keys() & candidate.keys() & assigned):
                merged = self._common_type(before[name], candidate[name])
                if merged is None:
                    raise self.error(statement, f"loop local '{name}' has incompatible types")
                merged_environment[name] = merged
            next_environment = {**merged_environment, **bound}
            if next_environment == loop_environment:
                break
            loop_environment = next_environment
        else:
            raise self.error(statement, "loop-carried type inference did not converge")
        else_environment = {name: item for name, item in loop_environment.items() if name not in bound}
        else_returns = self._statements(statement.orelse, else_environment, loop_depth)
        for name in sorted(before.keys() & else_environment.keys() & assigned_names(statement.orelse)):
            merged = self._common_type(loop_environment[name], else_environment[name])
            if merged is None:
                raise self.error(statement, f"loop-else local '{name}' has incompatible types")
            loop_environment[name] = merged
        environment.update({name: item for name, item in loop_environment.items() if name not in bound})
        self.statement_merges[id(statement)] = tuple(
            BranchMerge(name, default_type(loop_environment[name]))
            for name in sorted(before.keys() & loop_environment.keys() & assigned)
        )
        return [*loop_returns, *else_returns]

    def _is_dict(self, node: ast.expr, environment: dict[str, InferenceType]) -> bool:
        value_type = self._expression(node, environment)
        return isinstance(value_type, ConcreteType) and value_type.kind == "dict"

    def _dict_key(self, node: ast.expr, dict_type: ConcreteType, environment: dict[str, InferenceType]) -> None:
        key = dict_type.arguments[0]
        assert isinstance(key, ConcreteType)
        key_type = self._expression(node, environment)
        if not self._can_convert(key_type, key):
            raise self.error(node, f"{dict_type.spelling} has {key.spelling} keys, not {describe(key_type)}")
        self._constrain_literal(node, key)

    def _dict_view(self, node: ast.expr, environment: dict[str, InferenceType]) -> tuple[str, ConcreteType] | None:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"keys", "values", "items"}
            and self._receiver(node.func.value, environment)
        ):
            receiver = self._expression(node.func.value, environment)
            if isinstance(receiver, ConcreteType) and receiver.kind == "dict":
                if node.args or node.keywords:
                    raise self.error(node, f"dict.{node.func.attr} takes no arguments")
                self.expression_records[id(node)] = (node, receiver, node.func.attr)
                return node.func.attr, receiver
            return None
        if isinstance(node, ast.Call):
            return None
        iterated = self._expression(node, environment)
        if isinstance(iterated, ConcreteType) and iterated.kind == "dict":
            return "keys", iterated
        return None

    def _dict_loop(
        self,
        statement: ast.For,
        view: tuple[str, ConcreteType],
        environment: dict[str, InferenceType],
        loop_depth: int,
    ) -> list[InferenceType | None]:
        kind, dict_type = view
        key, value = dict_type.arguments
        assert isinstance(key, ConcreteType) and isinstance(value, ConcreteType)
        if kind == "items":
            target = statement.target
            if not (
                isinstance(target, ast.Tuple)
                and len(target.elts) == 2
                and all(isinstance(item, ast.Name) for item in target.elts)
            ):
                raise self.error(target, "a loop over dict.items() binds two local names, as in for key, value in")
            bound = {target.elts[0].id: key, target.elts[1].id: value}  # type: ignore[attr-defined]
        else:
            if not isinstance(statement.target, ast.Name):
                raise self.error(statement.target, "for loop target must be a local name")
            bound = {statement.target.id: key if kind == "keys" else value}
        before = environment.copy()
        loop_environment = {**before, **bound}
        loop_returns: list[InferenceType | None] = []
        assigned = assigned_names(statement.body)
        for _ in range(8):
            candidate = loop_environment.copy()
            loop_returns = self._statements(statement.body, candidate, loop_depth + 1)
            merged_environment = before.copy()
            for name in sorted(before.keys() & candidate.keys() & assigned):
                merged = self._common_type(before[name], candidate[name])
                if merged is None:
                    raise self.error(statement, f"loop local '{name}' has incompatible types")
                merged_environment[name] = merged
            next_environment = {**merged_environment, **bound}
            if next_environment == loop_environment:
                break
            loop_environment = next_environment
        else:
            raise self.error(statement, "loop-carried type inference did not converge")
        else_environment = {name: item for name, item in loop_environment.items() if name not in bound}
        else_returns = self._statements(statement.orelse, else_environment, loop_depth)
        for name in sorted(before.keys() & else_environment.keys() & assigned_names(statement.orelse)):
            merged = self._common_type(loop_environment[name], else_environment[name])
            if merged is None:
                raise self.error(statement, f"loop-else local '{name}' has incompatible types")
            loop_environment[name] = merged
        environment.update({name: item for name, item in loop_environment.items() if name not in bound})
        self.statement_merges[id(statement)] = tuple(
            BranchMerge(name, default_type(loop_environment[name]))
            for name in sorted(before.keys() & loop_environment.keys() & assigned)
        )
        return [*loop_returns, *else_returns]

    def _storage_element(
        self, node: ast.Subscript, storage: ConcreteType, environment: dict[str, InferenceType]
    ) -> ConcreteType:
        """The element `storage[i, j, ...]` reads or writes: one integer index per axis, as numpy indexes an
        element."""

        element, extents = storage.arguments
        assert isinstance(element, ConcreteType) and isinstance(extents, tuple)
        indices = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        if any(isinstance(index, ast.Starred) for index in indices):
            raise self.error(node.slice, f"{storage.spelling} takes one index or slice per axis")
        if is_slicing(indices, len(extents)) or len(indices) > len(extents):
            return self._selection_type(node, indices, storage, environment)
        self._infer_indices(node.slice, environment)
        return element

    @staticmethod
    def _is_valid_host_storage_element(element: ConcreteType) -> bool:
        return element.kind in {"scalar", "enum", "struct", "tuple", "tensor"} and not (
            element.kind == "scalar" and element.name == "f16"
        )

    def _storage_creation(self, node: ast.Call, environment: dict[str, InferenceType]) -> ConcreteType | None:
        """The type of `vd.storage.zeros(dtype=T, shape=(...))`, `empty(...)`, `zeros_like(s)`, `empty_like(s)` or
        `from_values(t, dtype=T)`; None when `node` is none of them."""

        qualified = call_name(node.func)
        if qualified not in STORAGE_CREATIONS or self._receiver(node.func, environment):
            return None
        name = f"vd.{qualified}"
        if qualified == "storage.from_values":
            if len(node.args) != 1 or [keyword.arg for keyword in node.keywords] != ["dtype"]:
                raise self.error(node, f"{name} takes a Tensor and dtype=, as in {name}(t, dtype=f32)")
            element = self.parse_type(node.keywords[0].value)
            values = self._expression(node.args[0], environment)
            if not isinstance(values, ConcreteType) or values.kind != "tensor" or values.arguments[0] != element:
                raise self.error(
                    node.args[0],
                    f"{name} takes a Tensor of {element.spelling} elements; {describe(values)} is not",
                )
            if not self._is_valid_host_storage_element(element):
                raise self.error(
                    node.keywords[0].value,
                    f"Host TensorStorage elements must be Pure SSA Values (excluding f16); "
                    f"{element.spelling} is not one",
                )
            return ConcreteType("storage", "TensorStorage", (element, tuple(values.arguments[1:])))
        if name.endswith("_like"):
            if len(node.args) != 1 or node.keywords:
                raise self.error(node, f"{name} takes one TensorStorage")
            source = self._expression(node.args[0], environment)
            if not isinstance(source, ConcreteType) or source.kind != "storage":
                raise self.error(node.args[0], f"{name} takes a TensorStorage; {describe(source)} is not one")
            return source
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        if node.args or set(keywords) != {"dtype", "shape"}:
            raise self.error(
                node, f"{name} takes only the keywords dtype= and shape=, as in {name}(dtype=f32, shape=(n,))"
            )
        element = self.parse_type(keywords["dtype"])
        if not self._is_valid_host_storage_element(element):
            raise self.error(
                keywords["dtype"],
                f"Host TensorStorage elements must be Pure SSA Values (excluding f16); {element.spelling} is not one",
            )
        shape = keywords["shape"]
        extents: list[int | str] = []
        if isinstance(shape, ast.Tuple):
            for extent in shape.elts:
                extent_type = self._expression(extent, environment)
                if not default_type(extent_type).is_integer:
                    raise self.error(extent, "TensorStorage extents are integers")
                self._constrain_literal(extent, default_type(extent_type))
                if (
                    isinstance(extent, ast.UnaryOp)
                    and isinstance(extent.op, ast.USub)
                    and isinstance(extent.operand, ast.Constant)
                    and extent.operand.value != 0
                ):
                    raise self.error(extent, "TensorStorage extents cannot be negative")
                static = isinstance(extent, ast.Constant) and isinstance(extent.value, int) and extent.value > 0
                extents.append(extent.value if static else "?")  # type: ignore[union-attr]
        else:
            shape_type = self._expression(shape, environment)
            if (
                not isinstance(shape_type, ConcreteType)
                or shape_type.kind != "tuple"
                or not all(isinstance(item, ConcreteType) and item.is_integer for item in shape_type.arguments)
            ):
                raise self.error(shape, "shape is a tuple of integers, such as (h, w) or another storage's shape")
            extents = ["?"] * len(shape_type.arguments)
        if not 1 <= len(extents) <= HOST_STORAGE_MAX_RANK:
            raise self.error(shape, f"a Host TensorStorage has 1 to {HOST_STORAGE_MAX_RANK} axes")
        return ConcreteType("storage", "TensorStorage", (element, tuple(extents)))

    def _storage_call(
        self, node: ast.Call, receiver: ConcreteType, environment: dict[str, InferenceType]
    ) -> InferenceType:
        assert isinstance(node.func, ast.Attribute)
        method = node.func.attr
        element, extents = receiver.arguments
        assert isinstance(element, ConcreteType) and isinstance(extents, tuple)
        arities = {"fill": 1, "copy_from_values": 1, "to_values": 0, "copy": 0}
        if method not in arities:
            raise self.error(node.func, f"TensorStorage has no method '{method}' in Host code")
        if len(node.args) != arities[method] or node.keywords:
            count = arities[method]
            raise self.error(node, f"TensorStorage.{method} takes {count} argument{'s' if count != 1 else ''}")
        if method == "copy":
            return receiver
        if method == "to_values":
            if "?" in extents:
                raise self.error(
                    node, f"to_values returns a Tensor, whose shape is static; {receiver.spelling} has dyn extents"
                )
            return ConcreteType("tensor", "Tensor", (element, *extents))
        value = self._expression(node.args[0], environment)
        if method == "fill":
            if not self._can_convert(value, element):
                raise self.error(node.args[0], f"cannot fill {receiver.spelling} with {describe(value)}")
            self._constrain_literal(node.args[0], element)
            return ConcreteType("void", "void")
        if (
            not isinstance(value, ConcreteType)
            or value.kind != "tensor"
            or value.arguments[0] != element
            or len(value.arguments) - 1 != len(extents)
            or any(wanted not in {"?", given} for given, wanted in zip(value.arguments[1:], extents, strict=True))
        ):
            raise self.error(
                node.args[0],
                f"copy_from_values into {receiver.spelling} takes a Tensor of its element type and shape; "
                f"{describe(value)} is not one",
            )
        return ConcreteType("void", "void")

    def _list_call(self, node: ast.Call, environment: dict[str, InferenceType]) -> InferenceType | None:
        """The type of `len(x)` or of a method call on a list, dict, str, or TensorStorage `x`; None otherwise."""

        if dotted_name(node.func) == "len" and len(node.args) == 1 and not node.keywords:
            argument = self._expression(node.args[0], environment)
            if isinstance(argument, ConcreteType) and argument.kind in {"list", "str", "dict", "storage"}:
                return scalar("i32")
            raise self.error(node.args[0], "len requires a list, str, dict or TensorStorage")
        if (created := self._storage_creation(node, environment)) is not None:
            return created
        if dotted_name(node.func) in {"deepcopy", "copy.deepcopy"} and "deepcopy" not in environment:
            if len(node.args) != 1 or node.keywords:
                raise self.error(node, "deepcopy takes one class instance, list, dict or TensorStorage")
            source = self._expression(node.args[0], environment)
            copyable = isinstance(source, ConcreteType) and (
                source.kind in {"list", "dict", "storage"}
                or (source.kind == "struct" and source.name in self.host_classes)
                or (
                    source.kind == "variant"
                    and any(
                        mt.kind == "struct" and mt.name in self.host_classes
                        for _, mt in self.variants.get(source.name, ())
                    )
                )
            )
            if not copyable:
                raise self.error(
                    node.args[0],
                    f"deepcopy copies a class instance, list, dict or TensorStorage; {describe(source)} is a value, "
                    "which needs no copy",
                )
            return source
        if not isinstance(node.func, ast.Attribute) or not self._receiver(node.func.value, environment):
            return None
        receiver = self._expression(node.func.value, environment)
        if isinstance(receiver, ConcreteType) and receiver.kind == "dict":
            return self._dict_call(node, receiver, environment)
        if isinstance(receiver, ConcreteType) and receiver.kind == "storage":
            return self._storage_call(node, receiver, environment)
        if isinstance(receiver, ConcreteType) and receiver.kind == "str":
            return self._str_call(node, environment)
        if not isinstance(receiver, ConcreteType) or receiver.kind != "list":
            return None
        element = receiver.arguments[0]
        assert isinstance(element, ConcreteType)
        arities = {"append": (1, 1), "pop": (0, 1), "clear": (0, 0), "copy": (0, 0)}
        bounds = arities.get(node.func.attr)
        if bounds is None:
            raise self.error(node.func, f"list has no method '{node.func.attr}'")
        lo, hi = bounds
        if not (lo <= len(node.args) <= hi) or node.keywords:
            if lo == hi:
                raise self.error(node, f"list.{node.func.attr} takes {lo} argument{'s' if lo != 1 else ''}")
            raise self.error(node, f"list.{node.func.attr} takes {lo} or {hi} arguments")
        if node.func.attr == "copy":
            return receiver
        if node.func.attr == "append":
            value = self._expression(node.args[0], environment)
            if not self._can_convert(value, element):
                raise self.error(node.args[0], f"cannot append {describe(value)} to {receiver.spelling}")
            self._constrain_literal(node.args[0], element)
            return ConcreteType("void", "void")
        if node.func.attr == "pop":
            if len(node.args) == 1:
                index_type = default_type(self._expression(node.args[0], environment))
                if index_type.kind != "scalar" or not index_type.is_integer:
                    raise self.error(node.args[0], "list.pop index must be an integer")
                self._constrain_literal(node.args[0], scalar("i32"))
            return element
        return ConcreteType("void", "void")

    def _str_call(self, node: ast.Call, environment: dict[str, InferenceType]) -> InferenceType:
        assert isinstance(node.func, ast.Attribute)
        method = node.func.attr
        if method == "split":
            if len(node.args) > 1 or node.keywords:
                raise self.error(node, "str.split takes 0 or 1 str argument")
            if node.args:
                arg_type = self._expression(node.args[0], environment)
                if not isinstance(arg_type, ConcreteType) or arg_type.kind != "str":
                    raise self.error(node.args[0], f"str.split expects a str separator, not {describe(arg_type)}")
            return ConcreteType("list", "list", (ConcreteType("str", "str"),))
        signatures: dict[str, tuple[int, ConcreteType]] = {
            "startswith": (1, scalar("bool")),
            "endswith": (1, scalar("bool")),
            "find": (1, scalar("i32")),
            "strip": (0, ConcreteType("str", "str")),
            "lower": (0, ConcreteType("str", "str")),
            "upper": (0, ConcreteType("str", "str")),
            "replace": (2, ConcreteType("str", "str")),
        }
        sig = signatures.get(method)
        if sig is None:
            raise self.error(node.func, f"str has no method '{method}' in Host code")
        arity, result = sig
        if len(node.args) != arity or node.keywords:
            raise self.error(node, f"str.{method} takes {arity} argument{'s' if arity != 1 else ''}")
        for arg in node.args:
            arg_type = self._expression(arg, environment)
            if not isinstance(arg_type, ConcreteType) or arg_type.kind != "str":
                raise self.error(arg, f"str.{method} expects str arguments, not {describe(arg_type)}")
        return result

    def _dict_call(
        self, node: ast.Call, receiver: ConcreteType, environment: dict[str, InferenceType]
    ) -> InferenceType:
        assert isinstance(node.func, ast.Attribute)
        method = node.func.attr
        value = receiver.arguments[1]
        assert isinstance(value, ConcreteType)
        arities = {"get": (2, 2), "pop": (1, 2), "clear": (0, 0), "copy": (0, 0)}
        if method in {"keys", "values", "items"}:
            raise self.error(node, f"dict.{method}() is iterated by a for loop; it is not a value")
        if method not in arities:
            raise self.error(node.func, f"dict has no method '{method}'")
        low, high = arities[method]
        if not low <= len(node.args) <= high or node.keywords:
            expected = str(low) if low == high else f"{low} or {high}"
            raise self.error(node, f"dict.{method} takes {expected} argument{'s' if high != 1 else ''}")
        if method == "clear":
            return ConcreteType("void", "void")
        if method == "copy":
            return receiver
        self._dict_key(node.args[0], receiver, environment)
        if len(node.args) == 2:
            default = self._expression(node.args[1], environment)
            if not self._can_convert(default, value):
                raise self.error(node.args[1], f"the default {describe(default)} is not a {value.spelling}")
            self._constrain_literal(node.args[1], value)
        return value

    def _bind_host_call_arguments(self, node: ast.Call, name: str, function: ast.FunctionDef) -> None:
        """Resolves default and keyword arguments of a `@vd.host` function or method call into canonical
        positional order (zero C ABI change, matching Python's binding semantics)."""
        params = function.args.args
        defaults = function.args.defaults
        n_params = len(params)
        first_default = n_params - len(defaults)
        if len(node.args) > n_params:
            raise self.error(node, f"function '{name}' expects at most {n_params} arguments")
        bound: list[ast.expr | None] = [None] * n_params
        for index, arg in enumerate(node.args):
            bound[index] = arg
        param_index = {param.arg: index for index, param in enumerate(params)}
        for keyword in node.keywords:
            if keyword.arg is None:
                raise self.error(keyword.value, f"'{name}' does not support **kwargs unpacking")
            index = param_index.get(keyword.arg)
            if index is None:
                raise self.error(keyword.value, f"function '{name}' got an unexpected keyword argument '{keyword.arg}'")
            if bound[index] is not None:
                raise self.error(keyword.value, f"function '{name}' got multiple values for argument '{keyword.arg}'")
            bound[index] = keyword.value
        for index in range(n_params):
            if bound[index] is None:
                if index < first_default:
                    raise self.error(node, f"function '{name}' missing required argument '{params[index].arg}'")
                bound[index] = copy_location(clone_tree(defaults[index - first_default]), node)
        node.args = [item for item in bound if item is not None]
        node.keywords = []

    def _infer_target_statement(
        self,
        statement: ast.stmt,
        environment: dict[str, InferenceType],
        loop_depth: int,
        returns: list[InferenceType | None],
    ) -> tuple[bool, bool]:
        """Handle Host-only statements. Returns `(handled, should_break)`."""
        if isinstance(statement, ast.Assign) and isinstance(statement.value, (ast.List, ast.Dict, ast.ListComp)):
            kind = "dict" if isinstance(statement.value, ast.Dict) else "list"
            spelling = "[]" if kind == "list" else "{}"
            target = statement.targets[0]
            if isinstance(target, ast.Name) and target.id not in environment:
                raise self.error(
                    statement,
                    f"a {kind} local is declared with its type, as in {target.id}: "
                    f"{'list[T]' if kind == 'list' else 'dict[K, V]'} = {spelling}",
                )
            target_type = self._expression(target, environment)
            if not isinstance(target_type, ConcreteType) or target_type.kind != kind:
                raise self.error(statement.value, f"{spelling} can only be assigned to a {kind} field or local")
            if isinstance(statement.value, ast.ListComp):
                self._check_listcomp(statement.value, target_type, environment)
                self.expression_records[id(statement.value)] = (statement.value, target_type, "listcomp")
            else:
                self._check_container_display(statement.value, target_type, environment)
                self.expression_records[id(statement.value)] = (statement.value, target_type, kind)
            return True, False
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.value, (ast.List, ast.Dict, ast.ListComp)):
            kind = "dict" if isinstance(statement.value, ast.Dict) else "list"
            expected = self.parse_type(statement.annotation)
            if expected.kind != kind or not isinstance(statement.target, ast.Name):
                spelling = "[]" if kind == "list" else "{}"
                raise self.error(statement.value, f"{spelling} declares a local annotated {kind}[...]")
            if isinstance(statement.value, ast.ListComp):
                self._check_listcomp(statement.value, expected, environment)
                environment[statement.target.id] = expected
                self.expression_records[id(statement.value)] = (statement.value, expected, "listcomp")
            else:
                self._check_container_display(statement.value, expected, environment)
                environment[statement.target.id] = expected
                self.expression_records[id(statement.value)] = (statement.value, expected, kind)
            return True, False
        if isinstance(statement, ast.Delete):
            for target in statement.targets:
                container = self._expression(target.value, environment) if isinstance(target, ast.Subscript) else None
                if not isinstance(container, ConcreteType) or container.kind != "dict":
                    raise self.error(target, "del removes a dict entry, as in del self.counts[key]")
                assert isinstance(target, ast.Subscript)
                self._dict_key(target.slice, container, environment)
            return True, False
        if isinstance(statement, ast.With):
            for item in statement.items:
                value_type = self._expression(item.context_expr, environment)
                if item.optional_vars is None:
                    continue
                if not isinstance(item.optional_vars, ast.Name):
                    raise self.error(item.optional_vars, "'with ... as' binds one local name")
                if value_type is None or (isinstance(value_type, ConcreteType) and value_type.kind == "void"):
                    raise self.error(item.context_expr, "this scope returns nothing to bind with 'as'")
                environment[item.optional_vars.id] = value_type
            returns.extend(self._statements(statement.body, environment, loop_depth))
            return True, False
        if isinstance(statement, ast.Try):
            if len(statement.handlers) != 1 or statement.orelse or statement.finalbody:
                raise self.error(
                    statement,
                    "Host try supports a single 'except HostError [as e]:' clause without else/finally",
                )
            handler = statement.handlers[0]
            handler_type = dotted_name(handler.type) if handler.type is not None else None
            if handler_type is None or not (handler_type == "HostError" or handler_type.endswith(".HostError")):
                raise self.error(
                    handler,
                    "Host except must catch HostError (e.g. 'except HostError as e:')",
                )
            before = environment.copy()
            try_env = before.copy()
            except_env = before.copy()
            if handler.name is not None:
                except_env[handler.name] = ConcreteType("host_error", "HostError")
            returns.extend(self._statements(statement.body, try_env, loop_depth))
            returns.extend(self._statements(handler.body, except_env, loop_depth))
            branch_merges: list[BranchMerge] = []
            assigned = assigned_names((*statement.body, *handler.body))
            common_names = set(try_env.keys()) & set(except_env.keys()) & assigned
            for name in sorted(common_names):
                if name == handler.name and name not in before:
                    continue
                merged = self._common_type(try_env[name], except_env[name])
                if merged is None:
                    raise self.error(statement, f"try/except local '{name}' has incompatible types")
                environment[name] = merged
                branch_merges.append(BranchMerge(name, default_type(merged)))
            self.statement_merges[id(statement)] = tuple(branch_merges)
            return True, False
        if isinstance(statement, ast.Raise):
            if statement.cause is not None:
                raise self.error(statement, "Host raise does not support 'from'")
            if not isinstance(statement.exc, ast.Call):
                raise self.error(statement, "Host raise requires HostError() or HostError(status)")
            exc_name = dotted_name(statement.exc.func)
            if exc_name is None or not (exc_name == "HostError" or exc_name.endswith(".HostError")):
                raise self.error(statement.exc, "Host raise only supports HostError([status])")
            if statement.exc.keywords or len(statement.exc.args) > 1:
                raise self.error(statement.exc, "HostError() takes zero or one i32 status argument")
            if statement.exc.args:
                arg_type = self._expression(statement.exc.args[0], environment)
                i32_type = scalar("i32")
                if not self._can_convert(arg_type, i32_type):
                    raise self.error(statement.exc.args[0], f"HostError status must be i32, got {describe(arg_type)}")
                self._constrain_literal(statement.exc.args[0], i32_type)
            return True, True
        return False, False

    def _infer_target_assign_target(
        self, statement: ast.Assign, value_type: InferenceType, environment: dict[str, InferenceType]
    ) -> bool:
        """Handle Host-only assignment targets (dict, TensorStorage, list, attribute places)."""
        if len(statement.targets) != 1:
            return False
        target = statement.targets[0]
        if isinstance(target, ast.Subscript) and self._is_dict(target.value, environment):
            target_type = self._expression(target.value, environment)
            assert isinstance(target_type, ConcreteType)
            self._dict_key(target.slice, target_type, environment)
            expected = target_type.arguments[1]
            assert isinstance(expected, ConcreteType)
            if not self._can_convert(value_type, expected):
                raise self.error(statement.value, f"cannot store {describe(value_type)} as {expected.spelling}")
            self._constrain_literal(statement.value, expected)
            return True
        if (
            isinstance(target, ast.Subscript)
            and isinstance(storage := self._expression(target.value, environment), ConcreteType)
            and storage.kind == "storage"
        ):
            expected = self._storage_element(target, storage, environment)
            if expected.kind == "tensor":
                self._require_block(statement.value, value_type, expected, "store")
            elif not self._can_convert(value_type, expected):
                raise self.error(statement.value, f"cannot store {describe(value_type)} as {expected.spelling}")
            else:
                self._constrain_literal(statement.value, expected)
            return True
        if isinstance(target, ast.Attribute):
            expected = self._expression(target, environment)
            if not self._can_convert(value_type, expected):
                raise self.error(statement.value, f"cannot store {describe(value_type)} as {describe(expected)}")
            self._constrain_literal(statement.value, expected)
            return True
        return False

    def _infer_target_return(
        self, statement: ast.Return, environment: dict[str, InferenceType]
    ) -> tuple[bool, InferenceType | None]:
        if isinstance(statement.value, (ast.List, ast.Dict, ast.ListComp)) and self._declared_return is not None:
            kind = "dict" if isinstance(statement.value, ast.Dict) else "list"
            if self._declared_return.kind != kind:
                spelling = "{}" if kind == "dict" else "[]"
                raise self.error(
                    statement.value,
                    f"cannot return {spelling} from function returning {self._declared_return.spelling}",
                )
            if isinstance(statement.value, ast.ListComp):
                self._check_listcomp(statement.value, self._declared_return, environment)
                self.expression_records[id(statement.value)] = (statement.value, self._declared_return, "listcomp")
            else:
                self._check_container_display(statement.value, self._declared_return, environment)
                self.expression_records[id(statement.value)] = (statement.value, self._declared_return, kind)
            return True, self._declared_return
        return False, None

    def _infer_target_for_loop(
        self,
        statement: ast.For,
        environment: dict[str, InferenceType],
        loop_depth: int,
        returns: list[InferenceType | None],
    ) -> bool:
        if self._is_enumerate_or_zip(statement.iter):
            returns.extend(self._enum_zip_loop(statement, environment, loop_depth))
            return True
        view = self._dict_view(statement.iter, environment)
        if view is not None:
            returns.extend(self._dict_loop(statement, view, environment, loop_depth))
            return True
        return False

    def _infer_target_expression(self, node: ast.expr, environment: dict[str, InferenceType]) -> InferenceType | None:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return ConcreteType("str", "str")
            if node.value is None:
                return ConcreteType("none", "None")
        if isinstance(node, ast.JoinedStr):
            for part in node.values:
                if isinstance(part, ast.FormattedValue):
                    value = self._expression(part.value, environment)
                    self._constrain_literal(part.value, default_type(value))
            return ConcreteType("str", "str")
        if isinstance(node, (ast.List, ast.Dict)):
            kind, empty = ("list", "[]") if isinstance(node, ast.List) else ("dict", "{}")
            raise self.error(
                node,
                f"a {kind} is not passed as a value; {empty} declares a {kind} local "
                f"(x: {'list[T]' if kind == 'list' else 'dict[K, V]'} = {empty}) or empties a {kind} field or local",
            )
        if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.Is, ast.IsNot)):
            if len(node.ops) != 1:
                raise self.error(node, "chained comparisons are not supported")
            left = self._expression(node.left, environment)
            right = self._expression(node.comparators[0], environment)
            left_none = isinstance(left, ConcreteType) and left.kind == "none"
            right_none = isinstance(right, ConcreteType) and right.kind == "none"
            if not (left_none or right_none):
                raise self.error(node, "identity comparison is only supported with None (x is None / x is not None)")
            return scalar("bool")
        if isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)):
            container = self._expression(node.comparators[0], environment)
            if len(node.ops) != 1 or not isinstance(container, ConcreteType) or container.kind != "dict":
                raise self.error(node, "'in' tests whether a dict has a key")
            self._dict_key(node.left, container, environment)
            return scalar("bool")
        return None

    def _infer_target_subscript(
        self, node: ast.Subscript, value_type: ConcreteType, environment: dict[str, InferenceType]
    ) -> InferenceType | None:
        if value_type.kind == "dict":
            self._dict_key(node.slice, value_type, environment)
            element = value_type.arguments[1]
            assert isinstance(element, ConcreteType)
            return element
        if value_type.kind == "storage":
            return self._storage_element(node, value_type, environment)
        if value_type.kind == "str":
            if isinstance(node.slice, ast.Slice):
                if node.slice.step is not None:
                    raise self.error(node.slice.step, "str slicing supports s[a:b] without a step")
                for bound in (node.slice.lower, node.slice.upper):
                    if bound is not None:
                        bound_type = self._expression(bound, environment)
                        if not default_type(bound_type).is_integer:
                            raise self.error(bound, "str slice bounds must be integers")
                        self._constrain_literal(bound, default_type(bound_type))
            else:
                idx_type = self._expression(node.slice, environment)
                if not default_type(idx_type).is_integer:
                    raise self.error(node.slice, "str index must be an integer")
                self._constrain_literal(node.slice, default_type(idx_type))
            return ConcreteType("str", "str")
        if value_type.kind == "list" and isinstance(node.slice, ast.Slice):
            for bound in (node.slice.lower, node.slice.upper, node.slice.step):
                if bound is not None:
                    bound_type = self._expression(bound, environment)
                    if not default_type(bound_type).is_integer:
                        raise self.error(bound, "list slice bounds must be integers")
                    self._constrain_literal(bound, default_type(bound_type))
            return value_type
        return None

    def _infer_target_pre_call(self, node: ast.Call, environment: dict[str, InferenceType]) -> InferenceType | None:
        return self._list_call(node, environment)

    def _infer_target_call_arguments(
        self, node: ast.Call, name: str, environment: dict[str, InferenceType]
    ) -> list[InferenceType] | None:
        if name not in self.functions or name in self.externs:
            return None
        function = self.functions[name]
        if node.keywords or len(node.args) < len(function.args.args):
            self._bind_host_call_arguments(node, name, function)
        arguments: list[InferenceType] = []
        for index, argument in enumerate(node.args):
            if (
                isinstance(argument, (ast.List, ast.Dict, ast.ListComp))
                and index < len(function.args.args)
                and function.args.args[index].annotation is not None
            ):
                expected = self.parse_type(function.args.args[index].annotation)
                kind = "dict" if isinstance(argument, ast.Dict) else "list"
                if expected.kind != kind:
                    spelling = "{}" if kind == "dict" else "[]"
                    raise self.error(argument, f"cannot pass {spelling} as {expected.spelling}")
                if isinstance(argument, ast.ListComp):
                    self._check_listcomp(argument, expected, environment)
                    self.expression_records[id(argument)] = (argument, expected, "listcomp")
                else:
                    self._check_container_display(argument, expected, environment)
                    self.expression_records[id(argument)] = (argument, expected, kind)
                arguments.append(expected)
            else:
                arguments.append(self._expression(argument, environment))
        return arguments

    def _infer_target_scalar_cast(
        self, node: ast.Call, name: str, arguments: list[InferenceType]
    ) -> InferenceType | None:
        if name in {"i64", "u64"} and len(arguments) == 1 and isinstance(arguments[0], LiteralType):
            self._constrain_literal(node.args[0], scalar(name))
        if name in {"i64", "u64", "bool"}:
            return scalar(name)
        return None
