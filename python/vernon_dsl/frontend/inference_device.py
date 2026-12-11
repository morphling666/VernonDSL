"""Device / GPU-specific inference mixin (`DeviceInferenceMixin`).

Handles GPU-only constructs defined in `specs/language/unified_contract.md` §3:
  - TensorView subtensor loads/stores, workgroup_storage, atomic_*, workgroup/storage barriers
  - Subgroup operations, fragment discard, texture_load/store/sample/sample_bias/size
  - Storage / resource / synchronization effect extraction and alias validation
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ..language.ast_utils import call_name, decorator_name
from ..language.stage_registry import ENTRY_DECORATOR_STAGES, ENTRY_DECORATORS, GRAPHICS_STAGES
from ..language.syntax import STORAGE_CREATIONS
from ..shader_contracts import (
    ATOMIC_OPERATION_NAMES,
    FRAGMENT_DISCARD_OPERATION,
    SUBGROUP_OPERATION_NAMES,
    texture_bias_sampling_contract,
    texture_sampling_contract,
)
from .abi import MAX_WORKGROUP_STORAGE, workgroup_physical_bytes
from .model import (
    AccessMode,
    AtomicEffect,
    BarrierEffect,
    ConcreteType,
    EffectScope,
    MemoryOrdering,
    ResourceEffect,
    StorageEffect,
    StorageEffectKind,
    StorageOwner,
    StorageOwnerKind,
    StorageRegion,
    StorageRegionKind,
    TypedEffect,
    TypedExpression,
    TypedParameter,
    TypedStatement,
    is_abi_stable_value,
)
from .texture_dimensions import SAMPLE_COORDINATE_RANK, SIZE_RANK, TEXEL_COORDINATE_RANK
from .type_solver import InferenceType, can_convert, default_type, scalar

if TYPE_CHECKING:
    from .inference_core import CoreInference

    _Base = CoreInference
else:
    _Base = object


def _is_fragment_discard(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and call_name(statement.value.func) == FRAGMENT_DISCARD_OPERATION
    )


class DeviceInferenceMixin(_Base):
    """GPU / Device-only inference behavior layered over `CoreInference`."""

    host: bool = False

    def _validate_direct_fragment_discard(self, function: ast.FunctionDef) -> None:
        """Statements after a discard are not typed, so a non-fragment entry is rejected here before its return
        validation reports the skipped return instead."""
        if not function.decorator_list:
            return
        function_kind = decorator_name(function.decorator_list[0])
        if function_kind not in ENTRY_DECORATORS or ENTRY_DECORATOR_STAGES[function_kind] == "fragment":
            return
        discard = next(
            (
                statement
                for statement in ast.walk(function)
                if isinstance(statement, ast.stmt) and _is_fragment_discard(statement)
            ),
            None,
        )
        if discard is not None:
            raise self.error(discard, f"{FRAGMENT_DISCARD_OPERATION}() is not available in this shader stage")

    @staticmethod
    def _function_effects(body: tuple[TypedStatement, ...]) -> tuple[TypedEffect, ...]:
        effects: list[TypedEffect] = []

        def collect(statement: TypedStatement) -> None:
            for effect in statement.effects:
                if effect not in effects:
                    effects.append(effect)
            for child in statement.children:
                collect(child)

        for statement in body:
            collect(statement)
        return tuple(effects)

    def _validate_effect_access(
        self,
        effect: StorageEffect,
        parameter: TypedParameter,
        source: ast.AST,
    ) -> None:
        if effect.kind is StorageEffectKind.READ and parameter.access is AccessMode.WRITE:
            raise self.error(source, f"effect reads write-only TensorView '{parameter.name}'")
        if effect.kind is StorageEffectKind.WRITE and parameter.access is AccessMode.READ:
            raise self.error(source, f"effect writes read-only TensorView '{parameter.name}'")

    def _is_workgroup_storage(self, expression: ast.expr) -> bool:
        record = self.expression_records.get(id(expression))
        value_type = record[1] if record is not None else None
        return (
            isinstance(value_type, ConcreteType)
            and value_type.kind == "tensor_view"
            and value_type.arguments[3] == "workgroup"
        )

    def _validate_call_aliases(self, call: ast.Call, effects: list[tuple[str, StorageEffect]]) -> None:
        for index, (left_formal, left) in enumerate(effects):
            for right_formal, right in effects[index + 1 :]:
                if left_formal == right_formal or left.owner != right.owner:
                    continue
                if (
                    left.kind is StorageEffectKind.WRITE or right.kind is StorageEffectKind.WRITE
                ) and left.region.overlaps(right.region):
                    name = call_name(call.func)
                    raise self.error(call, f"helper call '{name}' has incompatible aliased Storage effects")

    @staticmethod
    def _storage_region(node: ast.Subscript) -> StorageRegion:
        indices = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        constants: list[int] = []
        for index in indices:
            if not isinstance(index, ast.Constant) or not isinstance(index.value, int) or isinstance(index.value, bool):
                return StorageRegion(StorageRegionKind.UNKNOWN)
            constants.append(index.value)
        return StorageRegion(StorageRegionKind.ELEMENT, tuple(constants))

    @classmethod
    def _storage_effects(
        cls,
        statement: ast.stmt,
        expressions: list[TypedExpression],
        parameters: dict[str, TypedParameter],
    ) -> tuple[StorageEffect, ...]:
        effects: list[StorageEffect] = []
        workgroup_subscripts = {
            id(expression.source)
            for expression in expressions
            if isinstance(expression.source, ast.Subscript)
            and expression.operand_types
            and expression.operand_types[0].kind == "tensor_view"
            and expression.operand_types[0].arguments[3] == "workgroup"
        }

        def effect_for(node: ast.Subscript, kind: StorageEffectKind) -> StorageEffect | None:
            if not isinstance(node.value, ast.Name):
                return None
            parameter = parameters.get(node.value.id)
            if parameter is None and id(node) in workgroup_subscripts:
                return StorageEffect(
                    kind,
                    StorageOwner(StorageOwnerKind.WORKGROUP_LOCAL, node.value.id),
                    cls._storage_region(node),
                )
            if parameter is None or parameter.type.kind != "tensor_view":
                return None
            shape = parameter.type.arguments[1]
            indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            partial = isinstance(shape, tuple) and len(indices) < len(shape)
            return StorageEffect(
                kind,
                StorageOwner(StorageOwnerKind.PARAMETER, parameter.name),
                StorageRegion(StorageRegionKind.UNKNOWN) if partial else cls._storage_region(node),
            )

        augmented_target = statement.target if isinstance(statement, ast.AugAssign) else None
        for expression in expressions:
            node = expression.source
            if not isinstance(node, ast.Subscript):
                continue
            if not isinstance(node.ctx, ast.Load) and node is not augmented_target:
                continue
            effect = effect_for(node, StorageEffectKind.READ)
            if effect is not None and effect not in effects:
                effects.append(effect)

        target: ast.expr | None = None
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
        elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
            target = statement.target
        if isinstance(target, ast.Subscript):
            effect = effect_for(target, StorageEffectKind.WRITE)
            if effect is not None and effect not in effects:
                effects.append(effect)

        return tuple(effects)

    def _resource_effects(
        self,
        expressions: list[TypedExpression],
        parameters: dict[str, TypedParameter],
    ) -> tuple[ResourceEffect, ...]:
        effects: list[ResourceEffect] = []
        for expression in expressions:
            if expression.operation not in {"texture_sample", "texture_sample_bias", "texture_size", "texture_load"}:
                continue
            call = expression.source
            if not isinstance(call, ast.Call) or not call.args or not isinstance(call.args[0], ast.Name):
                continue
            texture_parameter = parameters.get(call.args[0].id)
            if texture_parameter is None or texture_parameter.type.kind != "texture":
                continue
            sampler_mode: str | None = None
            if expression.operation == "texture_load":
                if texture_parameter.type.arguments[3] != "sampled":
                    continue
                stages = GRAPHICS_STAGES
                has_lod = False
            elif expression.operation == "texture_size":
                stages = GRAPHICS_STAGES
                has_lod = len(call.args) == 2
            else:
                argument_kinds = ["texture"]
                for argument in call.args[1:]:
                    parameter = parameters.get(argument.id) if isinstance(argument, ast.Name) else None
                    argument_kinds.append(parameter.type.kind if parameter is not None else "value")
                sampling = (
                    texture_bias_sampling_contract(argument_kinds)
                    if expression.operation == "texture_sample_bias"
                    else texture_sampling_contract(argument_kinds)
                )
                if sampling is None:
                    continue
                stages = sampling.stages
                has_lod = sampling.has_lod
                sampler_mode = sampling.sampler_mode
            effect = ResourceEffect(expression.operation, texture_parameter.name, stages, has_lod, sampler_mode)
            if effect not in effects:
                effects.append(effect)
        return tuple(effects)

    def _synchronization_effects(
        self, expressions: list[TypedExpression], parameters: dict[str, TypedParameter]
    ) -> tuple[AtomicEffect | BarrierEffect | StorageEffect, ...]:
        effects: list[AtomicEffect | BarrierEffect | StorageEffect] = []
        for expression in expressions:
            call = expression.source
            if not isinstance(call, ast.Call):
                continue
            if expression.operation in {"workgroup_barrier", "storage_barrier"}:
                effect = BarrierEffect(
                    MemoryOrdering.ACQUIRE_RELEASE,
                    EffectScope.WORKGROUP if expression.operation == "workgroup_barrier" else EffectScope.DEVICE,
                )
            elif expression.operation in ATOMIC_OPERATION_NAMES:
                if len(call.args) != 3:
                    raise self.error(call, "internal compiler error: typed atomic call has invalid arity")
                if not isinstance(call.args[0], ast.Name):
                    raise self.error(call.args[0], "internal compiler error: typed atomic owner is not a name")
                index = call.args[1]
                index_nodes = list(index.elts) if isinstance(index, ast.Tuple) else [index]
                constant_indices = tuple(
                    item.value
                    for item in index_nodes
                    if isinstance(item, ast.Constant)
                    and isinstance(item.value, int)
                    and not isinstance(item.value, bool)
                )
                region = (
                    StorageRegion(StorageRegionKind.ELEMENT, constant_indices)
                    if len(constant_indices) == len(index_nodes)
                    else StorageRegion(StorageRegionKind.UNKNOWN)
                )
                owner_record = self.expression_records.get(id(call.args[0]))
                if owner_record is None or not isinstance(owner_record[1], ConcreteType):
                    raise self.error(call.args[0], "internal compiler error: atomic storage owner has no type")
                owner_type = owner_record[1]
                if owner_type.kind != "tensor_view":
                    raise self.error(
                        call.args[0],
                        f"internal compiler error: atomic storage owner has unexpected type '{owner_type.kind}'",
                    )
                workgroup = owner_type.arguments[3] == "workgroup"
                scope = EffectScope.WORKGROUP if workgroup else EffectScope.DEVICE
                owner_kind = (
                    StorageOwnerKind.PARAMETER
                    if call.args[0].id in parameters or not workgroup
                    else StorageOwnerKind.WORKGROUP_LOCAL
                )
                owner = StorageOwner(owner_kind, call.args[0].id)
                effect = AtomicEffect(
                    expression.operation.removeprefix("atomic_"),
                    owner,
                    region,
                    MemoryOrdering.RELAXED,
                    scope,
                )
                storage_effect = StorageEffect(StorageEffectKind.WRITE, owner, region, atomic=True)
                if scope is EffectScope.DEVICE and storage_effect not in effects:
                    effects.append(storage_effect)
            else:
                continue
            if effect not in effects:
                effects.append(effect)
        return tuple(effects)

    def _view_subtensor_type(self, node: ast.Subscript, view: ConcreteType) -> ConcreteType | None:
        """The Tensor that `k` leading indices into a rank-`r` TensorView select, over its `r - k` trailing axes; None
        when `node` indexes every axis."""

        shape = view.arguments[1] if len(view.arguments) > 1 else None
        indices = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        if not isinstance(shape, tuple) or len(indices) >= len(shape):
            return None
        if any(isinstance(index, (ast.Slice, ast.Starred)) for index in indices):
            raise self.error(node.slice, "a TensorView takes integer indices; slice it on the host with view(...)")
        trailing = shape[len(indices) :]
        if not all(isinstance(extent, int) and extent > 0 for extent in trailing):
            raise self.error(node, "a sub-tensor load needs static trailing extents")
        element = view.arguments[0]
        assert isinstance(element, ConcreteType)
        if element.kind != "scalar":
            raise self.error(node, f"a sub-tensor load needs scalar elements; the view holds {element.spelling}")
        return ConcreteType("tensor", "Tensor", (element, *trailing))

    def _subgroup_call(self, node: ast.Call, environment: dict[str, InferenceType], name: str) -> InferenceType:
        arity = 0 if name in {"subgroup_size", "subgroup_lane"} else 2 if name == "subgroup_shuffle" else 1
        if len(node.args) != arity or node.keywords:
            raise self.error(node, f"{name} takes {arity} argument{'' if arity == 1 else 's'}")
        if arity == 0:
            return scalar("u32")
        value = default_type(self._expression(node.args[0], environment))
        if name in {"subgroup_count", "subgroup_exclusive_count"}:
            if not isinstance(value, ConcreteType) or value.kind != "scalar" or value.name != "bool":
                raise self.error(node.args[0], f"{name} takes a bool flag")
            return scalar("u32")
        if not (
            isinstance(value, ConcreteType) and value.kind == "scalar" and value.name in {"i32", "u32", "f32", "f64"}
        ):
            raise self.error(node.args[0], f"{name} takes an i32, u32, f32 or f64 value")
        self._constrain_literal(node.args[0], value)
        if name == "subgroup_shuffle":
            lane = self._expression(node.args[1], environment)
            if not can_convert(lane, scalar("u32")):
                raise self.error(node.args[1], "subgroup_shuffle lane must be a u32 value")
            self._constrain_literal(node.args[1], scalar("u32"))
        return value

    def _infer_target_leading_intrinsic(
        self, node: ast.Call, environment: dict[str, InferenceType], name: str
    ) -> InferenceType | None:
        if name in STORAGE_CREATIONS and not self._receiver(node.func, environment):
            raise self.error(
                node, f"vd.{name} allocates storage, which only host code does; device code builds Tensor Values"
            )
        if name == "workgroup_storage":
            if len(node.args) != 1 or len(node.keywords) != 1 or node.keywords[0].arg != "shape":
                raise self.error(node, "workgroup_storage requires an element type and shape=(...)")
            element = self.parse_type(node.args[0])
            if not is_abi_stable_value(element, lambda struct: tuple(value for _, value in self.structs[struct])):
                raise self.error(node.args[0], "workgroup_storage element must be an ABI-stable Value")
            shape_node = node.keywords[0].value
            if not isinstance(shape_node, ast.Tuple):
                raise self.error(shape_node, "workgroup_storage shape must be a tuple")
            shape: list[int] = []
            for extent in shape_node.elts:
                if (
                    not isinstance(extent, ast.Constant)
                    or not isinstance(extent.value, int)
                    or isinstance(extent.value, bool)
                    or extent.value <= 0
                ):
                    raise self.error(extent, "workgroup_storage dimensions must be positive compile-time integers")
                shape.append(extent.value)
            shape_tuple = tuple(shape)
            footprint = workgroup_physical_bytes(element, shape_tuple, self.structs.__getitem__)
            if footprint > MAX_WORKGROUP_STORAGE or self.workgroup_storage_bytes > MAX_WORKGROUP_STORAGE - footprint:
                raise self.error(
                    node, "combined workgroup storage exceeds 64 KiB, the most workgroup storage any target allows"
                )
            self.workgroup_storage_bytes += footprint
            return ConcreteType("tensor_view", "TensorView", (element, shape_tuple, "read_write", "workgroup"))
        if name in ATOMIC_OPERATION_NAMES:
            if len(node.args) != 3 or node.keywords:
                raise self.error(node, f"{name} requires storage, index, and value")
            if not isinstance(node.args[0], ast.Name):
                raise self.error(node.args[0], f"{name} requires a named storage owner")
            storage = self._expression(node.args[0], environment)
            index = default_type(self._expression(node.args[1], environment))
            value = self._expression(node.args[2], environment)
            if not isinstance(storage, ConcreteType) or storage.kind != "tensor_view":
                raise self.error(node.args[0], f"{name} requires a writable TensorView")
            element, shape, _, _ = storage.arguments
            assert isinstance(element, ConcreteType)
            assert isinstance(shape, tuple)
            if storage.arguments[2] == "read":
                raise self.error(node.args[0], f"{name} requires a writable TensorView")
            supported_elements = {"i32", "u32", "f32", "f64"} if name == "atomic_add" else {"i32", "u32"}
            if element.kind != "scalar" or element.name not in supported_elements:
                expected = "i32, u32, f32, or f64" if name == "atomic_add" else "i32 or u32"
                raise self.error(node.args[0], f"{name} requires {expected} storage elements")
            index_nodes = list(node.args[1].elts) if isinstance(node.args[1], ast.Tuple) else [node.args[1]]
            if len(shape) == 1:
                if len(index_nodes) != 1 or not index.is_integer:
                    raise self.error(node.args[1], f"{name} rank-one index must be an integer")
            elif not isinstance(node.args[1], ast.Tuple) or len(index_nodes) != len(shape):
                raise self.error(node.args[1], f"{name} requires one tuple index per TensorView dimension")
            else:
                for index_node in index_nodes:
                    if not default_type(self._expression(index_node, environment)).is_integer:
                        raise self.error(index_node, f"{name} indices must be integers")
            if not can_convert(value, element):
                raise self.error(node.args[2], f"{name} value must be {element.spelling}")
            self._constrain_literal(node.args[2], element)
            return element
        if name in {"workgroup_barrier", "storage_barrier", FRAGMENT_DISCARD_OPERATION}:
            if node.args or node.keywords:
                raise self.error(node, f"{name} does not accept arguments")
            return ConcreteType("void", "void")
        if name == "workgroup_uniform":
            if len(node.args) != 1 or node.keywords:
                raise self.error(node, "workgroup_uniform takes one value")
            value = default_type(self._expression(node.args[0], environment))
            if not isinstance(value, ConcreteType) or value.kind != "scalar":
                raise self.error(node.args[0], "workgroup_uniform takes a scalar value")
            return value
        if name in SUBGROUP_OPERATION_NAMES:
            return self._subgroup_call(node, environment, name)
        return None

    def _infer_target_builtin_call(
        self, node: ast.Call, name: str, arguments: list[InferenceType]
    ) -> InferenceType | None:
        if name in {"texture_load", "texture_store"}:
            expected_arguments = 2 if name == "texture_load" else 3
            if len(arguments) != expected_arguments or not isinstance(arguments[0], ConcreteType):
                raise self.error(node, f"{name} requires a texture and coordinates")
            texture = arguments[0]
            if texture.kind != "texture":
                raise self.error(node.args[0], f"{name} requires a Texture")
            dimension, element, _, access = texture.arguments
            if name == "texture_store" and access == "sampled":
                raise self.error(node.args[0], "texture_store requires a storage Texture")
            rank = TEXEL_COORDINATE_RANK.get(str(dimension))
            if rank is None:
                raise self.error(node.args[0], f"texture_load cannot address texels of a {dimension} texture")
            coordinates = arguments[1]
            coordinate_element = (
                coordinates.arguments[0]
                if isinstance(coordinates, ConcreteType) and coordinates.kind == "tensor"
                else None
            )
            if (
                not isinstance(coordinates, ConcreteType)
                or coordinates.kind != "tensor"
                or coordinates.arguments[1:] != (rank,)
                or not isinstance(coordinate_element, ConcreteType)
                or not coordinate_element.is_integer
            ):
                raise self.error(
                    node.args[1],
                    f"{name} coordinates for a {dimension} texture must be a {rank}-component integer vector",
                )
            assert isinstance(element, ConcreteType)
            texel = ConcreteType("tensor", "Tensor", (element, 4))
            if name == "texture_load":
                if access == "write":
                    raise self.error(node.args[0], "texture_load requires read or read_write access")
                return texel
            if access == "read":
                raise self.error(node.args[0], "texture_store requires write or read_write access")
            if not can_convert(arguments[2], texel):
                raise self.error(node.args[2], f"texture_store value must be {texel.spelling}")
            return ConcreteType("void", "void")
        if name == "texture_sample":
            if len(arguments) not in {2, 3, 4} or not isinstance(arguments[0], ConcreteType):
                raise self.error(node, "texture_sample requires a texture and coordinates")
            texture = arguments[0]
            if texture.kind != "texture" or texture.arguments[3] != "sampled":
                raise self.error(node, "texture_sample requires a texture and coordinates")
            coordinate_index = (
                2
                if len(arguments) >= 3 and isinstance(arguments[1], ConcreteType) and arguments[1].kind == "sampler"
                else 1
            )
            if coordinate_index >= len(arguments) or not isinstance(arguments[coordinate_index], ConcreteType):
                raise self.error(node, "texture_sample requires coordinates")
            element = texture.arguments[1]
            assert isinstance(element, ConcreteType)
            if element.is_integer:
                raise self.error(node.args[0], "integer textures are read with texture_load, not texture_sample")
            dimension = texture.arguments[0]
            rank = SAMPLE_COORDINATE_RANK.get(str(dimension))
            coordinates = arguments[coordinate_index]
            if rank is None or coordinates != ConcreteType("tensor", "Tensor", (element, rank)):
                raise self.error(
                    node,
                    f"texture_sample coordinates for a {dimension} texture "
                    f"must be a {rank}-component floating-point vector",
                )
            return ConcreteType("tensor", "Tensor", (element, 4))
        if name == "texture_sample_bias":
            if (
                len(arguments) != 4
                or not isinstance(arguments[0], ConcreteType)
                or arguments[0].kind != "texture"
                or arguments[0].arguments[3] != "sampled"
                or not isinstance(arguments[1], ConcreteType)
                or arguments[1].kind != "sampler"
            ):
                raise self.error(node, "texture_sample_bias requires a sampled texture, sampler, coordinates, and bias")
            texture = arguments[0]
            element = texture.arguments[1]
            assert isinstance(element, ConcreteType)
            if element.is_integer:
                raise self.error(node.args[0], "integer textures are read with texture_load, not texture_sample_bias")
            dimension = texture.arguments[0]
            rank = SAMPLE_COORDINATE_RANK.get(str(dimension))
            if rank is None or arguments[2] != ConcreteType("tensor", "Tensor", (element, rank)):
                raise self.error(
                    node.args[2],
                    f"texture_sample_bias coordinates for a {dimension} texture "
                    f"must be a {rank}-component floating-point vector",
                )
            bias = arguments[3]
            if isinstance(bias, ConcreteType) and (bias.kind != "scalar" or not bias.is_float):
                raise self.error(node.args[3], "texture_sample_bias bias must be a floating-point scalar")
            return ConcreteType("tensor", "Tensor", (element, 4))
        if name == "texture_size":
            if not arguments or not isinstance(arguments[0], ConcreteType) or arguments[0].kind != "texture":
                raise self.error(node, "texture_size requires a texture and optional lod")
            rank = SIZE_RANK[str(arguments[0].arguments[0])]
            return ConcreteType("tensor", "Tensor", (scalar("u32"), rank))
        return None
