from __future__ import annotations

import importlib
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, BackendRow, backend_matrix_test, expand_backend_matrix_tests
from language_contract_cases import case_by_id
from language_contract_runner import assert_verified_ir
from language_contract_traceability import covers_case
from vernon_dsl.program_frontend import BuiltinDslProvider


@vd.kernel(workgroup_size=(1, 1, 1))
def module_square(
    source: vd.TensorView[vd.f32, (1,), vd.read],
    output: vd.TensorView[vd.f32, (1,), vd.write],
) -> None:
    output[0] = source[0] * source[0]


@vd.kernel(workgroup_size=(1, 1, 1))
def module_square_in_place(values: vd.TensorView[vd.f32, (1,), vd.read_write]) -> None:
    values[0] = values[0] * values[0]


@vd.kernel(workgroup_size=(1, 1, 1))
def module_cube(source: vd.TensorView[vd.f32, (1,), vd.read], output: vd.TensorView[vd.f32, (1,), vd.write]) -> None:
    output[0] = source[0] * source[0] * source[0]


@vd.struct
class ModulePair:
    left: vd.f32
    right: vd.f32


@vd.struct(shared=True)
class ModuleBounds:
    low: vd.i32
    extents: vd.Tensor[vd.i32, (3,)]


@vd.kernel(workgroup_size=(1, 1, 1))
def module_fold_tables(
    output: vd.TensorView[vd.f32, (3,), vd.write],
    table: vd.Tensor[vd.i32, (3,)],
    bounds: ModuleBounds,
    weights: vd.Tensor[vd.f32, (3,)],
) -> None:
    for i in vd.static(range(3)):
        output[i] = vd.f32(table[i] + bounds.low * bounds.extents[i]) * weights[i]


@vd.kernel(workgroup_size=(1, 1, 1))
def module_copy_pair(
    source: vd.TensorView[ModulePair, (1,), vd.read],
    output: vd.TensorView[ModulePair, (1,), vd.write],
) -> None:
    output[0] = source[0]


MODULE_WIDTH = vd.specialization("MODULE_WIDTH", vd.i32)
MODULE_OFFSET = vd.specialization("MODULE_OFFSET", vd.i32)


@vd.kernel(workgroup_size=(1, 1, 1))
def module_add_offset(values: vd.TensorView[vd.f32, (MODULE_WIDTH,), vd.read_write]) -> None:
    for i in vd.static(range(MODULE_WIDTH)):
        values[i] = values[i] + vd.f32(MODULE_OFFSET)


class OffsetLaunches(vd.Module):
    """A launch per offset, its specializations known only per element of `launches`."""

    def __init__(self) -> None:
        super().__init__()
        self.launches = tuple((offset, {MODULE_WIDTH: 4, MODULE_OFFSET: offset}) for offset in (1, 2))

    def forward(self, values) -> None:
        for _offset, cooked in self.launches:
            module_add_offset(values, grid=(1, 1, 1), specializations=cooked)


@vd.kernel(workgroup_size=(1, 1, 1))
def module_scale(
    source: vd.TensorView[vd.f32, (1,), vd.read],
    output: vd.TensorView[vd.f32, (1,), vd.write],
    factor: vd.i32,
) -> None:
    output[0] = source[0] * vd.f32(factor)


@vd.kernel(workgroup_size=(1, 1, 1))
def module_copy_dynamic(
    source: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
) -> None:
    output[0] = source[0]


class PowerBranch(vd.Module):
    def __init__(self, *, power: int, grid: tuple[int, int, int]):
        super().__init__()
        if power not in {2, 3}:
            raise ValueError("PowerBranch supports square or cube")
        self.power = power
        self.grid = grid

    def forward(self, source: vd.TensorStorage) -> vd.TensorStorage:
        output = vd.storage.empty_like(source)
        if self.power == 2:
            module_square(source, output, grid=self.grid)
        else:
            module_cube(source, output, grid=self.grid)
        return output


@dataclass
class FanInOutput:
    square: vd.TensorStorage
    cube: vd.TensorStorage


class FanIn(vd.Module):
    def __init__(self, *, grid: tuple[int, int, int] = (1, 1, 1)):
        super().__init__()
        self.grid = grid
        self.square = PowerBranch(power=2, grid=grid)
        self.cube = PowerBranch(power=3, grid=grid)

    def forward(self, source: vd.TensorStorage) -> FanInOutput:
        return FanInOutput(self.square(source), self.cube(source))


class KernelAndChildRead(vd.Module):
    def __init__(self) -> None:
        super().__init__()
        self.square = PowerBranch(power=2, grid=(1, 1, 1))

    def forward(self, source: vd.TensorStorage[vd.f32, (1,), vd.read]) -> FanInOutput:
        cube = vd.storage.empty_like(source)
        module_cube(source, cube)
        return FanInOutput(self.square(source), cube)


class AnnotatedSquare(vd.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        source: vd.TensorView[vd.f32, (1,), vd.read],
    ) -> vd.TensorStorage:
        output = vd.storage.empty_like(source)
        module_square(source, output)
        return output


class ElementTypedStorage(vd.Module):
    def forward(self, source: vd.TensorStorage[vd.f32]) -> vd.TensorStorage:
        output = vd.storage.empty_like(source)
        module_square(source, output)
        return output


class FullyTypedStorage(vd.Module):
    def forward(
        self,
        source: vd.TensorStorage[vd.f32, (1,), vd.read],
    ) -> vd.TensorStorage:
        output = vd.storage.empty_like(source)
        module_copy_dynamic(source, output)
        return output


class ReadWriteTypedStorage(vd.Module):
    def forward(self, value: vd.TensorStorage[vd.f32]) -> vd.TensorStorage:
        module_square(value, value)
        return value


class AggregateCopy(vd.Module):
    def forward(
        self,
        source: vd.TensorView[ModulePair, (1,), vd.read],
    ) -> vd.TensorStorage:
        output = vd.storage.empty_like(source)
        module_copy_pair(source, output)
        return output


class ScaleByHostConstant(vd.Module):
    def __init__(self) -> None:
        super().__init__()
        self.factor = np.int32(3)

    def forward(self, source: vd.TensorStorage) -> vd.TensorStorage:
        output = vd.storage.empty_like(source)
        module_scale(source, output, self.factor, grid=(1, 1, 1))
        return output


def _read_only(values: np.ndarray) -> np.ndarray:
    values.flags.writeable = False
    return values


class FoldCapturedTables(vd.Module):
    def __init__(self) -> None:
        super().__init__()
        self.table = (1, 2, 3)
        self.bounds = ModuleBounds(low=2, extents=(1, 2, 3))
        self.weights = _read_only(np.array([0.5, 1.0, 2.0], dtype=np.float32))

    def forward(self) -> vd.TensorStorage:
        output = vd.storage.zeros(dtype=vd.f32, shape=(3,))
        module_fold_tables(output, self.table, self.bounds, self.weights, grid=(1, 1, 1))
        return output


class MixedGrid(vd.Module):
    def forward(self, source: vd.TensorStorage, groups_x: vd.u32) -> vd.TensorStorage:
        output = vd.storage.empty_like(source)
        module_square(source, output, grid=(groups_x, 2, 1))
        return output


def _builtin_program_value(value_id: int, dtype: str, shape: list[int]) -> dict[str, object]:
    semantic_type = f"tensor_view<{'?x' * len(shape)}{dtype}>" if shape else dtype
    return {
        "id": value_id,
        "type": semantic_type,
        "dtype": dtype,
        "shape": shape,
        "value_layout": {
            "scope": "element",
            "layout_hash": f"test-{dtype}",
            "byte_size": 4,
            "alignment": 4,
            "leaves": [
                {
                    "path": [],
                    "dtype": dtype,
                    "byte_offset": 0,
                    "scalar_count": 1,
                    "shape": [],
                }
            ],
        },
    }


@expand_backend_matrix_tests
class ModuleTests(unittest.TestCase):
    def test_fusion_dsl_provider_lowers_builtin_add_request(self) -> None:
        values = {index: _builtin_program_value(index, "f32", [4]) for index in range(3)}
        request = {
            "implementation_hint": "vernon.builtin.add",
            "bindings": [
                {"parameter": "left", "value": 0},
                {"parameter": "right", "value": 1},
                {"parameter": "output", "value": 2},
            ],
        }

        implementation = BuiltinDslProvider().lower(request, values)

        self.assertIsNotNone(implementation)
        assert implementation is not None
        self.assertEqual(implementation.callee, "vernon.builtin.add")
        self.assertEqual(implementation.entry, "_program_add_f32_rank1")
        self.assertIn('vernon.source_name = "output"', implementation.mlir)

    def test_fusion_dsl_provider_lowers_rank_two_builtin_add_with_view_shape(
        self,
    ) -> None:
        values = {index: _builtin_program_value(index, "f32", [2, 3]) for index in range(3)}
        request = {
            "implementation_hint": "vernon.builtin.add",
            "bindings": [
                {"parameter": "left", "value": 0},
                {"parameter": "right", "value": 1},
                {"parameter": "output", "value": 2},
            ],
        }

        implementation = BuiltinDslProvider().lower(request, values)

        self.assertIsNotNone(implementation)
        assert implementation is not None
        self.assertEqual(implementation.entry, "_program_add_f32_rank2")
        self.assertIn("global_invocation_id", implementation.mlir)
        self.assertIn('"vernon.get_shape"', implementation.mlir)
        self.assertIn("tensor<2xi32>", implementation.mlir)
        self.assertIn('!vernon.tensor_view<f32, [-1, -1], "write", "device">', implementation.mlir)
        self.assertNotIn("2x3", implementation.mlir)

    def test_fusion_dsl_provider_lowers_dynamic_rank_builtin_add(self) -> None:
        values = {index: _builtin_program_value(index, "f32", [-1, -1]) for index in range(3)}
        request = {
            "implementation_hint": "vernon.builtin.add",
            "bindings": [
                {"parameter": "left", "value": 0},
                {"parameter": "right", "value": 1},
                {"parameter": "output", "value": 2},
            ],
        }

        implementation = BuiltinDslProvider().lower(request, values)

        self.assertIsNotNone(implementation)
        assert implementation is not None
        self.assertEqual(implementation.entry, "_program_add_f32_rank2")
        self.assertIn("[-1, -1]", implementation.mlir)

    def test_fusion_dsl_provider_lowers_builtin_copy_request(self) -> None:
        values = {index: _builtin_program_value(index, "f32", [4]) for index in range(2)}
        request = {
            "implementation_hint": "vernon.builtin.copy",
            "bindings": [
                {"parameter": "source", "value": 0},
                {"parameter": "output", "value": 1},
            ],
        }

        implementation = BuiltinDslProvider().lower(request, values)

        self.assertIsNotNone(implementation)
        assert implementation is not None
        self.assertEqual(implementation.callee, "vernon.builtin.copy")
        self.assertEqual(implementation.entry, "_program_copy_f32_rank1")

    def test_fusion_dsl_provider_selects_copy_kernel_by_program_value_rank(self) -> None:
        rank_one = BuiltinDslProvider().lower(
            {
                "implementation_hint": "vernon.builtin.copy",
                "bindings": [
                    {"parameter": "source", "value": 0},
                    {"parameter": "output", "value": 1},
                ],
            },
            {index: _builtin_program_value(index, "f32", [1]) for index in range(2)},
        )
        rank_two = BuiltinDslProvider().lower(
            {
                "implementation_hint": "vernon.builtin.copy",
                "bindings": [
                    {"parameter": "source", "value": 0},
                    {"parameter": "output", "value": 1},
                ],
            },
            {index: _builtin_program_value(index, "f32", [-1, -1]) for index in range(2)},
        )

        self.assertIsNotNone(rank_one)
        self.assertIsNotNone(rank_two)
        assert rank_one is not None and rank_two is not None
        self.assertEqual(rank_one.callee, "vernon.builtin.copy")
        self.assertEqual(rank_two.callee, "vernon.builtin.copy")
        self.assertEqual(rank_one.entry, "_program_copy_f32_rank1")
        self.assertEqual(rank_two.entry, "_program_copy_f32_rank2")
        self.assertIn("[-1]", rank_one.mlir)
        self.assertIn("[-1, -1]", rank_two.mlir)
        self.assertNotIn("[-1, -1]", rank_one.mlir)

    @classmethod
    def setUpClass(cls) -> None:
        try:
            importlib.import_module("vernon_dsl._native")
        except (ImportError, OSError) as error:
            raise unittest.SkipTest("native Vernon compiler and runtime are unavailable") from error
        vd.init(arch=vd.cpu)

    def test_init_registers_children_and_uses_native_program_ad_abi(self) -> None:
        module = FanIn()
        self.assertEqual(tuple(module.modules), ("square", "cube"))
        self.assertEqual(
            tuple(name for name, _ in module.named_modules()),
            ("", "square", "cube"),
        )

        source = vd.storage.from_numpy(np.array([2.0], dtype=np.float32))
        outputs, pullback = vd.ad.vjp(
            module,
            wrt=("source",),
            outputs=("square", "cube"),
        )(source)

        np.testing.assert_array_equal(outputs.square.to_numpy(), np.array([4.0], dtype=np.float32))
        np.testing.assert_array_equal(outputs.cube.to_numpy(), np.array([8.0], dtype=np.float32))
        specialization = next(iter(module._program_cache._partition(vd.current_session()).snapshot.values()))
        signature = specialization.executable.program_ad_signature
        self.assertEqual([value["path"] for value in signature["inputs"]], ["source"])
        self.assertEqual([value["path"] for value in signature["outputs"]], ["square", "cube"])
        self.assertEqual([value["path"] for value in signature["cotangents"]], ["square", "cube"])
        self.assertEqual([value["path"] for value in signature["gradients"]], ["source"])
        self.assertNotIn("captures", signature)

        gradients = pullback(
            {
                "square": np.array([1.0], dtype=np.float32),
                "cube": np.array([2.0], dtype=np.float32),
            }
        )

        np.testing.assert_array_equal(gradients["source"].to_numpy(), np.array([28.0], dtype=np.float32))

    def test_calls_hold_independent_outputs_and_tapes(self) -> None:
        module = FanIn()
        program = vd.ad.vjp(module, wrt=("source",), outputs=("square", "cube"))
        _, first = program(vd.storage.from_numpy(np.array([2.0], dtype=np.float32)))
        _, second = program(vd.storage.from_numpy(np.array([3.0], dtype=np.float32)))

        first_gradient = first(
            {
                "square": np.ones((1,), dtype=np.float32),
                "cube": np.zeros((1,), dtype=np.float32),
            }
        )
        second_gradient = second(
            {
                "square": np.zeros((1,), dtype=np.float32),
                "cube": np.ones((1,), dtype=np.float32),
            }
        )

        np.testing.assert_array_equal(first_gradient["source"].to_numpy(), np.array([4.0], dtype=np.float32))
        np.testing.assert_array_equal(second_gradient["source"].to_numpy(), np.array([27.0], dtype=np.float32))

    def test_semantic_add_uses_builtin_program_stage(self) -> None:
        module = FanIn()
        _, pullback = vd.ad.vjp(
            module,
            wrt=("source",),
            outputs=("square", "cube"),
        )(vd.storage.from_numpy(np.array([2.0], dtype=np.float32)))
        gradients = pullback(
            {
                "square": np.array([1.0], dtype=np.float32),
                "cube": np.array([2.0], dtype=np.float32),
            }
        )
        np.testing.assert_array_equal(gradients["source"].to_numpy(), np.array([28.0], dtype=np.float32))

    def test_vjp_after_primal_kernel_load_reuses_interned_cpu_entries(self) -> None:
        module = FanIn()
        primal = module(vd.storage.from_numpy(np.array([2.0], dtype=np.float32)))
        np.testing.assert_array_equal(primal.square.to_numpy(), np.array([4.0], dtype=np.float32))
        np.testing.assert_array_equal(primal.cube.to_numpy(), np.array([8.0], dtype=np.float32))

        _, pullback = vd.ad.vjp(
            module,
            wrt=("source",),
            outputs=("square", "cube"),
        )(vd.storage.from_numpy(np.array([2.0], dtype=np.float32)))
        gradients = pullback(
            {
                "square": np.array([1.0], dtype=np.float32),
                "cube": np.array([2.0], dtype=np.float32),
            }
        )
        np.testing.assert_array_equal(gradients["source"].to_numpy(), np.array([28.0], dtype=np.float32))

    def test_plain_module_call_does_not_compile_or_retain_vjp(self) -> None:
        module = FanIn()
        with mock.patch(
            "vernon_dsl._runtime.autodiff._compile_kernel_vjp",
            side_effect=AssertionError("plain Module call compiled VJP"),
        ):
            outputs = module(vd.storage.from_numpy(np.array([2.0], dtype=np.float32)))
        np.testing.assert_array_equal(outputs.square.to_numpy(), np.array([4.0], dtype=np.float32))
        np.testing.assert_array_equal(outputs.cube.to_numpy(), np.array([8.0], dtype=np.float32))
        module(vd.storage.from_numpy(np.array([3.0], dtype=np.float32)))
        self.assertEqual(len(module._program_cache._partition(vd.current_session()).snapshot), 1)

    def test_primal_cache_hit_does_not_reexecute_forward(self) -> None:
        module = AnnotatedSquare()
        first = module(vd.storage.from_numpy(np.array([2.0], dtype=np.float32)).view(access="read"))
        with mock.patch.object(
            AnnotatedSquare,
            "forward",
            side_effect=AssertionError("cache hit reexecuted forward"),
        ):
            second = module(vd.storage.from_numpy(np.array([3.0], dtype=np.float32)).view(access="read"))

        np.testing.assert_array_equal(first.to_numpy(), np.array([4.0], dtype=np.float32))
        np.testing.assert_array_equal(second.to_numpy(), np.array([9.0], dtype=np.float32))

    def test_module_definition_is_immutable_and_shared_by_class(self) -> None:
        first = AnnotatedSquare()
        second = AnnotatedSquare()
        definition = type(first)._module_definition

        self.assertIs(definition, type(second)._module_definition)
        self.assertIs(definition.original_function, AnnotatedSquare.__dict__["forward"])
        self.assertEqual(tuple(definition.signature.parameters), ("source",))
        self.assertIn("source", definition.resolved_annotations)
        self.assertEqual(definition.source_identity[2], "AnnotatedSquare.forward")
        with self.assertRaises(AttributeError):
            definition.__setattr__("signature", definition.signature)

    def test_vjp_cache_hit_does_not_recapture_or_reparse(self) -> None:
        module = AnnotatedSquare()
        transformed = vd.ad.vjp(module, wrt=("source",), outputs=("output",))
        transformed(vd.storage.from_numpy(np.array([2.0], dtype=np.float32)).view(access="read"))

        with (
            mock.patch(
                "vernon_dsl.program._capture_module",
                side_effect=AssertionError("VJP cache hit recaptured forward"),
            ),
            mock.patch(
                "vernon_dsl.program_frontend.parse_program",
                side_effect=AssertionError("VJP cache hit reparsed Program"),
            ),
        ):
            output, _ = transformed(vd.storage.from_numpy(np.array([3.0], dtype=np.float32)).view(access="read"))

        np.testing.assert_array_equal(output.to_numpy(), np.array([9.0], dtype=np.float32))

    @backend_matrix_test(BackendRequirements(gpu=True, compute=True, storage_buffers=True))
    def test_gpu_primal_cache_hit_executes_canonical_program(self, backend: BackendRow) -> None:
        module = FanIn()
        module(vd.storage.from_numpy(np.array([2.0], dtype=np.float32)))
        specialization = next(iter(module._program_cache._partition(vd.current_session()).snapshot.values()))
        self.assertIsNotNone(specialization.native_program)
        with mock.patch(
            "vernon_dsl._runtime.kernel.Kernel.__call__",
            side_effect=AssertionError("native cache hit called Python Kernel.__call__"),
        ):
            outputs = module(vd.storage.from_numpy(np.array([3.0], dtype=np.float32)))
        np.testing.assert_array_equal(outputs.square.to_numpy(), np.array([9.0], dtype=np.float32))
        np.testing.assert_array_equal(outputs.cube.to_numpy(), np.array([27.0], dtype=np.float32))

    def test_program_asset_retains_initialized_module(self) -> None:
        module = AnnotatedSquare()
        asset = vd.program_asset(id="modules/annotated-square", program=module)
        self.assertIs(asset.program, module)

    def test_module_frontend_reflects_nested_kernel_parameter_types(self) -> None:
        from vernon_dsl.program import _parse_module_program

        parsed = _parse_module_program(FanIn())

        self.assertIn("func.func @forward", parsed.mlir)
        self.assertNotIn("func.func @backward", parsed.mlir)
        self.assertIn(
            '%v0: !vernon.tensor_view<f32, [1], "read_write", "device"> {vernon.source_name = "source"',
            parsed.mlir,
        )
        self.assertIn('debug_name = "FanIn.square.module_square"', parsed.mlir)
        self.assertIn('debug_name = "FanIn.cube.module_cube"', parsed.mlir)
        self.assertEqual(parsed.mlir.count('debug_name = "empty_like"'), 2)
        self.assertIn('operand_names = ["source", "output"]', parsed.mlir)
        self.assertEqual(
            tuple((implementation.callee, implementation.entry) for implementation in parsed.implementations),
            (
                ("FanIn.cube.module_cube", "module_cube"),
                ("FanIn.square.module_square", "module_square"),
            ),
        )

    def test_kernel_and_child_module_reads_merge_to_read(self) -> None:
        from vernon_dsl.program import _module_parameter_types

        source = _module_parameter_types(KernelAndChildRead())["source"].storage_metadata
        self.assertEqual(source.access, "read")

    def test_calls_in_a_loop_over_a_module_attribute_reflect_each_element(self) -> None:
        from vernon_dsl.program import _module_parameter_types

        values = _module_parameter_types(OffsetLaunches())["values"].storage_metadata
        self.assertEqual((values.dtype, values.shape, values.access), (vd.f32, (4,), "read_write"))

    def test_typed_storage_constraints_are_completed_and_validated(self) -> None:
        from vernon_dsl.program import _module_parameter_types, _parse_module_program

        element_only = _module_parameter_types(ElementTypedStorage())["source"].storage_metadata
        self.assertEqual(element_only.dtype, vd.f32)
        self.assertEqual(element_only.shape, (1,))
        self.assertEqual(element_only.access, "read")
        self.assertFalse(element_only.as_view)

        fully_typed = _module_parameter_types(FullyTypedStorage())["source"].storage_metadata
        self.assertEqual(fully_typed.dtype, vd.f32)
        self.assertEqual(fully_typed.shape, (1,))
        self.assertEqual(fully_typed.access, "read")
        self.assertFalse(fully_typed.as_view)
        self.assertIn('tensor_view<f32, [1], "read_write"', _parse_module_program(FullyTypedStorage()).mlir)

        read_write = _module_parameter_types(ReadWriteTypedStorage())["value"].storage_metadata
        self.assertEqual(read_write.access, "read_write")

    def test_typed_storage_rejects_conflicting_contracts(self) -> None:
        from vernon_dsl.program import _parse_module_program

        class WrongShape(vd.Module):
            def forward(
                self,
                source: vd.TensorStorage[vd.f32, (2,), vd.read],
            ) -> vd.TensorStorage:
                output = vd.storage.empty_like(source)
                module_square(source, output)
                return output

        class InsufficientAccess(vd.Module):
            def forward(
                self,
                value: vd.TensorStorage[vd.f32, (1,), vd.read],
            ) -> vd.TensorStorage:
                module_square(value, value)
                return value

        with self.assertRaisesRegex(TypeError, "conflicting shapes"):
            _parse_module_program(WrongShape())
        with self.assertRaisesRegex(TypeError, "declared access does not cover"):
            _parse_module_program(InsufficientAccess())

    def test_explicit_owner_contract_rejects_borrowed_view(self) -> None:
        owner = vd.storage.from_numpy(np.array([2.0], dtype=np.float32))
        with self.assertRaisesRegex(TypeError, "requires TensorStorage, not TensorView"):
            ElementTypedStorage()(owner.view(access="read"))

    def test_host_static_kernel_scalars_are_implementation_constants(self) -> None:
        from vernon_dsl.program import _parse_module_program

        parsed = _parse_module_program(ScaleByHostConstant())
        self.assertEqual(parsed.implementations[0].host_constants, (("factor", (3,)),))
        self.assertIn('constant_names = ["factor"]', parsed.mlir)

    def test_captured_kernel_values_are_packed_as_value_inputs_are(self) -> None:
        from vernon_dsl.program import _parse_module_program

        parsed = _parse_module_program(FoldCapturedTables())
        self.assertEqual(
            parsed.implementations[0].host_constants,
            (("table", (1, 2, 3)), ("bounds", (2, 1, 2, 3)), ("weights", (0.5, 1.0, 2.0))),
        )

    @covers_case("LANG-PROGRAM-002/captured-table", layers="FI")
    def test_a_captured_table_folds_into_verified_kernel_ir(self) -> None:
        from vernon_dsl._program_assets.capture import capture_program
        from vernon_dsl._program_assets.compile_orchestration import _native_module, _specialize_program_implementations
        from vernon_dsl._program_assets.source import load_program_asset_declaration

        case = case_by_id("LANG-PROGRAM-002/captured-table")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "asset.py"
            source.write_text(case.source, encoding="utf-8")
            captured = capture_program(load_program_asset_declaration(source, "asset"))
        program = captured.variants[0].ir
        assert_verified_ir(self, program.mlir, case)
        (implementation,) = program.implementations
        self.assertEqual(implementation.host_constants, (("table", (1.0, 2.0, 3.0)),))
        (specialized,) = _specialize_program_implementations(program.implementations, _native_module())
        assert_verified_ir(self, specialized.mlir)
        self.assertIn("dense<[1.000000e+00, 2.000000e+00, 3.000000e+00]> : tensor<3xf32>", specialized.mlir)

    @backend_matrix_test(BackendRequirements(compute=True, storage_buffers=True))
    def test_captured_tensors_and_structs_fold_and_rekey_by_value(self, backend: BackendRow) -> None:
        module = FoldCapturedTables()
        np.testing.assert_array_equal(module().to_numpy(), np.array([1.5, 6.0, 18.0], dtype=np.float32))
        module.table = (4, 5, 6)
        module.bounds = ModuleBounds(low=1, extents=(0, 0, 1))
        module.weights = _read_only(np.array([1.0, 1.0, 1.0], dtype=np.float32))
        np.testing.assert_array_equal(module().to_numpy(), np.array([4.0, 5.0, 7.0], dtype=np.float32))

        scaled = ScaleByHostConstant()
        source = vd.storage.from_numpy(np.array([2.0], dtype=np.float32))
        np.testing.assert_array_equal(scaled(source).to_numpy(), np.array([6.0], dtype=np.float32))
        scaled.factor = np.int32(5)
        np.testing.assert_array_equal(scaled(source).to_numpy(), np.array([10.0], dtype=np.float32))

    def test_a_captured_value_keyed_by_type_is_refused(self) -> None:
        from vernon_dsl.program import _parse_module_program

        for name, value, kind in (
            ("weights", np.array([0.5, 1.0, 2.0], dtype=np.float32), "ndarray"),
            ("table", [1, 2, 3], "list"),
            ("bounds", {"low": 2, "extents": (1, 2, 3)}, "dict"),
            ("table", (1, np.array([2]), 3), "tuple"),
        ):
            with self.subTest(kind=kind):
                module = FoldCapturedTables()
                setattr(module, name, value)
                with self.assertRaisesRegex(TypeError, f"'{name}' is a {kind} a cached Program would not see change"):
                    _parse_module_program(module)

    def test_grid_axes_mix_static_and_program_value_controls(self) -> None:
        from vernon_dsl.program import _parse_module_program

        parsed = _parse_module_program(MixedGrid())
        self.assertIn("grid = array<i64: 1, 2, 1>", parsed.mlir)
        self.assertIn("vernon_program.grid_control_arguments = array<i64: 1, -1, -1>", parsed.mlir)

    def test_module_frontend_reuses_canonical_aggregate_logical_types(self) -> None:
        from vernon_dsl.program import _parse_module_program

        parsed = _parse_module_program(AggregateCopy())

        self.assertEqual(parsed.structs[0][0], "ModulePair")
        self.assertIn('"vernon.struct"()', parsed.mlir)
        self.assertIn(
            '!vernon.tensor_view<!vernon.struct<"ModulePair">, [1], "read_write", "device">',
            parsed.mlir,
        )

    def test_module_frontend_rejects_ambiguous_unused_parameter(self) -> None:
        from vernon_dsl.program import _parse_module_program

        class Ambiguous(vd.Module):
            def forward(self, source: vd.TensorStorage) -> vd.TensorStorage:
                return vd.storage.zeros(dtype=vd.f32, shape=(1,))

        with self.assertRaisesRegex(TypeError, "cannot infer Module parameter 'source'"):
            _parse_module_program(Ambiguous())

    def test_forward_rejects_host_from_numpy(self) -> None:
        from vernon_dsl.frontend.module_ast import interpret_module_forward
        from vernon_dsl.frontend.runtime_types import RuntimeParameterDescriptor

        class HostAlloc(vd.Module):
            def forward(self, source: vd.TensorStorage) -> vd.TensorStorage:
                return vd.storage.from_numpy(np.array([1.0], dtype=np.float32))

        with self.assertRaisesRegex(TypeError, "host session"):
            interpret_module_forward(
                HostAlloc(),
                {"source": RuntimeParameterDescriptor.storage(vd.f32, (1,))},
            )

    def test_forward_values_reach_kernels_only_through_a_returned_storage(self) -> None:
        vd.init(arch=vd.cpu)

        class ReturnedTable(vd.Module):
            def forward(self, output: vd.TensorView[vd.f32, (1,), vd.write]) -> vd.TensorStorage:
                table = vd.storage.from_values((3.0,), dtype=vd.f32)
                module_square_in_place(table, grid=(1, 1, 1))
                module_square(table, output, grid=(1, 1, 1))
                return table

        class TransientTable(vd.Module):
            def forward(self, output: vd.TensorView[vd.f32, (1,), vd.write]) -> None:
                table = vd.storage.from_values((3.0,), dtype=vd.f32)
                module_square(table, output, grid=(1, 1, 1))

        output = vd.storage.zeros(dtype=vd.f32, shape=(1,))
        table = ReturnedTable()(output)
        np.testing.assert_array_equal(table.to_numpy(), np.array((9.0,), dtype=np.float32))
        np.testing.assert_array_equal(output.to_numpy(), np.array((81.0,), dtype=np.float32))
        with self.assertRaisesRegex(TypeError, r"a kernel updates it and forward\(\) returns it"):
            TransientTable()(vd.storage.zeros(dtype=vd.f32, shape=(1,)))

    def test_typed_storage_activity_drives_program_dependencies(self) -> None:
        lowered = module_square._lower()
        entry = next(
            function for function in lowered.frontend.typed_functions if function.source.name == module_square._entry
        )
        assert entry.storage_activity is not None
        self.assertEqual(entry.storage_activity.readable_roots, frozenset({"source"}))
        self.assertEqual(entry.storage_activity.writable_roots, frozenset({"output"}))
        self.assertEqual(entry.storage_activity.dependencies_for("output"), frozenset({"source"}))

    def test_init_must_call_super_and_cannot_capture_runtime_storage(self) -> None:
        class MissingSuper(vd.Module):
            def __init__(self) -> None:
                pass

            def forward(self, source: vd.TensorStorage) -> vd.TensorStorage:
                return source

        with self.assertRaisesRegex(RuntimeError, "super"):
            MissingSuper()(vd.storage.zeros(dtype=vd.f32, shape=(1,)))

        module = FanIn()
        with self.assertRaisesRegex(TypeError, "cannot capture"):
            module.state = vd.storage.zeros(dtype=vd.f32, shape=(1,))


if __name__ == "__main__":
    unittest.main()
