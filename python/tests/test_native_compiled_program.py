from __future__ import annotations

import gc
import json
import re
import struct
import unittest

from backend_test_matrix import (
    BACKEND_TEST_MATRIX,
    BackendRequirements,
    BackendRow,
    backend_matrix_test,
    expand_backend_matrix_tests,
    probe_compiler,
    require_available,
)
from vernon_dsl import _native as native
from vernon_dsl._versions import COMPILER_CONTRACT_VERSION, PROGRAM_VERSION
from vernon_dsl.frontend.compiler import compile_source


def _versioned(module: str) -> str:
    attributes = (
        f"vernon.compiler_contract_version = {COMPILER_CONTRACT_VERSION} : i64, "
        f"vernon.program_version = {PROGRAM_VERSION} : i64"
    )
    return module.replace("$VERNON_VERSION_ATTRIBUTES", attributes)


CPU_MODULE = _versioned(r"""
module attributes {$VERNON_VERSION_ATTRIBUTES} {
  func.func @increment(
      %values: !vernon.tensor_view<f32, [3], "read_write", "device"> {
        vernon.interface = "resource",
        vernon.source_name = "values",
        vernon.set = 0 : i64,
        vernon.binding = 0 : i64
      },
      %id: tensor<3xi32> {
        vernon.interface = "input",
        vernon.builtin = "global_invocation_id",
        vernon.dtype = "u32",
        vernon.abi_leaf_dtypes = ["u32"]
      }) attributes {
        vernon.entry,
        vernon.stage = "compute",
        vernon.workgroup_size = array<i32: 1, 1, 1>,
        vernon.storage_effects = [
          {kind = "read", owner = "values", region = "unknown"},
          {kind = "write", owner = "values", region = "unknown"}
        ]
      } {
    %zero = arith.constant 0 : index
    %id_i32 = tensor.extract %id[%zero] : tensor<3xi32>
    %id_x = arith.index_castui %id_i32 : i32 to index
    %value = "vernon.load"(%values, %id_x) :
        (!vernon.tensor_view<f32, [3], "read_write", "device">, index) -> f32
    %one = arith.constant 1.0 : f32
    %sum = arith.addf %value, %one : f32
    "vernon.store"(%sum, %values, %id_x) :
        (f32, !vernon.tensor_view<f32, [3], "read_write", "device">, index) -> ()
    return
  }
}
""")

DYNAMIC_CPU_MODULE = CPU_MODULE.replace("[3]", "[-1]")

MULTI_ENTRY_MODULE = _versioned(r"""
module attributes {$VERNON_VERSION_ATTRIBUTES} {
  func.func @vertex_main(
      %position: tensor<4xf32> {
        vernon.interface = "input", vernon.location = 0 : i64
      },
      %color: tensor<3xf32> {
        vernon.interface = "input", vernon.location = 1 : i64
      }) -> (
      tensor<4xf32> {
        vernon.interface = "output", vernon.builtin = "position"
      },
      tensor<3xf32> {
        vernon.interface = "output", vernon.location = 0 : i64
      }) attributes {vernon.entry, vernon.stage = "vertex"} {
    return %position, %color : tensor<4xf32>, tensor<3xf32>
  }
  func.func @fragment_main(
      %color: tensor<3xf32> {
        vernon.interface = "input", vernon.location = 0 : i64
      }) -> (tensor<3xf32> {
        vernon.interface = "output", vernon.location = 0 : i64
      }) attributes {vernon.entry, vernon.stage = "fragment"} {
    return %color : tensor<3xf32>
  }
}
""")

CPU_TUPLE_MODULE = _versioned(r"""
module attributes {
  vernon.frontend = "python",
  $VERNON_VERSION_ATTRIBUTES
} {
  "vernon.struct"() {
    fields = ["value:f32", "weight:f64"],
    sym_name = "ReflectedRecord"
  } : () -> ()
  func.func @tuple_first(
      %value: f32 {
        vernon.interface = "input",
        vernon.location = 0 : i64
      }) -> (f32 {
        vernon.interface = "output",
        vernon.location = 0 : i64
      }) attributes {
        vernon.entry,
        vernon.stage = "fragment"
      } {
    %constant = arith.constant 2 : i32
    %tuple = "vernon.tuple_create"(%value, %constant)
        : (f32, i32) -> tuple<f32, i32>
    %first = "vernon.tuple_get"(%tuple) {index = 0 : i64}
        : (tuple<f32, i32>) -> f32
    return %first : f32
  }
}
""")

CPU_TUPLE_ENTRY_MODULE = _versioned(r"""
module attributes {
  vernon.frontend = "python",
  $VERNON_VERSION_ATTRIBUTES
} {
  func.func @tuple_passthrough(
      %value: tuple<f32, i32> {
        vernon.abi_leaf_dtypes = ["f32", "i32"],
        vernon.interface = "input",
        vernon.location = 0 : i64
      }
    ) -> (
      tuple<f32, i32> {
        vernon.abi_leaf_dtypes = ["f32", "i32"],
        vernon.interface = "output",
        vernon.location = 0 : i64
      }
    ) attributes {
      vernon.entry,
      vernon.stage = "compute",
      vernon.workgroup_size = array<i32: 1, 1, 1>
    } {
    return %value : tuple<f32, i32>
  }
}
""")

PROGRAM_MODULE = r"""
module {
  func.func @forward(%source: f32 {vernon.source_name = "source"})
      -> (f32 {vernon.source_name = "output"})
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.source"],
        vernon_program.result_names = ["output.result"]
      } {
    %result = "vernon_program.compute"(%source) {
      callee = "Module.square",
      grid = array<i64: 1, 1, 1>,
      operand_names = ["source"],
      result_names = ["output"]
    } : (f32) -> f32
    func.return %result : f32
  }
}
"""

MIXED_GRID_PROGRAM = r"""
module {
  func.func @forward(
      %source: f32 {vernon.source_name = "source"},
      %groups_x: i32 {vernon.source_name = "groups_x", vernon.dtype = "u32"},
      %groups_z: i32 {vernon.source_name = "groups_z", vernon.dtype = "u32"})
      -> (f32 {vernon.source_name = "output"})
      attributes {
        vernon_program.graph = "forward",
        vernon_program.argument_names = ["input.source", "input.groups_x", "input.groups_z"],
        vernon_program.result_names = ["output.result"]
      } {
    %result = "vernon_program.compute"(%source) {
      callee = "Module.square",
      grid = array<i64: 1, 7, 1>,
      vernon_program.grid_control_arguments = array<i64: 1, -1, 2>,
      operand_names = ["source"],
      result_names = ["output"]
    } : (f32) -> f32
    func.return %result : f32
  }
}
"""


@expand_backend_matrix_tests
class CompiledProgramTests(unittest.TestCase):
    def test_private_mlir_verifier_does_not_run_program_preparation(self) -> None:
        module = compile_source(
            "from vernon_dsl import *\n@kernel\ndef main(value: f32) -> None:\n    pass\n",
            "unprepared_value_input.py",
        )
        compiler = native.Compiler()
        verified = compiler.verify_program_result(module)
        self.assertTrue(verified.ok, verified.diagnostics)
        self.assertEqual(verified.reflection, "")

        malformed = compiler.verify_program_result("not mlir")
        self.assertEqual(malformed.status, native.Status.PARSE_ERROR)
        self.assertTrue(malformed.diagnostics)

    def test_program_planner_returns_kernel_compile_requests(self) -> None:
        plan = native.Compiler().plan_program_result(PROGRAM_MODULE)
        self.assertTrue(plan.ok, plan.diagnostics)
        reflection = json.loads(plan.reflection)
        self.assertEqual(len(reflection["kernel_compile_requests"]), 1)
        request = reflection["kernel_compile_requests"][0]
        self.assertEqual(request["id"], "forward:0")
        self.assertEqual(request["implementation_hint"], "Module.square")
        self.assertEqual(request["kind"], "compute")
        self.assertIn("vernon_program.compute", request["region_mlir"])
        self.assertEqual(reflection["program_plan"]["graphs"][0]["nodes"][0]["stage"], "forward:0")

    def test_program_grid_axes_can_mix_static_and_runtime_controls(self) -> None:
        plan = native.Compiler().plan_program_result(MIXED_GRID_PROGRAM)
        self.assertTrue(plan.ok, plan.diagnostics)
        reflection = json.loads(plan.reflection)
        node = reflection["program_plan"]["graphs"][0]["nodes"][0]
        self.assertEqual(
            node["grid"],
            [
                {"control": {"value": 1}},
                7,
                {"control": {"value": 2}},
            ],
        )
        self.assertEqual(reflection["kernel_compile_requests"][0]["grid"], node["grid"])

    def test_target_available_reports_compiler_capabilities(self) -> None:
        self.assertTrue(native.target_available(native.Target.CPU))
        for backend in BACKEND_TEST_MATRIX:
            target = getattr(native.Target, backend.compiler_target)
            with self.subTest(target=backend.name):
                self.assertIsInstance(native.target_available(target), bool)

    def test_context_owned_python_gpu_resource_api_is_removed(self) -> None:
        self.assertFalse(hasattr(native.Runtime, "create_texture"))
        self.assertFalse(hasattr(native.Runtime, "import_opengl_sampler"))
        self.assertFalse(hasattr(native, "Texture"))
        self.assertFalse(hasattr(native, "Sampler"))

    @backend_matrix_test(BackendRequirements())
    def test_standalone_device_buffer_round_trips(self, backend: BackendRow) -> None:
        device = native.HalDevice(getattr(native.RuntimeBackend, backend.runtime_backend))
        self.assertEqual(device.backend, getattr(native.RuntimeBackend, backend.runtime_backend))
        source = struct.pack("4I", 1, 2, 3, 4)
        buffer = device.create_buffer(len(source))
        buffer.upload(source)
        self.assertEqual(buffer.download(), source)
        buffer.upload_ranges([(4, struct.pack("I", 9))])
        self.assertEqual(buffer.download_ranges([(4, 8)]), [(4, struct.pack("I", 9))])
        runtime = device.create_runtime()
        self.assertTrue(dict(runtime.capabilities)["available"])

    @backend_matrix_test(BackendRequirements(gpu=True, graphics=True))
    def test_standalone_device_image_upload_and_download(self, backend: BackendRow) -> None:
        device = native.HalDevice(getattr(native.RuntimeBackend, backend.runtime_backend))
        source = bytes(range(16))
        image = device.create_image(2, 2)
        image.upload(source)
        self.assertEqual(image.download(), source)

    @backend_matrix_test(BackendRequirements(gpu=True, graphics=True))
    def test_standalone_device_three_dimensional_image_round_trip(self, backend: BackendRow) -> None:
        device = native.HalDevice(getattr(native.RuntimeBackend, backend.runtime_backend))
        source = bytes(range(2 * 3 * 4 * 4))
        image = device.create_image(
            4,
            3,
            native.TextureFormat.RGBA8_UNORM,
            native.TextureDimension.TEXTURE_3D,
            2,
        )
        self.assertEqual((image.width, image.height, image.depth), (4, 3, 2))
        image.upload(source)
        self.assertEqual(image.download(), source)

    def test_graphics_dynamic_bounds_structured_loop_compiles(self) -> None:
        module = compile_source(
            "from vernon_dsl import *\n"
            "@fragment\n"
            "def main(start: Annotated[i32, uniform()], stop: Annotated[i32, uniform()])"
            " -> i32:\n"
            "    result = 0\n"
            "    for index in range(start, stop, 1):\n"
            "        result += i32(index)\n"
            "    return result\n",
            "graphics_loop.py",
        )
        for target, options in (
            (native.Target.VULKAN, {}),
            (native.Target.OPENGL, {"version": 330}),
            (native.Target.OPENGL_ES, {"version": 310}),
        ):
            with self.subTest(target=target):
                program = native.Compiler().compile_program_result(module, target, options)
                self.assertTrue(program.ok, program.diagnostics)

    def test_spirv_struct_carried_structured_loop_compiles(self) -> None:
        module = compile_source(
            "from vernon_dsl import *\n"
            "@struct\n"
            "class State:\n"
            "    value: f32\n"
            "    active: bool\n"
            "@fragment\n"
            "def main() -> f32:\n"
            "    state = State(0.0, True)\n"
            "    for index in range(4):\n"
            "        state = State(state.value + f32(index), not state.active)\n"
            "    return state.value\n",
            "graphics_struct_loop.py",
        )
        program = native.Compiler().compile_program_result(module, native.Target.VULKAN)
        self.assertTrue(program.ok, program.diagnostics)

    def test_showcase_math_compiles_for_graphics_backends(self) -> None:
        module = compile_source(
            "from vernon_dsl import *\n"
            "@fragment\n"
            "def main(y: f32, x: f32) -> f32:\n"
            "    return floor(y) + acos(clamp(x, -1.0, 1.0)) + atan2(y, x)\n",
            "showcase_math_backends.py",
        )
        for backend in BACKEND_TEST_MATRIX:
            target = getattr(native.Target, backend.compiler_target)
            with self.subTest(target=backend.name):
                require_available(probe_compiler(backend, BackendRequirements(graphics=True)))
                program = native.Compiler().compile_program_result(module, target)
                self.assertTrue(program.ok, program.diagnostics)

    def test_spirv_dynamic_step_reports_contract_capability(self) -> None:
        module = compile_source(
            "from vernon_dsl import *\n"
            "@fragment\n"
            "def main(start: Annotated[i32, uniform()], stop: Annotated[i32, uniform()],"
            " step: Annotated[i32, uniform()]) -> i32:\n"
            "    result = 0\n"
            "    for index in range(start, stop, step):\n"
            "        result += i32(index)\n"
            "    return result\n",
            "graphics_dynamic_step.py",
        )
        program = native.Compiler().compile_program_result(module, native.Target.VULKAN)
        self.assertFalse(program.ok)
        self.assertIn(
            "SPIR-V targets do not support dynamic range steps",
            program.diagnostics,
        )

    def test_named_artifacts_and_reflection(self) -> None:
        compiler = native.Compiler()
        program = compiler.compile_program_result(MULTI_ENTRY_MODULE, native.Target.OPENGL, {"version": 330})
        self.assertTrue(program.ok, program.diagnostics)
        self.assertEqual(program.target, native.Target.OPENGL)
        self.assertEqual(json.loads(program.reflection)["target"]["options"]["version"], 330)
        self.assertEqual(len(program.artifacts), 2)
        self.assertEqual(len({name for name, _ in program.artifacts}), 2)
        self.assertTrue(all(name.endswith(".glsl") for name, _ in program.artifacts))

    def test_opengl_uniform_interface_is_portable_across_glsl_versions(self) -> None:
        # `first` and `second` have identical block types, `grid` is a rank-2 non-matrix array, and `local` is a
        # rank-3 function-local value; every one must lower without arrays of arrays.
        module = compile_source(
            "from vernon_dsl import *\n"
            "@fragment\n"
            "def main(\n"
            "    first: Annotated[Tensor[f32, (3, 2, 4)], uniform()],\n"
            "    second: Annotated[Tensor[f32, (3, 2, 4)], uniform()],\n"
            "    grid: Annotated[Tensor[f32, (5, 6)], uniform()],\n"
            "    scale: Annotated[f32, uniform()],\n"
            ") -> Vector[f32, 4]:\n"
            "    local = first * scale\n"
            "    return Vector([local[2, 1, 3], second[1, 0, 2], grid[4, 5], 1.0])\n",
            "portable_uniform_interface.py",
        )
        block = re.compile(
            r"layout\((?:binding = (\d+), )?std140\) uniform (\w+)\s*\{\s*(?:highp )?float \w+\[(\d+)\];\s*\}"
        )
        plain_uniform = re.compile(r"^uniform (?:highp )?(\w+) (\w+)(\[\d+\])?;", re.MULTILINE)
        for target, version, declares_binding in (
            (native.Target.OPENGL, 330, False),
            (native.Target.OPENGL, 410, False),
            (native.Target.OPENGL, 460, True),
            (native.Target.OPENGL_ES, 300, False),
            (native.Target.OPENGL_ES, 310, True),
        ):
            with self.subTest(target=target, version=version):
                program = native.Compiler().compile_program_result(module, target, {"version": version})
                self.assertTrue(program.ok, program.diagnostics)
                source = "".join(bytes(artifact).decode() for _, artifact in program.artifacts)
                self.assertNotIn("#extension", source)
                self.assertNotIn("][", source)
                self.assertEqual(
                    block.findall(source),
                    [
                        ("0" if declares_binding else "", "vernon_uniform_binding_0", "24"),
                        ("1" if declares_binding else "", "vernon_uniform_binding_1", "24"),
                        ("2" if declares_binding else "", "vernon_uniform_binding_2", "30"),
                    ],
                )
                self.assertEqual(plain_uniform.findall(source), [("float", "scale", "")])

    def test_vertex_position_is_invariant(self) -> None:
        compiler = native.Compiler()
        glsl = compiler.compile_program_result(MULTI_ENTRY_MODULE, native.Target.OPENGL, {"version": 330})
        self.assertTrue(glsl.ok, glsl.diagnostics)
        sources = [bytes(artifact).decode() for _, artifact in glsl.artifacts]
        self.assertEqual(sum("invariant gl_Position;" in source for source in sources), 1)

        spirv = compiler.compile_program_result(MULTI_ENTRY_MODULE, native.Target.VULKAN)
        self.assertTrue(spirv.ok, spirv.diagnostics)
        op_decorate, builtin, invariant, position = 71, 11, 18, 0
        decorated_positions = 0
        for name, artifact in spirv.artifacts:
            words = struct.unpack(f"<{len(artifact) // 4}I", bytes(artifact))
            decorations: dict[int, set[tuple[int, ...]]] = {}
            offset = 5
            while offset < len(words):
                count, opcode = words[offset] >> 16, words[offset] & 0xFFFF
                if opcode == op_decorate:
                    decorations.setdefault(words[offset + 1], set()).add(tuple(words[offset + 2 : offset + count]))
                offset += count
            positions = [target for target, values in decorations.items() if (builtin, position) in values]
            with self.subTest(artifact=name):
                self.assertTrue(all((invariant,) in decorations[target] for target in positions))
            decorated_positions += len(positions)
        self.assertEqual(decorated_positions, 1)

    def test_cpu_entry_reflection_and_result_lifetime(self) -> None:

        def compile_locally() -> object:
            compiler = native.Compiler()
            result = compiler.compile_program_result(CPU_MODULE, native.Target.CPU)
            self.assertTrue(result.ok, result.diagnostics)
            return result

        program = compile_locally()
        gc.collect()
        self.assertTrue(program.has_cpu_entry("increment"))
        self.assertFalse(program.has_cpu_entry("missing"))
        reflection = json.loads(program.reflection)
        self.assertEqual(reflection["target"]["kind"], "cpu")
        self.assertTrue(reflection["target"]["options"]["triple"])
        self.assertEqual(
            reflection["entries"][0]["effects"],
            [
                {"kind": "read", "owner": "values", "region": "unknown", "indices": []},
                {"kind": "write", "owner": "values", "region": "unknown", "indices": []},
            ],
        )
        self.assertEqual(
            reflection["entries"][0]["tensor_view_write_footprints"],
            [{"version": 1, "owner": "values", "kind": "whole_view", "indices": []}],
        )
        del program
        gc.collect()

    def test_cpu_batch_compilation_preserves_order_and_options(self) -> None:
        for jobs in (0, 1, 2):
            with self.subTest(jobs=jobs):
                programs = native._compile_program_results(
                    [(CPU_MODULE, ""), (CPU_MODULE, "")], native.Target.CPU, {"processor": "generic"}, jobs
                )
                self.assertEqual(len(programs), 2)
                for program in programs:
                    self.assertTrue(program.ok, program.diagnostics)
                    self.assertTrue(program.has_cpu_entry("increment"))
                    self.assertEqual(json.loads(program.reflection)["target"]["options"]["processor"], "generic")
                    self.assertGreater(program.seconds, 0.0)
        with self.assertRaisesRegex(ValueError, "unknown option 'version'"):
            native._compile_program_results([(CPU_MODULE, "")], native.Target.CPU, {"version": "450"})
        self.assertEqual(native._compile_program_results([], native.Target.CPU), [])

    def test_batch_compilation_matches_one_compile_per_module(self) -> None:
        modules = [MULTI_ENTRY_MODULE, CPU_TUPLE_MODULE, MULTI_ENTRY_MODULE]
        batch = native._compile_program_results([(module, "") for module in modules], native.Target.VULKAN, {}, 3)
        for module, program in zip(modules, batch, strict=True):
            single = native.Compiler().compile_program_result(module, native.Target.VULKAN)
            self.assertTrue(program.ok, program.diagnostics)
            self.assertEqual(program.reflection, single.reflection)
            self.assertEqual(program.artifacts, single.artifacts)
        failed = native._compile_program_results([("module {", "")], native.Target.VULKAN)
        self.assertFalse(failed[0].ok)

    def test_cpu_dynamic_tensor_view_reflection(self) -> None:
        program = native.Compiler().compile_program_result(DYNAMIC_CPU_MODULE, native.Target.CPU)
        self.assertTrue(program.ok, program.diagnostics)
        entry = json.loads(program.reflection)["entries"][0]
        argument = entry["arguments"][0]
        self.assertEqual(argument["source_shape"], [-1])
        self.assertNotIn("tensor_view_descriptor", argument)
        self.assertEqual(
            entry["metadata_carrier"]["fields"],
            [
                {"ordinal": 0, "argument": 0, "kind": "offset", "units": "logical_elements"},
                {"ordinal": 1, "argument": 0, "kind": "extent", "dimension": 0, "units": "logical_elements"},
                {"ordinal": 2, "argument": 0, "kind": "stride", "dimension": 0, "units": "logical_elements"},
            ],
        )
        self.assertEqual(argument["physical_layouts"]["host_value"]["resource_kind"], "host_pointer")
        self.assertEqual(entry["metadata_carrier"]["profile"], "host_metadata")
        self.assertEqual(entry["metadata_carrier"]["carrier"], "cpu_call_frame")

    def test_cpu_tuple_create_and_constant_extract_lowering(self) -> None:
        program = native.Compiler().compile_program_result(CPU_TUPLE_MODULE, native.Target.CPU)
        self.assertTrue(program.ok, program.diagnostics)
        self.assertTrue(program.has_cpu_entry("tuple_first"))
        reflection = json.loads(program.reflection)
        self.assertEqual(reflection["compiler_contract_version"], COMPILER_CONTRACT_VERSION)
        self.assertEqual(reflection["program_version"], PROGRAM_VERSION)
        self.assertEqual(
            reflection["struct_layouts"],
            [
                {
                    "alignment": 8,
                    "field_offsets": [0, 8],
                    "fields": ["value:f32", "weight:f64"],
                    "name": "ReflectedRecord",
                    "size": 16,
                }
            ],
        )
        vulkan = native.Compiler().compile_program_result(CPU_TUPLE_MODULE, native.Target.VULKAN)
        self.assertTrue(vulkan.ok, vulkan.diagnostics)
        self.assertEqual(json.loads(vulkan.reflection)["struct_layouts"], reflection["struct_layouts"])
        opengl = native.Compiler().compile_program_result(
            CPU_TUPLE_MODULE,
            native.Target.OPENGL,
            {"version": 450},
        )
        self.assertTrue(opengl.ok, opengl.diagnostics)
        self.assertEqual(json.loads(opengl.reflection)["struct_layouts"], reflection["struct_layouts"])

    def test_cpu_tuple_entry_uses_portable_value_abi(self) -> None:
        program = native.Compiler().compile_program_result(CPU_TUPLE_ENTRY_MODULE, native.Target.CPU)
        self.assertTrue(program.ok, program.diagnostics)
        entry = json.loads(program.reflection)["entries"][0]
        self.assertEqual(entry["physical_layouts"]["host_value"]["packed_arguments_size"], 8)
        self.assertEqual(entry["physical_layouts"]["host_value"]["packed_results_size"], 8)
        self.assertEqual(
            [leaf["byte_offset"] for leaf in entry["arguments"][0]["value_layout"]["leaves"]],
            [0, 4],
        )
        self.assertEqual(
            [leaf["byte_offset"] for leaf in entry["results"][0]["value_layout"]["leaves"]],
            [0, 4],
        )

    def test_retired_duplicate_value_abi_metadata_is_rejected(self) -> None:
        source = CPU_TUPLE_ENTRY_MODULE.replace(
            'vernon.abi_leaf_dtypes = ["f32", "i32"],',
            'vernon.abi_size = 8 : i64, vernon.abi_leaf_dtypes = ["f32", "i32"],',
            1,
        )
        program = native.Compiler().compile_program_result(source, native.Target.CPU)
        self.assertFalse(program.ok)
        self.assertIn("retired duplicated Value ABI metadata", program.diagnostics)

    def test_tuple_and_struct_aggregates_lower_on_every_backend(self) -> None:
        from vernon_dsl import compile_source

        module = compile_source(
            "from vernon_dsl import *\n"
            "@struct\n"
            "class Pair:\n"
            "    first: f32\n"
            "    second: i32\n"
            "@kernel\n"
            "def aggregate_kernel() -> None:\n"
            "    pairs = Tensor([Tuple(1.0, 2), Tuple(3.0, 4)])\n"
            "    pair = pairs[1]\n"
            "    value = Pair(pair[0], pair[1])\n"
            "    copy = Pair(value.first, value.second)\n",
            "aggregate_backends.py",
        )
        layouts: list[object] = []
        for backend in BACKEND_TEST_MATRIX:
            target = getattr(native.Target, backend.compiler_target)
            with self.subTest(target=backend.name):
                require_available(probe_compiler(backend, BackendRequirements(compute=True)))
                program = native.Compiler().compile_program_result(module, target)
                self.assertTrue(program.ok, program.diagnostics)
                layouts.append(json.loads(program.reflection)["struct_layouts"])
        self.assertTrue(all(layout == layouts[0] for layout in layouts[1:]))

    def test_diagnostics_and_target_options(self) -> None:
        compiler = native.Compiler()
        with self.assertRaisesRegex(ValueError, "unknown option 'version'"):
            compiler.compile_program_result(CPU_MODULE, native.Target.CPU, {"version": 450})

        program = compiler.compile_program_result(CPU_MODULE, native.Target.CPU, {"processor": "generic"})
        self.assertTrue(program.ok, program.diagnostics)
        self.assertEqual(json.loads(program.reflection)["target"]["options"]["processor"], "generic")
        positional = compiler.compile_program_result(CPU_MODULE, native.Target.CPU, {"processor": "generic"})
        self.assertTrue(positional.ok, positional.diagnostics)
        self.assertEqual(json.loads(positional.reflection)["target"]["options"]["processor"], "generic")
        default_program = compiler.compile_program_result(CPU_MODULE, native.Target.CPU)
        self.assertTrue(default_program.ok, default_program.diagnostics)
        self.assertEqual(json.loads(default_program.reflection)["target"]["kind"], "cpu")


if __name__ == "__main__":
    unittest.main()
