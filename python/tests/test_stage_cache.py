from __future__ import annotations

import importlib
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated
from unittest import mock

import numpy as np
import vernon_dsl as vd
from vernon_dsl import _compile_cache
from vernon_dsl._program_assets import stage_cache


@vd.kernel(workgroup_size=(1, 1, 1))
def stage_cache_scale(
    source: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    output[gid[0]] = 3.0 * source[gid[0]] + 1.0


@vd.kernel(workgroup_size=(4, 1, 1))
def stage_cache_lane_sum(
    source: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
    lane: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("local_invocation_id")],
) -> None:
    shared = vd.workgroup_storage(vd.f32, shape=(4,))
    shared[lane[0]] = source[gid[0]]
    vd.workgroup_barrier()
    output[gid[0]] = shared[0] + shared[1] + shared[2] + shared[3]


class ScaleAndSum(vd.Module):
    def forward(self, source: vd.TensorStorage) -> tuple[vd.TensorStorage, vd.TensorStorage]:
        scaled = vd.storage.empty_like(source)
        summed = vd.storage.empty_like(source)
        stage_cache_scale(source, scaled, grid=(4, 1, 1))
        stage_cache_lane_sum(source, summed, grid=(1, 1, 1))
        return scaled, summed


SOURCE = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)


class StageCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            importlib.import_module("vernon_dsl._native")
        except (ImportError, OSError) as error:
            raise unittest.SkipTest("native Vernon compiler and runtime are unavailable") from error
        vd.init(arch=vd.cpu)

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        environment = mock.patch.dict(os.environ, {"VERNON_DSL_COMPILE_CACHE": str(self.directory)})
        environment.start()
        self.addCleanup(environment.stop)
        stage_cache.clear_memory()
        self.addCleanup(stage_cache.clear_memory)

    def run_module(self) -> None:
        scaled, summed = ScaleAndSum()(vd.storage.from_numpy(SOURCE))
        np.testing.assert_array_equal(scaled.to_numpy(), 3.0 * SOURCE + 1.0)
        np.testing.assert_array_equal(summed.to_numpy(), np.full(4, SOURCE.sum(), dtype=np.float32))

    def stored_stages(self) -> list[Path]:
        stages = self.directory / "stages"
        return [path for path in stages.rglob("*") if path.is_file() and path.name != "build.json"]

    def without_compiling(self):
        native = importlib.import_module("vernon_dsl._native")
        return mock.patch.object(
            native, "_compile_program_results", side_effect=AssertionError("compiled a stage it had before")
        )

    def compiling(self, batches: list[tuple[int, int]]):
        """Records the `(stage count, jobs)` of each native batch compile."""
        native = importlib.import_module("vernon_dsl._native")
        original = native._compile_program_results

        def recording(modules, target, options, jobs):
            batches.append((len(modules), jobs))
            return original(modules, target, options, jobs)

        return mock.patch.object(native, "_compile_program_results", recording)

    def test_modules_share_the_stages_they_have_in_common(self) -> None:
        self.run_module()
        with self.without_compiling():
            self.run_module()

    def test_a_programs_missing_stages_compile_in_one_batch_of_the_configured_jobs(self) -> None:
        batches: list[tuple[int, int]] = []
        with self.compiling(batches), mock.patch.dict(os.environ, {"VERNON_DSL_COMPILE_JOBS": "3"}):
            self.run_module()
        self.assertEqual(batches, [(2, 3)])

    def test_the_jobs_budget_defaults_to_the_native_choice_and_must_be_positive(self) -> None:
        from vernon_dsl.bundle import ProgramCompileError

        with mock.patch.dict(os.environ, {"VERNON_DSL_COMPILE_JOBS": ""}):
            self.assertEqual(stage_cache.compile_jobs(), 0)
        for value in ("0", "-2", "four"):
            with mock.patch.dict(os.environ, {"VERNON_DSL_COMPILE_JOBS": value}):
                with self.assertRaisesRegex(ProgramCompileError, "VERNON_DSL_COMPILE_JOBS"):
                    stage_cache.compile_jobs()

    def test_a_later_process_loads_the_stored_stages_and_runs_them(self) -> None:
        self.run_module()
        self.assertEqual(len(self.stored_stages()), 2)
        stage_cache.clear_memory()
        with self.without_compiling():
            self.run_module()

    def test_a_damaged_stage_is_compiled_again(self) -> None:
        self.run_module()
        for path in self.stored_stages():
            path.write_bytes(path.read_bytes()[:-1])
        stage_cache.clear_memory()
        batches: list[tuple[int, int]] = []
        with self.compiling(batches):
            self.run_module()
        self.assertEqual([count for count, _ in batches], [2])

    def test_a_stage_that_fails_to_load_is_compiled_again(self) -> None:
        self.run_module()
        stage_cache.clear_memory()
        batches: list[tuple[int, int]] = []
        original = stage_cache._load
        refusing_compiler = SimpleNamespace(load_compiled_result=lambda *_: SimpleNamespace(ok=False))

        def refusing(compiler, native_target, path):
            return original(refusing_compiler, native_target, path)

        with self.compiling(batches), mock.patch.object(stage_cache, "_load", refusing):
            self.run_module()
        self.assertEqual([count for count, _ in batches], [2])

    def test_the_key_covers_entry_target_options_layout_and_mlir(self) -> None:
        from vernon_dsl.bundle import CpuTargetOptions

        host = CpuTargetOptions()
        base = stage_cache.stage_key("main", host, "module {}", "")
        variants = (
            stage_cache.stage_key("other", host, "module {}", ""),
            stage_cache.stage_key("main", CpuTargetOptions(triple="x86_64-pc-windows-msvc"), "module {}", ""),
            stage_cache.stage_key("main", host, "module {}", '{"bindings": []}'),
            stage_cache.stage_key("main", host, "module {\n}", ""),
        )
        self.assertEqual(stage_cache.stage_key("main", CpuTargetOptions(), "module {}", ""), base)
        self.assertEqual(len({base, *variants}), 1 + len(variants))

    def test_graphics_stages_are_stored_and_loaded_with_their_binding_layouts(self) -> None:
        from test_module_graphics_controls import ManagedGraphics, _Target
        from vernon_dsl._program_assets.compile_orchestration import _compile_program_variant, _native_target
        from vernon_dsl.bundle import make_target_options
        from vernon_dsl.program import _parse_module_program

        native = importlib.import_module("vernon_dsl._native")
        parsed = _parse_module_program(
            ManagedGraphics(),
            (
                vd.storage.from_numpy(np.zeros((3, 2), dtype=np.float32)).view(access="read"),
                vd.RenderPass(_Target(), ((0, vd.preserve()),)),
                vd.draw(vertex_count=3),
                vd.dynamic_state(),
            ),
        )

        def compile_graphics() -> list[tuple[str, str]]:
            keys = []
            original = stage_cache.stage_key

            def recording(entry, target, mlir, graphics_binding_layout):
                keys.append((entry, graphics_binding_layout))
                return original(entry, target, mlir, graphics_binding_layout)

            with mock.patch.object(stage_cache, "stage_key", recording):
                _compile_program_variant(
                    parsed,
                    program_id="tests/stage-cache-graphics",
                    variant=(),
                    target=make_target_options("opengl", {"version": 410}),
                    compiler=native.Compiler(),
                    native=native,
                    native_target=_native_target(native, "opengl"),
                )
            return keys

        keys = compile_graphics()
        self.assertEqual(len(keys), 2)
        self.assertTrue(all(layout for _, layout in keys))
        self.assertEqual(len(self.stored_stages()), 2)
        stage_cache.clear_memory()
        with self.without_compiling():
            self.assertEqual(compile_graphics(), keys)

    def test_the_directory_can_be_turned_off(self) -> None:
        with mock.patch.dict(os.environ, {"VERNON_DSL_COMPILE_CACHE": "off"}):
            self.run_module()
        self.assertFalse(self.directory.joinpath("stages").exists())
        self.assertFalse(self.directory.joinpath("frontend").exists())

    def test_a_stage_for_the_native_cpu_is_keyed_by_the_host_cpu(self) -> None:
        from vernon_dsl import _native
        from vernon_dsl.bundle import CpuTargetOptions

        native = CpuTargetOptions(processor="native")
        named = CpuTargetOptions(triple="x86_64-pc-windows-msvc", processor="znver4")

        def keys() -> tuple[str, str]:
            return tuple(stage_cache.stage_key("main", target, "module {}", "") for target in (native, named))

        here = keys()
        with mock.patch.object(_native, "_native_cpu", return_value="other +avx2"):
            elsewhere = keys()
        self.assertNotEqual(here[0], elsewhere[0])
        self.assertEqual(here[1], elsewhere[1])

    def test_a_rebuild_removes_the_stages_of_the_earlier_build(self) -> None:
        self.run_module()
        identity = _compile_cache.native_build()
        self.assertTrue((self.directory / "stages" / identity).exists())
        _compile_cache.build_directory("stages", "rebuilt")
        self.assertFalse((self.directory / "stages" / identity).exists())
        self.assertTrue((self.directory / "stages" / "rebuilt" / "build.json").exists())


if __name__ == "__main__":
    unittest.main()
