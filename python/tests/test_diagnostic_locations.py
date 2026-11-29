"""Diagnostics name the construct they reject, by file, line and column, and where source sits changes no compiled
program ([`plans/compiler_correctness.md`](../../plans/compiler_correctness.md) Phase 6)."""

from __future__ import annotations

import ast
import re
import unittest
from typing import Final

from compiler_test_support import COMPILE_TARGETS, compile_mlir_artifacts, require_compile_target
from diagnostic_outcomes import compile_diagnostics, located
from language_contract_cases import LANGUAGE_CONTRACT_REGISTRY, STATIC_LOOP_INVALID_CASES
from language_contract_runner import compile_loaded
from vernon_dsl import _native, compile_source
from vernon_dsl.frontend.locations import without_locations

# Each contract case a module compile rejects with its expected diagnostic: the line, column and construct reported.
# Type-expression cases and those rejected at dispatch or by another API are checked by their own harnesses.
DIAGNOSTIC_LOCATIONS: Final[dict[str, tuple[int, int, str | None]]] = {
    "LANG-BUILTIN-POSITION/unknown-name": (4, 17, "Annotated[u32, builtin('mystery')]"),
    "LANG-BUILTIN-VERTEX-INDEX/fragment-input": (4, 17, "Annotated[u32, builtin('vertex_index')]"),
    "LANG-BUILTIN-VERTEX-INDEX/vertex-output": (4, 15, "Annotated[u32, builtin('vertex_index')]"),
    "LANG-BUILTIN-GLOBAL-ID/wrong-type": (4, 15, "Annotated[u32, builtin('global_invocation_id')]"),
    "LANG-BUILTIN-POSITION/missing-output": (4, 15, "Vector[f32, 3]"),
    "LANG-RESOURCE-002/sampled-dimension": (4, 27, "('1d', f32)"),
    "LANG-TEXTURE-SAMPLE-EXPLICIT/cube-coordinate-rank": (6, 12, "texture_sample(image, sampler, uv)"),
    "LANG-RESOURCE-002/cube-storage": (4, 24, "('cube', rgba32_float, write)"),
    "LANG-RESOURCE-002/cube-array-storage": (4, 24, "('cube_array', rgba32_float, write)"),
    "LANG-TEXTURE-SAMPLE-EXPLICIT/cube-array-coordinate-rank": (6, 12, "texture_sample(image, sampler, direction)"),
    "LANG-TEXTURE-SAMPLE-IMPLICIT/vertex-without-lod": (5, 5, "Return"),
    "LANG-TEXTURE-SAMPLE-LOD/integer-lod": (5, 38, "1"),
    "LANG-TEXTURE-SAMPLE-BIAS/vertex": (6, 5, "Return"),
    "LANG-TEXTURE-SAMPLE-BIAS/implicit-sampler": (5, 12, "texture_sample_bias(image, uv, -0.5)"),
    "LANG-TEXTURE-SAMPLE-BIAS/integer-bias": (6, 52, "1"),
    "LANG-TEXTURE-SIZE/floating-lod": (5, 32, "1.0"),
    "LANG-TEXTURE-SAMPLE-EXPLICIT/compute-without-lod": (6, 5, "color"),
    "LANG-TEXTURE-SAMPLE-EXPLICIT/mixed-sampler-mode": (10, 5, "explicit_value"),
    "LANG-TEXTURE-SAMPLE-EXPLICIT/mixed-sampler-mode-through-helper": (13, 5, "Return"),
    "LANG-TEXTURE-FETCH/cube-fetch": (5, 25, "image"),
    "LANG-TEXTURE-FETCH/floating-coordinates": (5, 32, "uv"),
    "LANG-TEXTURE-FETCH/compute-fetch": (5, 5, "output[0]"),
    "LANG-TEXTURE-FETCH/integer-sample": (5, 27, "image"),
    "LANG-TEXTURE-STORAGE/sampled-store": (5, 19, "image"),
    "LANG-INTERFACE-001/kernel-resource-binding": (4, 10, "arg"),
    "LANG-ATOMIC-001/readonly-atomic_add": (4, 16, "values"),
    "LANG-ATOMIC-001/readonly-atomic_exchange": (4, 21, "values"),
    "LANG-ATOMIC-001/readonly-atomic_max": (4, 16, "values"),
    "LANG-ATOMIC-001/readonly-atomic_min": (4, 16, "values"),
    "LANG-ATOMIC-001/unnamed-owner": (4, 16, "values if True else values"),
    "LANG-WORKGROUP-001/physical-limit": (9, 14, "workgroup_storage(Tiny, shape=(21846,))"),
    "LANG-WORKGROUP-001/combined-physical-limit": (6, 18, "workgroup_storage(i32, shape=(8193,))"),
    "LANG-BARRIER-001/fragment-region": (4, 5, "workgroup_barrier()"),
    "LANG-WORKGROUP-001/zero-extent": (4, 44, "0"),
    "LANG-DISCARD-001/vertex-entry": (4, 5, "discard_fragment()"),
    "LANG-DISCARD-001/compute-entry": (4, 5, "discard_fragment()"),
    "LANG-DISCARD-001/arguments": (4, 5, "discard_fragment(1)"),
    "LANG-DISCARD-001/value-use": (4, 13, "discard_fragment()"),
    "LANG-DISCARD-001/shared-function": (4, 5, "discard_fragment()"),
    "LANG-DISCARD-002/helper-from-vertex": (7, 5, "drop()"),
    "LANG-DISCARD-002/helper-from-compute": (7, 5, "drop()"),
    "LANG-VIEW-001/non-tuple-shape": (3, 36, "1"),
    "LANG-STORAGE-001/device-annotation": (3, 9, "arg"),
    "LANG-VIEW-006/write-only-load": (4, 12, "value[0]"),
    "LANG-TENSOR-005/rank-zero-shape": (4, 14, "value.shape"),
    "LANG-TENSOR-001/storage-element": (3, 23, "(TensorView[f32, (dyn,), read], (2,))"),
    "LANG-TENSOR-001/texture-element": (3, 23, "(Texture['2d', f32], (2,))"),
    "LANG-TENSOR-001/sampler-element": (3, 23, "(Sampler, (2,))"),
    "LANG-STRUCT-001/storage-field": (4, 11, "TensorView[f32, (dyn,), read]"),
    "LANG-STRUCT-001/recursive-field": (4, 11, "Recursive"),
    "LANG-SCALAR-002/f64-to-f32": (4, 12, "value"),
    "LANG-SCALAR-002/f32-to-i32": (4, 12, "value"),
    "LANG-SCALAR-002/mixed-signedness": (4, 12, "left + right"),
    "LANG-SCALAR-003/bool-arithmetic": (4, 12, "left + right"),
    "LANG-HELPER-001/annotated-argument": (7, 12, "helper(value)"),
    "LANG-HELPER-001/annotated-result": (4, 12, "value"),
    "LANG-TUPLE-001/dynamic-index": (4, 17, "index"),
    "LANG-TUPLE-001/out-of-bounds-index": (4, 17, "2"),
    "LANG-ENTRY-002/unannotated-parameter": (3, 10, "arg"),
    "LANG-ENTRY-002/unannotated-result": (3, 1, "FunctionDef"),
    "LANG-ENTRY-002/void-helper-return-value": (4, 5, "Return"),
    "LANG-ENTRY-002/missing-return": (3, 1, "FunctionDef"),
    "LANG-ENTRY-002/empty-value-return": (4, 5, "Return"),
    "LANG-CONTROL-001/scalar-destructuring": (4, 5, "(left, right)"),
    "LANG-SEM-001/value-store": (4, 5, "value[0]"),
    "LANG-SCALAR-002/annotated-assignment": (4, 19, "value"),
    "LANG-SCALAR-003/augmented-assignment": (4, 5, "value"),
    "LANG-CONTROL-001/python-list": (4, 14, "[value]"),
    "LANG-TENSOR-005/floating-index": (4, 18, "index"),
    "LANG-SCALAR-003/bool-tensor-condition": (4, 8, "left < right"),
    "LANG-SCALAR-003/chained-tensor-comparison": (4, 19, "left < right < left"),
    "LANG-MATH-001/any-non-bool": (4, 19, "any(value)"),
    "LANG-MATH-001/select-shape": (4, 12, "select(mask < 0.0, value, value)[0]"),
    "LANG-MATH-001/integer-fma": (4, 16, "fma(value, value, value)"),
    "LANG-ENTRY-002/helper-arity": (7, 12, "helper()"),
    "LANG-HELPER-001/helper-argument": (7, 12, "helper(value)"),
    "LANG-GENERATED-RESOLUTION/arguments": (4, 12, "resolution(value)[0]"),
    "LANG-STRUCT-001/constructor-arity": (8, 12, "Pair(value).x"),
    "LANG-TENSOR-003/empty-vector": (4, 12, "Vector([])[0]"),
    "LANG-TENSOR-003/mixed-vector": (4, 12, "Vector([value, True])[0]"),
    "LANG-MATMUL-001/arity": (4, 12, "matmul(value)"),
    "LANG-MATMUL-001/scalar-left": (4, 12, "matmul(value, value)"),
    "LANG-MATMUL-001/scalar-right": (4, 12, "matmul(value, 1)"),
    "LANG-HELPER-001/unknown-call": (4, 12, "unknown(value)"),
    "LANG-LEGACY-001/vec2-call": (4, 12, "vec2(value, value)[0]"),
    "LANG-LEGACY-001/array-constructor": (3, 17, "Array[f32, 4]"),
    "LANG-LEGACY-001/compute-decorator": (2, 2, "compute"),
    "LANG-LEGACY-001/workgroup-array": (4, 14, "workgroup_array(4)"),
    "LANG-INTEROP-001/not-a-source-type": (3, 17, "RawBuffer"),
    "LANG-SUBGROUP-001/fragment-region": (4, 13, "subgroup_add(1)"),
    "LANG-SUBGROUP-001/bool-value": (4, 30, "True"),
    "LANG-TENSOR-003/constructor-extent": (4, 31, "0"),
    "LANG-TENSOR-003/constructor-keywords": (4, 12, "tensor.zeros(dtype=f32, shape=(2,))[0]"),
    "LANG-STORAGE-001/device-allocation": (4, 13, "storage.zeros(dtype=f32, shape=(2,))"),
    "LANG-TENSOR-006/element-assignment": (4, 5, "value[0]"),
    "LANG-TENSOR-006/unknown-update": (4, 12, "value.at[0].mul(2.0)[0]"),
    "LANG-TENSOR-006/bool-add": (4, 12, "value.at[0].add(True)[0]"),
    "LANG-VIEW-008/selection-shape": (8, 22, "a[gid[0]][0]"),
    "LANG-DISPATCH-002/scatter-value": (7, 9, "scatter(output, gid[0], 1.0)"),
    "LANG-DISPATCH-002/scatter-workgroup": (8, 5, "scatter(shared, 63 - lane[0], 1.0)"),
    "LANG-CONTROL-005/source-string": (5, 14, "static(range(4))"),
    "LANG-BARRIER-002/non-scalar": (7, 35, "group"),
    "LANG-BARRIER-002/fragment-region": (4, 12, "workgroup_uniform(value)"),
    "LANG-CONTROL-005/not-a-range": (5, 14, "static(4)"),
    "LANG-CONTROL-005/runtime-bound": (5, 27, "n"),
}

_MOVABLE = """\
from vernon_dsl import *
@func
def scaled(value: f32, factor: f32) -> f32:
    return value * factor
@kernel(workgroup_size=(4, 1, 1))
def main(
    values: TensorView[f32, (dyn,), read],
    output: TensorView[f32, (dyn,), write],
    factor: f32,
    gid: Annotated[Vector[u32, 3], builtin("global_invocation_id")],
) -> None:
    index = gid[0]
    if index < 4:
        output[index] = scaled(values[index], factor) + 1.0
"""


def _folded(mlir: str, factor: float) -> str:
    return _native._specialize_kernel_constants(mlir, "main", ["factor"], [[factor]])


class DiagnosticLocationTests(unittest.TestCase):
    def test_rejected_contract_cases_name_their_construct(self) -> None:
        loaded = {case.id for case in STATIC_LOOP_INVALID_CASES}
        observed: dict[str, tuple[int, int, str | None]] = {}
        for case in LANGUAGE_CONTRACT_REGISTRY.cases:
            if case.expected_diagnostic is None:
                continue
            filename = f"{case.name}.py"
            compile_case = compile_loaded() if case.id in loaded else compile_source
            diagnostics = compile_diagnostics(case.source, filename, compile_case)
            if len(diagnostics) != 1 or not re.search(case.expected_diagnostic, diagnostics[0].message):
                continue
            (diagnostic,) = diagnostics
            with self.subTest(case=case.id):
                # A loaded case compiles from a temporary file named like the case.
                self.assertTrue(diagnostic.filename.endswith((filename, filename.replace("-", "_"))))
            observed[case.id] = (
                diagnostic.line,
                diagnostic.column,
                located(ast.parse(case.source), diagnostic.line, diagnostic.column),
            )
        self.assertEqual(observed, DIAGNOSTIC_LOCATIONS)

    def test_moving_source_changes_no_compiled_program(self) -> None:
        placed = compile_source(_MOVABLE, "placed.py")
        moved = compile_source("# moved down\n\n" + _MOVABLE, "elsewhere/moved.py")
        self.assertIn('loc("placed.py":', placed)
        self.assertIn('loc("elsewhere/moved.py":', moved)
        self.assertEqual(without_locations(moved), without_locations(placed))
        for target in COMPILE_TARGETS:
            with self.subTest(target=target):
                require_compile_target(target)
                self.assertEqual(compile_mlir_artifacts(moved, target), compile_mlir_artifacts(placed, target))

    def test_natively_printed_modules_keep_their_identity(self) -> None:
        # The native printer places location aliases before the module as well as after it.
        placed = compile_source(_MOVABLE, "placed.py")
        moved = compile_source("# moved down\n\n" + _MOVABLE, "elsewhere/moved.py")
        self.assertIn("placed.py", _folded(placed, 2.0))
        self.assertEqual(without_locations(_folded(moved, 2.0)), without_locations(_folded(placed, 2.0)))
        self.assertNotEqual(without_locations(_folded(placed, 3.0)), without_locations(_folded(placed, 2.0)))
        self.assertNotRegex(without_locations(_folded(placed, 2.0)), r"(?m) loc\(|^#loc")


if __name__ == "__main__":
    unittest.main()
