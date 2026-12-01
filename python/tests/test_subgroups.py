from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Annotated

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, BackendRow, backend_matrix_test, expand_backend_matrix_tests
from subgroup_assets import COMPACT_GROUPS, COMPACT_LANES, compact_per_workgroup

COMPUTE = BackendRequirements(compute=True, storage_buffers=True, subgroups=True)
F64_COMPUTE = BackendRequirements(compute=True, storage_buffers=True, subgroups=True, f64=True)
LANES = 64
GROUPS = 3
INVOCATIONS = LANES * GROUPS


@vd.kernel(workgroup_size=(LANES, 1, 1))
def probe_subgroups(
    unsigned: vd.TensorView[vd.u32, (vd.dyn,), vd.read],
    signed: vd.TensorView[vd.i32, (vd.dyn,), vd.read],
    keys: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    lanes: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    sizes: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    sums: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    minima: vd.TensorView[vd.i32, (vd.dyn,), vd.write],
    maxima: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    shuffled: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    counts: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    slots: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    lane = vd.subgroup_lane()
    active = vd.subgroup_count(True)
    flag = unsigned[i] % 3 == 0
    keys[i] = vd.subgroup_shuffle(i, 0)
    lanes[i] = lane
    sizes[i] = vd.subgroup_size()
    sums[i] = vd.subgroup_add(unsigned[i])
    minima[i] = vd.subgroup_min(signed[i])
    maxima[i] = vd.subgroup_max(unsigned[i])
    shuffled[i] = vd.subgroup_shuffle(unsigned[i], (lane + 1) % active)
    counts[i] = vd.subgroup_count(flag)
    slots[i] = vd.subgroup_exclusive_count(flag)


@vd.kernel(workgroup_size=(LANES, 1, 1))
def sum_floats(
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    keys: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    sums: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    keys[i] = vd.subgroup_shuffle(i, 0)
    sums[i] = vd.subgroup_add(values[i])


@vd.kernel(workgroup_size=(LANES, 1, 1))
def sum_doubles(
    values: vd.TensorView[vd.f64, (vd.dyn,), vd.read],
    keys: vd.TensorView[vd.u32, (vd.dyn,), vd.write],
    sums: vd.TensorView[vd.f64, (vd.dyn,), vd.write],
    shuffled: vd.TensorView[vd.f64, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    keys[i] = vd.subgroup_shuffle(i, 0)
    sums[i] = vd.subgroup_add(values[i])
    shuffled[i] = vd.subgroup_shuffle(values[i], vd.subgroup_lane() ^ 1)


@vd.kernel(workgroup_size=(LANES, 1, 1))
def reduce_under_varying_branch(
    values: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    if values[i] > 4:
        values[i] = vd.subgroup_add(values[i])


@vd.kernel(workgroup_size=(48, 1, 1))
def reduce_in_partial_subgroups(
    values: vd.TensorView[vd.u32, (vd.dyn,), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    values[gid[0]] = vd.subgroup_add(values[gid[0]])


@vd.kernel(workgroup_size=(LANES, 1, 1))
def subgroup_objective(
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    loss: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    loss[gid[0]] = vd.subgroup_add(values[gid[0]] * values[gid[0]])


subgroup_objective_vjp = vd.ad.vjp(subgroup_objective, wrt=("values",), outputs=("loss",))


def _groups(keys: np.ndarray, lanes: np.ndarray) -> list[np.ndarray]:
    """The invocations of each subgroup, ordered by subgroup lane."""
    return [members[np.argsort(lanes[members])] for members in (np.flatnonzero(keys == key) for key in np.unique(keys))]


def _outputs(dtype: type, count: int = 1) -> list[vd.TensorStorage]:
    return [vd.storage.zeros(dtype=dtype, shape=(INVOCATIONS,)) for _ in range(count)]


class SubgroupTest(unittest.TestCase):
    @backend_matrix_test(COMPUTE)
    def test_subgroup_operations_match_a_model_of_each_subgroup(self, backend: BackendRow) -> None:
        rng = np.random.default_rng(11)
        unsigned = rng.integers(0, 1 << 20, INVOCATIONS, dtype=np.uint32)
        signed = rng.integers(-(1 << 20), 1 << 20, INVOCATIONS, dtype=np.int32)
        keys, lanes, sizes, sums = _outputs(vd.u32, 4)
        (minima,) = _outputs(vd.i32)
        maxima, shuffled, counts, slots = _outputs(vd.u32, 4)
        probe_subgroups(
            vd.storage.from_numpy(unsigned),
            vd.storage.from_numpy(signed),
            keys,
            lanes,
            sizes,
            sums,
            minima,
            maxima,
            shuffled,
            counts,
            slots,
            grid=(GROUPS, 1, 1),
        )
        keys, lanes, sizes = keys.to_numpy(), lanes.to_numpy(), sizes.to_numpy()
        size = int(sizes[0])
        self.assertTrue((sizes == size).all())
        self.assertIn(size, (4, 8, 16, 32, 64, 128))
        if backend.name in {"CPU", "CUDA"}:
            self.assertEqual(size, 32)
        groups = _groups(keys, lanes)
        self.assertEqual(sum(len(members) for members in groups), INVOCATIONS)
        sums, minima, maxima = sums.to_numpy(), minima.to_numpy(), maxima.to_numpy()
        shuffled, counts, slots = shuffled.to_numpy(), counts.to_numpy(), slots.to_numpy()
        for members in groups:
            with self.subTest(first=int(members[0])):
                np.testing.assert_array_equal(lanes[members], np.arange(len(members)))
                np.testing.assert_array_equal(sums[members], unsigned[members].sum(dtype=np.uint32))
                np.testing.assert_array_equal(minima[members], signed[members].min())
                np.testing.assert_array_equal(maxima[members], unsigned[members].max())
                np.testing.assert_array_equal(shuffled[members], np.roll(unsigned[members], -1))
                flags = (unsigned[members] % 3 == 0).astype(np.uint32)
                np.testing.assert_array_equal(counts[members], flags.sum())
                np.testing.assert_array_equal(slots[members], np.cumsum(flags) - flags)

    @backend_matrix_test(COMPUTE)
    def test_every_lane_receives_the_same_float_sum(self, backend: BackendRow) -> None:
        values = np.random.default_rng(12).standard_normal(INVOCATIONS).astype(np.float32)
        keys, sums = _outputs(vd.u32), _outputs(vd.f32)
        sum_floats(vd.storage.from_numpy(values), keys[0], sums[0], grid=(GROUPS, 1, 1))
        keys, sums = keys[0].to_numpy(), sums[0].to_numpy()
        for key in np.unique(keys):
            members = np.flatnonzero(keys == key)
            self.assertEqual(len(np.unique(sums[members].view(np.uint32))), 1)
            np.testing.assert_allclose(sums[members[0]], values[members].astype(np.float64).sum(), rtol=1e-5, atol=1e-5)

    @backend_matrix_test(F64_COMPUTE)
    def test_doubles_reduce_and_shuffle_whole(self, backend: BackendRow) -> None:
        values = np.random.default_rng(13).standard_normal(INVOCATIONS) * 1e10
        keys, sums, shuffled = _outputs(vd.u32), _outputs(vd.f64), _outputs(vd.f64)
        sum_doubles(vd.storage.from_numpy(values), keys[0], sums[0], shuffled[0], grid=(GROUPS, 1, 1))
        keys, sums, shuffled = keys[0].to_numpy(), sums[0].to_numpy(), shuffled[0].to_numpy()
        for key in np.unique(keys):
            members = np.flatnonzero(keys == key)
            np.testing.assert_allclose(sums[members], values[members].sum(), rtol=1e-12)
            np.testing.assert_array_equal(shuffled[members], values[members].reshape(-1, 2)[:, ::-1].reshape(-1))

    def _check_compaction(self, compact) -> None:
        count = COMPACT_LANES * COMPACT_GROUPS
        values = np.random.default_rng(14).integers(0, 1000, count, dtype=np.uint32)
        output = vd.storage.from_numpy(np.full(count, 0xFFFFFFFF, dtype=np.uint32))
        totals = vd.storage.zeros(dtype=vd.u32, shape=(COMPACT_GROUPS,))
        compact(vd.storage.from_numpy(values), output, totals)
        output, totals = output.to_numpy(), totals.to_numpy()
        for group in range(COMPACT_GROUPS):
            block = values[group * COMPACT_LANES : (group + 1) * COMPACT_LANES]
            kept = block[block % 2 == 1]
            self.assertEqual(int(totals[group]), kept.size)
            placed = output[group * COMPACT_LANES : group * COMPACT_LANES + kept.size]
            # Subgroups reserve their ranges in an unspecified order, and each keeps its own order within its range.
            np.testing.assert_array_equal(np.sort(placed), np.sort(kept))
            self.assertTrue(
                (output[group * COMPACT_LANES + kept.size : (group + 1) * COMPACT_LANES] == 0xFFFFFFFF).all()
            )

    @backend_matrix_test(COMPUTE)
    def test_an_exclusive_count_compacts_each_workgroup(self, backend: BackendRow) -> None:
        self._check_compaction(
            lambda values, output, totals: compact_per_workgroup(values, output, totals, grid=(COMPACT_GROUPS, 1, 1))
        )

    @backend_matrix_test(COMPUTE)
    def test_a_cooked_program_runs_subgroup_operations(self, backend: BackendRow) -> None:
        from vernon_dsl.program_assets import cook_program_asset

        if backend.name == "CPU":
            self.skipTest("a cooked CPU Program loads only when linked into the application")
        source = Path(__file__).with_name("subgroup_assets.py")
        with tempfile.TemporaryDirectory() as directory:
            manifest = cook_program_asset(
                program_asset=f"{source}:compact_per_workgroup_asset",
                output=Path(directory) / "cooked",
                target=backend.compiler_target.lower().replace("_", ""),
            )
            self._check_compaction(vd.load_program(manifest))

    def test_a_subgroup_operation_under_a_lane_varying_branch_is_refused(self) -> None:
        vd.init(arch=vd.cpu)
        with self.assertRaisesRegex(Exception, "subgroup operation is nested under a lane-varying condition"):
            reduce_under_varying_branch(vd.storage.zeros(dtype=vd.u32, shape=(LANES,)), grid=(1, 1, 1))

    def test_a_workgroup_of_partial_subgroups_is_refused(self) -> None:
        vd.init(arch=vd.cpu)
        with self.assertRaisesRegex(Exception, "multiple of 32 invocations"):
            reduce_in_partial_subgroups(vd.storage.zeros(dtype=vd.u32, shape=(48,)), grid=(1, 1, 1))

    def test_a_kernel_with_subgroup_operations_has_no_vjp(self) -> None:
        vd.init(arch=vd.cpu)
        values = vd.storage.zeros(dtype=vd.f32, shape=(LANES,))
        loss = vd.storage.zeros(dtype=vd.f32, shape=(LANES,))
        with self.assertRaisesRegex(Exception, "subgroup"):
            subgroup_objective_vjp(values, loss, grid=(1, 1, 1))

    def test_subgroup_operations_are_device_only(self) -> None:
        with self.assertRaisesRegex(TypeError, "device-only"):
            vd.subgroup_add(1)


expand_backend_matrix_tests(SubgroupTest)


if __name__ == "__main__":
    unittest.main()
