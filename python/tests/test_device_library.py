from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Annotated

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, BackendRow, backend_matrix_test, expand_backend_matrix_tests
from vernon_dsl import lib
from vernon_dsl.lib import polar3, project_psd3, svd3, symmetric_eigen3

COMPUTE = BackendRequirements(compute=True, storage_buffers=True)
# One element, a block's worth, two blocks plus a tail, and enough that the block sums need a scan of their own.
SIZES = (1, lib.BLOCK, 2 * lib.BLOCK + 37, lib.BLOCK * lib.BLOCK + 5)


def _storage(array: np.ndarray) -> vd.TensorStorage:
    return vd.storage.from_numpy(np.ascontiguousarray(array))


class DeviceLibraryTest(unittest.TestCase):
    @backend_matrix_test(COMPUTE)
    def test_an_exclusive_scan_matches_numpy_at_every_size(self, backend: BackendRow) -> None:
        rng = np.random.default_rng(1)
        for size in SIZES:
            with self.subTest(size=size):
                values = rng.integers(0, 1000, size, dtype=np.uint32)
                output = vd.storage.zeros(dtype=vd.u32, shape=(size,))
                total = lib.ExclusiveScan(size)(_storage(values), output)
                expected = np.concatenate(([0], np.cumsum(values, dtype=np.uint32)[:-1]))
                np.testing.assert_array_equal(output.to_numpy(), expected)
                self.assertEqual(int(total.to_numpy()[0]), int(values.sum(dtype=np.uint32)))

    @backend_matrix_test(COMPUTE)
    def test_a_signed_scan_carries_negative_values(self, backend: BackendRow) -> None:
        values = np.random.default_rng(2).integers(-500, 500, 3 * lib.BLOCK + 1, dtype=np.int32)
        output = vd.storage.zeros(dtype=vd.i32, shape=values.shape)
        lib.ExclusiveScan(values.size, vd.i32)(_storage(values), output)
        np.testing.assert_array_equal(output.to_numpy(), np.cumsum(values) - values)

    @backend_matrix_test(COMPUTE)
    def test_compact_lists_the_flagged_indices_in_order(self, backend: BackendRow) -> None:
        size = 5 * lib.BLOCK + 11
        flags = (np.random.default_rng(3).random(size) < 0.3).astype(np.uint32)
        output = vd.storage.zeros(dtype=vd.u32, shape=(size,))
        count = int(lib.Compact(size)(_storage(flags), output).to_numpy()[0])
        expected = np.flatnonzero(flags)
        self.assertEqual(count, expected.size)
        np.testing.assert_array_equal(output.to_numpy()[:count], expected)

    @backend_matrix_test(COMPUTE)
    def test_a_radix_sort_is_stable_and_pads_past_the_count(self, backend: BackendRow) -> None:
        rng = np.random.default_rng(4)
        capacity = 3 * lib.BLOCK + 100
        count = capacity - 57
        keys = rng.integers(0, 1 << 32, capacity, dtype=np.uint32)
        keys[: count // 2] = rng.integers(0, 40, count // 2, dtype=np.uint32)
        values = np.arange(capacity, dtype=np.uint32)
        sorted_keys = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
        sorted_values = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
        lib.RadixSort(capacity)(_storage(keys), _storage(values), sorted_keys, sorted_values, np.uint32(count))
        order = np.argsort(keys[:count], kind="stable")
        np.testing.assert_array_equal(sorted_keys.to_numpy()[:count], keys[:count][order])
        np.testing.assert_array_equal(sorted_values.to_numpy()[:count], order)
        np.testing.assert_array_equal(sorted_keys.to_numpy()[count:], np.full(capacity - count, 0xFFFFFFFF))
        np.testing.assert_array_equal(sorted_values.to_numpy()[count:], np.arange(count, capacity))

    @backend_matrix_test(COMPUTE)
    def test_a_sort_that_fits_one_workgroup_is_stable_and_pads_past_the_count(self, backend: BackendRow) -> None:
        rng = np.random.default_rng(15)
        for capacity, count in ((lib.BLOCK, lib.BLOCK - 70), (300, 300), (77, 0)):
            with self.subTest(capacity=capacity, count=count):
                keys = rng.integers(0, 1 << 32, capacity, dtype=np.uint32)
                keys[: count // 2] = rng.integers(0, 9, count // 2, dtype=np.uint32)
                sorted_keys = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
                sorted_values = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
                lib.RadixSort(capacity)(
                    _storage(keys),
                    _storage(np.arange(capacity, dtype=np.uint32) + 5),
                    sorted_keys,
                    sorted_values,
                    np.uint32(count),
                )
                order = np.argsort(keys[:count], kind="stable")
                np.testing.assert_array_equal(sorted_keys.to_numpy()[:count], keys[:count][order])
                np.testing.assert_array_equal(sorted_values.to_numpy()[:count], order + 5)
                np.testing.assert_array_equal(sorted_keys.to_numpy()[count:], np.full(capacity - count, 0xFFFFFFFF))
                np.testing.assert_array_equal(sorted_values.to_numpy()[count:], np.arange(count, capacity))

    @backend_matrix_test(COMPUTE)
    def test_a_serial_sort_matches_the_parallel_one(self, backend: BackendRow) -> None:
        rng = np.random.default_rng(16)
        capacity = 2 * lib.BLOCK + 37
        # One, two, three and four passes of eight bits, so the last lands in the output from either side.
        for key_bits in (8, 12, 20, 32):
            for count in (capacity - 60, 0):
                with self.subTest(key_bits=key_bits, count=count):
                    keys = rng.integers(0, 1 << key_bits, capacity, dtype=np.uint64).astype(np.uint32)
                    keys[: count // 3] = rng.integers(0, 5, count // 3, dtype=np.uint32)
                    values = np.arange(capacity, dtype=np.uint32) + 3
                    found = []
                    for serial in (False, True):
                        sorted_keys = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
                        sorted_values = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
                        sort = lib.RadixSort(capacity, key_bits, serial=serial)
                        sort(_storage(keys), _storage(values), sorted_keys, sorted_values, np.uint32(count))
                        found.append((sorted_keys.to_numpy(), sorted_values.to_numpy()))
                    self.assertEqual(lib.RadixSort(capacity, key_bits, serial=True).passes, -(-key_bits // 8))
                    for parallel, serial in zip(found[0], found[1], strict=True):
                        np.testing.assert_array_equal(serial, parallel)
        sort = lib.CountedRadixSort(capacity, key_bits=12, serial=True)
        for count in (capacity - 5, lib.BLOCK + 9, 0):
            with self.subTest(counted=count):
                keys = rng.integers(0, 1 << 12, capacity, dtype=np.uint32)
                sorted_keys = vd.storage.from_numpy(np.full(capacity, 7, dtype=np.uint32))
                sorted_values = vd.storage.from_numpy(np.full(capacity, 9, dtype=np.uint32))
                sort(
                    _storage(keys),
                    _storage(np.arange(capacity, dtype=np.uint32)),
                    sorted_keys,
                    sorted_values,
                    _storage(np.array([count], dtype=np.uint32)),
                )
                order = np.argsort(keys[:count], kind="stable")
                np.testing.assert_array_equal(sorted_keys.to_numpy()[:count], keys[:count][order])
                np.testing.assert_array_equal(sorted_values.to_numpy()[:count], order)
                np.testing.assert_array_equal(sorted_keys.to_numpy()[count:], np.full(capacity - count, 7))
                np.testing.assert_array_equal(sorted_values.to_numpy()[count:], np.full(capacity - count, 9))

    @backend_matrix_test(COMPUTE)
    def test_a_sort_leaves_storage_past_its_capacity_untouched(self, backend: BackendRow) -> None:
        capacity = lib.BLOCK + 40
        extra = 300
        keys = np.random.default_rng(13).integers(0, 1 << 32, capacity + extra, dtype=np.uint32)
        sorted_keys = vd.storage.from_numpy(np.full(capacity + extra, 7, dtype=np.uint32))
        sorted_values = vd.storage.from_numpy(np.full(capacity + extra, 9, dtype=np.uint32))
        lib.RadixSort(capacity)(
            _storage(keys),
            _storage(np.arange(capacity + extra, dtype=np.uint32)),
            sorted_keys,
            sorted_values,
            np.uint32(capacity),
        )
        order = np.argsort(keys[:capacity], kind="stable")
        np.testing.assert_array_equal(sorted_values.to_numpy()[:capacity], order)
        np.testing.assert_array_equal(sorted_keys.to_numpy()[capacity:], np.full(extra, 7))
        np.testing.assert_array_equal(sorted_values.to_numpy()[capacity:], np.full(extra, 9))

    @backend_matrix_test(COMPUTE)
    def test_a_counted_sort_sorts_its_device_count_and_nothing_past_it(self, backend: BackendRow) -> None:
        capacity = 6 * lib.BLOCK + 21
        sort = lib.CountedRadixSort(capacity, key_bits=12)
        rng = np.random.default_rng(14)
        # The longer count first, so the shorter one's sort runs over the digit counts the longer one left.
        for count in (capacity - 5, 2 * lib.BLOCK + 9, 0):
            with self.subTest(count=count):
                keys = rng.integers(0, 1 << 12, capacity, dtype=np.uint32)
                sorted_keys = vd.storage.from_numpy(np.full(capacity, 7, dtype=np.uint32))
                sorted_values = vd.storage.from_numpy(np.full(capacity, 9, dtype=np.uint32))
                sort(
                    _storage(keys),
                    _storage(np.arange(capacity, dtype=np.uint32)),
                    sorted_keys,
                    sorted_values,
                    _storage(np.array([count], dtype=np.uint32)),
                )
                order = np.argsort(keys[:count], kind="stable")
                np.testing.assert_array_equal(sorted_keys.to_numpy()[:count], keys[:count][order])
                np.testing.assert_array_equal(sorted_values.to_numpy()[:count], order)
                np.testing.assert_array_equal(sorted_keys.to_numpy()[count:], np.full(capacity - count, 7))
                np.testing.assert_array_equal(sorted_values.to_numpy()[count:], np.full(capacity - count, 9))

    @backend_matrix_test(COMPUTE)
    def test_a_short_key_sort_takes_fewer_passes(self, backend: BackendRow) -> None:
        capacity = 2 * lib.BLOCK
        keys = np.random.default_rng(5).integers(0, 1 << 10, capacity, dtype=np.uint32)
        sorted_keys = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
        sorted_values = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
        sort = lib.RadixSort(capacity, key_bits=10)
        self.assertEqual(sort.passes, 3)
        sort(
            _storage(keys),
            _storage(np.arange(capacity, dtype=np.uint32)),
            sorted_keys,
            sorted_values,
            np.uint32(capacity),
        )
        np.testing.assert_array_equal(sorted_values.to_numpy(), np.argsort(keys, kind="stable"))

    @backend_matrix_test(COMPUTE)
    def test_every_sort_orders_by_the_low_key_bits_alone(self, backend: BackendRow) -> None:
        rng = np.random.default_rng(17)
        # Neither 13 nor 6 bits fill a whole pass of the parallel or the serial sort; 300 positions fit one block.
        for key_bits in (13, 6):
            for capacity in (300, 2 * lib.BLOCK + 37):
                for serial in (False, True):
                    with self.subTest(key_bits=key_bits, capacity=capacity, serial=serial):
                        count = capacity - 11
                        keys = rng.integers(0, 1 << 32, capacity, dtype=np.uint64).astype(np.uint32)
                        sorted_keys = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
                        sorted_values = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
                        lib.RadixSort(capacity, key_bits, serial=serial)(
                            _storage(keys),
                            _storage(np.arange(capacity, dtype=np.uint32)),
                            sorted_keys,
                            sorted_values,
                            np.uint32(count),
                        )
                        order = np.argsort(keys[:count] & ((1 << key_bits) - 1), kind="stable")
                        np.testing.assert_array_equal(sorted_values.to_numpy()[:count], order)
                        np.testing.assert_array_equal(sorted_keys.to_numpy()[:count], keys[:count][order])
                        np.testing.assert_array_equal(sorted_values.to_numpy()[count:], np.arange(count, capacity))

    @backend_matrix_test(COMPUTE)
    def test_a_counted_sort_takes_a_device_count_past_its_capacity_as_the_capacity(self, backend: BackendRow) -> None:
        capacity = 2 * lib.BLOCK + 21
        extra = lib.BLOCK
        keys = np.random.default_rng(18).integers(0, 1 << 12, capacity + extra, dtype=np.uint32)
        order = np.argsort(keys[:capacity], kind="stable")
        for serial in (False, True):
            with self.subTest(serial=serial):
                sorted_keys = vd.storage.from_numpy(np.full(capacity + extra, 7, dtype=np.uint32))
                sorted_values = vd.storage.from_numpy(np.full(capacity + extra, 9, dtype=np.uint32))
                lib.CountedRadixSort(capacity, key_bits=12, serial=serial)(
                    _storage(keys),
                    _storage(np.arange(capacity + extra, dtype=np.uint32)),
                    sorted_keys,
                    sorted_values,
                    _storage(np.array([capacity + extra], dtype=np.uint32)),
                )
                np.testing.assert_array_equal(sorted_values.to_numpy()[:capacity], order)
                np.testing.assert_array_equal(sorted_keys.to_numpy()[:capacity], keys[:capacity][order])
                np.testing.assert_array_equal(sorted_keys.to_numpy()[capacity:], np.full(extra, 7))
                np.testing.assert_array_equal(sorted_values.to_numpy()[capacity:], np.full(extra, 9))

    @backend_matrix_test(COMPUTE)
    def test_a_one_pass_sort_leaves_its_spare_buffers_unused(self, backend: BackendRow) -> None:
        capacity = lib.BLOCK + 3
        keys = np.random.default_rng(12).integers(0, 1 << 4, capacity, dtype=np.uint32)
        sorted_keys = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
        sorted_values = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
        sort = lib.RadixSort(capacity, key_bits=4)
        self.assertEqual(sort.passes, 1)
        sort(
            _storage(keys),
            _storage(np.arange(capacity, dtype=np.uint32)),
            sorted_keys,
            sorted_values,
            np.uint32(capacity),
        )
        np.testing.assert_array_equal(sorted_values.to_numpy(), np.argsort(keys, kind="stable"))

    @backend_matrix_test(COMPUTE)
    def test_a_segment_sum_adds_each_run_of_equal_keys(self, backend: BackendRow) -> None:
        rng = np.random.default_rng(6)
        capacity = 1000
        count = 900
        keys = np.sort(rng.integers(0, 300, capacity, dtype=np.uint32))
        values = rng.random(capacity).astype(np.float32)
        sums = vd.storage.from_numpy(np.full(300, -1.0, dtype=np.float32))
        lib.SegmentSum(capacity, vd.f32)(_storage(keys), _storage(values), sums, np.uint32(count))
        expected = np.full(300, -1.0, dtype=np.float32)
        for key in np.unique(keys[:count]):
            expected[key] = np.cumsum(values[:count][keys[:count] == key], dtype=np.float32)[-1]
        np.testing.assert_array_equal(sums.to_numpy(), expected)

    @backend_matrix_test(COMPUTE)
    def test_distinct_counts_repeated_indices(self, backend: BackendRow) -> None:
        indices = np.random.default_rng(7).permutation(700).astype(np.uint32)
        check = lib.Distinct(700, extent=700)
        self.assertEqual(int(check(_storage(indices), np.uint32(700)).to_numpy()[0]), 0)
        indices[[10, 20, 30]] = indices[5]
        self.assertEqual(int(check(_storage(indices), np.uint32(700)).to_numpy()[0]), 3)

    @backend_matrix_test(COMPUTE)
    def test_a_cooked_sort_matches_python_mode(self, backend: BackendRow) -> None:
        from device_library_assets import RADIX_SORT_CAPACITY
        from vernon_dsl.program_assets import cook_program_asset

        if backend.name == "CPU":
            self.skipTest("a cooked CPU Program loads only when linked into the application")
        capacity = RADIX_SORT_CAPACITY
        keys = np.random.default_rng(8).integers(0, 1 << 32, capacity, dtype=np.uint32)
        values = np.arange(capacity, dtype=np.uint32)
        source = Path(__file__).with_name("device_library_assets.py")
        with tempfile.TemporaryDirectory() as directory:
            manifest = cook_program_asset(
                program_asset=f"{source}:radix_sort_asset",
                output=Path(directory) / "cooked",
                target=backend.compiler_target.lower().replace("_", ""),
            )
            sorted_keys = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
            sorted_values = vd.storage.zeros(dtype=vd.u32, shape=(capacity,))
            vd.load_program(manifest)(_storage(keys), _storage(values), sorted_keys, sorted_values, np.uint32(capacity))
        np.testing.assert_array_equal(sorted_values.to_numpy(), np.argsort(keys, kind="stable"))

    @backend_matrix_test(COMPUTE)
    def test_workgroup_counts_cover_a_count_up_to_the_capacity(self, backend: BackendRow) -> None:
        counts = lib.WorkgroupCounts(64, 1000)
        for count, expected in ((0, 0), (1, 1), (64, 1), (65, 2), (1000, 16), (5000, 16), (0xFFFFFFFF, 16)):
            with self.subTest(count=count):
                groups = counts(_storage(np.array([count], dtype=np.uint32)))
                np.testing.assert_array_equal(groups.to_numpy(), [expected, 1, 1])

    @backend_matrix_test(COMPUTE)
    def test_a_compacted_count_sizes_the_next_launch(self, backend: BackendRow) -> None:
        from device_library_assets import GATHER_CAPACITY, GatherFlagged

        flags = (np.random.default_rng(9).random(GATHER_CAPACITY) < 0.2).astype(np.uint32)
        values = np.random.default_rng(10).integers(0, 1 << 31, GATHER_CAPACITY, dtype=np.uint32)
        output = vd.storage.from_numpy(np.full(GATHER_CAPACITY, 7, dtype=np.uint32))
        GatherFlagged(GATHER_CAPACITY)(_storage(flags), _storage(values), output)
        flagged = np.flatnonzero(flags)
        expected = np.full(GATHER_CAPACITY, 7, dtype=np.uint32)
        expected[: flagged.size] = values[flagged]
        np.testing.assert_array_equal(output.to_numpy(), expected)

    @backend_matrix_test(COMPUTE)
    def test_a_cooked_program_dispatches_device_counts(self, backend: BackendRow) -> None:
        from device_library_assets import GATHER_CAPACITY
        from vernon_dsl.program_assets import cook_program_asset

        if backend.name == "CPU":
            self.skipTest("a cooked CPU Program loads only when linked into the application")
        flags = (np.arange(GATHER_CAPACITY) % 3 == 0).astype(np.uint32)
        values = np.arange(GATHER_CAPACITY, dtype=np.uint32) * 5
        output = vd.storage.zeros(dtype=vd.u32, shape=(GATHER_CAPACITY,))
        source = Path(__file__).with_name("device_library_assets.py")
        with tempfile.TemporaryDirectory() as directory:
            manifest = cook_program_asset(
                program_asset=f"{source}:gather_flagged_asset",
                output=Path(directory) / "cooked",
                target=backend.compiler_target.lower().replace("_", ""),
            )
            vd.load_program(manifest)(_storage(flags), _storage(values), output)
        flagged = np.flatnonzero(flags)
        np.testing.assert_array_equal(output.to_numpy()[: flagged.size], values[flagged])
        np.testing.assert_array_equal(output.to_numpy()[flagged.size :], 0)

    def test_a_float_scan_is_refused(self) -> None:
        with self.assertRaisesRegex(TypeError, "u32 or i32"):
            lib.ExclusiveScan(10, vd.f32)


expand_backend_matrix_tests(DeviceLibraryTest)


F64_COMPUTE = BackendRequirements(compute=True, storage_buffers=True, f64=True)
REAL = vd.specialization("REAL", vd.type)
MATRIX_LANES = 64


@vd.kernel(workgroup_size=(MATRIX_LANES, 1, 1))
def decompose_matrices(
    general: vd.TensorView[REAL, (vd.dyn, 3, 3), vd.read],
    symmetric: vd.TensorView[REAL, (vd.dyn, 3, 3), vd.read],
    values: vd.TensorView[REAL, (vd.dyn, 3), vd.write],
    vectors: vd.TensorView[REAL, (vd.dyn, 3, 3), vd.write],
    projected: vd.TensorView[REAL, (vd.dyn, 3, 3), vd.write],
    u: vd.TensorView[REAL, (vd.dyn, 3, 3), vd.write],
    sigma: vd.TensorView[REAL, (vd.dyn, 3), vd.write],
    v: vd.TensorView[REAL, (vd.dyn, 3, 3), vd.write],
    rotation: vd.TensorView[REAL, (vd.dyn, 3, 3), vd.write],
    stretch: vd.TensorView[REAL, (vd.dyn, 3, 3), vd.write],
    count: vd.u32,
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    i = gid[0]
    if i < count:
        eigenvalues, eigenvectors = symmetric_eigen3(symmetric[i])
        values[i] = eigenvalues
        vectors[i] = eigenvectors
        projected[i] = project_psd3(symmetric[i])
        left, singular, right = svd3(general[i])
        u[i] = left
        sigma[i] = singular
        v[i] = right
        r, s = polar3(general[i])
        rotation[i] = r
        stretch[i] = s


def _rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q * np.linalg.det(q)


def _test_matrices() -> np.ndarray:
    """Random, identity, zero, rank 1 and 2, repeated singular values, inverted and badly scaled 3x3 matrices."""
    rng = np.random.default_rng(31)
    cases = [rng.normal(size=(3, 3)) for _ in range(40)]
    cases += [np.eye(3), np.zeros((3, 3)), np.diag([2.0, -1.0, 3.0])]
    for _ in range(6):
        cases.append(np.outer(rng.normal(size=3), rng.normal(size=3)))
        cases.append(sum(np.outer(rng.normal(size=3), rng.normal(size=3)) for _ in range(2)))
        cases.append(_rotation(rng) @ np.diag([2.0, 2.0, 5.0]) @ _rotation(rng))
        cases.append(_rotation(rng) @ np.diag([3.0, 3.0, 3.0]) @ _rotation(rng))
        cases.append(_rotation(rng) @ np.diag([1.5, 0.7, -0.4]) @ _rotation(rng))
        cases.append(rng.normal(size=(3, 3)) @ np.diag([1.0, 1.0, -1.0]))
        cases.append(_rotation(rng) @ np.diag([1e4, 1.0, 1e-4]) @ _rotation(rng))
        cases.append(1e-6 * rng.normal(size=(3, 3)))
        cases.append(1e6 * rng.normal(size=(3, 3)))
    return np.stack(cases)


class SmallMatrixTest(unittest.TestCase):
    def _decompose(self, real, dtype) -> dict[str, np.ndarray]:
        general = _test_matrices()
        symmetric = 0.5 * (general + general.transpose(0, 2, 1))
        # A PSD block, B B^T, must come back unchanged.
        symmetric = np.concatenate([symmetric, general @ general.transpose(0, 2, 1)])
        general = np.concatenate([general, general])
        count = general.shape[0]
        outputs = {
            name: vd.storage.zeros(dtype=real, shape=(count, *shape))
            for name, shape in (
                ("values", (3,)),
                ("vectors", (3, 3)),
                ("projected", (3, 3)),
                ("u", (3, 3)),
                ("sigma", (3,)),
                ("v", (3, 3)),
                ("rotation", (3, 3)),
                ("stretch", (3, 3)),
            )
        }
        general = general.astype(dtype)
        symmetric = symmetric.astype(dtype)
        decompose_matrices(
            _storage(general),
            _storage(symmetric),
            *outputs.values(),
            np.uint32(count),
            grid=(-(-count // MATRIX_LANES), 1, 1),
            specializations={REAL: real},
        )
        result = {name: storage.to_numpy().astype(np.float64) for name, storage in outputs.items()}
        result["general"] = general.astype(np.float64)
        result["symmetric"] = symmetric.astype(np.float64)
        result["psd_inputs"] = np.arange(count) >= count // 2
        return result

    def _check(self, real, dtype, tolerance: float) -> None:
        r = self._decompose(real, dtype)
        identity = np.broadcast_to(np.eye(3), r["general"].shape)

        def scale(matrices: np.ndarray) -> np.ndarray:
            return np.maximum(np.linalg.norm(matrices, axis=(1, 2)), np.finfo(dtype).tiny)[:, None, None]

        def assert_rotations(matrices: np.ndarray) -> None:
            np.testing.assert_allclose(matrices.transpose(0, 2, 1) @ matrices, identity, atol=tolerance)
            np.testing.assert_allclose(np.linalg.det(matrices), 1.0, atol=tolerance)

        a, values, vectors = r["symmetric"], r["values"], r["vectors"]
        assert_rotations(vectors)
        self.assertTrue(np.all(np.diff(values, axis=1) >= -tolerance * scale(a)[:, :, 0]))
        np.testing.assert_allclose((a @ vectors - vectors * values[:, None, :]) / scale(a), 0.0, atol=tolerance)
        np.testing.assert_allclose(
            values / scale(a)[:, :, 0], np.linalg.eigvalsh(a) / scale(a)[:, :, 0], atol=tolerance
        )

        projected = r["projected"]
        np.testing.assert_allclose(projected, projected.transpose(0, 2, 1), atol=tolerance * scale(a).max())
        self.assertTrue(np.all(np.linalg.eigvalsh(projected) >= -tolerance * scale(a)[:, :, 0]))
        clamped = np.linalg.eigh(a)
        expected = (clamped[1] * np.maximum(clamped[0], 0.0)[:, None, :]) @ clamped[1].transpose(0, 2, 1)
        np.testing.assert_allclose((projected - expected) / scale(a), 0.0, atol=tolerance)
        # A singular PSD input may round to a slightly negative eigenvalue and move by rounding; a definite one stays.
        psd = r["psd_inputs"]
        definite = psd & (np.linalg.eigvalsh(a)[:, 0] > 1e-3 * scale(a)[:, 0, 0])
        np.testing.assert_array_equal(projected[definite], a[definite])
        np.testing.assert_allclose((projected[psd] - a[psd]) / scale(a)[psd], 0.0, atol=tolerance)

        g, u, sigma, v = r["general"], r["u"], r["sigma"], r["v"]
        assert_rotations(u)
        assert_rotations(v)
        np.testing.assert_allclose(
            (u * sigma[:, None, :]) @ v.transpose(0, 2, 1) / scale(g), g / scale(g), atol=tolerance
        )
        relative = sigma / scale(g)[:, :, 0]
        self.assertTrue(np.all(relative[:, 0] >= relative[:, 1] - tolerance))
        self.assertTrue(np.all(relative[:, 1] >= np.abs(relative[:, 2]) - tolerance))
        np.testing.assert_allclose(
            np.abs(relative), np.linalg.svd(g, compute_uv=False) / scale(g)[:, :, 0], atol=tolerance
        )
        determinants = np.linalg.det(g / scale(g))
        inverted = determinants < -tolerance
        self.assertTrue(np.any(inverted))
        self.assertTrue(np.all(sigma[inverted, 2] < 0.0))
        self.assertTrue(np.all(sigma[determinants > tolerance, 2] > 0.0))

        rotation, stretch = r["rotation"], r["stretch"]
        assert_rotations(rotation)
        np.testing.assert_allclose(stretch, stretch.transpose(0, 2, 1), atol=tolerance * scale(g).max())
        np.testing.assert_allclose(rotation @ stretch / scale(g), g / scale(g), atol=tolerance)

    @backend_matrix_test(COMPUTE)
    def test_f32_decompositions_match_numpy(self, backend: BackendRow) -> None:
        self._check(vd.f32, np.float32, 2e-5)

    @backend_matrix_test(F64_COMPUTE)
    def test_f64_decompositions_match_numpy(self, backend: BackendRow) -> None:
        self._check(vd.f64, np.float64, 1e-12)


expand_backend_matrix_tests(SmallMatrixTest)


if __name__ == "__main__":
    unittest.main()
