from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, BackendRow, backend_matrix_test, expand_backend_matrix_tests
from vernon_dsl import lib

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


if __name__ == "__main__":
    unittest.main()
