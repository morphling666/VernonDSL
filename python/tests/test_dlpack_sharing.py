"""torch views CUDA TensorStorages through DLPack without a copy, and the lease keeps Vernon's copies coherent while it
does (specs/runtime/dlpack_sharing.md)."""

from __future__ import annotations

import gc
import unittest
from typing import Annotated
from unittest import mock

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, backend_row, probe_backend, require_available

try:
    import torch
except ImportError:
    torch = None


@vd.kernel(workgroup_size=(4, 1, 1))
def affine(
    output: vd.TensorView[vd.f32, (vd.dyn,), vd.write],
    values: vd.TensorView[vd.f32, (vd.dyn,), vd.read],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    output[x] = values[x] * 2.0 + 1.0


@vd.kernel(workgroup_size=(4, 1, 1))
def accumulate(
    total: vd.TensorView[vd.f32, (vd.dyn,), vd.read_write],
    gid: Annotated[vd.Tensor[vd.u32, (3,)], vd.builtin("global_invocation_id")],
) -> None:
    x = gid[0]
    total[x] = total[x] + 1.0


@vd.struct
class Pair:
    a: vd.f32
    b: vd.f32


_COUNT = 64


@unittest.skipIf(torch is None or not torch.cuda.is_available(), "DLPack tests need torch with CUDA")
class CudaDLPackSharingTests(unittest.TestCase):
    def setUp(self) -> None:
        require_available(probe_backend(backend_row(vd.cuda), BackendRequirements(compute=True)))
        vd.init(arch=vd.cuda)

    def tearDown(self) -> None:
        gc.collect()
        vd.init(arch=vd.cpu)
        gc.collect()

    def test_torch_reads_a_kernel_output_in_place(self) -> None:
        values = np.linspace(-1.0, 1.0, _COUNT, dtype=np.float32)
        output = vd.storage.zeros(dtype=vd.f32, shape=(_COUNT,))
        affine(output, vd.storage.from_numpy(values), grid=(_COUNT // 4, 1, 1))
        first = torch.from_dlpack(output)
        second = torch.from_dlpack(output)
        self.assertEqual(first.device.type, "cuda")
        self.assertEqual(first.data_ptr(), second.data_ptr())
        np.testing.assert_allclose(first.cpu().numpy(), values * 2.0 + 1.0, rtol=1e-6)

    def test_host_writes_before_export_reach_the_consumer(self) -> None:
        storage = vd.storage.from_numpy(np.arange(_COUNT, dtype=np.int32))
        storage[3] = -7
        view = torch.from_dlpack(storage)
        self.assertEqual(view.dtype, torch.int32)
        expected = np.arange(_COUNT, dtype=np.int32)
        expected[3] = -7
        np.testing.assert_array_equal(view.cpu().numpy(), expected)

    def test_kernels_read_consumer_writes_while_shared(self) -> None:
        source = vd.storage.zeros(dtype=vd.f32, shape=(_COUNT,))
        view = torch.from_dlpack(source)
        view.copy_(torch.arange(_COUNT, dtype=torch.float32, device="cuda"))
        output = vd.storage.zeros(dtype=vd.f32, shape=(_COUNT,))
        affine(output, source, grid=(_COUNT // 4, 1, 1))
        np.testing.assert_allclose(output.to_numpy(), np.arange(_COUNT, dtype=np.float32) * 2.0 + 1.0)

    def test_consumers_see_kernel_writes_to_a_shared_storage(self) -> None:
        total = vd.storage.zeros(dtype=vd.f32, shape=(_COUNT,))
        view = torch.from_dlpack(total)
        for _ in range(3):
            accumulate(total, grid=(_COUNT // 4, 1, 1))
            view.mul_(2.0)
        np.testing.assert_allclose(view.cpu().numpy(), np.full(_COUNT, 14.0, dtype=np.float32))

    def test_host_reads_see_consumer_writes_after_the_views_are_freed(self) -> None:
        storage = vd.storage.from_numpy(np.zeros(_COUNT, dtype=np.float32))
        view = torch.from_dlpack(storage)
        view.fill_(7.0)
        with self.assertRaisesRegex(RuntimeError, "DLPack consumers share"):
            storage.to_numpy()
        with self.assertRaisesRegex(RuntimeError, "DLPack consumers share"):
            storage.fill(1.0)
        del view
        gc.collect()
        np.testing.assert_array_equal(storage.to_numpy(), np.full(_COUNT, 7.0, dtype=np.float32))
        storage.fill(2.0)
        np.testing.assert_array_equal(torch.from_dlpack(storage).cpu().numpy(), np.full(_COUNT, 2.0))

    def test_other_sessions_cannot_use_a_shared_storage(self) -> None:
        storage = vd.storage.from_numpy(np.ones(_COUNT, dtype=np.float32))
        view = torch.from_dlpack(storage)
        vd.init(arch=vd.cpu)
        output = vd.storage.zeros(dtype=vd.f32, shape=(_COUNT,))
        with self.assertRaisesRegex(RuntimeError, "another RuntimeSession") as raised:
            affine(output, storage, grid=(_COUNT // 4, 1, 1))
        self.assertIn("shared through DLPack", str(raised.exception.__cause__))
        del view

    def test_a_failed_export_shares_nothing(self) -> None:
        storage = vd.storage.from_numpy(np.full(_COUNT, 3.0, dtype=np.float32))
        resident = type(storage)._resident_buffer

        class FailingHandle:
            def __init__(self, handle: object) -> None:
                self.handle = handle

            def dlpack(self, *arguments: object) -> object:
                raise RuntimeError("capsule creation failed")

        with (
            mock.patch.object(
                type(storage), "_resident_buffer", lambda owner, *rest: FailingHandle(resident(owner, *rest))
            ),
            self.assertRaisesRegex(RuntimeError, "capsule creation failed"),
        ):
            storage.__dlpack__()
        gc.collect()
        self.assertEqual(storage._control.shared_views, 0)
        self.assertFalse(storage._control.coherence.device_dirty)
        storage.fill(5.0)
        np.testing.assert_array_equal(storage.to_numpy(), np.full(_COUNT, 5.0, dtype=np.float32))

    def test_the_device_is_the_sessions(self) -> None:
        storage = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        self.assertEqual(storage.__dlpack_device__(), (2, vd.current_session().device.device_index))
        self.assertEqual(torch.from_dlpack(storage).device.index, vd.current_session().device.device_index)
        vd.init(arch=vd.cpu)
        with self.assertRaisesRegex(BufferError, "CUDA RuntimeSession"):
            storage.__dlpack_device__()

    def test_unsupported_exports_raise_buffer_error(self) -> None:
        pairs = vd.storage.zeros(dtype=Pair, shape=(4,))
        with self.assertRaises(BufferError):
            pairs.__dlpack__()
        storage = vd.storage.zeros(dtype=vd.f32, shape=(4,))
        with self.assertRaises(BufferError):
            storage.__dlpack__(copy=True)
        with self.assertRaises(BufferError):
            storage.__dlpack__(dl_device=(1, 0))
        vd.init(arch=vd.cpu)
        with self.assertRaises(BufferError):
            storage.__dlpack__()
        np.testing.assert_array_equal(storage.to_numpy(), np.zeros(4, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
