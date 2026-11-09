"""OpenGL objects dropped on a thread other than their context's are deleted on the context's thread, since Python's
garbage collector drops them on whichever thread allocates (specs/runtime/design.md, the OpenGL device)."""

from __future__ import annotations

import gc
import threading
import unittest
from collections.abc import Callable
from typing import Any

import numpy as np
import vernon_dsl as vd
from backend_test_matrix import BackendRequirements, backend_row, probe_backend, require_available
from vernon_dsl import _native


def _on_another_thread(function: Callable[[], object]) -> None:
    thread = threading.Thread(target=function)
    thread.start()
    thread.join()


class _ForeignThreadReleaseCases:
    arch: Any
    requirements: BackendRequirements

    def setUp(self) -> None:
        require_available(probe_backend(backend_row(self.arch), self.requirements))
        vd.init(arch=self.arch)

    def tearDown(self) -> None:
        vd.init(arch=vd.cpu)
        gc.collect()

    def test_resources_dropped_on_another_thread_leave_the_context_usable(self) -> None:
        kept = vd.storage.from_numpy(np.arange(16, dtype=np.float32))
        dropped: list[Any] = [vd.storage.from_numpy(np.full(256, index, dtype=np.float32)) for index in range(8)]
        dropped += [vd.Texture.zeros(shape=(4, 4), format=vd.rgba32_float) for _ in range(4)]
        _on_another_thread(dropped.clear)
        replacement = vd.storage.from_numpy(np.ones(16, dtype=np.float32))
        np.testing.assert_array_equal(kept.to_numpy(), np.arange(16, dtype=np.float32))
        np.testing.assert_array_equal(replacement.to_numpy(), np.ones(16, dtype=np.float32))

    def test_a_device_dropped_on_another_thread_waits_for_its_threads_next_creation(self) -> None:
        vd.storage.from_numpy(np.arange(4, dtype=np.float32)).fill(2.0)
        other = vd.RuntimeSession(arch=self.arch)
        gc.collect()
        self.assertEqual(_native.orphaned_devices_waiting(), 0)
        _on_another_thread(lambda: vd.init(arch=vd.cpu))
        gc.collect()
        self.assertEqual(_native.orphaned_devices_waiting(), 1)
        other.device.create_buffer(16)
        self.assertEqual(_native.orphaned_devices_waiting(), 0)
        with other:
            np.testing.assert_array_equal(vd.storage.from_numpy(np.ones(2, dtype=np.float32)).to_numpy(), np.ones(2))


class OpenGLForeignThreadReleaseTests(_ForeignThreadReleaseCases, unittest.TestCase):
    arch = vd.opengl
    requirements = BackendRequirements(compute=True, storage_buffers=True, minimum_api_version=(4, 3))


class OpenGLESForeignThreadReleaseTests(_ForeignThreadReleaseCases, unittest.TestCase):
    arch = vd.opengles
    requirements = BackendRequirements(compute=True, storage_buffers=True, minimum_api_version=(3, 1))


if __name__ == "__main__":
    unittest.main()
