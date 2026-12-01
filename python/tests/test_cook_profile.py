"""`program_asset_cli --profile` times a cook by phase and names each stage's cache outcome."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from native_support import native_available
from vernon_dsl._program_assets import stage_cache
from vernon_dsl.program_asset_cli import main

_SOURCE = (
    "import vernon_dsl as vd\n"
    "@vd.kernel(workgroup_size=(1, 1, 1))\n"
    "def run(values: vd.TensorView[vd.f32, (vd.dyn,), vd.read_write]) -> None:\n"
    "    values[0] = 1.0\n"
    'asset = vd.program_asset(id="tests/profiled", program=run)\n'
)


class CookProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        if not native_available():
            self.skipTest("native Vernon extension is not built")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "pyproject.toml").write_text('[project]\nname = "profiled"\n', encoding="utf-8")
        self.source = self.root / "profiled.py"
        self.source.write_text(_SOURCE, encoding="utf-8")
        cache = mock.patch.dict(os.environ, {"VERNON_DSL_COMPILE_CACHE": str(self.root / "cache")})
        cache.start()
        self.addCleanup(cache.stop)
        stage_cache.clear_memory()
        self.addCleanup(stage_cache.clear_memory)

    def _cook(self, name: str) -> dict:
        profile = self.root / f"{name}.json"
        status = main(
            [f"{self.source}:asset", "--target", "cpu", "--output", str(self.root / name), "--profile", str(profile)]
        )
        self.assertEqual(status, 0)
        return json.loads(profile.read_text(encoding="utf-8"))

    def test_a_profile_times_every_phase_and_names_each_stages_cache_outcome(self) -> None:
        cold = self._cook("cold")
        self.assertEqual(cold["target"], "cpu")
        self.assertGreater(cold["total_seconds"], 0.0)
        for phase in ("import", "capture", "plan", "lower", "stage_compile", "finalize", "write_manifest"):
            self.assertIn(phase, cold["phases"])
        self.assertGreaterEqual(cold["unattributed_seconds"], 0.0)
        self.assertGreater(cold["stages"]["misses"], 0)
        self.assertEqual(cold["stages"]["count"], cold["stages"]["misses"])
        self.assertGreater(cold["output"]["manifest_bytes"], 0)

        warm = self._cook("warm")
        self.assertEqual(warm["stages"]["memory_hits"], warm["stages"]["count"])

        stage_cache.clear_memory()
        stored = self._cook("stored")
        self.assertEqual(stored["stages"]["disk_hits"], stored["stages"]["count"])


if __name__ == "__main__":
    unittest.main()
