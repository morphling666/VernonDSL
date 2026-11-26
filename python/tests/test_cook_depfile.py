"""`program_asset_cli --depfile` lists the Python sources a cook imported and the DSL sources it compiled."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from native_support import native_available
from vernon_dsl.frontend.cache import frontend_cache
from vernon_dsl.program_asset_cli import main

_HELPER = "import vernon_dsl as vd\n@vd.func\ndef doubled(value: vd.f32) -> vd.f32:\n    return value * 2.0\n"
_KERNELS = (
    "import vernon_dsl as vd\n"
    "from helper import doubled\n"
    "@vd.kernel(workgroup_size=(1, 1, 1))\n"
    "def run(values: vd.TensorView[vd.f32, (vd.dyn,), vd.read_write]) -> None:\n"
    "    values[0] = doubled(values[0])\n"
)
_SOURCE = (
    'import vernon_dsl as vd\nfrom kernels import run\nasset = vd.program_asset(id="tests/depfile", program=run)\n'
)


class CookDepfileTests(unittest.TestCase):
    def setUp(self) -> None:
        if not native_available():
            self.skipTest("native Vernon extension is not built")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        (self.root / "pyproject.toml").write_text('[project]\nname = "depfile"\n', encoding="utf-8")
        (self.root / "helper.py").write_text(_HELPER, encoding="utf-8")
        (self.root / "kernels.py").write_text(_KERNELS, encoding="utf-8")
        self.source = self.root / "with space.py"
        self.source.write_text(_SOURCE, encoding="utf-8")
        cache = mock.patch.dict(os.environ, {"VERNON_DSL_COMPILE_CACHE": str(self.root / "cache")})
        cache.start()
        self.addCleanup(cache.stop)
        frontend_cache.clear()
        self.addCleanup(frontend_cache.clear)

    def test_the_depfile_names_the_manifest_and_every_source_the_cook_read(self) -> None:
        depfile = self.root / "asset.d"
        output = self.root / "cooked"
        status = main([f"{self.source}:asset", "--target", "cpu", "--output", str(output), "--depfile", str(depfile)])
        self.assertEqual(status, 0)
        first, *rest = depfile.read_text(encoding="utf-8").splitlines()
        self.assertEqual(first, f"{(output / 'cooked.program.json').as_posix()}: \\")
        listed = [line.strip().removesuffix("\\").strip() for line in rest]
        self.assertIn(self.source.as_posix().replace(" ", "\\ "), listed)
        self.assertIn((self.root / "kernels.py").as_posix(), listed)
        self.assertIn((self.root / "helper.py").as_posix(), listed)


if __name__ == "__main__":
    unittest.main()
