"""Replays the compiler C API fuzz target over the MLIR the frontend emits: every contract case it accepts and a set of
generated programs. Usage: compiler_c_api_fuzz_modules.py <VernonCompilerCApiFuzzReplay> [--write DIR]"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))

from language_contract_cases import LANGUAGE_CONTRACT_REGISTRY  # noqa: E402
from vernon_dsl import CompileError, compile_source  # noqa: E402
from vernon_dsl.testing import generator  # noqa: E402


def modules() -> dict[str, str]:
    sources = {case.id.replace("/", "_"): case.source for case in LANGUAGE_CONTRACT_REGISTRY.cases}
    sources |= {f"generated_{seed}": generator.render(generator.generate(seed)) for seed in range(40)}
    emitted: dict[str, str] = {}
    for name, source in sources.items():
        try:
            emitted[name] = compile_source(source, f"{name}.py")
        except (CompileError, SyntaxError):
            continue
    return emitted


def main() -> int:
    replay, *options = sys.argv[1:]
    with tempfile.TemporaryDirectory() as directory:
        emitted = modules()
        for name, mlir in emitted.items():
            (Path(directory) / f"{name}.mlir").write_text(mlir, encoding="utf-8")
        print(f"replaying {len(emitted)} frontend modules", flush=True)
        return subprocess.run([replay, directory, *options], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
