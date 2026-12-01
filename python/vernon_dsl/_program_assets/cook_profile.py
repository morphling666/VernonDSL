"""Wall times of one cook by phase and by stage, recorded only inside `recording()` (`program_asset_cli --profile`)."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_SLOWEST = 10


@dataclasses.dataclass
class CookProfile:
    seconds: dict[str, float] = dataclasses.field(default_factory=dict)
    calls: dict[str, int] = dataclasses.field(default_factory=dict)
    stages: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def add(self, phase: str, seconds: float) -> None:
        self.seconds[phase] = self.seconds.get(phase, 0.0) + seconds
        self.calls[phase] = self.calls.get(phase, 0) + 1

    def report(self, *, program_asset: str, target: str, total_seconds: float, output: Path) -> dict[str, Any]:
        """The profile as JSON data. Phases do not nest, so what they leave of the total is `unattributed_seconds`."""
        outcomes = ("memory", "disk", "miss")
        files = [path for path in output.rglob("*") if path.is_file()] if output.is_dir() else []
        manifests = [path for path in files if path.name.endswith(".program.json")]
        return {
            "program_asset": program_asset,
            "target": target,
            "total_seconds": total_seconds,
            "phases": {
                phase: {"seconds": self.seconds[phase], "calls": self.calls[phase]} for phase in sorted(self.seconds)
            },
            "unattributed_seconds": total_seconds - sum(self.seconds.values()),
            "stages": {
                "count": len(self.stages),
                **{
                    f"{outcome}_hits" if outcome != "miss" else "misses": sum(
                        stage["cache"] == outcome for stage in self.stages
                    )
                    for outcome in outcomes
                },
                **{
                    f"{outcome}_seconds": sum(stage["seconds"] for stage in self.stages if stage["cache"] == outcome)
                    for outcome in outcomes
                },
                "slowest": sorted(self.stages, key=lambda stage: stage["seconds"], reverse=True)[:_SLOWEST],
            },
            "output": {
                "files": len(files),
                "bytes": sum(path.stat().st_size for path in files),
                "manifest_bytes": sum(path.stat().st_size for path in manifests),
            },
        }

    def write(self, path: Path, **report: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.report(**report), indent=2) + "\n", encoding="utf-8", newline="\n")


_profile: contextvars.ContextVar[CookProfile | None] = contextvars.ContextVar("cook_profile", default=None)


@contextlib.contextmanager
def recording() -> Iterator[CookProfile]:
    profile = CookProfile()
    token = _profile.set(profile)
    try:
        yield profile
    finally:
        _profile.reset(token)


@contextlib.contextmanager
def phase(name: str) -> Iterator[None]:
    profile = _profile.get()
    if profile is None:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        profile.add(name, time.perf_counter() - start)


def record_stage(entry: str, cache: str, seconds: float) -> None:
    """One stage's cache outcome, `memory`, `disk` or `miss`, and its time: a load's, or a miss's own compile within
    its batch, so the misses' seconds can exceed the `stage_compile` phase that ran them together."""
    profile = _profile.get()
    if profile is not None:
        profile.stages.append({"entry": entry, "cache": cache, "seconds": seconds})


__all__ = ["CookProfile", "phase", "record_stage", "recording"]
