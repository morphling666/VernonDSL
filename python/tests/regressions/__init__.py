"""Minimized reproducers of fixed compiler bugs, each tagged with the contract IDs it violated
([`plans/compiler_correctness.md`](../../../plans/compiler_correctness.md), process rules). `test_regressions.py`
runs every module's `REGRESSIONS` on every backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Regression:
    kernel: Any
    contract_ids: frozenset[str]
    grid: tuple[int, int, int]
    arguments: tuple[Any, ...]
    # The dispatch must raise an error matching this pattern; None when it must match the reference interpreter.
    rejection: str | None = None
    # The construct the rejection's location names, as `diagnostic_outcomes.located` renders it.
    rejected_at: str | None = None

    def __post_init__(self) -> None:
        if (self.rejection is None) != (self.rejected_at is None):
            raise ValueError("a rejected regression names both its diagnostic and the construct it locates")
