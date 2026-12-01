from __future__ import annotations

import os
from collections.abc import Generator
from typing import Any

import pytest
from language_contract_pytest import reject_skipped_contract_test

# Validation messages fail the tests; `1` uses a layer only where one is installed.
os.environ.setdefault("VERNON_HAL_VALIDATION", "1")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[Any]) -> Generator[None, Any, Any]:
    report = yield
    exception = call.excinfo.value if call.excinfo is not None else None
    reject_skipped_contract_test(report, item.obj, exception)
    return report
