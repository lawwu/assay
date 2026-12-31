from __future__ import annotations

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """With `pytest -n`, run every test that uses the example reports in one worker, so that
    they are audited once and not once per worker."""
    for item in items:
        if "shops" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.xdist_group("shops"))
