from pathlib import Path

import pytest

from tests.tier_guard import enforce_tier_markers

_TIER_DIR = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    tier_items = [item for item in items if item.path.resolve().is_relative_to(_TIER_DIR)]
    enforce_tier_markers(tier_items, tier="integration")
