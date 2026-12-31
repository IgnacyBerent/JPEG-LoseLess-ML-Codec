"""Collection-time marker guards for the test tiers."""

import pytest

_TIER_MARKERS = frozenset({"static", "integration"})


def enforce_tier_markers(items: list[pytest.Item], *, tier: str) -> None:
    """Fail collection when tests violate the marker rules for ``tier``."""
    violations: list[str] = []
    for item in items:
        markers = {marker.name for marker in item.iter_markers() if marker.name in _TIER_MARKERS}
        if tier == "static":
            if "static" not in markers:
                violations.append(f"{item.nodeid}: missing @pytest.mark.static")
            extra = sorted(markers - {"static"})
            if extra:
                violations.append(f"{item.nodeid}: non-static markers {extra}")
        elif tier == "integration":
            if "integration" not in markers:
                violations.append(f"{item.nodeid}: missing @pytest.mark.integration")
            extra = sorted(markers - {"integration"})
            if extra:
                violations.append(f"{item.nodeid}: non-integration markers {extra}")
        elif tier == "unit":
            if markers:
                violations.append(
                    f"{item.nodeid}: unit tests must be unmarked, got {sorted(markers)}"
                )
        else:
            raise ValueError(f"Unknown test tier: {tier}.")

    if violations:
        raise pytest.UsageError("Test tier marker violations:\n" + "\n".join(violations))
