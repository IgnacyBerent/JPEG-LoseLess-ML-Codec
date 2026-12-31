import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.static
def test_pytest_config_registers_tiers_and_strict_options() -> None:
    config_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    ini_options = tomllib.loads(config_text)["tool"]["pytest"]["ini_options"]

    markers = {}
    for marker in ini_options["markers"]:
        name, description = marker.split(":", 1)
        markers[name.strip()] = description.strip()

    assert markers["static"]
    assert markers["integration"]
    addopts = ini_options["addopts"].split()
    assert "--strict-markers" in addopts
    assert "--strict-config" in addopts
    assert "--random" in addopts
    assert ini_options["testpaths"] == ["tests"]
