import importlib.util
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from jpg_compress.format import (
    bundle_directory,
    load_bundle,
    save_channel_artifact,
    validate_bundle,
    validate_metadata,
)
from jpg_compress.format.artifacts import CHANNEL_ORDER, channel_path, write_bundle_metadata
from tests.factories import build_model_metadata

HAS_TORCH = importlib.util.find_spec("torch") is not None
TORCH_SKIP_REASON = (
    "torch is not installed; run `uv sync --group models` to enable masked_cnn bundle integration"
)


def _write_bundle(models_root: Path, method: str, objects: dict[str, object]) -> tuple[Path, str]:
    bundle_dir = bundle_directory(models_root, method)
    for channel in CHANNEL_ORDER:
        save_channel_artifact(bundle_dir, channel, method, objects[channel])
    artifacts = {
        channel: channel_path(bundle_dir, channel, method).read_bytes() for channel in CHANNEL_ORDER
    }
    metadata = validate_metadata(
        build_model_metadata(method=method, version="v1", channel_artifacts=artifacts)
    )
    write_bundle_metadata(bundle_dir, metadata)
    return bundle_dir, metadata.bundle_hash


def _joblib_prediction(artifact: object, features: np.ndarray) -> int:
    state = cast(dict[str, object], artifact)
    weights = cast(np.ndarray, state["weights"])
    bias = cast(int, state["bias"])
    return int(weights @ features) + bias


@pytest.mark.integration
def test_joblib_tiny_bundle_save_validate_load_use_roundtrip_passes(tmp_path: Path) -> None:
    features = np.array([1, 2, 3], dtype=np.int64)
    objects: dict[str, object] = {}
    expected: dict[str, int] = {}
    for index, channel in enumerate(CHANNEL_ORDER):
        state = {
            "weights": np.array([index + 1, -(index + 2), index + 3], dtype=np.int64),
            "bias": index - 1,
        }
        objects[channel] = state
        expected[channel] = _joblib_prediction(state, features)

    bundle_dir, bundle_hash = _write_bundle(tmp_path, "linear", objects)
    validated = validate_bundle(bundle_dir)
    loaded = load_bundle(bundle_dir)

    assert validated.bundle_hash == bundle_hash
    assert loaded.bundle_hash == bundle_hash
    for channel in CHANNEL_ORDER:
        assert _joblib_prediction(loaded.channel(channel), features) == expected[channel]


@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
@pytest.mark.integration
def test_torch_tiny_bundle_save_validate_load_use_roundtrip_passes(tmp_path: Path) -> None:
    torch = cast(Any, import_module("torch"))

    features = torch.tensor([1, 2, 3], dtype=torch.int32)
    objects: dict[str, object] = {}
    expected: dict[str, int] = {}
    for index, channel in enumerate(CHANNEL_ORDER):
        weights = torch.tensor([index + 1, -(index + 2), index + 3], dtype=torch.int16)
        bias = torch.tensor(index - 1, dtype=torch.int32)
        objects[channel] = {"weights": weights, "bias": bias}
        expected[channel] = int((weights.to(torch.int32) * features).sum()) + int(bias)

    bundle_dir, bundle_hash = _write_bundle(tmp_path, "masked_cnn", objects)
    validated = validate_bundle(bundle_dir)
    loaded = load_bundle(bundle_dir)

    assert validated.bundle_hash == bundle_hash
    assert loaded.bundle_hash == bundle_hash
    for channel in CHANNEL_ORDER:
        state = cast(dict[str, Any], loaded.channel(channel))
        prediction = int((state["weights"].to(torch.int32) * features).sum()) + int(state["bias"])
        assert prediction == expected[channel]
