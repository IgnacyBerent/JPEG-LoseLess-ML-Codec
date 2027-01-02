"""Deterministic shared ML predictor feature and target sample factories."""

import numpy as np

from jpg_compress.predictors.features import (
    extract_feature_plane,
    extract_target_plane,
    feature_names,
)
from tests.factories.images import CHANNEL_INDEX


def build_training_samples(image: np.ndarray, channel: str) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic shared causal features and MED-residual targets for one channel."""
    if channel not in CHANNEL_INDEX:
        raise ValueError(f"Unknown channel: {channel!r}.")
    channel_index = CHANNEL_INDEX[channel]
    features = extract_feature_plane(image, channel_index).reshape(
        -1,
        len(feature_names(channel_index)),
    )
    targets = extract_target_plane(image, channel_index).reshape(-1)
    return np.asarray(features, dtype=np.int64), np.asarray(targets, dtype=np.int64)
