"""Deterministic factories for linear-predictor models, samples and bundles."""

from collections.abc import Mapping
from pathlib import Path
from typing import Final

import numpy as np

from jpg_compress.contracts import ModelBundleMetadataSchema
from jpg_compress.format.artifacts import (
    DEFAULT_VERSION,
    channel_path,
    save_channel_artifact,
    validate_metadata,
    write_bundle_metadata,
)
from jpg_compress.predictors.features import (
    extract_feature_plane,
    extract_target_plane,
    feature_names,
)
from jpg_compress.predictors.linear import (
    CONTEXT_KMEANS,
    CONTEXT_QUANTIZED_GRADIENTS,
    LinearChannelModel,
)
from tests.factories.bundles import build_model_metadata
from tests.factories.helpers import DEFAULT_SEED, make_rng
from tests.factories.images import CHANNEL_INDEX, CHANNEL_ORDER

_WEIGHT_BOUND: Final = 1 << 16
_BIAS_BOUND: Final = 1 << 16


def build_linear_training_samples(
    image: np.ndarray,
    channel: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic shared features and MED-residual targets for one channel."""
    if channel not in CHANNEL_INDEX:
        raise ValueError(f"Unknown channel: {channel!r}.")
    channel_index = CHANNEL_INDEX[channel]
    features = extract_feature_plane(image, channel_index).reshape(
        -1,
        len(feature_names(channel_index)),
    )
    targets = extract_target_plane(image, channel_index).reshape(-1)
    return np.asarray(features, dtype=np.int64), np.asarray(targets, dtype=np.int64)


def build_linear_channel_model(
    channel: str,
    *,
    context_mode: str = CONTEXT_QUANTIZED_GRADIENTS,
    context_count: int = 4,
    seed: int = DEFAULT_SEED,
    weights_q16: np.ndarray | None = None,
    bias_q16: np.ndarray | None = None,
    centers: np.ndarray | None = None,
) -> LinearChannelModel:
    """Build a deterministic quantized linear channel model with optional overrides."""
    if channel not in CHANNEL_INDEX:
        raise ValueError(f"Unknown channel: {channel!r}.")
    feature_count = len(feature_names(CHANNEL_INDEX[channel]))
    rng = make_rng(seed + CHANNEL_INDEX[channel])
    if weights_q16 is None:
        weights = rng.integers(
            -_WEIGHT_BOUND,
            _WEIGHT_BOUND + 1,
            size=(context_count, feature_count),
            dtype=np.int64,
        ).astype(np.int32)
    else:
        weights = weights_q16
    if bias_q16 is None:
        bias = rng.integers(
            -_BIAS_BOUND,
            _BIAS_BOUND + 1,
            size=(context_count,),
            dtype=np.int64,
        ).astype(np.int32)
    else:
        bias = bias_q16
    if context_mode == CONTEXT_KMEANS and centers is None:
        centers = rng.integers(
            -8,
            9,
            size=(context_count, feature_count),
            dtype=np.int64,
        )
    return LinearChannelModel(
        channel=channel,
        context_mode=context_mode,
        context_count=context_count,
        weights_q16=weights,
        bias_q16=bias,
        centers=centers,
    )


def build_linear_channel_models(
    *,
    context_mode: str = CONTEXT_QUANTIZED_GRADIENTS,
    context_count: int = 4,
    seed: int = DEFAULT_SEED,
) -> dict[str, LinearChannelModel]:
    """Build deterministic G, R and B channel models with distinct parameters."""
    return {
        channel: build_linear_channel_model(
            channel,
            context_mode=context_mode,
            context_count=context_count,
            seed=seed + index * 1000,
        )
        for index, channel in enumerate(CHANNEL_ORDER)
    }


def write_linear_bundle(
    models_root: Path,
    *,
    channel_models: Mapping[str, LinearChannelModel] | None = None,
    version: str = DEFAULT_VERSION,
) -> tuple[Path, ModelBundleMetadataSchema]:
    """Serialize G/R/B models as a validated joblib bundle under ``linear/<version>``."""
    models = build_linear_channel_models() if channel_models is None else dict(channel_models)
    if set(models) != set(CHANNEL_ORDER):
        raise ValueError("channel_models must contain exactly channels G, R and B.")
    bundle_dir = models_root / "linear" / version
    for channel in CHANNEL_ORDER:
        model = models[channel]
        if model.channel != channel:
            raise ValueError(
                f"Channel {channel!r} mapping contains a model for channel {model.channel!r}."
            )
        save_channel_artifact(bundle_dir, channel, "linear", model)
    artifacts = {
        channel: channel_path(bundle_dir, channel, "linear").read_bytes()
        for channel in CHANNEL_ORDER
    }
    metadata = validate_metadata(
        build_model_metadata(method="linear", version=version, channel_artifacts=artifacts)
    )
    write_bundle_metadata(bundle_dir, metadata)
    return bundle_dir, metadata
