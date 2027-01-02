"""Deterministic factories for GBDT trees, channel models and joblib bundles."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from jpg_compress.contracts import ModelBundleMetadataSchema
from jpg_compress.format.artifacts import (
    DEFAULT_VERSION,
    channel_path,
    save_channel_artifact,
    validate_metadata,
    write_bundle_metadata,
)
from jpg_compress.predictors.features import feature_names
from jpg_compress.predictors.gbdt import GBDTChannelModel, GBDTTree
from tests.factories.bundles import build_model_metadata
from tests.factories.images import CHANNEL_INDEX, CHANNEL_ORDER

_DEFAULT_THRESHOLD_Q16 = 128 << 16


def build_gbdt_tree(
    *,
    feature_index: Sequence[int] | np.ndarray = (0,),
    threshold_q16: Sequence[int] | np.ndarray = (0,),
    left_child: Sequence[int] | np.ndarray = (0,),
    right_child: Sequence[int] | np.ndarray = (0,),
    leaf_value_q8: Sequence[int] | np.ndarray = (0,),
    is_leaf: Sequence[bool] | np.ndarray = (True,),
) -> GBDTTree:
    """Build a GBDT tree from explicit node-table values using canonical dtypes."""
    return GBDTTree(
        feature_index=np.asarray(feature_index, dtype=np.int32),
        threshold_q16=np.asarray(threshold_q16, dtype=np.int64),
        left_child=np.asarray(left_child, dtype=np.int32),
        right_child=np.asarray(right_child, dtype=np.int32),
        leaf_value_q8=np.asarray(leaf_value_q8, dtype=np.int32),
        is_leaf=np.asarray(is_leaf, dtype=np.bool_),
    )


def build_gbdt_leaf_tree(value_q8: int) -> GBDTTree:
    """Build a single-node GBDT tree whose root is a leaf."""
    return build_gbdt_tree(leaf_value_q8=(value_q8,), is_leaf=(True,))


def build_gbdt_split_tree(
    feature_index: int,
    threshold_q16: int,
    left_value_q8: int,
    right_value_q8: int,
) -> GBDTTree:
    """Build a three-node GBDT tree with one split and two leaves."""
    return build_gbdt_tree(
        feature_index=(feature_index, 0, 0),
        threshold_q16=(threshold_q16, 0, 0),
        left_child=(1, 0, 0),
        right_child=(2, 0, 0),
        leaf_value_q8=(0, left_value_q8, right_value_q8),
        is_leaf=(False, True, True),
    )


def build_gbdt_channel_model(
    channel: str,
    *,
    trees: Sequence[GBDTTree] | None = None,
    baseline_q8: int = 0,
) -> GBDTChannelModel:
    """Build a deterministic per-channel GBDT model, optionally with explicit trees."""
    if channel not in CHANNEL_INDEX:
        raise ValueError(f"Unknown channel: {channel!r}.")
    channel_index = CHANNEL_INDEX[channel]
    selected_trees: tuple[GBDTTree, ...]
    if trees is None:
        split_feature = len(feature_names(channel_index)) - 1
        scale = channel_index + 1
        selected_trees = (
            build_gbdt_split_tree(
                split_feature,
                _DEFAULT_THRESHOLD_Q16,
                left_value_q8=scale * 64,
                right_value_q8=-scale * 64,
            ),
            build_gbdt_leaf_tree(value_q8=scale * 32),
        )
    else:
        selected_trees = tuple(trees)
    return GBDTChannelModel(
        channel=channel,
        baseline_q8=np.int32(baseline_q8),
        trees=selected_trees,
    )


def build_gbdt_channel_models() -> dict[str, GBDTChannelModel]:
    """Build deterministic G, R and B GBDT channel models with distinct trees."""
    return {channel: build_gbdt_channel_model(channel) for channel in CHANNEL_ORDER}


def write_gbdt_bundle(
    models_root: Path,
    *,
    channel_models: Mapping[str, GBDTChannelModel] | None = None,
    version: str = DEFAULT_VERSION,
) -> tuple[Path, ModelBundleMetadataSchema]:
    """Serialize G/R/B GBDT models as a validated joblib bundle under ``gbdt/<version>``."""
    models = build_gbdt_channel_models() if channel_models is None else dict(channel_models)
    if set(models) != set(CHANNEL_ORDER):
        raise ValueError("channel_models must contain exactly channels G, R and B.")
    bundle_dir = models_root / "gbdt" / version
    for channel in CHANNEL_ORDER:
        model = models[channel]
        if model.channel != channel:
            raise ValueError(
                f"Channel {channel!r} mapping contains a model for channel {model.channel!r}."
            )
        save_channel_artifact(bundle_dir, channel, "gbdt", model)
    artifacts = {
        channel: channel_path(bundle_dir, channel, "gbdt").read_bytes() for channel in CHANNEL_ORDER
    }
    metadata = validate_metadata(
        build_model_metadata(method="gbdt", version=version, channel_artifacts=artifacts)
    )
    write_bundle_metadata(bundle_dir, metadata)
    return bundle_dir, metadata
