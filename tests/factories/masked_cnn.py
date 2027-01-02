"""Deterministic factories for masked CNN layers, channel models and `.pt` bundles."""

from collections.abc import Mapping, Sequence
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
from jpg_compress.predictors.masked_cnn import (
    CAUSAL_KERNEL_MASK,
    KERNEL_SIZE,
    LAYER_KIND_MASKED_CONV,
    LAYER_KIND_POINTWISE,
    LOSS_L1,
    POINTWISE_KERNEL_SIZE,
    MaskedCNNChannelModel,
    MaskedCNNLayer,
    RationalScale,
)
from jpg_compress.training.masked_cnn import serialize_masked_cnn_channel_artifact
from tests.factories.bundles import build_model_metadata
from tests.factories.helpers import DEFAULT_SEED, make_rng
from tests.factories.images import CHANNEL_INDEX, CHANNEL_ORDER

_DEFAULT_WEIGHT_BOUND: Final = 8
_DEFAULT_BIAS_BOUND: Final = 8
_DEFAULT_ACTIVATION_SCALE: Final = RationalScale(numerator=1, denominator=16)
_DEFAULT_WEIGHT_SCALE: Final = RationalScale(numerator=1, denominator=16)


def build_masked_cnn_layer(  # noqa: PLR0913 - explicit overrides mirror layer fields
    *,
    kind: str = LAYER_KIND_MASKED_CONV,
    in_channels: int = 1,
    out_channels: int = 1,
    weights_q: np.ndarray | None = None,
    bias_q: np.ndarray | None = None,
    input_scale: RationalScale | None = None,
    weight_scale: RationalScale | None = None,
    output_scale: RationalScale | None = None,
    current_plane: int | None = None,
    seed: int = DEFAULT_SEED,
) -> MaskedCNNLayer:
    """Build a deterministic quantized masked CNN layer with optional overrides."""
    kernel_size = KERNEL_SIZE if kind == LAYER_KIND_MASKED_CONV else POINTWISE_KERNEL_SIZE
    rng = make_rng(seed)
    if weights_q is None:
        weights = rng.integers(
            -_DEFAULT_WEIGHT_BOUND,
            _DEFAULT_WEIGHT_BOUND + 1,
            size=(out_channels, in_channels, kernel_size, kernel_size),
            dtype=np.int64,
        ).astype(np.int16)
        if kind == LAYER_KIND_MASKED_CONV and current_plane is not None:
            # The current-channel plane only reads strict causal 5x5 offsets.
            weights[:, current_plane, ~CAUSAL_KERNEL_MASK] = 0
    else:
        weights = weights_q
    if bias_q is None:
        bias = rng.integers(
            -_DEFAULT_BIAS_BOUND,
            _DEFAULT_BIAS_BOUND + 1,
            size=(out_channels,),
            dtype=np.int64,
        ).astype(np.int32)
    else:
        bias = bias_q
    return MaskedCNNLayer(
        kind=kind,
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        weights_q=weights,
        bias_q=bias,
        input_scale=_DEFAULT_ACTIVATION_SCALE if input_scale is None else input_scale,
        weight_scale=_DEFAULT_WEIGHT_SCALE if weight_scale is None else weight_scale,
        output_scale=_DEFAULT_ACTIVATION_SCALE if output_scale is None else output_scale,
    )


def build_masked_cnn_channel_model(  # noqa: PLR0913 - explicit overrides mirror model fields
    channel: str,
    *,
    layer_count: int = 2,
    hidden_channels: int = 4,
    loss: str = LOSS_L1,
    seed: int = DEFAULT_SEED,
    layers: Sequence[MaskedCNNLayer] | None = None,
    activation_scale: RationalScale | None = None,
    weight_scale: RationalScale | None = None,
) -> MaskedCNNChannelModel:
    """Build a deterministic quantized per-channel masked CNN model."""
    if channel not in CHANNEL_INDEX:
        raise ValueError(f"Unknown channel: {channel!r}.")
    if layers is not None:
        return MaskedCNNChannelModel(channel=channel, layers=tuple(layers), loss=loss)
    channel_index = CHANNEL_INDEX[channel]
    scale = _DEFAULT_ACTIVATION_SCALE if activation_scale is None else activation_scale
    layer_weight_scale = _DEFAULT_WEIGHT_SCALE if weight_scale is None else weight_scale
    output_channels = 1 if loss == LOSS_L1 else 2
    generated: list[MaskedCNNLayer] = []
    current_in = channel_index + 1
    for index in range(layer_count):
        if index == 0:
            out_channels = hidden_channels
            kind = LAYER_KIND_MASKED_CONV
            current_plane: int | None = channel_index
        elif index == layer_count - 1:
            out_channels = output_channels
            kind = LAYER_KIND_POINTWISE
            current_plane = None
        else:
            out_channels = hidden_channels
            kind = LAYER_KIND_POINTWISE
            current_plane = None
        generated.append(
            build_masked_cnn_layer(
                kind=kind,
                in_channels=current_in,
                out_channels=out_channels,
                input_scale=scale,
                weight_scale=layer_weight_scale,
                output_scale=scale,
                current_plane=current_plane,
                seed=seed + index * 101,
            )
        )
        current_in = out_channels
    return MaskedCNNChannelModel(channel=channel, layers=tuple(generated), loss=loss)


def build_masked_cnn_channel_models(
    *,
    layer_count: int = 2,
    hidden_channels: int = 4,
    loss: str = LOSS_L1,
    seed: int = DEFAULT_SEED,
) -> dict[str, MaskedCNNChannelModel]:
    """Build deterministic G, R and B masked CNN channel models."""
    return {
        channel: build_masked_cnn_channel_model(
            channel,
            layer_count=layer_count,
            hidden_channels=hidden_channels,
            loss=loss,
            seed=seed + index * 1000,
        )
        for index, channel in enumerate(CHANNEL_ORDER)
    }


def write_masked_cnn_bundle(
    models_root: Path,
    *,
    channel_models: Mapping[str, MaskedCNNChannelModel] | None = None,
    version: str = DEFAULT_VERSION,
) -> tuple[Path, ModelBundleMetadataSchema]:
    """Serialize G/R/B masked CNN artifacts under ``masked_cnn/<version>``."""
    models = build_masked_cnn_channel_models() if channel_models is None else dict(channel_models)
    if set(models) != set(CHANNEL_ORDER):
        raise ValueError("channel_models must contain exactly channels G, R and B.")
    bundle_dir = models_root / "masked_cnn" / version
    for channel in CHANNEL_ORDER:
        model = models[channel]
        if model.channel != channel:
            raise ValueError(
                f"Channel {channel!r} mapping contains a model for channel {model.channel!r}."
            )
        artifact = serialize_masked_cnn_channel_artifact(model)
        save_channel_artifact(bundle_dir, channel, "masked_cnn", artifact)
    artifacts = {
        channel: channel_path(bundle_dir, channel, "masked_cnn").read_bytes()
        for channel in CHANNEL_ORDER
    }
    metadata = validate_metadata(
        build_model_metadata(method="masked_cnn", version=version, channel_artifacts=artifacts)
    )
    write_bundle_metadata(bundle_dir, metadata)
    return bundle_dir, metadata
