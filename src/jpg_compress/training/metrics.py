"""Validation residual entropy, MAE metrics and deterministic config selection.

Implements the conditional residual entropy primary metric, validation mean
absolute residual error tie-breaker, model-size and inference-cost tie-breakers
and deterministic final config tie of C-ADR-0005, using the shared causal
context model of E-ADR-0004, deployment integer predictions of C-ADR-0004 and
the training-only metadata boundary of C-ADR-0006, P-ADR-0001, P-ADR-0002,
P-ADR-0005 and P-ADR-0006. This module is never imported by deployed inference
paths.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Self

import numpy as np

from jpg_compress.entropy.context import compute_context_plane
from jpg_compress.utils.pixels import (
    CHANNEL_ORDER,
    DEFAULT_BIT_DEPTH,
    validate_canonical_buffer,
)

type ConfigSortValue = str | int | float | bool | None
type ConfigSortKey = tuple[ConfigSortValue, ...]

_PRIMARY_METRIC_NAME: Final = "conditional_residual_entropy_bits_per_subpixel"


@dataclass(frozen=True, slots=True)
class ChannelValidationMetrics:
    """Validation metrics for one G/R/B channel."""

    channel: str
    entropy: float
    mae: float
    sample_count: int

    def as_metadata(self) -> dict[str, object]:
        """Return deterministic JSON-serializable channel validation metrics."""
        return {
            "channel": self.channel,
            "entropy_bits_per_subpixel": self.entropy,
            "mean_absolute_error": self.mae,
            "validation_pixels": self.sample_count,
        }


@dataclass(frozen=True, slots=True)
class ValidationMetrics:
    """G/R/B average validation metrics plus per-channel details."""

    entropy: float
    mae: float
    sample_count: int
    channels: MappingProxyType[str, ChannelValidationMetrics]

    @classmethod
    def from_channels(
        cls,
        channels: dict[str, ChannelValidationMetrics]
        | MappingProxyType[str, ChannelValidationMetrics],
    ) -> Self:
        """Average per-channel entropy and MAE across the fixed G -> R -> B order."""
        if set(channels) != set(CHANNEL_ORDER):
            raise ValueError("Validation metrics must contain exactly channels G, R and B.")
        ordered = {name: channels[name] for name in CHANNEL_ORDER}
        entropy = sum(ordered[name].entropy for name in CHANNEL_ORDER) / len(CHANNEL_ORDER)
        mae = sum(ordered[name].mae for name in CHANNEL_ORDER) / len(CHANNEL_ORDER)
        sample_count = sum(ordered[name].sample_count for name in CHANNEL_ORDER)
        return cls(
            entropy=entropy,
            mae=mae,
            sample_count=sample_count,
            channels=MappingProxyType(ordered),
        )

    def as_metadata(self) -> dict[str, object]:
        """Return deterministic JSON-serializable validation metrics provenance."""
        return {
            "primary_metric": _PRIMARY_METRIC_NAME,
            "entropy": self.entropy,
            "mae": self.mae,
            "validation_subpixels": self.sample_count,
            "channels": {
                channel: self.channels[channel].as_metadata() for channel in CHANNEL_ORDER
            },
        }


@dataclass(frozen=True, slots=True)
class GridConfigResult[ConfigT]:
    """One exhaustive-grid configuration evaluation for deterministic selection.

    Attributes:
        config: Configuration object evaluated by the grid.
        validation_metrics: G/R/B validation entropy/MAE metrics.
        artifact_size_bytes: Deterministic quantized artifact storage size
            across G/R/B, used as the third tie-breaker.
        inference_cost: Deterministic lower-is-faster inference work estimate,
            used as the fourth tie-breaker.
    """

    config: ConfigT
    validation_metrics: ValidationMetrics
    artifact_size_bytes: int
    inference_cost: float


def conditional_residual_entropy(
    residuals: np.ndarray,
    contexts: np.ndarray,
) -> float:
    """Compute conditional empirical residual entropy in bits per subpixel.

    Computes ``H = -sum_{c,r} (count[c,r] / N) * log2(count[c,r] / count[c])``
    over observed context/residual pairs; terms with zero counts are omitted.
    ``N`` is the total number of residual samples and ``count[c]`` is the
    total number of samples in context ``c``.

    Raises:
        TypeError: If either input is not a one-dimensional integer NumPy array.
        ValueError: If shapes differ, arrays are empty, or context IDs are
            negative.
    """
    residual_array = _validate_int_vector(residuals, "residuals")
    context_array = _validate_int_vector(contexts, "contexts")
    if residual_array.shape != context_array.shape:
        raise ValueError(
            f"residuals shape {residual_array.shape} does not match contexts shape "
            f"{context_array.shape}."
        )
    if residual_array.size == 0:
        raise ValueError("Conditional residual entropy requires at least one sample.")
    if bool(np.any(context_array < 0)):
        raise ValueError("Context IDs must be non-negative integers.")
    residual_offset = int(residual_array.min())
    residual_span = int(residual_array.max()) - residual_offset + 1
    # Mixed-radix packing of (context id, residual) into one sortable int64 key.
    pair_codes = context_array * residual_span + (residual_array - residual_offset)
    unique_codes, pair_counts = np.unique(pair_codes, return_counts=True)
    unique_contexts = unique_codes // residual_span
    _, context_starts = np.unique(unique_contexts, return_index=True)
    context_totals = np.add.reduceat(pair_counts, context_starts)
    group_sizes = np.diff(np.append(context_starts, unique_codes.size))
    pair_context_totals = np.repeat(context_totals, group_sizes)
    total = float(residual_array.size)
    probabilities = pair_counts.astype(np.float64) / pair_context_totals.astype(np.float64)
    terms = -(pair_counts.astype(np.float64) / total) * np.log2(probabilities)
    return float(np.sum(terms, dtype=np.float64))


def mean_absolute_error(residuals: np.ndarray) -> float:
    """Return the mean absolute residual error over a residual vector.

    Raises:
        TypeError: If ``residuals`` is not a one-dimensional integer array.
        ValueError: If ``residuals`` is empty.
    """
    residual_array = _validate_int_vector(residuals, "residuals")
    if residual_array.size == 0:
        raise ValueError("Mean absolute error requires at least one sample.")
    total_absolute = int(np.sum(np.abs(residual_array), dtype=np.int64))
    return float(total_absolute / residual_array.size)


def evaluate_channel_predictions(
    image: np.ndarray,
    channel: int,
    predictions: np.ndarray,
    validation_indices: np.ndarray,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> ChannelValidationMetrics:
    """Evaluate one channel's deployment predictions on validation pixels.

    Context IDs come from the shared ``shared_causal`` context plane of
    E-ADR-0004; residuals are ``actual - predicted`` using the supplied
    deployment integer predictions.

    Raises:
        TypeError: If arrays have invalid types or dtypes.
        ValueError: If shapes/channels/indices are invalid or empty.
    """
    validated_image = validate_canonical_buffer(image, bit_depth=bit_depth)
    if isinstance(channel, bool) or not isinstance(channel, int):
        raise TypeError(f"channel must be an integer; got {type(channel).__name__}.")
    if not 0 <= channel < len(CHANNEL_ORDER):
        raise ValueError(f"channel must be 0, 1 or 2; got {channel}.")
    if not isinstance(predictions, np.ndarray):
        raise TypeError(f"predictions must be a numpy.ndarray; got {type(predictions).__name__}.")
    if predictions.shape != validated_image.shape[:2]:
        raise ValueError(
            f"predictions shape {predictions.shape} does not match image plane "
            f"{validated_image.shape[:2]}."
        )
    if not np.issubdtype(predictions.dtype, np.integer):
        raise TypeError(f"predictions must have an integer dtype; got {predictions.dtype}.")
    index_array = _validate_int_vector(validation_indices, "validation_indices")
    pixel_count = int(validated_image.shape[0]) * int(validated_image.shape[1])
    if index_array.size == 0:
        raise ValueError("Validation indices must not be empty.")
    if bool(np.any(index_array < 0)) or bool(np.any(index_array >= pixel_count)):
        raise ValueError("Validation indices are outside the image pixel range.")
    actual_flat = np.asarray(validated_image[..., channel], dtype=np.int64).reshape(-1)
    predicted_flat = np.asarray(predictions, dtype=np.int64).reshape(-1)
    context_flat = np.asarray(
        compute_context_plane(validated_image, channel, bit_depth=bit_depth),
        dtype=np.int64,
    ).reshape(-1)
    residuals = actual_flat[index_array] - predicted_flat[index_array]
    contexts = context_flat[index_array]
    return ChannelValidationMetrics(
        channel=CHANNEL_ORDER[channel],
        entropy=conditional_residual_entropy(residuals, contexts),
        mae=mean_absolute_error(residuals),
        sample_count=int(index_array.size),
    )


def select_best_grid_result[ConfigT](
    results: Sequence[GridConfigResult[ConfigT]],
    *,
    config_key: Callable[[ConfigT], ConfigSortKey] | None = None,
) -> GridConfigResult[ConfigT]:
    """Select one grid result using the deterministic C-ADR-0005 tie-break order.

    Order: validation conditional residual entropy, validation MAE, smaller
    model artifact size, smaller (faster) inference cost, then the supplied
    lexicographic config key. Lower values win.

    Raises:
        ValueError: If ``results`` is empty.
    """
    if len(results) == 0:
        raise ValueError("Grid selection requires at least one configuration result.")
    key_function = config_key if config_key is not None else _default_config_key
    return min(
        results,
        key=lambda result: (
            result.validation_metrics.entropy,
            result.validation_metrics.mae,
            result.artifact_size_bytes,
            result.inference_cost,
            key_function(result.config),
        ),
    )


def _default_config_key[ConfigT](config: ConfigT) -> ConfigSortKey:
    metadata_method = getattr(config, "as_metadata", None)
    if callable(metadata_method):
        metadata = metadata_method()
        if isinstance(metadata, dict):
            return tuple(f"{key}={metadata[key]!r}" for key in sorted(metadata, key=str))
    return (repr(config),)


def _validate_int_vector(values: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(values, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray; got {type(values).__name__}.")
    if values.ndim != 1:
        raise ValueError(f"{name} must be 1-D; got {values.ndim} dimensions.")
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError(f"{name} must have an integer dtype; got {values.dtype}.")
    return np.asarray(values, dtype=np.int64)


__all__ = [
    "ChannelValidationMetrics",
    "ConfigSortKey",
    "ConfigSortValue",
    "GridConfigResult",
    "ValidationMetrics",
    "conditional_residual_entropy",
    "evaluate_channel_predictions",
    "mean_absolute_error",
    "select_best_grid_result",
]
