"""Context-conditioned linear/ridge predictor with deterministic fixed-point inference.

Implements the shared MED-residual target and causal feature contract of
P-ADR-0006 over the G -> R -> B channel order of C-ADR-0002, the linear/ridge
method and context constructions of P-ADR-0001 and P-ADR-0002, per-channel
G/R/B artifacts of P-ADR-0005, the training protocol of C-ADR-0005, and
deterministic signed Q16.16 integer inference of C-ADR-0004 and C-ADR-0006.
Deployed inference performs no floating-point arithmetic, ML-framework calls,
file I/O or model loading; training helpers live outside this package and
inject validated models.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from jpg_compress.predictors.features import (
    BASE_FEATURE_NAMES,
    FEATURE_CONTRACT_VERSION,
    extract_feature_plane,
    extract_features,
    feature_names,
)
from jpg_compress.predictors.registry import LINEAR_ID
from jpg_compress.utils.fixedpoint import (
    dot_product_int64,
    dot_product_int64_batch,
    finalize_prediction,
)
from jpg_compress.utils.pixels import CHANNEL_ORDER, DEFAULT_BIT_DEPTH, Cursor

PREDICTOR_ID: Final = LINEAR_ID

CONTEXT_QUANTIZED_GRADIENTS: Final = "quantized_gradients"
CONTEXT_KMEANS: Final = "kmeans"
LINEAR_CONTEXT_MODES: Final[tuple[str, ...]] = (
    CONTEXT_QUANTIZED_GRADIENTS,
    CONTEXT_KMEANS,
)
LINEAR_CONTEXT_COUNTS: Final[tuple[int, ...]] = (4, 8, 16, 32)

Q16_FRACTIONAL_BITS: Final = 16
Q16_STORAGE_BITS: Final = 32
QUANTIZATION_FORMAT: Final = "q16.16"
GRADIENT_DEAD_ZONE: Final = 2
CONTEXT_CONTRACT_VERSION: Final = "v1"

_CHANNEL_INDEX: Final[Mapping[str, int]] = {"G": 0, "R": 1, "B": 2}
_GRADIENT_INDICES: Final[tuple[int, int, int]] = (
    BASE_FEATURE_NAMES.index("gradient_ne"),
    BASE_FEATURE_NAMES.index("gradient_nw"),
    BASE_FEATURE_NAMES.index("gradient_w"),
)
_MED_FEATURE_INDEX: Final = BASE_FEATURE_NAMES.index("med_prediction")
_QUANTIZED_GRADIENT_LEVELS: Final = 4
_CONTEXT_ASSIGNMENT_CHUNK_ROWS: Final = 32768
_MATRIX_DIMENSIONS: Final = 2


@dataclass(frozen=True, slots=True)
class LinearChannelModel:
    """One deployable per-channel quantized linear/ridge model artifact.

    Context assignment parameters and Q16.16 weights are immutable integer
    arrays stored in the joblib channel artifact under method ``linear``
    (P-ADR-0002, P-ADR-0005, C-ADR-0006). ``weights_q16`` has shape
    ``(context_count, feature_count)`` and ``bias_q16`` shape
    ``(context_count,)``; products accumulate in signed ``int64`` and are
    finalized with the shared round-half-away-from-zero and clamp rule
    (C-ADR-0004).
    """

    channel: str
    context_mode: str
    context_count: int
    weights_q16: np.ndarray
    bias_q16: np.ndarray
    centers: np.ndarray | None = None
    gradient_dead_zone: int = GRADIENT_DEAD_ZONE
    fractional_bits: int = Q16_FRACTIONAL_BITS
    feature_contract_version: str = FEATURE_CONTRACT_VERSION
    context_contract_version: str = CONTEXT_CONTRACT_VERSION

    def __post_init__(self) -> None:
        _validate_channel_model(self)


class LinearPredictor:
    """Concrete context-conditioned linear predictor implementing the protocol.

    Satisfies the injected ``Predictor`` protocol under stable wire ID
    ``linear`` and holds one validated quantized model per G/R/B channel
    bundle. Methods trust canonical buffers, cursors and bit depths validated at
    real boundaries and perform no I/O or model loading.
    """

    predictor_id: Final = PREDICTOR_ID

    def __init__(
        self,
        models: tuple[LinearChannelModel, LinearChannelModel, LinearChannelModel],
    ) -> None:
        """Bind the validated per-channel models in G -> R -> B order."""
        self._models = models

    def predict(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Predict one subpixel at ``cursor`` using only causal features.

        Returns:
            The clamped integer prediction in ``[0, (1 << bit_depth) - 1]``.
        """
        channel, _row, _col = cursor
        model = self._models[channel]
        features = extract_features(buffer, cursor, bit_depth=bit_depth)
        return _predict_scalar(model, features, bit_depth=bit_depth)

    def predict_channel(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> np.ndarray:
        """Predict one channel plane in batch (matches :meth:`predict` per position)."""
        model = self._models[channel]
        features = extract_feature_plane(buffer, channel, bit_depth=bit_depth)
        return _predict_plane(model, features, bit_depth=bit_depth)


def assign_context(
    features: Sequence[int],
    *,
    context_mode: str,
    context_count: int,
    centers: np.ndarray | None = None,
    gradient_dead_zone: int = GRADIENT_DEAD_ZONE,
) -> int:
    """Return the deterministic integer context ID in ``[0, context_count)``.

    Quantized-gradient contexts use four signed gradient levels packed in mixed
    radix and reduced modulo ``context_count``. K-means contexts select the
    nearest persisted integer center by squared Euclidean distance with the
    lowest center index winning ties. Both modes are integer-only and shared
    by encoder and decoder (C-ADR-0004).
    """
    _validate_context_parameters(
        context_mode=context_mode,
        context_count=context_count,
        centers=centers,
        gradient_dead_zone=gradient_dead_zone,
        feature_count=len(features),
    )
    if context_mode == CONTEXT_QUANTIZED_GRADIENTS:
        return _quantized_gradient_context(
            features[_GRADIENT_INDICES[0]],
            features[_GRADIENT_INDICES[1]],
            features[_GRADIENT_INDICES[2]],
            context_count=context_count,
            gradient_dead_zone=gradient_dead_zone,
        )
    if centers is None:
        raise ValueError("K-means context assignment requires persisted centers.")
    return _nearest_center_context(features, centers, context_count)


def assign_context_batch(
    features: np.ndarray,
    *,
    context_mode: str,
    context_count: int,
    centers: np.ndarray | None = None,
    gradient_dead_zone: int = GRADIENT_DEAD_ZONE,
) -> np.ndarray:
    """Return deterministic integer context IDs for a 2-D feature matrix.

    Args:
        features: Integer feature rows of shape ``(sample_count, feature_count)``.
        context_mode: Context construction mode name.
        context_count: Number of contexts ``K``.
        centers: Persisted integer K-means centers for ``kmeans``; ignored for
            quantized gradients.
        gradient_dead_zone: Magnitude threshold for quantized gradients.

    Returns:
        An ``int64`` array of shape ``(sample_count,)`` matching
        :func:`assign_context` row by row.
    """
    if not isinstance(features, np.ndarray):
        raise TypeError(f"features must be a numpy.ndarray; got {type(features).__name__}.")
    if features.ndim != _MATRIX_DIMENSIONS:
        raise ValueError(f"features must be 2-D; got {features.ndim} dimensions.")
    if not np.issubdtype(features.dtype, np.integer):
        raise TypeError(f"features must have an integer dtype; got {features.dtype}.")
    data = np.asarray(features, dtype=np.int64)
    _validate_context_parameters(
        context_mode=context_mode,
        context_count=context_count,
        centers=centers,
        gradient_dead_zone=gradient_dead_zone,
        feature_count=int(data.shape[1]),
    )
    result = np.empty(data.shape[0], dtype=np.int64)
    for start in range(0, data.shape[0], _CONTEXT_ASSIGNMENT_CHUNK_ROWS):
        stop = start + _CONTEXT_ASSIGNMENT_CHUNK_ROWS
        result[start:stop] = _assign_context_chunk(
            data[start:stop],
            context_mode=context_mode,
            context_count=context_count,
            centers=centers,
            gradient_dead_zone=gradient_dead_zone,
        )
    return result


def create_linear_predictor(*, bundle: object | None = None) -> LinearPredictor:
    """Construct the linear predictor from one validated G/R/B model bundle.

    Raises:
        ValueError: If ``bundle`` is missing, is not a validated ``linear``
            bundle, has an incompatible feature contract version, or its
            per-channel artifacts are missing or malformed.
    """
    if bundle is None:
        raise ValueError("Predictor 'linear' requires a validated G/R/B model bundle.")
    method = getattr(bundle, "method", None)
    if method != LINEAR_ID:
        raise ValueError(
            f"Predictor {LINEAR_ID!r} requires a model bundle with method {LINEAR_ID!r}; "
            f"got {method!r}."
        )
    metadata = getattr(bundle, "metadata", None)
    if metadata is not None:
        feature_version = getattr(metadata, "feature_contract_version", None)
        if feature_version != FEATURE_CONTRACT_VERSION:
            raise ValueError(
                "Linear model bundle feature contract version mismatch: expected "
                f"{FEATURE_CONTRACT_VERSION!r}, got {feature_version!r}."
            )
    channels = getattr(bundle, "channels", None)
    if not isinstance(channels, Mapping):
        raise TypeError("Linear model bundle must expose a G/R/B channel mapping.")
    models: list[LinearChannelModel] = []
    for channel in CHANNEL_ORDER:
        if channel not in channels:
            raise ValueError(f"Linear model bundle is missing channel {channel!r}.")
        artifact = channels[channel]
        if not isinstance(artifact, LinearChannelModel):
            raise TypeError(
                f"Linear model bundle channel {channel!r} has unsupported artifact type "
                f"{type(artifact).__name__}."
            )
        if artifact.channel != channel:
            raise ValueError(
                f"Linear model bundle channel {channel!r} contains a model for "
                f"{artifact.channel!r}."
            )
        models.append(artifact)
    return LinearPredictor((models[0], models[1], models[2]))


def _predict_scalar(
    model: LinearChannelModel,
    features: Sequence[int],
    *,
    bit_depth: int,
) -> int:
    context = assign_context(
        features,
        context_mode=model.context_mode,
        context_count=model.context_count,
        centers=model.centers,
        gradient_dead_zone=model.gradient_dead_zone,
    )
    correction_q16 = dot_product_int64(features, model.weights_q16[context]) + int(
        model.bias_q16[context]
    )
    med_value = int(features[_MED_FEATURE_INDEX])
    # Shift MED into Q16.16 units before adding the fixed-point correction.
    prediction_q16 = (med_value << model.fractional_bits) + correction_q16
    return finalize_prediction(
        prediction_q16,
        bit_depth=bit_depth,
        shift=model.fractional_bits,
    )


def _predict_plane(
    model: LinearChannelModel,
    features: np.ndarray,
    *,
    bit_depth: int,
) -> np.ndarray:
    height = int(features.shape[0])
    width = int(features.shape[1])
    feature_rows = np.asarray(features.reshape(-1, features.shape[2]), dtype=np.int64)
    contexts = assign_context_batch(
        feature_rows,
        context_mode=model.context_mode,
        context_count=model.context_count,
        centers=model.centers,
        gradient_dead_zone=model.gradient_dead_zone,
    )
    correction_q16 = np.zeros(feature_rows.shape[0], dtype=np.int64)
    for context in range(model.context_count):
        mask = contexts == context
        if not bool(np.any(mask)):
            continue
        contributions = dot_product_int64_batch(feature_rows[mask], model.weights_q16[context])
        correction_q16[mask] = contributions + int(model.bias_q16[context])
    med_values = feature_rows[:, _MED_FEATURE_INDEX]
    # Shift MED into Q16.16 units before adding the fixed-point correction.
    prediction_q16 = (med_values << model.fractional_bits) + correction_q16
    predictions = finalize_prediction(
        prediction_q16.reshape(height, width),
        bit_depth=bit_depth,
        shift=model.fractional_bits,
    )
    return np.asarray(predictions, dtype=np.int64)


def _quantized_gradient_context(
    gradient_ne: int,
    gradient_nw: int,
    gradient_w: int,
    *,
    context_count: int,
    gradient_dead_zone: int,
) -> int:
    level_ne = _quantize_gradient_level(int(gradient_ne), gradient_dead_zone)
    level_nw = _quantize_gradient_level(int(gradient_nw), gradient_dead_zone)
    level_w = _quantize_gradient_level(int(gradient_w), gradient_dead_zone)
    # Mixed-radix packing of three 4-level gradients followed by K-way reduction.
    class_id = (level_ne * _QUANTIZED_GRADIENT_LEVELS + level_nw) * _QUANTIZED_GRADIENT_LEVELS
    class_id += level_w
    return class_id % context_count


def _quantize_gradient_level(value: int, dead_zone: int) -> int:
    # Four signed levels: strong negative, weak negative, weak non-negative, strong positive.
    if value < -dead_zone:
        return 0
    if value < 0:
        return 1
    if value <= dead_zone:
        return 2
    return 3


def _nearest_center_context(
    features: Sequence[int],
    centers: np.ndarray,
    context_count: int,
) -> int:
    best_distance: int | None = None
    best_index = 0
    for index in range(context_count):
        distance = 0
        center = centers[index]
        for feature, coordinate in zip(features, center, strict=True):
            difference = int(feature) - int(coordinate)
            distance += difference * difference
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_index = index
    return best_index


def _assign_context_chunk(
    features: np.ndarray,
    *,
    context_mode: str,
    context_count: int,
    centers: np.ndarray | None,
    gradient_dead_zone: int,
) -> np.ndarray:
    native = np.asarray(features, dtype=np.int64)
    if context_mode == CONTEXT_QUANTIZED_GRADIENTS:
        level_ne = _quantize_gradient_level_plane(
            native[:, _GRADIENT_INDICES[0]], gradient_dead_zone
        )
        level_nw = _quantize_gradient_level_plane(
            native[:, _GRADIENT_INDICES[1]], gradient_dead_zone
        )
        level_w = _quantize_gradient_level_plane(
            native[:, _GRADIENT_INDICES[2]], gradient_dead_zone
        )
        class_id = (level_ne * _QUANTIZED_GRADIENT_LEVELS + level_nw) * (_QUANTIZED_GRADIENT_LEVELS)
        class_id += level_w
        return np.asarray(class_id % np.int64(context_count), dtype=np.int64)
    if centers is None:
        raise ValueError("K-means context assignment requires persisted centers.")
    center_array = np.asarray(centers, dtype=np.int64)
    # Expanded squared distance equals sum((x - c)**2) exactly in int64 here.
    feature_norm = np.sum(native * native, axis=1, dtype=np.int64)
    center_norm = np.sum(center_array * center_array, axis=1, dtype=np.int64)
    cross = native @ center_array.T
    distances = feature_norm[:, None] - 2 * cross + center_norm[None, :]
    return np.asarray(np.argmin(distances, axis=1), dtype=np.int64)


def _quantize_gradient_level_plane(values: np.ndarray, dead_zone: int) -> np.ndarray:
    levels = np.where(
        values < -dead_zone,
        np.int64(0),
        np.where(
            values < 0,
            np.int64(1),
            np.where(values <= dead_zone, np.int64(2), np.int64(3)),
        ),
    )
    return np.asarray(levels, dtype=np.int64)


def _validate_context_parameters(
    *,
    context_mode: str,
    context_count: int,
    centers: np.ndarray | None,
    gradient_dead_zone: int,
    feature_count: int,
) -> None:
    if context_mode not in LINEAR_CONTEXT_MODES:
        raise ValueError(
            f"Unsupported linear context mode {context_mode!r}; expected one of "
            f"{LINEAR_CONTEXT_MODES}."
        )
    if (
        isinstance(context_count, bool)
        or not isinstance(context_count, int)
        or (context_count <= 0)
    ):
        raise ValueError(f"Linear context count must be positive; got {context_count!r}.")
    if (
        isinstance(gradient_dead_zone, bool)
        or not isinstance(gradient_dead_zone, int)
        or (gradient_dead_zone < 0)
    ):
        raise ValueError(
            f"Gradient dead zone must be a non-negative integer; got {gradient_dead_zone!r}."
        )
    if context_mode == CONTEXT_QUANTIZED_GRADIENTS:
        if feature_count <= max(_GRADIENT_INDICES):
            raise ValueError(
                "Quantized-gradient contexts require feature vectors with all gradient features."
            )
        return
    if centers is None:
        raise ValueError("K-means context assignment requires persisted centers.")
    if not isinstance(centers, np.ndarray) or centers.ndim != _MATRIX_DIMENSIONS:
        raise ValueError("K-means centers must be a 2-D integer numpy array.")
    if not np.issubdtype(centers.dtype, np.integer):
        raise TypeError(f"K-means centers must have an integer dtype; got {centers.dtype}.")
    if centers.shape != (context_count, feature_count):
        raise ValueError(
            "K-means centers shape mismatch: expected "
            f"({context_count}, {feature_count}), got {tuple(centers.shape)}."
        )


def _validate_channel_model(model: LinearChannelModel) -> None:
    if model.channel not in CHANNEL_ORDER:
        raise ValueError(
            f"Linear model channel must be one of {CHANNEL_ORDER}; got {model.channel!r}."
        )
    _validate_context_parameters(
        context_mode=model.context_mode,
        context_count=model.context_count,
        centers=model.centers,
        gradient_dead_zone=model.gradient_dead_zone,
        feature_count=len(feature_names(_CHANNEL_INDEX[model.channel]))
        if model.channel in _CHANNEL_INDEX
        else 0,
    )
    if model.context_mode == CONTEXT_QUANTIZED_GRADIENTS and model.centers is not None:
        raise ValueError("Quantized-gradient context models must not store K-means centers.")
    if model.fractional_bits != Q16_FRACTIONAL_BITS:
        raise ValueError(
            f"Linear model fractional bits must be {Q16_FRACTIONAL_BITS}; "
            f"got {model.fractional_bits!r}."
        )
    if model.feature_contract_version != FEATURE_CONTRACT_VERSION:
        raise ValueError(
            f"Linear model feature contract version must be {FEATURE_CONTRACT_VERSION!r}; "
            f"got {model.feature_contract_version!r}."
        )
    if model.context_contract_version != CONTEXT_CONTRACT_VERSION:
        raise ValueError(
            f"Linear model context contract version must be {CONTEXT_CONTRACT_VERSION!r}; "
            f"got {model.context_contract_version!r}."
        )
    feature_count = len(feature_names(_CHANNEL_INDEX[model.channel]))
    _validate_quantized_matrix(model.weights_q16, (model.context_count, feature_count), "weights")
    _validate_quantized_matrix(model.bias_q16, (model.context_count,), "bias")


def _validate_quantized_matrix(
    value: np.ndarray,
    shape: tuple[int, ...],
    label: str,
) -> None:
    if not isinstance(value, np.ndarray):
        raise TypeError(
            f"Linear model {label} must be a numpy.ndarray; got {type(value).__name__}."
        )
    if value.dtype != np.dtype(np.int32):
        raise TypeError(f"Linear model {label} must use int32 Q16.16 storage; got {value.dtype}.")
    if value.shape != shape:
        raise ValueError(
            f"Linear model {label} shape mismatch: expected {shape}, got {tuple(value.shape)}."
        )


__all__ = [
    "CONTEXT_CONTRACT_VERSION",
    "CONTEXT_KMEANS",
    "CONTEXT_QUANTIZED_GRADIENTS",
    "GRADIENT_DEAD_ZONE",
    "LINEAR_CONTEXT_COUNTS",
    "LINEAR_CONTEXT_MODES",
    "PREDICTOR_ID",
    "Q16_FRACTIONAL_BITS",
    "Q16_STORAGE_BITS",
    "QUANTIZATION_FORMAT",
    "LinearChannelModel",
    "LinearPredictor",
    "assign_context",
    "assign_context_batch",
    "create_linear_predictor",
]
