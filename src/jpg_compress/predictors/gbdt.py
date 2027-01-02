"""Gradient-boosted tree ensemble predictor with deterministic integer inference.

Implements the shared MED-residual target and causal feature contract of
P-ADR-0006 over the G -> R -> B channel order of C-ADR-0002, the GBDT method of
P-ADR-0001 and P-ADR-0003, per-channel G/R/B bundles of P-ADR-0005, the training
protocol of C-ADR-0005, and deterministic Q8 fixed-point integer inference of
C-ADR-0004 and C-ADR-0006. Deployed inference performs no floating-point
arithmetic, ML-framework calls, file I/O or model loading; training helpers live
outside this package and inject validated quantized tree models.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from jpg_compress.predictors.features import (
    BASE_FEATURE_NAMES,
    FEATURE_CONTRACT_VERSION,
    MED_FEATURE_NAME,
    extract_feature_plane,
    extract_features,
    feature_names,
)
from jpg_compress.predictors.registry import GBDT_ID
from jpg_compress.utils.fixedpoint import finalize_prediction, round_rshift
from jpg_compress.utils.pixels import CHANNEL_ORDER, DEFAULT_BIT_DEPTH, Cursor

PREDICTOR_ID: Final = GBDT_ID

Q8_FRACTIONAL_BITS: Final = 8
Q8_STORAGE_BITS: Final = 32
QUANTIZATION_FORMAT: Final = "q8"

THRESHOLD_FRACTIONAL_BITS: Final = 16
THRESHOLD_STORAGE_BITS: Final = 64
THRESHOLD_FORMAT: Final = "q16.16"
TREE_STRUCTURE_VERSION: Final = "v1"
THRESHOLD_STRUCTURE_VERSION: Final = TREE_STRUCTURE_VERSION
LEAF_STRUCTURE_VERSION: Final = TREE_STRUCTURE_VERSION

_INT32_MIN: Final = -(1 << 31)
_INT32_MAX: Final = (1 << 31) - 1

_CHANNEL_INDEX: Final[Mapping[str, int]] = {"G": 0, "R": 1, "B": 2}
_MED_FEATURE_INDEX: Final = BASE_FEATURE_NAMES.index(MED_FEATURE_NAME)
_TREE_STRUCTURE_DIMENSIONS: Final = 1


@dataclass(frozen=True, slots=True)
class GBDTTree:
    """One deployable quantized regression tree with integer-only routing.

    Nodes are indexed from the root at index ``0``. Internal nodes route left
    when ``(feature << threshold_fractional_bits) <= threshold_q16`` and right
    otherwise, so an exact equality with a threshold routes left. Thresholds are
    stored as signed Q16.16 integers obtained by flooring the serialized
    sklearn float threshold toward negative infinity; for integer features this
    comparison is exactly equivalent to ``feature <= threshold`` (C-ADR-0004,
    P-ADR-0003). Leaves store signed Q8 fixed-point values in ``int32``.
    """

    feature_index: np.ndarray
    threshold_q16: np.ndarray
    left_child: np.ndarray
    right_child: np.ndarray
    leaf_value_q8: np.ndarray
    is_leaf: np.ndarray

    def __post_init__(self) -> None:
        _validate_tree(self)


@dataclass(frozen=True, slots=True)
class GBDTChannelModel:
    """One deployable per-channel quantized GBDT model artifact.

    The artifacts are immutable integer arrays and scalars serialized in joblib
    under method ``gbdt`` (P-ADR-0003, P-ADR-0005, C-ADR-0006). The initial
    prediction ``baseline_q8`` and every leaf value are signed Q8 fixed-point
    integers; tree outputs accumulate as signed ``int64`` and the final
    correction is rounded with the shared round-half-away-from-zero rule before
    adding the MED prediction and clamping (C-ADR-0004).
    """

    channel: str
    baseline_q8: np.int32
    trees: tuple[GBDTTree, ...]
    feature_contract_version: str = FEATURE_CONTRACT_VERSION
    tree_structure_version: str = TREE_STRUCTURE_VERSION
    threshold_fractional_bits: int = THRESHOLD_FRACTIONAL_BITS
    leaf_fractional_bits: int = Q8_FRACTIONAL_BITS

    def __post_init__(self) -> None:
        _validate_channel_model(self)


class GBDTPredictor:
    """Concrete gradient-boosted tree predictor implementing the protocol.

    Satisfies the injected ``Predictor`` protocol under stable wire ID ``gbdt``
    and holds one validated quantized tree ensemble per G/R/B channel bundle.
    Methods trust canonical buffers, cursors and bit depths validated at real
    boundaries and perform no I/O or model loading.
    """

    predictor_id: Final = PREDICTOR_ID

    def __init__(
        self,
        models: tuple[GBDTChannelModel, GBDTChannelModel, GBDTChannelModel],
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


def create_gbdt_predictor(*, bundle: object | None = None) -> GBDTPredictor:
    """Construct the GBDT predictor from one validated G/R/B model bundle.

    Raises:
        ValueError: If ``bundle`` is missing, is not a validated ``gbdt``
            bundle, has an incompatible feature contract version, or its
            per-channel artifacts are missing or malformed.
    """
    if bundle is None:
        raise ValueError("Predictor 'gbdt' requires a validated G/R/B model bundle.")
    method = getattr(bundle, "method", None)
    if method != GBDT_ID:
        raise ValueError(
            f"Predictor {GBDT_ID!r} requires a model bundle with method {GBDT_ID!r}; "
            f"got {method!r}."
        )
    metadata = getattr(bundle, "metadata", None)
    if metadata is not None:
        feature_version = getattr(metadata, "feature_contract_version", None)
        if feature_version != FEATURE_CONTRACT_VERSION:
            raise ValueError(
                "GBDT model bundle feature contract version mismatch: expected "
                f"{FEATURE_CONTRACT_VERSION!r}, got {feature_version!r}."
            )
    channels = getattr(bundle, "channels", None)
    if not isinstance(channels, Mapping):
        raise TypeError("GBDT model bundle must expose a G/R/B channel mapping.")
    models: list[GBDTChannelModel] = []
    for channel in CHANNEL_ORDER:
        if channel not in channels:
            raise ValueError(f"GBDT model bundle is missing channel {channel!r}.")
        artifact = channels[channel]
        if not isinstance(artifact, GBDTChannelModel):
            raise TypeError(
                f"GBDT model bundle channel {channel!r} has unsupported artifact type "
                f"{type(artifact).__name__}."
            )
        if artifact.channel != channel:
            raise ValueError(
                f"GBDT model bundle channel {channel!r} contains a model for {artifact.channel!r}."
            )
        models.append(artifact)
    return GBDTPredictor((models[0], models[1], models[2]))


def _predict_scalar(
    model: GBDTChannelModel,
    features: Sequence[int],
    *,
    bit_depth: int,
) -> int:
    correction_q8 = int(model.baseline_q8)
    for tree in model.trees:
        correction_q8 += _evaluate_tree_scalar(
            tree,
            features,
            threshold_fractional_bits=model.threshold_fractional_bits,
        )
    correction_units = int(round_rshift(correction_q8, model.leaf_fractional_bits))
    med_value = int(features[_MED_FEATURE_INDEX])
    # Round the Q8 correction first, then add MED and clamp the final sample.
    return int(finalize_prediction(med_value + correction_units, bit_depth=bit_depth))


def _predict_plane(
    model: GBDTChannelModel,
    features: np.ndarray,
    *,
    bit_depth: int,
) -> np.ndarray:
    height = int(features.shape[0])
    width = int(features.shape[1])
    feature_rows = np.asarray(features.reshape(-1, features.shape[2]), dtype=np.int64)
    correction_q8 = np.full(feature_rows.shape[0], int(model.baseline_q8), dtype=np.int64)
    for tree in model.trees:
        correction_q8 += _evaluate_tree_batch(
            tree,
            feature_rows,
            threshold_fractional_bits=model.threshold_fractional_bits,
        )
    med_values = feature_rows[:, _MED_FEATURE_INDEX]
    correction_units = round_rshift(correction_q8, model.leaf_fractional_bits)
    predictions = finalize_prediction(
        (med_values + correction_units).reshape(height, width),
        bit_depth=bit_depth,
    )
    return np.asarray(predictions, dtype=np.int64)


def _evaluate_tree_scalar(
    tree: GBDTTree,
    features: Sequence[int],
    *,
    threshold_fractional_bits: int,
) -> int:
    node = 0
    while not bool(tree.is_leaf[node]):
        feature = int(features[int(tree.feature_index[node])])
        threshold_q = int(tree.threshold_q16[node])
        # Left on equality; Q16.16 floor comparison equals feature <= threshold.
        go_left = (feature << threshold_fractional_bits) <= threshold_q
        node = int(tree.left_child[node]) if go_left else int(tree.right_child[node])
    return int(tree.leaf_value_q8[node])


def _evaluate_tree_batch(
    tree: GBDTTree,
    feature_rows: np.ndarray,
    *,
    threshold_fractional_bits: int,
) -> np.ndarray:
    sample_count = int(feature_rows.shape[0])
    node_indices = np.zeros(sample_count, dtype=np.int64)
    outputs = np.zeros(sample_count, dtype=np.int64)
    active = np.arange(sample_count, dtype=np.int64)
    shift = np.int64(threshold_fractional_bits)
    while active.size:
        current_nodes = node_indices[active]
        leaf_mask = tree.is_leaf[current_nodes]
        leaf_rows = active[leaf_mask]
        if leaf_rows.size:
            leaf_nodes = node_indices[leaf_rows]
            outputs[leaf_rows] = np.asarray(tree.leaf_value_q8[leaf_nodes], dtype=np.int64)
        active = active[~leaf_mask]
        if active.size == 0:
            break
        current_nodes = node_indices[active]
        feature_ids = np.asarray(tree.feature_index[current_nodes], dtype=np.int64)
        thresholds = np.asarray(tree.threshold_q16[current_nodes], dtype=np.int64)
        values = np.asarray(feature_rows[active, feature_ids], dtype=np.int64)
        # Left on equality; Q16.16 floor comparison equals feature <= threshold.
        go_left = np.left_shift(values, shift) <= thresholds
        left_nodes = np.asarray(tree.left_child[current_nodes], dtype=np.int64)
        right_nodes = np.asarray(tree.right_child[current_nodes], dtype=np.int64)
        node_indices[active] = np.where(go_left, left_nodes, right_nodes)
    return outputs


def _validate_tree(tree: GBDTTree) -> None:
    node_count = _require_node_array(tree.is_leaf, np.dtype(np.bool_), "is_leaf")
    _require_node_array(tree.feature_index, np.dtype(np.int32), "feature_index", node_count)
    _require_node_array(tree.threshold_q16, np.dtype(np.int64), "threshold_q16", node_count)
    _require_node_array(tree.left_child, np.dtype(np.int32), "left_child", node_count)
    _require_node_array(tree.right_child, np.dtype(np.int32), "right_child", node_count)
    _require_node_array(tree.leaf_value_q8, np.dtype(np.int32), "leaf_value_q8", node_count)
    seen: set[int] = set()
    stack = [0]
    while stack:
        node = stack.pop()
        if node in seen:
            raise ValueError("GBDT tree nodes must form a single acyclic tree.")
        seen.add(node)
        if bool(tree.is_leaf[node]):
            continue
        if int(tree.feature_index[node]) < 0:
            raise ValueError("GBDT internal nodes require a non-negative feature index.")
        for child in (int(tree.left_child[node]), int(tree.right_child[node])):
            if child < 0 or child >= node_count:
                raise ValueError(f"GBDT tree child index {child} is outside the node table.")
            stack.append(child)
    if len(seen) != node_count:
        raise ValueError("GBDT tree contains unreachable nodes.")


def _require_node_array(
    value: np.ndarray,
    dtype: np.dtype[np.generic],
    label: str,
    expected_length: int | None = None,
) -> int:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"GBDT tree {label} must be a numpy.ndarray; got {type(value).__name__}.")
    if value.dtype != dtype:
        raise TypeError(f"GBDT tree {label} must use dtype {dtype}; got {value.dtype}.")
    if value.ndim != _TREE_STRUCTURE_DIMENSIONS:
        raise ValueError(f"GBDT tree {label} must be 1-D; got {value.ndim} dimensions.")
    length = int(value.shape[0])
    if length == 0:
        raise ValueError(f"GBDT tree {label} must contain at least one node.")
    if expected_length is not None and length != expected_length:
        raise ValueError(
            f"GBDT tree {label} length mismatch: expected {expected_length}, got {length}."
        )
    return length


def _validate_channel_model(model: GBDTChannelModel) -> None:
    if model.channel not in CHANNEL_ORDER:
        raise ValueError(
            f"GBDT model channel must be one of {CHANNEL_ORDER}; got {model.channel!r}."
        )
    if model.feature_contract_version != FEATURE_CONTRACT_VERSION:
        raise ValueError(
            f"GBDT model feature contract version must be {FEATURE_CONTRACT_VERSION!r}; "
            f"got {model.feature_contract_version!r}."
        )
    if model.tree_structure_version != TREE_STRUCTURE_VERSION:
        raise ValueError(
            f"GBDT model tree structure version must be {TREE_STRUCTURE_VERSION!r}; "
            f"got {model.tree_structure_version!r}."
        )
    if model.threshold_fractional_bits != THRESHOLD_FRACTIONAL_BITS:
        raise ValueError(
            f"GBDT model threshold fractional bits must be {THRESHOLD_FRACTIONAL_BITS}; "
            f"got {model.threshold_fractional_bits!r}."
        )
    if model.leaf_fractional_bits != Q8_FRACTIONAL_BITS:
        raise ValueError(
            f"GBDT model leaf fractional bits must be {Q8_FRACTIONAL_BITS}; "
            f"got {model.leaf_fractional_bits!r}."
        )
    if isinstance(model.baseline_q8, bool) or not isinstance(model.baseline_q8, (int, np.integer)):
        raise TypeError(
            "GBDT model baseline_q8 must be a signed int32 scalar; "
            f"got {type(model.baseline_q8).__name__}."
        )
    baseline_value = int(model.baseline_q8)
    if baseline_value < _INT32_MIN or baseline_value > _INT32_MAX:
        raise ValueError("GBDT model baseline_q8 must fit in signed int32.")
    if not isinstance(model.baseline_q8, np.int32):
        object.__setattr__(model, "baseline_q8", np.int32(baseline_value))
    if not isinstance(model.trees, tuple) or len(model.trees) == 0:
        raise ValueError("GBDT model must contain at least one quantized tree.")
    feature_count = len(feature_names(_CHANNEL_INDEX[model.channel]))
    for tree in model.trees:
        if not isinstance(tree, GBDTTree):
            raise TypeError(
                f"GBDT model trees must be GBDTTree instances; got {type(tree).__name__}."
            )
        internal = ~tree.is_leaf
        if bool(np.any(tree.feature_index[internal] >= feature_count)):
            raise ValueError(
                f"GBDT tree feature index exceeds the {feature_count} features of "
                f"channel {model.channel!r}."
            )


__all__ = [
    "LEAF_STRUCTURE_VERSION",
    "PREDICTOR_ID",
    "Q8_FRACTIONAL_BITS",
    "Q8_STORAGE_BITS",
    "QUANTIZATION_FORMAT",
    "THRESHOLD_FORMAT",
    "THRESHOLD_FRACTIONAL_BITS",
    "THRESHOLD_STORAGE_BITS",
    "THRESHOLD_STRUCTURE_VERSION",
    "TREE_STRUCTURE_VERSION",
    "GBDTChannelModel",
    "GBDTPredictor",
    "GBDTTree",
    "create_gbdt_predictor",
]
