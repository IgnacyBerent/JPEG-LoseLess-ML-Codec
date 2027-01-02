"""Training, extraction, quantization and bundle export for the GBDT predictor.

Implements the exhaustive gradient-boosted tree configuration grid and
in-sample fitting protocol of C-ADR-0005 and P-ADR-0003, quantized tree
threshold/leaf extraction and signed Q8 leaf/baseline quantization of
C-ADR-0004, joblib per-channel artifact bundles and metadata of C-ADR-0006,
P-ADR-0001 and P-ADR-0005, the shared causal feature/target contract of
P-ADR-0006, the causal channel order of C-ADR-0002 and the shared evaluation
context of E-ADR-0004 and P-ADR-0002. This training-only module is never
imported by deployed prediction paths; inference receives the resulting
quantized integer tree ensembles.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import Final

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor  # type: ignore[import-untyped]

from jpg_compress.contracts import ModelBundleMetadataSchema
from jpg_compress.format.artifacts import (
    DEFAULT_VERSION,
    SCHEMA_VERSION,
    bundle_directory,
    channel_filename,
    channel_path,
    compute_bundle_hash,
    save_channel_artifact,
    sha256_file,
    validate_metadata,
    write_bundle_metadata,
)
from jpg_compress.predictors.features import FEATURE_CONTRACT_VERSION, feature_names
from jpg_compress.predictors.gbdt import (
    LEAF_STRUCTURE_VERSION,
    Q8_FRACTIONAL_BITS,
    Q8_STORAGE_BITS,
    QUANTIZATION_FORMAT,
    THRESHOLD_FORMAT,
    THRESHOLD_FRACTIONAL_BITS,
    THRESHOLD_STORAGE_BITS,
    THRESHOLD_STRUCTURE_VERSION,
    TREE_STRUCTURE_VERSION,
    GBDTChannelModel,
    GBDTTree,
)
from jpg_compress.predictors.registry import GBDT_ID
from jpg_compress.utils.fixedpoint import quantize_rational_q
from jpg_compress.utils.pixels import CHANNEL_ORDER

TRAINING_SEED: Final = 42
GBDT_MAX_BINS: Final = 255
GBDT_EARLY_STOPPING: Final = False
GBDT_RANDOM_STATE: Final = 42
GBDT_MIN_SAMPLES_LEAF: Final = 50

GBDT_LOSS_SQUARED_ERROR: Final = "squared_error"
GBDT_LOSS_ABSOLUTE_ERROR: Final = "absolute_error"
GBDT_LOSSES: Final[tuple[str, str]] = (GBDT_LOSS_SQUARED_ERROR, GBDT_LOSS_ABSOLUTE_ERROR)
GBDT_LEARNING_RATES: Final[tuple[float, ...]] = (0.05, 0.1)
GBDT_MAX_ITERS: Final[tuple[int, ...]] = (150, 300)
GBDT_MAX_LEAF_NODES_VALUES: Final[tuple[int, ...]] = (31, 63)
GBDT_L2_REGULARIZATIONS: Final[tuple[float, ...]] = (0.0, 0.1)
_MIN_MAX_BINS: Final = 2

QUANTIZATION_METADATA_FORMAT: Final = QUANTIZATION_FORMAT

_CHANNEL_INDEX: Final[Mapping[str, int]] = {"G": 0, "R": 1, "B": 2}
_REQUIRED_LIBRARIES: Final[tuple[str, ...]] = ("joblib", "numpy", "scikit-learn")
_REQUIRED_NODE_FIELDS: Final[tuple[str, ...]] = (
    "value",
    "feature_idx",
    "num_threshold",
    "left",
    "right",
    "is_leaf",
    "is_categorical",
)
_MATRIX_DIMENSIONS: Final = 2
_INT64_MIN: Final = -(1 << 63)
_INT64_MAX: Final = (1 << 63) - 1


@dataclass(frozen=True, slots=True)
class GBDTConfig:
    """One point of the exhaustive 32-configuration GBDT grid.

    Fixed estimator settings are ``max_bins = 255``, ``early_stopping = False``
    and ``random_state = 42`` per P-ADR-0003; ``min_samples_leaf`` is fixed at
    ``50``. The remaining fields enumerate the 32 tuned combinations.
    """

    loss: str
    learning_rate: float
    max_iter: int
    max_leaf_nodes: int
    min_samples_leaf: int = GBDT_MIN_SAMPLES_LEAF
    l2_regularization: float = 0.0
    max_bins: int = GBDT_MAX_BINS
    early_stopping: bool = GBDT_EARLY_STOPPING
    random_state: int = GBDT_RANDOM_STATE

    def __post_init__(self) -> None:
        if self.loss not in GBDT_LOSSES:
            raise ValueError(f"Unsupported GBDT loss {self.loss!r}; expected one of {GBDT_LOSSES}.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(
                f"GBDT learning rate must be finite and positive; got {self.learning_rate!r}."
            )
        _require_positive_int(self.max_iter, "max_iter")
        _require_positive_int(self.max_leaf_nodes, "max_leaf_nodes")
        _require_positive_int(self.min_samples_leaf, "min_samples_leaf")
        if not math.isfinite(self.l2_regularization) or self.l2_regularization < 0.0:
            raise ValueError(
                "GBDT L2 regularization must be finite and non-negative; "
                f"got {self.l2_regularization!r}."
            )
        if (
            isinstance(self.max_bins, bool)
            or not isinstance(self.max_bins, int)
            or self.max_bins < _MIN_MAX_BINS
            or self.max_bins > GBDT_MAX_BINS
        ):
            raise ValueError(
                f"GBDT max_bins must be an integer in [2, {GBDT_MAX_BINS}]; got {self.max_bins!r}."
            )
        if not isinstance(self.early_stopping, bool):
            raise TypeError(
                f"GBDT early_stopping must be a boolean; got {type(self.early_stopping).__name__}."
            )
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, int):
            raise TypeError(
                f"GBDT random_state must be an integer; got {type(self.random_state).__name__}."
            )

    def as_metadata(self) -> dict[str, object]:
        """Return the deterministic JSON-serializable hyperparameter mapping."""
        return {
            "loss": self.loss,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "max_leaf_nodes": self.max_leaf_nodes,
            "min_samples_leaf": self.min_samples_leaf,
            "l2_regularization": self.l2_regularization,
            "max_bins": self.max_bins,
            "early_stopping": self.early_stopping,
            "random_state": self.random_state,
        }


@dataclass(frozen=True, slots=True)
class GBDTChannelFit:
    """Deployable quantized tree ensemble plus its fit metadata."""

    model: GBDTChannelModel
    metadata: dict[str, object]


@dataclass(frozen=True, slots=True)
class GBDTBundleProvenance:
    """Caller-supplied provenance fields written into T-0012 bundle metadata."""

    dataset_files: tuple[str, ...] = ()
    seed: int = TRAINING_SEED
    split: Mapping[str, object] = field(default_factory=dict)
    tuning: Mapping[str, object] = field(default_factory=dict)
    architecture: Mapping[str, object] = field(default_factory=dict)
    hyperparameters: Mapping[str, object] = field(default_factory=dict)


def enumerate_gbdt_configs() -> tuple[GBDTConfig, ...]:
    """Enumerate all 32 exhaustive GBDT grid configurations."""
    return tuple(
        GBDTConfig(
            loss=loss,
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=l2_regularization,
        )
        for loss in GBDT_LOSSES
        for learning_rate in GBDT_LEARNING_RATES
        for max_iter in GBDT_MAX_ITERS
        for max_leaf_nodes in GBDT_MAX_LEAF_NODES_VALUES
        for l2_regularization in GBDT_L2_REGULARIZATIONS
    )


def gbdt_fixed_settings() -> dict[str, object]:
    """Return the fixed GBDT estimator settings recorded in metadata."""
    return {
        "max_bins": GBDT_MAX_BINS,
        "early_stopping": GBDT_EARLY_STOPPING,
        "random_state": GBDT_RANDOM_STATE,
        "min_samples_leaf": GBDT_MIN_SAMPLES_LEAF,
    }


def gbdt_quantization_metadata() -> dict[str, object]:
    """Return the normative Q8/threshold quantization description for metadata."""
    return {
        "format": QUANTIZATION_METADATA_FORMAT,
        "fractional_bits": Q8_FRACTIONAL_BITS,
        "storage_bits": Q8_STORAGE_BITS,
        "leaf_dtype": "int32",
        "baseline_dtype": "int32",
        "baseline_fractional_bits": Q8_FRACTIONAL_BITS,
        "accumulator": "int64",
        "rounding": "round-half-away-from-zero",
        "saturation": "signed_int32",
        "prediction_rounding": "round-half-away-from-zero",
        "threshold_format": THRESHOLD_FORMAT,
        "threshold_fractional_bits": THRESHOLD_FRACTIONAL_BITS,
        "threshold_storage_bits": THRESHOLD_STORAGE_BITS,
        "threshold_rounding": "floor_toward_negative_infinity",
        "threshold_comparison": "left when (feature << 16) <= threshold_q16",
        "tie_behavior": "left",
        "threshold_structure_version": THRESHOLD_STRUCTURE_VERSION,
        "leaf_structure_version": LEAF_STRUCTURE_VERSION,
    }


def quantize_q8(value: float) -> int:
    """Quantize one real value to signed Q8 fixed point stored as ``int32``.

    Rounding uses exact rational half-away-from-zero via
    :func:`quantize_rational_q`; values whose scaled magnitude exceeds the
    signed ``int32`` range saturate to ``-2**31`` or ``2**31 - 1`` per
    C-ADR-0004.
    """
    if not math.isfinite(value):
        raise ValueError(f"Cannot quantize non-finite value {value!r} to Q8.")
    numerator, denominator = value.as_integer_ratio()
    return int(
        quantize_rational_q(
            numerator,
            denominator,
            Q8_FRACTIONAL_BITS,
            bits=Q8_STORAGE_BITS,
        )
    )


def quantize_threshold_q16(value: float) -> int:
    """Quantize one real threshold to signed Q16.16 by flooring.

    The floor is exact on the threshold's binary rational value and preserves
    ``feature <= threshold`` exactly for every integer feature when comparing
    ``(feature << 16) <= threshold_q16`` (C-ADR-0004).
    """
    if not math.isfinite(value):
        raise ValueError(f"Cannot quantize non-finite threshold {value!r} to Q16.16.")
    numerator, denominator = value.as_integer_ratio()
    # Floor toward negative infinity; features are integers so this is exact.
    scaled = (numerator * (1 << THRESHOLD_FRACTIONAL_BITS)) // denominator
    if scaled < _INT64_MIN or scaled > _INT64_MAX:
        raise OverflowError(f"Quantized threshold {scaled} is outside signed int64 range.")
    return scaled


def build_gbdt_estimator(config: GBDTConfig) -> HistGradientBoostingRegressor:
    """Build the fixed-settings scikit-learn estimator for ``config``."""
    if not isinstance(config, GBDTConfig):
        raise TypeError(f"config must be a GBDTConfig; got {type(config).__name__}.")
    return HistGradientBoostingRegressor(
        loss=config.loss,
        learning_rate=config.learning_rate,
        max_iter=config.max_iter,
        max_leaf_nodes=config.max_leaf_nodes,
        min_samples_leaf=config.min_samples_leaf,
        l2_regularization=config.l2_regularization,
        max_bins=config.max_bins,
        early_stopping=config.early_stopping,
        random_state=config.random_state,
    )


def fit_gbdt_estimator(
    features: np.ndarray,
    targets: np.ndarray,
    config: GBDTConfig,
) -> HistGradientBoostingRegressor:
    """Fit a deterministic ``HistGradientBoostingRegressor`` on sampled data.

    Args:
        features: Integer feature rows of shape ``(N, feature_count)``.
        targets: Shared MED-residual targets of shape ``(N,)``.
        config: One exhaustive-grid configuration.

    Returns:
        The fitted scikit-learn estimator (raw training state, never a
        deployment artifact by itself).
    """
    feature_data = _validate_feature_matrix(features, feature_count=None)
    target_data = _validate_target_vector(targets, int(feature_data.shape[0]))
    return _fit_estimator(feature_data, target_data, config)


def extract_gbdt_trees(estimator: HistGradientBoostingRegressor) -> tuple[GBDTTree, ...]:
    """Extract every regression tree from a fitted sklearn GBDT estimator.

    Thresholds are converted to signed Q16.16 integers by flooring and leaf
    values to signed Q8 ``int32`` fixed point (P-ADR-0003, C-ADR-0004).
    """
    n_trees = getattr(estimator, "n_trees_per_iteration_", 1)
    if int(n_trees) != 1:
        raise ValueError(
            f"GBDT regressor extraction requires one tree per boosting iteration; got {n_trees!r}."
        )
    predictors = getattr(estimator, "_predictors", None)
    if not isinstance(predictors, Sequence) or isinstance(predictors, (str, bytes)):
        raise TypeError("Fitted GBDT estimator is missing its serialized tree predictors.")
    trees: list[GBDTTree] = []
    for iteration_trees in predictors:
        if (
            not isinstance(iteration_trees, Sequence)
            or isinstance(iteration_trees, (str, bytes))
            or len(iteration_trees) != 1
        ):
            raise ValueError(
                "GBDT regressor extraction requires exactly one tree per boosting iteration."
            )
        trees.append(_extract_tree(iteration_trees[0]))
    if not trees:
        raise ValueError("Fitted GBDT estimator contains no trees.")
    return tuple(trees)


def extract_gbdt_channel_model(
    estimator: HistGradientBoostingRegressor,
    *,
    channel: str,
) -> GBDTChannelModel:
    """Extract one deployable quantized per-channel model from a fitted estimator."""
    if channel not in CHANNEL_ORDER:
        raise ValueError(f"Unsupported channel {channel!r}; expected one of {CHANNEL_ORDER}.")
    baseline_q8 = _extract_baseline_q8(estimator)
    trees = extract_gbdt_trees(estimator)
    return GBDTChannelModel(
        channel=channel,
        baseline_q8=np.int32(baseline_q8),
        trees=trees,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
        tree_structure_version=TREE_STRUCTURE_VERSION,
        threshold_fractional_bits=THRESHOLD_FRACTIONAL_BITS,
        leaf_fractional_bits=Q8_FRACTIONAL_BITS,
    )


def fit_gbdt_channel(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    channel: str,
    config: GBDTConfig,
) -> GBDTChannelFit:
    """Fit, extract and quantize one deterministic per-channel GBDT model.

    Args:
        features: Integer causal feature rows of shape ``(N, feature_count)``
            matching the shared feature contract for ``channel``.
        targets: Shared MED-residual targets of shape ``(N,)``.
        channel: Channel name ``G``, ``R`` or ``B``.
        config: Exhaustive-grid configuration.

    Returns:
        The deployable quantized channel tree ensemble and fit metadata.

    Raises:
        ValueError: If inputs are malformed or empty.
        TypeError: If arrays do not use integer dtypes or config is invalid.
    """
    if channel not in CHANNEL_ORDER:
        raise ValueError(f"Unsupported channel {channel!r}; expected one of {CHANNEL_ORDER}.")
    feature_data = _validate_feature_matrix(
        features,
        feature_count=len(feature_names(_CHANNEL_INDEX[channel])),
    )
    target_data = _validate_target_vector(targets, int(feature_data.shape[0]))
    estimator = _fit_estimator(feature_data, target_data, config)
    model = extract_gbdt_channel_model(estimator, channel=channel)
    node_counts = [int(tree.is_leaf.shape[0]) for tree in model.trees]
    leaf_counts = [int(np.count_nonzero(tree.is_leaf)) for tree in model.trees]
    metadata: dict[str, object] = {
        "channel": channel,
        "predictor": GBDT_ID,
        "selected_hyperparameters": config.as_metadata(),
        "fixed_settings": gbdt_fixed_settings(),
        "quantization": gbdt_quantization_metadata(),
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "tree_structure_version": TREE_STRUCTURE_VERSION,
        "threshold_structure_version": THRESHOLD_STRUCTURE_VERSION,
        "leaf_structure_version": LEAF_STRUCTURE_VERSION,
        "sample_count": int(target_data.shape[0]),
        "tree_count": len(model.trees),
        "node_count": sum(node_counts),
        "leaf_count": sum(leaf_counts),
        "baseline_q8": int(model.baseline_q8),
    }
    return GBDTChannelFit(model=model, metadata=metadata)


def save_gbdt_bundle(
    models_root: Path,
    channel_models: Mapping[str, GBDTChannelModel],
    *,
    version: str = DEFAULT_VERSION,
    provenance: GBDTBundleProvenance | None = None,
) -> ModelBundleMetadataSchema:
    """Write G/R/B joblib artifacts and validated ``metadata.json`` via T-0012.

    Args:
        models_root: Root directory under which ``gbdt/<version>/`` is created.
        channel_models: Mapping containing exactly ``G``, ``R`` and ``B``
            quantized channel tree ensembles.
        version: Safe bundle version path component, default ``v1``.
        provenance: Optional dataset, split, tuning and architecture metadata.

    Returns:
        The validated bundle metadata written next to the channel artifacts.

    Raises:
        ValueError: If the model mapping is incomplete or metadata is invalid.
    """
    _validate_channel_models(channel_models)
    details = provenance if provenance is not None else GBDTBundleProvenance()
    bundle_dir = bundle_directory(models_root, GBDT_ID, version)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for channel in CHANNEL_ORDER:
        save_channel_artifact(bundle_dir, channel, GBDT_ID, channel_models[channel])
    channel_entries: dict[str, dict[str, str]] = {}
    for channel in CHANNEL_ORDER:
        artifact_path = channel_path(bundle_dir, channel, GBDT_ID)
        channel_entries[channel] = {
            "filename": channel_filename(channel, GBDT_ID),
            "sha256": sha256_file(artifact_path),
        }
    bundle_hash = compute_bundle_hash(
        method=GBDT_ID,
        version=version,
        schema_version=SCHEMA_VERSION,
        channels=channel_entries,
    )
    architecture = _bundle_architecture(channel_models, details)
    metadata_mapping: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "predictor": GBDT_ID,
        "version": version,
        "channels": channel_entries,
        "bundle_hash": bundle_hash,
        "libraries": _installed_library_versions(),
        "dataset_files": list(details.dataset_files),
        "seed": details.seed,
        "split": dict(details.split),
        "tuning": dict(details.tuning),
        "quantization": gbdt_quantization_metadata(),
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "architecture": architecture,
    }
    metadata = validate_metadata(metadata_mapping)
    write_bundle_metadata(bundle_dir, metadata)
    return metadata


def _fit_estimator(
    feature_data: np.ndarray,
    target_data: np.ndarray,
    config: GBDTConfig,
) -> HistGradientBoostingRegressor:
    if not isinstance(config, GBDTConfig):
        raise TypeError(f"config must be a GBDTConfig; got {type(config).__name__}.")
    estimator = build_gbdt_estimator(config)
    estimator.fit(
        np.asarray(feature_data, dtype=np.float64),
        np.asarray(target_data, dtype=np.float64),
    )
    return estimator


def _extract_baseline_q8(estimator: HistGradientBoostingRegressor) -> int:
    raw = getattr(estimator, "_baseline_prediction", None)
    if raw is None:
        raise ValueError("Fitted GBDT estimator is missing its initial prediction.")
    baseline = np.asarray(raw, dtype=np.float64).reshape(-1)
    if baseline.size != 1:
        raise ValueError(
            f"GBDT regressor initial prediction must contain exactly one value; got {baseline.size}."
        )
    return quantize_q8(float(baseline[0]))


def _extract_tree(tree_predictor: object) -> GBDTTree:
    nodes = getattr(tree_predictor, "nodes", None)
    if not isinstance(nodes, np.ndarray) or nodes.ndim != 1 or nodes.shape[0] == 0:
        raise ValueError("Fitted GBDT tree predictor is missing a non-empty node table.")
    field_names = set(nodes.dtype.names or ())
    missing = [name for name in _REQUIRED_NODE_FIELDS if name not in field_names]
    if missing:
        raise ValueError(f"Fitted GBDT node table is missing fields: {', '.join(missing)}.")
    node_count = int(nodes.shape[0])
    feature_index = np.zeros(node_count, dtype=np.int32)
    threshold_q16 = np.zeros(node_count, dtype=np.int64)
    left_child = np.zeros(node_count, dtype=np.int32)
    right_child = np.zeros(node_count, dtype=np.int32)
    leaf_value_q8 = np.zeros(node_count, dtype=np.int32)
    is_leaf_array = np.zeros(node_count, dtype=np.bool_)
    for index in range(node_count):
        node = nodes[index]
        is_leaf = bool(int(node["is_leaf"]))
        is_leaf_array[index] = is_leaf
        if is_leaf:
            leaf_value_q8[index] = np.int32(quantize_q8(float(node["value"])))
            continue
        if int(node["is_categorical"]) != 0:
            raise ValueError("GBDT extraction does not support categorical splits.")
        feature = int(node["feature_idx"])
        if feature < 0:
            raise ValueError("GBDT internal node has a negative feature index.")
        feature_index[index] = np.int32(feature)
        threshold_q16[index] = np.int64(quantize_threshold_q16(float(node["num_threshold"])))
        left_child[index] = np.int32(int(node["left"]))
        right_child[index] = np.int32(int(node["right"]))
    return GBDTTree(
        feature_index=feature_index,
        threshold_q16=threshold_q16,
        left_child=left_child,
        right_child=right_child,
        leaf_value_q8=leaf_value_q8,
        is_leaf=is_leaf_array,
    )


def _validate_feature_matrix(features: np.ndarray, *, feature_count: int | None) -> np.ndarray:
    if not isinstance(features, np.ndarray):
        raise TypeError(f"features must be a numpy.ndarray; got {type(features).__name__}.")
    if features.ndim != _MATRIX_DIMENSIONS:
        raise ValueError(f"features must be 2-D; got {features.ndim} dimensions.")
    if not np.issubdtype(features.dtype, np.integer):
        raise TypeError(f"features must have an integer dtype; got {features.dtype}.")
    if features.shape[0] == 0:
        raise ValueError("GBDT training requires at least one sample.")
    if feature_count is not None and features.shape[1] != feature_count:
        raise ValueError(
            f"Feature matrix has {features.shape[1]} columns; expected {feature_count} "
            "for the selected channel."
        )
    return np.asarray(features, dtype=np.int64)


def _validate_target_vector(targets: np.ndarray, sample_count: int) -> np.ndarray:
    if not isinstance(targets, np.ndarray):
        raise TypeError(f"targets must be a numpy.ndarray; got {type(targets).__name__}.")
    if targets.ndim != 1:
        raise ValueError(f"targets must be 1-D; got {targets.ndim} dimensions.")
    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError(f"targets must have an integer dtype; got {targets.dtype}.")
    if targets.shape[0] != sample_count:
        raise ValueError(
            f"Target count {targets.shape[0]} does not match feature sample count {sample_count}."
        )
    return np.asarray(targets, dtype=np.int64)


def _validate_channel_models(channel_models: Mapping[str, GBDTChannelModel]) -> None:
    if not isinstance(channel_models, Mapping):
        raise TypeError("channel_models must be a mapping of G/R/B channel models.")
    if set(channel_models) != set(CHANNEL_ORDER):
        raise ValueError("channel_models must contain exactly channels G, R and B.")
    for channel in CHANNEL_ORDER:
        model = channel_models[channel]
        if not isinstance(model, GBDTChannelModel):
            raise TypeError(
                f"Channel {channel!r} model must be a GBDTChannelModel; got {type(model).__name__}."
            )
        if model.channel != channel:
            raise ValueError(
                f"Channel {channel!r} mapping contains a model for channel {model.channel!r}."
            )


def _bundle_architecture(
    channel_models: Mapping[str, GBDTChannelModel],
    details: GBDTBundleProvenance,
) -> dict[str, object]:
    architecture = dict(details.architecture)
    channel_details: dict[str, object] = {}
    for channel in CHANNEL_ORDER:
        model = channel_models[channel]
        node_count = sum(int(tree.is_leaf.shape[0]) for tree in model.trees)
        leaf_count = sum(int(np.count_nonzero(tree.is_leaf)) for tree in model.trees)
        channel_details[channel] = {
            "feature_count": len(feature_names(_CHANNEL_INDEX[channel])),
            "feature_contract_version": model.feature_contract_version,
            "tree_structure_version": model.tree_structure_version,
            "threshold_fractional_bits": model.threshold_fractional_bits,
            "leaf_fractional_bits": model.leaf_fractional_bits,
            "baseline_q8": int(model.baseline_q8),
            "tree_count": len(model.trees),
            "node_count": node_count,
            "leaf_count": leaf_count,
        }
    architecture.setdefault("type", GBDT_ID)
    architecture.setdefault("feature_contract_version", FEATURE_CONTRACT_VERSION)
    architecture.setdefault("tree_structure_version", TREE_STRUCTURE_VERSION)
    architecture.setdefault("threshold_structure_version", THRESHOLD_STRUCTURE_VERSION)
    architecture.setdefault("leaf_structure_version", LEAF_STRUCTURE_VERSION)
    architecture.setdefault("fixed_settings", gbdt_fixed_settings())
    architecture.setdefault("hyperparameters", dict(details.hyperparameters))
    architecture.setdefault("channels", channel_details)
    return architecture


def _installed_library_versions() -> dict[str, str]:
    return {name: installed_version(name) for name in _REQUIRED_LIBRARIES}


def _require_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"GBDT {name} must be a positive integer; got {value!r}.")


__all__ = [
    "GBDT_EARLY_STOPPING",
    "GBDT_L2_REGULARIZATIONS",
    "GBDT_LEARNING_RATES",
    "GBDT_LOSSES",
    "GBDT_LOSS_ABSOLUTE_ERROR",
    "GBDT_LOSS_SQUARED_ERROR",
    "GBDT_MAX_BINS",
    "GBDT_MAX_ITERS",
    "GBDT_MAX_LEAF_NODES_VALUES",
    "GBDT_MIN_SAMPLES_LEAF",
    "GBDT_RANDOM_STATE",
    "QUANTIZATION_METADATA_FORMAT",
    "TRAINING_SEED",
    "GBDTBundleProvenance",
    "GBDTChannelFit",
    "GBDTConfig",
    "build_gbdt_estimator",
    "enumerate_gbdt_configs",
    "extract_gbdt_channel_model",
    "extract_gbdt_trees",
    "fit_gbdt_channel",
    "fit_gbdt_estimator",
    "gbdt_fixed_settings",
    "gbdt_quantization_metadata",
    "quantize_q8",
    "quantize_threshold_q16",
    "save_gbdt_bundle",
]
