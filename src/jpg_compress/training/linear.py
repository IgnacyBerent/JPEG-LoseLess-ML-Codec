"""Training, fitting, quantization and bundle export for the linear predictor.

Implements the exhaustive linear/ridge configuration grid and in-sample fitting
protocol of C-ADR-0005 and P-ADR-0002, the signed Q16.16 weight/bias
quantization of C-ADR-0004, joblib per-channel artifact bundles and metadata of
C-ADR-0006, P-ADR-0001 and P-ADR-0005, the shared causal feature/target
contract of P-ADR-0006, and validation evaluation under the shared context
model of E-ADR-0004. This training-only module is never imported by deployed
prediction paths; inference receives the resulting quantized integer models.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import Final

import numpy as np
from sklearn.cluster import KMeans  # type: ignore[import-untyped]
from sklearn.linear_model import Ridge  # type: ignore[import-untyped]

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
from jpg_compress.predictors.linear import (
    CONTEXT_CONTRACT_VERSION,
    CONTEXT_QUANTIZED_GRADIENTS,
    GRADIENT_DEAD_ZONE,
    LINEAR_CONTEXT_COUNTS,
    LINEAR_CONTEXT_MODES,
    Q16_FRACTIONAL_BITS,
    Q16_STORAGE_BITS,
    QUANTIZATION_FORMAT,
    LinearChannelModel,
    assign_context_batch,
)
from jpg_compress.predictors.registry import LINEAR_ID
from jpg_compress.utils.fixedpoint import quantize_rational_q
from jpg_compress.utils.pixels import CHANNEL_ORDER

TRAINING_SEED: Final = 42
KMEANS_MAX_ITER: Final = 100
IRLS_ITERATIONS: Final = 10
IRLS_EPSILON: Final = 1e-3
RIDGE_ALPHAS: Final[tuple[float, ...]] = (1e-6, 1e-3, 1e-1, 1.0, 10.0)
LOSS_L2_RIDGE: Final = "l2_ridge"
LOSS_IRLS_L1: Final = "irls_l1"
LINEAR_LOSSES: Final[tuple[str, str]] = (LOSS_L2_RIDGE, LOSS_IRLS_L1)
QUANTIZATION_METADATA_FORMAT: Final = QUANTIZATION_FORMAT

_CHANNEL_INDEX: Final[Mapping[str, int]] = {"G": 0, "R": 1, "B": 2}
_REQUIRED_LIBRARIES: Final[tuple[str, ...]] = ("joblib", "numpy", "scikit-learn")
_MATRIX_DIMENSIONS: Final = 2


@dataclass(frozen=True, slots=True)
class LinearConfig:
    """One point of the exhaustive linear/ridge configuration grid.

    Attributes:
        context_mode: ``quantized_gradients`` or ``kmeans``.
        context_count: Number of contexts ``K`` (grid ``4, 8, 16, 32``).
        alpha: Ridge regularization strength (grid `1e-6..10`).
        loss: ``l2_ridge`` or ``irls_l1``.
        seed: Deterministic seed for K-means and fit sampling.
        irls_iterations: Reweighting iterations for the IRLS L1 objective.
        irls_epsilon: Positive residual floor for IRLS weights.
    """

    context_mode: str
    context_count: int
    alpha: float
    loss: str
    seed: int = TRAINING_SEED
    irls_iterations: int = IRLS_ITERATIONS
    irls_epsilon: float = IRLS_EPSILON

    def __post_init__(self) -> None:
        if self.context_mode not in LINEAR_CONTEXT_MODES:
            raise ValueError(
                f"Unsupported context mode {self.context_mode!r}; expected one of "
                f"{LINEAR_CONTEXT_MODES}."
            )
        if (
            isinstance(self.context_count, bool)
            or not isinstance(self.context_count, int)
            or self.context_count <= 0
        ):
            raise ValueError(f"Context count must be positive; got {self.context_count!r}.")
        if not math.isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError(f"Ridge alpha must be finite and positive; got {self.alpha!r}.")
        if self.loss not in LINEAR_LOSSES:
            raise ValueError(f"Unsupported loss {self.loss!r}; expected one of {LINEAR_LOSSES}.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"Seed must be an integer; got {self.seed!r}.")
        if (
            isinstance(self.irls_iterations, bool)
            or not isinstance(self.irls_iterations, int)
            or self.irls_iterations <= 0
        ):
            raise ValueError(f"IRLS iterations must be positive; got {self.irls_iterations!r}.")
        if not math.isfinite(self.irls_epsilon) or self.irls_epsilon <= 0.0:
            raise ValueError(
                f"IRLS epsilon must be finite and positive; got {self.irls_epsilon!r}."
            )

    def as_metadata(self) -> dict[str, object]:
        """Return the deterministic JSON-serializable hyperparameter mapping."""
        return {
            "context_construction": self.context_mode,
            "context_count": self.context_count,
            "alpha": self.alpha,
            "loss": self.loss,
            "seed": self.seed,
            "irls_iterations": self.irls_iterations,
            "irls_epsilon": self.irls_epsilon,
        }


@dataclass(frozen=True, slots=True)
class LinearChannelFit:
    """Deployable quantized channel model plus its fit metadata."""

    model: LinearChannelModel
    metadata: dict[str, object]


@dataclass(frozen=True, slots=True)
class LinearBundleProvenance:
    """Caller-supplied provenance fields written into T-0012 bundle metadata."""

    dataset_files: tuple[str, ...] = ()
    seed: int = TRAINING_SEED
    split: Mapping[str, object] = field(default_factory=dict)
    tuning: Mapping[str, object] = field(default_factory=dict)
    architecture: Mapping[str, object] = field(default_factory=dict)


def enumerate_linear_configs(seed: int = TRAINING_SEED) -> tuple[LinearConfig, ...]:
    """Enumerate all 80 exhaustive linear/ridge grid configurations."""
    return tuple(
        LinearConfig(
            context_mode=context_mode,
            context_count=context_count,
            alpha=alpha,
            loss=loss,
            seed=seed,
        )
        for context_mode in LINEAR_CONTEXT_MODES
        for context_count in LINEAR_CONTEXT_COUNTS
        for alpha in RIDGE_ALPHAS
        for loss in LINEAR_LOSSES
    )


def linear_quantization_metadata() -> dict[str, object]:
    """Return the normative Q16.16 quantization description for metadata."""
    return {
        "format": QUANTIZATION_METADATA_FORMAT,
        "fractional_bits": Q16_FRACTIONAL_BITS,
        "storage_bits": Q16_STORAGE_BITS,
        "weights_dtype": "int32",
        "bias_dtype": "int32",
        "accumulator": "int64",
        "rounding": "round-half-away-from-zero",
        "saturation": "signed_int32",
    }


def quantize_q16(value: float) -> int:
    """Quantize one real value to signed Q16.16 stored as ``int32``.

    Rounding uses exact rational half-away-from-zero via
    :func:`quantize_rational_q`; values whose scaled magnitude exceeds the
    signed ``int32`` range saturate to ``-2**31`` or ``2**31 - 1`` per
    C-ADR-0004.
    """
    if not math.isfinite(value):
        raise ValueError(f"Cannot quantize non-finite value {value!r} to Q16.16.")
    numerator, denominator = value.as_integer_ratio()
    return int(
        quantize_rational_q(
            numerator,
            denominator,
            Q16_FRACTIONAL_BITS,
            bits=Q16_STORAGE_BITS,
        )
    )


def fit_linear_channel(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    channel: str,
    config: LinearConfig,
) -> LinearChannelFit:
    """Fit one deterministic quantized per-channel linear/ridge model.

    Args:
        features: Integer causal feature rows of shape ``(N, feature_count)``
            matching the shared feature contract for ``channel``.
        targets: Shared MED-residual targets of shape ``(N,)``.
        channel: Channel name ``G``, ``R`` or ``B``.
        config: Exhaustive-grid configuration for context construction, loss
            and ridge regularization.

    Returns:
        The deployable quantized channel model and fit metadata.

    Raises:
        ValueError: If inputs are malformed, empty or produce non-finite
            coefficients.
        TypeError: If arrays do not use integer dtypes.
    """
    if channel not in CHANNEL_ORDER:
        raise ValueError(f"Unsupported channel {channel!r}; expected one of {CHANNEL_ORDER}.")
    feature_data = _validate_feature_matrix(features, len(feature_names(_CHANNEL_INDEX[channel])))
    target_data = _validate_target_vector(targets, int(feature_data.shape[0]))
    centers, gradient_dead_zone = _fit_context_parameters(feature_data, config)
    contexts = assign_context_batch(
        feature_data,
        context_mode=config.context_mode,
        context_count=config.context_count,
        centers=centers,
        gradient_dead_zone=gradient_dead_zone,
    )
    weights_float, bias_float = _fit_context_regressions(
        feature_data, target_data, contexts, config
    )
    weights_q16 = _quantize_q16_array(weights_float)
    bias_q16 = _quantize_q16_array(bias_float)
    model = LinearChannelModel(
        channel=channel,
        context_mode=config.context_mode,
        context_count=config.context_count,
        weights_q16=weights_q16,
        bias_q16=bias_q16,
        centers=centers,
        gradient_dead_zone=gradient_dead_zone,
        fractional_bits=Q16_FRACTIONAL_BITS,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
        context_contract_version=CONTEXT_CONTRACT_VERSION,
    )
    context_counts = np.bincount(contexts, minlength=config.context_count)
    metadata: dict[str, object] = {
        "channel": channel,
        "predictor": LINEAR_ID,
        "selected_hyperparameters": config.as_metadata(),
        "quantization": linear_quantization_metadata(),
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "context_contract_version": CONTEXT_CONTRACT_VERSION,
        "sample_count": int(target_data.shape[0]),
        "context_sample_counts": [int(count) for count in context_counts],
    }
    return LinearChannelFit(model=model, metadata=metadata)


def save_linear_bundle(
    models_root: Path,
    channel_models: Mapping[str, LinearChannelModel],
    *,
    version: str = DEFAULT_VERSION,
    provenance: LinearBundleProvenance | None = None,
) -> ModelBundleMetadataSchema:
    """Write G/R/B joblib artifacts and validated ``metadata.json`` via T-0012.

    Args:
        models_root: Root directory under which ``linear/<version>/`` is created.
        channel_models: Mapping containing exactly ``G``, ``R`` and ``B``
            quantized channel models.
        version: Safe bundle version path component, default ``v1``.
        provenance: Optional dataset, split, tuning and architecture metadata.

    Returns:
        The validated bundle metadata written next to the channel artifacts.

    Raises:
        ValueError: If the model mapping is incomplete or metadata is invalid.
    """
    _validate_channel_models(channel_models)
    details = provenance if provenance is not None else LinearBundleProvenance()
    bundle_dir = bundle_directory(models_root, LINEAR_ID, version)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for channel in CHANNEL_ORDER:
        save_channel_artifact(bundle_dir, channel, LINEAR_ID, channel_models[channel])
    channel_entries: dict[str, dict[str, str]] = {}
    for channel in CHANNEL_ORDER:
        artifact_path = channel_path(bundle_dir, channel, LINEAR_ID)
        channel_entries[channel] = {
            "filename": channel_filename(channel, LINEAR_ID),
            "sha256": sha256_file(artifact_path),
        }
    bundle_hash = compute_bundle_hash(
        method=LINEAR_ID,
        version=version,
        schema_version=SCHEMA_VERSION,
        channels=channel_entries,
    )
    architecture = _bundle_architecture(channel_models, details.architecture)
    metadata_mapping: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "predictor": LINEAR_ID,
        "version": version,
        "channels": channel_entries,
        "bundle_hash": bundle_hash,
        "libraries": _installed_library_versions(),
        "dataset_files": list(details.dataset_files),
        "seed": details.seed,
        "split": dict(details.split),
        "tuning": dict(details.tuning),
        "quantization": linear_quantization_metadata(),
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "architecture": architecture,
    }
    metadata = validate_metadata(metadata_mapping)
    write_bundle_metadata(bundle_dir, metadata)
    return metadata


def _validate_feature_matrix(features: np.ndarray, feature_count: int) -> np.ndarray:
    if not isinstance(features, np.ndarray):
        raise TypeError(f"features must be a numpy.ndarray; got {type(features).__name__}.")
    if features.ndim != _MATRIX_DIMENSIONS:
        raise ValueError(f"features must be 2-D; got {features.ndim} dimensions.")
    if not np.issubdtype(features.dtype, np.integer):
        raise TypeError(f"features must have an integer dtype; got {features.dtype}.")
    if features.shape[0] == 0:
        raise ValueError("Linear training requires at least one sample.")
    if features.shape[1] != feature_count:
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


def _fit_context_parameters(
    features: np.ndarray,
    config: LinearConfig,
) -> tuple[np.ndarray | None, int]:
    if config.context_mode == CONTEXT_QUANTIZED_GRADIENTS:
        return None, GRADIENT_DEAD_ZONE
    sample_count = int(features.shape[0])
    if sample_count < config.context_count:
        # Degenerate tiny-sample case: cycle provided samples as deterministic centers.
        repeats = (config.context_count + sample_count - 1) // sample_count
        tiled = np.tile(features, (repeats, 1))[: config.context_count]
        return np.asarray(tiled, dtype=np.int64), GRADIENT_DEAD_ZONE
    kmeans = KMeans(
        n_clusters=config.context_count,
        init="k-means++",
        n_init=1,
        max_iter=KMEANS_MAX_ITER,
        random_state=config.seed,
        algorithm="lloyd",
    )
    kmeans.fit(np.asarray(features, dtype=np.float64))
    raw_centers = np.asarray(kmeans.cluster_centers_, dtype=np.float64)
    if not bool(np.all(np.isfinite(raw_centers))):
        raise ValueError("K-means produced non-finite context centers.")
    rounded = np.where(
        raw_centers >= 0.0,
        np.floor(raw_centers + 0.5),
        np.ceil(raw_centers - 0.5),
    )
    return np.asarray(rounded, dtype=np.int64), GRADIENT_DEAD_ZONE


def _fit_context_regressions(
    features: np.ndarray,
    targets: np.ndarray,
    contexts: np.ndarray,
    config: LinearConfig,
) -> tuple[np.ndarray, np.ndarray]:
    feature_count = int(features.shape[1])
    weights = np.zeros((config.context_count, feature_count), dtype=np.float64)
    bias = np.zeros(config.context_count, dtype=np.float64)
    for context in range(config.context_count):
        mask = contexts == context
        if not bool(np.any(mask)):
            continue
        context_features = np.asarray(features[mask], dtype=np.float64)
        context_targets = np.asarray(targets[mask], dtype=np.float64)
        if config.loss == LOSS_L2_RIDGE:
            coefficients, intercept = _fit_ridge(
                context_features,
                context_targets,
                alpha=config.alpha,
            )
        else:
            coefficients, intercept = _fit_irls_l1(
                context_features,
                context_targets,
                config=config,
            )
        if not bool(np.all(np.isfinite(coefficients))) or not math.isfinite(intercept):
            raise ValueError(
                f"Non-finite linear coefficients fitted for context {context} in channel model."
            )
        weights[context] = coefficients
        bias[context] = intercept
    return weights, bias


def _fit_ridge(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    alpha: float,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    model = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
    model.fit(features, targets, sample_weight=sample_weight)
    coefficients = np.asarray(model.coef_, dtype=np.float64)
    intercept = float(model.intercept_)
    return coefficients, intercept


def _fit_irls_l1(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    config: LinearConfig,
) -> tuple[np.ndarray, float]:
    weights = np.ones(targets.shape[0], dtype=np.float64)
    coefficients = np.zeros(features.shape[1], dtype=np.float64)
    intercept = 0.0
    for _iteration in range(config.irls_iterations):
        coefficients, intercept = _fit_ridge(
            features,
            targets,
            alpha=config.alpha,
            sample_weight=weights,
        )
        predicted = features @ coefficients + intercept
        residual = targets - predicted
        # IRLS replaces |r| with a weighted squared residual; the epsilon floor bounds weights.
        weights = 1.0 / np.maximum(np.abs(residual), config.irls_epsilon)
    return coefficients, intercept


def _quantize_q16_array(values: np.ndarray) -> np.ndarray:
    source = np.asarray(values, dtype=np.float64)
    quantized = np.empty(source.shape, dtype=np.int32)
    source_flat = source.reshape(-1)
    quantized_flat = quantized.reshape(-1)
    for index in range(source_flat.shape[0]):
        quantized_flat[index] = quantize_q16(float(source_flat[index]))
    return quantized


def _validate_channel_models(channel_models: Mapping[str, LinearChannelModel]) -> None:
    if not isinstance(channel_models, Mapping):
        raise TypeError("channel_models must be a mapping of G/R/B channel models.")
    if set(channel_models) != set(CHANNEL_ORDER):
        raise ValueError("channel_models must contain exactly channels G, R and B.")
    for channel in CHANNEL_ORDER:
        model = channel_models[channel]
        if not isinstance(model, LinearChannelModel):
            raise TypeError(
                f"Channel {channel!r} model must be a LinearChannelModel; "
                f"got {type(model).__name__}."
            )
        if model.channel != channel:
            raise ValueError(
                f"Channel {channel!r} mapping contains a model for channel {model.channel!r}."
            )


def _bundle_architecture(
    channel_models: Mapping[str, LinearChannelModel],
    overrides: Mapping[str, object],
) -> dict[str, object]:
    architecture = dict(overrides)
    channel_details = {
        channel: {
            "context_mode": channel_models[channel].context_mode,
            "context_count": channel_models[channel].context_count,
            "feature_count": len(feature_names(_CHANNEL_INDEX[channel])),
            "feature_contract_version": channel_models[channel].feature_contract_version,
            "context_contract_version": channel_models[channel].context_contract_version,
        }
        for channel in CHANNEL_ORDER
    }
    architecture.setdefault("type", LINEAR_ID)
    architecture.setdefault("feature_contract_version", FEATURE_CONTRACT_VERSION)
    architecture.setdefault("context_contract_version", CONTEXT_CONTRACT_VERSION)
    architecture.setdefault("channels", channel_details)
    return architecture


def _installed_library_versions() -> dict[str, str]:
    return {name: installed_version(name) for name in _REQUIRED_LIBRARIES}


__all__ = [
    "IRLS_EPSILON",
    "IRLS_ITERATIONS",
    "KMEANS_MAX_ITER",
    "LINEAR_LOSSES",
    "LOSS_IRLS_L1",
    "LOSS_L2_RIDGE",
    "QUANTIZATION_METADATA_FORMAT",
    "RIDGE_ALPHAS",
    "TRAINING_SEED",
    "LinearBundleProvenance",
    "LinearChannelFit",
    "LinearConfig",
    "enumerate_linear_configs",
    "fit_linear_channel",
    "linear_quantization_metadata",
    "quantize_q16",
    "save_linear_bundle",
]
