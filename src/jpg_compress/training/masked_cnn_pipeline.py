"""Masked CNN grid selection, validation hook and refit orchestration.

Implements the exhaustive 16-configuration masked CNN grid selection,
deterministic causal-patch sampling, deployment-quantized early-stopping hook,
validation conditional residual entropy/MAE metrics, int16 rational-scale
bundle metadata provenance and refit orchestration of C-ADR-0002, C-ADR-0004,
C-ADR-0005, C-ADR-0006, E-ADR-0004, P-ADR-0001, P-ADR-0002, P-ADR-0004,
P-ADR-0005 and P-ADR-0006. This training-only module is never imported by
deployed predictor, entropy, codec or format paths; PyTorch is reached only
through the lazy helper in the masked CNN training module.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from jpg_compress.contracts import ModelBundleMetadataSchema
from jpg_compress.entropy.context import (
    CONTEXT_COUNT,
    CONTEXT_MODEL_ID,
    compute_context_plane,
)
from jpg_compress.format.artifacts import (
    DEFAULT_VERSION,
    bundle_directory,
    validate_bundle,
)
from jpg_compress.predictors.features import extract_target_plane
from jpg_compress.predictors.masked_cnn import KERNEL_SIZE, MaskedCNNChannelModel
from jpg_compress.predictors.registry import MASKED_CNN_ID
from jpg_compress.training.dataset import DatasetImage, load_kodak_dataset
from jpg_compress.training.masked_cnn import (
    TRAINING_SEED,
    MaskedCNNBundleProvenance,
    MaskedCNNChannelFit,
    MaskedCNNConfig,
    ValidationMetricHook,
    enumerate_masked_cnn_configs,
    extract_masked_cnn_patches,
    fit_masked_cnn_channel,
    predict_masked_cnn_patches,
    require_torch,
    save_masked_cnn_bundle,
)
from jpg_compress.training.metrics import (
    ChannelValidationMetrics,
    ConfigSortKey,
    GridConfigResult,
    ValidationMetrics,
    conditional_residual_entropy,
    mean_absolute_error,
    select_best_grid_result,
)
from jpg_compress.training.pipeline import (
    build_sampling_metadata,
    build_split_metadata,
    build_tuning_metadata,
)
from jpg_compress.training.split import (
    MASKED_CNN_REFIT_RNG_DESCRIPTION,
    MASKED_CNN_REFIT_SAMPLING_RULE,
    MASKED_CNN_TRAIN_PATCHES_PER_EPOCH,
    MASKED_CNN_TUNING_RNG_DESCRIPTION,
    MASKED_CNN_TUNING_SAMPLING_RULE,
    MASKED_CNN_VALIDATION_PATCHES_PER_CHANNEL,
    MASKED_CNN_VALIDATION_RNG_DESCRIPTION,
    MASKED_CNN_VALIDATION_SAMPLING_RULE,
    ImagePixelSplit,
    build_dataset_splits,
    masked_cnn_training_sample_stream,
    masked_cnn_validation_sample_stream,
    sample_uniform_indices,
)
from jpg_compress.utils.pixels import CHANNEL_ORDER, DEFAULT_BIT_DEPTH

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class MaskedCNNChannelTuningData:
    """Sampled training/validation patches, targets and causal contexts per channel."""

    train_patches: np.ndarray
    train_targets: np.ndarray
    validation_patches: np.ndarray
    validation_targets: np.ndarray
    validation_actual: np.ndarray
    validation_contexts: np.ndarray


@dataclass(frozen=True, slots=True)
class MaskedCNNTrainingResult:
    """Outcome of one deterministic masked CNN selection/refit training run."""

    selected_config: MaskedCNNConfig
    validation_metrics: ValidationMetrics
    grid_results: tuple[GridConfigResult[MaskedCNNConfig], ...]
    metadata: ModelBundleMetadataSchema
    bundle_dir: Path
    models: MappingProxyType[str, MaskedCNNChannelModel]


@dataclass(frozen=True, slots=True)
class _ChannelPatchCache:
    patches: tuple[np.ndarray, ...]
    targets: tuple[np.ndarray, ...]
    actual: tuple[np.ndarray, ...]
    contexts: tuple[np.ndarray, ...]


def masked_cnn_config_sort_key(config: MaskedCNNConfig) -> ConfigSortKey:
    """Return the documented lexicographic final tie-break key for a config."""
    return (
        config.loss,
        config.layers,
        config.hidden_channels,
        config.learning_rate,
        config.optimizer,
        config.weight_decay,
        config.batch_size,
        config.train_examples_per_channel,
        config.validation_examples_per_channel,
        config.max_epochs,
        config.early_stopping_patience,
        config.gradient_clip_norm,
        config.seed,
    )


def masked_cnn_model_artifact_size_bytes(model: MaskedCNNChannelModel) -> int:
    """Return deterministic quantized artifact storage bytes for one channel."""
    return sum(int(layer.weights_q.nbytes) + int(layer.bias_q.nbytes) for layer in model.layers)


def masked_cnn_inference_cost(model: MaskedCNNChannelModel) -> float:
    """Return a deterministic lower-is-faster inference work estimate.

    Each layer contributes one multiply-accumulate per weight plus one
    accumulation per bias value per subpixel, using the quantized tensor sizes.
    """
    work = 0
    for layer in model.layers:
        work += int(layer.weights_q.size) + int(layer.bias_q.size)
    return float(work)


def run_masked_cnn_training(
    *,
    dataset_dir: Path = Path("dataset"),
    models_root: Path = Path("models"),
    version: str = DEFAULT_VERSION,
    seed: int = TRAINING_SEED,
    configs: Sequence[MaskedCNNConfig] | None = None,
    progress: ProgressCallback | None = None,
) -> MaskedCNNTrainingResult:
    """Run deterministic masked CNN training, selection, refit and export.

    Args:
        dataset_dir: Directory containing exactly the 24 Kodak PNG images.
        models_root: Root directory for ``masked_cnn/<version>/`` artifacts.
        version: Safe bundle version path component, default ``v1``.
        seed: Deterministic protocol seed; default and fixed protocol seed is
            ``42``.
        configs: Optional explicit configs for tiny synthetic tests; defaults
            to all 16 exhaustive grid configurations.
        progress: Optional callback receiving human-readable progress lines.

    Returns:
        Selected configuration, validation metrics, full grid results, written
        metadata and validated bundle directory.

    Raises:
        ImportError: If PyTorch / the optional ``models`` group is missing.
        TypeError: If options have invalid types.
        ValueError: If the dataset, configs or artifact metadata are invalid.
    """
    _validate_path(models_root, "models_root")
    bundle_directory(models_root, MASKED_CNN_ID, version)
    config_list = _resolve_configs(configs)
    require_torch()
    _emit(progress, f"Loading Kodak dataset from {dataset_dir}...")
    images = load_kodak_dataset(dataset_dir)
    _emit(progress, f"Loaded {len(images)} sorted dataset images.")
    splits = build_dataset_splits(
        [int(image.image.shape[0]) * int(image.image.shape[1]) for image in images],
        seed=seed,
    )
    _emit(progress, f"Built deterministic 90/10 per-image splits with seed {seed}.")

    channel_results = _evaluate_grid_channels(
        images,
        splits,
        config_list,
        seed=seed,
        progress=progress,
    )
    grid_results = _assemble_grid_results(config_list, channel_results)
    selected = select_best_grid_result(
        grid_results,
        config_key=masked_cnn_config_sort_key,
    )
    _emit(
        progress,
        "Selected masked_cnn configuration "
        f"{selected.config.as_metadata()} with validation entropy "
        f"{selected.validation_metrics.entropy:.6f} bits/subpixel and MAE "
        f"{selected.validation_metrics.mae:.6f}.",
    )

    final_models = _refit_final_models(
        images,
        selected.config,
        seed=seed,
        progress=progress,
    )
    provenance, sampling_metadata = _build_provenance(
        images,
        splits,
        selected,
        grid_results,
        seed=seed,
    )
    _emit(progress, f"Writing masked_cnn bundle to {models_root / MASKED_CNN_ID / version}...")
    save_masked_cnn_bundle(
        models_root,
        final_models,
        version=version,
        provenance=provenance,
    )
    bundle_dir = bundle_directory(models_root, MASKED_CNN_ID, version)
    metadata = validate_bundle(
        bundle_dir,
        expected_method=MASKED_CNN_ID,
        expected_version=version,
    )
    _emit(
        progress,
        f"Validated bundle {bundle_dir} (bundle hash {metadata.bundle_hash}, "
        f"sampling stages: {', '.join(sampling_metadata)}).",
    )
    return MaskedCNNTrainingResult(
        selected_config=selected.config,
        validation_metrics=selected.validation_metrics,
        grid_results=tuple(grid_results),
        metadata=metadata,
        bundle_dir=bundle_dir,
        models=MappingProxyType(final_models),
    )


def _resolve_configs(
    configs: Sequence[MaskedCNNConfig] | None,
) -> tuple[MaskedCNNConfig, ...]:
    if configs is None:
        return enumerate_masked_cnn_configs()
    if not isinstance(configs, Sequence) or isinstance(configs, (str, bytes)):
        raise TypeError("configs must be a sequence of MaskedCNNConfig values or None.")
    resolved = tuple(configs)
    if len(resolved) == 0:
        raise ValueError("Masked CNN training requires at least one grid configuration.")
    for config in resolved:
        if not isinstance(config, MaskedCNNConfig):
            raise TypeError(
                f"Grid configs must be MaskedCNNConfig instances; got {type(config).__name__}."
            )
    return resolved


def _evaluate_grid_channels(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    configs: Sequence[MaskedCNNConfig],
    *,
    seed: int,
    progress: ProgressCallback | None,
) -> dict[str, list[tuple[ChannelValidationMetrics, int, float]]]:
    results: dict[str, list[tuple[ChannelValidationMetrics, int, float]]] = {}
    for channel_index, channel_name in enumerate(CHANNEL_ORDER):
        _emit(progress, f"Preparing masked CNN patches for channel {channel_name}...")
        cache = _build_channel_patch_cache(images, channel_index)
        channel_entries: list[tuple[ChannelValidationMetrics, int, float]] = []
        for config_index, config in enumerate(configs):
            _emit(
                progress,
                f"Channel {channel_name}: evaluating masked CNN config "
                f"{config_index + 1}/{len(configs)}.",
            )
            data = _build_channel_data(
                splits,
                cache,
                channel_index,
                config,
                refit=False,
                seed=seed,
            )
            fit, metrics = _fit_and_evaluate_channel(channel_name, config, data)
            channel_entries.append(
                (
                    metrics,
                    masked_cnn_model_artifact_size_bytes(fit.model),
                    masked_cnn_inference_cost(fit.model),
                )
            )
        results[channel_name] = channel_entries
        _emit(progress, f"Finished validating masked CNN channel {channel_name}.")
    return results


def _assemble_grid_results(
    configs: Sequence[MaskedCNNConfig],
    channel_results: Mapping[str, list[tuple[ChannelValidationMetrics, int, float]]],
) -> list[GridConfigResult[MaskedCNNConfig]]:
    results: list[GridConfigResult[MaskedCNNConfig]] = []
    for config_index, config in enumerate(configs):
        channels = {
            channel_name: channel_results[channel_name][config_index][0]
            for channel_name in CHANNEL_ORDER
        }
        metrics = ValidationMetrics.from_channels(channels)
        artifact_size = sum(
            channel_results[channel_name][config_index][1] for channel_name in CHANNEL_ORDER
        )
        inference_cost = sum(
            channel_results[channel_name][config_index][2] for channel_name in CHANNEL_ORDER
        )
        results.append(
            GridConfigResult(
                config=config,
                validation_metrics=metrics,
                artifact_size_bytes=int(artifact_size),
                inference_cost=float(inference_cost),
            )
        )
    return results


def _build_channel_patch_cache(
    images: Sequence[DatasetImage],
    channel_index: int,
) -> _ChannelPatchCache:
    patches: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    actual: list[np.ndarray] = []
    contexts: list[np.ndarray] = []
    for image in images:
        patch_plane = extract_masked_cnn_patches(
            image.image,
            channel_index,
            bit_depth=DEFAULT_BIT_DEPTH,
        )
        height = int(image.image.shape[0])
        width = int(image.image.shape[1])
        patches.append(
            np.asarray(
                patch_plane.reshape(
                    height * width,
                    channel_index + 1,
                    KERNEL_SIZE,
                    KERNEL_SIZE,
                ),
                dtype=np.uint8,
            )
        )
        targets.append(
            np.asarray(
                extract_target_plane(
                    image.image,
                    channel_index,
                    bit_depth=DEFAULT_BIT_DEPTH,
                ),
                dtype=np.int64,
            ).reshape(-1)
        )
        actual.append(np.asarray(image.image[..., channel_index], dtype=np.int64).reshape(-1))
        contexts.append(
            np.asarray(
                compute_context_plane(
                    image.image,
                    channel_index,
                    bit_depth=DEFAULT_BIT_DEPTH,
                ),
                dtype=np.int64,
            ).reshape(-1)
        )
    return _ChannelPatchCache(
        patches=tuple(patches),
        targets=tuple(targets),
        actual=tuple(actual),
        contexts=tuple(contexts),
    )


def _build_channel_data(
    splits: Sequence[ImagePixelSplit],
    cache: _ChannelPatchCache,
    channel_index: int,
    config: MaskedCNNConfig,
    *,
    refit: bool,
    seed: int,
) -> MaskedCNNChannelTuningData:
    training_indices = _sample_training_indices(
        splits,
        channel_index,
        config,
        refit=refit,
        seed=seed,
    )
    validation_indices = _sample_validation_indices(
        splits,
        channel_index,
        config,
        seed=seed,
    )
    train_patches, train_targets, _train_actual, _train_contexts = _gather_patch_samples(
        cache,
        training_indices,
        channel_index,
    )
    val_patches, val_targets, val_actual, val_contexts = _gather_patch_samples(
        cache,
        validation_indices,
        channel_index,
    )
    return MaskedCNNChannelTuningData(
        train_patches=train_patches,
        train_targets=train_targets,
        validation_patches=val_patches,
        validation_targets=val_targets,
        validation_actual=val_actual,
        validation_contexts=val_contexts,
    )


def _sample_training_indices(
    splits: Sequence[ImagePixelSplit],
    channel_index: int,
    config: MaskedCNNConfig,
    *,
    refit: bool,
    seed: int,
) -> tuple[np.ndarray, ...]:
    limit = min(config.train_examples_per_channel, MASKED_CNN_TRAIN_PATCHES_PER_EPOCH)
    if refit:
        return sample_uniform_indices(
            [split.pixel_count for split in splits],
            limit=limit,
            seed=seed,
            stream=masked_cnn_training_sample_stream(
                channel_index,
                config=config,
                refit=True,
            ),
        )
    selections = sample_uniform_indices(
        [split.train_count for split in splits],
        limit=limit,
        seed=seed,
        stream=masked_cnn_training_sample_stream(
            channel_index,
            config=config,
            refit=False,
        ),
    )
    return tuple(
        np.asarray(split.train_indices[positions], dtype=np.int64)
        for split, positions in zip(splits, selections, strict=True)
    )


def _sample_validation_indices(
    splits: Sequence[ImagePixelSplit],
    channel_index: int,
    config: MaskedCNNConfig,
    *,
    seed: int,
) -> tuple[np.ndarray, ...]:
    limit = min(
        config.validation_examples_per_channel,
        MASKED_CNN_VALIDATION_PATCHES_PER_CHANNEL,
    )
    selections = sample_uniform_indices(
        [split.validation_count for split in splits],
        limit=limit,
        seed=seed,
        stream=masked_cnn_validation_sample_stream(channel_index, config=config),
    )
    return tuple(
        np.asarray(split.validation_indices[positions], dtype=np.int64)
        for split, positions in zip(splits, selections, strict=True)
    )


def _gather_patch_samples(
    cache: _ChannelPatchCache,
    selected_indices: Sequence[np.ndarray],
    channel_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    total = sum(int(indices.size) for indices in selected_indices)
    patches = np.empty(
        (total, channel_index + 1, KERNEL_SIZE, KERNEL_SIZE),
        dtype=np.int64,
    )
    targets = np.empty(total, dtype=np.int64)
    actual = np.empty(total, dtype=np.int64)
    contexts = np.empty(total, dtype=np.int64)
    offset = 0
    for image_patches, image_targets, image_actual, image_contexts, indices in zip(
        cache.patches,
        cache.targets,
        cache.actual,
        cache.contexts,
        selected_indices,
        strict=True,
    ):
        stop = offset + int(indices.size)
        patches[offset:stop] = np.asarray(image_patches[indices], dtype=np.int64)
        targets[offset:stop] = image_targets[indices]
        actual[offset:stop] = image_actual[indices]
        contexts[offset:stop] = image_contexts[indices]
        offset = stop
    return patches, targets, actual, contexts


def _prepare_channel_tuning_data(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    channel_index: int,
    config: MaskedCNNConfig | None = None,
    *,
    seed: int = TRAINING_SEED,
) -> MaskedCNNChannelTuningData:
    resolved_config = _resolve_single_config(config)
    cache = _build_channel_patch_cache(images, channel_index)
    return _build_channel_data(
        splits,
        cache,
        channel_index,
        resolved_config,
        refit=False,
        seed=seed,
    )


def _prepare_channel_refit_data(
    images: Sequence[DatasetImage],
    channel_index: int,
    config: MaskedCNNConfig | None = None,
    *,
    seed: int = TRAINING_SEED,
) -> MaskedCNNChannelTuningData:
    resolved_config = _resolve_single_config(config)
    splits = build_dataset_splits(
        [int(image.image.shape[0]) * int(image.image.shape[1]) for image in images],
        seed=seed,
    )
    cache = _build_channel_patch_cache(images, channel_index)
    return _build_channel_data(
        splits,
        cache,
        channel_index,
        resolved_config,
        refit=True,
        seed=seed,
    )


def _make_validation_hook(data: MaskedCNNChannelTuningData) -> ValidationMetricHook:
    def _hook(candidate: MaskedCNNChannelModel) -> tuple[float, float]:
        metrics = _evaluate_channel_model(candidate, data)
        return (metrics.entropy, metrics.mae)

    return _hook


def _fit_and_evaluate_channel(
    channel: str,
    config: MaskedCNNConfig,
    data: MaskedCNNChannelTuningData,
) -> tuple[MaskedCNNChannelFit, ChannelValidationMetrics]:
    fit = fit_masked_cnn_channel(
        data.train_patches,
        data.train_targets,
        data.validation_patches,
        data.validation_targets,
        channel=channel,
        config=config,
        validation_metric_hook=_make_validation_hook(data),
    )
    return fit, _evaluate_channel_model(fit.model, data)


def _evaluate_channel_model(
    model: MaskedCNNChannelModel,
    data: MaskedCNNChannelTuningData,
) -> ChannelValidationMetrics:
    predictions = predict_masked_cnn_patches(model, data.validation_patches)
    residuals = data.validation_actual - predictions
    return ChannelValidationMetrics(
        channel=model.channel,
        entropy=conditional_residual_entropy(residuals, data.validation_contexts),
        mae=mean_absolute_error(residuals),
        sample_count=int(residuals.size),
    )


def _refit_final_models(
    images: Sequence[DatasetImage],
    config: MaskedCNNConfig,
    *,
    seed: int,
    progress: ProgressCallback | None,
) -> dict[str, MaskedCNNChannelModel]:
    models: dict[str, MaskedCNNChannelModel] = {}
    for channel_index, channel_name in enumerate(CHANNEL_ORDER):
        _emit(progress, f"Refitting final masked CNN channel model {channel_name} on all pixels...")
        data = _prepare_channel_refit_data(
            images,
            channel_index,
            config,
            seed=seed,
        )
        fit, _metrics = _fit_and_evaluate_channel(channel_name, config, data)
        models[channel_name] = fit.model
    return models


def _build_provenance(
    images: Sequence[DatasetImage],
    splits: Sequence[ImagePixelSplit],
    selected: GridConfigResult[MaskedCNNConfig],
    grid_results: Sequence[GridConfigResult[MaskedCNNConfig]],
    *,
    seed: int,
) -> tuple[MaskedCNNBundleProvenance, dict[str, object]]:
    training_available = sum(split.train_count for split in splits)
    validation_available = sum(split.validation_count for split in splits)
    total_available = sum(split.pixel_count for split in splits)
    config = selected.config
    training_limit = min(config.train_examples_per_channel, MASKED_CNN_TRAIN_PATCHES_PER_EPOCH)
    validation_limit = min(
        config.validation_examples_per_channel,
        MASKED_CNN_VALIDATION_PATCHES_PER_CHANNEL,
    )
    tuning_sampled = min(training_available, training_limit)
    validation_sampled = min(validation_available, validation_limit)
    refit_sampled = min(total_available, training_limit)
    tuning_sampling = build_sampling_metadata(
        rule=MASKED_CNN_TUNING_SAMPLING_RULE,
        rng_description=MASKED_CNN_TUNING_RNG_DESCRIPTION,
        seed=seed,
        max_pixels_per_channel=training_limit,
        available_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, training_available),
        sampled_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, tuning_sampled),
    )
    validation_sampling = build_sampling_metadata(
        rule=MASKED_CNN_VALIDATION_SAMPLING_RULE,
        rng_description=MASKED_CNN_VALIDATION_RNG_DESCRIPTION,
        seed=seed,
        max_pixels_per_channel=validation_limit,
        available_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, validation_available),
        sampled_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, validation_sampled),
    )
    refit_sampling = build_sampling_metadata(
        rule=MASKED_CNN_REFIT_SAMPLING_RULE,
        rng_description=MASKED_CNN_REFIT_RNG_DESCRIPTION,
        seed=seed,
        max_pixels_per_channel=training_limit,
        available_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, total_available),
        sampled_pixels_per_channel=dict.fromkeys(CHANNEL_ORDER, refit_sampled),
    )
    sampling_metadata: dict[str, object] = {
        "tuning": tuning_sampling,
        "validation": validation_sampling,
        "refit": refit_sampling,
    }
    split_metadata = build_split_metadata(
        images,
        splits,
        seed=seed,
        sampling=sampling_metadata,
    )
    tuning_metadata = build_tuning_metadata(
        method=MASKED_CNN_ID,
        selected=selected,
        results=grid_results,
        config_metadata=lambda item: item.as_metadata(),
        sampling=sampling_metadata,
    )
    provenance = MaskedCNNBundleProvenance(
        dataset_files=tuple(image.filename for image in images),
        seed=seed,
        split=split_metadata,
        tuning=tuning_metadata,
        architecture={
            "type": MASKED_CNN_ID,
            "selected_configuration": config.as_metadata(),
            "validation_context_model": CONTEXT_MODEL_ID,
            "validation_context_count": CONTEXT_COUNT,
        },
        hyperparameters=config.as_metadata(),
    )
    return provenance, sampling_metadata


def _resolve_single_config(config: MaskedCNNConfig | None) -> MaskedCNNConfig:
    if config is None:
        return enumerate_masked_cnn_configs()[0]
    if not isinstance(config, MaskedCNNConfig):
        raise TypeError(f"config must be a MaskedCNNConfig; got {type(config).__name__}.")
    return config


def _validate_path(path: Path, name: str) -> None:
    if not isinstance(path, Path):
        raise TypeError(f"{name} must be a pathlib.Path; got {type(path).__name__}.")


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


__all__ = [
    "MaskedCNNChannelTuningData",
    "MaskedCNNTrainingResult",
    "ProgressCallback",
    "masked_cnn_config_sort_key",
    "masked_cnn_inference_cost",
    "masked_cnn_model_artifact_size_bytes",
    "run_masked_cnn_training",
]
