from importlib.util import find_spec
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from jpg_compress.format import load_bundle, validate_bundle
from jpg_compress.predictors.gbdt import GBDTChannelModel
from jpg_compress.predictors.masked_cnn import LOSS_L1
from jpg_compress.training.gbdt import (
    GBDT_LOSS_ABSOLUTE_ERROR,
    GBDT_LOSS_SQUARED_ERROR,
    GBDTConfig,
)
from jpg_compress.training.gbdt_pipeline import run_gbdt_training
from jpg_compress.training.masked_cnn import (
    MASKED_CNN_EARLY_STOPPING_PATIENCE,
    MaskedCNNConfig,
    extract_masked_cnn_channel_data,
    fit_masked_cnn_channel,
)
from jpg_compress.training.masked_cnn_pipeline import run_masked_cnn_training
from tests.factories import CHANNEL_ORDER, DEFAULT_SEED, build_image, build_kodak_png_dataset

HAS_TORCH = find_spec("torch") is not None
TORCH_SKIP_REASON = (
    "torch is not installed; run `uv sync --group models` to enable masked_cnn pipeline integration"
)


def _tiny_gbdt_configs() -> tuple[GBDTConfig, ...]:
    return (
        GBDTConfig(
            loss=GBDT_LOSS_SQUARED_ERROR,
            learning_rate=0.1,
            max_iter=3,
            max_leaf_nodes=4,
            min_samples_leaf=5,
            l2_regularization=0.0,
        ),
        GBDTConfig(
            loss=GBDT_LOSS_ABSOLUTE_ERROR,
            learning_rate=0.05,
            max_iter=3,
            max_leaf_nodes=4,
            min_samples_leaf=5,
            l2_regularization=0.1,
        ),
    )


def _tiny_masked_cnn_configs() -> tuple[MaskedCNNConfig, ...]:
    return (
        MaskedCNNConfig(
            layers=2,
            hidden_channels=32,
            loss=LOSS_L1,
            learning_rate=1e-4,
            batch_size=4,
            train_examples_per_channel=8,
            validation_examples_per_channel=4,
            max_epochs=1,
        ),
        MaskedCNNConfig(
            layers=2,
            hidden_channels=32,
            loss=LOSS_L1,
            learning_rate=3e-4,
            batch_size=4,
            train_examples_per_channel=8,
            validation_examples_per_channel=4,
            max_epochs=1,
        ),
    )


@pytest.mark.integration
def test_gbdt_pipeline_tiny_synthetic_dataset_orchestration_and_metadata_passes(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    entries = build_kodak_png_dataset(
        dataset_dir,
        height=3,
        width=4,
        seed=DEFAULT_SEED,
        cycle_filters=True,
    )
    models_root = tmp_path / "models"
    configs = _tiny_gbdt_configs()
    messages: list[str] = []

    result = run_gbdt_training(
        dataset_dir=dataset_dir,
        models_root=models_root,
        version="v1",
        seed=42,
        configs=configs,
        progress=messages.append,
    )

    assert result.bundle_dir == models_root / "gbdt" / "v1"
    metadata = validate_bundle(
        result.bundle_dir,
        expected_method="gbdt",
        expected_version="v1",
    )
    assert metadata == result.metadata
    assert metadata.predictor.value == "gbdt"
    assert metadata.seed == 42
    assert metadata.dataset_files == [filename for filename, _ in entries]
    assert metadata.tuning["method"] == "gbdt"
    assert metadata.tuning["grid_size"] == 2
    grid_results = cast(list[dict[str, object]], metadata.tuning["grid_results"])
    assert len(grid_results) == 2
    assert [entry["configuration"] for entry in grid_results] == [
        config.as_metadata() for config in configs
    ]
    assert metadata.tuning["selected_configuration"] == result.selected_config.as_metadata()
    split_rule = cast(str, metadata.split["rule"])
    split_images = cast(list[dict[str, object]], metadata.split["images"])
    assert split_rule.startswith("per-image pixel split")
    assert len(split_images) == 24
    sampling = cast(dict[str, dict[str, object]], metadata.split["sampling"])
    assert set(sampling) == {"tuning", "refit"}
    assert sampling["tuning"]["seed"] == 42
    assert sampling["tuning"]["available_pixels_per_channel"] == {"G": 264, "R": 264, "B": 264}
    assert sampling["tuning"]["sampled_pixels_per_channel"] == {"G": 264, "R": 264, "B": 264}
    assert sampling["refit"]["available_pixels_per_channel"] == {"G": 288, "R": 288, "B": 288}
    assert sampling["refit"]["sampled_pixels_per_channel"] == {"G": 288, "R": 288, "B": 288}
    assert metadata.quantization["format"] == "q8"
    assert metadata.quantization["leaf_dtype"] == "int32"
    assert metadata.feature_contract_version == "v1"
    assert metadata.architecture["type"] == "gbdt"
    assert metadata.architecture["selected_configuration"] == result.selected_config.as_metadata()
    assert len(result.grid_results) == 2
    assert any("Selected gbdt configuration" in message for message in messages)
    assert any("Validated bundle" in message for message in messages)
    assert {path.name for path in result.bundle_dir.iterdir()} == {
        "G.joblib",
        "R.joblib",
        "B.joblib",
        "metadata.json",
    }
    loaded = load_bundle(result.bundle_dir)
    assert loaded.bundle_hash == metadata.bundle_hash
    for channel in CHANNEL_ORDER:
        assert isinstance(loaded.channel(channel), GBDTChannelModel)

    second_models_root = tmp_path / "models-second"
    second = run_gbdt_training(
        dataset_dir=dataset_dir,
        models_root=second_models_root,
        version="v1",
        seed=42,
        configs=configs,
        progress=None,
    )
    assert second.metadata == metadata
    assert (second_models_root / "gbdt" / "v1" / "metadata.json").read_bytes() == (
        result.bundle_dir / "metadata.json"
    ).read_bytes()


@pytest.mark.integration
@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
def test_masked_cnn_pipeline_tiny_synthetic_dataset_orchestration_and_metadata_passes(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    entries = build_kodak_png_dataset(
        dataset_dir,
        height=3,
        width=4,
        seed=DEFAULT_SEED,
        cycle_filters=True,
    )
    models_root = tmp_path / "models"
    configs = _tiny_masked_cnn_configs()
    messages: list[str] = []

    result = run_masked_cnn_training(
        dataset_dir=dataset_dir,
        models_root=models_root,
        version="v1",
        seed=42,
        configs=configs,
        progress=messages.append,
    )

    assert result.bundle_dir == models_root / "masked_cnn" / "v1"
    metadata = validate_bundle(
        result.bundle_dir,
        expected_method="masked_cnn",
        expected_version="v1",
    )
    assert metadata == result.metadata
    assert metadata.predictor.value == "masked_cnn"
    assert metadata.seed == 42
    assert metadata.dataset_files == [filename for filename, _ in entries]
    assert metadata.tuning["method"] == "masked_cnn"
    assert metadata.tuning["grid_size"] == 2
    grid_results = cast(list[dict[str, object]], metadata.tuning["grid_results"])
    assert len(grid_results) == 2
    assert [entry["configuration"] for entry in grid_results] == [
        config.as_metadata() for config in configs
    ]
    assert metadata.tuning["selected_configuration"] == result.selected_config.as_metadata()
    split_rule = cast(str, metadata.split["rule"])
    split_images = cast(list[dict[str, object]], metadata.split["images"])
    assert split_rule.startswith("per-image pixel split")
    assert len(split_images) == 24
    sampling = cast(dict[str, dict[str, object]], metadata.split["sampling"])
    assert set(sampling) == {"tuning", "validation", "refit"}
    assert sampling["tuning"]["seed"] == 42
    assert sampling["tuning"]["available_pixels_per_channel"] == {"G": 264, "R": 264, "B": 264}
    assert sampling["tuning"]["sampled_pixels_per_channel"] == {"G": 8, "R": 8, "B": 8}
    assert sampling["validation"]["available_pixels_per_channel"] == {"G": 24, "R": 24, "B": 24}
    assert sampling["validation"]["sampled_pixels_per_channel"] == {"G": 4, "R": 4, "B": 4}
    assert sampling["refit"]["available_pixels_per_channel"] == {"G": 288, "R": 288, "B": 288}
    assert sampling["refit"]["sampled_pixels_per_channel"] == {"G": 8, "R": 8, "B": 8}
    assert metadata.quantization["format"] == "int16"
    per_channel_scales = cast(
        dict[str, dict[str, object]],
        metadata.quantization["per_channel_scales"],
    )
    assert set(per_channel_scales) == set(CHANNEL_ORDER)
    assert metadata.feature_contract_version == "v1"
    assert metadata.architecture["type"] == "masked_cnn"
    assert metadata.architecture["selected_configuration"] == result.selected_config.as_metadata()
    assert len(result.grid_results) == 2
    assert any("Selected masked_cnn configuration" in message for message in messages)
    assert any("Validated bundle" in message for message in messages)
    assert {path.name for path in result.bundle_dir.iterdir()} == {
        "G.pt",
        "R.pt",
        "B.pt",
        "metadata.json",
    }
    loaded = load_bundle(result.bundle_dir)
    assert loaded.bundle_hash == metadata.bundle_hash


@pytest.mark.integration
@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
def test_masked_cnn_early_stopping_hook_uses_default_patience_10_passes() -> None:
    image = build_image(height=3, width=4, seed=DEFAULT_SEED + 31)
    patches, targets = extract_masked_cnn_channel_data(image, 0)
    split = max(1, int(patches.shape[0]) * 3 // 4)
    config = MaskedCNNConfig(
        layers=2,
        hidden_channels=32,
        loss=LOSS_L1,
        learning_rate=1e-4,
        batch_size=4,
        max_epochs=12,
    )
    candidates: list[object] = []

    def _hook(candidate: object) -> tuple[float, float]:
        candidates.append(candidate)
        return 1.0, 2.0

    assert config.early_stopping_patience == MASKED_CNN_EARLY_STOPPING_PATIENCE == 10

    fit = fit_masked_cnn_channel(
        patches[:split],
        targets[:split],
        patches[split:],
        targets[split:],
        channel="G",
        config=config,
        validation_metric_hook=_hook,
    )

    assert len(candidates) == 11
    assert fit.metadata["selected_hyperparameters"] == config.as_metadata()
    assert fit.metadata["epochs_run"] == 11
    assert fit.metadata["best_epoch"] == 0
    assert fit.metadata["early_stopped"] is True
    assert fit.metadata["best_validation_metric"] == [1.0, 2.0]
    assert fit.metadata["sample_count"] == split
    assert fit.metadata["validation_sample_count"] == patches.shape[0] - split
    assert fit.model.channel == "G"
    assert np.isfinite(np.asarray(fit.metadata["best_validation_metric"], dtype=np.float64)).all()
