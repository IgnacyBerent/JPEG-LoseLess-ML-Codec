from pathlib import Path
from typing import cast

import numpy as np
import pytest

from jpg_compress.cli.composition import decode_image, encode_image
from jpg_compress.contracts import EntropyBackendIdType, PredictorIdType
from jpg_compress.format import read_container, validate_bundle
from jpg_compress.predictors.linear import CONTEXT_KMEANS, CONTEXT_QUANTIZED_GRADIENTS
from jpg_compress.training.linear import LOSS_L2_RIDGE, LinearConfig
from jpg_compress.training.linear_pipeline import run_linear_training
from tests.factories import DEFAULT_SEED, build_image, build_kodak_png_dataset


@pytest.mark.integration
def test_linear_pipeline_tiny_synthetic_dataset_orchestration_and_roundtrip_passes(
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
    configs = (
        LinearConfig(
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
            alpha=0.1,
            loss=LOSS_L2_RIDGE,
            seed=42,
        ),
        LinearConfig(
            context_mode=CONTEXT_KMEANS,
            context_count=4,
            alpha=0.1,
            loss=LOSS_L2_RIDGE,
            seed=42,
        ),
    )
    messages: list[str] = []

    result = run_linear_training(
        dataset_dir=dataset_dir,
        models_root=models_root,
        version="v1",
        seed=42,
        configs=configs,
        progress=messages.append,
    )

    assert result.bundle_dir == models_root / "linear" / "v1"
    metadata = validate_bundle(
        result.bundle_dir,
        expected_method="linear",
        expected_version="v1",
    )
    assert metadata == result.metadata
    assert metadata.predictor.value == "linear"
    assert metadata.seed == 42
    assert metadata.dataset_files == [filename for filename, _ in entries]
    assert metadata.tuning["grid_size"] == 2
    grid_results = cast(list[dict[str, object]], metadata.tuning["grid_results"])
    assert len(grid_results) == 2
    assert len(grid_results) == len(configs)
    assert metadata.tuning["selected_configuration"] == result.selected_config.as_metadata()
    split_rule = cast(str, metadata.split["rule"])
    split_images = cast(list[dict[str, object]], metadata.split["images"])
    assert split_rule.startswith("per-image pixel split")
    assert len(split_images) == 24
    assert len(result.grid_results) == 2
    assert any("Selected linear configuration" in message for message in messages)
    assert {path.name for path in result.bundle_dir.iterdir()} == {
        "G.joblib",
        "R.joblib",
        "B.joblib",
        "metadata.json",
    }

    image = build_image(height=4, width=5, seed=DEFAULT_SEED + 50)
    for entropy_id in ("golomb_rice", "range", "rans"):
        container = tmp_path / f"linear-{entropy_id}.mjc"

        encode_image(
            image,
            container,
            predictor_id="linear",
            entropy_id=entropy_id,
            models_root=models_root,
        )
        decoded = decode_image(container, models_root=models_root)

        header, payload = read_container(container)
        assert header.predictor is PredictorIdType.LINEAR
        assert header.entropy is EntropyBackendIdType(entropy_id)
        assert (header.model_id, header.model_version, header.model_hash) == (
            "linear",
            "v1",
            metadata.bundle_hash,
        )
        assert header.payload_length == len(payload) > 0
        assert container.stat().st_size > 0
        np.testing.assert_array_equal(decoded, image)
