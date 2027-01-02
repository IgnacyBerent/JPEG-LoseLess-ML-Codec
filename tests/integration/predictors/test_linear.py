import json
from pathlib import Path

import numpy as np
import pytest

from jpg_compress.cli.composition import CompositionSession, decode_image, encode_image
from jpg_compress.codecs.codec import Codec
from jpg_compress.contracts import (
    EntropyBackendIdType,
    PredictorIdType,
)
from jpg_compress.format import load_bundle, read_container, validate_bundle
from jpg_compress.predictors.features import FEATURE_CONTRACT_VERSION
from jpg_compress.predictors.linear import (
    CONTEXT_KMEANS,
    CONTEXT_QUANTIZED_GRADIENTS,
    LinearChannelModel,
    LinearPredictor,
    create_linear_predictor,
)
from jpg_compress.training.linear import (
    LOSS_L2_RIDGE,
    LinearBundleProvenance,
    LinearConfig,
    fit_linear_channel,
    save_linear_bundle,
)
from jpg_compress.utils.pixels import iter_channel_traversal
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_image,
    build_linear_training_samples,
)


def _fit_tiny_models(
    image: np.ndarray,
    *,
    context_mode: str = CONTEXT_QUANTIZED_GRADIENTS,
) -> tuple[LinearConfig, dict[str, LinearChannelModel]]:
    config = LinearConfig(
        context_mode=context_mode,
        context_count=4,
        alpha=0.1,
        loss=LOSS_L2_RIDGE,
        seed=42,
    )
    models: dict[str, LinearChannelModel] = {}
    for channel in CHANNEL_ORDER:
        features, targets = build_linear_training_samples(image, channel)
        fit = fit_linear_channel(features, targets, channel=channel, config=config)
        models[channel] = fit.model
    return config, models


def _assert_predictions_equal(
    left: LinearPredictor,
    right: LinearPredictor,
    image: np.ndarray,
) -> None:
    height, width = int(image.shape[0]), int(image.shape[1])
    for channel_index in range(len(CHANNEL_ORDER)):
        left_plane = left.predict_channel(image, channel_index)
        right_plane = right.predict_channel(image, channel_index)
        np.testing.assert_array_equal(left_plane, right_plane)
        for cursor in iter_channel_traversal(height, width, channel_index):
            _, row, col = cursor
            left_prediction = left.predict(image, cursor)
            right_prediction = right.predict(image, cursor)
            assert right_prediction == left_prediction
            assert 0 <= right_prediction <= 255
            assert int(right_plane[row, col]) == right_prediction


@pytest.mark.parametrize(
    "context_mode",
    [CONTEXT_QUANTIZED_GRADIENTS, CONTEXT_KMEANS],
    ids=["quantized-gradients", "kmeans"],
)
@pytest.mark.integration
def test_linear_tiny_fit_save_load_predict_and_composition_resolution_passes(
    tmp_path: Path,
    context_mode: str,
) -> None:
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    config, models = _fit_tiny_models(image, context_mode=context_mode)
    predictor_before = LinearPredictor((models["G"], models["R"], models["B"]))
    models_root = tmp_path / f"models-{context_mode}"

    metadata = save_linear_bundle(
        models_root,
        models,
        version="v1",
        provenance=LinearBundleProvenance(
            dataset_files=("01.png",),
            seed=42,
            split={"rule": "per_image_pixels"},
            tuning={"selected_hyperparameters": config.as_metadata()},
            architecture={"type": "linear"},
        ),
    )

    bundle_dir = models_root / "linear" / "v1"
    assert validate_bundle(bundle_dir) == metadata
    assert metadata.predictor.value == "linear"
    assert metadata.version == "v1"
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.quantization["format"] == "q16.16"
    loaded_bundle = load_bundle(bundle_dir)
    predictor_after = create_linear_predictor(bundle=loaded_bundle)
    _assert_predictions_equal(predictor_before, predictor_after, image)

    session = CompositionSession()
    codec = session.prepare("linear", "golomb_rice", model=bundle_dir)
    assert isinstance(codec, Codec)
    assert codec._predictor.predictor_id == "linear"  # noqa: SLF001
    selection = session.prepared_selections[0]
    referenced = session.selection_with_model_reference(selection)
    assert referenced.model_id == "linear"
    assert referenced.model_version == "v1"
    assert referenced.model_hash == metadata.bundle_hash
    rooted_codec = session.prepare("linear", "golomb_rice", models_root=models_root)
    assert isinstance(rooted_codec, Codec)
    assert rooted_codec._predictor.predictor_id == "linear"  # noqa: SLF001


@pytest.mark.integration
def test_linear_golomb_rice_container_roundtrip_with_tiny_bundle_is_lossless_passes(
    tmp_path: Path,
) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED + 3)
    _, models = _fit_tiny_models(image)
    models_root = tmp_path / "models"
    metadata = save_linear_bundle(models_root, models, version="v1")
    container = tmp_path / "linear.mjc"
    session = CompositionSession()

    encode_image(
        image,
        container,
        predictor_id="linear",
        entropy_id="golomb_rice",
        models_root=models_root,
        session=session,
    )

    header, payload = read_container(container)
    assert header.version == 2
    assert (header.width, header.height, header.channels, header.bit_depth) == (5, 4, 3, 8)
    assert header.predictor is PredictorIdType.LINEAR
    assert header.entropy is EntropyBackendIdType.GOLOMB_RICE
    assert (header.model_id, header.model_version, header.model_hash) == (
        "linear",
        "v1",
        metadata.bundle_hash,
    )
    assert header.payload_length == len(payload) > 0
    assert header.coder_metadata_length == len(header.coder_metadata) > 0
    coder_metadata = json.loads(header.coder_metadata.decode("utf-8"))
    assert coder_metadata["backend_id"] == "golomb_rice"
    assert container.stat().st_size == len(container.read_bytes())

    decoded = decode_image(container, models_root=models_root, session=session)
    np.testing.assert_array_equal(decoded, image)

    second_container = tmp_path / "linear-second.mjc"
    encode_image(
        image,
        second_container,
        predictor_id="linear",
        entropy_id="golomb_rice",
        models_root=models_root,
    )
    assert second_container.read_bytes() == container.read_bytes()
