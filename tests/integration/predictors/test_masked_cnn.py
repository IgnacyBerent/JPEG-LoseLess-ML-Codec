import json
from importlib.util import find_spec
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from jpg_compress.cli.composition import CompositionSession, decode_image, encode_image
from jpg_compress.codecs.codec import Codec
from jpg_compress.contracts import EntropyBackendIdType, PredictorIdType
from jpg_compress.format import load_bundle, read_container, validate_bundle
from jpg_compress.format.artifacts import METADATA_FILENAME
from jpg_compress.predictors.features import FEATURE_CONTRACT_VERSION
from jpg_compress.predictors.masked_cnn import (
    CAUSAL_KERNEL_MASK,
    KERNEL_SIZE,
    LAYER_KIND_MASKED_CONV,
    LAYER_KIND_POINTWISE,
    LOSS_L1,
    LOSS_LAPLACE_NLL,
    MASKED_CNN_ARTIFACT_FORMAT,
    MASKED_CNN_FORMAT_VERSION,
    MaskedCNNChannelModel,
    MaskedCNNPredictor,
    channel_model_from_artifact,
    create_masked_cnn_predictor,
)
from jpg_compress.training.masked_cnn import (
    MaskedCNNBundleProvenance,
    MaskedCNNConfig,
    extract_masked_cnn_channel_data,
    fit_masked_cnn_channel,
    masked_cnn_fixed_settings,
    save_masked_cnn_bundle,
)
from jpg_compress.utils.pixels import iter_channel_traversal
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_image,
    build_sample_image,
)

HAS_TORCH = find_spec("torch") is not None
TORCH_SKIP_REASON = (
    "torch is not installed; run `uv sync --group models` to enable masked_cnn integration"
)
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON),
]


def _tiny_config(loss: str, **overrides: object) -> MaskedCNNConfig:
    base: dict[str, object] = {
        "layers": 2,
        "hidden_channels": 32,
        "loss": loss,
        "learning_rate": 1e-4,
        "batch_size": 8,
        "max_epochs": 1,
    }
    base.update(overrides)
    return MaskedCNNConfig(**base)  # type: ignore[arg-type]


def _channel_split(
    image: np.ndarray,
    channel_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    patches, targets = extract_masked_cnn_channel_data(image, channel_index)
    split = max(1, int(patches.shape[0] * 3 // 4))
    return patches[:split], targets[:split], patches[split:], targets[split:]


def _assert_channel_models_equal(
    left: MaskedCNNChannelModel,
    right: MaskedCNNChannelModel,
) -> None:
    assert left.channel == right.channel
    assert left.loss == right.loss
    assert left.feature_contract_version == right.feature_contract_version
    assert left.format_version == right.format_version
    assert len(left.layers) == len(right.layers)
    for left_layer, right_layer in zip(left.layers, right.layers, strict=True):
        assert left_layer.kind == right_layer.kind
        assert left_layer.in_channels == right_layer.in_channels
        assert left_layer.out_channels == right_layer.out_channels
        assert left_layer.kernel_size == right_layer.kernel_size
        assert left_layer.input_scale == right_layer.input_scale
        assert left_layer.weight_scale == right_layer.weight_scale
        assert left_layer.output_scale == right_layer.output_scale
        np.testing.assert_array_equal(left_layer.weights_q, right_layer.weights_q)
        np.testing.assert_array_equal(left_layer.bias_q, right_layer.bias_q)


def _assert_predictions_equal(
    left: MaskedCNNPredictor,
    right: MaskedCNNPredictor,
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
    "loss",
    [LOSS_L1, LOSS_LAPLACE_NLL],
    ids=["l1", "laplace-nll"],
)
def test_masked_cnn_tiny_cpu_training_save_load_and_composition_roundtrip_passes(  # noqa: PLR0915 - one scenario pins fit, bundle, roundtrip and composition
    tmp_path: Path,
    loss: str,
) -> None:
    image = build_image(height=4, width=4, seed=DEFAULT_SEED)
    config = _tiny_config(loss)
    output_channels = 1 if loss == LOSS_L1 else 2
    fits = {}
    for channel_index, channel in enumerate(CHANNEL_ORDER):
        train_patches, train_targets, validation_patches, validation_targets = _channel_split(
            image,
            channel_index,
        )
        fits[channel] = fit_masked_cnn_channel(
            train_patches,
            train_targets,
            validation_patches,
            validation_targets,
            channel=channel,
            config=config,
        )
    models = {channel: fits[channel].model for channel in CHANNEL_ORDER}

    for channel_index, channel in enumerate(CHANNEL_ORDER):
        fit = fits[channel]
        model = fit.model
        first = model.layers[0]
        final = model.layers[1]
        assert isinstance(model, MaskedCNNChannelModel)
        assert model.channel == channel
        assert model.loss == loss
        assert model.feature_contract_version == FEATURE_CONTRACT_VERSION
        assert model.format_version == MASKED_CNN_FORMAT_VERSION
        assert len(model.layers) == 2
        assert first.kind == LAYER_KIND_MASKED_CONV
        assert first.kernel_size == KERNEL_SIZE == 5
        assert first.in_channels == channel_index + 1
        assert first.out_channels == 32
        assert final.kind == LAYER_KIND_POINTWISE
        assert final.kernel_size == 1
        assert final.in_channels == 32
        assert final.out_channels == output_channels
        assert first.weights_q.dtype == np.int16
        assert first.bias_q.dtype == np.int32
        assert final.weights_q.dtype == np.int16
        assert final.bias_q.dtype == np.int32
        assert not first.weights_q.flags.writeable
        assert not first.bias_q.flags.writeable
        np.testing.assert_array_equal(first.weights_q[:, channel_index, ~CAUSAL_KERNEL_MASK], 0)
        assert first.output_scale == final.input_scale
        parameter_count = sum(layer.weights_q.size + layer.bias_q.size for layer in model.layers)
        assert fit.metadata["channel"] == channel
        assert fit.metadata["predictor"] == "masked_cnn"
        assert fit.metadata["selected_hyperparameters"] == config.as_metadata()
        assert fit.metadata["fixed_settings"] == masked_cnn_fixed_settings()
        assert fit.metadata["feature_contract_version"] == FEATURE_CONTRACT_VERSION
        assert fit.metadata["sample_count"] == 12
        assert fit.metadata["validation_sample_count"] == 4
        assert fit.metadata["epochs_run"] == 1
        assert fit.metadata["best_epoch"] == 0
        assert fit.metadata["early_stopped"] is False
        assert fit.metadata["parameter_count"] == parameter_count
        metrics = cast(list[float], fit.metadata["best_validation_metric"])
        assert len(metrics) == 1
        assert np.isfinite(metrics[0])
        architecture = cast(dict[str, object], fit.metadata["architecture"])
        assert architecture["type"] == "masked_cnn"
        assert architecture["format"] == MASKED_CNN_ARTIFACT_FORMAT
        assert architecture["format_version"] == MASKED_CNN_FORMAT_VERSION
        assert architecture["loss"] == loss
        assert architecture["output_channels"] == output_channels
        assert architecture["layers"] == 2
        assert architecture["hidden_channels"] == 32
        assert architecture["input_channels"] == channel_index + 1
        assert architecture["kernel_size"] == 5
        assert architecture["parameter_count"] == parameter_count
        quantization = cast(dict[str, object], fit.metadata["quantization"])
        assert quantization["format"] == "int16"
        assert quantization["rounding"] == "round-half-away-from-zero"
        assert quantization["raw_float_checkpoints_deployable"] is False
        assert len(cast(list[object], quantization["activation_scales"])) == 3
        assert len(cast(list[object], quantization["weight_scales"])) == 2

    predictor_before = MaskedCNNPredictor((models["G"], models["R"], models["B"]))
    models_root = tmp_path / "models"
    metadata = save_masked_cnn_bundle(
        models_root,
        models,
        version="v1",
        provenance=MaskedCNNBundleProvenance(
            dataset_files=("tiny.png",),
            seed=42,
            split={"rule": "tiny-synthetic"},
            tuning={"selected_hyperparameters": config.as_metadata()},
            architecture={"type": "masked_cnn"},
            hyperparameters=config.as_metadata(),
        ),
    )
    bundle_dir = models_root / "masked_cnn" / "v1"
    assert {path.name for path in bundle_dir.iterdir()} == {
        "G.pt",
        "R.pt",
        "B.pt",
        METADATA_FILENAME,
    }
    assert metadata.predictor is PredictorIdType.MASKED_CNN
    assert metadata.version == "v1"
    assert metadata.dataset_files == ["tiny.png"]
    assert metadata.seed == 42
    assert metadata.split == {"rule": "tiny-synthetic"}
    assert metadata.tuning == {"selected_hyperparameters": config.as_metadata()}
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.architecture["type"] == "masked_cnn"
    assert metadata.quantization["format"] == "int16"
    assert metadata.quantization["raw_float_checkpoints_deployable"] is False
    per_channel_scales = cast(
        dict[str, dict[str, object]],
        metadata.quantization["per_channel_scales"],
    )
    assert set(per_channel_scales) == set(CHANNEL_ORDER)
    assert (
        validate_bundle(
            bundle_dir,
            expected_method="masked_cnn",
            expected_version="v1",
        )
        == metadata
    )
    loaded_bundle = load_bundle(bundle_dir)
    assert loaded_bundle.bundle_hash == metadata.bundle_hash
    for channel in CHANNEL_ORDER:
        loaded_artifact = channel_model_from_artifact(channel, loaded_bundle.channel(channel))
        _assert_channel_models_equal(loaded_artifact, models[channel])

    probe_image = build_sample_image(3, 4, kind="random", seed=DEFAULT_SEED + 5)
    predictor_after = create_masked_cnn_predictor(bundle=loaded_bundle)
    _assert_predictions_equal(predictor_before, predictor_after, probe_image)

    session = CompositionSession()
    explicit_codec = session.prepare("masked_cnn", "golomb_rice", model=bundle_dir)
    rooted_codec = session.prepare("masked_cnn", "golomb_rice", models_root=models_root)
    assert isinstance(explicit_codec, Codec)
    assert isinstance(rooted_codec, Codec)
    assert explicit_codec._predictor.predictor_id == "masked_cnn"  # noqa: SLF001
    assert rooted_codec._predictor.predictor_id == "masked_cnn"  # noqa: SLF001
    selection = session.prepared_selections[0]
    referenced = session.selection_with_model_reference(selection)
    assert (referenced.model_id, referenced.model_version, referenced.model_hash) == (
        "masked_cnn",
        "v1",
        metadata.bundle_hash,
    )

    container = tmp_path / "masked-cnn.mjc"
    second_container = tmp_path / "masked-cnn-second.mjc"
    encode_image(
        probe_image,
        container,
        predictor_id="masked_cnn",
        entropy_id="golomb_rice",
        models_root=models_root,
        session=CompositionSession(),
    )
    encode_image(
        probe_image,
        second_container,
        predictor_id="masked_cnn",
        entropy_id="golomb_rice",
        models_root=models_root,
    )
    header, payload = read_container(container)
    decoded = decode_image(container, models_root=models_root)

    assert second_container.read_bytes() == container.read_bytes()
    assert header.version == 2
    assert (header.width, header.height, header.channels, header.bit_depth) == (4, 3, 3, 8)
    assert header.predictor is PredictorIdType.MASKED_CNN
    assert header.entropy is EntropyBackendIdType.GOLOMB_RICE
    assert (header.model_id, header.model_version, header.model_hash) == (
        "masked_cnn",
        "v1",
        metadata.bundle_hash,
    )
    assert header.payload_length == len(payload) > 0
    assert header.coder_metadata_length == len(header.coder_metadata) > 0
    coder_metadata = json.loads(header.coder_metadata.decode("utf-8"))
    assert coder_metadata["backend_id"] == "golomb_rice"
    np.testing.assert_array_equal(decoded, probe_image)


def test_masked_cnn_tiny_training_early_stopping_hook_layers3_and_determinism_passes() -> None:
    image = build_image(height=4, width=4, seed=DEFAULT_SEED + 11)
    config = MaskedCNNConfig(
        layers=3,
        hidden_channels=64,
        loss=LOSS_LAPLACE_NLL,
        learning_rate=3e-4,
        batch_size=4,
        max_epochs=4,
        early_stopping_patience=2,
    )
    train_patches, train_targets, validation_patches, validation_targets = _channel_split(
        image,
        0,
    )
    candidates: list[MaskedCNNChannelModel] = []

    def _hook(candidate: MaskedCNNChannelModel) -> tuple[float, float]:
        candidates.append(candidate)
        return 1.0, 2.0

    first_fit = fit_masked_cnn_channel(
        train_patches,
        train_targets,
        validation_patches,
        validation_targets,
        channel="G",
        config=config,
        validation_metric_hook=_hook,
    )
    second_fit = fit_masked_cnn_channel(
        train_patches,
        train_targets,
        validation_patches,
        validation_targets,
        channel="G",
        config=config,
        validation_metric_hook=_hook,
    )

    assert len(candidates) == 6
    assert all(isinstance(candidate, MaskedCNNChannelModel) for candidate in candidates)
    assert first_fit.metadata == second_fit.metadata
    assert first_fit.metadata["channel"] == "G"
    assert first_fit.metadata["predictor"] == "masked_cnn"
    assert first_fit.metadata["selected_hyperparameters"] == config.as_metadata()
    assert first_fit.metadata["fixed_settings"] == masked_cnn_fixed_settings()
    assert first_fit.metadata["sample_count"] == 12
    assert first_fit.metadata["validation_sample_count"] == 4
    assert first_fit.metadata["epochs_run"] == 3
    assert first_fit.metadata["best_epoch"] == 0
    assert first_fit.metadata["early_stopped"] is True
    assert first_fit.metadata["best_validation_metric"] == [1.0, 2.0]
    assert first_fit.metadata["parameter_count"] == 5954
    model = first_fit.model
    assert len(model.layers) == 3
    assert model.loss == LOSS_LAPLACE_NLL
    assert model.layers[0].kind == LAYER_KIND_MASKED_CONV
    assert model.layers[0].in_channels == 1
    assert model.layers[0].out_channels == 64
    assert model.layers[1].kind == LAYER_KIND_POINTWISE
    assert model.layers[1].in_channels == 64
    assert model.layers[1].out_channels == 64
    assert model.layers[2].kind == LAYER_KIND_POINTWISE
    assert model.layers[2].in_channels == 64
    assert model.layers[2].out_channels == 2
    _assert_channel_models_equal(first_fit.model, second_fit.model)
