import math
import re
from importlib import import_module
from importlib.metadata import version as installed_version
from importlib.util import find_spec
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from jpg_compress.contracts import PredictorIdType
from jpg_compress.format import load_bundle, validate_bundle
from jpg_compress.format.artifacts import DEFAULT_VERSION, METADATA_FILENAME
from jpg_compress.predictors.features import FEATURE_CONTRACT_VERSION, extract_target_plane
from jpg_compress.predictors.loco_i import LocoIPredictor
from jpg_compress.predictors.masked_cnn import (
    CAUSAL_KERNEL_MASK,
    INT16_SYMMETRIC_MAX,
    INT16_SYMMETRIC_MIN,
    KERNEL_SIZE,
    LOSS_L1,
    LOSS_LAPLACE_NLL,
    MASKED_CNN_ARTIFACT_FORMAT,
    MASKED_CNN_FORMAT_VERSION,
    MaskedCNNChannelModel,
    MaskedCNNLayer,
    RationalScale,
    channel_model_from_artifact,
)
from jpg_compress.training import masked_cnn as training_masked_cnn
from jpg_compress.training.masked_cnn import (
    MASKED_CNN_BATCH_SIZE,
    MASKED_CNN_EARLY_STOPPING_PATIENCE,
    MASKED_CNN_GRADIENT_CLIP_NORM,
    MASKED_CNN_HIDDEN_CHANNELS,
    MASKED_CNN_LAYERS,
    MASKED_CNN_LEARNING_RATES,
    MASKED_CNN_LOSS_L1,
    MASKED_CNN_LOSS_LAPLACE_NLL,
    MASKED_CNN_LOSSES,
    MASKED_CNN_MAX_EPOCHS,
    MASKED_CNN_OPTIMIZER,
    MASKED_CNN_SEED,
    MASKED_CNN_TRAIN_EXAMPLES_PER_CHANNEL,
    MASKED_CNN_VALIDATION_EXAMPLES_PER_CHANNEL,
    MASKED_CNN_WEIGHT_DECAY,
    MISSING_TORCH_MESSAGE,
    QUANTIZATION_METADATA_FORMAT,
    SCALE_SIGNIFICAND_BITS,
    TRAINING_SEED,
    MaskedCNNBundleProvenance,
    MaskedCNNConfig,
    build_masked_cnn_network,
    deserialize_masked_cnn_channel_artifact,
    enumerate_masked_cnn_configs,
    extract_masked_cnn_channel_data,
    extract_masked_cnn_patches,
    fit_masked_cnn_channel,
    masked_cnn_fixed_settings,
    masked_cnn_quantization_metadata,
    quantize_masked_cnn_channel,
    quantize_symmetric_int16,
    quantize_symmetric_int32,
    rational_scale_from_max,
    save_masked_cnn_bundle,
    serialize_masked_cnn_channel_artifact,
)
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_causal_buffer,
    build_image,
    build_masked_cnn_channel_model,
    build_masked_cnn_channel_models,
    mutate_non_causal,
)

HAS_TORCH = find_spec("torch") is not None
TORCH_SKIP_REASON = (
    "torch is not installed; run `uv sync --group models` to enable masked_cnn unit tests"
)
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _config(**overrides: Any) -> MaskedCNNConfig:
    base: dict[str, Any] = {
        "layers": 2,
        "hidden_channels": 32,
        "loss": LOSS_L1,
        "learning_rate": 1e-4,
    }
    base.update(overrides)
    return MaskedCNNConfig(**base)


def _missing_torch(name: str) -> Any:
    raise ModuleNotFoundError("No module named 'torch'", name=name)


def test_masked_cnn_grid_constants_and_16_configurations_are_enumerated_passes() -> None:
    configs = enumerate_masked_cnn_configs()
    expected_dimensions = {
        (layers, hidden_channels, loss, learning_rate)
        for layers in (2, 3)
        for hidden_channels in (32, 64)
        for loss in (LOSS_L1, LOSS_LAPLACE_NLL)
        for learning_rate in (1e-4, 3e-4)
    }
    expected_fixed = {
        "optimizer": "adamw",
        "weight_decay": 1e-4,
        "batch_size": 256,
        "train_examples_per_channel": 200_000,
        "validation_examples_per_channel": 20_000,
        "max_epochs": 100,
        "early_stopping_patience": 10,
        "gradient_clip_norm": 1.0,
        "seed": 42,
    }

    assert TRAINING_SEED == 42
    assert MASKED_CNN_SEED == TRAINING_SEED
    assert MASKED_CNN_LAYERS == (2, 3)
    assert MASKED_CNN_HIDDEN_CHANNELS == (32, 64)
    assert MASKED_CNN_LOSS_L1 == "l1"
    assert MASKED_CNN_LOSS_LAPLACE_NLL == "laplace_nll"
    assert MASKED_CNN_LOSSES == ("l1", "laplace_nll")
    assert MASKED_CNN_LEARNING_RATES == (1e-4, 3e-4)
    assert MASKED_CNN_OPTIMIZER == "adamw"
    assert MASKED_CNN_WEIGHT_DECAY == 1e-4
    assert MASKED_CNN_BATCH_SIZE == 256
    assert MASKED_CNN_TRAIN_EXAMPLES_PER_CHANNEL == 200_000
    assert MASKED_CNN_VALIDATION_EXAMPLES_PER_CHANNEL == 20_000
    assert MASKED_CNN_MAX_EPOCHS == 100
    assert MASKED_CNN_EARLY_STOPPING_PATIENCE == 10
    assert MASKED_CNN_GRADIENT_CLIP_NORM == 1.0
    assert QUANTIZATION_METADATA_FORMAT == "int16"
    assert SCALE_SIGNIFICAND_BITS == 15

    assert len(configs) == 16
    assert len(set(configs)) == 16
    assert {
        (config.layers, config.hidden_channels, config.loss, config.learning_rate)
        for config in configs
    } == expected_dimensions
    for config in configs:
        metadata = config.as_metadata()
        assert metadata == {
            "layers": config.layers,
            "hidden_channels": config.hidden_channels,
            "loss": config.loss,
            "learning_rate": config.learning_rate,
            **expected_fixed,
        }
    assert masked_cnn_fixed_settings() == expected_fixed
    seeded = _config(seed=7)
    assert seeded.as_metadata()["seed"] == 7


@pytest.mark.parametrize(
    ("overrides", "error", "fragment"),
    [
        ({"layers": 1}, ValueError, "Unsupported masked CNN layer count"),
        ({"layers": 4}, ValueError, "Unsupported masked CNN layer count"),
        ({"hidden_channels": 16}, ValueError, "Unsupported masked CNN hidden channel count"),
        ({"hidden_channels": 128}, ValueError, "Unsupported masked CNN hidden channel count"),
        ({"loss": "huber"}, ValueError, "Unsupported masked CNN loss"),
        ({"learning_rate": 1e-3}, ValueError, "Unsupported masked CNN learning rate"),
        ({"learning_rate": 0.0}, ValueError, "Unsupported masked CNN learning rate"),
        ({"optimizer": "sgd"}, ValueError, "Masked CNN optimizer must be"),
        ({"weight_decay": -1e-4}, ValueError, "weight decay must be finite and non-negative"),
        (
            {"weight_decay": float("nan")},
            ValueError,
            "weight decay must be finite and non-negative",
        ),
        (
            {"weight_decay": float("inf")},
            ValueError,
            "weight decay must be finite and non-negative",
        ),
        ({"batch_size": 0}, ValueError, "batch_size must be a positive integer"),
        ({"batch_size": True}, ValueError, "batch_size must be a positive integer"),
        (
            {"train_examples_per_channel": 0},
            ValueError,
            "train_examples_per_channel must be a positive integer",
        ),
        (
            {"validation_examples_per_channel": 0},
            ValueError,
            "validation_examples_per_channel must be a positive integer",
        ),
        ({"max_epochs": 0}, ValueError, "max_epochs must be a positive integer"),
        (
            {"early_stopping_patience": 0},
            ValueError,
            "early_stopping_patience must be a positive integer",
        ),
        (
            {"early_stopping_patience": True},
            ValueError,
            "early_stopping_patience must be a positive integer",
        ),
        ({"gradient_clip_norm": 0.0}, ValueError, "gradient clip norm must be finite and positive"),
        (
            {"gradient_clip_norm": float("nan")},
            ValueError,
            "gradient clip norm must be finite and positive",
        ),
        (
            {"gradient_clip_norm": float("inf")},
            ValueError,
            "gradient clip norm must be finite and positive",
        ),
        ({"seed": True}, TypeError, "seed must be an integer"),
        ({"seed": "42"}, TypeError, "seed must be an integer"),
    ],
    ids=[
        "layers-below-grid",
        "layers-above-grid",
        "hidden-below-grid",
        "hidden-above-grid",
        "unsupported-loss",
        "unsupported-learning-rate",
        "zero-learning-rate",
        "unsupported-optimizer",
        "negative-weight-decay",
        "nan-weight-decay",
        "inf-weight-decay",
        "zero-batch-size",
        "bool-batch-size",
        "zero-train-examples",
        "zero-validation-examples",
        "zero-max-epochs",
        "zero-early-stopping-patience",
        "bool-early-stopping-patience",
        "zero-gradient-clip",
        "nan-gradient-clip",
        "inf-gradient-clip",
        "bool-seed",
        "string-seed",
    ],
)
def test_masked_cnn_config_validation_rejects_invalid_parameters_fails(
    overrides: dict[str, Any],
    error: type[Exception],
    fragment: str,
) -> None:
    with pytest.raises(error, match=fragment):
        _config(**overrides)


def test_masked_cnn_quantization_metadata_is_deterministic_and_exact_passes() -> None:
    expected = {
        "format": "int16",
        "weights_dtype": "int16",
        "activations_dtype": "int16",
        "bias_dtype": "int32",
        "accumulator": "int32",
        "accumulator_bits": 32,
        "accumulation": "exact_integer_dot_plus_bias_saturated_to_signed_int32",
        "weights_symmetric_range": [INT16_SYMMETRIC_MIN, INT16_SYMMETRIC_MAX],
        "activations_symmetric_range": [INT16_SYMMETRIC_MIN, INT16_SYMMETRIC_MAX],
        "weight_scale": "per_tensor_symmetric_rational",
        "activation_scale": "per_tensor_symmetric_rational_calibrated_on_validation_split",
        "bias_scale": "input_activation_scale_times_weight_scale",
        "scale_representation": "rational_numerator_over_denominator",
        "scale_significand_bits": 15,
        "rounding": "round-half-away-from-zero",
        "requantization": "exact_rational_round_div",
        "saturation": "symmetric_int16_tensors_and_signed_int32_accumulator",
        "leaky_relu_slope": {"numerator": 1, "denominator": 10},
        "raw_float_checkpoints_deployable": False,
    }

    quantization = masked_cnn_quantization_metadata()
    mutated = masked_cnn_quantization_metadata()
    mutated["format"] = "mutated"
    cast(list[int], mutated["weights_symmetric_range"])[0] = 0

    assert quantization == expected
    assert masked_cnn_quantization_metadata() == expected


def test_rational_scale_from_max_produces_exact_dyadic_scales_and_validates_inputs_passes() -> None:
    assert rational_scale_from_max(0.0) == RationalScale(numerator=1, denominator=1 << 15)
    assert rational_scale_from_max(0.0) == rational_scale_from_max(0)
    for maximum in (1.0, 2.0, 255.0, 1000.0):
        scale = rational_scale_from_max(maximum)
        assert 0 < scale.numerator < 1 << SCALE_SIGNIFICAND_BITS
        assert scale.denominator > 0
        assert scale.denominator & (scale.denominator - 1) == 0
        assert math.gcd(scale.numerator, scale.denominator) == 1
        quantized = quantize_symmetric_int16(np.asarray([maximum, -maximum]), scale)
        positive = int(quantized[0])
        assert positive in (INT16_SYMMETRIC_MAX - 1, INT16_SYMMETRIC_MAX)
        assert int(quantized[1]) == -positive
        assert rational_scale_from_max(maximum) == scale
    assert rational_scale_from_max(1.0) == RationalScale(
        numerator=rational_scale_from_max(2.0).numerator,
        denominator=2 * rational_scale_from_max(2.0).denominator,
    )

    with pytest.raises(ValueError, match="non-negative"):
        rational_scale_from_max(-1.0)
    for non_finite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="non-finite"):
            rational_scale_from_max(non_finite)
    for invalid in (True, "1", None):
        with pytest.raises(TypeError, match=r"max_abs must be a real number"):
            rational_scale_from_max(cast(float, invalid))


def test_quantize_symmetric_int16_and_int32_match_hand_computable_rounding_passes() -> None:
    int16_scale = RationalScale(numerator=1, denominator=2)
    int16_values = np.asarray(
        [0.0, 0.25, 0.75, -0.25, -0.75, 1.0, 40000.0, -40000.0],
        dtype=np.float64,
    )
    int16_expected = np.asarray([0, 1, 2, -1, -2, 2, INT16_SYMMETRIC_MAX, INT16_SYMMETRIC_MIN])
    int32_scale = RationalScale(numerator=1, denominator=4)
    int32_values = np.asarray(
        [0.0, 0.125, 0.375, -0.125, -0.375, 1.0, 2e9, -2e9],
        dtype=np.float64,
    )
    int32_expected = np.asarray([0, 1, 2, -1, -2, 4, _INT32_MAX, _INT32_MIN], dtype=np.int64)

    int16_quantized = quantize_symmetric_int16(int16_values, int16_scale)
    int32_quantized = quantize_symmetric_int32(int32_values, int32_scale)

    assert int16_quantized.dtype == np.int16
    assert int32_quantized.dtype == np.int32
    np.testing.assert_array_equal(int16_quantized, int16_expected)
    np.testing.assert_array_equal(int32_quantized, int32_expected)

    rational_scale = RationalScale(numerator=3, denominator=2)
    np.testing.assert_array_equal(
        quantize_symmetric_int16(np.asarray([1.0, -1.0, 3.0], dtype=np.float64), rational_scale),
        [1, -1, 2],
    )


def test_quantize_symmetric_int16_and_int32_validation_rejects_invalid_inputs_fails() -> None:
    scale = RationalScale(numerator=1, denominator=2)
    for quantizer in (quantize_symmetric_int16, quantize_symmetric_int32):
        with pytest.raises(TypeError, match=r"values must be a numpy\.ndarray"):
            quantizer(cast(np.ndarray, [[1.0]]), scale)
        with pytest.raises(TypeError, match="real numeric dtype"):
            quantizer(np.asarray([True]), scale)
        with pytest.raises(TypeError, match="real numeric dtype"):
            quantizer(np.asarray([1.0 + 1.0j]), scale)
        for non_finite in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="Cannot quantize non-finite value"):
                quantizer(np.asarray([non_finite]), scale)


@pytest.mark.parametrize("channel", [0, 1, 2], ids=["G", "R", "B"])
def test_extract_masked_cnn_patches_matches_causal_mask_and_progressive_planes_passes(
    channel: int,
) -> None:
    image = build_image(height=5, width=5, seed=DEFAULT_SEED + channel)
    patches = extract_masked_cnn_patches(image, channel)

    assert patches.dtype == np.int64
    assert patches.shape == (5, 5, channel + 1, KERNEL_SIZE, KERNEL_SIZE)
    for row in range(5):
        for col in range(5):
            for plane in range(channel + 1):
                for kernel_row in range(KERNEL_SIZE):
                    for kernel_col in range(KERNEL_SIZE):
                        if plane == channel and not bool(
                            CAUSAL_KERNEL_MASK[kernel_row, kernel_col]
                        ):
                            assert int(patches[row, col, plane, kernel_row, kernel_col]) == 0
                            continue
                        row_offset = kernel_row - 2
                        col_offset = kernel_col - 2
                        target_row = row + row_offset
                        target_col = col + col_offset
                        expected = (
                            int(image[target_row, target_col, plane])
                            if 0 <= target_row < 5 and 0 <= target_col < 5
                            else 128
                        )
                        assert int(patches[row, col, plane, kernel_row, kernel_col]) == expected

    for invalid_channel in (-1, 3):
        with pytest.raises(ValueError, match="Channel index must be 0, 1 or 2"):
            extract_masked_cnn_patches(image, invalid_channel)


@pytest.mark.parametrize("channel", [0, 1, 2], ids=["G", "R", "B"])
def test_extract_masked_cnn_patches_ignore_non_causal_sentinels_passes(channel: int) -> None:
    cursor = (channel, 2, 3)
    sentinel_buffer = build_causal_buffer(
        height=4,
        width=5,
        cursor=cursor,
        seed=DEFAULT_SEED,
        sentinel=255,
    )
    mutated = mutate_non_causal(sentinel_buffer, cursor)

    sentinel_patch = extract_masked_cnn_patches(sentinel_buffer, channel)[2, 3]
    mutated_patch = extract_masked_cnn_patches(mutated, channel)[2, 3]

    np.testing.assert_array_equal(mutated_patch, sentinel_patch)
    current_plane = mutated_patch[channel]
    assert not bool(np.any(current_plane[~CAUSAL_KERNEL_MASK]))


def test_extract_masked_cnn_channel_data_returns_shared_med_residual_targets_passes() -> None:
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    loco = LocoIPredictor()
    pixel_count = 3 * 4
    for channel in range(3):
        patches, targets = extract_masked_cnn_channel_data(image, channel)

        assert patches.shape == (pixel_count, channel + 1, KERNEL_SIZE, KERNEL_SIZE)
        assert patches.dtype == np.int64
        assert targets.shape == (pixel_count,)
        assert targets.dtype == np.int64
        np.testing.assert_array_equal(
            patches,
            extract_masked_cnn_patches(image, channel).reshape(
                pixel_count, channel + 1, KERNEL_SIZE, KERNEL_SIZE
            ),
        )
        expected_targets = image[..., channel].astype(np.int64).reshape(-1) - loco.predict_channel(
            image, channel
        ).reshape(-1)
        np.testing.assert_array_equal(targets, expected_targets)
        np.testing.assert_array_equal(
            targets,
            extract_target_plane(image, channel).reshape(-1),
        )


@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
def test_build_masked_cnn_network_covers_16_grid_architectures_passes() -> None:
    torch = import_module("torch")
    for config in enumerate_masked_cnn_configs():
        network = build_masked_cnn_network(config, channel="B")
        layers = list(network.layers)
        output_channels = 1 if config.loss == LOSS_L1 else 2
        expected_parameters = (
            config.hidden_channels * 3 * 25
            + config.hidden_channels
            + (config.layers - 2)
            * (config.hidden_channels * config.hidden_channels + config.hidden_channels)
            + output_channels * config.hidden_channels
            + output_channels
        )

        assert len(layers) == config.layers
        assert all(isinstance(layer, torch.nn.Conv2d) for layer in layers)
        assert layers[0].in_channels == 3
        assert layers[0].out_channels == config.hidden_channels
        assert layers[0].kernel_size == (5, 5)
        for layer in layers[1:]:
            assert layer.kernel_size == (1, 1)
        for layer in layers[1:-1]:
            assert layer.out_channels == config.hidden_channels
        assert layers[-1].out_channels == output_channels
        assert sum(parameter.numel() for parameter in network.parameters()) == expected_parameters
        with torch.no_grad():
            output = network(torch.zeros((2, 3, 5, 5), dtype=torch.float32))
        assert output.shape == (2, output_channels)


@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
@pytest.mark.parametrize(
    ("channel", "input_planes"),
    [("G", 1), ("R", 2), ("B", 3)],
    ids=["G", "R", "B"],
)
def test_build_masked_cnn_network_uses_progressive_channel_input_planes_passes(
    channel: str,
    input_planes: int,
) -> None:
    torch = import_module("torch")
    config = _config(layers=3, hidden_channels=32, loss=LOSS_LAPLACE_NLL, learning_rate=3e-4)
    network = build_masked_cnn_network(config, channel=channel)

    assert network.layers[0].in_channels == input_planes
    assert network.layers[-1].out_channels == 2
    with torch.no_grad():
        output = network(torch.zeros((1, input_planes, 5, 5), dtype=torch.float32))
    assert output.shape == (1, 2)


@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
def test_build_masked_cnn_network_masks_only_current_channel_forbidden_offsets_passes() -> None:
    torch = import_module("torch")
    config = _config(layers=2, hidden_channels=32, loss=LOSS_L1)
    network = build_masked_cnn_network(config, channel="B")
    causal_mask = torch.from_numpy(np.array(CAUSAL_KERNEL_MASK, copy=True))
    inputs = torch.ones((1, 3, 5, 5), dtype=torch.float32)

    with torch.no_grad():
        baseline = network(inputs)
        first_weight = network.layers[0].weight
        first_weight[:, 2, ~causal_mask] = 5
        forbidden_weights_changed = network(inputs)
        first_weight[:, 0, 4, 4] = first_weight[:, 0, 4, 4] + 10
        previous_channel_changed = network(inputs)

    assert torch.equal(forbidden_weights_changed, baseline)
    assert not torch.equal(previous_channel_changed, baseline)


@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
def test_build_masked_cnn_network_seeded_construction_is_deterministic_passes() -> None:
    torch = import_module("torch")
    config = _config(layers=3, hidden_channels=64, loss=LOSS_LAPLACE_NLL, learning_rate=3e-4)
    first = build_masked_cnn_network(config, channel="B")
    second = build_masked_cnn_network(config, channel="B")
    other = build_masked_cnn_network(_config(seed=7), channel="B")

    for name, tensor in first.state_dict().items():
        assert torch.equal(tensor, second.state_dict()[name])
    assert not torch.equal(first.layers[0].weight, other.layers[0].weight)


def test_build_masked_cnn_network_validation_rejects_invalid_config_and_channel_fails() -> None:
    with pytest.raises(TypeError, match="config must be a MaskedCNNConfig"):
        build_masked_cnn_network(cast(MaskedCNNConfig, object()), channel="G")
    with pytest.raises(ValueError, match="Unsupported channel"):
        build_masked_cnn_network(_config(), channel="X")


def test_serialize_masked_cnn_channel_artifact_rejects_invalid_type_fails() -> None:
    with pytest.raises(TypeError, match="must be a MaskedCNNChannelModel"):
        serialize_masked_cnn_channel_artifact(cast(MaskedCNNChannelModel, object()))


@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
def test_serialize_masked_cnn_channel_artifact_is_torch_safe_and_roundtrips_passes() -> None:
    torch = import_module("torch")
    model = build_masked_cnn_channel_model("R", layer_count=3, loss=LOSS_LAPLACE_NLL)

    artifact = serialize_masked_cnn_channel_artifact(model)
    restored = deserialize_masked_cnn_channel_artifact("R", artifact)

    assert set(artifact) == {
        "format",
        "format_version",
        "quantization_format",
        "channel",
        "loss",
        "feature_contract_version",
        "layers",
    }
    assert artifact["format"] == MASKED_CNN_ARTIFACT_FORMAT
    assert artifact["format_version"] == MASKED_CNN_FORMAT_VERSION
    assert artifact["quantization_format"] == "int16"
    assert artifact["channel"] == "R"
    assert artifact["loss"] == LOSS_LAPLACE_NLL
    assert artifact["feature_contract_version"] == FEATURE_CONTRACT_VERSION
    raw_layers = cast(list[dict[str, object]], artifact["layers"])
    assert len(raw_layers) == len(model.layers)
    for raw_layer, layer in zip(raw_layers, model.layers, strict=True):
        assert set(raw_layer) == {
            "kind",
            "in_channels",
            "out_channels",
            "kernel_size",
            "weights",
            "bias",
            "input_scale",
            "weight_scale",
            "output_scale",
        }
        weights = cast(Any, raw_layer["weights"])
        bias = cast(Any, raw_layer["bias"])
        assert isinstance(weights, torch.Tensor)
        assert isinstance(bias, torch.Tensor)
        assert weights.dtype is torch.int16
        assert bias.dtype is torch.int32
        assert torch.equal(weights, torch.from_numpy(layer.weights_q.copy()))
        assert torch.equal(bias, torch.from_numpy(layer.bias_q.copy()))
        assert raw_layer["input_scale"] == {
            "numerator": layer.input_scale.numerator,
            "denominator": layer.input_scale.denominator,
        }
        assert raw_layer["weight_scale"] == {
            "numerator": layer.weight_scale.numerator,
            "denominator": layer.weight_scale.denominator,
        }
        assert raw_layer["output_scale"] == {
            "numerator": layer.output_scale.numerator,
            "denominator": layer.output_scale.denominator,
        }
    assert isinstance(restored, MaskedCNNChannelModel)
    assert restored.channel == model.channel
    assert restored.loss == model.loss
    for restored_layer, original_layer in zip(restored.layers, model.layers, strict=True):
        assert isinstance(restored_layer, MaskedCNNLayer)
        np.testing.assert_array_equal(restored_layer.weights_q, original_layer.weights_q)
        np.testing.assert_array_equal(restored_layer.bias_q, original_layer.bias_q)
        assert restored_layer.input_scale == original_layer.input_scale
        assert restored_layer.weight_scale == original_layer.weight_scale
        assert restored_layer.output_scale == original_layer.output_scale
    with pytest.raises(ValueError, match="artifact declares channel 'R'"):
        deserialize_masked_cnn_channel_artifact("G", artifact)


def test_save_masked_cnn_bundle_rejects_bad_mappings_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = build_masked_cnn_channel_models()
    monkeypatch.setattr(training_masked_cnn, "import_module", _missing_torch)
    with pytest.raises(TypeError, match="channel_models must be a mapping"):
        save_masked_cnn_bundle(
            tmp_path / "bad-list",
            cast(dict[str, MaskedCNNChannelModel], [("G", models["G"])]),
        )
    with pytest.raises(ValueError, match="exactly channels G, R and B"):
        save_masked_cnn_bundle(tmp_path / "bad-missing", {"G": models["G"], "R": models["R"]})
    with pytest.raises(ValueError, match="exactly channels G, R and B"):
        save_masked_cnn_bundle(tmp_path / "bad-extra", {**models, "X": models["G"]})
    with pytest.raises(TypeError, match="must be a MaskedCNNChannelModel"):
        save_masked_cnn_bundle(
            tmp_path / "bad-type",
            cast(dict[str, MaskedCNNChannelModel], {**models, "B": object()}),
        )
    with pytest.raises(
        ValueError,
        match="Channel 'R' mapping contains a model for channel 'G'",
    ):
        save_masked_cnn_bundle(
            tmp_path / "bad-channel",
            {"G": models["G"], "R": models["G"], "B": models["B"]},
        )


@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
def test_save_masked_cnn_bundle_writes_validated_pt_metadata_passes(tmp_path: Path) -> None:
    models = build_masked_cnn_channel_models(layer_count=3, hidden_channels=4)
    config = _config(layers=3, hidden_channels=32, loss=LOSS_L1)
    provenance = MaskedCNNBundleProvenance(
        dataset_files=("01.png", "02.png"),
        seed=42,
        split={"rule": "per_image_pixels", "train_fraction": 0.9},
        tuning={"selected_hyperparameters": config.as_metadata()},
        architecture={"type": "masked_cnn"},
        hyperparameters=config.as_metadata(),
    )

    metadata = save_masked_cnn_bundle(
        tmp_path / "models",
        models,
        version="v2",
        provenance=provenance,
    )
    bundle_dir = tmp_path / "models" / "masked_cnn" / "v2"

    assert {path.name for path in bundle_dir.iterdir()} == {
        "G.pt",
        "R.pt",
        "B.pt",
        METADATA_FILENAME,
    }
    assert metadata.predictor is PredictorIdType.MASKED_CNN
    assert metadata.predictor.value == "masked_cnn"
    assert metadata.version == "v2"
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.dataset_files == ["01.png", "02.png"]
    assert metadata.seed == 42
    assert metadata.split == {"rule": "per_image_pixels", "train_fraction": 0.9}
    assert metadata.tuning == {"selected_hyperparameters": config.as_metadata()}
    assert metadata.libraries == {
        "numpy": installed_version("numpy"),
        "torch": installed_version("torch"),
    }
    assert metadata.quantization["format"] == "int16"
    assert metadata.quantization["rounding"] == "round-half-away-from-zero"
    assert metadata.quantization["raw_float_checkpoints_deployable"] is False
    per_channel_scales = cast(
        dict[str, dict[str, object]], metadata.quantization["per_channel_scales"]
    )
    assert set(per_channel_scales) == set(CHANNEL_ORDER)
    for channel in CHANNEL_ORDER:
        channel_model = models[channel]
        layer_scales = [
            {"numerator": layer.input_scale.numerator, "denominator": layer.input_scale.denominator}
            for layer in channel_model.layers
        ]
        last_scale = channel_model.layers[-1].output_scale
        expected_activations = [
            *layer_scales,
            {"numerator": last_scale.numerator, "denominator": last_scale.denominator},
        ]
        expected_weights = [
            {
                "numerator": layer.weight_scale.numerator,
                "denominator": layer.weight_scale.denominator,
            }
            for layer in channel_model.layers
        ]
        assert per_channel_scales[channel] == {
            "activation_scales": expected_activations,
            "weight_scales": expected_weights,
        }
    assert metadata.architecture["type"] == "masked_cnn"
    assert metadata.architecture["feature_contract_version"] == FEATURE_CONTRACT_VERSION
    assert metadata.architecture["layers"] == 3
    assert metadata.architecture["hidden_channels"] == 4
    assert metadata.architecture["loss"] == LOSS_L1
    assert metadata.architecture["hyperparameters"] == config.as_metadata()
    architecture_channels = cast(dict[str, dict[str, object]], metadata.architecture["channels"])
    assert set(architecture_channels) == set(CHANNEL_ORDER)
    assert (
        validate_bundle(bundle_dir, expected_method="masked_cnn", expected_version="v2") == metadata
    )

    loaded = load_bundle(bundle_dir)
    assert loaded.bundle_hash == metadata.bundle_hash
    for channel in CHANNEL_ORDER:
        loaded_model = channel_model_from_artifact(channel, loaded.channel(channel))
        np.testing.assert_array_equal(
            loaded_model.layers[0].weights_q,
            models[channel].layers[0].weights_q,
        )

    default_metadata = save_masked_cnn_bundle(tmp_path / "default-models", models)
    assert default_metadata.version == DEFAULT_VERSION == "v1"
    assert default_metadata.dataset_files == []
    assert default_metadata.seed == TRAINING_SEED
    assert (tmp_path / "default-models" / "masked_cnn" / "v1" / METADATA_FILENAME).is_file()


def test_missing_torch_training_and_serialization_raise_models_group_hint_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(training_masked_cnn, "import_module", _missing_torch)
    models = build_masked_cnn_channel_models()
    image = build_image(height=2, width=2, seed=DEFAULT_SEED)
    patches, targets = extract_masked_cnn_channel_data(image, 0)
    operations = (
        lambda: build_masked_cnn_network(_config(), channel="G"),
        lambda: serialize_masked_cnn_channel_artifact(models["G"]),
        lambda: save_masked_cnn_bundle(tmp_path / "models", models),
        lambda: fit_masked_cnn_channel(
            patches,
            targets,
            patches,
            targets,
            channel="G",
            config=_config(),
        ),
        lambda: quantize_masked_cnn_channel(
            cast(Any, object()),
            channel="G",
            config=_config(),
            validation_patches=patches,
        ),
    )
    for operation in operations:
        with pytest.raises(ImportError, match=re.escape(MISSING_TORCH_MESSAGE)) as exc_info:
            operation()
        assert "uv sync --group models" in str(exc_info.value)


def test_fit_masked_cnn_channel_validation_rejects_malformed_inputs_before_torch_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unexpected_import(name: str) -> Any:
        raise AssertionError(f"unexpected torch import {name}")

    monkeypatch.setattr(training_masked_cnn, "import_module", _unexpected_import)
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    patches, targets = extract_masked_cnn_channel_data(image, 0)
    config = _config()

    with pytest.raises(TypeError, match="config must be a MaskedCNNConfig"):
        fit_masked_cnn_channel(
            patches,
            targets,
            patches,
            targets,
            channel="G",
            config=cast(MaskedCNNConfig, object()),
        )
    with pytest.raises(ValueError, match="Unsupported channel"):
        fit_masked_cnn_channel(patches, targets, patches, targets, channel="X", config=config)
    with pytest.raises(TypeError, match=r"train_patches must be a numpy\.ndarray"):
        fit_masked_cnn_channel(
            cast(np.ndarray, patches.tolist()),
            targets,
            patches,
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="train_patches must be 4-D"):
        fit_masked_cnn_channel(
            patches.reshape(-1),
            targets,
            patches,
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(TypeError, match="train_patches must have an integer dtype"):
        fit_masked_cnn_channel(
            patches.astype(np.float32),
            targets,
            patches,
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="at least one train_patches sample"):
        fit_masked_cnn_channel(
            np.zeros((0, 1, KERNEL_SIZE, KERNEL_SIZE), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            patches,
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="train_patches trailing shape"):
        fit_masked_cnn_channel(
            patches[:, :, :-1, :],
            targets,
            patches,
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(TypeError, match=r"targets must be a numpy\.ndarray"):
        fit_masked_cnn_channel(
            patches,
            cast(np.ndarray, targets.tolist()),
            patches,
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="targets must be 1-D"):
        fit_masked_cnn_channel(
            patches,
            targets.reshape(-1, 1),
            patches,
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(TypeError, match="targets must have an integer dtype"):
        fit_masked_cnn_channel(
            patches,
            targets.astype(np.float32),
            patches,
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="Target count"):
        fit_masked_cnn_channel(
            patches,
            targets[:-1],
            patches,
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="validation_patches trailing shape"):
        fit_masked_cnn_channel(
            patches,
            targets,
            patches[:, :, :-1, :],
            targets,
            channel="G",
            config=config,
        )
    with pytest.raises(ValueError, match="Target count"):
        fit_masked_cnn_channel(
            patches,
            targets,
            patches,
            targets[:-1],
            channel="G",
            config=config,
        )
