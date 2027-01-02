import copy
import importlib
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from pytest_mock import MockerFixture

from jpg_compress.contracts import PredictorIdType
from jpg_compress.format import (
    LoadedModelBundle,
    load_bundle,
    validate_bundle,
    validate_metadata,
)
from jpg_compress.format.artifacts import DEFAULT_VERSION, METADATA_FILENAME
from jpg_compress.predictors import MASKED_CNN_ID, Predictor
from jpg_compress.predictors.features import FEATURE_CONTRACT_VERSION
from jpg_compress.predictors.masked_cnn import (
    ACCUMULATOR_BITS,
    CAUSAL_KERNEL_MASK,
    CAUSAL_KERNEL_OFFSETS,
    INT16_SYMMETRIC_MAX,
    INT16_SYMMETRIC_MIN,
    KERNEL_SIZE,
    LAYER_KIND_MASKED_CONV,
    LAYER_KIND_POINTWISE,
    LEAKY_RELU_SLOPE_DENOMINATOR,
    LEAKY_RELU_SLOPE_NUMERATOR,
    LOSS_L1,
    LOSS_LAPLACE_NLL,
    MASKED_CNN_ARTIFACT_FORMAT,
    MASKED_CNN_FORMAT_VERSION,
    MASKED_CNN_LOSSES,
    POINTWISE_KERNEL_SIZE,
    PREDICTOR_ID,
    QUANTIZATION_FORMAT,
    MaskedCNNChannelModel,
    MaskedCNNLayer,
    MaskedCNNPredictor,
    RationalScale,
    channel_model_from_artifact,
    create_masked_cnn_predictor,
    quantize_activation_scalar,
    requantize_activation_scalar,
)
from jpg_compress.training.masked_cnn import extract_masked_cnn_patches
from jpg_compress.utils.pixels import (
    CHANNEL_B,
    CHANNEL_G,
    CHANNEL_R,
    Cursor,
    iter_channel_traversal,
    iter_traversal,
)
from tests.factories import (
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_causal_buffer,
    build_image,
    build_masked_cnn_channel_model,
    build_masked_cnn_channel_models,
    build_masked_cnn_layer,
    build_model_metadata,
    build_sample_image,
    mutate_non_causal,
    write_masked_cnn_bundle,
)

HAS_TORCH = find_spec("torch") is not None
TORCH_SKIP_REASON = (
    "torch is not installed; run `uv sync --group models` to enable masked_cnn save/load tests"
)
CHANNELS = (CHANNEL_G, CHANNEL_R, CHANNEL_B)
_ONE = RationalScale(numerator=1, denominator=1)


def _bundle(
    models: dict[str, MaskedCNNChannelModel],
    *,
    feature_contract_version: str = FEATURE_CONTRACT_VERSION,
    channels: object | None = None,
) -> LoadedModelBundle:
    metadata = validate_metadata(
        build_model_metadata(
            method="masked_cnn",
            overrides={"feature_contract_version": feature_contract_version},
        )
    )
    return LoadedModelBundle(
        predictor=PredictorIdType.MASKED_CNN,
        version=DEFAULT_VERSION,
        bundle_hash=metadata.bundle_hash,
        bundle_dir=Path("unused"),
        metadata=metadata,
        channels=models if channels is None else cast(dict[str, object], channels),
    )


def _predictor(models: dict[str, MaskedCNNChannelModel]) -> MaskedCNNPredictor:
    return create_masked_cnn_predictor(bundle=_bundle(models))


def _artifact_mapping(model: MaskedCNNChannelModel) -> dict[str, object]:
    return {
        "format": MASKED_CNN_ARTIFACT_FORMAT,
        "format_version": MASKED_CNN_FORMAT_VERSION,
        "quantization_format": QUANTIZATION_FORMAT,
        "channel": model.channel,
        "loss": model.loss,
        "feature_contract_version": model.feature_contract_version,
        "layers": [
            {
                "kind": layer.kind,
                "in_channels": layer.in_channels,
                "out_channels": layer.out_channels,
                "kernel_size": layer.kernel_size,
                "weights": layer.weights_q.copy(),
                "bias": layer.bias_q.copy(),
                "input_scale": {
                    "numerator": layer.input_scale.numerator,
                    "denominator": layer.input_scale.denominator,
                },
                "weight_scale": {
                    "numerator": layer.weight_scale.numerator,
                    "denominator": layer.weight_scale.denominator,
                },
                "output_scale": {
                    "numerator": layer.output_scale.numerator,
                    "denominator": layer.output_scale.denominator,
                },
            }
            for layer in model.layers
        ],
    }


def _first_layer_with_weights(
    model: MaskedCNNChannelModel,
    weights: np.ndarray,
) -> MaskedCNNLayer:
    first = model.layers[0]
    return MaskedCNNLayer(
        kind=first.kind,
        in_channels=first.in_channels,
        out_channels=first.out_channels,
        kernel_size=first.kernel_size,
        weights_q=weights,
        bias_q=first.bias_q,
        input_scale=first.input_scale,
        weight_scale=first.weight_scale,
        output_scale=first.output_scale,
    )


def _g_hand_model(
    *,
    first_weight: int = 2,
    first_bias: int = 1,
    first_output_scale: RationalScale = _ONE,
    second_weight: int = 3,
    second_bias: int = -5,
) -> MaskedCNNChannelModel:
    first_weights = np.zeros((1, 1, KERNEL_SIZE, KERNEL_SIZE), dtype=np.int16)
    first_weights[0, 0, 2, 1] = first_weight
    first = build_masked_cnn_layer(
        kind=LAYER_KIND_MASKED_CONV,
        in_channels=1,
        out_channels=1,
        weights_q=first_weights,
        bias_q=np.asarray([first_bias], dtype=np.int32),
        input_scale=_ONE,
        weight_scale=_ONE,
        output_scale=first_output_scale,
    )
    second = build_masked_cnn_layer(
        kind=LAYER_KIND_POINTWISE,
        in_channels=1,
        out_channels=1,
        weights_q=np.full((1, 1, 1, 1), second_weight, dtype=np.int16),
        bias_q=np.asarray([second_bias], dtype=np.int32),
        input_scale=first_output_scale,
        weight_scale=_ONE,
        output_scale=_ONE,
    )
    return build_masked_cnn_channel_model("G", layers=(first, second))


def test_masked_cnn_constants_and_predictor_id_contract_passes() -> None:
    assert MASKED_CNN_ID == "masked_cnn"
    assert PREDICTOR_ID == MASKED_CNN_ID
    assert QUANTIZATION_FORMAT == "int16"
    assert MASKED_CNN_ARTIFACT_FORMAT == "masked_cnn_int16"
    assert MASKED_CNN_FORMAT_VERSION == 1
    assert INT16_SYMMETRIC_MAX == 32767
    assert INT16_SYMMETRIC_MIN == -32767
    assert ACCUMULATOR_BITS == 32
    assert KERNEL_SIZE == 5
    assert POINTWISE_KERNEL_SIZE == 1
    assert LEAKY_RELU_SLOPE_NUMERATOR == 1
    assert LEAKY_RELU_SLOPE_DENOMINATOR == 10
    assert LOSS_L1 == "l1"
    assert LOSS_LAPLACE_NLL == "laplace_nll"
    assert MASKED_CNN_LOSSES == (LOSS_L1, LOSS_LAPLACE_NLL)


def test_causal_kernel_mask_and_offsets_are_strictly_causal_passes() -> None:
    expected = np.zeros((5, 5), dtype=np.bool_)
    expected[:2, :] = True
    expected[2, :2] = True

    np.testing.assert_array_equal(CAUSAL_KERNEL_MASK, expected)
    assert CAUSAL_KERNEL_MASK.dtype == np.bool_
    assert not CAUSAL_KERNEL_MASK.flags.writeable
    assert len(CAUSAL_KERNEL_OFFSETS) == 12
    assert CAUSAL_KERNEL_OFFSETS == (
        (-2, -2),
        (-2, -1),
        (-2, 0),
        (-2, 1),
        (-2, 2),
        (-1, -2),
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (-1, 2),
        (0, -2),
        (0, -1),
    )
    assert all(dr < 0 or (dr == 0 and dc < 0) for dr, dc in CAUSAL_KERNEL_OFFSETS)
    assert (0, 0) not in CAUSAL_KERNEL_OFFSETS


def test_masked_cnn_quantization_helpers_match_hand_computable_cases_passes() -> None:
    assert RationalScale(numerator=1, denominator=2) == RationalScale(1, 2)
    for numerator, denominator in ((0, 1), (-1, 1), (1, 0), (True, 1), (1, True)):
        with pytest.raises(ValueError, match="positive integer"):
            RationalScale(numerator=numerator, denominator=denominator)

    scale = RationalScale(numerator=3, denominator=2)
    activation_cases = (
        (0, 0),
        (1, 1),
        (2, 1),
        (3, 2),
        (-1, -1),
        (-2, -1),
        (-3, -2),
        (10_000_000, INT16_SYMMETRIC_MAX),
        (-10_000_000, INT16_SYMMETRIC_MIN),
    )
    for value, expected in activation_cases:
        assert quantize_activation_scalar(value, scale) == expected

    requantize_cases = (
        (0, 0),
        (1, 1),
        (2, 1),
        (3, 2),
        (-1, 0),
        (-9, 0),
        (-10, -1),
        (-30, -2),
        (1_000_000, INT16_SYMMETRIC_MAX),
        (-1_000_000, INT16_SYMMETRIC_MIN),
    )
    for accumulator, expected in requantize_cases:
        assert (
            requantize_activation_scalar(
                accumulator,
                positive_ratio_num=1,
                positive_ratio_den=2,
                negative_ratio_num=1,
                negative_ratio_den=20,
            )
            == expected
        )
    assert (
        requantize_activation_scalar(
            -5,
            positive_ratio_num=1,
            positive_ratio_den=1,
            negative_ratio_num=1,
            negative_ratio_den=10,
        )
        == -1
    )

    layer = build_masked_cnn_layer(
        kind=LAYER_KIND_MASKED_CONV,
        in_channels=1,
        out_channels=1,
        input_scale=RationalScale(2, 3),
        weight_scale=RationalScale(5, 7),
        output_scale=RationalScale(1, 4),
    )
    assert layer.preactivation_scale == RationalScale(10, 21)
    assert (layer.positive_ratio_num, layer.positive_ratio_den) == (40, 21)
    assert (layer.negative_ratio_num, layer.negative_ratio_den) == (4, 21)


def test_masked_cnn_layer_validation_and_immutability_contract_passes() -> None:
    valid = build_masked_cnn_layer(
        kind=LAYER_KIND_MASKED_CONV,
        in_channels=2,
        out_channels=3,
    )
    assert valid.weights_q.dtype == np.int16
    assert valid.bias_q.dtype == np.int32
    assert not valid.weights_q.flags.writeable
    assert not valid.bias_q.flags.writeable
    assert valid.weights_q.shape == (3, 2, 5, 5)
    assert valid.bias_q.shape == (3,)

    with pytest.raises(ValueError, match="Unsupported masked CNN layer kind"):
        build_masked_cnn_layer(kind="bogus")
    with pytest.raises(ValueError, match="requires kernel size 5"):
        MaskedCNNLayer(
            kind=LAYER_KIND_MASKED_CONV,
            in_channels=1,
            out_channels=1,
            kernel_size=1,
            weights_q=np.zeros((1, 1, 1, 1), dtype=np.int16),
            bias_q=np.zeros((1,), dtype=np.int32),
            input_scale=_ONE,
            weight_scale=_ONE,
            output_scale=_ONE,
        )
    with pytest.raises(ValueError, match="requires kernel size 1"):
        MaskedCNNLayer(
            kind=LAYER_KIND_POINTWISE,
            in_channels=1,
            out_channels=1,
            kernel_size=5,
            weights_q=np.zeros((1, 1, 5, 5), dtype=np.int16),
            bias_q=np.zeros((1,), dtype=np.int32),
            input_scale=_ONE,
            weight_scale=_ONE,
            output_scale=_ONE,
        )
    for in_channels, out_channels in ((0, 1), (1, 0), (True, 1), (1, True)):
        with pytest.raises(ValueError, match="positive integer"):
            MaskedCNNLayer(
                kind=LAYER_KIND_MASKED_CONV,
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=KERNEL_SIZE,
                weights_q=np.zeros((1, 1, 5, 5), dtype=np.int16),
                bias_q=np.zeros((1,), dtype=np.int32),
                input_scale=_ONE,
                weight_scale=_ONE,
                output_scale=_ONE,
            )
    with pytest.raises(TypeError, match=r"weights must be a numpy\.ndarray"):
        build_masked_cnn_layer(
            in_channels=1,
            out_channels=1,
            weights_q=cast(np.ndarray, [[[[1]]]]),
        )
    with pytest.raises(TypeError, match="weights must use dtype int16"):
        build_masked_cnn_layer(
            in_channels=1,
            out_channels=1,
            weights_q=np.zeros((1, 1, 5, 5), dtype=np.int32),
        )
    with pytest.raises(ValueError, match="weights shape mismatch"):
        build_masked_cnn_layer(
            in_channels=1,
            out_channels=1,
            weights_q=np.zeros((1, 1, 3, 3), dtype=np.int16),
        )
    with pytest.raises(TypeError, match="bias must use dtype int32"):
        build_masked_cnn_layer(
            in_channels=1,
            out_channels=1,
            bias_q=np.zeros((1,), dtype=np.int64),
        )
    with pytest.raises(ValueError, match="bias shape mismatch"):
        build_masked_cnn_layer(
            in_channels=1,
            out_channels=1,
            bias_q=np.zeros((2,), dtype=np.int32),
        )


def test_masked_cnn_channel_model_validation_rejects_malformed_architectures_fails() -> None:
    valid_g = build_masked_cnn_channel_model("G")
    first = valid_g.layers[0]
    second = valid_g.layers[1]
    with pytest.raises(ValueError, match="channel must be one of"):
        MaskedCNNChannelModel(channel="X", layers=valid_g.layers)
    with pytest.raises(ValueError, match="Unsupported masked CNN loss"):
        build_masked_cnn_channel_model("G", loss="huber")
    with pytest.raises(ValueError, match="feature contract version must be"):
        MaskedCNNChannelModel(
            channel="G",
            layers=valid_g.layers,
            feature_contract_version="v2",
        )
    with pytest.raises(ValueError, match="format version must be"):
        MaskedCNNChannelModel(channel="G", layers=valid_g.layers, format_version=2)
    with pytest.raises(ValueError, match="requires at least two layers"):
        MaskedCNNChannelModel(channel="G", layers=(first,))
    with pytest.raises(ValueError, match="requires at least two layers"):
        MaskedCNNChannelModel(channel="G", layers=cast(Any, [first, second]))
    with pytest.raises(TypeError, match="must be MaskedCNNLayer instances"):
        MaskedCNNChannelModel(
            channel="G",
            layers=cast(tuple[MaskedCNNLayer, ...], (first, object())),
        )

    pointwise_first = build_masked_cnn_layer(
        kind=LAYER_KIND_POINTWISE,
        in_channels=1,
        out_channels=1,
        input_scale=_ONE,
        weight_scale=_ONE,
        output_scale=_ONE,
    )
    with pytest.raises(ValueError, match="first layer must be a masked 5x5 convolution"):
        build_masked_cnn_channel_model("G", layers=(pointwise_first, pointwise_first))
    wrong_input = build_masked_cnn_layer(
        kind=LAYER_KIND_MASKED_CONV,
        in_channels=2,
        out_channels=4,
    )
    with pytest.raises(ValueError, match="expects 1 input planes"):
        build_masked_cnn_channel_model(
            "G",
            layers=(wrong_input, build_masked_cnn_layer(kind=LAYER_KIND_POINTWISE, in_channels=4)),
        )
    masked_second = build_masked_cnn_layer(
        kind=LAYER_KIND_MASKED_CONV,
        in_channels=4,
        out_channels=1,
    )
    with pytest.raises(ValueError, match="layers after the first must be pointwise"):
        build_masked_cnn_channel_model("G", layers=(first, masked_second))
    wrong_hidden = build_masked_cnn_layer(
        kind=LAYER_KIND_POINTWISE,
        in_channels=4,
        out_channels=5,
        input_scale=first.output_scale,
        weight_scale=_ONE,
        output_scale=first.output_scale,
    )
    final = build_masked_cnn_layer(
        kind=LAYER_KIND_POINTWISE,
        in_channels=5,
        out_channels=1,
        input_scale=first.output_scale,
        weight_scale=_ONE,
        output_scale=first.output_scale,
    )
    with pytest.raises(ValueError, match="expects 4 input channels"):
        build_masked_cnn_channel_model("G", layers=(first, final))
    with pytest.raises(ValueError, match="must preserve hidden width"):
        build_masked_cnn_channel_model("G", layers=(first, wrong_hidden, final))
    wrong_scale = build_masked_cnn_layer(
        kind=LAYER_KIND_POINTWISE,
        in_channels=4,
        out_channels=1,
        input_scale=RationalScale(1, 2),
        weight_scale=_ONE,
        output_scale=RationalScale(1, 2),
    )
    with pytest.raises(ValueError, match="activation scales must match"):
        build_masked_cnn_channel_model("G", layers=(first, wrong_scale))
    two_outputs = build_masked_cnn_layer(
        kind=LAYER_KIND_POINTWISE,
        in_channels=4,
        out_channels=2,
        input_scale=first.output_scale,
        weight_scale=_ONE,
        output_scale=first.output_scale,
    )
    single_output = build_masked_cnn_layer(
        kind=LAYER_KIND_POINTWISE,
        in_channels=4,
        out_channels=1,
        input_scale=first.output_scale,
        weight_scale=_ONE,
        output_scale=first.output_scale,
    )
    with pytest.raises(ValueError, match="requires 1 output channel"):
        build_masked_cnn_channel_model("G", layers=(first, two_outputs), loss=LOSS_L1)
    with pytest.raises(ValueError, match="requires 2 output channel"):
        build_masked_cnn_channel_model("G", layers=(first, single_output), loss=LOSS_LAPLACE_NLL)


@pytest.mark.parametrize(
    "channel",
    CHANNEL_ORDER,
    ids=["G", "R", "B"],
)
def test_masked_cnn_model_rejects_nonzero_current_channel_forbidden_weights_fails(
    channel: str,
) -> None:
    model = build_masked_cnn_channel_model(channel)
    channel_index = CHANNEL_ORDER.index(channel)
    weights = model.layers[0].weights_q.copy()
    weights[:, channel_index, ~CAUSAL_KERNEL_MASK] = 1
    invalid_first = _first_layer_with_weights(model, weights)

    with pytest.raises(ValueError, match="zero at current and future kernel offsets"):
        build_masked_cnn_channel_model(channel, layers=(invalid_first, model.layers[1]))


def test_masked_cnn_model_allows_unmasked_previous_channel_kernel_weights_passes() -> None:
    for channel, channel_index in (("R", 1), ("B", 2)):
        model = build_masked_cnn_channel_model(channel)
        weights = model.layers[0].weights_q.copy()
        for plane in range(channel_index):
            weights[:, plane, :, :] = 1
        valid_first = _first_layer_with_weights(model, weights)

        rebuilt = build_masked_cnn_channel_model(
            channel,
            layers=(valid_first, model.layers[1]),
        )

        assert rebuilt.layers[0].in_channels == channel_index + 1
        np.testing.assert_array_equal(
            rebuilt.layers[0].weights_q[:, :channel_index], weights[:, :channel_index]
        )


def test_masked_cnn_channel_model_from_artifact_accepts_valid_and_rejects_malformed_fails(  # noqa: PLR0915 - one table pins malformed artifacts
) -> None:
    models = build_masked_cnn_channel_models()
    for channel in CHANNEL_ORDER:
        model = models[channel]
        loaded = channel_model_from_artifact(channel, _artifact_mapping(model))
        assert isinstance(loaded, MaskedCNNChannelModel)
        assert loaded.channel == channel
        assert loaded.loss == model.loss
        assert len(loaded.layers) == len(model.layers)
        for loaded_layer, original_layer in zip(loaded.layers, model.layers, strict=True):
            np.testing.assert_array_equal(loaded_layer.weights_q, original_layer.weights_q)
            np.testing.assert_array_equal(loaded_layer.bias_q, original_layer.bias_q)
            assert loaded_layer.input_scale == original_layer.input_scale
            assert loaded_layer.weight_scale == original_layer.weight_scale
            assert loaded_layer.output_scale == original_layer.output_scale
        assert channel_model_from_artifact(channel, model) is model

    model = models["G"]
    with pytest.raises(ValueError, match="Unsupported channel"):
        channel_model_from_artifact("X", _artifact_mapping(model))
    with pytest.raises(ValueError, match="contains a model for"):
        channel_model_from_artifact("R", model)
    with pytest.raises(TypeError, match="must be a mapping"):
        channel_model_from_artifact("G", object())
    with pytest.raises(ValueError, match="artifact keys mismatch"):
        channel_model_from_artifact("G", {"state": [1]})
    with pytest.raises(ValueError, match="Raw training checkpoints are not deployment artifacts"):
        channel_model_from_artifact("G", {"state_dict": {"weights": [1]}})

    def invalid_mapping(mutator: Any) -> dict[str, object]:
        artifact = copy.deepcopy(_artifact_mapping(model))
        mutator(artifact)
        return artifact

    def set_format(artifact: dict[str, object]) -> None:
        artifact["format"] = "other"

    def set_format_version(artifact: dict[str, object]) -> None:
        artifact["format_version"] = True

    def set_quantization(artifact: dict[str, object]) -> None:
        artifact["quantization_format"] = "float32"

    def set_channel(artifact: dict[str, object]) -> None:
        artifact["channel"] = "R"

    def set_loss(artifact: dict[str, object]) -> None:
        artifact["loss"] = 1

    def set_feature_version(artifact: dict[str, object]) -> None:
        artifact["feature_contract_version"] = 1

    def set_layers_string(artifact: dict[str, object]) -> None:
        artifact["layers"] = "layers"

    def set_layer_type(artifact: dict[str, object]) -> None:
        layers = cast(list[object], artifact["layers"])
        layers[0] = object()

    def set_layer_keys(artifact: dict[str, object]) -> None:
        layers = cast(list[dict[str, object]], artifact["layers"])
        layers[0]["extra"] = 1

    def set_float_weights(artifact: dict[str, object]) -> None:
        layers = cast(list[dict[str, object]], artifact["layers"])
        layers[0]["weights"] = np.zeros((4, 1, 5, 5), dtype=np.float32)

    def set_int64_bias(artifact: dict[str, object]) -> None:
        layers = cast(list[dict[str, object]], artifact["layers"])
        layers[0]["bias"] = np.zeros((4,), dtype=np.int64)

    def set_layer_kind(artifact: dict[str, object]) -> None:
        layers = cast(list[dict[str, object]], artifact["layers"])
        layers[0]["kind"] = 1

    def set_layer_channels(artifact: dict[str, object]) -> None:
        layers = cast(list[dict[str, object]], artifact["layers"])
        layers[0]["in_channels"] = True

    def set_scale_type(artifact: dict[str, object]) -> None:
        layers = cast(list[dict[str, object]], artifact["layers"])
        layers[0]["input_scale"] = object()

    def set_scale_keys(artifact: dict[str, object]) -> None:
        layers = cast(list[dict[str, object]], artifact["layers"])
        layers[0]["input_scale"] = {"numerator": 1}

    def set_scale_zero(artifact: dict[str, object]) -> None:
        layers = cast(list[dict[str, object]], artifact["layers"])
        layers[0]["input_scale"] = {"numerator": 0, "denominator": 1}

    expected_errors: tuple[tuple[Any, type[Exception], str], ...] = (
        (set_format, ValueError, "artifact format must be"),
        (set_format_version, ValueError, "format_version must be"),
        (set_quantization, ValueError, "quantization_format must be"),
        (set_channel, ValueError, "artifact declares channel"),
        (set_loss, TypeError, "loss must be a string"),
        (set_feature_version, TypeError, "feature_contract_version must be a string"),
        (set_layers_string, TypeError, "layers must be a sequence"),
        (set_layer_type, TypeError, "layer entry must be a mapping"),
        (set_layer_keys, ValueError, "layer keys mismatch"),
        (set_float_weights, TypeError, "Raw floating-point training checkpoints"),
        (set_int64_bias, TypeError, "bias must have dtype int32"),
        (set_layer_kind, TypeError, "layer kind must be a string"),
        (set_layer_channels, ValueError, "in_channels must be a positive integer"),
        (set_scale_type, TypeError, "input_scale must be a rational scale mapping"),
        (set_scale_keys, ValueError, "requires exactly numerator and denominator"),
        (set_scale_zero, ValueError, "numerator must be a positive integer"),
    )
    for mutator, error, fragment in expected_errors:
        with pytest.raises(error, match=fragment):
            channel_model_from_artifact("G", invalid_mapping(mutator))


def test_masked_cnn_predictor_factory_validation_rejects_invalid_bundles_fails() -> None:
    models = build_masked_cnn_channel_models()
    with pytest.raises(ValueError, match="requires a validated G/R/B model bundle"):
        create_masked_cnn_predictor(bundle=None)
    with pytest.raises(ValueError, match="requires a model bundle with method 'masked_cnn'"):
        create_masked_cnn_predictor(
            bundle=SimpleNamespace(
                method="linear",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels=models,
            )
        )
    with pytest.raises(ValueError, match="feature contract version mismatch"):
        create_masked_cnn_predictor(bundle=_bundle(models, feature_contract_version="v2"))
    with pytest.raises(TypeError, match="must expose a G/R/B channel mapping"):
        create_masked_cnn_predictor(
            bundle=SimpleNamespace(
                method="masked_cnn",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels=None,
            )
        )
    with pytest.raises(ValueError, match="missing channel 'B'"):
        create_masked_cnn_predictor(
            bundle=SimpleNamespace(
                method="masked_cnn",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels={"G": models["G"], "R": models["R"]},
            )
        )
    wrong_channel = build_masked_cnn_channel_model("G")
    with pytest.raises(ValueError, match="contains a model for 'G'"):
        create_masked_cnn_predictor(
            bundle=SimpleNamespace(
                method="masked_cnn",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels={"G": models["G"], "R": wrong_channel, "B": models["B"]},
            )
        )
    with pytest.raises(TypeError, match="must be a mapping or MaskedCNNChannelModel"):
        create_masked_cnn_predictor(
            bundle=SimpleNamespace(
                method="masked_cnn",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels={"G": models["G"], "R": models["R"], "B": object()},
            )
        )


def test_masked_cnn_predictor_matches_hand_computable_integer_inference_passes() -> None:
    buffer = np.zeros((3, 3, 3), dtype=np.uint8)
    buffer[0, 1, CHANNEL_G] = 15
    buffer[0, 2, CHANNEL_G] = 20
    buffer[1, 1, CHANNEL_G] = 10
    cursor: Cursor = (CHANNEL_G, 1, 2)
    base_models = build_masked_cnn_channel_models()

    positive_model = _g_hand_model(first_weight=2, first_bias=1, second_weight=3, second_bias=-5)
    positive = MaskedCNNPredictor((positive_model, base_models["R"], base_models["B"]))
    negative_model = _g_hand_model(
        first_weight=0,
        first_bias=-5,
        second_weight=1,
        second_bias=0,
    )
    negative = MaskedCNNPredictor((negative_model, base_models["R"], base_models["B"]))

    assert positive.predict(buffer, cursor) == 73
    assert int(positive.predict_channel(buffer, CHANNEL_G)[1, 2]) == 73
    assert negative.predict(buffer, cursor) == 14
    assert int(negative.predict_channel(buffer, CHANNEL_G)[1, 2]) == 14


def test_masked_cnn_laplace_second_head_does_not_change_point_prediction_passes() -> None:
    first = build_masked_cnn_layer(
        kind=LAYER_KIND_MASKED_CONV,
        in_channels=1,
        out_channels=1,
        input_scale=_ONE,
        weight_scale=_ONE,
        output_scale=_ONE,
        current_plane=0,
    )

    def _laplace_model(head_scale: int) -> MaskedCNNChannelModel:
        weights = np.zeros((2, 1, 1, 1), dtype=np.int16)
        weights[0, 0, 0, 0] = 1
        weights[1, 0, 0, 0] = head_scale
        final = build_masked_cnn_layer(
            kind=LAYER_KIND_POINTWISE,
            in_channels=1,
            out_channels=2,
            weights_q=weights,
            bias_q=np.zeros((2,), dtype=np.int32),
            input_scale=_ONE,
            weight_scale=_ONE,
            output_scale=_ONE,
        )
        return build_masked_cnn_channel_model(
            "G",
            layers=(first, final),
            loss=LOSS_LAPLACE_NLL,
        )

    buffer = build_sample_image(3, 4, kind="random", seed=DEFAULT_SEED)
    base_models = build_masked_cnn_channel_models(loss=LOSS_LAPLACE_NLL)
    first_predictor = MaskedCNNPredictor((_laplace_model(1), base_models["R"], base_models["B"]))
    second_predictor = MaskedCNNPredictor(
        (_laplace_model(-100), base_models["R"], base_models["B"])
    )

    for cursor in iter_channel_traversal(3, 4, CHANNEL_G):
        assert first_predictor.predict(buffer, cursor) == second_predictor.predict(buffer, cursor)
    np.testing.assert_array_equal(
        first_predictor.predict_channel(buffer, CHANNEL_G),
        second_predictor.predict_channel(buffer, CHANNEL_G),
    )


def test_masked_cnn_integer_inference_saturates_accumulator_and_clamps_policy_passes() -> None:
    first = build_masked_cnn_layer(
        kind=LAYER_KIND_MASKED_CONV,
        in_channels=1,
        out_channels=1,
        input_scale=RationalScale(1, 1000),
        weight_scale=_ONE,
        output_scale=RationalScale(1, 1000),
        current_plane=0,
    )
    saturated_weights = np.zeros((1, 1, KERNEL_SIZE, KERNEL_SIZE), dtype=np.int16)
    saturated_weights[0, 0, CAUSAL_KERNEL_MASK] = INT16_SYMMETRIC_MAX
    saturated_first = build_masked_cnn_layer(
        kind=LAYER_KIND_MASKED_CONV,
        in_channels=1,
        out_channels=1,
        weights_q=saturated_weights,
        bias_q=np.zeros((1,), dtype=np.int32),
        input_scale=RationalScale(1, 1000),
        weight_scale=_ONE,
        output_scale=RationalScale(1, 1000),
    )
    final_positive = build_masked_cnn_layer(
        kind=LAYER_KIND_POINTWISE,
        in_channels=1,
        out_channels=1,
        weights_q=np.ones((1, 1, 1, 1), dtype=np.int16),
        bias_q=np.zeros((1,), dtype=np.int32),
        input_scale=RationalScale(1, 1000),
        weight_scale=_ONE,
        output_scale=_ONE,
    )
    high_model = build_masked_cnn_channel_model(
        "G",
        layers=(saturated_first, final_positive),
    )
    low_final = build_masked_cnn_layer(
        kind=LAYER_KIND_POINTWISE,
        in_channels=1,
        out_channels=1,
        weights_q=np.zeros((1, 1, 1, 1), dtype=np.int16),
        bias_q=np.asarray([-(1 << 31)], dtype=np.int32),
        input_scale=first.input_scale,
        weight_scale=_ONE,
        output_scale=_ONE,
    )
    zero_model = build_masked_cnn_channel_model("G", layers=(first, low_final))
    base_models = build_masked_cnn_channel_models()
    high_predictor = MaskedCNNPredictor((high_model, base_models["R"], base_models["B"]))
    zero_predictor = MaskedCNNPredictor((zero_model, base_models["R"], base_models["B"]))
    image = np.full((3, 3, 3), 255, dtype=np.uint8)

    assert high_predictor.predict(image, (CHANNEL_G, 2, 2)) == 255
    assert int(high_predictor.predict_channel(image, CHANNEL_G)[2, 2]) == 255
    assert zero_predictor.predict(image, (CHANNEL_G, 1, 1)) == 0
    assert int(zero_predictor.predict_channel(image, CHANNEL_G)[1, 1]) == 0


def test_masked_cnn_predictor_exposes_protocol_and_batch_stream_parity_passes() -> None:
    predictor = _predictor(build_masked_cnn_channel_models())
    assert isinstance(predictor, Predictor)
    assert predictor.predictor_id == MASKED_CNN_ID
    assert predictor.predictor_id == "masked_cnn"
    cases = (
        (3, 4, "random"),
        (1, 1, "random"),
        (2, 2, "saturated"),
        (1, 5, "random"),
        (5, 1, "random"),
    )
    for height, width, kind in cases:
        buffer = build_sample_image(height, width, kind=kind, seed=DEFAULT_SEED)
        before = buffer.copy()
        for channel in CHANNELS:
            plane = predictor.predict_channel(buffer, channel)
            assert plane.dtype == np.int64
            assert plane.shape == (height, width)
            for cursor in iter_channel_traversal(height, width, channel):
                _, row, col = cursor
                prediction = predictor.predict(buffer, cursor)
                assert isinstance(prediction, int)
                assert not isinstance(prediction, bool)
                assert 0 <= prediction <= 255
                assert int(plane[row, col]) == prediction
        np.testing.assert_array_equal(buffer, before)


def test_masked_cnn_predictions_and_features_ignore_non_causal_sentinels_passes() -> None:
    predictor = _predictor(build_masked_cnn_channel_models())
    height, width = 2, 3
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)
    original_planes = {channel: predictor.predict_channel(buffer, channel) for channel in CHANNELS}
    for channel in CHANNELS:
        sentinel_cursor: Cursor = (channel, 1, 2)
        sentinel_buffer = build_causal_buffer(
            height=3,
            width=4,
            cursor=sentinel_cursor,
            seed=DEFAULT_SEED,
            sentinel=255,
        )
        mutated = mutate_non_causal(sentinel_buffer, sentinel_cursor)
        expected = predictor.predict(sentinel_buffer, sentinel_cursor)
        assert predictor.predict(mutated, sentinel_cursor) == expected
        assert int(predictor.predict_channel(mutated, channel)[1, 2]) == expected
    for cursor in iter_traversal(height, width):
        channel, row, col = cursor
        mutated = mutate_non_causal(buffer, cursor)
        expected = int(original_planes[channel][row, col])
        assert predictor.predict(mutated, cursor) == expected
        assert int(predictor.predict_channel(mutated, channel)[row, col]) == expected
        original_patch = extract_masked_cnn_patches(buffer, channel)[row, col]
        mutated_patch = extract_masked_cnn_patches(mutated, channel)[row, col]
        np.testing.assert_array_equal(mutated_patch, original_patch)
    for channel in CHANNELS:
        patches = extract_masked_cnn_patches(buffer, channel)
        assert patches.shape == (height, width, channel + 1, KERNEL_SIZE, KERNEL_SIZE)
        assert not bool(np.any(patches[..., channel, :, :][..., ~CAUSAL_KERNEL_MASK]))


def test_masked_cnn_predictions_use_progressive_previous_channel_planes_passes() -> None:
    base_models = build_masked_cnn_channel_models()

    r_weights = np.zeros((1, 2, KERNEL_SIZE, KERNEL_SIZE), dtype=np.int16)
    r_weights[0, 0, 4, 4] = 1
    r_first = build_masked_cnn_layer(
        kind=LAYER_KIND_MASKED_CONV,
        in_channels=2,
        out_channels=1,
        weights_q=r_weights,
        bias_q=np.zeros((1,), dtype=np.int32),
        input_scale=_ONE,
        weight_scale=_ONE,
        output_scale=_ONE,
    )
    r_final = build_masked_cnn_layer(
        kind=LAYER_KIND_POINTWISE,
        in_channels=1,
        out_channels=1,
        weights_q=np.ones((1, 1, 1, 1), dtype=np.int16),
        bias_q=np.zeros((1,), dtype=np.int32),
        input_scale=_ONE,
        weight_scale=_ONE,
        output_scale=_ONE,
    )
    r_model = build_masked_cnn_channel_model("R", layers=(r_first, r_final))

    b_weights = np.zeros((1, 3, KERNEL_SIZE, KERNEL_SIZE), dtype=np.int16)
    b_weights[0, 0, 4, 4] = 1
    b_weights[0, 1, 4, 2] = 1
    b_first = build_masked_cnn_layer(
        kind=LAYER_KIND_MASKED_CONV,
        in_channels=3,
        out_channels=1,
        weights_q=b_weights,
        bias_q=np.zeros((1,), dtype=np.int32),
        input_scale=_ONE,
        weight_scale=_ONE,
        output_scale=_ONE,
    )
    b_model = build_masked_cnn_channel_model("B", layers=(b_first, r_final))

    predictor = MaskedCNNPredictor((base_models["G"], r_model, b_model))
    buffer = np.zeros((3, 3, 3), dtype=np.uint8)
    buffer[2, 2, CHANNEL_G] = 50
    buffer[2, 0, CHANNEL_R] = 7

    assert predictor.predict(buffer, (CHANNEL_R, 0, 0)) == 178
    assert int(predictor.predict_channel(buffer, CHANNEL_R)[0, 0]) == 178
    assert predictor.predict(buffer, (CHANNEL_B, 0, 0)) == 185
    assert int(predictor.predict_channel(buffer, CHANNEL_B)[0, 0]) == 185

    later_mutated = buffer.copy()
    later_mutated[0, 0, CHANNEL_R] = 200
    later_mutated[0, 0, CHANNEL_B] = 200
    assert predictor.predict(later_mutated, (CHANNEL_R, 0, 0)) == 178
    assert predictor.predict(later_mutated, (CHANNEL_B, 0, 0)) == 185
    previous_mutated = buffer.copy()
    previous_mutated[2, 2, CHANNEL_G] = 0
    assert predictor.predict(previous_mutated, (CHANNEL_R, 0, 0)) == 128
    assert predictor.predict(previous_mutated, (CHANNEL_B, 0, 0)) == 135


def test_masked_cnn_predictor_performs_no_io_or_buffer_mutation_passes(
    mocker: MockerFixture,
) -> None:
    mocker.patch("builtins.open", side_effect=AssertionError("unexpected file I/O"))
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    before = image.copy()
    predictor = _predictor(build_masked_cnn_channel_models())
    for channel in CHANNELS:
        plane = predictor.predict_channel(image, channel)
        assert not np.shares_memory(plane, image)
        for cursor in iter_channel_traversal(3, 4, channel):
            assert 0 <= predictor.predict(image, cursor) <= 255
    np.testing.assert_array_equal(image, before)


@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
def test_masked_cnn_bundle_save_load_roundtrip_preserves_predictions_passes(
    tmp_path: Path,
    mocker: MockerFixture,
) -> None:
    torch = importlib.import_module("torch")
    models = build_masked_cnn_channel_models()
    predictor_before = MaskedCNNPredictor((models["G"], models["R"], models["B"]))
    image = build_sample_image(3, 4, kind="random", seed=DEFAULT_SEED)

    bundle_dir, metadata = write_masked_cnn_bundle(tmp_path / "models", channel_models=models)
    load_spy = mocker.patch.object(torch, "load", wraps=torch.load)
    loaded_bundle = load_bundle(bundle_dir)

    assert {path.name for path in bundle_dir.iterdir()} == {
        "G.pt",
        "R.pt",
        "B.pt",
        METADATA_FILENAME,
    }
    assert metadata.predictor is PredictorIdType.MASKED_CNN
    assert metadata.predictor.value == "masked_cnn"
    assert metadata.version == DEFAULT_VERSION == "v1"
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert validate_bundle(bundle_dir) == metadata
    assert load_spy.call_count == 3
    assert all(call.kwargs == {"weights_only": True} for call in load_spy.call_args_list)
    assert loaded_bundle.bundle_hash == metadata.bundle_hash
    for channel_name in CHANNEL_ORDER:
        loaded_mapping = cast(dict[str, object], loaded_bundle.channel(channel_name))
        assert loaded_mapping["format"] == MASKED_CNN_ARTIFACT_FORMAT
        assert loaded_mapping["channel"] == channel_name
    predictor_after = create_masked_cnn_predictor(bundle=loaded_bundle)
    for channel_index in CHANNELS:
        np.testing.assert_array_equal(
            predictor_after.predict_channel(image, channel_index),
            predictor_before.predict_channel(image, channel_index),
        )
        for cursor in iter_channel_traversal(3, 4, channel_index):
            assert predictor_after.predict(image, cursor) == predictor_before.predict(image, cursor)


def test_importing_deployed_predictor_and_training_module_works_without_torch_passes() -> None:
    script = (
        "import importlib, sys\n"
        "class Blocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ModuleNotFoundError('blocked torch', name=fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "for name in ('jpg_compress', 'jpg_compress.cli.composition', "
        "'jpg_compress.predictors', 'jpg_compress.predictors.masked_cnn', "
        "'jpg_compress.predictors.registry', 'jpg_compress.training', "
        "'jpg_compress.training.masked_cnn'):\n"
        "    importlib.import_module(name)\n"
        "loaded = [name for name in sys.modules if name == 'torch' or name.startswith('torch.')]\n"
        "print('ok' if not loaded else ','.join(loaded))\n"
    )

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
