from pathlib import Path
from types import SimpleNamespace
from typing import cast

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
from jpg_compress.format.artifacts import (
    DEFAULT_VERSION,
    METADATA_FILENAME,
    channel_path,
    load_channel_artifact,
)
from jpg_compress.predictors import LINEAR_ID, Predictor
from jpg_compress.predictors.features import (
    BASE_FEATURE_NAMES,
    FEATURE_CONTRACT_VERSION,
    MED_FEATURE_NAME,
    extract_features,
    extract_target_plane,
    feature_names,
)
from jpg_compress.predictors.linear import (
    CONTEXT_CONTRACT_VERSION,
    CONTEXT_KMEANS,
    CONTEXT_QUANTIZED_GRADIENTS,
    GRADIENT_DEAD_ZONE,
    LINEAR_CONTEXT_COUNTS,
    LINEAR_CONTEXT_MODES,
    PREDICTOR_ID,
    Q16_FRACTIONAL_BITS,
    Q16_STORAGE_BITS,
    QUANTIZATION_FORMAT,
    LinearChannelModel,
    LinearPredictor,
    assign_context,
    assign_context_batch,
    create_linear_predictor,
)
from jpg_compress.predictors.loco_i import LocoIPredictor
from jpg_compress.utils.fixedpoint import dot_product_int64, finalize_prediction
from jpg_compress.utils.pixels import (
    CHANNEL_B,
    CHANNEL_G,
    CHANNEL_R,
    Cursor,
    iter_channel_traversal,
    iter_traversal,
)
from tests.factories import (
    CHANNEL_INDEX,
    CHANNEL_ORDER,
    DEFAULT_SEED,
    build_causal_buffer,
    build_image,
    build_linear_channel_model,
    build_linear_channel_models,
    build_linear_training_samples,
    build_model_metadata,
    build_sample_image,
    mutate_non_causal,
    sha256_hex,
    write_linear_bundle,
)

CHANNELS = (CHANNEL_G, CHANNEL_R, CHANNEL_B)
_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)
_MED_INDEX = BASE_FEATURE_NAMES.index(MED_FEATURE_NAME)


def _uniform_model(
    channel: str,
    *,
    bias_q16: int | None = None,
    weights_q16: np.ndarray | None = None,
    context_mode: str = CONTEXT_QUANTIZED_GRADIENTS,
    context_count: int = 4,
) -> LinearChannelModel:
    feature_count = len(feature_names(CHANNEL_INDEX[channel]))
    if weights_q16 is None:
        weights = np.zeros((context_count, feature_count), dtype=np.int32)
    else:
        weights = weights_q16
    if bias_q16 is None:
        bias = np.zeros((context_count,), dtype=np.int32)
    else:
        bias = np.full((context_count,), bias_q16, dtype=np.int32)
    centers = (
        np.zeros((context_count, feature_count), dtype=np.int64)
        if context_mode == CONTEXT_KMEANS
        else None
    )
    return LinearChannelModel(
        channel=channel,
        context_mode=context_mode,
        context_count=context_count,
        weights_q16=weights,
        bias_q16=bias,
        centers=centers,
    )


def _bundle(
    models: dict[str, LinearChannelModel],
    *,
    feature_contract_version: str = FEATURE_CONTRACT_VERSION,
    channels: object | None = None,
) -> LoadedModelBundle:
    metadata = validate_metadata(
        build_model_metadata(
            method="linear",
            overrides={"feature_contract_version": feature_contract_version},
        )
    )
    return LoadedModelBundle(
        predictor=PredictorIdType.LINEAR,
        version=DEFAULT_VERSION,
        bundle_hash=metadata.bundle_hash,
        bundle_dir=Path("unused"),
        metadata=metadata,
        channels=models if channels is None else cast(dict[str, object], channels),
    )


def _predictor(models: dict[str, LinearChannelModel]) -> LinearPredictor:
    return create_linear_predictor(bundle=_bundle(models))


def test_linear_constants_and_predictor_id_contract_passes() -> None:
    assert LINEAR_ID == "linear"
    assert PREDICTOR_ID == LINEAR_ID
    assert LINEAR_CONTEXT_MODES == (CONTEXT_QUANTIZED_GRADIENTS, CONTEXT_KMEANS)
    assert LINEAR_CONTEXT_MODES == ("quantized_gradients", "kmeans")
    assert LINEAR_CONTEXT_COUNTS == (4, 8, 16, 32)
    assert Q16_FRACTIONAL_BITS == 16
    assert Q16_STORAGE_BITS == 32
    assert QUANTIZATION_FORMAT == "q16.16"
    assert GRADIENT_DEAD_ZONE == 2
    assert CONTEXT_CONTRACT_VERSION == "v1"


@pytest.mark.parametrize(
    "context_count", LINEAR_CONTEXT_COUNTS, ids=[f"k{k}" for k in LINEAR_CONTEXT_COUNTS]
)
def test_quantized_gradient_context_assignments_are_deterministic_in_range_passes(
    context_count: int,
) -> None:
    zero_features = [0] * len(BASE_FEATURE_NAMES)
    expected_zero = 42 % context_count
    custom_features = list(zero_features)
    custom_features[6] = 3
    custom_features[7] = -3
    custom_features[8] = -1
    expected_custom = 49 % context_count

    first = assign_context(
        zero_features,
        context_mode=CONTEXT_QUANTIZED_GRADIENTS,
        context_count=context_count,
    )
    second = assign_context(
        zero_features,
        context_mode=CONTEXT_QUANTIZED_GRADIENTS,
        context_count=context_count,
    )
    custom = assign_context(
        custom_features,
        context_mode=CONTEXT_QUANTIZED_GRADIENTS,
        context_count=context_count,
    )

    assert first == second == expected_zero
    assert custom == expected_custom
    assert 0 <= first < context_count
    assert 0 <= custom < context_count


@pytest.mark.parametrize(
    ("gradient_w", "expected"),
    [
        (-3, 8),
        (-2, 9),
        (-1, 9),
        (0, 10),
        (1, 10),
        (2, 10),
        (3, 11),
    ],
    ids=[
        "below-dead-zone",
        "negative-edge",
        "negative-inside",
        "zero",
        "positive-inside",
        "positive-edge",
        "above-dead-zone",
    ],
)
def test_quantized_gradient_dead_zone_levels_match_exact_contexts_passes(
    gradient_w: int,
    expected: int,
) -> None:
    features = [0] * len(BASE_FEATURE_NAMES)
    features[8] = gradient_w

    context = assign_context(
        features,
        context_mode=CONTEXT_QUANTIZED_GRADIENTS,
        context_count=16,
    )

    assert context == expected


def test_kmeans_context_assignment_selects_nearest_center_and_lowest_tie_passes() -> None:
    feature_count = len(BASE_FEATURE_NAMES)
    centers = np.array(
        [
            [0] * feature_count,
            [10] * feature_count,
            [5] * feature_count,
            [20] * feature_count,
        ],
        dtype=np.int64,
    )
    origin = [0] * feature_count
    midpoint = [3] * feature_count
    negative = [-20] * feature_count

    assert (
        assign_context(
            origin,
            context_mode=CONTEXT_KMEANS,
            context_count=4,
            centers=centers,
        )
        == 0
    )
    assert (
        assign_context(
            midpoint,
            context_mode=CONTEXT_KMEANS,
            context_count=4,
            centers=centers,
        )
        == 2
    )
    assert (
        assign_context(
            negative,
            context_mode=CONTEXT_KMEANS,
            context_count=4,
            centers=centers,
        )
        == 0
    )
    tied_centers = np.zeros((4, feature_count), dtype=np.int64)
    tied_centers[2] = 1
    assert (
        assign_context(
            origin,
            context_mode=CONTEXT_KMEANS,
            context_count=4,
            centers=tied_centers,
        )
        == 0
    )
    assert (
        assign_context(
            [1] * feature_count,
            context_mode=CONTEXT_KMEANS,
            context_count=4,
            centers=tied_centers,
        )
        == 2
    )


@pytest.mark.parametrize(
    "context_mode", LINEAR_CONTEXT_MODES, ids=["quantized-gradients", "kmeans"]
)
def test_context_batch_matches_scalar_and_respects_chunked_assignment_passes(
    context_mode: str,
) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED)
    features, _ = build_linear_training_samples(image, "G")
    model = build_linear_channel_model(
        "G",
        context_mode=context_mode,
        context_count=8,
        seed=DEFAULT_SEED,
    )

    batch = assign_context_batch(
        features,
        context_mode=context_mode,
        context_count=8,
        centers=model.centers,
    )
    scalar = [
        assign_context(
            tuple(int(value) for value in row),
            context_mode=context_mode,
            context_count=8,
            centers=model.centers,
        )
        for row in features
    ]

    assert batch.dtype == np.int64
    assert batch.shape == (features.shape[0],)
    assert [int(value) for value in batch] == scalar
    assert all(0 <= value < 8 for value in scalar)


def test_context_assignment_validation_rejects_invalid_inputs_fails() -> None:
    features = [0] * len(BASE_FEATURE_NAMES)
    with pytest.raises(ValueError, match="Unsupported linear context mode"):
        assign_context(features, context_mode="bogus", context_count=4)
    for context_count in (0, -1, True):
        with pytest.raises(ValueError, match="context count must be positive"):
            assign_context(
                features,
                context_mode=CONTEXT_QUANTIZED_GRADIENTS,
                context_count=context_count,
            )
    with pytest.raises(ValueError, match="dead zone must be a non-negative integer"):
        assign_context(
            features,
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
            gradient_dead_zone=-1,
        )
    with pytest.raises(ValueError, match="feature vectors with all gradient features"):
        assign_context([0, 0], context_mode=CONTEXT_QUANTIZED_GRADIENTS, context_count=4)
    with pytest.raises(ValueError, match="requires persisted centers"):
        assign_context(features, context_mode=CONTEXT_KMEANS, context_count=4)
    with pytest.raises(ValueError, match="2-D integer numpy array"):
        assign_context(
            features,
            context_mode=CONTEXT_KMEANS,
            context_count=4,
            centers=cast(np.ndarray, [[0] * len(features)] * 4),
        )
    with pytest.raises(TypeError, match="integer dtype"):
        assign_context(
            features,
            context_mode=CONTEXT_KMEANS,
            context_count=4,
            centers=np.zeros((4, len(features)), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        assign_context(
            features,
            context_mode=CONTEXT_KMEANS,
            context_count=4,
            centers=np.zeros((4, len(features) - 1), dtype=np.int64),
        )

    matrix = np.zeros((5, len(features)), dtype=np.int64)
    with pytest.raises(TypeError, match=r"must be a numpy\.ndarray"):
        assign_context_batch(
            cast(np.ndarray, matrix.tolist()),
            context_mode="kmeans",
            context_count=4,
            centers=np.zeros((4, len(features)), dtype=np.int64),
        )
    with pytest.raises(ValueError, match="must be 2-D"):
        assign_context_batch(
            matrix.reshape(-1),
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
        )
    with pytest.raises(TypeError, match="integer dtype"):
        assign_context_batch(
            matrix.astype(np.float64),
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
        )


def test_linear_channel_model_validation_rejects_malformed_parameters_fails() -> None:
    valid = build_linear_channel_model("G")
    feature_count = len(feature_names(CHANNEL_G))
    with pytest.raises(ValueError, match="channel must be one of"):
        LinearChannelModel(
            channel="X",
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
            weights_q16=valid.weights_q16,
            bias_q16=valid.bias_q16,
        )
    with pytest.raises(ValueError, match="must not store K-means centers"):
        LinearChannelModel(
            channel="G",
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
            weights_q16=valid.weights_q16,
            bias_q16=valid.bias_q16,
            centers=np.zeros((4, feature_count), dtype=np.int64),
        )
    with pytest.raises(ValueError, match="fractional bits must be 16"):
        LinearChannelModel(
            channel="G",
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
            weights_q16=valid.weights_q16,
            bias_q16=valid.bias_q16,
            fractional_bits=8,
        )
    with pytest.raises(ValueError, match="feature contract version must be"):
        LinearChannelModel(
            channel="G",
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
            weights_q16=valid.weights_q16,
            bias_q16=valid.bias_q16,
            feature_contract_version="v2",
        )
    with pytest.raises(ValueError, match="context contract version must be"):
        LinearChannelModel(
            channel="G",
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
            weights_q16=valid.weights_q16,
            bias_q16=valid.bias_q16,
            context_contract_version="v2",
        )
    with pytest.raises(TypeError, match=r"int32 Q16\.16 storage"):
        LinearChannelModel(
            channel="G",
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
            weights_q16=valid.weights_q16.astype(np.int64),
            bias_q16=valid.bias_q16,
        )
    with pytest.raises(ValueError, match="weights shape mismatch"):
        LinearChannelModel(
            channel="G",
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
            weights_q16=np.zeros((4, feature_count + 1), dtype=np.int32),
            bias_q16=valid.bias_q16,
        )
    with pytest.raises(ValueError, match="bias shape mismatch"):
        LinearChannelModel(
            channel="G",
            context_mode=CONTEXT_QUANTIZED_GRADIENTS,
            context_count=4,
            weights_q16=valid.weights_q16,
            bias_q16=np.zeros((5,), dtype=np.int32),
        )


def test_linear_predictor_factory_validation_rejects_invalid_bundles_fails() -> None:
    models = build_linear_channel_models()
    with pytest.raises(ValueError, match="requires a validated G/R/B model bundle"):
        create_linear_predictor(bundle=None)
    with pytest.raises(ValueError, match="requires a model bundle with method 'linear'"):
        create_linear_predictor(
            bundle=SimpleNamespace(
                method="gbdt",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels=models,
            )
        )
    with pytest.raises(ValueError, match="feature contract version mismatch"):
        create_linear_predictor(bundle=_bundle(models, feature_contract_version="v2"))
    with pytest.raises(TypeError, match="must expose a G/R/B channel mapping"):
        create_linear_predictor(
            bundle=SimpleNamespace(
                method="linear",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels=None,
            )
        )
    with pytest.raises(ValueError, match="missing channel 'B'"):
        create_linear_predictor(
            bundle=SimpleNamespace(
                method="linear",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels={"G": models["G"], "R": models["R"]},
            )
        )
    with pytest.raises(TypeError, match="unsupported artifact type"):
        create_linear_predictor(
            bundle=SimpleNamespace(
                method="linear",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels={"G": models["G"], "R": models["R"], "B": object()},
            )
        )
    wrong_channel = build_linear_channel_model("G")
    with pytest.raises(ValueError, match="contains a model for 'G'"):
        create_linear_predictor(
            bundle=SimpleNamespace(
                method="linear",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels={"G": models["G"], "R": wrong_channel, "B": models["B"]},
            )
        )


def test_linear_predictor_exposes_protocol_and_batch_stream_parity_passes() -> None:
    predictor = _predictor(build_linear_channel_models(context_mode=CONTEXT_QUANTIZED_GRADIENTS))
    assert isinstance(predictor, Predictor)
    assert predictor.predictor_id == LINEAR_ID
    assert predictor.predictor_id == "linear"
    for height, width, kind in ((3, 4, "random"), (1, 1, "random"), (2, 2, "saturated")):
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


@pytest.mark.parametrize(
    "context_mode", LINEAR_CONTEXT_MODES, ids=["quantized-gradients", "kmeans"]
)
def test_linear_predictor_matches_shared_features_and_med_correction_formula_passes(
    context_mode: str,
) -> None:
    image = build_sample_image(3, 4, kind="random", seed=DEFAULT_SEED)
    models = build_linear_channel_models(
        context_mode=context_mode, context_count=8, seed=DEFAULT_SEED
    )
    predictor = _predictor(models)
    for channel in CHANNELS:
        model = models[CHANNEL_ORDER[channel]]
        assert model.channel == CHANNEL_ORDER[channel]
        assert model.weights_q16.shape[1] == len(feature_names(channel))
        assert all("channel" not in name for name in feature_names(channel))
        for cursor in iter_channel_traversal(3, 4, channel):
            _, row, col = cursor
            features = extract_features(image, cursor)
            context = assign_context(
                features,
                context_mode=model.context_mode,
                context_count=model.context_count,
                centers=model.centers,
                gradient_dead_zone=model.gradient_dead_zone,
            )
            correction = dot_product_int64(features, model.weights_q16[context]) + int(
                model.bias_q16[context]
            )
            expected = finalize_prediction(
                (int(features[_MED_INDEX]) << model.fractional_bits) + correction,
                bit_depth=8,
                shift=model.fractional_bits,
            )
            assert predictor.predict(image, cursor) == expected
            assert int(predictor.predict_channel(image, channel)[row, col]) == expected


def test_linear_predictor_target_contract_uses_med_residual_passes() -> None:
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    loco = LocoIPredictor()
    for channel in CHANNELS:
        _, targets = build_linear_training_samples(image, CHANNEL_ORDER[channel])
        med_predictions = loco.predict_channel(image, channel)
        actual = image[..., channel].astype(np.int64)
        np.testing.assert_array_equal(targets, actual.reshape(-1) - med_predictions.reshape(-1))
        np.testing.assert_array_equal(
            extract_target_plane(image, channel),
            actual - med_predictions,
        )


@pytest.mark.parametrize(
    "context_mode", LINEAR_CONTEXT_MODES, ids=["quantized-gradients", "kmeans"]
)
def test_linear_predictions_ignore_current_future_and_later_channel_sentinels_passes(
    context_mode: str,
) -> None:
    predictor = _predictor(
        build_linear_channel_models(context_mode=context_mode, context_count=4, seed=DEFAULT_SEED)
    )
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


def test_linear_predictions_follow_shared_round_half_away_from_zero_and_clamp_passes() -> None:
    buffer = np.zeros((2, 2, 3), dtype=np.uint8)
    buffer[0, 0, CHANNEL_G] = 15
    buffer[0, 1, CHANNEL_G] = 20
    buffer[1, 0, CHANNEL_G] = 10
    cursor: Cursor = (CHANNEL_G, 1, 1)
    models = [build_linear_channel_models()[channel] for channel in CHANNEL_ORDER]

    cases = (
        ("zero-bias", 0, 15),
        ("plus-half", 1 << 15, 16),
        ("plus-one-and-half", (1 << 15) + (1 << 16), 17),
        ("minus-half", -(1 << 15), 15),
        ("minus-one-and-half", -((1 << 15) + (1 << 16)), 14),
        ("just-below-half", (1 << 15) - 1, 15),
        ("just-below-negative-half", -(1 << 15) - 1, 14),
        ("positive-saturation", _INT32_MAX, 255),
        ("negative-saturation", _INT32_MIN, 0),
    )
    for _name, bias_override, expected in cases:
        model = _uniform_model("G", bias_q16=bias_override)
        predictor = LinearPredictor((model, models[CHANNEL_R], models[CHANNEL_B]))
        assert predictor.predict(buffer, cursor) == expected
        assert int(predictor.predict_channel(buffer, CHANNEL_G)[1, 1]) == expected

    zero_med = np.zeros((2, 2, 3), dtype=np.uint8)
    low_model = _uniform_model("G", bias_q16=-(1 << 16))
    low_predictor = LinearPredictor((low_model, models[CHANNEL_R], models[CHANNEL_B]))
    assert low_predictor.predict(zero_med, (CHANNEL_G, 1, 1)) == 0

    high_buffer = np.full((2, 2, 3), 255, dtype=np.uint8)
    high_model = _uniform_model("G", bias_q16=(1 << 16))
    high_predictor = LinearPredictor((high_model, models[CHANNEL_R], models[CHANNEL_B]))
    assert high_predictor.predict(high_buffer, (CHANNEL_G, 1, 1)) == 255


def test_linear_predictions_accumulate_int64_products_and_round_exactly_passes() -> None:
    buffer = np.zeros((2, 2, 3), dtype=np.uint8)
    buffer[0, 0, CHANNEL_G] = 15
    buffer[0, 1, CHANNEL_G] = 20
    buffer[1, 0, CHANNEL_G] = 10
    cursor: Cursor = (CHANNEL_G, 1, 1)
    feature_count = len(feature_names(CHANNEL_G))
    weights = np.zeros((4, feature_count), dtype=np.int32)
    weights[:, 0] = _INT32_MAX
    weights[:, 1] = _INT32_MIN
    model = _uniform_model("G", weights_q16=weights)
    base_models = build_linear_channel_models()
    predictor = LinearPredictor((model, base_models["R"], base_models["B"]))
    features = extract_features(buffer, cursor)
    context = assign_context(
        features,
        context_mode=model.context_mode,
        context_count=model.context_count,
    )
    expected_dot = int(features[0]) * _INT32_MAX + int(features[1]) * _INT32_MIN
    expected = finalize_prediction(
        (int(features[_MED_INDEX]) << 16) + expected_dot + int(model.bias_q16[context]),
        bit_depth=8,
        shift=16,
    )

    assert abs(expected_dot) < (1 << 63)
    assert predictor.predict(buffer, cursor) == expected
    assert int(predictor.predict_channel(buffer, CHANNEL_G)[1, 1]) == expected


def test_linear_predictor_performs_no_io_ml_framework_calls_or_buffer_mutation_passes(
    mocker: MockerFixture,
) -> None:
    mocker.patch("builtins.open", side_effect=AssertionError("unexpected file I/O"))
    mocker.patch(
        "sklearn.linear_model.Ridge.predict",
        side_effect=AssertionError("sklearn predict must not be called"),
    )
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    before = image.copy()
    predictor = _predictor(build_linear_channel_models(seed=DEFAULT_SEED))
    for channel in CHANNELS:
        plane = predictor.predict_channel(image, channel)
        assert not np.shares_memory(plane, image)
        for cursor in iter_channel_traversal(3, 4, channel):
            assert 0 <= predictor.predict(image, cursor) <= 255
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize(
    "context_mode", LINEAR_CONTEXT_MODES, ids=["quantized-gradients", "kmeans"]
)
def test_linear_bundle_save_load_roundtrip_preserves_artifacts_metadata_and_predictions_passes(
    tmp_path: Path,
    context_mode: str,
) -> None:
    models = build_linear_channel_models(
        context_mode=context_mode,
        context_count=8,
        seed=DEFAULT_SEED,
    )
    predictor_before = LinearPredictor((models["G"], models["R"], models["B"]))
    image = build_sample_image(3, 4, kind="random", seed=DEFAULT_SEED)

    bundle_dir, metadata = write_linear_bundle(tmp_path / "models", channel_models=models)

    assert {path.name for path in bundle_dir.iterdir()} == {
        "G.joblib",
        "R.joblib",
        "B.joblib",
        METADATA_FILENAME,
    }
    assert metadata.predictor is PredictorIdType.LINEAR
    assert metadata.predictor.value == "linear"
    assert metadata.version == DEFAULT_VERSION == "v1"
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.quantization == {"format": "q16.16", "fractional_bits": 16}
    assert validate_bundle(bundle_dir) == metadata
    loaded_bundle = load_bundle(bundle_dir)
    assert loaded_bundle.bundle_hash == metadata.bundle_hash
    assert not np.array_equal(models["G"].weights_q16, models["R"].weights_q16)
    assert not np.array_equal(models["R"].weights_q16, models["B"].weights_q16)
    for channel_name in CHANNEL_ORDER:
        loaded_model = cast(LinearChannelModel, loaded_bundle.channel(channel_name))
        assert isinstance(loaded_model, LinearChannelModel)
        assert loaded_model.channel == channel_name
        assert loaded_model.context_mode == context_mode
        assert loaded_model.context_count == 8
        assert loaded_model.weights_q16.dtype == np.int32
        assert loaded_model.bias_q16.dtype == np.int32
        np.testing.assert_array_equal(loaded_model.weights_q16, models[channel_name].weights_q16)
        np.testing.assert_array_equal(loaded_model.bias_q16, models[channel_name].bias_q16)
        if context_mode == CONTEXT_KMEANS:
            assert loaded_model.centers is not None
            assert loaded_model.centers.dtype == np.int64
            np.testing.assert_array_equal(loaded_model.centers, models[channel_name].centers)
        else:
            assert loaded_model.centers is None
        standalone_model = cast(
            LinearChannelModel, load_channel_artifact(bundle_dir, channel_name, "linear")
        )
        assert isinstance(standalone_model, LinearChannelModel)
        np.testing.assert_array_equal(
            standalone_model.weights_q16, models[channel_name].weights_q16
        )
        np.testing.assert_array_equal(standalone_model.bias_q16, models[channel_name].bias_q16)
        channel_meta = metadata.channels[channel_name]
        assert channel_meta.filename == f"{channel_name}.joblib"
        assert channel_meta.sha256 == sha256_hex(
            channel_path(bundle_dir, channel_name, "linear").read_bytes()
        )

    predictor_after = create_linear_predictor(bundle=loaded_bundle)
    for channel_index in CHANNELS:
        np.testing.assert_array_equal(
            predictor_after.predict_channel(image, channel_index),
            predictor_before.predict_channel(image, channel_index),
        )
        for cursor in iter_channel_traversal(3, 4, channel_index):
            assert predictor_after.predict(image, cursor) == predictor_before.predict(image, cursor)


def test_kmeans_persisted_context_parameters_reproduce_identical_assignments_passes(
    tmp_path: Path,
) -> None:
    image = build_image(height=4, width=5, seed=DEFAULT_SEED)
    features, _ = build_linear_training_samples(image, "G")
    models = build_linear_channel_models(
        context_mode=CONTEXT_KMEANS,
        context_count=8,
        seed=DEFAULT_SEED,
    )
    before_assignments = assign_context_batch(
        features,
        context_mode=CONTEXT_KMEANS,
        context_count=8,
        centers=models["G"].centers,
    )

    bundle_dir, _ = write_linear_bundle(tmp_path / "models", channel_models=models)
    loaded = load_bundle(bundle_dir)
    loaded_model = cast(LinearChannelModel, loaded.channel("G"))

    assert loaded_model.centers is not None
    assert loaded_model.centers.dtype == np.int64
    np.testing.assert_array_equal(loaded_model.centers, models["G"].centers)
    after_assignments = assign_context_batch(
        features,
        context_mode=CONTEXT_KMEANS,
        context_count=8,
        centers=loaded_model.centers,
    )
    np.testing.assert_array_equal(after_assignments, before_assignments)
    for row, expected in zip(features, before_assignments, strict=True):
        assert assign_context(
            tuple(int(value) for value in row),
            context_mode=CONTEXT_KMEANS,
            context_count=8,
            centers=loaded_model.centers,
        ) == int(expected)
