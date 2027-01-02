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
from jpg_compress.format.artifacts import DEFAULT_VERSION, METADATA_FILENAME
from jpg_compress.predictors import GBDT_ID, Predictor
from jpg_compress.predictors.features import (
    BASE_FEATURE_NAMES,
    FEATURE_CONTRACT_VERSION,
    MED_FEATURE_NAME,
    extract_features,
    feature_names,
)
from jpg_compress.predictors.gbdt import (
    LEAF_STRUCTURE_VERSION,
    PREDICTOR_ID,
    Q8_FRACTIONAL_BITS,
    Q8_STORAGE_BITS,
    QUANTIZATION_FORMAT,
    THRESHOLD_FORMAT,
    THRESHOLD_FRACTIONAL_BITS,
    THRESHOLD_STORAGE_BITS,
    THRESHOLD_STRUCTURE_VERSION,
    TREE_STRUCTURE_VERSION,
    GBDTChannelModel,
    GBDTPredictor,
    GBDTTree,
    _evaluate_tree_batch,
    _evaluate_tree_scalar,
    _predict_scalar,
    create_gbdt_predictor,
)
from jpg_compress.utils.fixedpoint import finalize_prediction, round_rshift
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
    build_gbdt_channel_model,
    build_gbdt_channel_models,
    build_gbdt_leaf_tree,
    build_gbdt_split_tree,
    build_gbdt_tree,
    build_image,
    build_model_metadata,
    build_sample_image,
    mutate_non_causal,
    write_gbdt_bundle,
)

CHANNELS = (CHANNEL_G, CHANNEL_R, CHANNEL_B)
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_MED_INDEX = BASE_FEATURE_NAMES.index(MED_FEATURE_NAME)


def _bundle(
    models: dict[str, GBDTChannelModel],
    *,
    feature_contract_version: str = FEATURE_CONTRACT_VERSION,
    channels: object | None = None,
) -> LoadedModelBundle:
    metadata = validate_metadata(
        build_model_metadata(
            method="gbdt",
            overrides={"feature_contract_version": feature_contract_version},
        )
    )
    return LoadedModelBundle(
        predictor=PredictorIdType.GBDT,
        version=DEFAULT_VERSION,
        bundle_hash=metadata.bundle_hash,
        bundle_dir=Path("unused"),
        metadata=metadata,
        channels=models if channels is None else cast(dict[str, object], channels),
    )


def _predictor(models: dict[str, GBDTChannelModel]) -> GBDTPredictor:
    return create_gbdt_predictor(bundle=_bundle(models))


def _tree_from(
    base: GBDTTree,
    *,
    feature_index: np.ndarray | None = None,
    threshold_q16: np.ndarray | None = None,
    left_child: np.ndarray | None = None,
    right_child: np.ndarray | None = None,
    leaf_value_q8: np.ndarray | None = None,
    is_leaf: np.ndarray | None = None,
) -> GBDTTree:
    return GBDTTree(
        feature_index=base.feature_index if feature_index is None else feature_index,
        threshold_q16=base.threshold_q16 if threshold_q16 is None else threshold_q16,
        left_child=base.left_child if left_child is None else left_child,
        right_child=base.right_child if right_child is None else right_child,
        leaf_value_q8=base.leaf_value_q8 if leaf_value_q8 is None else leaf_value_q8,
        is_leaf=base.is_leaf if is_leaf is None else is_leaf,
    )


def test_gbdt_constants_and_predictor_id_contract_passes() -> None:
    assert GBDT_ID == "gbdt"
    assert PREDICTOR_ID == GBDT_ID
    assert Q8_FRACTIONAL_BITS == 8
    assert Q8_STORAGE_BITS == 32
    assert QUANTIZATION_FORMAT == "q8"
    assert THRESHOLD_FRACTIONAL_BITS == 16
    assert THRESHOLD_STORAGE_BITS == 64
    assert THRESHOLD_FORMAT == "q16.16"
    assert TREE_STRUCTURE_VERSION == "v1"
    assert THRESHOLD_STRUCTURE_VERSION == "v1"
    assert LEAF_STRUCTURE_VERSION == "v1"


def test_hand_built_tree_threshold_tie_routing_is_deterministic_and_matches_batch_passes() -> None:
    exact = build_gbdt_split_tree(0, 2 << 16, left_value_q8=128, right_value_q8=-128)
    floored = build_gbdt_split_tree(0, 163840, left_value_q8=128, right_value_q8=-128)
    negative = build_gbdt_split_tree(0, -32768, left_value_q8=128, right_value_q8=-128)
    rows = np.array(
        [
            [0] * len(BASE_FEATURE_NAMES),
            [1] * len(BASE_FEATURE_NAMES),
            [2] * len(BASE_FEATURE_NAMES),
            [3] * len(BASE_FEATURE_NAMES),
        ],
        dtype=np.int64,
    )

    exact_outputs = [
        _evaluate_tree_scalar(
            exact, tuple(int(value) for value in row), threshold_fractional_bits=16
        )
        for row in rows
    ]
    floored_outputs = [
        _evaluate_tree_scalar(
            floored,
            tuple(int(value) for value in row),
            threshold_fractional_bits=16,
        )
        for row in rows
    ]
    negative_features = (
        tuple([-1] + [0] * (len(BASE_FEATURE_NAMES) - 1)),
        tuple([0] + [0] * (len(BASE_FEATURE_NAMES) - 1)),
    )
    negative_outputs = [
        _evaluate_tree_scalar(
            negative,
            features,
            threshold_fractional_bits=16,
        )
        for features in negative_features
    ]

    batch_outputs = _evaluate_tree_batch(floored, rows, threshold_fractional_bits=16)

    assert exact_outputs == [128, 128, 128, -128]
    assert floored_outputs == [128, 128, 128, -128]
    assert negative_outputs == [128, -128]
    assert [int(value) for value in batch_outputs] == floored_outputs


@pytest.mark.parametrize(
    ("baseline_q8", "leaf_values_q8", "bit_depth", "expected"),
    [
        (0, (0,), 8, 15),
        (128, (0,), 8, 16),
        (127, (0,), 8, 15),
        (-128, (0,), 8, 14),
        (-127, (0,), 8, 15),
        (64, (64, 128), 8, 16),
        (128, (256,), 8, 17),
        (-128, (-256,), 8, 13),
        (_INT32_MAX, (_INT32_MAX,), 8, 255),
        (_INT32_MIN, (_INT32_MIN,), 8, 0),
        (_INT32_MAX, (_INT32_MAX,), 10, 1023),
    ],
    ids=[
        "zero",
        "plus-half",
        "plus-just-below-half",
        "minus-half",
        "minus-just-below-half",
        "baseline-in-multi-tree-sum",
        "positive-one-and-half",
        "negative-one-and-half",
        "positive-int64-accumulation-saturates",
        "negative-int64-accumulation-saturates",
        "ten-bit-clamp",
    ],
)
def test_gbdt_q8_accumulation_rounding_med_and_clamp_match_exact_values_passes(
    baseline_q8: int,
    leaf_values_q8: tuple[int, ...],
    bit_depth: int,
    expected: int,
) -> None:
    buffer = np.zeros((2, 2, 3), dtype=np.uint8)
    buffer[0, 0, CHANNEL_G] = 15
    buffer[0, 1, CHANNEL_G] = 20
    buffer[1, 0, CHANNEL_G] = 10
    cursor: Cursor = (CHANNEL_G, 1, 1)
    features = extract_features(buffer, cursor, bit_depth=bit_depth)
    assert int(features[_MED_INDEX]) == 15
    model = build_gbdt_channel_model(
        "G",
        baseline_q8=baseline_q8,
        trees=tuple(build_gbdt_leaf_tree(value) for value in leaf_values_q8),
    )

    prediction = _predict_scalar(model, features, bit_depth=bit_depth)

    assert prediction == expected


def test_gbdt_predictor_matches_manual_tree_formula_and_shared_channel_features_passes() -> None:
    image = build_sample_image(3, 4, kind="random", seed=DEFAULT_SEED)
    models = build_gbdt_channel_models()
    predictor = _predictor(models)
    for channel in CHANNELS:
        model = models[CHANNEL_ORDER[channel]]
        assert all("channel" not in name for name in feature_names(channel))
        plane = predictor.predict_channel(image, channel)
        for cursor in iter_channel_traversal(3, 4, channel):
            _, row, col = cursor
            features = extract_features(image, cursor)
            correction_q8 = int(model.baseline_q8) + sum(
                _evaluate_tree_scalar(
                    tree,
                    features,
                    threshold_fractional_bits=model.threshold_fractional_bits,
                )
                for tree in model.trees
            )
            correction_units = int(round_rshift(correction_q8, model.leaf_fractional_bits))
            expected = int(
                finalize_prediction(
                    int(features[_MED_INDEX]) + correction_units,
                    bit_depth=8,
                )
            )
            assert predictor.predict(image, cursor) == expected
            assert int(plane[row, col]) == expected


def test_gbdt_predictor_exposes_protocol_and_batch_stream_parity_passes() -> None:
    predictor = _predictor(build_gbdt_channel_models())
    assert isinstance(predictor, Predictor)
    assert predictor.predictor_id == GBDT_ID
    assert predictor.predictor_id == "gbdt"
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


def test_gbdt_predictions_ignore_current_future_and_later_channel_sentinels_passes() -> None:
    predictor = _predictor(build_gbdt_channel_models())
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


def test_gbdt_predictor_performs_no_io_ml_framework_calls_or_buffer_mutation_passes(
    mocker: MockerFixture,
) -> None:
    mocker.patch("builtins.open", side_effect=AssertionError("unexpected file I/O"))
    mocker.patch(
        "sklearn.ensemble.HistGradientBoostingRegressor.predict",
        side_effect=AssertionError("sklearn predict must not be called"),
    )
    image = build_image(height=3, width=4, seed=DEFAULT_SEED)
    before = image.copy()
    predictor = _predictor(build_gbdt_channel_models())
    for channel in CHANNELS:
        plane = predictor.predict_channel(image, channel)
        assert not np.shares_memory(plane, image)
        for cursor in iter_channel_traversal(3, 4, channel):
            assert 0 <= predictor.predict(image, cursor) <= 255
    np.testing.assert_array_equal(image, before)


def test_gbdt_bundle_save_load_roundtrip_preserves_artifacts_metadata_and_predictions_passes(
    tmp_path: Path,
) -> None:
    models = build_gbdt_channel_models()
    predictor_before = GBDTPredictor((models["G"], models["R"], models["B"]))
    image = build_sample_image(3, 4, kind="random", seed=DEFAULT_SEED)

    bundle_dir, metadata = write_gbdt_bundle(tmp_path / "models", channel_models=models)

    assert {path.name for path in bundle_dir.iterdir()} == {
        "G.joblib",
        "R.joblib",
        "B.joblib",
        METADATA_FILENAME,
    }
    assert metadata.predictor is PredictorIdType.GBDT
    assert metadata.predictor.value == "gbdt"
    assert metadata.version == DEFAULT_VERSION == "v1"
    assert metadata.feature_contract_version == FEATURE_CONTRACT_VERSION
    assert metadata.quantization["format"] == "q8"
    assert metadata.quantization["fractional_bits"] == 8
    assert validate_bundle(bundle_dir) == metadata
    loaded_bundle = load_bundle(bundle_dir)
    assert loaded_bundle.bundle_hash == metadata.bundle_hash
    for channel_name in CHANNEL_ORDER:
        loaded_model = cast(GBDTChannelModel, loaded_bundle.channel(channel_name))
        assert isinstance(loaded_model, GBDTChannelModel)
        assert loaded_model.channel == channel_name
        assert int(loaded_model.baseline_q8) == int(models[channel_name].baseline_q8)
        assert loaded_model.feature_contract_version == FEATURE_CONTRACT_VERSION
        assert len(loaded_model.trees) == len(models[channel_name].trees)
        for loaded_tree, original_tree in zip(
            loaded_model.trees,
            models[channel_name].trees,
            strict=True,
        ):
            np.testing.assert_array_equal(
                loaded_tree.feature_index,
                original_tree.feature_index,
            )
            np.testing.assert_array_equal(loaded_tree.threshold_q16, original_tree.threshold_q16)
            np.testing.assert_array_equal(loaded_tree.left_child, original_tree.left_child)
            np.testing.assert_array_equal(loaded_tree.right_child, original_tree.right_child)
            np.testing.assert_array_equal(loaded_tree.leaf_value_q8, original_tree.leaf_value_q8)
            np.testing.assert_array_equal(loaded_tree.is_leaf, original_tree.is_leaf)
    assert not np.array_equal(
        models["G"].trees[0].feature_index,
        models["R"].trees[0].feature_index,
    )
    assert not np.array_equal(
        models["R"].trees[0].feature_index,
        models["B"].trees[0].feature_index,
    )
    predictor_after = create_gbdt_predictor(bundle=loaded_bundle)
    for channel_index in CHANNELS:
        np.testing.assert_array_equal(
            predictor_after.predict_channel(image, channel_index),
            predictor_before.predict_channel(image, channel_index),
        )
        for cursor in iter_channel_traversal(3, 4, channel_index):
            assert predictor_after.predict(image, cursor) == predictor_before.predict(image, cursor)


def test_gbdt_predictor_factory_validation_rejects_invalid_bundles_fails() -> None:
    models = build_gbdt_channel_models()
    with pytest.raises(ValueError, match="requires a validated G/R/B model bundle"):
        create_gbdt_predictor(bundle=None)
    with pytest.raises(ValueError, match="requires a model bundle with method 'gbdt'"):
        create_gbdt_predictor(
            bundle=SimpleNamespace(
                method="linear",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels=models,
            )
        )
    with pytest.raises(ValueError, match="feature contract version mismatch"):
        create_gbdt_predictor(bundle=_bundle(models, feature_contract_version="v2"))
    with pytest.raises(TypeError, match="must expose a G/R/B channel mapping"):
        create_gbdt_predictor(
            bundle=SimpleNamespace(
                method="gbdt",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels=None,
            )
        )
    with pytest.raises(ValueError, match="missing channel 'B'"):
        create_gbdt_predictor(
            bundle=SimpleNamespace(
                method="gbdt",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels={"G": models["G"], "R": models["R"]},
            )
        )
    with pytest.raises(TypeError, match="unsupported artifact type"):
        create_gbdt_predictor(
            bundle=SimpleNamespace(
                method="gbdt",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels={"G": models["G"], "R": models["R"], "B": object()},
            )
        )
    wrong_channel = build_gbdt_channel_model("G")
    with pytest.raises(ValueError, match="contains a model for 'G'"):
        create_gbdt_predictor(
            bundle=SimpleNamespace(
                method="gbdt",
                metadata=SimpleNamespace(feature_contract_version="v1"),
                channels={"G": models["G"], "R": wrong_channel, "B": models["B"]},
            )
        )


def test_gbdt_tree_validation_rejects_malformed_structures_fails() -> None:
    base = build_gbdt_split_tree(0, 10 << 16, 128, -128)
    with pytest.raises(TypeError, match=r"must be a numpy\.ndarray"):
        _tree_from(base, is_leaf=cast(np.ndarray, [False, True, True]))
    with pytest.raises(TypeError, match="must use dtype bool"):
        _tree_from(base, is_leaf=base.is_leaf.astype(np.uint8))
    with pytest.raises(TypeError, match="must use dtype int32"):
        _tree_from(base, feature_index=base.feature_index.astype(np.int64))
    with pytest.raises(TypeError, match="must use dtype int64"):
        _tree_from(base, threshold_q16=base.threshold_q16.astype(np.int32))
    with pytest.raises(ValueError, match="must be 1-D"):
        _tree_from(base, feature_index=base.feature_index.reshape(1, 3))
    with pytest.raises(ValueError, match="at least one node"):
        _tree_from(
            base,
            feature_index=np.zeros((0,), dtype=np.int32),
            threshold_q16=np.zeros((0,), dtype=np.int64),
            left_child=np.zeros((0,), dtype=np.int32),
            right_child=np.zeros((0,), dtype=np.int32),
            leaf_value_q8=np.zeros((0,), dtype=np.int32),
            is_leaf=np.zeros((0,), dtype=np.bool_),
        )
    with pytest.raises(ValueError, match="length mismatch"):
        _tree_from(base, leaf_value_q8=base.leaf_value_q8[:-1])
    with pytest.raises(ValueError, match="non-negative feature index"):
        _tree_from(base, feature_index=np.array([-1, 0, 0], dtype=np.int32))
    with pytest.raises(ValueError, match="outside the node table"):
        _tree_from(base, right_child=np.array([3, 0, 0], dtype=np.int32))
    with pytest.raises(ValueError, match="single acyclic tree"):
        _tree_from(base, left_child=np.array([0, 0, 0], dtype=np.int32))
    reachable = build_gbdt_tree(
        feature_index=(0, 0, 0, 0, 0),
        threshold_q16=(0, 0, 0, 0, 0),
        left_child=(1, 3, 0, 0, 0),
        right_child=(2, 4, 0, 0, 0),
        leaf_value_q8=(0, 0, 0, 0, 0),
        is_leaf=(False, False, True, True, True),
    )
    with pytest.raises(ValueError, match="unreachable nodes"):
        _tree_from(
            reachable,
            is_leaf=np.array([False, True, True, True, True], dtype=np.bool_),
        )


def test_gbdt_channel_model_validation_rejects_malformed_models_fails() -> None:
    model = build_gbdt_channel_model("G")
    with pytest.raises(ValueError, match="channel must be one of"):
        GBDTChannelModel(channel="X", baseline_q8=model.baseline_q8, trees=model.trees)
    with pytest.raises(ValueError, match="feature contract version must be"):
        GBDTChannelModel(
            channel="G",
            baseline_q8=model.baseline_q8,
            trees=model.trees,
            feature_contract_version="v2",
        )
    with pytest.raises(ValueError, match="tree structure version must be"):
        GBDTChannelModel(
            channel="G",
            baseline_q8=model.baseline_q8,
            trees=model.trees,
            tree_structure_version="v2",
        )
    with pytest.raises(ValueError, match="threshold fractional bits must be 16"):
        GBDTChannelModel(
            channel="G",
            baseline_q8=model.baseline_q8,
            trees=model.trees,
            threshold_fractional_bits=8,
        )
    with pytest.raises(ValueError, match="leaf fractional bits must be 8"):
        GBDTChannelModel(
            channel="G",
            baseline_q8=model.baseline_q8,
            trees=model.trees,
            leaf_fractional_bits=16,
        )
    bool_baseline: object = True
    with pytest.raises(TypeError, match="baseline_q8 must be a signed int32 scalar"):
        GBDTChannelModel(
            channel="G",
            baseline_q8=cast(np.int32, bool_baseline),
            trees=model.trees,
        )
    with pytest.raises(TypeError, match="baseline_q8 must be a signed int32 scalar"):
        GBDTChannelModel(channel="G", baseline_q8=cast(np.int32, "0"), trees=model.trees)
    with pytest.raises(ValueError, match="baseline_q8 must fit in signed int32"):
        GBDTChannelModel(
            channel="G",
            baseline_q8=cast(np.int32, 1 << 31),
            trees=model.trees,
        )
    with pytest.raises(ValueError, match="at least one quantized tree"):
        GBDTChannelModel(channel="G", baseline_q8=model.baseline_q8, trees=())
    with pytest.raises(ValueError, match="at least one quantized tree"):
        GBDTChannelModel(
            channel="G",
            baseline_q8=model.baseline_q8,
            trees=cast(tuple[GBDTTree, ...], []),
        )
    with pytest.raises(TypeError, match="must be GBDTTree instances"):
        GBDTChannelModel(
            channel="G",
            baseline_q8=model.baseline_q8,
            trees=cast(tuple[GBDTTree, ...], (object(),)),
        )
    with pytest.raises(ValueError, match="exceeds the 12 features of channel 'G'"):
        build_gbdt_channel_model("G", trees=(build_gbdt_split_tree(12, 0, 1, -1),))
    with pytest.raises(ValueError, match="exceeds the 13 features of channel 'R'"):
        build_gbdt_channel_model("R", trees=(build_gbdt_split_tree(13, 0, 1, -1),))
    assert build_gbdt_channel_model("R", trees=(build_gbdt_split_tree(12, 0, 1, -1),)).channel == (
        "R"
    )
    assert build_gbdt_channel_model("B", trees=(build_gbdt_split_tree(13, 0, 1, -1),)).channel == (
        "B"
    )
