from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from jpg_compress.entropy.context import (
    BIAS_RESCALE_THRESHOLD,
    CONTEXT_COUNT,
    CONTEXT_MODEL_ID,
    CONTEXT_OFFSETS,
    DEFAULT_BIAS_CORRECTION,
    GRADIENT_DEAD_ZONE,
    ContextModel,
    compute_context,
    compute_context_plane,
    context_from_neighbors,
    quantize_gradient,
)
from jpg_compress.utils.pixels import (
    CHANNEL_B,
    CHANNEL_G,
    CHANNEL_R,
    LEFT,
    NORTH,
    NORTH_EAST,
    NORTH_WEST,
    Cursor,
    boundary_fallback,
    extract_causal_neighborhood,
    iter_channel_traversal,
    iter_traversal,
)
from tests.factories import DEFAULT_SEED, build_causal_buffer, build_image, build_residual_stream

CHANNELS = (CHANNEL_G, CHANNEL_R, CHANNEL_B)
CHANNEL_IDS = ("g", "r", "b")

_CONTEXT_OPERATIONS: list[tuple[Callable[[ContextModel, object], object], str]] = [
    (lambda model, context: model.bias_estimate(cast(int, context)), "context"),
    (lambda model, context: model.bias_sum(cast(int, context)), "context"),
    (lambda model, context: model.bias_count(cast(int, context)), "context"),
    (lambda model, context: model.apply_bias(0, cast(int, context)), "context"),
    (lambda model, context: model.remove_bias(0, cast(int, context)), "context"),
    (lambda model, context: model.update_bias(0, cast(int, context)), "context"),
]
_CONTEXT_OPERATION_IDS = [
    "bias-estimate",
    "bias-sum",
    "bias-count",
    "apply-bias",
    "remove-bias",
    "update-bias",
]


def _build_buffer(height: int, width: int, *, image_kind: str) -> np.ndarray:
    image = build_image(height=height, width=width, seed=DEFAULT_SEED)
    if image_kind == "saturated":
        return np.where(image < 128, 0, 255).astype(np.uint8)
    return image


def _non_causal_mask(height: int, width: int, cursor: Cursor) -> np.ndarray:
    channel, row, col = cursor
    mask = np.zeros((height, width, 3), dtype=bool)
    for candidate_channel in range(3):
        for candidate_row in range(height):
            for candidate_col in range(width):
                is_causal = candidate_channel < channel or (
                    candidate_channel == channel
                    and (candidate_row < row or (candidate_row == row and candidate_col < col))
                )
                if not is_causal:
                    mask[candidate_row, candidate_col, candidate_channel] = True
    return mask


def _with_mutated_non_causal(buffer: np.ndarray, cursor: Cursor) -> np.ndarray:
    mutated = buffer.copy()
    mask = _non_causal_mask(buffer.shape[0], buffer.shape[1], cursor)
    mutated[mask] = np.bitwise_xor(mutated[mask], np.uint8(255))
    return mutated


def test_context_model_constants_are_stable_passes() -> None:
    assert CONTEXT_MODEL_ID == "shared_causal"
    assert ContextModel.context_model_id == CONTEXT_MODEL_ID
    assert CONTEXT_COUNT == 27
    assert ContextModel.context_count == CONTEXT_COUNT
    assert GRADIENT_DEAD_ZONE == 2
    assert BIAS_RESCALE_THRESHOLD == 256
    assert DEFAULT_BIAS_CORRECTION is False
    assert CONTEXT_OFFSETS == (LEFT, NORTH, NORTH_WEST, NORTH_EAST)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-300, -1),
        (-3, -1),
        (-2, 0),
        (-1, 0),
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 1),
        (300, 1),
    ],
    ids=[
        "far-negative",
        "below-dead-zone",
        "negative-dead-zone-edge",
        "slightly-negative",
        "zero",
        "slightly-positive",
        "positive-dead-zone-edge",
        "above-dead-zone",
        "far-positive",
    ],
)
def test_quantize_gradient_dead_zone_passes(value: int, expected: int) -> None:
    quantized = quantize_gradient(value)

    assert quantized == expected
    assert isinstance(quantized, int)
    assert not isinstance(quantized, bool)


@pytest.mark.parametrize(
    ("left", "north", "north_west", "north_east", "expected"),
    [
        (128, 128, 128, 128, 13),
        (100, 100, 100, 102, 13),
        (100, 100, 100, 98, 13),
        (100, 50, 150, 100, 20),
        (0, 20, 10, 40, 26),
        (40, 20, 30, 10, 0),
        (100, 80, 80, 120, 21),
        (100, 120, 100, 100, 7),
        (100, 100, 120, 100, 11),
    ],
    ids=[
        "fallback-midpoint",
        "north-east-dead-zone-upper",
        "north-east-dead-zone-lower",
        "mixed-gradients",
        "max-context-26",
        "min-context-0",
        "d1-positive-d2-zero-d3-negative",
        "d1-negative-d2-positive-d3-zero",
        "d1-zero-d2-negative-d3-positive",
    ],
)
def test_context_from_neighbors_matches_documented_formula_passes(
    left: int,
    north: int,
    north_west: int,
    north_east: int,
    expected: int,
) -> None:
    context = context_from_neighbors(left, north, north_west, north_east)

    assert context == expected
    assert isinstance(context, int)
    assert not isinstance(context, bool)


def test_context_from_neighbors_covers_full_context_range_passes() -> None:
    contexts = set()

    for q1 in (-1, 0, 1):
        for q2 in (-1, 0, 1):
            for q3 in (-1, 0, 1):
                left = 128
                north_west = left + 3 * q3
                north = north_west + 3 * q2
                north_east = north + 3 * q1
                expected = (q1 + 1) * 9 + (q2 + 1) * 3 + (q3 + 1)

                context = context_from_neighbors(left, north, north_west, north_east)

                assert context == expected
                assert 0 <= context < CONTEXT_COUNT
                contexts.add(context)

    assert contexts == set(range(CONTEXT_COUNT))


def test_compute_context_uses_shared_causal_neighborhood_passes() -> None:
    sentinel = 250
    cursor: Cursor = (CHANNEL_R, 2, 3)
    buffer = build_causal_buffer(
        height=4,
        width=5,
        cursor=cursor,
        seed=DEFAULT_SEED,
        sentinel=sentinel,
    )
    neighbors = extract_causal_neighborhood(buffer, cursor, CONTEXT_OFFSETS)

    context = compute_context(buffer, cursor)

    assert sentinel not in neighbors
    assert context == context_from_neighbors(*neighbors)
    assert ContextModel().context_at(buffer, cursor) == context


@pytest.mark.parametrize(
    "operation",
    [compute_context, ContextModel().context_at],
    ids=["compute-context", "context-model-context-at"],
)
@pytest.mark.parametrize(
    ("buffer", "cursor", "bit_depth", "error", "message"),
    [
        (
            [[[0, 0, 0]]],
            (CHANNEL_G, 0, 0),
            8,
            TypeError,
            r"must be a numpy\.ndarray",
        ),
        (
            build_image(height=2, width=2, seed=DEFAULT_SEED),
            (CHANNEL_G, 2, 0),
            8,
            ValueError,
            r"outside a 2x2 image",
        ),
        (
            build_image(height=2, width=2, seed=DEFAULT_SEED),
            (CHANNEL_G, 0, 0),
            16,
            ValueError,
            r"Unsupported bit depth: 16",
        ),
    ],
    ids=["buffer", "cursor", "bit-depth"],
)
def test_public_context_entry_points_reject_malformed_inputs_fails(
    operation: Callable[..., int],
    buffer: object,
    cursor: Cursor,
    bit_depth: int,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        operation(cast(np.ndarray, buffer), cursor, bit_depth=bit_depth)


@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
def test_tiny_1x1_context_uses_shared_fallback_midpoint_passes(channel: int) -> None:
    sentinel = 250
    cursor: Cursor = (channel, 0, 0)
    buffer = build_causal_buffer(
        height=1,
        width=1,
        cursor=cursor,
        seed=DEFAULT_SEED,
        sentinel=sentinel,
    )
    fallback = boundary_fallback()
    expected = context_from_neighbors(fallback, fallback, fallback, fallback)

    neighbors = extract_causal_neighborhood(buffer, cursor, CONTEXT_OFFSETS)
    plane = compute_context_plane(buffer, channel)

    assert neighbors == (fallback,) * len(CONTEXT_OFFSETS)
    assert compute_context(buffer, cursor) == expected
    assert plane.dtype == np.int64
    assert plane.shape == (1, 1)
    assert int(plane[0, 0]) == expected


def test_2x2_boundary_context_uses_shared_fallback_without_clamping_passes() -> None:
    buffer = np.zeros((2, 2, 3), dtype=np.uint8)
    buffer[0, 0, CHANNEL_G] = 10
    buffer[0, 1, CHANNEL_G] = 20
    buffer[1, 0, CHANNEL_G] = 30
    buffer[1, 1, CHANNEL_G] = 255
    cursor: Cursor = (CHANNEL_G, 1, 1)

    context = compute_context(buffer, cursor)
    plane = compute_context_plane(buffer, CHANNEL_G)

    assert context == 24
    assert int(plane[1, 1]) == 24


@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
def test_sentinel_current_future_and_later_channel_values_never_affect_contexts(
    channel: int,
) -> None:
    sentinel = 250
    cursor: Cursor = (channel, 2, 3)
    buffer = build_causal_buffer(
        height=4,
        width=5,
        cursor=cursor,
        seed=DEFAULT_SEED,
        sentinel=sentinel,
    )
    neighbors = extract_causal_neighborhood(buffer, cursor, CONTEXT_OFFSETS)
    context = compute_context(buffer, cursor)
    mutated = _with_mutated_non_causal(buffer, cursor)

    assert sentinel not in neighbors
    assert compute_context(mutated, cursor) == context
    assert ContextModel().context_at(mutated, cursor) == context
    assert int(compute_context_plane(mutated, channel)[2, 3]) == context


def test_future_mutation_does_not_change_earlier_contexts_passes() -> None:
    height, width = 2, 3
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)
    original_planes = {channel: compute_context_plane(buffer, channel) for channel in CHANNELS}
    cursors = list(iter_traversal(height, width))

    for index, cursor in enumerate(cursors):
        mutated = _with_mutated_non_causal(buffer, cursor)
        for earlier in cursors[: index + 1]:
            channel, row, col = earlier
            expected = int(original_planes[channel][row, col])

            assert compute_context(mutated, earlier) == expected
            assert ContextModel().context_at(mutated, earlier) == expected
            assert int(compute_context_plane(mutated, channel)[row, col]) == expected


@pytest.mark.parametrize("channel", CHANNELS, ids=CHANNEL_IDS)
@pytest.mark.parametrize(
    ("height", "width", "image_kind"),
    [
        (4, 5, "random"),
        (1, 1, "random"),
        (2, 2, "random"),
        (1, 5, "random"),
        (5, 1, "random"),
        (3, 4, "saturated"),
    ],
    ids=[
        "random",
        "tiny-1x1",
        "tiny-2x2",
        "single-row",
        "single-column",
        "edge-values",
    ],
)
def test_batch_context_plane_matches_streaming_context_passes(
    channel: int,
    height: int,
    width: int,
    image_kind: str,
) -> None:
    buffer = _build_buffer(height, width, image_kind=image_kind)
    before = buffer.copy()
    model = ContextModel()

    plane = model.context_plane(buffer, channel)
    module_plane = compute_context_plane(buffer, channel)

    assert plane.dtype == np.int64
    assert plane.shape == (height, width)
    np.testing.assert_array_equal(plane, module_plane)
    assert int(plane.min()) >= 0
    assert int(plane.max()) < CONTEXT_COUNT
    for cursor in iter_channel_traversal(height, width, channel):
        _, row, col = cursor
        streamed = model.context_at(buffer, cursor)
        assert streamed == compute_context(buffer, cursor)
        assert streamed == int(plane[row, col])
        assert isinstance(streamed, int)
        assert not isinstance(streamed, bool)
    np.testing.assert_array_equal(buffer, before)


def test_context_and_bias_functions_are_deterministic_and_integer_typed_passes() -> None:
    buffer = build_image(height=3, width=4, seed=DEFAULT_SEED)
    cursor: Cursor = (CHANNEL_B, 2, 3)
    model = ContextModel(bias_correction=True)

    first_context = compute_context(buffer, cursor)
    second_context = compute_context(buffer, cursor)
    first_plane = compute_context_plane(buffer, CHANNEL_R)
    second_plane = compute_context_plane(buffer, CHANNEL_R)
    model.update_bias(5, 0)

    assert first_context == second_context
    assert isinstance(first_context, int)
    assert not isinstance(first_context, bool)
    assert first_plane.dtype == np.int64
    np.testing.assert_array_equal(first_plane, second_plane)
    assert model.bias_estimate(0) == 5
    assert isinstance(model.bias_estimate(0), int)
    assert not isinstance(model.bias_estimate(0), bool)
    assert model.apply_bias(10, 0) == 5
    assert model.apply_bias(10, 0) == 5
    assert model.remove_bias(5, 0) == 10
    assert model.remove_bias(5, 0) == 10


@pytest.mark.parametrize(
    "value",
    [1, 0, "true", None],
    ids=["int-one", "int-zero", "string", "none"],
)
def test_context_model_bias_flag_fails_for_non_boolean(value: object) -> None:
    with pytest.raises(TypeError, match="bias_correction must be a boolean"):
        ContextModel(bias_correction=cast(bool, value))


def test_bias_correction_is_disabled_by_default_passes() -> None:
    model = ContextModel()

    assert model.bias_correction_enabled is False
    assert model.bias_enabled is False
    for context in range(CONTEXT_COUNT):
        assert model.bias_sum(context) == 0
        assert model.bias_count(context) == 0
        assert model.bias_estimate(context) == 0

    assert model.apply_bias(-7, 5) == -7
    assert model.remove_bias(9, 5) == 9
    model.update_bias(123, 5)

    assert model.bias_sum(5) == 0
    assert model.bias_count(5) == 0
    assert model.bias_estimate(5) == 0
    assert model.apply_bias(-7, 5) == -7


def test_bias_update_tracks_running_mean_with_round_half_away_from_zero_passes() -> None:
    model = ContextModel(bias_correction=True)
    assert model.bias_correction_enabled is True
    assert model.bias_enabled is True
    assert model.bias_estimate(0) == 0

    model.update_bias(1, 0)
    assert (model.bias_sum(0), model.bias_count(0), model.bias_estimate(0)) == (1, 1, 1)
    model.update_bias(0, 0)
    assert (model.bias_sum(0), model.bias_count(0), model.bias_estimate(0)) == (1, 2, 1)
    model.update_bias(0, 0)
    assert (model.bias_sum(0), model.bias_count(0), model.bias_estimate(0)) == (1, 3, 0)

    model.update_bias(-1, 1)
    assert (model.bias_sum(1), model.bias_count(1), model.bias_estimate(1)) == (-1, 1, -1)
    model.update_bias(0, 1)
    assert (model.bias_sum(1), model.bias_count(1), model.bias_estimate(1)) == (-1, 2, -1)
    model.update_bias(0, 1)
    assert (model.bias_sum(1), model.bias_count(1), model.bias_estimate(1)) == (-1, 3, 0)
    assert (model.bias_sum(0), model.bias_count(0), model.bias_estimate(0)) == (1, 3, 0)


def test_bias_adjusted_residual_inversion_is_exact_and_symmetric_passes() -> None:
    raw_residuals = [int(value) for value in build_residual_stream(shape=(64,), seed=DEFAULT_SEED)]
    generated_contexts = tuple(
        (index * 5) % CONTEXT_COUNT for index in range(len(raw_residuals) - 4)
    )
    contexts = (0, 0, 1, 0, *generated_contexts)
    encoder = ContextModel(bias_correction=True)
    decoder = ContextModel(bias_correction=True)

    adjusted_stream = []
    for raw, context in zip(raw_residuals, contexts, strict=True):
        adjusted = encoder.apply_bias(raw, context)
        adjusted_stream.append(adjusted)
        encoder.update_bias(raw, context)

    recovered = []
    for adjusted, context in zip(adjusted_stream, contexts, strict=True):
        raw = decoder.remove_bias(adjusted, context)
        recovered.append(raw)
        decoder.update_bias(raw, context)

    assert recovered == raw_residuals
    assert adjusted_stream != raw_residuals
    for context in range(CONTEXT_COUNT):
        assert decoder.bias_sum(context) == encoder.bias_sum(context)
        assert decoder.bias_count(context) == encoder.bias_count(context)
        assert decoder.bias_estimate(context) == encoder.bias_estimate(context)


def test_bias_rescale_triggers_at_documented_threshold_passes() -> None:
    model = ContextModel(bias_correction=True)

    for _ in range(BIAS_RESCALE_THRESHOLD - 1):
        model.update_bias(1, 0)

    assert (model.bias_sum(0), model.bias_count(0), model.bias_estimate(0)) == (255, 255, 1)

    model.update_bias(1, 0)

    assert (model.bias_sum(0), model.bias_count(0), model.bias_estimate(0)) == (128, 128, 1)


def test_bias_rescale_rounds_sum_half_away_from_zero_at_tie_passes() -> None:
    model = ContextModel(bias_correction=True)

    for _ in range(BIAS_RESCALE_THRESHOLD - 1):
        model.update_bias(0, 0)
        model.update_bias(0, 1)
    model.update_bias(1, 0)
    model.update_bias(-1, 1)

    assert (model.bias_sum(0), model.bias_count(0)) == (1, 128)
    assert (model.bias_sum(1), model.bias_count(1)) == (-1, 128)
    assert model.bias_estimate(0) == 0
    assert model.bias_estimate(1) == 0


def test_bias_rescale_keeps_encoder_decoder_synchronized_passes() -> None:
    raw_residuals = [
        int(value)
        for value in build_residual_stream(
            shape=(BIAS_RESCALE_THRESHOLD + 100,),
            seed=DEFAULT_SEED,
            low=-80,
            high=80,
        )
    ]
    contexts = (0,) * len(raw_residuals)
    encoder = ContextModel(bias_correction=True)
    decoder = ContextModel(bias_correction=True)

    adjusted_stream = []
    for raw, context in zip(raw_residuals, contexts, strict=True):
        adjusted_stream.append(encoder.apply_bias(raw, context))
        encoder.update_bias(raw, context)

    recovered = []
    for adjusted, context in zip(adjusted_stream, contexts, strict=True):
        raw = decoder.remove_bias(adjusted, context)
        recovered.append(raw)
        decoder.update_bias(raw, context)

    assert recovered == raw_residuals
    assert encoder.bias_count(0) == BIAS_RESCALE_THRESHOLD // 2 + 100
    assert decoder.bias_sum(0) == encoder.bias_sum(0)
    assert decoder.bias_count(0) == encoder.bias_count(0)
    assert decoder.bias_estimate(0) == encoder.bias_estimate(0)


@pytest.mark.parametrize(
    "reset_method",
    [ContextModel.reset_bias, ContextModel.reset],
    ids=["reset-bias", "reset"],
)
def test_reset_clears_bias_state_for_next_image_passes(
    reset_method: Callable[[ContextModel], None],
) -> None:
    model = ContextModel(bias_correction=True)
    model.update_bias(17, 4)
    model.update_bias(-9, 10)

    reset_method(model)

    for context in range(CONTEXT_COUNT):
        assert model.bias_sum(context) == 0
        assert model.bias_count(context) == 0
        assert model.bias_estimate(context) == 0
    fresh = ContextModel(bias_correction=True)
    assert model.apply_bias(23, 4) == fresh.apply_bias(23, 4) == 23
    model.update_bias(23, 4)
    fresh.update_bias(23, 4)
    assert (model.bias_sum(4), model.bias_count(4), model.bias_estimate(4)) == (23, 1, 23)
    assert (fresh.bias_sum(4), fresh.bias_count(4), fresh.bias_estimate(4)) == (23, 1, 23)


@pytest.mark.parametrize(("operation", "_name"), _CONTEXT_OPERATIONS, ids=_CONTEXT_OPERATION_IDS)
@pytest.mark.parametrize("context", [-1, CONTEXT_COUNT], ids=["negative", "too-large"])
def test_bias_functions_fail_for_out_of_range_context(
    operation: Callable[[ContextModel, object], object],
    _name: str,
    context: int,
) -> None:
    with pytest.raises(ValueError, match=r"Context ID must be in \[0, 26\]"):
        operation(ContextModel(bias_correction=True), context)


@pytest.mark.parametrize(("operation", "name"), _CONTEXT_OPERATIONS, ids=_CONTEXT_OPERATION_IDS)
@pytest.mark.parametrize(
    "context",
    [True, 1.5, "0", None],
    ids=["bool", "float", "string", "none"],
)
def test_bias_functions_fail_for_non_integer_context(
    operation: Callable[[ContextModel, object], object],
    name: str,
    context: object,
) -> None:
    with pytest.raises(TypeError, match=f"{name} must be an integer"):
        operation(ContextModel(bias_correction=True), context)


@pytest.mark.parametrize(
    ("operation", "name"),
    [
        (lambda model, value: model.apply_bias(cast(int, value), 0), "raw_residual"),
        (lambda model, value: model.remove_bias(cast(int, value), 0), "adjusted_residual"),
        (lambda model, value: model.update_bias(cast(int, value), 0), "raw_residual"),
    ],
    ids=["apply-bias", "remove-bias", "update-bias"],
)
@pytest.mark.parametrize(
    "value",
    [True, 1.5, "0", None],
    ids=["bool", "float", "string", "none"],
)
def test_bias_functions_fail_for_non_integer_residuals(
    operation: Callable[[ContextModel, object], object],
    name: str,
    value: object,
) -> None:
    with pytest.raises(TypeError, match=f"{name} must be an integer"):
        operation(ContextModel(bias_correction=True), value)
