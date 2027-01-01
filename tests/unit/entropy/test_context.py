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
from tests.factories import (
    DEFAULT_SEED,
    build_causal_buffer,
    build_image,
    build_residual_stream,
    build_sample_image,
    mutate_non_causal,
)

CHANNELS = (CHANNEL_G, CHANNEL_R, CHANNEL_B)


def _build_buffer(height: int, width: int, *, image_kind: str) -> np.ndarray:
    return build_sample_image(height, width, kind=image_kind, seed=DEFAULT_SEED)


def test_context_model_constants_and_full_range_context_ids_passes() -> None:
    assert CONTEXT_MODEL_ID == "shared_causal"
    assert ContextModel.context_model_id == CONTEXT_MODEL_ID
    assert CONTEXT_COUNT == 27
    assert ContextModel.context_count == CONTEXT_COUNT
    assert GRADIENT_DEAD_ZONE == 2
    assert BIAS_RESCALE_THRESHOLD == 256
    assert DEFAULT_BIAS_CORRECTION is False
    assert CONTEXT_OFFSETS == (LEFT, NORTH, NORTH_WEST, NORTH_EAST)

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


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-300, -1),
        (-2, 0),
        (0, 0),
        (2, 0),
        (300, 1),
    ],
    ids=[
        "far-negative",
        "negative-dead-zone-edge",
        "zero",
        "positive-dead-zone-edge",
        "far-positive",
    ],
)
def test_quantize_gradient_dead_zone_golden_passes(value: int, expected: int) -> None:
    quantized = quantize_gradient(value)

    assert quantized == expected
    assert isinstance(quantized, int)
    assert not isinstance(quantized, bool)


@pytest.mark.parametrize(
    ("neighbors", "expected"),
    [
        ((128, 128, 128, 128), 13),
        ((100, 100, 100, 102), 13),
        ((100, 50, 150, 100), 20),
        ((0, 20, 10, 40), 26),
        ((40, 20, 30, 10), 0),
        ((100, 80, 80, 120), 21),
        ((100, 120, 100, 100), 7),
    ],
    ids=[
        "fallback-midpoint",
        "north-east-dead-zone",
        "mixed-gradients",
        "max-context",
        "min-context",
        "d1-positive-d2-zero-d3-negative",
        "d1-negative-d2-positive-d3-zero",
    ],
)
def test_context_from_neighbors_golden_passes(
    neighbors: tuple[int, int, int, int], expected: int
) -> None:
    context = context_from_neighbors(*neighbors)

    assert context == expected
    assert isinstance(context, int)
    assert not isinstance(context, bool)


def test_public_context_entry_points_reject_malformed_inputs_fails() -> None:
    valid = build_image(height=2, width=2)
    cases = [
        ([[[0, 0, 0]]], (CHANNEL_G, 0, 0), 8, TypeError, r"must be a numpy\.ndarray"),
        (valid, (CHANNEL_G, 2, 0), 8, ValueError, r"outside a 2x2 image"),
        (valid, (CHANNEL_G, 0, 0), 16, ValueError, "Unsupported bit depth: 16"),
    ]
    for buffer, cursor, bit_depth, error, message in cases:
        for operation in (compute_context, ContextModel().context_at):
            with pytest.raises(error, match=message):
                operation(cast(np.ndarray, buffer), cursor, bit_depth=bit_depth)


def test_context_computation_matches_shared_neighborhood_and_trusted_paths_passes() -> None:
    sentinel = 250
    cursor: Cursor = (CHANNEL_R, 2, 3)
    buffer = build_causal_buffer(
        height=4, width=5, cursor=cursor, seed=DEFAULT_SEED, sentinel=sentinel
    )
    neighbors = extract_causal_neighborhood(buffer, cursor, CONTEXT_OFFSETS)
    context = compute_context(buffer, cursor)

    assert sentinel not in neighbors
    assert context == context_from_neighbors(*neighbors)
    assert ContextModel().context_at(buffer, cursor) == context
    assert ContextModel().context_at_trusted(buffer, cursor) == context

    for channel in CHANNELS:
        tiny_cursor: Cursor = (channel, 0, 0)
        tiny = build_causal_buffer(
            height=1, width=1, cursor=tiny_cursor, seed=DEFAULT_SEED, sentinel=sentinel
        )
        fallback = boundary_fallback()
        expected = context_from_neighbors(fallback, fallback, fallback, fallback)
        assert extract_causal_neighborhood(tiny, tiny_cursor, CONTEXT_OFFSETS) == (fallback,) * 4
        assert compute_context(tiny, tiny_cursor) == expected
        assert int(compute_context_plane(tiny, channel)[0, 0]) == expected

    boundary = np.zeros((2, 2, 3), dtype=np.uint8)
    boundary[0, 0, CHANNEL_G] = 10
    boundary[0, 1, CHANNEL_G] = 20
    boundary[1, 0, CHANNEL_G] = 30
    boundary[1, 1, CHANNEL_G] = 255
    assert compute_context(boundary, (CHANNEL_G, 1, 1)) == 24
    assert int(compute_context_plane(boundary, CHANNEL_G)[1, 1]) == 24


@pytest.mark.parametrize(
    ("height", "width", "image_kind"),
    [(4, 5, "random"), (3, 4, "saturated")],
    ids=["random", "edge-values"],
)
def test_batch_context_plane_matches_streaming_and_ignores_non_causal_values_passes(
    height: int, width: int, image_kind: str
) -> None:
    buffer = _build_buffer(height, width, image_kind=image_kind)
    before = buffer.copy()
    model = ContextModel()
    for channel in CHANNELS:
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

    sentinel = 250
    for channel in CHANNELS:
        cursor = (channel, 2, 3)
        causal = build_causal_buffer(
            height=4, width=5, cursor=cursor, seed=DEFAULT_SEED, sentinel=sentinel
        )
        expected = compute_context(causal, cursor)
        mutated = mutate_non_causal(causal, cursor)
        assert compute_context(mutated, cursor) == expected
        assert ContextModel().context_at(mutated, cursor) == expected
        assert int(compute_context_plane(mutated, channel)[2, 3]) == expected
    original_planes = {channel: compute_context_plane(buffer, channel) for channel in CHANNELS}
    for index, cursor in enumerate(iter_traversal(height, width)):
        mutated = mutate_non_causal(buffer, cursor)
        for earlier in list(iter_traversal(height, width))[: index + 1]:
            channel, row, col = earlier
            expected = int(original_planes[channel][row, col])
            assert compute_context(mutated, earlier) == expected
            assert ContextModel().context_at(mutated, earlier) == expected
            assert int(compute_context_plane(mutated, channel)[row, col]) == expected


def test_context_model_rejects_non_boolean_bias_flag_and_bias_functions_reject_invalid_inputs_fails() -> (
    None
):
    for value in (1, 0, "true", None):
        with pytest.raises(TypeError, match="bias_correction must be a boolean"):
            ContextModel(bias_correction=cast(bool, value))

    operations: list[tuple[Callable[[ContextModel, object], object], str]] = [
        (lambda model, context: model.bias_estimate(cast(int, context)), "context"),
        (lambda model, context: model.bias_sum(cast(int, context)), "context"),
        (lambda model, context: model.bias_count(cast(int, context)), "context"),
        (lambda model, context: model.apply_bias(0, cast(int, context)), "context"),
        (lambda model, context: model.remove_bias(0, cast(int, context)), "context"),
        (lambda model, context: model.update_bias(0, cast(int, context)), "context"),
    ]
    for operation, name in operations:
        for invalid_context in (-1, CONTEXT_COUNT):
            with pytest.raises(ValueError, match=r"Context ID must be in \[0, 26\]"):
                operation(ContextModel(bias_correction=True), invalid_context)
        for bad_context in (True, 1.5, "0", None):
            with pytest.raises(TypeError, match=f"{name} must be an integer"):
                operation(ContextModel(bias_correction=True), bad_context)

    residual_operations = [
        (lambda model, value: model.apply_bias(cast(int, value), 0), "raw_residual"),
        (lambda model, value: model.remove_bias(cast(int, value), 0), "adjusted_residual"),
        (lambda model, value: model.update_bias(cast(int, value), 0), "raw_residual"),
    ]
    for operation, name in residual_operations:
        for bad_value in (True, 1.5, "0", None):
            with pytest.raises(TypeError, match=f"{name} must be an integer"):
                operation(ContextModel(bias_correction=True), bad_value)


def test_bias_disabled_default_and_rounding_mean_inversion_passes() -> None:
    disabled = ContextModel()
    assert disabled.bias_correction_enabled is False
    assert disabled.bias_enabled is False
    for context in range(CONTEXT_COUNT):
        assert disabled.bias_sum(context) == 0
        assert disabled.bias_count(context) == 0
        assert disabled.bias_estimate(context) == 0
    assert disabled.apply_bias(-7, 5) == -7
    assert disabled.remove_bias(9, 5) == 9
    disabled.update_bias(123, 5)
    assert (disabled.bias_sum(5), disabled.bias_count(5), disabled.bias_estimate(5)) == (0, 0, 0)
    assert disabled.apply_bias(-7, 5) == -7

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

    raw_residuals = [int(value) for value in build_residual_stream(shape=(64,), seed=DEFAULT_SEED)]
    generated_contexts = tuple(
        (index * 5) % CONTEXT_COUNT for index in range(len(raw_residuals) - 4)
    )
    contexts = (0, 0, 1, 0, *generated_contexts)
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
    assert adjusted_stream != raw_residuals
    for context in range(CONTEXT_COUNT):
        assert decoder.bias_sum(context) == encoder.bias_sum(context)
        assert decoder.bias_count(context) == encoder.bias_count(context)
        assert decoder.bias_estimate(context) == encoder.bias_estimate(context)


def test_bias_rescale_threshold_tie_and_encoder_decoder_sync_passes() -> None:
    rescale = ContextModel(bias_correction=True)
    for _ in range(BIAS_RESCALE_THRESHOLD - 1):
        rescale.update_bias(1, 0)
    assert (rescale.bias_sum(0), rescale.bias_count(0), rescale.bias_estimate(0)) == (255, 255, 1)
    rescale.update_bias(1, 0)
    assert (rescale.bias_sum(0), rescale.bias_count(0), rescale.bias_estimate(0)) == (128, 128, 1)

    tie = ContextModel(bias_correction=True)
    for _ in range(BIAS_RESCALE_THRESHOLD - 1):
        tie.update_bias(0, 0)
        tie.update_bias(0, 1)
    tie.update_bias(1, 0)
    tie.update_bias(-1, 1)
    assert (tie.bias_sum(0), tie.bias_count(0)) == (1, 128)
    assert (tie.bias_sum(1), tie.bias_count(1)) == (-1, 128)
    assert tie.bias_estimate(0) == 0
    assert tie.bias_estimate(1) == 0

    stream = [
        int(value)
        for value in build_residual_stream(
            shape=(BIAS_RESCALE_THRESHOLD + 100,), seed=DEFAULT_SEED, low=-80, high=80
        )
    ]
    sync_encoder = ContextModel(bias_correction=True)
    sync_decoder = ContextModel(bias_correction=True)
    sync_adjusted: list[int] = []
    for raw in stream:
        sync_adjusted.append(sync_encoder.apply_bias(raw, 0))
        sync_encoder.update_bias(raw, 0)
    recovered = []
    for value in sync_adjusted:
        raw = sync_decoder.remove_bias(value, 0)
        recovered.append(raw)
        sync_decoder.update_bias(raw, 0)
    assert recovered == stream
    assert sync_encoder.bias_count(0) == BIAS_RESCALE_THRESHOLD // 2 + 100
    assert sync_decoder.bias_sum(0) == sync_encoder.bias_sum(0)
    assert sync_decoder.bias_count(0) == sync_encoder.bias_count(0)
    assert sync_decoder.bias_estimate(0) == sync_encoder.bias_estimate(0)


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
