from collections.abc import Callable, Sequence
from dataclasses import FrozenInstanceError
from typing import cast

import numpy as np
import pytest

from jpg_compress.utils.pixels import (
    CHANNEL_B,
    CHANNEL_G,
    CHANNEL_ORDER,
    CHANNEL_R,
    DEFAULT_BIT_DEPTH,
    LEFT,
    NORTH,
    NORTH_EAST,
    NORTH_WEST,
    STANDARD_OFFSETS,
    TWO_LEFT,
    TWO_NORTH,
    CausalOffset,
    ImageSpec,
    boundary_fallback,
    canonical_to_rgb,
    extract_causal_neighborhood,
    extract_causal_neighborhood_trusted,
    extract_causal_plane,
    extract_causal_quad_trusted,
    extract_causal_sample,
    iter_channel_traversal,
    iter_traversal,
    rgb_to_canonical,
    validate_bit_depth,
    validate_canonical_buffer,
)
from tests.factories import DEFAULT_SEED, build_causal_buffer, build_image


def test_channel_order_is_g_r_b() -> None:
    assert CHANNEL_ORDER == ("G", "R", "B")
    assert (CHANNEL_G, CHANNEL_R, CHANNEL_B) == (0, 1, 2)
    assert DEFAULT_BIT_DEPTH == 8
    assert (LEFT, NORTH, NORTH_WEST, NORTH_EAST, TWO_NORTH, TWO_LEFT) == (
        (0, -1),
        (-1, 0),
        (-1, -1),
        (-1, 1),
        (-2, 0),
        (0, -2),
    )
    assert STANDARD_OFFSETS == (LEFT, NORTH, NORTH_WEST, NORTH_EAST, TWO_NORTH, TWO_LEFT)


def test_rgb_canonical_conversion_roundtrips_losslessly() -> None:
    canonical = build_image(height=3, width=4, seed=DEFAULT_SEED)

    rgb = canonical_to_rgb(canonical)

    assert rgb.dtype == np.uint8
    assert rgb.shape == (3, 4, 3)
    np.testing.assert_array_equal(rgb[..., 0], canonical[..., 1])
    np.testing.assert_array_equal(rgb[..., 1], canonical[..., 0])
    np.testing.assert_array_equal(rgb[..., 2], canonical[..., 2])
    roundtrip = rgb_to_canonical(rgb)
    assert roundtrip.flags.c_contiguous
    np.testing.assert_array_equal(roundtrip, canonical)


def test_conversion_outputs_are_independent_arrays() -> None:
    canonical = build_image(height=2, width=2, seed=DEFAULT_SEED)
    original = canonical.copy()

    rgb = canonical_to_rgb(canonical)
    assert not np.shares_memory(rgb, canonical)
    rgb[0, 0, 0] = np.uint8(int(rgb[0, 0, 0]) ^ 0xFF)
    np.testing.assert_array_equal(canonical, original)

    converted = rgb_to_canonical(rgb)
    rgb_before = rgb.copy()
    converted[0, 0, 0] = np.uint8(int(converted[0, 0, 0]) ^ 0xFF)
    np.testing.assert_array_equal(rgb, rgb_before)


def _invalid_array(case: str) -> object:
    valid = build_image(height=2, width=2, seed=DEFAULT_SEED)
    if case == "not-array":
        return [[[0, 0, 0]]]
    if case == "two-dimensional":
        return valid[..., 0]
    if case == "wrong-channel-count":
        return valid[..., :2]
    if case == "zero-height":
        return np.empty((0, 2, 3), dtype=np.uint8)
    if case == "zero-width":
        return np.empty((2, 0, 3), dtype=np.uint8)
    if case == "wrong-dtype":
        return valid.astype(np.int16)
    raise AssertionError(f"Unknown invalid-array case: {case}")


@pytest.mark.parametrize(
    ("case", "error_type", "message"),
    [
        ("not-array", TypeError, "must be a numpy\\.ndarray"),
        ("two-dimensional", ValueError, "must have shape \\(height, width, 3\\); got 2 dimensions"),
        ("wrong-channel-count", ValueError, "must have 3 channels"),
        ("zero-height", ValueError, "dimensions must be positive"),
        ("zero-width", ValueError, "dimensions must be positive"),
        ("wrong-dtype", ValueError, "must have dtype uint8"),
    ],
    ids=[
        "not-array",
        "two-dimensional",
        "wrong-channel-count",
        "zero-height",
        "zero-width",
        "wrong-dtype",
    ],
)
def test_buffer_validation_fails_for_invalid_arrays(
    case: str,
    error_type: type[Exception],
    message: str,
) -> None:
    invalid = _invalid_array(case)

    with pytest.raises(error_type, match=message):
        validate_canonical_buffer(cast(np.ndarray, invalid))


@pytest.mark.parametrize(
    "converter",
    [rgb_to_canonical, canonical_to_rgb],
    ids=["rgb-to-canonical", "canonical-to-rgb"],
)
@pytest.mark.parametrize(
    ("case", "error_type", "message"),
    [
        ("not-array", TypeError, "must be a numpy\\.ndarray"),
        ("two-dimensional", ValueError, "must have shape \\(height, width, 3\\); got 2 dimensions"),
        ("wrong-channel-count", ValueError, "must have 3 channels"),
        ("zero-height", ValueError, "dimensions must be positive"),
        ("zero-width", ValueError, "dimensions must be positive"),
        ("wrong-dtype", ValueError, "must have dtype uint8"),
    ],
    ids=[
        "not-array",
        "two-dimensional",
        "wrong-channel-count",
        "zero-height",
        "zero-width",
        "wrong-dtype",
    ],
)
def test_channel_conversion_fails_for_invalid_inputs(
    converter: Callable[..., np.ndarray],
    case: str,
    error_type: type[Exception],
    message: str,
) -> None:
    invalid = _invalid_array(case)

    with pytest.raises(error_type, match=message):
        converter(cast(np.ndarray, invalid))


@pytest.mark.parametrize(
    "operation",
    [
        lambda: validate_bit_depth(16),
        lambda: boundary_fallback(16),
        lambda: validate_canonical_buffer(build_image(1, 1), bit_depth=16),
        lambda: rgb_to_canonical(build_image(1, 1), bit_depth=16),
        lambda: canonical_to_rgb(build_image(1, 1), bit_depth=16),
    ],
    ids=[
        "validate-bit-depth",
        "boundary-fallback",
        "validate-buffer",
        "rgb-to-canonical",
        "canonical-to-rgb",
    ],
)
def test_unsupported_bit_depth_fails(operation: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match="Unsupported bit depth: 16"):
        operation()


def test_valid_bit_depth_helpers_return_expected_values() -> None:
    assert validate_bit_depth() == 8
    assert validate_bit_depth(8) == 8
    assert boundary_fallback() == 128
    assert boundary_fallback(8) == 128


def test_image_spec_derives_trusted_properties_and_allocates_buffer_passes() -> None:
    spec = ImageSpec.from_buffer(build_image(height=2, width=3, seed=DEFAULT_SEED))

    assert (spec.height, spec.width, spec.channels, spec.bit_depth) == (2, 3, 3, 8)
    assert (spec.max_sample, spec.fallback) == (255, 128)
    assert ImageSpec.from_dimensions(2, 3) == spec
    buffer = spec.allocate_buffer()
    assert buffer.shape == (2, 3, 3)
    assert buffer.dtype == np.uint8
    assert not buffer.any()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"width": 0, "height": 2},
            r"Image dimensions must be positive; got \(2, 0\)\.",
        ),
        (
            {"width": 2, "height": -1},
            r"Image dimensions must be positive; got \(-1, 2\)\.",
        ),
        (
            {"width": 2, "height": 2, "channels": 2},
            "Image must have 3 channels in G -> R -> B order; got 2\\.",
        ),
        (
            {"width": 2, "height": 2, "bit_depth": 16},
            "Unsupported bit depth: 16",
        ),
    ],
    ids=["zero-width", "negative-height", "wrong-channels", "unsupported-bit-depth"],
)
def test_image_spec_rejects_invalid_preconditions_fails(
    kwargs: dict[str, int],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ImageSpec(**kwargs)
    if "channels" not in kwargs:
        with pytest.raises(ValueError, match=message):
            ImageSpec.from_dimensions(
                kwargs["height"],
                kwargs["width"],
                bit_depth=kwargs.get("bit_depth", 8),
            )


def test_image_spec_from_buffer_uses_public_buffer_validation_fails() -> None:
    with pytest.raises(TypeError, match=r"must be a numpy\.ndarray"):
        ImageSpec.from_buffer(cast(np.ndarray, [[[0, 0, 0]]]))
    with pytest.raises(ValueError, match="dimensions must be positive"):
        ImageSpec.from_buffer(np.empty((0, 2, 3), dtype=np.uint8))


def test_image_spec_is_frozen_fails() -> None:
    spec = ImageSpec(width=1, height=1)
    field = "width"

    with pytest.raises(FrozenInstanceError):
        setattr(spec, field, 2)


def test_traversal_is_channel_major_g_r_b_raster_order() -> None:
    cursors = list(iter_traversal(2, 2))

    assert cursors == [
        (CHANNEL_G, 0, 0),
        (CHANNEL_G, 0, 1),
        (CHANNEL_G, 1, 0),
        (CHANNEL_G, 1, 1),
        (CHANNEL_R, 0, 0),
        (CHANNEL_R, 0, 1),
        (CHANNEL_R, 1, 0),
        (CHANNEL_R, 1, 1),
        (CHANNEL_B, 0, 0),
        (CHANNEL_B, 0, 1),
        (CHANNEL_B, 1, 0),
        (CHANNEL_B, 1, 1),
    ]
    assert list(iter_traversal(2, 2)) == cursors


@pytest.mark.parametrize(
    "channel",
    [CHANNEL_G, CHANNEL_R, CHANNEL_B],
    ids=["g", "r", "b"],
)
def test_channel_traversal_matches_row_major_raster_order(channel: int) -> None:
    expected = [(channel, row, col) for row in range(2) for col in range(3)]

    assert list(iter_channel_traversal(2, 3, channel)) == expected
    assert list(iter_channel_traversal(2, 3, channel)) == [
        cursor for cursor in iter_traversal(2, 3) if cursor[0] == channel
    ]


@pytest.mark.parametrize(
    ("height", "width"),
    [(0, 1), (1, 0), (-1, 2)],
    ids=["zero-height", "zero-width", "negative-height"],
)
def test_traversal_fails_for_invalid_dimensions(height: int, width: int) -> None:
    with pytest.raises(ValueError, match="Image dimensions must be positive"):
        list(iter_traversal(height, width))
    with pytest.raises(ValueError, match="Image dimensions must be positive"):
        list(iter_channel_traversal(height, width, CHANNEL_G))


@pytest.mark.parametrize(
    "channel",
    [-1, 3, 99],
    ids=["negative", "too-large", "far-too-large"],
)
def test_channel_traversal_fails_for_invalid_channel(channel: int) -> None:
    with pytest.raises(ValueError, match="Channel index must be in \\[0, 3\\)"):
        list(iter_channel_traversal(2, 2, channel))


@pytest.mark.parametrize(
    ("height", "width"),
    [(4, 5), (1, 1), (2, 2), (1, 5), (5, 1)],
    ids=["interior-and-boundary", "tiny-1x1", "tiny-2x2", "single-row", "single-column"],
)
def test_trusted_causal_extraction_helpers_match_public_helpers_passes(
    height: int,
    width: int,
) -> None:
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)
    fallback = boundary_fallback()

    for cursor in iter_traversal(height, width):
        channel, row, col = cursor
        assert extract_causal_quad_trusted(
            buffer,
            channel,
            row,
            col,
            fallback=fallback,
        ) == extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS[:4])
        assert extract_causal_neighborhood_trusted(
            buffer,
            channel,
            row,
            col,
            STANDARD_OFFSETS,
            fallback=fallback,
        ) == extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS)


@pytest.mark.parametrize(
    "extract",
    [
        lambda buffer: extract_causal_sample(buffer, (CHANNEL_G, 0, 0), LEFT),
        lambda buffer: extract_causal_neighborhood(buffer, (CHANNEL_G, 0, 0)),
        lambda buffer: extract_causal_plane(buffer, CHANNEL_G),
    ],
    ids=["sample", "neighborhood", "plane"],
)
def test_public_causal_helpers_reject_malformed_buffer_fails(
    extract: Callable[[np.ndarray], object],
) -> None:
    malformed = [[[0, 0, 0]]]
    with pytest.raises(TypeError, match=r"must be a numpy\.ndarray"):
        extract(cast(np.ndarray, malformed))


@pytest.mark.parametrize(
    "extract",
    [
        lambda buffer, cursor: extract_causal_sample(buffer, cursor, LEFT),
        lambda buffer, cursor: extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS),
    ],
    ids=["sample", "neighborhood"],
)
def test_public_causal_helpers_reject_invalid_cursor_fails(
    extract: Callable[[np.ndarray, tuple[int, int, int]], object],
) -> None:
    buffer = build_image(height=2, width=2, seed=DEFAULT_SEED)

    with pytest.raises(ValueError, match=r"outside a 2x2 image"):
        extract(buffer, (CHANNEL_G, 2, 0))


def test_causal_neighborhood_reads_standard_offsets_without_sentinel() -> None:
    sentinel = 255
    cursor = (CHANNEL_R, 2, 3)
    buffer = build_causal_buffer(height=4, width=5, cursor=cursor, sentinel=sentinel)

    samples = extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS)

    expected = tuple(int(buffer[2 + dr, 3 + dc, CHANNEL_R]) for dr, dc in STANDARD_OFFSETS)
    assert samples == expected
    assert sentinel not in samples
    assert samples == tuple(
        extract_causal_sample(buffer, cursor, offset) for offset in STANDARD_OFFSETS
    )


def test_causal_neighborhood_reads_arbitrary_strictly_causal_offsets() -> None:
    sentinel = 255
    cursor = (CHANNEL_G, 3, 4)
    buffer = build_causal_buffer(height=5, width=6, cursor=cursor, sentinel=sentinel)
    offsets: tuple[tuple[int, int], ...] = (
        (0, -1),
        (-1, 0),
        (-1, 1),
        (-2, -3),
        (-3, 1),
        (0, -4),
    )

    samples = extract_causal_neighborhood(buffer, cursor, offsets)

    expected = tuple(int(buffer[3 + dr, 4 + dc, CHANNEL_G]) for dr, dc in offsets)
    assert samples == expected
    assert sentinel not in samples
    assert samples == tuple(extract_causal_sample(buffer, cursor, offset) for offset in offsets)


def test_previous_channel_reads_are_available_at_any_in_bounds_coordinate() -> None:
    sentinel = 255
    cursor = (CHANNEL_B, 1, 2)
    buffer = build_causal_buffer(height=3, width=4, cursor=cursor, sentinel=sentinel)

    cases: tuple[tuple[CausalOffset, tuple[int, int], int], ...] = (
        ((-1, 0, 0), (1, 2), CHANNEL_R),
        ((-1, 0, 1), (1, 3), CHANNEL_R),
        ((-1, 1, 0), (2, 2), CHANNEL_R),
        ((-2, -1, -1), (0, 1), CHANNEL_G),
    )

    for offset, (row, col), source_channel in cases:
        value = extract_causal_sample(buffer, cursor, offset)
        assert value == int(buffer[row, col, source_channel])
        assert value != sentinel


@pytest.mark.parametrize(
    "offset",
    [
        (-1, -2, 0),
        (-1, 0, -3),
        (-1, 3, 0),
        (-1, 0, 2),
    ],
    ids=[
        "above-image",
        "left-of-image",
        "below-image",
        "right-of-image",
    ],
)
def test_out_of_bounds_previous_channel_reads_use_fixed_fallback(
    offset: CausalOffset,
) -> None:
    cursor = (CHANNEL_B, 1, 2)
    buffer = build_causal_buffer(height=3, width=4, cursor=cursor, sentinel=255)

    assert extract_causal_sample(buffer, cursor, offset) == 128


@pytest.mark.parametrize(
    "offset",
    [
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, -1),
        (2, 0),
    ],
    ids=[
        "current-pixel",
        "next-column",
        "two-columns-ahead",
        "next-row",
        "next-row-left",
        "two-rows-ahead",
    ],
)
def test_current_or_future_spatial_offset_fails(offset: CausalOffset) -> None:
    cursor = (CHANNEL_G, 1, 2)
    buffer = build_causal_buffer(height=3, width=4, cursor=cursor, sentinel=255)

    with pytest.raises(ValueError, match="not strictly causal"):
        extract_causal_sample(buffer, cursor, offset)
    with pytest.raises(ValueError, match="not strictly causal"):
        extract_causal_neighborhood(buffer, cursor, [LEFT, offset])


@pytest.mark.parametrize(
    "offset",
    [
        (1, 0, 0),
        (1, -1, -1),
        (1, 0, -1),
        (2, -1, 0),
    ],
    ids=[
        "next-channel-current",
        "next-channel-north-west",
        "next-channel-left",
        "two-channels-ahead",
    ],
)
def test_later_channel_offset_fails(offset: CausalOffset) -> None:
    cursor = (CHANNEL_G, 1, 1)
    buffer = build_causal_buffer(height=3, width=3, cursor=cursor, sentinel=255)

    with pytest.raises(ValueError, match="reads a later channel"):
        extract_causal_sample(buffer, cursor, offset)
    with pytest.raises(ValueError, match="reads a later channel"):
        extract_causal_neighborhood(buffer, cursor, [offset])


def test_previous_channel_before_first_channel_fails() -> None:
    cursor = (CHANNEL_G, 1, 1)
    buffer = build_causal_buffer(height=3, width=3, cursor=cursor, sentinel=255)

    with pytest.raises(ValueError, match="reads before the first channel"):
        extract_causal_sample(buffer, cursor, (-1, 0, 0))
    with pytest.raises(ValueError, match="reads before the first channel"):
        extract_causal_plane(buffer, CHANNEL_G, [(-1, 0, 0)])


@pytest.mark.parametrize(
    "offset",
    [(0,), (0, 0, 0, 0), (-1, -1, 0, 0)],
    ids=["too-short", "too-long", "four-components"],
)
def test_malformed_offset_fails(offset: tuple[int, ...]) -> None:
    cursor = (CHANNEL_G, 1, 1)
    buffer = build_causal_buffer(height=3, width=3, cursor=cursor, sentinel=255)

    with pytest.raises(ValueError, match="Offset must be"):
        extract_causal_sample(buffer, cursor, cast(CausalOffset, offset))


@pytest.mark.parametrize(
    ("cursor", "message"),
    [
        ((CHANNEL_G, 0), "Cursor must be"),
        ((CHANNEL_G, -1, 0), "outside a 3x3 image"),
        ((CHANNEL_G, 0, 3), "outside a 3x3 image"),
        ((3, 1, 1), "Channel index must be in"),
    ],
    ids=["too-short", "negative-row", "column-out-of-range", "channel-out-of-range"],
)
def test_invalid_cursor_fails(cursor: tuple[int, ...], message: str) -> None:
    buffer = build_causal_buffer(height=3, width=3, cursor=(CHANNEL_G, 1, 1), sentinel=255)

    with pytest.raises(ValueError, match=message):
        extract_causal_sample(buffer, cast(tuple[int, int, int], cursor), LEFT)


@pytest.mark.parametrize(
    "channel",
    [-1, 3],
    ids=["negative", "too-large"],
)
def test_plane_extraction_fails_for_invalid_channel(channel: int) -> None:
    buffer = build_image(height=2, width=2, seed=DEFAULT_SEED)

    with pytest.raises(ValueError, match="Channel index must be in \\[0, 3\\)"):
        extract_causal_plane(buffer, channel, STANDARD_OFFSETS)


def test_tiny_1x1_uses_fallback_for_missing_neighbors_and_reads_previous_channels() -> None:
    sentinel = 255
    cursor = (CHANNEL_B, 0, 0)
    buffer = build_causal_buffer(height=1, width=1, cursor=cursor, sentinel=sentinel)

    assert extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS) == (128,) * len(
        STANDARD_OFFSETS
    )
    assert extract_causal_sample(buffer, cursor, (-1, 0, 0)) == int(buffer[0, 0, CHANNEL_R])
    assert extract_causal_sample(buffer, cursor, (-2, 0, 0)) == int(buffer[0, 0, CHANNEL_G])
    assert extract_causal_sample(buffer, cursor, (-1, 0, 0)) != sentinel


def test_2x2_boundary_offsets_use_fallback_without_clamping() -> None:
    cursor = (CHANNEL_G, 1, 1)
    buffer = build_causal_buffer(height=2, width=2, cursor=cursor, sentinel=255)

    expected = (
        int(buffer[1, 0, CHANNEL_G]),
        int(buffer[0, 1, CHANNEL_G]),
        int(buffer[0, 0, CHANNEL_G]),
        128,
        128,
        128,
    )

    assert extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS) == expected


def test_boundary_fallback_never_clamps_to_current_or_future_pixels() -> None:
    sentinel = 255
    cursor = (CHANNEL_G, 0, 0)
    buffer = build_causal_buffer(height=2, width=2, cursor=cursor, sentinel=sentinel)

    assert int(buffer[0, 0, CHANNEL_G]) == sentinel
    assert extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS) == (128,) * len(
        STANDARD_OFFSETS
    )


def test_single_row_and_column_boundaries_use_fallback() -> None:
    row_cursor = (CHANNEL_G, 0, 2)
    row_buffer = build_causal_buffer(height=1, width=3, cursor=row_cursor, sentinel=255)
    assert extract_causal_sample(row_buffer, row_cursor, NORTH) == 128
    assert extract_causal_sample(row_buffer, row_cursor, LEFT) == int(row_buffer[0, 1, CHANNEL_G])

    column_cursor = (CHANNEL_G, 2, 0)
    column_buffer = build_causal_buffer(height=3, width=1, cursor=column_cursor, sentinel=255)
    assert extract_causal_sample(column_buffer, column_cursor, LEFT) == 128
    assert extract_causal_sample(column_buffer, column_cursor, NORTH) == int(
        column_buffer[1, 0, CHANNEL_G]
    )


@pytest.mark.parametrize(
    ("height", "width", "channel", "offsets"),
    [
        (5, 7, CHANNEL_G, STANDARD_OFFSETS),
        (5, 7, CHANNEL_R, (*STANDARD_OFFSETS, (-1, 0, 0), (-1, 1, 2))),
        (5, 7, CHANNEL_B, (*STANDARD_OFFSETS, (-1, -1, -1), (-2, 1, 0))),
        (1, 1, CHANNEL_G, STANDARD_OFFSETS),
        (1, 1, CHANNEL_B, (*STANDARD_OFFSETS, (-1, 0, 0))),
        (2, 2, CHANNEL_R, (*STANDARD_OFFSETS, (-1, 0, 0))),
        (1, 5, CHANNEL_B, STANDARD_OFFSETS),
        (5, 1, CHANNEL_B, STANDARD_OFFSETS),
    ],
    ids=[
        "random-g",
        "random-r",
        "random-b",
        "tiny-1x1-g",
        "tiny-1x1-b",
        "tiny-2x2-r",
        "single-row",
        "single-column",
    ],
)
def test_batch_and_stream_extraction_are_identical(
    height: int,
    width: int,
    channel: int,
    offsets: Sequence[CausalOffset],
) -> None:
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)

    plane = extract_causal_plane(buffer, channel, offsets)

    assert plane.dtype == np.int64
    assert plane.shape == (height, width, len(offsets))
    for cursor in iter_channel_traversal(height, width, channel):
        _, row, col = cursor
        stream = extract_causal_neighborhood(buffer, cursor, offsets)
        assert tuple(int(value) for value in plane[row, col]) == stream


def test_extraction_helpers_are_deterministic_and_do_not_mutate_inputs() -> None:
    buffer = build_image(height=4, width=5, seed=DEFAULT_SEED)
    before = buffer.copy()
    offsets: tuple[CausalOffset, ...] = (*STANDARD_OFFSETS, (-1, 0, 0))
    cursor = (CHANNEL_R, 2, 3)

    first_sample = extract_causal_sample(buffer, cursor, LEFT)
    first_neighborhood = extract_causal_neighborhood(buffer, cursor, offsets)
    first_plane = extract_causal_plane(buffer, CHANNEL_R, offsets)
    second_sample = extract_causal_sample(buffer, cursor, LEFT)
    second_neighborhood = extract_causal_neighborhood(buffer, cursor, offsets)
    second_plane = extract_causal_plane(buffer, CHANNEL_R, offsets)

    assert second_sample == first_sample
    assert second_neighborhood == first_neighborhood
    np.testing.assert_array_equal(second_plane, first_plane)
    np.testing.assert_array_equal(buffer, before)
    assert list(iter_traversal(2, 2)) == list(iter_traversal(2, 2))
