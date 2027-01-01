from collections.abc import Sequence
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


def test_channel_order_constants_and_rgb_canonical_roundtrip_passes() -> None:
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

    canonical = build_image(height=3, width=4, seed=DEFAULT_SEED)
    original = canonical.copy()
    rgb = canonical_to_rgb(canonical)
    assert rgb.dtype == np.uint8
    assert rgb.shape == (3, 4, 3)
    np.testing.assert_array_equal(rgb[..., 0], canonical[..., 1])
    np.testing.assert_array_equal(rgb[..., 1], canonical[..., 0])
    np.testing.assert_array_equal(rgb[..., 2], canonical[..., 2])
    assert not np.shares_memory(rgb, canonical)
    roundtrip = rgb_to_canonical(rgb)
    assert roundtrip.flags.c_contiguous
    np.testing.assert_array_equal(roundtrip, canonical)
    rgb[0, 0, 0] = np.uint8(int(rgb[0, 0, 0]) ^ 0xFF)
    np.testing.assert_array_equal(canonical, original)
    rgb_before = rgb.copy()
    roundtrip[0, 0, 0] = np.uint8(int(roundtrip[0, 0, 0]) ^ 0xFF)
    np.testing.assert_array_equal(rgb, rgb_before)


@pytest.mark.parametrize(
    ("case", "error_type", "message"),
    [
        ("not-array", TypeError, r"must be a numpy\.ndarray"),
        ("two-dimensional", ValueError, r"must have shape \(height, width, 3\); got 2 dimensions"),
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
def test_buffer_validation_and_conversion_reject_invalid_inputs_fails(
    case: str, error_type: type[Exception], message: str
) -> None:
    valid = build_image(height=2, width=2, seed=DEFAULT_SEED)
    invalid: object
    if case == "not-array":
        invalid = [[[0, 0, 0]]]
    elif case == "two-dimensional":
        invalid = valid[..., 0]
    elif case == "wrong-channel-count":
        invalid = valid[..., :2]
    elif case == "zero-height":
        invalid = np.empty((0, 2, 3), dtype=np.uint8)
    elif case == "zero-width":
        invalid = np.empty((2, 0, 3), dtype=np.uint8)
    else:
        invalid = valid.astype(np.int16)

    for operation in (
        validate_canonical_buffer,
        rgb_to_canonical,
        canonical_to_rgb,
    ):
        with pytest.raises(error_type, match=message):
            operation(cast(np.ndarray, invalid))


def test_unsupported_bit_depth_fails() -> None:
    buffer = build_image(1, 1)
    operations = [
        lambda: validate_bit_depth(16),
        lambda: boundary_fallback(16),
        lambda: validate_canonical_buffer(buffer, bit_depth=16),
        lambda: rgb_to_canonical(buffer, bit_depth=16),
        lambda: canonical_to_rgb(buffer, bit_depth=16),
        lambda: ImageSpec.from_dimensions(1, 1, bit_depth=16),
        lambda: ImageSpec.from_buffer(buffer, bit_depth=16),
    ]
    for operation in operations:
        with pytest.raises(ValueError, match="Unsupported bit depth: 16"):
            operation()


def test_valid_bit_depth_and_image_spec_allocation_passes() -> None:
    assert validate_bit_depth() == 8
    assert validate_bit_depth(8) == 8
    assert boundary_fallback() == 128
    assert boundary_fallback(8) == 128
    spec = ImageSpec.from_buffer(build_image(height=2, width=3, seed=DEFAULT_SEED))
    assert (spec.height, spec.width, spec.channels, spec.bit_depth) == (2, 3, 3, 8)
    assert (spec.max_sample, spec.fallback) == (255, 128)
    assert ImageSpec.from_dimensions(2, 3) == spec
    buffer = spec.allocate_buffer()
    assert buffer.shape == (2, 3, 3)
    assert buffer.dtype == np.uint8
    assert not buffer.any()


def test_image_spec_rejects_invalid_preconditions_and_buffers_fails() -> None:
    cases = [
        ({"width": 0, "height": 2}, r"Image dimensions must be positive; got \(2, 0\)\."),
        ({"width": 2, "height": -1}, r"Image dimensions must be positive; got \(-1, 2\)\."),
        ({"width": 2, "height": 2, "bit_depth": 16}, "Unsupported bit depth: 16"),
    ]
    for kwargs, message in cases:
        with pytest.raises(ValueError, match=message):
            ImageSpec.from_dimensions(
                kwargs["height"], kwargs["width"], bit_depth=kwargs.get("bit_depth", 8)
            )
    with pytest.raises(TypeError, match=r"must be a numpy\.ndarray"):
        ImageSpec.from_buffer(cast(np.ndarray, [[[0, 0, 0]]]))
    with pytest.raises(ValueError, match="dimensions must be positive"):
        ImageSpec.from_buffer(np.empty((0, 2, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="must have 3 channels"):
        ImageSpec.from_buffer(np.zeros((1, 1, 2), dtype=np.uint8))

    trusted = ImageSpec(width=0, height=-1, channels=2, bit_depth=16)
    assert (trusted.width, trusted.height, trusted.channels, trusted.bit_depth) == (0, -1, 2, 16)
    assert (trusted.max_sample, trusted.fallback) == (65535, 32768)
    spec = ImageSpec(width=1, height=1)
    field = "width"
    assert not hasattr(spec, "__dict__")
    with pytest.raises(FrozenInstanceError):
        setattr(spec, field, 2)


def test_traversal_order_matches_channel_major_raster_contract_passes() -> None:
    cursors = list(iter_traversal(2, 2))
    expected = [
        (channel, row, col)
        for channel in (CHANNEL_G, CHANNEL_R, CHANNEL_B)
        for row in range(2)
        for col in range(2)
    ]
    assert cursors == expected
    assert list(iter_traversal(2, 2)) == cursors
    for channel in (CHANNEL_G, CHANNEL_R, CHANNEL_B):
        channel_cursors = [(channel, row, col) for row in range(2) for col in range(3)]
        assert list(iter_channel_traversal(2, 3, channel)) == channel_cursors
        assert list(iter_channel_traversal(2, 3, channel)) == [
            cursor for cursor in iter_traversal(2, 3) if cursor[0] == channel
        ]


def test_traversal_rejects_invalid_dimensions_and_channels_fails() -> None:
    for height, width in ((0, 1), (1, 0), (-1, 2)):
        with pytest.raises(ValueError, match="Image dimensions must be positive"):
            list(iter_traversal(height, width))
        with pytest.raises(ValueError, match="Image dimensions must be positive"):
            list(iter_channel_traversal(height, width, CHANNEL_G))
    for channel in (-1, 3, 99):
        with pytest.raises(ValueError, match=r"Channel index must be in \[0, 3\)"):
            list(iter_channel_traversal(2, 2, channel))


@pytest.mark.parametrize(
    ("height", "width"),
    [(4, 5), (1, 1), (1, 5), (2, 2), (5, 1)],
    ids=["interior-and-boundary", "tiny-1x1", "single-row", "tiny-2x2", "single-column"],
)
def test_trusted_causal_helpers_match_public_helpers_passes(height: int, width: int) -> None:
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)
    fallback = boundary_fallback()
    for cursor in iter_traversal(height, width):
        channel, row, col = cursor
        assert extract_causal_quad_trusted(
            buffer, channel, row, col, fallback=fallback
        ) == extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS[:4])
        assert extract_causal_neighborhood_trusted(
            buffer, channel, row, col, STANDARD_OFFSETS, fallback=fallback
        ) == extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS)


def test_causal_helpers_reject_malformed_buffers_cursors_and_channels_fails() -> None:
    malformed = cast(np.ndarray, [[[0, 0, 0]]])
    for extract in (
        lambda: extract_causal_sample(malformed, (CHANNEL_G, 0, 0), LEFT),
        lambda: extract_causal_neighborhood(malformed, (CHANNEL_G, 0, 0)),
        lambda: extract_causal_plane(malformed, CHANNEL_G),
    ):
        with pytest.raises(TypeError, match=r"must be a numpy\.ndarray"):
            extract()

    buffer = build_image(height=2, width=2, seed=DEFAULT_SEED)
    for extract in (
        lambda: extract_causal_sample(buffer, (CHANNEL_G, 2, 0), LEFT),
        lambda: extract_causal_neighborhood(buffer, (CHANNEL_G, 2, 0), STANDARD_OFFSETS),
    ):
        with pytest.raises(ValueError, match=r"outside a 2x2 image"):
            extract()
    for channel in (-1, 3):
        with pytest.raises(ValueError, match=r"Channel index must be in \[0, 3\)"):
            extract_causal_plane(buffer, channel, STANDARD_OFFSETS)


def test_causal_extraction_reads_only_causal_samples_with_shared_fallback_passes() -> None:
    sentinel = 255
    cursor = (CHANNEL_R, 2, 3)
    buffer = build_causal_buffer(height=4, width=5, cursor=cursor, sentinel=sentinel)
    samples = extract_causal_neighborhood(buffer, cursor, STANDARD_OFFSETS)
    assert samples == tuple(int(buffer[2 + dr, 3 + dc, CHANNEL_R]) for dr, dc in STANDARD_OFFSETS)
    assert sentinel not in samples
    assert samples == tuple(
        extract_causal_sample(buffer, cursor, offset) for offset in STANDARD_OFFSETS
    )

    arbitrary_cursor = (CHANNEL_G, 3, 4)
    arbitrary_buffer = build_causal_buffer(
        height=5, width=6, cursor=arbitrary_cursor, sentinel=sentinel
    )
    offsets: tuple[tuple[int, int], ...] = ((0, -1), (-1, 0), (-1, 1), (-2, -3), (-3, 1), (0, -4))
    arbitrary = extract_causal_neighborhood(arbitrary_buffer, arbitrary_cursor, offsets)
    assert arbitrary == tuple(
        int(arbitrary_buffer[3 + dr, 4 + dc, CHANNEL_G]) for dr, dc in offsets
    )
    assert sentinel not in arbitrary

    previous_cursor = (CHANNEL_B, 1, 2)
    previous_buffer = build_causal_buffer(
        height=3, width=4, cursor=previous_cursor, sentinel=sentinel
    )
    for offset, (row, col), source_channel in (
        ((-1, 0, 0), (1, 2), CHANNEL_R),
        ((-1, 0, 1), (1, 3), CHANNEL_R),
        ((-1, 1, 0), (2, 2), CHANNEL_R),
        ((-2, -1, -1), (0, 1), CHANNEL_G),
    ):
        value = extract_causal_sample(previous_buffer, previous_cursor, offset)
        assert value == int(previous_buffer[row, col, source_channel])
        assert value != sentinel
    for offset in ((-1, -2, 0), (-1, 0, -3), (-1, 3, 0), (-1, 0, 2)):
        assert extract_causal_sample(previous_buffer, previous_cursor, offset) == 128

    tiny_cursor = (CHANNEL_B, 0, 0)
    tiny = build_causal_buffer(height=1, width=1, cursor=tiny_cursor, sentinel=sentinel)
    assert extract_causal_neighborhood(tiny, tiny_cursor, STANDARD_OFFSETS) == (128,) * 6
    assert extract_causal_sample(tiny, tiny_cursor, (-1, 0, 0)) == int(tiny[0, 0, CHANNEL_R])
    assert extract_causal_sample(tiny, tiny_cursor, (-2, 0, 0)) == int(tiny[0, 0, CHANNEL_G])

    boundary_cursor = (CHANNEL_G, 1, 1)
    boundary = build_causal_buffer(height=2, width=2, cursor=boundary_cursor, sentinel=sentinel)
    assert extract_causal_neighborhood(boundary, boundary_cursor, STANDARD_OFFSETS) == (
        int(boundary[1, 0, CHANNEL_G]),
        int(boundary[0, 1, CHANNEL_G]),
        int(boundary[0, 0, CHANNEL_G]),
        128,
        128,
        128,
    )
    assert (
        extract_causal_neighborhood(
            build_causal_buffer(height=2, width=2, cursor=(CHANNEL_G, 0, 0), sentinel=sentinel),
            (CHANNEL_G, 0, 0),
            STANDARD_OFFSETS,
        )
        == (128,) * 6
    )


def test_causal_extraction_rejects_non_causal_later_and_malformed_offsets_fails() -> None:
    cursor = (CHANNEL_G, 1, 2)
    buffer = build_causal_buffer(height=3, width=4, cursor=cursor, sentinel=255)
    for offset in ((0, 0), (0, 1), (1, 0), (1, -1)):
        with pytest.raises(ValueError, match="not strictly causal"):
            extract_causal_sample(buffer, cursor, offset)
        with pytest.raises(ValueError, match="not strictly causal"):
            extract_causal_neighborhood(buffer, cursor, [LEFT, offset])
    for channel_offset in ((1, 0, 0), (1, -1, -1), (2, -1, 0)):
        with pytest.raises(ValueError, match="reads a later channel"):
            extract_causal_sample(buffer, cursor, channel_offset)
        with pytest.raises(ValueError, match="reads a later channel"):
            extract_causal_neighborhood(buffer, cursor, [channel_offset])
    with pytest.raises(ValueError, match="reads before the first channel"):
        extract_causal_sample(buffer, cursor, (-1, 0, 0))
    with pytest.raises(ValueError, match="reads before the first channel"):
        extract_causal_plane(buffer, CHANNEL_G, [(-1, 0, 0)])
    for bad_offset in ((0,), (0, 0, 0, 0), (-1, -1, 0, 0)):
        with pytest.raises(ValueError, match="Offset must be"):
            extract_causal_sample(buffer, cursor, cast(CausalOffset, bad_offset))
    for invalid_cursor, message in (
        ((CHANNEL_G, 0), "Cursor must be"),
        ((CHANNEL_G, -1, 0), r"outside a 3x4 image"),
        ((CHANNEL_G, 0, 4), r"outside a 3x4 image"),
        ((3, 1, 1), "Channel index must be in"),
    ):
        with pytest.raises(ValueError, match=message):
            extract_causal_sample(buffer, cast(tuple[int, int, int], invalid_cursor), LEFT)


@pytest.mark.parametrize(
    ("height", "width", "channel", "offsets"),
    [
        (4, 5, CHANNEL_G, STANDARD_OFFSETS),
        (4, 5, CHANNEL_R, (*STANDARD_OFFSETS, (-1, 0, 0), (-1, 1, 2))),
        (2, 2, CHANNEL_R, (*STANDARD_OFFSETS, (-1, 0, 0))),
        (1, 1, CHANNEL_B, (*STANDARD_OFFSETS, (-1, 0, 0))),
        (1, 5, CHANNEL_B, STANDARD_OFFSETS),
        (5, 1, CHANNEL_B, STANDARD_OFFSETS),
    ],
    ids=[
        "interior-g",
        "interior-r-previous-channel",
        "tiny-2x2-r",
        "tiny-1x1-b",
        "single-row",
        "single-column",
    ],
)
def test_batch_and_stream_extraction_are_identical_for_boundary_shapes_passes(
    height: int, width: int, channel: int, offsets: Sequence[CausalOffset]
) -> None:
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)
    plane = extract_causal_plane(buffer, channel, offsets)
    assert plane.dtype == np.int64
    assert plane.shape == (height, width, len(offsets))
    for cursor in iter_channel_traversal(height, width, channel):
        _, row, col = cursor
        stream = extract_causal_neighborhood(buffer, cursor, offsets)
        assert tuple(int(value) for value in plane[row, col]) == stream


def test_extraction_helpers_are_deterministic_and_do_not_mutate_inputs_passes() -> None:
    buffer = build_image(height=4, width=5, seed=DEFAULT_SEED)
    before = buffer.copy()
    offsets: tuple[CausalOffset, ...] = (*STANDARD_OFFSETS, (-1, 0, 0))
    cursor = (CHANNEL_R, 2, 3)
    first = (
        extract_causal_sample(buffer, cursor, LEFT),
        extract_causal_neighborhood(buffer, cursor, offsets),
        extract_causal_plane(buffer, CHANNEL_R, offsets),
    )
    second = (
        extract_causal_sample(buffer, cursor, LEFT),
        extract_causal_neighborhood(buffer, cursor, offsets),
        extract_causal_plane(buffer, CHANNEL_R, offsets),
    )
    assert second[0] == first[0]
    assert second[1] == first[1]
    np.testing.assert_array_equal(second[2], first[2])
    np.testing.assert_array_equal(buffer, before)
    assert list(iter_traversal(2, 2)) == list(iter_traversal(2, 2))
