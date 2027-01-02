from pathlib import Path
from typing import cast

import numpy as np
import pytest

from jpg_compress.training.dataset import (
    KODAK_FILENAMES,
    KODAK_IMAGE_COUNT,
    DatasetImage,
    load_dataset_image,
    load_kodak_dataset,
)
from tests.factories import (
    DEFAULT_SEED,
    build_image,
    build_kodak_png_dataset,
    build_png_bytes,
    write_png,
)


def test_load_kodak_dataset_loads_sorted_24_pngs_as_lossless_canonical_buffers_passes(
    tmp_path: Path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    entries = build_kodak_png_dataset(
        dataset_dir,
        height=3,
        width=5,
        seed=DEFAULT_SEED,
        cycle_filters=True,
    )

    loaded = load_kodak_dataset(dataset_dir)

    assert KODAK_IMAGE_COUNT == 24
    assert tuple(f"{index:02d}.png" for index in range(1, 25)) == KODAK_FILENAMES
    assert tuple(image.filename for image in loaded) == KODAK_FILENAMES
    assert tuple(image.filename for image in loaded) == tuple(name for name, _ in entries)
    assert len(loaded) == 24
    for dataset_image, (filename, expected) in zip(loaded, entries, strict=True):
        assert isinstance(dataset_image, DatasetImage)
        assert dataset_image.filename == filename
        assert dataset_image.image.dtype == np.uint8
        assert dataset_image.image.shape == (3, 5, 3)
        np.testing.assert_array_equal(dataset_image.image, expected)


def test_load_dataset_image_preserves_exact_canonical_channel_order_passes(tmp_path: Path) -> None:
    canonical = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    path = write_png(tmp_path / "pixel.png", canonical, filter_type=0)

    loaded = load_dataset_image(path)

    assert loaded.filename == "pixel.png"
    assert loaded.image.dtype == np.uint8
    assert loaded.image.shape == (1, 2, 3)
    np.testing.assert_array_equal(loaded.image, canonical)
    assert tuple(int(value) for value in loaded.image[0, 0]) == (10, 20, 30)


@pytest.mark.parametrize(
    ("case", "fragment"),
    [
        ("signature", "Invalid PNG signature"),
        ("bit-depth", "must be 8-bit RGB"),
        ("color-type", "must be 8-bit RGB"),
        ("corrupt-crc", "CRC mismatch"),
        ("truncated", "Truncated PNG chunk"),
    ],
    ids=["signature", "bit-depth", "color-type", "corrupt-crc", "truncated"],
)
def test_load_dataset_image_rejects_malformed_png_files_fails(
    tmp_path: Path,
    case: str,
    fragment: str,
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    path = tmp_path / f"{case}.png"
    if case == "signature":
        data = build_png_bytes(image)
        path.write_bytes(b"BAD!" + data[4:])
    elif case == "bit-depth":
        write_png(path, image, bit_depth=16)
    elif case == "color-type":
        write_png(path, image, color_type=0)
    elif case == "corrupt-crc":
        write_png(path, image, corrupt_crc=True)
    else:
        data = build_png_bytes(image)
        path.write_bytes(data[:12])

    with pytest.raises(ValueError, match=fragment):
        load_dataset_image(path)


@pytest.mark.parametrize(
    ("case", "fragment"),
    [
        ("missing-dir", "does not exist or is not a directory"),
        ("wrong-count", "found 23 file\\(s\\); missing: \\['24.png'\\]"),
        ("unexpected-file", "unexpected: \\['25.png'\\]"),
        ("renamed-file", "missing: \\['01.png'\\]; unexpected: \\['00.png'\\]"),
    ],
    ids=["missing-dir", "wrong-count", "unexpected-file", "renamed-file"],
)
def test_load_kodak_dataset_rejects_invalid_directory_contents_fails(
    tmp_path: Path,
    case: str,
    fragment: str,
) -> None:
    dataset_dir = tmp_path / "dataset"
    if case != "missing-dir":
        build_kodak_png_dataset(dataset_dir, height=2, width=2, seed=DEFAULT_SEED)
        if case == "wrong-count":
            (dataset_dir / "24.png").unlink()
        elif case == "unexpected-file":
            write_png(
                dataset_dir / "25.png",
                build_image(height=2, width=2, seed=DEFAULT_SEED + 100),
            )
        else:
            (dataset_dir / "01.png").rename(dataset_dir / "00.png")

    with pytest.raises(ValueError, match=fragment):
        load_kodak_dataset(dataset_dir)


def test_dataset_loader_rejects_missing_file_and_wrong_argument_types_fails(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.png"
    with pytest.raises(ValueError, match="Failed to read dataset image"):
        load_dataset_image(missing_path)
    with pytest.raises(TypeError, match=r"path must be a pathlib\.Path"):
        load_dataset_image(cast(Path, str(missing_path)))
    with pytest.raises(TypeError, match=r"dataset_dir must be a pathlib\.Path"):
        load_kodak_dataset(cast(Path, str(tmp_path)))
