"""Uncompressed PPM baseline encoder."""

from pathlib import Path


def encode_raw(_png: Path, ppm_path: Path, _tmp: Path) -> tuple[Path, float]:
    return ppm_path, 0.0
