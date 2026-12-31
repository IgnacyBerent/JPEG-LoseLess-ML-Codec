"""Image loading and conversion helpers."""

import struct
from pathlib import Path

from jpg_compress.utils.process import run_cmd


def get_png_dimensions(png_path: Path) -> tuple[int, int]:
    """Read (width, height) from the IHDR chunk of a PNG file."""
    with png_path.open("rb") as f:
        header = f.read(24)
        if header[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"{png_path.name} nie jest poprawnym plikiem PNG.")
        return struct.unpack(">II", header[16:24])


def png_to_ppm(png_path: Path, ppm_path: Path) -> None:
    """Convert a PNG image to binary PPM using ffmpeg."""
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(png_path),
            str(ppm_path),
        ]
    )
