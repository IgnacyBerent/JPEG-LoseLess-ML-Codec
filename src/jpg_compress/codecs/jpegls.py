"""JPEG-LS baseline encoder."""

from pathlib import Path

from jpg_compress.utils.process import run_cmd


def encode_jpegls(_png: Path, ppm_path: Path, tmp: Path) -> tuple[Path, float]:
    out = tmp / "out.jls"
    dt = run_cmd(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(ppm_path),
            "-c:v",
            "jpegls",
            str(out),
        ]
    )
    return out, dt
