"""JPEG quality-95 and lossless JPEG baseline encoders."""

from pathlib import Path

from jpg_compress.utils.process import run_cmd


def encode_jpg_q95(_png: Path, ppm_path: Path, tmp: Path) -> tuple[Path, float]:
    out = tmp / "out.jpg"
    dt = run_cmd(["cjpeg", "-quality", "95", "-optimize", "-outfile", str(out), str(ppm_path)])
    return out, dt


def encode_ljpeg(_png: Path, ppm_path: Path, tmp: Path) -> tuple[Path, float]:
    out = tmp / "out_ljpeg.jpg"
    dt = run_cmd(["cjpeg", "-lossless", "4", "-optimize", "-outfile", str(out), str(ppm_path)])
    return out, dt
