"""PNG baseline encoders: unmodified copy and optipng optimization."""

from pathlib import Path

from jpg_compress.utils.process import run_cmd


def encode_png_orig(png_path: Path, _ppm: Path, _tmp: Path) -> tuple[Path, float]:
    return png_path, 0.0


def encode_png_opt(png_path: Path, _ppm: Path, tmp: Path) -> tuple[Path, float]:
    out = tmp / "out_opt.png"
    dt = run_cmd(["optipng", "-o7", "-quiet", str(png_path), "-out", str(out)])
    return out, dt
