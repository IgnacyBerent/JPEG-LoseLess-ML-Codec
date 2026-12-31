"""Adapter for our own compression pipeline.

The eventual pipeline composes a predictor, a residual/entropy coder, and
the container format.  The placeholder below only makes the benchmark
interface runnable while the actual codec is being implemented.
"""

from pathlib import Path

from jpg_compress.format import write_container


def encode_custom(_png: Path, ppm_path: Path, tmp: Path) -> tuple[Path, float]:
    """Placeholder encoder: stores the PPM bytes in our container."""
    out = tmp / "out.mjc"
    write_container(
        out,
        ppm_path.read_bytes(),
        width=0,
        height=0,
        channels=0,
        bit_depth=0,
        predictor="none",
        entropy="store",
    )
    return out, 0.0


def compress_file(
    input_path: Path,
    output_path: Path,
    *,
    predictor: str,
    entropy: str,
    model: str | None = None,
) -> None:
    """Compress an image with our own pipeline."""
    raise NotImplementedError(
        "Własny koder nie jest jeszcze zaimplementowany: "
        f"predictor={predictor}, entropy={entropy}, model={model}"
    )


def decompress_file(input_path: Path, output_path: Path) -> None:
    """Decompress an image produced by compress_file."""
    raise NotImplementedError("Własny dekoder nie jest jeszcze zaimplementowany.")
