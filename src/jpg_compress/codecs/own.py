"""File-level adapters for our lossless compression pipeline.

Implements the file workflow around the composition root, injected codec loop,
v2 container and lossless image I/O under C-ADR-0001, C-ADR-0002, C-ADR-0003,
C-ADR-0004, C-ADR-0006, E-ADR-0001, E-ADR-0004, P-ADR-0001 and P-ADR-0005.
Compression reads a PPM/PNG image, delegates component/container wiring to the
single composition root, and writes the full v2 ``.mjc`` file. Decompression
validates the container, derives components from its header and writes the
lossless PPM/PNG output. No size accounting excludes container overhead.
"""

import time
from pathlib import Path

from jpg_compress.entropy.golomb_rice import GOLOMB_RICE_BACKEND_ID
from jpg_compress.predictors.registry import LOCO_I_ID


def encode_custom(_png: Path, ppm_path: Path, tmp: Path) -> tuple[Path, float]:
    """Encode a PPM image with the stage-1 custom codec and return the file and time."""
    out = tmp / "out.mjc"
    start = time.perf_counter()
    compress_file(
        ppm_path,
        out,
        predictor=LOCO_I_ID,
        entropy=GOLOMB_RICE_BACKEND_ID,
    )
    return out, time.perf_counter() - start


def compress_file(
    input_path: Path,
    output_path: Path,
    *,
    predictor: str,
    entropy: str,
    model: str | None = None,
    models_root: Path | None = None,
) -> None:
    """Compress a PPM/PNG image into a v2 ``.mjc`` container file.

    Args:
        input_path: Source ``.ppm`` or ``.png`` image path.
        output_path: Destination ``.mjc`` container path.
        predictor: Stable predictor wire ID.
        entropy: Stable entropy-backend wire ID.
        model: Optional explicit model reference/path.
        models_root: Optional model root directory for artifact lookup.

    Raises:
        TypeError: If ``models_root`` is not a ``Path`` or ``model`` is not a
            string.
        ValueError: If the image, component IDs, model reference or container
            validation fails.
        RuntimeError: If an external PNG conversion command fails.
    """
    # Imported lazily because the cli package entrypoint imports this adapter.
    from jpg_compress.cli.composition import encode_image  # noqa: PLC0415
    from jpg_compress.utils.images import read_image  # noqa: PLC0415

    image = read_image(input_path)
    encode_image(
        image,
        output_path,
        predictor_id=predictor,
        entropy_id=entropy,
        model=model,
        models_root=models_root,
    )


def decompress_file(
    input_path: Path,
    output_path: Path,
    *,
    models_root: Path | None = None,
) -> None:
    """Decompress a v2 ``.mjc`` container into a lossless PPM/PNG image.

    Args:
        input_path: Source ``.mjc`` container path.
        output_path: Destination ``.ppm`` or ``.png`` image path.
        models_root: Optional model root directory for artifact lookup.

    Raises:
        ValueError: If the container, component IDs, model reference, image
            output extension or decoded sample bounds are invalid.
        RuntimeError: If an external PNG conversion command fails or is not
            lossless.
    """
    # Imported lazily because the cli package entrypoint imports this adapter.
    from jpg_compress.cli.composition import decode_image  # noqa: PLC0415
    from jpg_compress.utils.images import write_image  # noqa: PLC0415

    image = decode_image(input_path, models_root=models_root)
    write_image(output_path, image)
