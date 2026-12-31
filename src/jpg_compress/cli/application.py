"""File-level application workflows for the custom lossless codec.

Implements the file workflow boundary of C-ADR-0001, C-ADR-0003 and
C-ADR-0008. This module owns reading/writing lossless PPM/PNG files and
delegates codec composition, prepared graph reuse and v2 container I/O to the
composition root. The thin custom-codec benchmark adapter in
:mod:`jpg_compress.codecs.own` performs no CLI orchestration or file workflow.
"""

from pathlib import Path

from jpg_compress.cli.composition import (
    CompositionSession,
    decode_image,
    encode_image,
)
from jpg_compress.utils.images import read_image, write_image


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
        TypeError: If ``models_root`` is not a ``Path``.
        ValueError: If the image, component IDs, model reference or container
            validation fails.
        RuntimeError: If an external PNG conversion command fails.
    """
    session = CompositionSession()
    # Validate/prepare the selection before touching the input image so
    # unsupported model arguments fail before any file I/O or codec work.
    session.prepare(
        predictor,
        entropy,
        model=model,
        models_root=models_root,
    )
    image = read_image(input_path)
    encode_image(
        image,
        output_path,
        predictor_id=predictor,
        entropy_id=entropy,
        model=model,
        models_root=models_root,
        session=session,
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
    session = CompositionSession()
    image = decode_image(input_path, models_root=models_root, session=session)
    write_image(output_path, image)
