"""File-level application workflows for the custom lossless codec.

Owns reading/writing lossless PPM/PNG files and delegates codec composition,
prepared graph reuse and v2 container I/O to the composition root
(C-ADR-0001, C-ADR-0003, C-ADR-0006, C-ADR-0008).
"""

from pathlib import Path
from typing import Final

from jpg_compress.cli.composition import (
    CompositionSession,
    decode_image,
    encode_image,
)
from jpg_compress.contracts import CompressRequest, DecompressRequest, PredictorIdType
from jpg_compress.utils.images import read_image, write_image

IMAGE_EXTENSIONS: Final[tuple[str, ...]] = (".ppm", ".png")
CONTAINER_EXTENSION: Final = ".mjc"


def validate_compress_request(request: CompressRequest) -> None:
    """Validate compress paths and model option compatibility before I/O.

    Raises:
        ValueError: If an extension is unsupported or an explicit model path
            is supplied for the model-free ``loco_i`` predictor.
    """
    _validate_image_path(request.input)
    if request.output.suffix.lower() != CONTAINER_EXTENSION:
        raise ValueError(
            f"Unsupported container extension {request.output.suffix!r} for {request.output}; "
            f"expected extension: {CONTAINER_EXTENSION}."
        )
    if request.predictor is PredictorIdType.LOCO_I and request.model_path is not None:
        raise ValueError(
            f"Predictor {request.predictor.value!r} requires no model; "
            f"explicit --model {request.model_path!s} is unsupported."
        )


def validate_decompress_request(request: DecompressRequest) -> None:
    """Validate decompress container input and output image paths before I/O.

    Raises:
        ValueError: If the input container or output image extension is
            unsupported.
    """
    if request.input.suffix.lower() != CONTAINER_EXTENSION:
        raise ValueError(
            f"Unsupported container extension {request.input.suffix!r} for {request.input}; "
            f"expected extension: {CONTAINER_EXTENSION}."
        )
    _validate_image_path(request.output)


def compress_file(request: CompressRequest) -> None:
    """Compress a PPM/PNG image into a v2 ``.mjc`` container file.

    Args:
        request: Validated compress request supplying input/output paths,
            predictor and entropy wire IDs, optional model reference and model
            root directory.

    Raises:
        ValueError: If the image, path extensions, component IDs, model
            reference or container validation fails.
        RuntimeError: If an external PNG conversion command fails.
    """
    validate_compress_request(request)
    model = str(request.model_path) if request.model_path is not None else None

    session = CompositionSession()
    # Validate/prepare the selection before touching the input image so
    # unsupported model arguments fail before any file I/O or codec work.
    session.prepare(
        request.predictor,
        request.entropy,
        model=model,
        models_root=request.models_root,
    )
    image = read_image(request.input)
    encode_image(
        image,
        request.output,
        predictor_id=request.predictor,
        entropy_id=request.entropy,
        model=model,
        models_root=request.models_root,
        session=session,
    )


def decompress_file(request: DecompressRequest) -> None:
    """Decompress a v2 ``.mjc`` container into a lossless PPM/PNG image.

    Decoding and validation complete before the destination is written, so a
    validation or decode failure leaves no partial output file.

    Args:
        request: Validated decompress request supplying input container,
            destination image path and model root directory.

    Raises:
        ValueError: If the container, component IDs, model reference, path
            extensions or decoded sample bounds are invalid.
        RuntimeError: If an external PNG conversion fails or is not lossless.
    """
    validate_decompress_request(request)
    session = CompositionSession()
    image = decode_image(
        request.input,
        models_root=request.models_root,
        session=session,
    )
    write_image(request.output, image)


def _validate_image_path(path: Path) -> None:
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension {path.suffix!r} for {path}; "
            "supported extensions: .ppm, .png."
        )
