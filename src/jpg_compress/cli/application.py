"""File-level application workflows for the custom lossless codec.

Owns reading/writing lossless PPM/PNG files and delegates codec composition,
prepared graph reuse and v2 container I/O to the composition root
(C-ADR-0001, C-ADR-0003, C-ADR-0008).
"""

from jpg_compress.cli.composition import (
    CompositionSession,
    decode_image,
    encode_image,
)
from jpg_compress.contracts import CompressRequest, DecompressRequest
from jpg_compress.utils.images import read_image, write_image


def compress_file(request: CompressRequest) -> None:
    """Compress a PPM/PNG image into a v2 ``.mjc`` container file.

    Args:
        request: Validated compress request supplying input/output paths,
            predictor and entropy wire IDs and optional model reference.

    Raises:
        ValueError: If the image, component IDs, model reference or container
            validation fails.
        RuntimeError: If an external PNG conversion command fails.
    """
    input_path = request.input
    output_path = request.output
    predictor = request.predictor.value
    entropy = request.entropy.value
    model = str(request.model_path) if request.model_path is not None else None

    session = CompositionSession()
    # Validate/prepare the selection before touching the input image so
    # unsupported model arguments fail before any file I/O or codec work.
    session.prepare(predictor, entropy, model=model)
    image = read_image(input_path)
    encode_image(
        image,
        output_path,
        predictor_id=predictor,
        entropy_id=entropy,
        model=model,
        session=session,
    )


def decompress_file(request: DecompressRequest) -> None:
    """Decompress a v2 ``.mjc`` container into a lossless PPM/PNG image.

    Args:
        request: Validated decompress request supplying input container and
            destination image paths.

    Raises:
        ValueError: If the container, component IDs, model reference, output
            extension or decoded sample bounds are invalid.
        RuntimeError: If an external PNG conversion fails or is not lossless.
    """
    input_path = request.input
    output_path = request.output
    session = CompositionSession()
    image = decode_image(input_path, session=session)
    write_image(output_path, image)
