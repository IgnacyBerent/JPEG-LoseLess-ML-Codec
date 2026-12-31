"""Single composition root for predictors, entropy facade, codec and container.

Implements the constructor dependency-injection and composition-root-only
construction contract of C-ADR-0001, the causal G -> R -> B codec boundary of
C-ADR-0002, the versioned container and model-reference validation of
C-ADR-0003, the deterministic integer path of C-ADR-0004, the model artifact
boundary of C-ADR-0006, the selected entropy backends and facade composition of
E-ADR-0001 and E-ADR-0004, and the predictor selection/per-channel artifact
boundaries of P-ADR-0001 and P-ADR-0005.

Stage 1 wires only ``loco_i`` x ``shared_causal`` x ``golomb_rice`` with
``ZigzagMapper``, disabled-by-default bias correction and strictly validated v2
containers. Later tickets extend this same module with additional entropy
backends and ML predictor/model-bundle resolution.
"""

from pathlib import Path
from typing import Final

import numpy as np

from jpg_compress.codecs.codec import Codec
from jpg_compress.entropy.base import EntropyCoder
from jpg_compress.entropy.context import CONTEXT_MODEL_ID, ContextModel
from jpg_compress.entropy.facade import EntropyCoderFacade
from jpg_compress.entropy.golomb_rice import GOLOMB_RICE_BACKEND_ID, GolombRiceBackend
from jpg_compress.entropy.mappers import ZigzagMapper
from jpg_compress.format import ContainerHeader, read_container, write_container
from jpg_compress.format.container import ENTROPY_IDS
from jpg_compress.predictors.base import Predictor
from jpg_compress.predictors.registry import (
    LOCO_I_ID,
    get_predictor_descriptor,
    get_predictor_factory,
)
from jpg_compress.utils.pixels import (
    CHANNEL_COUNT,
    DEFAULT_BIT_DEPTH,
    validate_canonical_buffer,
)

WIRED_PREDICTOR_IDS: Final[tuple[str, ...]] = (LOCO_I_ID,)
WIRED_CONTEXT_MODEL_IDS: Final[tuple[str, ...]] = (CONTEXT_MODEL_ID,)
WIRED_ENTROPY_IDS: Final[tuple[str, ...]] = (GOLOMB_RICE_BACKEND_ID,)


def build_codec(
    predictor_id: str,
    entropy_id: str,
    context_model_id: str = CONTEXT_MODEL_ID,
    *,
    model: str | Path | None = None,
    models_root: Path | None = None,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> Codec:
    """Resolve stage-1 component IDs and construct a configured ``Codec``.

    Args:
        predictor_id: Stable predictor wire ID; stage 1 wires ``loco_i``.
        entropy_id: Stable entropy-backend wire ID; stage 1 wires
            ``golomb_rice``.
        context_model_id: Stable context-model wire ID; stage 1 wires
            ``shared_causal``.
        model: Optional explicit model reference/path; rejected for model-free
            predictors and not yet wired for ML predictors.
        models_root: Optional model root directory for later ML predictor
            wiring; validated but unused for model-free predictors.
        bit_depth: Declared sample bit depth; only 8-bit samples are supported.

    Returns:
        A configured ``Codec`` owning the injected predictor and entropy
        facade.

    Raises:
        TypeError: If ``models_root`` is supplied but is not a ``Path``.
        ValueError: If any component ID is unknown or not yet wired, a model
            reference is supplied for ``loco_i``, or the bit depth is
            unsupported.
    """
    predictor = _resolve_predictor(
        predictor_id,
        model=model,
        models_root=models_root,
    )
    context_model = _resolve_context_model(context_model_id)
    entropy = _resolve_entropy(entropy_id, context_model)
    return Codec(predictor, entropy, bit_depth=bit_depth)


def build_codec_from_header(
    header: ContainerHeader,
    *,
    models_root: Path | None = None,
) -> Codec:
    """Construct a codec from validated container header component IDs.

    Args:
        header: Validated v2 container header.
        models_root: Optional model root directory for later ML predictor
            wiring.

    Returns:
        A configured ``Codec`` matching the header component IDs and bit
        depth.

    Raises:
        ValueError: If the header carries a model reference for ``loco_i`` or
            selects an unknown/not-yet-wired component ID or unsupported bit
            depth.
    """
    if header.predictor == LOCO_I_ID and (
        header.model_id is not None
        or header.model_version is not None
        or header.model_hash is not None
    ):
        raise ValueError(
            f"Container header for predictor {LOCO_I_ID!r} must not carry a model reference."
        )
    return build_codec(
        header.predictor,
        header.entropy,
        header.context_model,
        model=None,
        models_root=models_root,
        bit_depth=header.bit_depth,
    )


def encode_image(  # noqa: PLR0913 - options mirror codec and container fields
    image: np.ndarray,
    output_path: Path,
    *,
    predictor_id: str = LOCO_I_ID,
    entropy_id: str = GOLOMB_RICE_BACKEND_ID,
    context_model_id: str = CONTEXT_MODEL_ID,
    model: str | Path | None = None,
    models_root: Path | None = None,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> None:
    """Encode a canonical image and write a deterministic v2 container file.

    Args:
        image: ``(height, width, 3)`` ``uint8`` canonical G -> R -> B image.
        output_path: Destination ``.mjc`` path.
        predictor_id: Stable predictor wire ID.
        entropy_id: Stable entropy-backend wire ID.
        context_model_id: Stable context-model wire ID.
        model: Optional explicit model reference/path.
        models_root: Optional model root directory.
        bit_depth: Declared sample bit depth.

    Raises:
        TypeError: If ``image`` is not a NumPy array or ``models_root`` is not
            a ``Path``.
        ValueError: If component resolution, image validation or container
            validation fails.
    """
    codec = build_codec(
        predictor_id,
        entropy_id,
        context_model_id,
        model=model,
        models_root=models_root,
        bit_depth=bit_depth,
    )
    validate_canonical_buffer(image, bit_depth=bit_depth)
    encoded = codec.encode(image)
    height = int(image.shape[0])
    width = int(image.shape[1])
    write_container(
        output_path,
        encoded.payload,
        width=width,
        height=height,
        channels=CHANNEL_COUNT,
        bit_depth=bit_depth,
        predictor=predictor_id,
        context_model=context_model_id,
        entropy=entropy_id,
        coder_metadata=encoded.coder_metadata,
        model_id=None,
        model_version=None,
        model_hash=None,
    )


def decode_image(
    input_path: Path,
    *,
    models_root: Path | None = None,
) -> np.ndarray:
    """Read, validate and decode a v2 container into a canonical image.

    Container magic, version, metadata, component IDs, model reference,
    lengths and CRC32 are validated by :func:`read_container` before any
    coder metadata or pixel decoding occurs.

    Args:
        input_path: Source ``.mjc`` path.
        models_root: Optional model root directory for later ML predictor
            wiring.

    Returns:
        The reconstructed ``(height, width, 3)`` ``uint8`` canonical
        G -> R -> B image.

    Raises:
        ValueError: If the container, component IDs, model reference or
            decoded sample bounds are invalid.
    """
    header, payload = read_container(input_path)
    codec = build_codec_from_header(header, models_root=models_root)
    return codec.decode(
        payload,
        header.coder_metadata,
        height=header.height,
        width=header.width,
    )


def _resolve_predictor(
    predictor_id: str,
    *,
    model: str | Path | None,
    models_root: Path | None,
) -> Predictor:
    descriptor = get_predictor_descriptor(predictor_id)
    if descriptor.predictor_id not in WIRED_PREDICTOR_IDS:
        wired = ", ".join(WIRED_PREDICTOR_IDS)
        raise ValueError(
            f"Predictor {predictor_id!r} is not wired in stage 1; wired predictor IDs: {wired}."
        )
    if model is not None:
        raise ValueError(
            f"Predictor {LOCO_I_ID!r} requires no model; "
            f"explicit model reference {model!s} is unsupported."
        )
    if models_root is not None and not isinstance(models_root, Path):
        raise TypeError(
            f"models_root must be a pathlib.Path or None; got {type(models_root).__name__}."
        )
    factory = get_predictor_factory(descriptor.predictor_id)
    return factory(bundle=None)


def _resolve_context_model(context_model_id: str) -> ContextModel:
    if context_model_id not in WIRED_CONTEXT_MODEL_IDS:
        wired = ", ".join(WIRED_CONTEXT_MODEL_IDS)
        raise ValueError(
            f"Unknown or not-yet-wired context model ID {context_model_id!r}; "
            f"wired context model IDs: {wired}."
        )
    return ContextModel(bias_correction=False)


def _resolve_entropy(entropy_id: str, context_model: ContextModel) -> EntropyCoder:
    if entropy_id not in ENTROPY_IDS:
        known = ", ".join(sorted(ENTROPY_IDS))
        raise ValueError(f"Unknown entropy coder ID {entropy_id!r}; known entropy IDs: {known}.")
    if entropy_id not in WIRED_ENTROPY_IDS:
        wired = ", ".join(WIRED_ENTROPY_IDS)
        raise ValueError(
            f"Entropy coder {entropy_id!r} is not wired in stage 1; wired entropy IDs: {wired}."
        )
    return EntropyCoderFacade(
        ZigzagMapper(),
        context_model,
        GolombRiceBackend(),
        bias_correction=False,
    )
