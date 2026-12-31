"""Thin custom-codec benchmark adapter without CLI or container orchestration.

Implements the codec-boundary adapter contract under C-ADR-0001, C-ADR-0002,
C-ADR-0003, C-ADR-0004, C-ADR-0006, C-ADR-0008, E-ADR-0001, E-ADR-0004,
P-ADR-0001 and P-ADR-0005. This module never constructs concrete components,
imports the CLI layer, prepares codecs or performs file workflow orchestration;
callers inject a prepared ``Codec`` and a container-output writer. The timed
scope of :func:`encode_custom` is exactly the codec encode stream entry, so
preparation, verification, model loading, input reading and container writing
are excluded from benchmark timing.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.entropy.context import CONTEXT_MODEL_ID

type EncodedImageWriter = Callable[[Path, np.ndarray, EncodedPayload], None]


@dataclass(frozen=True)
class OwnCodecSpec:
    """Immutable benchmark configuration for one custom codec entry."""

    predictor_id: str
    entropy_id: str
    context_model_id: str = CONTEXT_MODEL_ID
    model: str | Path | None = None
    models_root: Path | None = None


def encode_custom(
    image: np.ndarray,
    output_path: Path,
    *,
    codec: Codec,
    write_encoded: EncodedImageWriter,
) -> float:
    """Encode one canonical image with a prepared codec and return encode time.

    Timing covers only ``codec.encode(image)``, including its sequential stream
    entry/reset and entropy finish. Container serialization/writing and all
    setup work are outside the timed scope.

    Args:
        image: Canonical ``(height, width, 3)`` ``uint8`` G -> R -> B image.
        output_path: Destination container path written by ``write_encoded``.
        codec: Prepared codec owned by the caller's composition session.
        write_encoded: Callback that serializes the encoded payload to a
            container file.

    Returns:
        Elapsed seconds for the codec encoding call only.
    """
    start = time.perf_counter()
    encoded = codec.encode(image)
    elapsed = time.perf_counter() - start
    write_encoded(output_path, image, encoded)
    return elapsed
