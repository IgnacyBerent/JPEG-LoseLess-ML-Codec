"""Thin custom-codec benchmark adapter at the codec boundary.

Calls an injected prepared ``Codec`` and container writer without importing the
CLI or doing file workflow orchestration. Encode and decode timing covers only
the actual ``codec.encode``/``codec.decode`` operation via
``time.perf_counter()``; container serialization, container reading and the
losslessness comparison stay outside the timed scope
(C-ADR-0001, C-ADR-0002, C-ADR-0003, C-ADR-0004, C-ADR-0006, C-ADR-0008,
E-ADR-0001, E-ADR-0004, P-ADR-0001, P-ADR-0005).
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.contracts import (
    ContextModelIdType,
    EntropyBackendIdType,
    PredictorIdType,
)

type EncodedImageWriter = Callable[[Path, np.ndarray, EncodedPayload], None]


@dataclass(frozen=True, slots=True)
class OwnCodecSpec:
    """Immutable benchmark configuration for one custom codec entry."""

    predictor_id: PredictorIdType
    entropy_id: EntropyBackendIdType
    context_model_id: ContextModelIdType = ContextModelIdType.SHARED_CAUSAL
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

    Timing covers only ``codec.encode(image)``; ``write_encoded`` runs outside
    the timed scope.
    """
    start = time.perf_counter()
    encoded = codec.encode(image)
    elapsed = time.perf_counter() - start
    write_encoded(output_path, image, encoded)
    return elapsed


def decode_custom(
    payload: bytes,
    coder_metadata: bytes,
    *,
    height: int,
    width: int,
    codec: Codec,
) -> tuple[np.ndarray, float]:
    """Decode one payload with a prepared codec and return image and decode time.

    Timing covers only ``codec.decode(payload, coder_metadata, height, width)``;
    container reading and the lossless pixel comparison run outside the timed
    scope.
    """
    start = time.perf_counter()
    image = codec.decode(payload, coder_metadata, height, width)
    elapsed = time.perf_counter() - start
    return image, elapsed
