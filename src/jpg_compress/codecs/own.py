"""Thin custom-codec benchmark adapter at the codec boundary.

Calls an injected prepared ``Codec`` and container writer without importing the
CLI or doing file workflow orchestration; timing covers only the codec encode
call (C-ADR-0001, C-ADR-0002, C-ADR-0003, C-ADR-0004, C-ADR-0006, C-ADR-0008,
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

    def __post_init__(self) -> None:
        if not isinstance(self.predictor_id, PredictorIdType):
            object.__setattr__(self, "predictor_id", PredictorIdType(self.predictor_id))
        if not isinstance(self.entropy_id, EntropyBackendIdType):
            object.__setattr__(self, "entropy_id", EntropyBackendIdType(self.entropy_id))
        if not isinstance(self.context_model_id, ContextModelIdType):
            object.__setattr__(
                self,
                "context_model_id",
                ContextModelIdType(self.context_model_id),
            )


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
