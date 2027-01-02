"""Registry of external and custom benchmark codecs.

Implements the benchmark matrix protocol of C-ADR-0005 and the injectable
predictor/entropy composition of C-ADR-0001. The six external baseline adapters
keep their stable names, and the six custom combinations pair predictors selected
by P-ADR-0001 with entropy backends selected by E-ADR-0001 under the shared
causal context model: ``loco_i`` uses all three entropy backends
(``golomb_rice``, ``range``, ``rans``), while the ML predictors (``linear``,
``gbdt``, ``masked_cnn``) use only ``range``. Custom codec identifiers use the
exact stable format ``Own/<predictor>/<entropy>`` with snake_case wire IDs,
ordered by predictor then entropy backend. ML predictor rows share the same
per-channel model bundle (P-ADR-0005); ``loco_i`` uses no model artifact.
"""

from typing import Final

from jpg_compress.codecs.base import CodecFn
from jpg_compress.codecs.jpeg import encode_jpg_q95, encode_ljpeg
from jpg_compress.codecs.jpegls import encode_jpegls
from jpg_compress.codecs.own import OwnCodecSpec
from jpg_compress.codecs.png import encode_png_opt, encode_png_orig
from jpg_compress.codecs.raw import encode_raw
from jpg_compress.contracts import ContextModelIdType, EntropyBackendIdType, PredictorIdType
from jpg_compress.entropy.golomb_rice import GOLOMB_RICE_BACKEND_ID
from jpg_compress.entropy.range_coder import RANGE_BACKEND_ID
from jpg_compress.entropy.rans import RANS_BACKEND_ID
from jpg_compress.predictors.registry import (
    GBDT_ID,
    LINEAR_ID,
    LOCO_I_ID,
    MASKED_CNN_ID,
)

CUSTOM_PREDICTORS: Final[tuple[str, ...]] = (
    LOCO_I_ID,
    LINEAR_ID,
    GBDT_ID,
    MASKED_CNN_ID,
)
CUSTOM_ENTROPY_BACKENDS: Final[tuple[str, ...]] = (
    GOLOMB_RICE_BACKEND_ID,
    RANGE_BACKEND_ID,
    RANS_BACKEND_ID,
)
CUSTOM_ENTROPY_BACKENDS_BY_PREDICTOR: Final[dict[str, tuple[str, ...]]] = {
    LOCO_I_ID: CUSTOM_ENTROPY_BACKENDS,
    LINEAR_ID: (RANGE_BACKEND_ID,),
    GBDT_ID: (RANGE_BACKEND_ID,),
    MASKED_CNN_ID: (RANGE_BACKEND_ID,),
}

BENCHMARK_CODECS: dict[str, CodecFn] = {
    "Raw (PPM)": encode_raw,
    "PNG (orig)": encode_png_orig,
    "PNG (opt)": encode_png_opt,
    "JPG (Q95)": encode_jpg_q95,
    "LJPEG (p4)": encode_ljpeg,
    "JPEG-LS": encode_jpegls,
}

OWN_CODECS: dict[str, OwnCodecSpec] = {
    f"Own/{predictor}/{entropy}": OwnCodecSpec(
        predictor_id=PredictorIdType(predictor),
        entropy_id=EntropyBackendIdType(entropy),
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
    )
    for predictor in CUSTOM_PREDICTORS
    for entropy in CUSTOM_ENTROPY_BACKENDS_BY_PREDICTOR[predictor]
}

__all__ = [
    "BENCHMARK_CODECS",
    "CUSTOM_ENTROPY_BACKENDS",
    "CUSTOM_ENTROPY_BACKENDS_BY_PREDICTOR",
    "CUSTOM_PREDICTORS",
    "OWN_CODECS",
    "CodecFn",
    "OwnCodecSpec",
]
