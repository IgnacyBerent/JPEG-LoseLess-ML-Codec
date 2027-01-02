"""Registry of external and custom benchmark codecs."""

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
from jpg_compress.predictors.registry import LINEAR_ID, LOCO_I_ID

BENCHMARK_CODECS: dict[str, CodecFn] = {
    "Raw (PPM)": encode_raw,
    "PNG (orig)": encode_png_orig,
    "PNG (opt)": encode_png_opt,
    "JPG (Q95)": encode_jpg_q95,
    "LJPEG (p4)": encode_ljpeg,
    "JPEG-LS": encode_jpegls,
}

OWN_CODECS: dict[str, OwnCodecSpec] = {
    f"Own/{LOCO_I_ID}/{GOLOMB_RICE_BACKEND_ID}": OwnCodecSpec(
        predictor_id=PredictorIdType.LOCO_I,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
    ),
    f"Own/{LOCO_I_ID}/{RANGE_BACKEND_ID}": OwnCodecSpec(
        predictor_id=PredictorIdType.LOCO_I,
        entropy_id=EntropyBackendIdType.RANGE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
    ),
    f"Own/{LOCO_I_ID}/{RANS_BACKEND_ID}": OwnCodecSpec(
        predictor_id=PredictorIdType.LOCO_I,
        entropy_id=EntropyBackendIdType.RANS,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
    ),
    f"Own/{LINEAR_ID}/{GOLOMB_RICE_BACKEND_ID}": OwnCodecSpec(
        predictor_id=PredictorIdType.LINEAR,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
    ),
    f"Own/{LINEAR_ID}/{RANGE_BACKEND_ID}": OwnCodecSpec(
        predictor_id=PredictorIdType.LINEAR,
        entropy_id=EntropyBackendIdType.RANGE,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
    ),
    f"Own/{LINEAR_ID}/{RANS_BACKEND_ID}": OwnCodecSpec(
        predictor_id=PredictorIdType.LINEAR,
        entropy_id=EntropyBackendIdType.RANS,
        context_model_id=ContextModelIdType.SHARED_CAUSAL,
    ),
}

__all__ = ["BENCHMARK_CODECS", "OWN_CODECS", "CodecFn", "OwnCodecSpec"]
