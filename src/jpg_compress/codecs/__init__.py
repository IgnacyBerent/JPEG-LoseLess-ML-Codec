"""Registry of external and own codecs compared in the benchmark."""

from jpg_compress.codecs.base import CodecFn
from jpg_compress.codecs.jpeg import encode_jpg_q95, encode_ljpeg
from jpg_compress.codecs.jpegls import encode_jpegls
from jpg_compress.codecs.own import OwnCodecSpec
from jpg_compress.codecs.png import encode_png_opt, encode_png_orig
from jpg_compress.codecs.raw import encode_raw
from jpg_compress.entropy.golomb_rice import GOLOMB_RICE_BACKEND_ID
from jpg_compress.predictors.registry import LOCO_I_ID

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
        predictor_id=LOCO_I_ID,
        entropy_id=GOLOMB_RICE_BACKEND_ID,
    ),
}

__all__ = ["BENCHMARK_CODECS", "OWN_CODECS", "CodecFn", "OwnCodecSpec"]
