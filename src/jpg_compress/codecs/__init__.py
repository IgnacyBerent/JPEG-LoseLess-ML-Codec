"""Registry of external and own codecs compared in the benchmark."""

from functools import partial

from jpg_compress.codecs.base import CodecFn
from jpg_compress.codecs.jpeg import encode_jpg_q95, encode_ljpeg
from jpg_compress.codecs.jpegls import encode_jpegls
from jpg_compress.codecs.own import encode_custom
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

OWN_CODECS: dict[str, CodecFn] = {
    f"Own/{LOCO_I_ID}/{GOLOMB_RICE_BACKEND_ID}": partial(
        encode_custom,
        predictor=LOCO_I_ID,
        entropy=GOLOMB_RICE_BACKEND_ID,
    ),
}

__all__ = ["BENCHMARK_CODECS", "OWN_CODECS", "CodecFn"]
