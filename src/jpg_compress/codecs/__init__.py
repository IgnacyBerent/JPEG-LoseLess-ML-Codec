"""Registry of codecs compared in the benchmark."""

from jpg_compress.codecs.base import CodecFn
from jpg_compress.codecs.jpeg import encode_jpg_q95, encode_ljpeg
from jpg_compress.codecs.jpegls import encode_jpegls
from jpg_compress.codecs.png import encode_png_opt, encode_png_orig
from jpg_compress.codecs.raw import encode_raw

CODECS: dict[str, CodecFn] = {
    "Raw (PPM)": encode_raw,
    "PNG (orig)": encode_png_orig,
    "PNG (opt)": encode_png_opt,
    "JPG (Q95)": encode_jpg_q95,
    "LJPEG (p4)": encode_ljpeg,
    "JPEG-LS": encode_jpegls,
}

__all__ = ["CODECS", "CodecFn"]
