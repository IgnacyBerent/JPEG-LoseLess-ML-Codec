"""Common interface for benchmark codecs.

``CodecFn`` encodes a PNG image from a PPM copy and returns the output path and
encoding time in seconds.
"""

from collections.abc import Callable
from pathlib import Path

CodecFn = Callable[[Path, Path, Path], tuple[Path, float]]
