"""Common interface for benchmark codecs."""

from collections.abc import Callable
from pathlib import Path

# Encode a PNG image using a PPM copy of the same image.
# Returns the path to the encoded file and the encoding time in seconds.
CodecFn = Callable[[Path, Path, Path], tuple[Path, float]]
