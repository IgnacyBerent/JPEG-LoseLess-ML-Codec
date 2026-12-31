"""Interface for residual/entropy coders."""

from typing import Protocol

import numpy as np


class EntropyCoder(Protocol):
    name: str

    def compress(self, symbols: np.ndarray, contexts: np.ndarray | None = None) -> bytes:
        """Encode non-negative integer symbols into a byte stream."""
        ...

    def decompress(self, data: bytes, count: int, contexts: np.ndarray | None = None) -> np.ndarray:
        """Decode exactly `count` symbols from a byte stream."""
        ...
