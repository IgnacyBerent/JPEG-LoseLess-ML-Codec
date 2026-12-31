"""Registry of entropy coders."""

from jpg_compress.entropy.base import EntropyBackend, EntropyCoder

__all__ = [
    "EntropyBackend",
    "EntropyCoder",
]
