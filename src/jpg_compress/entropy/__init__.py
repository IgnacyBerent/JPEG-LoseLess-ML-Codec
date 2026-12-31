"""Registry of entropy coders."""

from jpg_compress.entropy.base import EntropyBackend, EntropyCoder, ResidualMapper
from jpg_compress.entropy.facade import EntropyCoderFacade

__all__ = [
    "EntropyBackend",
    "EntropyCoder",
    "EntropyCoderFacade",
    "ResidualMapper",
]
