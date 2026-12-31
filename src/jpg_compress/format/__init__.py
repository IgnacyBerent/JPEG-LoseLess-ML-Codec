"""File format package for versioned ``.mjc`` containers.

Implements the container contract of C-ADR-0003, the deterministic
serialization rules of C-ADR-0004 and the model-reference boundary of
C-ADR-0006. This package contains no predictor, entropy or codec implementation
logic.
"""

from jpg_compress.format.container import ContainerHeader, read_container, write_container

__all__ = ["ContainerHeader", "read_container", "write_container"]
