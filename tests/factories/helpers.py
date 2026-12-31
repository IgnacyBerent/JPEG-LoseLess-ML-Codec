"""Shared deterministic helpers for test factories."""

import hashlib
import json
from typing import Final

import numpy as np

DEFAULT_SEED: Final = 42


def make_rng(seed: int = DEFAULT_SEED) -> np.random.Generator:
    """Return a deterministic NumPy generator for the given seed."""
    return np.random.default_rng(seed)


def sha256_hex(data: bytes) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(value: object) -> bytes:
    """Encode ``value`` as deterministic compact JSON bytes."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
