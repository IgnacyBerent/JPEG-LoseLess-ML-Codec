"""Deterministic invertible residual mappers for entropy coding.

Implements the representations and stable wire IDs of E-ADR-0004 for the
backends of E-ADR-0001 under C-ADR-0004. Mappers are pure and stateless: no
I/O, statistical state, pixel buffers or contexts.
"""

from typing import Final, NamedTuple

ZIGZAG_MAPPER_ID: Final = "zigzag"
HYBRID_TOKEN_MAPPER_ID: Final = "hybrid_token"  # noqa: S105 - mapper ID, not a secret
MIN_RESIDUAL: Final = -255
MAX_RESIDUAL: Final = 255
MAX_TOKEN: Final = 8
ALPHABET_SIZE: Final = MAX_TOKEN + 1


class HybridToken(NamedTuple):
    """Encoded hybrid-token components of one signed residual.

    Attributes:
        token: Magnitude token, ``0`` for zero else ``bit_length(abs(r))``.
        sign: ``0`` for non-negative, ``1`` for negative; ``0`` when token is 0.
        mantissa: Low ``token - 1`` bits of ``abs(r)``; ``0`` when token is 0.
    """

    token: int
    sign: int
    mantissa: int

    @property
    def mantissa_bit_count(self) -> int:
        """Return the number of raw mantissa bits for this token."""
        return max(self.token - 1, 0)


class ZigzagMapper:
    """Stateless zigzag residual mapper with stable ID ``zigzag``.

    Methods trust integer algorithm values; :meth:`decode` still rejects
    negative symbols as an integrity check.
    """

    mapper_id: Final = ZIGZAG_MAPPER_ID

    def encode(self, residual: int) -> int:
        """Map a signed residual to a non-negative zigzag integer."""
        return _zigzag_encode(residual)

    def decode(self, symbol: int, sign: int = 0, mantissa: int = 0) -> int:
        """Recover the signed residual from a zigzag integer."""
        _ = sign, mantissa
        return _checked_zigzag_decode(symbol)


class HybridTokenMapper:
    """Stateless hybrid token/sign/mantissa mapper with stable ID ``hybrid_token``.

    Supports residuals in ``[-255, 255]`` (tokens ``0..8``, alphabet size 9)
    per E-ADR-0004. Methods trust integer algorithm values; residual range and
    decode component integrity checks remain explicit.
    """

    mapper_id: Final = HYBRID_TOKEN_MAPPER_ID
    max_token: Final = MAX_TOKEN
    alphabet_size: Final = ALPHABET_SIZE

    def magnitude_token(self, residual: int) -> int:
        """Return the magnitude token for a signed residual."""
        return self.encode(residual).token

    def sign_bit(self, residual: int) -> int:
        """Return the sign bit (``0`` non-negative, ``1`` negative)."""
        return self.encode(residual).sign

    def mantissa(self, residual: int) -> int:
        """Return the raw mantissa bits for a signed residual."""
        return self.encode(residual).mantissa

    def encode(self, residual: int) -> HybridToken:
        """Encode a signed residual into token, sign and mantissa components."""
        if not MIN_RESIDUAL <= residual <= MAX_RESIDUAL:
            raise ValueError(
                f"Hybrid token residual must be in [{MIN_RESIDUAL}, {MAX_RESIDUAL}]; "
                f"got {residual}."
            )
        return _hybrid_token(residual)

    def decode(self, token: int, sign: int = 0, mantissa: int = 0) -> int:
        """Restore a signed residual from token, sign and mantissa.

        A zero token requires ``sign == 0`` and ``mantissa == 0``.
        """
        return _checked_hybrid_decode(token, sign, mantissa)


def _checked_zigzag_decode(value: int) -> int:
    if value < 0:
        raise ValueError(f"Zigzag symbol must be non-negative; got {value}.")
    return _zigzag_decode(value)


def _checked_hybrid_decode(token: int, sign: int, mantissa: int) -> int:
    if not 0 <= token <= MAX_TOKEN:
        raise ValueError(f"Hybrid token must be in [0, {MAX_TOKEN}]; got {token}.")
    if sign not in (0, 1):
        raise ValueError(f"Hybrid sign bit must be 0 or 1; got {sign}.")
    if token == 0:
        if sign != 0 or mantissa != 0:
            raise ValueError(
                "Zero hybrid token must not carry sign or mantissa bits; "
                f"got sign={sign}, mantissa={mantissa}."
            )
        return 0
    mantissa_bits = token - 1
    max_mantissa = (1 << mantissa_bits) - 1
    if not 0 <= mantissa <= max_mantissa:
        raise ValueError(
            f"Hybrid mantissa for token {token} must be in [0, {max_mantissa}]; got {mantissa}."
        )
    return _hybrid_decode(token, sign, mantissa)


def _zigzag_encode(value: int) -> int:
    # Interleave non-negative and negative values: 0, -1, 1, -2, 2, ...
    if value >= 0:
        return 2 * value
    return -2 * value - 1


def _zigzag_decode(value: int) -> int:
    # Even symbols are non-negative residuals, odd symbols negative; undo the zigzag doubling.
    if value % 2 == 0:
        return value // 2
    return -(value + 1) // 2


def _hybrid_token(value: int) -> HybridToken:
    if value == 0:
        return HybridToken(token=0, sign=0, mantissa=0)
    magnitude = abs(value)
    token = magnitude.bit_length()
    sign = 0 if value > 0 else 1
    # Strip the implicit leading 1 bit; token - 1 low bits remain as mantissa.
    mantissa = magnitude - (1 << (token - 1))
    return HybridToken(token=token, sign=sign, mantissa=mantissa)


def _hybrid_decode(token: int, sign: int, mantissa: int) -> int:
    if token == 0:
        return 0
    mantissa_bits = token - 1
    # Restore the implicit leading 1 bit above the mantissa.
    magnitude = (1 << mantissa_bits) + mantissa
    return -magnitude if sign == 1 else magnitude
