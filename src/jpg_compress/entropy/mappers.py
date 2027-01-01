"""Deterministic invertible residual mappers for entropy coding.

Implements the residual representations defined by E-ADR-0004 for the selected
entropy backends of E-ADR-0001 under the deterministic integer contract of
C-ADR-0004. Mappers are pure and stateless: they perform no I/O, hold no
statistical state and never read pixel buffers or contexts.
"""

from numbers import Integral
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
        token: Magnitude token ``0`` for zero, else ``bit_length(abs(r))``.
        sign: Sign bit, ``0`` for positive and ``1`` for negative; always ``0``
            when ``token == 0``.
        mantissa: Low ``token - 1`` bits of ``abs(r)`` with the highest set bit
            implicit; always ``0`` when ``token == 0``.
    """

    token: int
    sign: int
    mantissa: int

    @property
    def mantissa_bit_count(self) -> int:
        """Return the number of raw mantissa bits for this token."""
        return max(self.token - 1, 0)


class ZigzagMapper:
    """Stateless zigzag residual mapper with stable ID ``zigzag``."""

    mapper_id: Final = ZIGZAG_MAPPER_ID

    def encode(self, residual: int) -> int:
        """Map a signed residual to a non-negative zigzag integer.

        Uses ``M(e) = 2e`` for ``e >= 0`` and ``M(e) = -2e - 1`` for ``e < 0``,
        giving the order ``0, -1, 1, -2, 2, ...``.

        Args:
            residual: Signed integer residual.

        Returns:
            The non-negative mapped integer.

        Raises:
            TypeError: If ``residual`` is not an integer or is a boolean.
        """
        value = _require_integer(residual, "residual")
        return _zigzag_encode(value)

    def _encode_trusted(self, residual: int) -> int:
        return _zigzag_encode(residual)

    def decode(self, symbol: int) -> int:
        """Recover the signed residual from a zigzag integer.

        Args:
            symbol: Non-negative mapped integer produced by :meth:`encode`.

        Returns:
            The original signed integer residual.

        Raises:
            TypeError: If ``symbol`` is not an integer or is a boolean.
            ValueError: If ``symbol`` is negative.
        """
        value = _require_integer(symbol, "symbol")
        return _checked_zigzag_decode(value)

    def _decode_trusted(self, symbol: int) -> int:
        return _checked_zigzag_decode(symbol)


class HybridTokenMapper:
    """Stateless hybrid token/sign/mantissa mapper with stable ID ``hybrid_token``.

    Supports the 8-bit residual range ``[-255, 255]`` with magnitude tokens in
    ``0..8`` and an alphabet size of ``9``.
    """

    mapper_id: Final = HYBRID_TOKEN_MAPPER_ID
    max_token: Final = MAX_TOKEN
    alphabet_size: Final = ALPHABET_SIZE

    def magnitude_token(self, residual: int) -> int:
        """Return the magnitude token for a signed residual.

        Args:
            residual: Signed integer residual in ``[-255, 255]``.

        Returns:
            ``0`` when ``residual == 0``, otherwise ``bit_length(abs(residual))``.

        Raises:
            TypeError: If ``residual`` is not an integer or is a boolean.
            ValueError: If ``residual`` is outside the supported 8-bit range.
        """
        return self.encode(residual).token

    def sign_bit(self, residual: int) -> int:
        """Return the sign bit for a signed residual.

        Args:
            residual: Signed integer residual in ``[-255, 255]``.

        Returns:
            ``0`` for zero or positive residuals and ``1`` for negative ones.

        Raises:
            TypeError: If ``residual`` is not an integer or is a boolean.
            ValueError: If ``residual`` is outside the supported 8-bit range.
        """
        return self.encode(residual).sign

    def mantissa(self, residual: int) -> int:
        """Return the raw mantissa bits for a signed residual.

        Args:
            residual: Signed integer residual in ``[-255, 255]``.

        Returns:
            The low ``token - 1`` bits of ``abs(residual)``, or ``0`` for zero.

        Raises:
            TypeError: If ``residual`` is not an integer or is a boolean.
            ValueError: If ``residual`` is outside the supported 8-bit range.
        """
        return self.encode(residual).mantissa

    def encode(self, residual: int) -> HybridToken:
        """Encode a signed residual into token, sign and mantissa components.

        Args:
            residual: Signed integer residual in ``[-255, 255]``.

        Returns:
            The :class:`HybridToken` components for ``residual``.

        Raises:
            TypeError: If ``residual`` is not an integer or is a boolean.
            ValueError: If ``residual`` is outside the supported 8-bit range.
        """
        value = _require_integer(residual, "residual")
        if not MIN_RESIDUAL <= value <= MAX_RESIDUAL:
            raise ValueError(
                f"Hybrid token residual must be in [{MIN_RESIDUAL}, {MAX_RESIDUAL}]; got {value}."
            )
        return _hybrid_token(value)

    def _encode_trusted(self, residual: int) -> HybridToken:
        if not MIN_RESIDUAL <= residual <= MAX_RESIDUAL:
            raise ValueError(
                f"Hybrid token residual must be in [{MIN_RESIDUAL}, {MAX_RESIDUAL}]; "
                f"got {residual}."
            )
        return _hybrid_token(residual)

    def decode(self, token: int, sign: int = 0, mantissa: int = 0) -> int:
        """Restore a signed residual from token, sign and mantissa.

        Args:
            token: Magnitude token in ``0..8``.
            sign: Sign bit (``0`` positive, ``1`` negative); must be ``0`` when
                ``token == 0``.
            mantissa: Raw low ``token - 1`` bits; must be ``0`` when
                ``token == 0``.

        Returns:
            The reconstructed signed residual.

        Raises:
            TypeError: If any component is not an integer or is a boolean.
            ValueError: If the token, sign or mantissa is outside its valid
                range or a zero token carries sign/mantissa bits.
        """
        token_value = _require_integer(token, "token")
        sign_value = _require_integer(sign, "sign")
        mantissa_value = _require_integer(mantissa, "mantissa")
        return _checked_hybrid_decode(token_value, sign_value, mantissa_value)

    def _decode_trusted(self, token: int, sign: int = 0, mantissa: int = 0) -> int:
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
    if value >= 0:
        return 2 * value
    return -2 * value - 1


def _zigzag_decode(value: int) -> int:
    if value % 2 == 0:
        return value // 2
    return -(value + 1) // 2


def _hybrid_token(value: int) -> HybridToken:
    if value == 0:
        return HybridToken(token=0, sign=0, mantissa=0)
    magnitude = abs(value)
    token = magnitude.bit_length()
    sign = 0 if value > 0 else 1
    mantissa = magnitude - (1 << (token - 1))
    return HybridToken(token=token, sign=sign, mantissa=mantissa)


def _hybrid_decode(token: int, sign: int, mantissa: int) -> int:
    if token == 0:
        return 0
    mantissa_bits = token - 1
    magnitude = (1 << mantissa_bits) + mantissa
    return -magnitude if sign == 1 else magnitude


def _require_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.")
    return int(value)
