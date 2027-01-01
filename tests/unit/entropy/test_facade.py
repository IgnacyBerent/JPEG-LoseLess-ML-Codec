import base64
import json
import re
from collections import deque
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from jpg_compress.entropy import (
    EntropyBackend,
    EntropyCoder,
    EntropyCoderFacade,
    PublicContextModelAdapter,
    PublicEntropyBackendAdapter,
    PublicResidualMapperAdapter,
    ResidualMapper,
    TrustedContextModel,
    TrustedEntropyBackend,
    TrustedResidualMapper,
)
from jpg_compress.entropy.context import (
    BIAS_RESCALE_THRESHOLD,
    CONTEXT_COUNT,
    CONTEXT_MODEL_ID,
    ContextModel,
    compute_context,
)
from jpg_compress.entropy.facade import (
    CODER_METADATA_SCHEMA_VERSION,
    RANGE_BACKEND_ID,
    RANS_BACKEND_ID,
)
from jpg_compress.entropy.golomb_rice import GOLOMB_RICE_BACKEND_ID, GolombRiceBackend
from jpg_compress.entropy.mappers import (
    ALPHABET_SIZE,
    HYBRID_TOKEN_MAPPER_ID,
    MAX_RESIDUAL,
    ZIGZAG_MAPPER_ID,
    HybridToken,
    HybridTokenMapper,
    ZigzagMapper,
)
from jpg_compress.utils.pixels import Cursor, iter_traversal
from tests.factories import (
    DEFAULT_SEED,
    build_causal_buffer,
    build_image,
    build_residual_stream,
    canonical_json_bytes,
    mutate_non_causal,
)

_METADATA_KEYS = frozenset(
    {
        "schema_version",
        "context_model_id",
        "context_model_config",
        "mapper_id",
        "backend_id",
        "bias_correction",
        "bias_parameters",
        "backend_metadata",
    }
)


class _RecordingBackend:
    def __init__(
        self,
        backend_id: str,
        mapper_id: str,
        *,
        metadata: bytes = b"stub-metadata",
        payload: bytes = b"stub-payload",
        decode_symbols: Iterable[int] = (),
        decode_bypass_values: Iterable[int] = (),
        start_decoder_error: Exception | None = None,
    ) -> None:
        self._backend_id = backend_id
        self._mapper_id = mapper_id
        self._metadata = metadata
        self._payload = payload
        self._decode_symbols = deque(decode_symbols)
        self._decode_bypass_values = deque(decode_bypass_values)
        self._start_decoder_error = start_decoder_error
        self.events: list[tuple[object, ...]] = []

    @property
    def backend_id(self) -> str:
        return self._backend_id

    @property
    def mapper_id(self) -> str:
        return self._mapper_id

    def start_encoder(self, context_count: int, alphabet_size: int) -> None:
        self.events.append(("start_encoder", context_count, alphabet_size))

    def encode_symbol(self, symbol: int, context: int) -> None:
        self.events.append(("encode_symbol", symbol, context))

    def encode_bypass(self, value: int, nbits: int) -> None:
        self.events.append(("encode_bypass", value, nbits))

    def finish(self) -> tuple[bytes, bytes]:
        self.events.append(("finish",))
        return self._metadata, self._payload

    def start_decoder(self, coder_metadata: bytes, payload: bytes) -> None:
        self.events.append(("start_decoder", coder_metadata, payload))
        if self._start_decoder_error is not None:
            raise self._start_decoder_error

    def decode_symbol(self, context: int) -> int:
        self.events.append(("decode_symbol", context))
        return self._decode_symbols.popleft()

    def decode_bypass(self, nbits: int) -> int:
        self.events.append(("decode_bypass", nbits))
        return self._decode_bypass_values.popleft()

    def encode_symbol_trusted(self, symbol: int, context: int) -> None:
        self.encode_symbol(symbol, context)

    def decode_symbol_trusted(self, context: int) -> int:
        return self.decode_symbol(context)


class _RecordingMapper:
    def __init__(
        self,
        mapper_id: str,
        encode: Callable[[int], object],
        decode: Callable[[int, int, int], int],
    ) -> None:
        self._mapper_id = mapper_id
        self._encode = encode
        self._decode = decode

    @property
    def mapper_id(self) -> str:
        return self._mapper_id

    def encode(self, residual: int) -> object:
        return self._encode(residual)

    def decode(self, symbol: int, sign: int = 0, mantissa: int = 0) -> int:
        return self._decode(symbol, sign, mantissa)


class _PublicOnlyMapper:
    def __init__(self, mapper: ZigzagMapper | HybridTokenMapper) -> None:
        self._mapper = mapper

    @property
    def mapper_id(self) -> str:
        return self._mapper.mapper_id

    def encode(self, residual: int) -> object:
        return self._mapper.encode(residual)

    def decode(self, symbol: int, sign: int = 0, mantissa: int = 0) -> int:
        if isinstance(self._mapper, ZigzagMapper):
            return self._mapper.decode(symbol)
        return self._mapper.decode(symbol, sign, mantissa)


class _PublicOnlyGolombRiceBackend:
    def __init__(self) -> None:
        self._backend = GolombRiceBackend()
        self.backend_id = self._backend.backend_id
        self.mapper_id = self._backend.mapper_id

    def start_encoder(self, context_count: int, alphabet_size: int) -> None:
        self._backend.start_encoder(context_count, alphabet_size)

    def encode_symbol(self, symbol: int, context: int) -> None:
        self._backend.encode_symbol(symbol, context)

    def encode_bypass(self, value: int, nbits: int) -> None:
        self._backend.encode_bypass(value, nbits)

    def finish(self) -> tuple[bytes, bytes]:
        return self._backend.finish()

    def start_decoder(self, coder_metadata: bytes, payload: bytes) -> None:
        self._backend.start_decoder(coder_metadata, payload)

    def decode_symbol(self, context: int) -> int:
        return self._backend.decode_symbol(context)

    def decode_bypass(self, nbits: int) -> int:
        return self._backend.decode_bypass(nbits)


class _PublicOnlyContextModel:
    def __init__(self, model: ContextModel) -> None:
        self._model = model

    @property
    def context_model_id(self) -> str:
        return self._model.context_model_id

    @property
    def context_count(self) -> int:
        return self._model.context_count

    @property
    def bias_correction_enabled(self) -> bool:
        return self._model.bias_correction_enabled

    def reset_bias(self) -> None:
        self._model.reset_bias()

    def context_at(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = 8,
    ) -> int:
        return self._model.context_at(buffer, cursor, bit_depth=bit_depth)

    def apply_bias(self, raw_residual: int, context: int) -> int:
        return self._model.apply_bias(raw_residual, context)

    def remove_bias(self, adjusted_residual: int, context: int) -> int:
        return self._model.remove_bias(adjusted_residual, context)

    def update_bias(self, raw_residual: int, context: int) -> None:
        self._model.update_bias(raw_residual, context)


class _BiasRecordingContextModel(ContextModel):
    def __init__(self, *, bias_correction: bool = False) -> None:
        super().__init__(bias_correction=bias_correction)
        self.bias_calls: list[tuple[str, int, int]] = []

    def apply_bias(self, raw_residual: int, context: int) -> int:
        self.bias_calls.append(("apply", raw_residual, context))
        return super().apply_bias(raw_residual, context)

    def remove_bias(self, adjusted_residual: int, context: int) -> int:
        self.bias_calls.append(("remove", adjusted_residual, context))
        return super().remove_bias(adjusted_residual, context)

    def update_bias(self, raw_residual: int, context: int) -> None:
        self.bias_calls.append(("update", raw_residual, context))
        super().update_bias(raw_residual, context)


class _ZeroTokenPayloadMapper(HybridTokenMapper):
    def decode(self, token: int, sign: int = 0, mantissa: int = 0) -> int:
        if token == 0:
            return super().decode(0, 1, 0)
        return super().decode(token, sign, mantissa)


class _StaticHybridMapper:
    mapper_id = HYBRID_TOKEN_MAPPER_ID

    def __init__(self, token: int, sign: int, mantissa: int) -> None:
        self._token = token
        self._sign = sign
        self._mantissa = mantissa

    def encode(self, _residual: int) -> HybridToken:
        return HybridToken(self._token, self._sign, self._mantissa)

    def decode(self, symbol: int, sign: int = 0, mantissa: int = 0) -> int:
        return HybridTokenMapper().decode(symbol, sign, mantissa)

    def encode_trusted(self, _residual: int) -> HybridToken:
        return HybridToken(self._token, self._sign, self._mantissa)

    def decode_trusted(self, symbol: int, sign: int = 0, mantissa: int = 0) -> int:
        return HybridTokenMapper().decode(symbol, sign, mantissa)


def _real_facade(*, bias_correction: bool | None = None) -> EntropyCoderFacade:
    enabled = bool(bias_correction)
    return EntropyCoderFacade(
        ZigzagMapper(),
        ContextModel(bias_correction=enabled),
        GolombRiceBackend(),
        bias_correction=bias_correction,
    )


def _stub_context_attrs(
    *,
    context_model_id: object = CONTEXT_MODEL_ID,
    context_count: object = 3,
    bias_correction_enabled: object = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        context_model_id=context_model_id,
        context_count=context_count,
        bias_correction_enabled=bias_correction_enabled,
        reset_bias=lambda: None,
    )


def _encode_facade(
    facade: EntropyCoderFacade,
    residuals: list[int],
    buffer: np.ndarray,
) -> tuple[bytes, bytes]:
    height, width = buffer.shape[0], buffer.shape[1]
    cursors = list(iter_traversal(height, width))
    assert len(residuals) == len(cursors)
    facade.begin_encoder()
    for (channel, row, col), residual in zip(cursors, residuals, strict=True):
        facade.encode_residual(residual, buffer, channel, row, col)
    payload = facade.finish()
    return payload, facade.export_coder_metadata()


def _decode_facade(
    facade: EntropyCoderFacade,
    payload: bytes,
    metadata: bytes,
    buffer: np.ndarray,
) -> list[int]:
    height, width = buffer.shape[0], buffer.shape[1]
    facade.start_decoder(payload, metadata)
    return [
        facade.decode_residual(buffer, channel, row, col)
        for channel, row, col in iter_traversal(height, width)
    ]


def _encode_facade_trusted(
    facade: EntropyCoderFacade,
    residuals: list[int],
    buffer: np.ndarray,
) -> tuple[bytes, bytes]:
    height, width = buffer.shape[0], buffer.shape[1]
    cursors = list(iter_traversal(height, width))
    facade.begin_encoder()
    for (channel, row, col), residual in zip(cursors, residuals, strict=True):
        facade.encode_residual_trusted(residual, buffer, channel, row, col)
    payload = facade.finish()
    return payload, facade.export_coder_metadata()


def _decode_facade_trusted(
    facade: EntropyCoderFacade,
    payload: bytes,
    metadata: bytes,
    buffer: np.ndarray,
) -> list[int]:
    height, width = buffer.shape[0], buffer.shape[1]
    facade.start_decoder(payload, metadata)
    return [
        facade.decode_residual_trusted(buffer, channel, row, col)
        for channel, row, col in iter_traversal(height, width)
    ]


def _parse_metadata(metadata: bytes) -> dict[str, object]:
    parsed = json.loads(metadata.decode("utf-8"))
    assert isinstance(parsed, dict)
    return {str(key): value for key, value in parsed.items()}


def _small_encoding() -> tuple[bytes, bytes]:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    return _encode_facade(_real_facade(), [3, 0, -1], buffer)


def _assert_metadata_characterization(metadata: bytes) -> None:
    parsed = _parse_metadata(metadata)
    assert set(parsed) == _METADATA_KEYS
    assert parsed["schema_version"] == CODER_METADATA_SCHEMA_VERSION == 1
    assert parsed["context_model_id"] == CONTEXT_MODEL_ID
    assert parsed["context_model_config"] == {"context_count": CONTEXT_COUNT}
    assert parsed["mapper_id"] == ZIGZAG_MAPPER_ID
    assert parsed["backend_id"] == GOLOMB_RICE_BACKEND_ID
    assert parsed["bias_correction"] is False
    assert parsed["bias_parameters"] == {"rescale_threshold": BIAS_RESCALE_THRESHOLD}
    backend_metadata = base64.b64decode(cast(str, parsed["backend_metadata"]), validate=True)
    assert backend_metadata == canonical_json_bytes(
        {
            "version": 1,
            "backend_id": GOLOMB_RICE_BACKEND_ID,
            "mapper_id": ZIGZAG_MAPPER_ID,
            "context_count": CONTEXT_COUNT,
            "alphabet_size": 2 * MAX_RESIDUAL + 1,
        }
    )
    assert metadata == canonical_json_bytes(parsed)


@pytest.mark.parametrize(
    (
        "mapper_id",
        "backend_id",
        "backend_mapper_id",
        "bias_enabled",
        "context_count",
        "expected_alphabet",
    ),
    [
        (
            ZIGZAG_MAPPER_ID,
            GOLOMB_RICE_BACKEND_ID,
            ZIGZAG_MAPPER_ID,
            False,
            5,
            2 * MAX_RESIDUAL + 1,
        ),
        (
            ZIGZAG_MAPPER_ID,
            GOLOMB_RICE_BACKEND_ID,
            ZIGZAG_MAPPER_ID,
            True,
            4,
            2 * (2 * MAX_RESIDUAL) + 1,
        ),
        (HYBRID_TOKEN_MAPPER_ID, RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID, False, 4, ALPHABET_SIZE),
        (HYBRID_TOKEN_MAPPER_ID, RANS_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID, False, 4, ALPHABET_SIZE),
    ],
    ids=["zigzag-golomb-rice", "zigzag-golomb-rice-bias", "hybrid-range", "hybrid-rans"],
)
def test_facade_accepts_compatible_components_and_starts_encoder_with_expected_alphabet_passes(
    mapper_id: str,
    backend_id: str,
    backend_mapper_id: str,
    bias_enabled: int,
    context_count: int,
    expected_alphabet: int,
) -> None:
    enabled = bool(bias_enabled)
    context = PublicContextModelAdapter(
        cast(
            ContextModel,
            _stub_context_attrs(context_count=context_count, bias_correction_enabled=enabled),
        )
    )
    mapper = PublicResidualMapperAdapter(cast(ResidualMapper, SimpleNamespace(mapper_id=mapper_id)))
    backend = _RecordingBackend(backend_id, backend_mapper_id)
    facade = EntropyCoderFacade(mapper, context, backend, bias_correction=enabled)
    facade.begin_encoder()
    assert backend.events[-1] == ("start_encoder", context_count, expected_alphabet)


@pytest.mark.parametrize(
    ("mapper_id", "backend_id", "backend_mapper_id", "message"),
    [
        (
            HYBRID_TOKEN_MAPPER_ID,
            GOLOMB_RICE_BACKEND_ID,
            ZIGZAG_MAPPER_ID,
            "Injected mapper 'hybrid_token' is incompatible with backend 'golomb_rice'",
        ),
        (
            ZIGZAG_MAPPER_ID,
            GOLOMB_RICE_BACKEND_ID,
            HYBRID_TOKEN_MAPPER_ID,
            "Entropy backend 'golomb_rice' requires mapper_id 'zigzag'",
        ),
    ],
    ids=["injected-mapper-incompatible", "backend-declares-wrong-mapper"],
)
def test_facade_rejects_incompatible_backend_mapper_composition_fails(
    mapper_id: str, backend_id: str, backend_mapper_id: str, message: str
) -> None:
    mapper = PublicResidualMapperAdapter(cast(ResidualMapper, SimpleNamespace(mapper_id=mapper_id)))
    backend = _RecordingBackend(backend_id, backend_mapper_id)
    context = PublicContextModelAdapter(cast(ContextModel, _stub_context_attrs()))
    with pytest.raises(ValueError, match=re.escape(message)):
        EntropyCoderFacade(mapper, context, backend)


def test_facade_rejects_invalid_component_ids_and_bias_configuration_fails() -> None:
    defaults = {
        "mapper": SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
        "backend": _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
        "context": _stub_context_attrs(),
    }
    component_cases = [
        (
            {"mapper": SimpleNamespace()},
            "Residual mapper is missing stable wire ID attribute 'mapper_id'",
        ),
        (
            {"mapper": SimpleNamespace(mapper_id="")},
            "Residual mapper mapper_id must be a non-empty stable wire ID string",
        ),
        ({"mapper": SimpleNamespace(mapper_id="bogus")}, "Unknown residual mapper ID 'bogus'"),
        (
            {"backend": SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID)},
            "Entropy backend is missing stable wire ID attribute 'backend_id'",
        ),
        (
            {"backend": SimpleNamespace(backend_id=GOLOMB_RICE_BACKEND_ID)},
            "Entropy backend is missing stable wire ID attribute 'mapper_id'",
        ),
        (
            {"backend": SimpleNamespace(backend_id="", mapper_id=ZIGZAG_MAPPER_ID)},
            "Entropy backend backend_id must be a non-empty stable wire ID string",
        ),
        (
            {"backend": SimpleNamespace(backend_id="bogus", mapper_id=ZIGZAG_MAPPER_ID)},
            "Unknown entropy backend ID 'bogus'",
        ),
        (
            {"backend": SimpleNamespace(backend_id="range", mapper_id="bogus")},
            "Entropy backend 'range' declares unknown mapper ID 'bogus'",
        ),
        (
            {"context": SimpleNamespace(context_count=3)},
            "Context model is missing stable wire ID attribute 'context_model_id'",
        ),
        (
            {"context": SimpleNamespace(context_model_id="", context_count=3)},
            "Context model context_model_id must be a non-empty stable wire ID string",
        ),
        (
            {"context": SimpleNamespace(context_model_id="bogus", context_count=3)},
            "Unknown context model ID 'bogus'",
        ),
        (
            {"context": SimpleNamespace(context_model_id=CONTEXT_MODEL_ID)},
            "Context model is missing positive integer context_count",
        ),
        (
            {"context": _stub_context_attrs(context_count=0)},
            "Context model context_count must be positive",
        ),
        (
            {"context": _stub_context_attrs(context_count=True)},
            "Context model context_count must be a positive integer",
        ),
        (
            {"context": _stub_context_attrs(context_count="27")},
            "Context model context_count must be a positive integer",
        ),
    ]
    for overrides, message in component_cases:
        values = {**defaults, **overrides}
        with pytest.raises(ValueError, match=re.escape(message)):
            EntropyCoderFacade(
                PublicResidualMapperAdapter(cast(ResidualMapper, values["mapper"])),
                PublicContextModelAdapter(cast(ContextModel, values["context"])),
                PublicEntropyBackendAdapter(cast(EntropyBackend, values["backend"])),
            )

    bias_cases = [
        (
            {
                "context_model_id": CONTEXT_MODEL_ID,
                "context_count": 3,
                "bias_correction_enabled": False,
            },
            True,
            ValueError,
            "does not match injected context model",
        ),
        (
            {
                "context_model_id": CONTEXT_MODEL_ID,
                "context_count": 3,
                "bias_correction_enabled": True,
            },
            False,
            ValueError,
            "does not match injected context model",
        ),
        (
            {
                "context_model_id": CONTEXT_MODEL_ID,
                "context_count": 3,
                "bias_correction_enabled": "yes",
            },
            None,
            ValueError,
            "bias_correction_enabled must be a boolean",
        ),
        (
            {
                "context_model_id": CONTEXT_MODEL_ID,
                "context_count": 3,
                "bias_correction_enabled": False,
            },
            1,
            TypeError,
            "bias_correction must be a boolean or None",
        ),
        (
            {
                "context_model_id": CONTEXT_MODEL_ID,
                "context_count": 3,
                "bias_correction_enabled": False,
            },
            "true",
            TypeError,
            "bias_correction must be a boolean or None",
        ),
    ]
    for attrs, bias_arg, error, message in bias_cases:
        with pytest.raises(error, match=re.escape(message)):
            EntropyCoderFacade(
                ZigzagMapper(),
                PublicContextModelAdapter(cast(ContextModel, SimpleNamespace(**attrs))),
                _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
                bias_correction=cast(bool | None, bias_arg),
            )


@pytest.mark.parametrize(
    ("model_flag", "bias_arg", "expected"),
    [
        (False, None, False),
        (False, False, False),
        (True, None, True),
        (True, True, True),
    ],
    ids=["default-disabled", "explicit-disabled", "default-enabled", "explicit-enabled"],
)
def test_facade_resolves_bias_correction_from_context_model_passes(
    model_flag: int, bias_arg: object, expected: int
) -> None:
    expected_flag = bool(expected)
    model_enabled = bool(model_flag)
    context = PublicContextModelAdapter(
        cast(
            ContextModel,
            _stub_context_attrs(
                context_count=CONTEXT_COUNT,
                bias_correction_enabled=model_enabled,
            ),
        )
    )
    backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    facade = EntropyCoderFacade(
        ZigzagMapper(), context, backend, bias_correction=cast(bool | None, bias_arg)
    )
    facade.begin_encoder()
    facade.finish()
    parsed = _parse_metadata(facade.export_coder_metadata())
    assert parsed["bias_correction"] is expected_flag
    expected_alphabet = 2 * (2 * MAX_RESIDUAL) + 1 if expected_flag else 2 * MAX_RESIDUAL + 1
    assert backend.events[0] == ("start_encoder", CONTEXT_COUNT, expected_alphabet)


@pytest.mark.parametrize(
    ("mapper_id", "residual", "expected_symbol", "expected_bypass"),
    [
        (ZIGZAG_MAPPER_ID, -255, 509, ()),
        (HYBRID_TOKEN_MAPPER_ID, 0, 0, ()),
        (HYBRID_TOKEN_MAPPER_ID, 3, 2, ((0, 1), (1, 1))),
        (HYBRID_TOKEN_MAPPER_ID, -255, 8, ((1, 1), (127, 7))),
    ],
    ids=[
        "zigzag-min-residual",
        "hybrid-zero",
        "hybrid-three",
        "hybrid-min-residual",
    ],
)
def test_facade_encodes_residual_through_injected_components_passes(
    mapper_id: str,
    residual: int,
    expected_symbol: int,
    expected_bypass: tuple[tuple[int, int], ...],
) -> None:
    buffer = build_image(height=3, width=4, seed=DEFAULT_SEED)
    cursor: Cursor = (1, 2, 3)
    expected_context = compute_context(buffer, cursor)
    mapper = ZigzagMapper() if mapper_id == ZIGZAG_MAPPER_ID else HybridTokenMapper()
    backend = _RecordingBackend(
        GOLOMB_RICE_BACKEND_ID if mapper_id == ZIGZAG_MAPPER_ID else RANGE_BACKEND_ID,
        mapper_id,
    )
    facade = EntropyCoderFacade(mapper, ContextModel(), backend)
    facade.begin_encoder()
    backend.events.clear()
    facade.encode_residual(residual, buffer, *cursor)
    assert backend.events == [
        ("encode_symbol", expected_symbol, expected_context),
        *[("encode_bypass", value, nbits) for value, nbits in expected_bypass],
    ]


@pytest.mark.parametrize(
    ("mapper_id", "decode_symbols", "bypass_values", "expected_residual"),
    [
        (ZIGZAG_MAPPER_ID, [5], [], -3),
        (HYBRID_TOKEN_MAPPER_ID, [0], [], 0),
        (HYBRID_TOKEN_MAPPER_ID, [1], [1], -1),
        (HYBRID_TOKEN_MAPPER_ID, [8], [0, 127], 255),
    ],
    ids=["zigzag", "hybrid-zero", "hybrid-negative-one", "hybrid-max"],
)
def test_facade_decodes_residual_through_injected_components_passes(
    mapper_id: str,
    decode_symbols: list[int],
    bypass_values: list[int],
    expected_residual: int,
) -> None:
    buffer = build_image(height=3, width=4, seed=DEFAULT_SEED)
    cursor: Cursor = (1, 2, 3)
    expected_context = compute_context(buffer, cursor)
    mapper = ZigzagMapper() if mapper_id == ZIGZAG_MAPPER_ID else HybridTokenMapper()
    backend = _RecordingBackend(
        GOLOMB_RICE_BACKEND_ID if mapper_id == ZIGZAG_MAPPER_ID else RANGE_BACKEND_ID,
        mapper_id,
        decode_symbols=decode_symbols,
        decode_bypass_values=bypass_values,
    )
    facade = EntropyCoderFacade(mapper, ContextModel(), backend)
    facade.begin_encoder()
    payload = facade.finish()
    metadata = facade.export_coder_metadata()
    facade.start_decoder(payload, metadata)
    backend.events.clear()
    residual = facade.decode_residual(buffer, *cursor)
    assert residual == expected_residual
    assert isinstance(residual, int)
    assert not isinstance(residual, bool)
    expected_events: list[tuple[object, ...]] = [("decode_symbol", expected_context)]
    if mapper_id == HYBRID_TOKEN_MAPPER_ID:
        if decode_symbols[0] == 0:
            expected_nbits: list[int] = []
        elif decode_symbols[0] == 1:
            expected_nbits = [1]
        elif decode_symbols[0] == 2:
            expected_nbits = [1, 1]
        else:
            expected_nbits = [1, 7]
        expected_events.extend(("decode_bypass", nbits) for nbits in expected_nbits)
    assert backend.events == expected_events


def test_facade_streaming_roundtrip_metadata_and_trusted_parity_passes() -> None:
    height, width = 4, 5
    actual = build_image(height=height, width=width, seed=DEFAULT_SEED)
    encoder_buffer = np.zeros_like(actual)
    decoder_buffer = np.zeros_like(actual)
    encoder = _real_facade()
    decoder = _real_facade()
    expected_residuals: list[int] = []
    encoder.begin_encoder()
    for channel, row, col in iter_traversal(height, width):
        value = int(actual[row, col, channel])
        residual = value - 128
        expected_residuals.append(residual)
        encoder.encode_residual(residual, encoder_buffer, channel, row, col)
        encoder_buffer[row, col, channel] = np.uint8(value)
    payload = encoder.finish()
    metadata = encoder.export_coder_metadata()
    decoder.start_decoder(payload, metadata)
    decoded_residuals: list[int] = []
    for channel, row, col in iter_traversal(height, width):
        residual = decoder.decode_residual(decoder_buffer, channel, row, col)
        decoded_residuals.append(residual)
        decoder_buffer[row, col, channel] = np.uint8(residual + 128)
    assert isinstance(encoder, EntropyCoder)
    assert decoded_residuals == expected_residuals
    assert all(
        isinstance(value, int) and not isinstance(value, bool) for value in decoded_residuals
    )
    np.testing.assert_array_equal(encoder_buffer, actual)
    np.testing.assert_array_equal(decoder_buffer, actual)

    repeat_payload, repeat_metadata = _encode_facade(_real_facade(), expected_residuals, actual)
    assert repeat_payload == payload
    assert repeat_metadata == metadata
    assert (
        _decode_facade(_real_facade(), repeat_payload, repeat_metadata, actual)
        == expected_residuals
    )

    _assert_metadata_characterization(metadata)

    for backend_id in (RANGE_BACKEND_ID, RANS_BACKEND_ID):
        backend_table = bytes(range(16))
        backend = _RecordingBackend(
            backend_id,
            HYBRID_TOKEN_MAPPER_ID,
            metadata=backend_table,
            payload=b"hybrid-payload",
        )
        facade = EntropyCoderFacade(HybridTokenMapper(), ContextModel(), backend)
        facade.begin_encoder()
        assert facade.finish() == b"hybrid-payload"
        hybrid_parsed = _parse_metadata(facade.export_coder_metadata())
        assert hybrid_parsed["mapper_id"] == HYBRID_TOKEN_MAPPER_ID
        assert hybrid_parsed["backend_id"] == backend_id
        assert hybrid_parsed["backend_metadata"] == base64.b64encode(backend_table).decode("ascii")
        assert base64.b64decode(hybrid_parsed["backend_metadata"], validate=True) == backend_table


def _expected_hybrid_encode_events(
    buffer: np.ndarray, tokens: list[HybridToken]
) -> list[tuple[object, ...]]:
    events: list[tuple[object, ...]] = []
    cursors = list(iter_traversal(buffer.shape[0], buffer.shape[1]))
    for cursor, token in zip(cursors, tokens, strict=True):
        events.append(("encode_symbol", token.token, compute_context(buffer, cursor)))
        if token.token != 0:
            events.append(("encode_bypass", token.sign, 1))
            if token.token > 1:
                events.append(("encode_bypass", token.mantissa, token.token - 1))
    return events


def _expected_hybrid_decode_events(
    buffer: np.ndarray, tokens: list[HybridToken]
) -> list[tuple[object, ...]]:
    events: list[tuple[object, ...]] = []
    cursors = list(iter_traversal(buffer.shape[0], buffer.shape[1]))
    for cursor, token in zip(cursors, tokens, strict=True):
        events.append(("decode_symbol", compute_context(buffer, cursor)))
        if token.token != 0:
            events.append(("decode_bypass", 1))
            if token.token > 1:
                events.append(("decode_bypass", token.token - 1))
    return events


def _hybrid_decode_streams(tokens: list[HybridToken]) -> tuple[list[int], list[int]]:
    symbols = [token.token for token in tokens]
    bypass_values: list[int] = []
    for token in tokens:
        if token.token == 0:
            continue
        bypass_values.append(token.sign)
        if token.token > 1:
            bypass_values.append(token.mantissa)
    return symbols, bypass_values


@pytest.mark.parametrize("case", ["zigzag", "zigzag-bias"], ids=["zigzag", "zigzag-bias"])
def test_facade_zigzag_trusted_paths_match_public_methods_and_explicit_adapters_passes(
    case: str,
) -> None:
    buffer = build_image(height=2, width=3, seed=DEFAULT_SEED)
    bias_correction = case == "zigzag-bias"
    residuals = [
        int(value)
        for value in build_residual_stream(
            shape=(18,), seed=DEFAULT_SEED, low=-MAX_RESIDUAL, high=MAX_RESIDUAL
        )
    ]
    trusted = EntropyCoderFacade(
        ZigzagMapper(),
        ContextModel(bias_correction=bias_correction),
        GolombRiceBackend(),
        bias_correction=bias_correction,
    )
    public = EntropyCoderFacade(
        ZigzagMapper(),
        ContextModel(bias_correction=bias_correction),
        GolombRiceBackend(),
        bias_correction=bias_correction,
    )
    adapted = EntropyCoderFacade(
        PublicResidualMapperAdapter(cast(ResidualMapper, _PublicOnlyMapper(ZigzagMapper()))),
        PublicContextModelAdapter(
            cast(
                ContextModel, _PublicOnlyContextModel(ContextModel(bias_correction=bias_correction))
            )
        ),
        PublicEntropyBackendAdapter(cast(EntropyBackend, _PublicOnlyGolombRiceBackend())),
        bias_correction=bias_correction,
    )
    public_result = _encode_facade(public, residuals, buffer)
    trusted_result = _encode_facade_trusted(trusted, residuals, buffer)
    adapted_result = _encode_facade_trusted(adapted, residuals, buffer)
    assert public_result == trusted_result == adapted_result
    assert _decode_facade(public, *public_result, buffer) == residuals
    assert _decode_facade_trusted(trusted, *trusted_result, buffer) == residuals
    assert _decode_facade_trusted(adapted, *adapted_result, buffer) == residuals


def test_facade_hybrid_trusted_paths_match_public_and_explicit_adapter_emissions_passes() -> None:
    buffer = build_image(height=2, width=3, seed=DEFAULT_SEED)
    residuals = [0, 1, -1, 3, -3, -255, 255, -128, 127, 2, -2, 4, -4, 64, -64, 5, -5, 0]
    mapper = HybridTokenMapper()
    tokens = [mapper.encode(residual) for residual in residuals]
    assert HybridToken(1, 0, 0) in tokens
    assert HybridToken(1, 1, 0) in tokens
    assert HybridToken(2, 1, 1) in tokens
    trusted_backend = _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID)
    public_backend = _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID)
    adapted_backend = _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID)
    trusted = EntropyCoderFacade(HybridTokenMapper(), ContextModel(), trusted_backend)
    public = EntropyCoderFacade(HybridTokenMapper(), ContextModel(), public_backend)
    adapted = EntropyCoderFacade(
        PublicResidualMapperAdapter(cast(ResidualMapper, _PublicOnlyMapper(HybridTokenMapper()))),
        PublicContextModelAdapter(cast(ContextModel, _PublicOnlyContextModel(ContextModel()))),
        PublicEntropyBackendAdapter(cast(EntropyBackend, adapted_backend)),
    )
    public_result = _encode_facade(public, residuals, buffer)
    trusted_result = _encode_facade_trusted(trusted, residuals, buffer)
    adapted_result = _encode_facade_trusted(adapted, residuals, buffer)
    assert public_result == trusted_result == adapted_result
    expected_encode = _expected_hybrid_encode_events(buffer, tokens)
    for backend in (trusted_backend, public_backend, adapted_backend):
        assert [
            event for event in backend.events if event[0] in {"encode_symbol", "encode_bypass"}
        ] == expected_encode

    decode_symbols, decode_bypass_values = _hybrid_decode_streams(tokens)
    decode_backends = [
        _RecordingBackend(
            RANGE_BACKEND_ID,
            HYBRID_TOKEN_MAPPER_ID,
            decode_symbols=list(decode_symbols),
            decode_bypass_values=list(decode_bypass_values),
        )
        for _ in range(3)
    ]
    public_decoder = EntropyCoderFacade(HybridTokenMapper(), ContextModel(), decode_backends[0])
    trusted_decoder = EntropyCoderFacade(HybridTokenMapper(), ContextModel(), decode_backends[1])
    adapted_decoder = EntropyCoderFacade(
        PublicResidualMapperAdapter(cast(ResidualMapper, _PublicOnlyMapper(HybridTokenMapper()))),
        PublicContextModelAdapter(cast(ContextModel, _PublicOnlyContextModel(ContextModel()))),
        PublicEntropyBackendAdapter(cast(EntropyBackend, decode_backends[2])),
    )
    assert _decode_facade(public_decoder, *public_result, buffer) == residuals
    assert _decode_facade_trusted(trusted_decoder, *trusted_result, buffer) == residuals
    assert _decode_facade_trusted(adapted_decoder, *adapted_result, buffer) == residuals
    expected_decode = _expected_hybrid_decode_events(buffer, tokens)
    for backend in decode_backends:
        assert [
            event for event in backend.events if event[0] in {"decode_symbol", "decode_bypass"}
        ] == expected_decode


def test_explicit_public_mapper_and_context_adapters_delegate_to_validated_methods_passes() -> None:
    zigzag = PublicResidualMapperAdapter(cast(ResidualMapper, _PublicOnlyMapper(ZigzagMapper())))
    assert isinstance(zigzag, TrustedResidualMapper)
    assert zigzag.mapper_id == ZIGZAG_MAPPER_ID
    assert zigzag.encode(-3) == zigzag.encode_trusted(-3) == 5
    assert zigzag.decode(5) == zigzag.decode_trusted(5) == -3

    hybrid = PublicResidualMapperAdapter(
        cast(ResidualMapper, _PublicOnlyMapper(HybridTokenMapper()))
    )
    assert hybrid.mapper_id == HYBRID_TOKEN_MAPPER_ID
    assert hybrid.encode(-255) == hybrid.encode_trusted(-255) == HybridToken(8, 1, 127)
    assert hybrid.decode(8, 1, 127) == hybrid.decode_trusted(8, 1, 127) == -255
    with pytest.raises(ValueError, match=r"Hybrid token residual must be in \[-255, 255\]"):
        hybrid.encode_trusted(1000)

    cursor: Cursor = (1, 2, 3)
    buffer = build_image(height=3, width=4, seed=DEFAULT_SEED)
    expected_context = compute_context(buffer, cursor)
    model = ContextModel(bias_correction=True)
    context = PublicContextModelAdapter(_PublicOnlyContextModel(model))
    assert isinstance(context, TrustedContextModel)
    assert context.context_model_id == CONTEXT_MODEL_ID
    assert context.context_count == CONTEXT_COUNT
    assert context.bias_correction_enabled is True
    assert context.context_at(buffer, cursor) == expected_context
    assert context.context_at_trusted(buffer, cursor) == expected_context
    context.update_bias(-10, expected_context)
    assert context.apply_bias(5, expected_context) == 15
    assert context.remove_bias(1, expected_context) == -9
    context.reset_bias()
    assert model.bias_count(expected_context) == 0
    assert model.bias_sum(expected_context) == 0
    with pytest.raises(ValueError, match=r"outside a 3x4 image"):
        context.context_at(buffer, (0, 3, 0))
    with pytest.raises(ValueError, match=r"outside a 3x4 image"):
        context.context_at_trusted(buffer, (0, 3, 0))


def test_explicit_public_backend_adapter_delegates_to_validated_methods_passes() -> None:
    backend = PublicEntropyBackendAdapter(cast(EntropyBackend, _PublicOnlyGolombRiceBackend()))
    assert isinstance(backend, TrustedEntropyBackend)
    assert backend.backend_id == GOLOMB_RICE_BACKEND_ID
    assert backend.mapper_id == ZIGZAG_MAPPER_ID
    backend.start_encoder(context_count=2, alphabet_size=16)
    backend.encode_symbol(3, 0)
    backend.encode_symbol_trusted(5, 1)
    with pytest.raises(ValueError, match=r"Symbol must be in \[0, 15\]"):
        backend.encode_symbol_trusted(16, 0)
    with pytest.raises(NotImplementedError, match="encode_bypass"):
        backend.encode_bypass(1, 1)
    metadata, payload = backend.finish()
    decoder = PublicEntropyBackendAdapter(cast(EntropyBackend, _PublicOnlyGolombRiceBackend()))
    decoder.start_decoder(metadata, payload)
    assert decoder.decode_symbol(0) == 3
    assert decoder.decode_symbol_trusted(1) == 5
    with pytest.raises(ValueError, match=r"Context ID must be in \[0, 1\]"):
        decoder.decode_symbol_trusted(2)
    with pytest.raises(NotImplementedError, match="decode_bypass"):
        decoder.decode_bypass(1)


def test_facade_rejects_unadapted_public_collaborators_fails() -> None:
    public_mapper = cast(
        TrustedResidualMapper,
        cast(ResidualMapper, _PublicOnlyMapper(ZigzagMapper())),
    )
    public_context = cast(
        TrustedContextModel,
        cast(ContextModel, _PublicOnlyContextModel(ContextModel())),
    )
    public_backend = cast(
        TrustedEntropyBackend,
        cast(EntropyBackend, _PublicOnlyGolombRiceBackend()),
    )
    with pytest.raises(TypeError, match="TrustedResidualMapper"):
        EntropyCoderFacade(public_mapper, ContextModel(), GolombRiceBackend())
    with pytest.raises(TypeError, match="TrustedContextModel"):
        EntropyCoderFacade(ZigzagMapper(), public_context, GolombRiceBackend())
    with pytest.raises(TypeError, match="TrustedEntropyBackend"):
        EntropyCoderFacade(ZigzagMapper(), ContextModel(), public_backend)


def test_facade_trusted_paths_reject_invalid_hybrid_components_and_inactive_modes_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    facade = _real_facade()
    with pytest.raises(RuntimeError, match="Entropy encoder is not active"):
        facade.encode_residual_trusted(0, buffer, 0, 0, 0)
    with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
        facade.decode_residual_trusted(buffer, 0, 0, 0)

    for mapper, message in (
        (_StaticHybridMapper(1, 2, 0), "Hybrid sign bit must be 0 or 1"),
        (_StaticHybridMapper(2, 0, 2), r"Hybrid mantissa for token 2 must be in \[0, 1\]"),
        (_StaticHybridMapper(9, 0, 0), r"Symbol must be in \[0, 8\]"),
    ):
        bad_facade = EntropyCoderFacade(
            mapper,
            ContextModel(),
            _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID),
        )
        bad_facade.begin_encoder()
        with pytest.raises(ValueError, match=message):
            bad_facade.encode_residual_trusted(1, buffer, 0, 0, 0)

    real_hybrid = EntropyCoderFacade(
        HybridTokenMapper(),
        ContextModel(),
        _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID),
    )
    real_hybrid.begin_encoder()
    with pytest.raises(ValueError, match=r"Hybrid token residual must be in \[-255, 255\]"):
        real_hybrid.encode_residual_trusted(1000, buffer, 0, 0, 0)

    backend = _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID, decode_symbols=[9])
    decoder = EntropyCoderFacade(HybridTokenMapper(), ContextModel(), backend)
    decoder.begin_encoder()
    payload = decoder.finish()
    metadata = decoder.export_coder_metadata()
    decoder.start_decoder(payload, metadata)
    with pytest.raises(ValueError, match=r"Hybrid token must be in \[0, 8\]"):
        decoder.decode_residual_trusted(buffer, 0, 0, 0)


def test_facade_bias_correction_roundtrip_reset_and_disabled_paths_passes() -> None:
    height, width = 10, 10
    buffer = np.full((height, width, 3), 128, dtype=np.uint8)
    residuals = [
        int(value)
        for value in build_residual_stream(
            shape=(height * width * 3,), seed=DEFAULT_SEED, low=-80, high=80
        )
    ]
    encoder_model = ContextModel(bias_correction=True)
    decoder_model = ContextModel(bias_correction=True)
    encoder = EntropyCoderFacade(ZigzagMapper(), encoder_model, GolombRiceBackend())
    decoder = EntropyCoderFacade(ZigzagMapper(), decoder_model, GolombRiceBackend())
    payload, metadata = _encode_facade(encoder, residuals, buffer)
    decoded = _decode_facade(decoder, payload, metadata, buffer)
    assert decoded == residuals
    assert _parse_metadata(metadata)["bias_correction"] is True
    assert encoder_model.bias_count(13) == 172
    assert decoder_model.bias_count(13) == 172
    for context in range(CONTEXT_COUNT):
        assert decoder_model.bias_sum(context) == encoder_model.bias_sum(context)
        assert decoder_model.bias_count(context) == encoder_model.bias_count(context)
        assert decoder_model.bias_estimate(context) == encoder_model.bias_estimate(context)
    disabled_payload, _ = _encode_facade(_real_facade(), residuals, buffer)
    assert payload != disabled_payload

    second_buffer = build_image(height=2, width=2, seed=DEFAULT_SEED + 7)
    second_residuals = [
        int(value) for value in build_residual_stream(shape=(12,), seed=DEFAULT_SEED + 7)
    ]
    encoder.begin_encoder()
    assert all(encoder_model.bias_count(context) == 0 for context in range(CONTEXT_COUNT))
    assert all(encoder_model.bias_sum(context) == 0 for context in range(CONTEXT_COUNT))
    for (channel, row, col), residual in zip(iter_traversal(2, 2), second_residuals, strict=True):
        encoder.encode_residual(residual, second_buffer, channel, row, col)
    second_payload, second_metadata = encoder.finish(), encoder.export_coder_metadata()
    fresh_model = ContextModel(bias_correction=True)
    fresh = EntropyCoderFacade(
        ZigzagMapper(), fresh_model, GolombRiceBackend(), bias_correction=True
    )
    fresh_payload, fresh_metadata = _encode_facade(fresh, second_residuals, second_buffer)
    assert second_payload == fresh_payload
    assert second_metadata == fresh_metadata
    decoder.start_decoder(second_payload, second_metadata)
    assert all(decoder_model.bias_count(context) == 0 for context in range(CONTEXT_COUNT))
    assert all(decoder_model.bias_sum(context) == 0 for context in range(CONTEXT_COUNT))
    decoded_second = [
        decoder.decode_residual(second_buffer, channel, row, col)
        for channel, row, col in iter_traversal(2, 2)
    ]
    assert decoded_second == second_residuals
    for context in range(CONTEXT_COUNT):
        assert decoder_model.bias_sum(context) == fresh_model.bias_sum(context)
        assert decoder_model.bias_count(context) == fresh_model.bias_count(context)
        assert decoder_model.bias_estimate(context) == fresh_model.bias_estimate(context)

    for bias_arg in (None, False):
        context_model = _BiasRecordingContextModel(bias_correction=False)
        backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
        facade = EntropyCoderFacade(
            ZigzagMapper(),
            context_model,
            backend,
            bias_correction=bias_arg,
        )
        facade.begin_encoder()
        backend.events.clear()
        for (channel, row, col), residual in zip(
            iter_traversal(2, 2), second_residuals, strict=True
        ):
            facade.encode_residual(residual, second_buffer, channel, row, col)
        symbols = [event[1] for event in backend.events if event[0] == "encode_symbol"]
        facade.finish()
        assert symbols == [ZigzagMapper().encode(residual) for residual in second_residuals]
        assert context_model.bias_calls == []
        assert _parse_metadata(facade.export_coder_metadata())["bias_correction"] is False


def test_facade_encoding_ignores_non_causal_values_and_contexts_match_planes_passes() -> None:
    cursor: Cursor = (1, 2, 3)
    buffer = build_causal_buffer(height=4, width=5, cursor=cursor, seed=DEFAULT_SEED, sentinel=250)
    mutated = mutate_non_causal(buffer, cursor)
    first_backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    first_facade = EntropyCoderFacade(ZigzagMapper(), ContextModel(), first_backend)
    first_facade.begin_encoder()
    first_backend.events.clear()
    first_facade.encode_residual(17, buffer, *cursor)
    second_backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    second_facade = EntropyCoderFacade(ZigzagMapper(), ContextModel(), second_backend)
    second_facade.begin_encoder()
    second_backend.events.clear()
    second_facade.encode_residual(17, mutated, *cursor)
    assert first_backend.events == second_backend.events
    assert compute_context(buffer, cursor) == compute_context(mutated, cursor)

    height, width = 4, 5
    plain = build_image(height=height, width=width, seed=DEFAULT_SEED)
    before = plain.copy()
    residuals = [
        int(value)
        for value in build_residual_stream(shape=(height * width * 3,), seed=DEFAULT_SEED)
    ]
    context_model = ContextModel()
    backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    facade = EntropyCoderFacade(ZigzagMapper(), context_model, backend)
    facade.begin_encoder()
    backend.events.clear()
    for (channel, row, col), residual in zip(iter_traversal(height, width), residuals, strict=True):
        facade.encode_residual(residual, plain, channel, row, col)
    streaming_contexts = [event[2] for event in backend.events if event[0] == "encode_symbol"]
    planes = [context_model.context_plane(plain, channel) for channel in range(3)]
    expected_contexts = [
        int(planes[channel][row, col]) for channel, row, col in iter_traversal(height, width)
    ]
    assert streaming_contexts == expected_contexts
    np.testing.assert_array_equal(plain, before)


@pytest.mark.parametrize(
    "case",
    ["malformed", "truncated", "invalid-fields", "non-bytes"],
    ids=["malformed", "truncated", "invalid-fields", "non-bytes"],
)
def test_start_decoder_rejects_malformed_invalid_and_non_bytes_metadata_fails(case: str) -> None:
    if case == "malformed":
        malformed = [
            (b"", "not valid JSON"),
            (b"{not-json", "not valid JSON"),
            (b"\xff\xfe", "not valid JSON"),
            (b"[]", "expected a JSON object"),
            (b'"text"', "expected a JSON object"),
            (b'{"schema_version":1,"schema_version":1}', "duplicate JSON key 'schema_version'"),
        ]
        for metadata, message in malformed:
            backend = _RecordingBackend(
                GOLOMB_RICE_BACKEND_ID,
                ZIGZAG_MAPPER_ID,
                start_decoder_error=AssertionError("backend must not start on invalid metadata"),
            )
            facade = EntropyCoderFacade(ZigzagMapper(), ContextModel(), backend)
            with pytest.raises(ValueError, match=re.escape(message)):
                facade.start_decoder(b"payload", metadata)
            assert backend.events == []
            buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
            with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
                facade.decode_residual(buffer, 0, 0, 0)
        return

    if case == "truncated":
        payload, metadata = _small_encoding()
        backend = _RecordingBackend(
            GOLOMB_RICE_BACKEND_ID,
            ZIGZAG_MAPPER_ID,
            start_decoder_error=AssertionError("backend must not start on invalid metadata"),
        )
        facade = EntropyCoderFacade(ZigzagMapper(), ContextModel(), backend)
        with pytest.raises(ValueError, match="not valid JSON"):
            facade.start_decoder(payload, metadata[:-1])
        assert backend.events == []
        with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
            facade.decode_residual(build_image(height=1, width=1, seed=DEFAULT_SEED), 0, 0, 0)
        return

    if case == "invalid-fields":
        payload, metadata = _small_encoding()

        def config_set(*, value: object) -> Callable[[dict[str, object]], None]:
            def mutate(parsed: dict[str, object]) -> None:
                config = cast(dict[str, object], parsed["context_model_config"])
                config["context_count"] = value

            return mutate

        cases: list[tuple[Callable[[dict[str, object]], object], str]] = [
            (
                lambda m: m.__setitem__("schema_version", 2),
                "Invalid entropy coder metadata: schema_version: Input should be less than or equal to 1",
            ),
            (
                lambda m: m.update({"schema_version": True}),
                "Invalid entropy coder metadata: schema_version: Input should be a valid integer",
            ),
            (
                lambda m: m.pop("backend_metadata"),
                "Invalid entropy coder metadata: backend_metadata: Field required",
            ),
            (
                lambda m: m.__setitem__("extra", 1),
                "Invalid entropy coder metadata: extra: Extra inputs are not permitted",
            ),
            (
                lambda m: m.__setitem__("context_model_id", "other"),
                "Invalid entropy coder metadata: context_model_id: Input should be 'shared_causal'",
            ),
            (
                lambda m: m.__setitem__("context_model_id", 3),
                (
                    "Invalid entropy coder metadata: context_model_id: "
                    "Value error, Wire enum ID must be a string or enum member; got int."
                ),
            ),
            (
                lambda m: m.__setitem__("context_model_config", "invalid"),
                "Input should be a valid dictionary or instance of ContextModelConfigSchema",
            ),
            (
                lambda m: m.__setitem__("context_model_config", {}),
                "context_model_config.context_count: Field required",
            ),
            (config_set(value=0), "Input should be greater than or equal to 1"),
            (config_set(value=True), "Input should be a valid integer"),
            (
                lambda m: m.__setitem__(
                    "context_model_config", {"context_count": CONTEXT_COUNT, "extra": 1}
                ),
                "Extra inputs are not permitted",
            ),
            (
                lambda m: m.__setitem__("mapper_id", "bogus"),
                "Invalid entropy coder metadata: mapper_id: Input should be 'zigzag' or 'hybrid_token'",
            ),
            (
                lambda m: m.__setitem__("backend_id", "bogus"),
                (
                    "Invalid entropy coder metadata: backend_id: "
                    "Input should be 'golomb_rice', 'range' or 'rans'"
                ),
            ),
            (
                lambda m: m.update({"backend_id": RANS_BACKEND_ID, "mapper_id": ZIGZAG_MAPPER_ID}),
                "incompatible with backend_id 'rans'",
            ),
            (
                lambda m: m.__setitem__("bias_correction", 1),
                "Invalid entropy coder metadata: bias_correction: Input should be a valid boolean",
            ),
            (
                lambda m: m.__setitem__("bias_parameters", "invalid"),
                "Input should be a valid dictionary or instance of BiasParametersSchema",
            ),
            (
                lambda m: m.__setitem__(
                    "bias_parameters", {"rescale_threshold": BIAS_RESCALE_THRESHOLD + 1}
                ),
                "Input should be less than or equal to 256",
            ),
            (
                lambda m: m.__setitem__(
                    "bias_parameters", {"rescale_threshold": BIAS_RESCALE_THRESHOLD, "extra": 1}
                ),
                "Extra inputs are not permitted",
            ),
            (lambda m: m.__setitem__("backend_metadata", 3), "Input should be a valid string"),
            (lambda m: m.__setitem__("backend_metadata", "***"), "not valid base64"),
            (lambda m: m.__setitem__("backend_metadata", "YR=="), "non-canonical base64"),
            (
                lambda m: m.__setitem__(
                    "backend_metadata", base64.b64encode(b"not-json").decode("ascii")
                ),
                "Invalid Golomb-Rice coder metadata",
            ),
        ]
        buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
        for mutator, message in cases:
            parsed = _parse_metadata(metadata)
            mutator(parsed)
            facade = _real_facade()
            with pytest.raises(ValueError, match=re.escape(message)):
                facade.start_decoder(payload, canonical_json_bytes(parsed))
            with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
                facade.decode_residual(buffer, 0, 0, 0)
        return

    facade = _real_facade()
    bad_inputs: list[tuple[object, object, type[Exception], str]] = [
        ("payload", b"{}", TypeError, "payload must be bytes"),
        (b"payload", "metadata", TypeError, "coder_metadata must be bytes"),
        (b"payload", None, TypeError, "coder_metadata must be bytes"),
        (b"payload", b"", ValueError, "not valid JSON"),
    ]
    for bad_payload, bad_metadata, error, message in bad_inputs:
        with pytest.raises(error, match=message):
            facade.start_decoder(cast(bytes, bad_payload), cast(bytes, bad_metadata))


def test_start_decoder_rejects_metadata_mismatched_with_injected_components_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    payload, metadata = _small_encoding()

    wrong_mapper = EntropyCoderFacade(
        HybridTokenMapper(),
        ContextModel(),
        _RecordingBackend(
            RANS_BACKEND_ID,
            HYBRID_TOKEN_MAPPER_ID,
            start_decoder_error=AssertionError("backend must not start on mismatched metadata"),
        ),
    )
    with pytest.raises(ValueError, match="mapper_id mismatch"):
        wrong_mapper.start_decoder(payload, metadata)
    with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
        wrong_mapper.decode_residual(buffer, 0, 0, 0)

    hybrid_backend = _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID)
    hybrid_facade = EntropyCoderFacade(HybridTokenMapper(), ContextModel(), hybrid_backend)
    hybrid_facade.begin_encoder()
    hybrid_payload, hybrid_metadata = hybrid_facade.finish(), hybrid_facade.export_coder_metadata()
    wrong_backend = EntropyCoderFacade(
        HybridTokenMapper(),
        ContextModel(),
        _RecordingBackend(
            RANS_BACKEND_ID,
            HYBRID_TOKEN_MAPPER_ID,
            start_decoder_error=AssertionError("backend must not start on mismatched metadata"),
        ),
    )
    with pytest.raises(ValueError, match="backend_id mismatch"):
        wrong_backend.start_decoder(hybrid_payload, hybrid_metadata)
    with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
        wrong_backend.decode_residual(buffer, 0, 0, 0)

    stub_context = PublicContextModelAdapter(
        cast(ContextModel, _stub_context_attrs(context_count=5))
    )
    stub_backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    stub_facade = EntropyCoderFacade(ZigzagMapper(), stub_context, stub_backend)
    stub_facade.begin_encoder()
    stub_payload, stub_metadata = stub_facade.finish(), stub_facade.export_coder_metadata()
    wrong_count = EntropyCoderFacade(
        ZigzagMapper(),
        ContextModel(),
        _RecordingBackend(
            GOLOMB_RICE_BACKEND_ID,
            ZIGZAG_MAPPER_ID,
            start_decoder_error=AssertionError("backend must not start on mismatched metadata"),
        ),
    )
    with pytest.raises(ValueError, match="context_count mismatch"):
        wrong_count.start_decoder(stub_payload, stub_metadata)
    with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
        wrong_count.decode_residual(buffer, 0, 0, 0)

    wrong_bias = EntropyCoderFacade(
        ZigzagMapper(),
        ContextModel(bias_correction=True),
        _RecordingBackend(
            GOLOMB_RICE_BACKEND_ID,
            ZIGZAG_MAPPER_ID,
            start_decoder_error=AssertionError("backend must not start on mismatched metadata"),
        ),
    )
    with pytest.raises(ValueError, match="bias_correction mismatch"):
        wrong_bias.start_decoder(payload, metadata)
    with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
        wrong_bias.decode_residual(buffer, 0, 0, 0)


def test_facade_encoder_and_decoder_lifecycle_misuse_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    facade = _real_facade()
    with pytest.raises(RuntimeError, match="Entropy encoder is not active"):
        facade.encode_residual(0, buffer, 0, 0, 0)
    with pytest.raises(RuntimeError, match="not active or already finished"):
        facade.finish()
    with pytest.raises(RuntimeError, match="metadata is unavailable"):
        facade.export_coder_metadata()
    facade.begin_encoder()
    with pytest.raises(RuntimeError, match="metadata is unavailable"):
        facade.export_coder_metadata()
    facade.encode_residual(0, buffer, 0, 0, 0)
    facade.finish()
    with pytest.raises(RuntimeError, match="not active or already finished"):
        facade.finish()
    with pytest.raises(RuntimeError, match="Entropy encoder is not active"):
        facade.encode_residual(0, buffer, 0, 0, 0)
    assert facade.export_coder_metadata()
    facade.begin_encoder()
    with pytest.raises(RuntimeError, match="metadata is unavailable"):
        facade.export_coder_metadata()

    payload, metadata = _small_encoding()
    decoder = _real_facade()
    with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
        decoder.decode_residual(buffer, 0, 0, 0)
    decoder.start_decoder(payload, metadata)
    assert isinstance(decoder.decode_residual(buffer, 0, 0, 0), int)
    with pytest.raises(RuntimeError, match="not active or already finished"):
        decoder.finish()
    with pytest.raises(RuntimeError, match="metadata is unavailable"):
        decoder.export_coder_metadata()


def test_encode_residual_rejects_invalid_types_ranges_and_mapper_tokens_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    for residual in (True, False, 1.5, "0", None):
        facade = _real_facade()
        facade.begin_encoder()
        with pytest.raises(TypeError, match="residual must be an integer"):
            facade.encode_residual(cast(int, residual), buffer, 0, 0, 0)

    facade = _real_facade()
    facade.begin_encoder()
    with pytest.raises(ValueError, match=r"Symbol must be in \[0, 510\]"):
        facade.encode_residual(1000, buffer, 0, 0, 0)

    hybrid = EntropyCoderFacade(
        HybridTokenMapper(),
        ContextModel(),
        _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID),
    )
    hybrid.begin_encoder()
    with pytest.raises(ValueError, match=r"Hybrid token residual must be in \[-255, 255\]"):
        hybrid.encode_residual(1000, buffer, 0, 0, 0)

    context_model = ContextModel(bias_correction=True)
    biased = EntropyCoderFacade(
        HybridTokenMapper(),
        context_model,
        _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID),
        bias_correction=True,
    )
    biased.begin_encoder()
    context_model.update_bias(-MAX_RESIDUAL, compute_context(buffer, (0, 0, 0)))
    with pytest.raises(
        ValueError, match=r"Hybrid token residual must be in \[-255, 255\]; got 510"
    ):
        biased.encode_residual(MAX_RESIDUAL, buffer, 0, 0, 0)

    mapper = _RecordingMapper(
        HYBRID_TOKEN_MAPPER_ID,
        lambda _residual: SimpleNamespace(token="1", sign=0, mantissa=0),
        lambda _token, _sign, _mantissa: 0,
    )
    backend = _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID)
    custom = EntropyCoderFacade(
        PublicResidualMapperAdapter(cast(ResidualMapper, mapper)),
        ContextModel(),
        backend,
    )
    custom.begin_encoder()
    backend.events.clear()
    with pytest.raises(TypeError, match="token must be an integer"):
        custom.encode_residual(1, buffer, 0, 0, 0)
    assert backend.events == []


def test_decode_residual_rejects_invalid_injected_backend_symbols_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    cases: list[tuple[ZigzagMapper | HybridTokenMapper, str, list[int], list[int], str]] = [
        (
            ZigzagMapper(),
            GOLOMB_RICE_BACKEND_ID,
            [-1],
            [],
            "Zigzag symbol must be non-negative",
        ),
        (
            HybridTokenMapper(),
            RANGE_BACKEND_ID,
            [9],
            [],
            r"Hybrid token must be in \[0, 8\]",
        ),
        (
            HybridTokenMapper(),
            RANGE_BACKEND_ID,
            [1],
            [2],
            "Hybrid sign bit must be 0 or 1",
        ),
        (
            HybridTokenMapper(),
            RANGE_BACKEND_ID,
            [2],
            [0, 2],
            r"Hybrid mantissa for token 2 must be in \[0, 1\]",
        ),
        (
            _ZeroTokenPayloadMapper(),
            RANGE_BACKEND_ID,
            [0],
            [],
            "Zero hybrid token must not carry sign or mantissa bits",
        ),
    ]
    for mapper, backend_id, decode_symbols, decode_bypass_values, message in cases:
        backend = _RecordingBackend(
            backend_id,
            mapper.mapper_id,
            decode_symbols=decode_symbols,
            decode_bypass_values=decode_bypass_values,
        )
        facade = EntropyCoderFacade(mapper, ContextModel(), backend)
        payload, metadata = _encode_facade(facade, [0, 0, 0], buffer)
        facade.start_decoder(payload, metadata)
        with pytest.raises(ValueError, match=message):
            facade.decode_residual(buffer, 0, 0, 0)
