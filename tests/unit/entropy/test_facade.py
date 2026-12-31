import base64
import json
import re
from collections import deque
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

from jpg_compress.entropy import EntropyBackend, EntropyCoder, EntropyCoderFacade, ResidualMapper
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
        self.encode_calls: list[int] = []
        self.decode_calls: list[tuple[int, int, int]] = []

    @property
    def mapper_id(self) -> str:
        return self._mapper_id

    def encode(self, residual: int) -> object:
        self.encode_calls.append(residual)
        return self._encode(residual)

    def decode(self, symbol: int, sign: int = 0, mantissa: int = 0) -> int:
        self.decode_calls.append((symbol, sign, mantissa))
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


class _RecordingContextModel(ContextModel):
    def __init__(self, *, bias_correction: bool = False) -> None:
        super().__init__(bias_correction=bias_correction)
        self.context_calls: list[tuple[np.ndarray, Cursor]] = []

    def context_at(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = 8,
    ) -> int:
        self.context_calls.append((buffer, cursor))
        return super().context_at(buffer, cursor, bit_depth=bit_depth)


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


def _zigzag_mapper() -> _RecordingMapper:
    mapper = ZigzagMapper()
    return _RecordingMapper(
        ZIGZAG_MAPPER_ID,
        mapper.encode,
        lambda symbol, _sign, _mantissa: mapper.decode(symbol),
    )


def _hybrid_mapper() -> _RecordingMapper:
    mapper = HybridTokenMapper()
    return _RecordingMapper(
        HYBRID_TOKEN_MAPPER_ID,
        mapper.encode,
        mapper.decode,
    )


class _ZeroTokenPayloadMapper(HybridTokenMapper):
    def decode(self, token: int, sign: int = 0, mantissa: int = 0) -> int:
        if token == 0:
            return super().decode(0, 1, 0)
        return super().decode(token, sign, mantissa)


def _real_facade(*, bias_correction: bool | None = None) -> EntropyCoderFacade:
    enabled = bool(bias_correction)
    return EntropyCoderFacade(
        ZigzagMapper(),
        ContextModel(bias_correction=enabled),
        GolombRiceBackend(),
        bias_correction=bias_correction,
    )


def _noop_reset_bias() -> None:
    return None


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
        reset_bias=_noop_reset_bias,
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


def _parse_metadata(metadata: bytes) -> dict[str, object]:
    parsed = json.loads(metadata.decode("utf-8"))
    assert isinstance(parsed, dict)
    return {str(key): value for key, value in parsed.items()}


def _small_encoding() -> tuple[bytes, bytes]:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    residuals = [3, 0, -1]
    return _encode_facade(_real_facade(), residuals, buffer)


def _with_mutated_non_causal(buffer: np.ndarray, cursor: Cursor) -> np.ndarray:
    cursor_channel, cursor_row, cursor_col = cursor
    mutated = buffer.copy()
    for channel in range(buffer.shape[2]):
        for row in range(buffer.shape[0]):
            for col in range(buffer.shape[1]):
                is_causal = channel < cursor_channel or (
                    channel == cursor_channel
                    and (row < cursor_row or (row == cursor_row and col < cursor_col))
                )
                if not is_causal:
                    mutated[row, col, channel] = np.uint8(int(mutated[row, col, channel]) ^ 0xFF)
    return mutated


def _set_schema_version(metadata: dict[str, object]) -> None:
    metadata["schema_version"] = 2


def _set_schema_version_bool(metadata: dict[str, object]) -> None:
    metadata["schema_version"] = True


def _remove_backend_metadata(metadata: dict[str, object]) -> None:
    del metadata["backend_metadata"]


def _add_extra_key(metadata: dict[str, object]) -> None:
    metadata["extra"] = 1


def _set_unknown_context_id(metadata: dict[str, object]) -> None:
    metadata["context_model_id"] = "other"


def _set_non_string_context_id(metadata: dict[str, object]) -> None:
    metadata["context_model_id"] = 3


def _set_context_config_string(metadata: dict[str, object]) -> None:
    metadata["context_model_config"] = "invalid"


def _set_context_config_missing_key(metadata: dict[str, object]) -> None:
    metadata["context_model_config"] = {}


def _set_context_count(value: object) -> Callable[[dict[str, object]], None]:
    def mutate(metadata: dict[str, object]) -> None:
        config = cast(dict[str, object], metadata["context_model_config"])
        config["context_count"] = value

    return mutate


def _set_true_context_count(metadata: dict[str, object]) -> None:
    config = cast(dict[str, object], metadata["context_model_config"])
    config["context_count"] = True


def _set_context_config_extra_key(metadata: dict[str, object]) -> None:
    metadata["context_model_config"] = {"context_count": CONTEXT_COUNT, "extra": 1}


def _set_unknown_mapper_id(metadata: dict[str, object]) -> None:
    metadata["mapper_id"] = "bogus"


def _set_unknown_backend_id(metadata: dict[str, object]) -> None:
    metadata["backend_id"] = "bogus"


def _set_incompatible_ids(metadata: dict[str, object]) -> None:
    metadata["backend_id"] = RANS_BACKEND_ID
    metadata["mapper_id"] = ZIGZAG_MAPPER_ID


def _set_non_bool_bias_flag(metadata: dict[str, object]) -> None:
    metadata["bias_correction"] = 1


def _set_bias_parameters_string(metadata: dict[str, object]) -> None:
    metadata["bias_parameters"] = "invalid"


def _set_bias_threshold(metadata: dict[str, object]) -> None:
    metadata["bias_parameters"] = {"rescale_threshold": BIAS_RESCALE_THRESHOLD + 1}


def _set_bias_parameters_extra_key(metadata: dict[str, object]) -> None:
    metadata["bias_parameters"] = {
        "rescale_threshold": BIAS_RESCALE_THRESHOLD,
        "extra": 1,
    }


def _set_non_string_backend_metadata(metadata: dict[str, object]) -> None:
    metadata["backend_metadata"] = 3


def _set_invalid_base64(metadata: dict[str, object]) -> None:
    metadata["backend_metadata"] = "***"


def _set_non_canonical_base64(metadata: dict[str, object]) -> None:
    metadata["backend_metadata"] = "YR=="


def _set_corrupt_backend_metadata(metadata: dict[str, object]) -> None:
    metadata["backend_metadata"] = base64.b64encode(b"not-json").decode("ascii")


def test_facade_accepts_injected_components_and_begin_encoder_uses_counts_passes() -> None:
    context = cast(ContextModel, _stub_context_attrs(context_count=5))
    mapper = cast(ResidualMapper, SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID))
    backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)

    facade = EntropyCoderFacade(mapper, context, backend)
    facade.begin_encoder()

    assert backend.events[-1] == ("start_encoder", 5, 2 * MAX_RESIDUAL + 1)


@pytest.mark.parametrize(
    ("mapper_id", "backend_id", "backend_mapper_id", "bias_enabled", "expected_alphabet"),
    [
        (
            ZIGZAG_MAPPER_ID,
            GOLOMB_RICE_BACKEND_ID,
            ZIGZAG_MAPPER_ID,
            False,
            2 * MAX_RESIDUAL + 1,
        ),
        (
            ZIGZAG_MAPPER_ID,
            GOLOMB_RICE_BACKEND_ID,
            ZIGZAG_MAPPER_ID,
            True,
            2 * (2 * MAX_RESIDUAL) + 1,
        ),
        (
            HYBRID_TOKEN_MAPPER_ID,
            RANGE_BACKEND_ID,
            HYBRID_TOKEN_MAPPER_ID,
            False,
            ALPHABET_SIZE,
        ),
        (
            HYBRID_TOKEN_MAPPER_ID,
            RANS_BACKEND_ID,
            HYBRID_TOKEN_MAPPER_ID,
            False,
            ALPHABET_SIZE,
        ),
    ],
    ids=[
        "zigzag-golomb-rice",
        "zigzag-golomb-rice-bias",
        "hybrid-range",
        "hybrid-rans",
    ],
)
def test_facade_accepts_compatible_component_composition_passes(
    mapper_id: str,
    backend_id: str,
    backend_mapper_id: str,
    bias_enabled: int,
    expected_alphabet: int,
) -> None:
    enabled = bool(bias_enabled)
    context = cast(
        ContextModel,
        _stub_context_attrs(
            context_count=4,
            bias_correction_enabled=enabled,
        ),
    )
    mapper = cast(ResidualMapper, SimpleNamespace(mapper_id=mapper_id))
    backend = _RecordingBackend(backend_id, backend_mapper_id)

    facade = EntropyCoderFacade(
        mapper,
        context,
        backend,
        bias_correction=enabled,
    )
    facade.begin_encoder()

    assert backend.events[-1] == ("start_encoder", 4, expected_alphabet)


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
        (
            ZIGZAG_MAPPER_ID,
            RANGE_BACKEND_ID,
            HYBRID_TOKEN_MAPPER_ID,
            "Injected mapper 'zigzag' is incompatible with backend 'range'",
        ),
        (
            ZIGZAG_MAPPER_ID,
            RANGE_BACKEND_ID,
            ZIGZAG_MAPPER_ID,
            "Entropy backend 'range' requires mapper_id 'hybrid_token'",
        ),
        (
            ZIGZAG_MAPPER_ID,
            RANS_BACKEND_ID,
            HYBRID_TOKEN_MAPPER_ID,
            "Injected mapper 'zigzag' is incompatible with backend 'rans'",
        ),
        (
            HYBRID_TOKEN_MAPPER_ID,
            RANS_BACKEND_ID,
            ZIGZAG_MAPPER_ID,
            "Entropy backend 'rans' requires mapper_id 'hybrid_token'",
        ),
    ],
    ids=[
        "zigzag-mapper-golomb",
        "backend-declares-hybrid-for-golomb",
        "zigzag-mapper-range",
        "range-declares-zigzag",
        "zigzag-mapper-rans",
        "rans-declares-zigzag",
    ],
)
def test_facade_rejects_incompatible_backend_mapper_composition_fails(
    mapper_id: str,
    backend_id: str,
    backend_mapper_id: str,
    message: str,
) -> None:
    mapper = cast(ResidualMapper, SimpleNamespace(mapper_id=mapper_id))
    backend = _RecordingBackend(backend_id, backend_mapper_id)
    context = cast(ContextModel, _stub_context_attrs())

    with pytest.raises(ValueError, match=re.escape(message)):
        EntropyCoderFacade(mapper, context, backend)


@pytest.mark.parametrize(
    ("mapper", "backend", "context", "message"),
    [
        (
            SimpleNamespace(),
            _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
            _stub_context_attrs(),
            "Residual mapper is missing stable wire ID attribute 'mapper_id'",
        ),
        (
            SimpleNamespace(mapper_id=""),
            _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
            _stub_context_attrs(),
            "Residual mapper mapper_id must be a non-empty stable wire ID string",
        ),
        (
            SimpleNamespace(mapper_id="bogus"),
            _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
            _stub_context_attrs(),
            "Unknown residual mapper ID 'bogus'",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            _stub_context_attrs(),
            "Entropy backend is missing stable wire ID attribute 'backend_id'",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            SimpleNamespace(backend_id=GOLOMB_RICE_BACKEND_ID),
            _stub_context_attrs(),
            "Entropy backend is missing stable wire ID attribute 'mapper_id'",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            SimpleNamespace(backend_id="", mapper_id=ZIGZAG_MAPPER_ID),
            _stub_context_attrs(),
            "Entropy backend backend_id must be a non-empty stable wire ID string",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            SimpleNamespace(backend_id="bogus", mapper_id=ZIGZAG_MAPPER_ID),
            _stub_context_attrs(),
            "Unknown entropy backend ID 'bogus'",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            SimpleNamespace(backend_id="range", mapper_id="bogus"),
            _stub_context_attrs(),
            "Entropy backend 'range' declares unknown mapper ID 'bogus'",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
            SimpleNamespace(context_count=3),
            "Context model is missing stable wire ID attribute 'context_model_id'",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
            SimpleNamespace(context_model_id="", context_count=3),
            "Context model context_model_id must be a non-empty stable wire ID string",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
            SimpleNamespace(context_model_id="bogus", context_count=3),
            "Unknown context model ID 'bogus'",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
            SimpleNamespace(context_model_id=CONTEXT_MODEL_ID),
            "Context model is missing positive integer context_count",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
            _stub_context_attrs(context_count=0),
            "Context model context_count must be positive",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
            _stub_context_attrs(context_count=True),
            "Context model context_count must be a positive integer",
        ),
        (
            SimpleNamespace(mapper_id=ZIGZAG_MAPPER_ID),
            _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID),
            _stub_context_attrs(context_count="27"),
            "Context model context_count must be a positive integer",
        ),
    ],
    ids=[
        "missing-mapper-id",
        "empty-mapper-id",
        "unknown-mapper-id",
        "missing-backend-id",
        "missing-backend-mapper-id",
        "empty-backend-id",
        "unknown-backend-id",
        "unknown-backend-mapper-id",
        "missing-context-id",
        "empty-context-id",
        "unknown-context-id",
        "missing-context-count",
        "zero-context-count",
        "bool-context-count",
        "string-context-count",
    ],
)
def test_facade_rejects_missing_or_invalid_component_ids_fails(
    mapper: object,
    backend: object,
    context: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        EntropyCoderFacade(
            cast(ResidualMapper, mapper),
            cast(ContextModel, context),
            cast(EntropyBackend, backend),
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
    model_flag: int,
    bias_arg: object,
    expected: int,
) -> None:
    expected_flag = bool(expected)
    context = cast(
        ContextModel,
        _stub_context_attrs(
            context_count=CONTEXT_COUNT,
            bias_correction_enabled=bool(model_flag),
        ),
    )
    backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)

    facade = EntropyCoderFacade(
        ZigzagMapper(),
        context,
        backend,
        bias_correction=cast(bool | None, bias_arg),
    )
    facade.begin_encoder()
    facade.finish()
    parsed = _parse_metadata(facade.export_coder_metadata())

    assert parsed["bias_correction"] is expected_flag
    expected_alphabet = 2 * (2 * MAX_RESIDUAL) + 1 if expected_flag else 2 * MAX_RESIDUAL + 1
    assert backend.events[0] == ("start_encoder", CONTEXT_COUNT, expected_alphabet)


@pytest.mark.parametrize(
    ("context_attrs", "bias_arg", "error", "message"),
    [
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
            {"context_model_id": CONTEXT_MODEL_ID, "context_count": 3},
            True,
            ValueError,
            "requires an injected context model exposing bias_correction_enabled",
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
    ],
    ids=[
        "enable-when-model-disabled",
        "disable-when-model-enabled",
        "enable-without-model-flag",
        "non-bool-model-flag",
        "int-bias-arg",
        "string-bias-arg",
    ],
)
def test_facade_rejects_invalid_bias_correction_configuration_fails(
    context_attrs: dict[str, object],
    bias_arg: object,
    error: type[Exception],
    message: str,
) -> None:
    context = cast(ContextModel, SimpleNamespace(**context_attrs))
    backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)

    with pytest.raises(error, match=re.escape(message)):
        EntropyCoderFacade(
            ZigzagMapper(),
            context,
            backend,
            bias_correction=cast(bool | None, bias_arg),
        )


@pytest.mark.parametrize(
    ("residual", "expected_symbol"),
    [(0, 0), (-1, 1), (5, 10), (-255, 509), (255, 510)],
    ids=["zero", "minus-one", "positive-five", "min-residual", "max-residual"],
)
def test_zigzag_facade_maps_residual_through_injected_components_passes(
    residual: int,
    expected_symbol: int,
) -> None:
    buffer = build_image(height=3, width=4, seed=DEFAULT_SEED)
    cursor: Cursor = (1, 2, 3)
    expected_context = compute_context(buffer, cursor)
    mapper = _zigzag_mapper()
    context = _RecordingContextModel()
    backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    facade = EntropyCoderFacade(mapper, context, backend)
    facade.begin_encoder()
    backend.events.clear()

    facade.encode_residual(residual, buffer, *cursor)

    assert len(context.context_calls) == 1
    recorded_buffer, recorded_cursor = context.context_calls[0]
    assert recorded_buffer is buffer
    assert recorded_cursor == cursor
    assert mapper.encode_calls == [residual]
    assert backend.events == [("encode_symbol", expected_symbol, expected_context)]


@pytest.mark.parametrize(
    ("residual", "expected_token", "expected_bypass_calls"),
    [
        (0, 0, []),
        (1, 1, [(0, 1)]),
        (-1, 1, [(1, 1)]),
        (2, 2, [(0, 1), (0, 1)]),
        (-3, 2, [(1, 1), (1, 1)]),
        (255, 8, [(0, 1), (127, 7)]),
        (-255, 8, [(1, 1), (127, 7)]),
    ],
    ids=[
        "zero",
        "positive-one",
        "negative-one",
        "positive-two",
        "negative-three",
        "max-residual",
        "min-residual",
    ],
)
def test_hybrid_facade_emits_token_sign_and_mantissa_in_order_passes(
    residual: int,
    expected_token: int,
    expected_bypass_calls: list[tuple[int, int]],
) -> None:
    buffer = build_image(height=3, width=4, seed=DEFAULT_SEED)
    cursor: Cursor = (1, 2, 3)
    expected_context = compute_context(buffer, cursor)
    mapper = _hybrid_mapper()
    context = _RecordingContextModel()
    backend = _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID)
    facade = EntropyCoderFacade(mapper, context, backend)
    facade.begin_encoder()
    backend.events.clear()

    facade.encode_residual(residual, buffer, *cursor)

    assert mapper.encode_calls == [residual]
    assert backend.events == [
        ("encode_symbol", expected_token, expected_context),
        *[("encode_bypass", value, nbits) for value, nbits in expected_bypass_calls],
    ]


@pytest.mark.parametrize(
    ("token", "bypass_values", "bypass_nbits", "expected_residual", "expected_decode_call"),
    [
        (0, [], [], 0, (0, 0, 0)),
        (1, [0], [1], 1, (1, 0, 0)),
        (1, [1], [1], -1, (1, 1, 0)),
        (2, [1, 1], [1, 1], -3, (2, 1, 1)),
        (8, [0, 127], [1, 7], 255, (8, 0, 127)),
    ],
    ids=["zero", "positive-one", "negative-one", "negative-three", "max-positive"],
)
def test_hybrid_facade_decodes_symbol_sign_and_mantissa_in_order_passes(
    token: int,
    bypass_values: list[int],
    bypass_nbits: list[int],
    expected_residual: int,
    expected_decode_call: tuple[int, int, int],
) -> None:
    buffer = build_image(height=3, width=4, seed=DEFAULT_SEED)
    cursor: Cursor = (1, 2, 3)
    expected_context = compute_context(buffer, cursor)
    mapper = _hybrid_mapper()
    context = _RecordingContextModel()
    backend = _RecordingBackend(
        RANGE_BACKEND_ID,
        HYBRID_TOKEN_MAPPER_ID,
        decode_symbols=[token],
        decode_bypass_values=bypass_values,
    )
    facade = EntropyCoderFacade(mapper, context, backend)
    payload, metadata = _encode_facade(
        facade,
        [int(value) for value in build_residual_stream(shape=(36,), seed=DEFAULT_SEED)],
        buffer,
    )
    backend.events.clear()
    context.context_calls.clear()

    facade.start_decoder(payload, metadata)
    backend.events.clear()
    residual = facade.decode_residual(buffer, *cursor)

    assert residual == expected_residual
    assert isinstance(residual, int)
    assert not isinstance(residual, bool)
    assert mapper.decode_calls == [expected_decode_call]
    assert backend.events == [
        ("decode_symbol", expected_context),
        *[("decode_bypass", nbits) for nbits in bypass_nbits],
    ]


def test_zigzag_facade_decodes_through_injected_components_passes() -> None:
    buffer = build_image(height=3, width=4, seed=DEFAULT_SEED)
    cursor: Cursor = (1, 2, 3)
    expected_context = compute_context(buffer, cursor)
    mapper = _zigzag_mapper()
    context = _RecordingContextModel()
    backend = _RecordingBackend(
        GOLOMB_RICE_BACKEND_ID,
        ZIGZAG_MAPPER_ID,
        decode_symbols=[5],
    )
    facade = EntropyCoderFacade(mapper, context, backend)
    payload, metadata = _encode_facade(
        facade,
        [int(value) for value in build_residual_stream(shape=(36,), seed=DEFAULT_SEED)],
        buffer,
    )
    context.context_calls.clear()

    facade.start_decoder(payload, metadata)
    backend.events.clear()
    residual = facade.decode_residual(buffer, *cursor)

    assert residual == -3
    assert isinstance(residual, int)
    assert not isinstance(residual, bool)
    assert mapper.decode_calls == [(5, 0, 0)]
    assert backend.events == [("decode_symbol", expected_context)]


def test_facade_encoding_ignores_non_causal_sentinel_values_passes() -> None:
    cursor: Cursor = (1, 2, 3)
    buffer = build_causal_buffer(
        height=4,
        width=5,
        cursor=cursor,
        seed=DEFAULT_SEED,
        sentinel=250,
    )
    mutated = _with_mutated_non_causal(buffer, cursor)
    context = _RecordingContextModel()
    backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    facade = EntropyCoderFacade(_zigzag_mapper(), context, backend)
    facade.begin_encoder()
    backend.events.clear()

    facade.encode_residual(17, buffer, *cursor)
    first_events = list(backend.events)
    recorded_buffer, recorded_cursor = context.context_calls[-1]

    mutated_context = _RecordingContextModel()
    mutated_backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    mutated_facade = EntropyCoderFacade(
        _zigzag_mapper(),
        mutated_context,
        mutated_backend,
    )
    mutated_facade.begin_encoder()
    mutated_backend.events.clear()
    mutated_facade.encode_residual(17, mutated, *cursor)

    assert recorded_buffer is buffer
    assert recorded_cursor == cursor
    assert mutated_context.context_calls[0][0] is mutated
    assert mutated_context.context_calls[0][1] == cursor
    assert first_events == mutated_backend.events
    assert compute_context(buffer, cursor) == compute_context(mutated, cursor)


def test_streaming_roundtrip_with_real_components_is_exact_and_deterministic_passes() -> None:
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

    contexts = {
        int(ContextModel().context_plane(actual, channel)[row, col])
        for channel, row, col in iter_traversal(height, width)
    }

    assert len(contexts) > 1
    assert payload

    repeat_encoder = _real_facade()
    repeat_payload, repeat_metadata = _encode_facade(
        repeat_encoder,
        expected_residuals,
        actual,
    )
    repeat_decoded = _decode_facade(
        _real_facade(),
        repeat_payload,
        repeat_metadata,
        actual,
    )

    assert repeat_payload == payload
    assert repeat_metadata == metadata
    assert repeat_decoded == expected_residuals


def test_representative_residuals_roundtrip_through_golomb_rice_zigzag_passes() -> None:
    buffer = build_image(height=1, width=3, seed=DEFAULT_SEED)
    residuals = [0, -1, 1, -255, 255, -128, 127, -2, 2]
    encoder = _real_facade()

    payload, metadata = _encode_facade(encoder, residuals, buffer)
    decoded = _decode_facade(_real_facade(), payload, metadata, buffer)

    assert decoded == residuals


@pytest.mark.parametrize("bias_enabled", [0, 1], ids=["plain", "bias"])
def test_facade_trusted_mapper_and_backend_paths_match_public_paths_passes(
    bias_enabled: int,
) -> None:
    bias_correction = bool(bias_enabled)
    buffer = build_image(height=4, width=4, seed=DEFAULT_SEED)
    residuals = [
        int(value)
        for value in build_residual_stream(
            shape=(buffer.shape[0] * buffer.shape[1] * 3,),
            seed=DEFAULT_SEED,
            low=-MAX_RESIDUAL,
            high=MAX_RESIDUAL,
        )
    ]
    trusted = EntropyCoderFacade(
        ZigzagMapper(),
        ContextModel(bias_correction=bias_correction),
        GolombRiceBackend(),
        bias_correction=bias_correction,
    )
    public = EntropyCoderFacade(
        _PublicOnlyMapper(ZigzagMapper()),
        ContextModel(bias_correction=bias_correction),
        _PublicOnlyGolombRiceBackend(),
        bias_correction=bias_correction,
    )

    trusted_payload, trusted_metadata = _encode_facade(trusted, residuals, buffer)
    public_payload, public_metadata = _encode_facade(public, residuals, buffer)

    assert (trusted_payload, trusted_metadata) == (public_payload, public_metadata)
    assert _decode_facade(trusted, trusted_payload, trusted_metadata, buffer) == residuals
    assert _decode_facade(public, public_payload, public_metadata, buffer) == residuals


def test_facade_trusted_hybrid_mapper_path_matches_public_methods_passes() -> None:
    buffer = build_image(height=2, width=3, seed=DEFAULT_SEED)
    residuals = [
        int(value)
        for value in build_residual_stream(
            shape=(buffer.shape[0] * buffer.shape[1] * 3,),
            seed=DEFAULT_SEED,
            low=-MAX_RESIDUAL,
            high=MAX_RESIDUAL,
        )
    ]
    tokens = [HybridTokenMapper().encode(residual) for residual in residuals]
    decode_symbols = [token.token for token in tokens]
    decode_bypass_values: list[int] = []
    for token in tokens:
        if token.token == 0:
            continue
        decode_bypass_values.append(token.sign)
        if token.token > 1:
            decode_bypass_values.append(token.mantissa)

    trusted_backend = _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID)
    public_backend = _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID)
    trusted = EntropyCoderFacade(HybridTokenMapper(), ContextModel(), trusted_backend)
    public = EntropyCoderFacade(
        _PublicOnlyMapper(HybridTokenMapper()),
        ContextModel(),
        public_backend,
    )

    trusted_payload, trusted_metadata = _encode_facade(trusted, residuals, buffer)
    public_payload, public_metadata = _encode_facade(public, residuals, buffer)

    assert (trusted_payload, trusted_metadata) == (public_payload, public_metadata)
    assert trusted_backend.events == public_backend.events

    trusted_decode_backend = _RecordingBackend(
        RANGE_BACKEND_ID,
        HYBRID_TOKEN_MAPPER_ID,
        decode_symbols=decode_symbols,
        decode_bypass_values=decode_bypass_values,
    )
    public_decode_backend = _RecordingBackend(
        RANGE_BACKEND_ID,
        HYBRID_TOKEN_MAPPER_ID,
        decode_symbols=decode_symbols,
        decode_bypass_values=decode_bypass_values,
    )
    trusted_decoder = EntropyCoderFacade(
        HybridTokenMapper(),
        ContextModel(),
        trusted_decode_backend,
    )
    public_decoder = EntropyCoderFacade(
        _PublicOnlyMapper(HybridTokenMapper()),
        ContextModel(),
        public_decode_backend,
    )

    assert _decode_facade(trusted_decoder, trusted_payload, trusted_metadata, buffer) == residuals
    assert _decode_facade(public_decoder, public_payload, public_metadata, buffer) == residuals
    assert trusted_decode_backend.events == public_decode_backend.events


def test_batch_context_plane_equals_facade_streaming_contexts_passes() -> None:
    height, width = 4, 5
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)
    before = buffer.copy()
    residuals = [
        int(value)
        for value in build_residual_stream(shape=(height * width * 3,), seed=DEFAULT_SEED)
    ]
    context_model = ContextModel()
    backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    facade = EntropyCoderFacade(ZigzagMapper(), context_model, backend)
    facade.begin_encoder()
    backend.events.clear()

    for (channel, row, col), residual in zip(
        iter_traversal(height, width),
        residuals,
        strict=True,
    ):
        facade.encode_residual(residual, buffer, channel, row, col)

    streaming_contexts = [event[2] for event in backend.events if event[0] == "encode_symbol"]
    planes = [context_model.context_plane(buffer, channel) for channel in range(3)]
    expected_contexts = [
        int(planes[channel][row, col]) for channel, row, col in iter_traversal(height, width)
    ]

    assert streaming_contexts == expected_contexts
    np.testing.assert_array_equal(buffer, before)


@pytest.mark.parametrize(
    "bias_arg",
    [None, False],
    ids=["default-from-model", "explicit-false"],
)
def test_bias_disabled_leaves_residuals_and_symbols_unchanged_passes(
    bias_arg: object,
) -> None:
    height, width = 2, 2
    buffer = build_image(height=height, width=width, seed=DEFAULT_SEED)
    residuals = [
        int(value)
        for value in build_residual_stream(shape=(height * width * 3,), seed=DEFAULT_SEED)
    ]
    context_model = _BiasRecordingContextModel(bias_correction=False)
    backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    facade = EntropyCoderFacade(
        ZigzagMapper(),
        context_model,
        backend,
        bias_correction=cast(bool | None, bias_arg),
    )
    facade.begin_encoder()
    backend.events.clear()

    for (channel, row, col), residual in zip(
        iter_traversal(height, width),
        residuals,
        strict=True,
    ):
        facade.encode_residual(residual, buffer, channel, row, col)

    symbols = [event[1] for event in backend.events if event[0] == "encode_symbol"]
    facade.finish()

    assert symbols == [ZigzagMapper().encode(residual) for residual in residuals]
    assert context_model.bias_calls == []
    assert _parse_metadata(facade.export_coder_metadata())["bias_correction"] is False


def test_bias_correction_roundtrip_states_and_per_image_reset_passes() -> None:
    height, width = 10, 10
    buffer = np.full((height, width, 3), 128, dtype=np.uint8)
    residuals = [
        int(value)
        for value in build_residual_stream(
            shape=(height * width * 3,),
            seed=DEFAULT_SEED,
            low=-80,
            high=80,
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
    for (channel, row, col), residual in zip(
        iter_traversal(2, 2),
        second_residuals,
        strict=True,
    ):
        encoder.encode_residual(residual, second_buffer, channel, row, col)
    second_payload = encoder.finish()
    second_metadata = encoder.export_coder_metadata()

    fresh_model = ContextModel(bias_correction=True)
    fresh_encoder = EntropyCoderFacade(
        ZigzagMapper(),
        fresh_model,
        GolombRiceBackend(),
        bias_correction=True,
    )
    fresh_payload, fresh_metadata = _encode_facade(
        fresh_encoder,
        second_residuals,
        second_buffer,
    )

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


def test_coder_metadata_is_deterministic_self_describing_and_includes_backend_metadata_passes() -> (
    None
):
    buffer = build_image(height=2, width=2, seed=DEFAULT_SEED)
    residuals = [int(value) for value in build_residual_stream(shape=(12,), seed=DEFAULT_SEED)]
    first_facade = _real_facade()
    first_payload, first_metadata = _encode_facade(first_facade, residuals, buffer)
    second_facade = _real_facade()
    second_payload, second_metadata = _encode_facade(second_facade, residuals, buffer)

    parsed = _parse_metadata(first_metadata)

    assert first_payload == second_payload
    assert first_metadata == second_metadata
    assert first_facade.export_coder_metadata() == first_metadata
    assert set(parsed) == _METADATA_KEYS
    assert parsed["schema_version"] == CODER_METADATA_SCHEMA_VERSION == 1
    assert parsed["context_model_id"] == CONTEXT_MODEL_ID
    assert parsed["context_model_config"] == {"context_count": CONTEXT_COUNT}
    assert parsed["mapper_id"] == ZIGZAG_MAPPER_ID
    assert parsed["backend_id"] == GOLOMB_RICE_BACKEND_ID
    assert parsed["bias_correction"] is False
    assert parsed["bias_parameters"] == {"rescale_threshold": BIAS_RESCALE_THRESHOLD}
    backend_metadata = base64.b64decode(
        cast(str, parsed["backend_metadata"]),
        validate=True,
    )
    expected_backend_metadata = canonical_json_bytes(
        {
            "version": 1,
            "backend_id": GOLOMB_RICE_BACKEND_ID,
            "mapper_id": ZIGZAG_MAPPER_ID,
            "context_count": CONTEXT_COUNT,
            "alphabet_size": 2 * MAX_RESIDUAL + 1,
        }
    )

    assert backend_metadata == expected_backend_metadata
    assert first_metadata == canonical_json_bytes(parsed)


@pytest.mark.parametrize(
    "backend_id",
    [RANGE_BACKEND_ID, RANS_BACKEND_ID],
    ids=["range", "rans"],
)
def test_facade_preserves_binary_backend_metadata_for_hybrid_backends_passes(
    backend_id: str,
) -> None:
    backend_table = bytes(range(16))
    backend = _RecordingBackend(
        backend_id,
        HYBRID_TOKEN_MAPPER_ID,
        metadata=backend_table,
        payload=b"hybrid-payload",
    )
    facade = EntropyCoderFacade(HybridTokenMapper(), ContextModel(), backend)
    facade.begin_encoder()
    payload = facade.finish()
    metadata = facade.export_coder_metadata()
    parsed = _parse_metadata(metadata)

    assert payload == b"hybrid-payload"
    assert parsed["mapper_id"] == HYBRID_TOKEN_MAPPER_ID
    assert parsed["backend_id"] == backend_id
    assert parsed["backend_metadata"] == base64.b64encode(backend_table).decode("ascii")
    assert (
        base64.b64decode(
            parsed["backend_metadata"],
            validate=True,
        )
        == backend_table
    )


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (b"", "not valid JSON"),
        (b"{not-json", "not valid JSON"),
        (b"\xff\xfe", "not valid JSON"),
        (b"[]", "expected a JSON object"),
        (b'"text"', "expected a JSON object"),
        (
            b'{"schema_version":1,"schema_version":1}',
            "duplicate JSON key 'schema_version'",
        ),
    ],
    ids=[
        "empty",
        "malformed-json",
        "invalid-utf8",
        "json-array",
        "json-string",
        "duplicate-key",
    ],
)
def test_start_decoder_rejects_malformed_metadata_before_decode_fails(
    metadata: bytes,
    message: str,
) -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    backend = _RecordingBackend(
        GOLOMB_RICE_BACKEND_ID,
        ZIGZAG_MAPPER_ID,
        start_decoder_error=AssertionError("backend must not start on invalid metadata"),
    )
    facade = EntropyCoderFacade(ZigzagMapper(), ContextModel(), backend)

    with pytest.raises(ValueError, match=re.escape(message)):
        facade.start_decoder(b"payload", metadata)

    assert backend.events == []
    with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
        facade.decode_residual(buffer, 0, 0, 0)


def test_start_decoder_rejects_truncated_metadata_before_decode_fails() -> None:
    payload, metadata = _small_encoding()
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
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
        facade.decode_residual(buffer, 0, 0, 0)


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            _set_schema_version,
            (
                "Invalid entropy coder metadata: schema_version: "
                "Input should be less than or equal to 1"
            ),
        ),
        (
            _set_schema_version_bool,
            "Invalid entropy coder metadata: schema_version: Input should be a valid integer",
        ),
        (
            _remove_backend_metadata,
            "Invalid entropy coder metadata: backend_metadata: Field required",
        ),
        (
            _add_extra_key,
            "Invalid entropy coder metadata: extra: Extra inputs are not permitted",
        ),
        (
            _set_unknown_context_id,
            (
                "Invalid entropy coder metadata: context_model_id: Value error, Unknown entropy "
                "coder metadata context_model_id ID 'other'; known IDs: shared_causal."
            ),
        ),
        (_set_non_string_context_id, "expected a non-empty string"),
        (
            _set_context_config_string,
            (
                "Invalid entropy coder metadata: context_model_config: Input should be a valid "
                "dictionary or instance of ContextModelConfigSchema"
            ),
        ),
        (
            _set_context_config_missing_key,
            "Invalid entropy coder metadata: context_model_config.context_count: Field required",
        ),
        (
            _set_context_count(0),
            (
                "Invalid entropy coder metadata: context_model_config.context_count: "
                "Input should be greater than or equal to 1"
            ),
        ),
        (
            _set_true_context_count,
            (
                "Invalid entropy coder metadata: context_model_config.context_count: "
                "Input should be a valid integer"
            ),
        ),
        (
            _set_context_config_extra_key,
            (
                "Invalid entropy coder metadata: context_model_config.extra: "
                "Extra inputs are not permitted"
            ),
        ),
        (
            _set_unknown_mapper_id,
            (
                "Invalid entropy coder metadata: mapper_id: Value error, Unknown entropy coder "
                "metadata mapper_id ID 'bogus'; known IDs: zigzag, hybrid_token."
            ),
        ),
        (
            _set_unknown_backend_id,
            (
                "Invalid entropy coder metadata: backend_id: Value error, Unknown entropy coder "
                "metadata backend_id ID 'bogus'; known IDs: golomb_rice, range, rans."
            ),
        ),
        (_set_incompatible_ids, "incompatible with backend_id 'rans'"),
        (
            _set_non_bool_bias_flag,
            "Invalid entropy coder metadata: bias_correction: Input should be a valid boolean",
        ),
        (
            _set_bias_parameters_string,
            (
                "Invalid entropy coder metadata: bias_parameters: Input should be a valid dictionary "
                "or instance of BiasParametersSchema"
            ),
        ),
        (
            _set_bias_threshold,
            (
                "Invalid entropy coder metadata: bias_parameters.rescale_threshold: "
                "Input should be less than or equal to 256"
            ),
        ),
        (
            _set_bias_parameters_extra_key,
            "Invalid entropy coder metadata: bias_parameters.extra: Extra inputs are not permitted",
        ),
        (
            _set_non_string_backend_metadata,
            "Invalid entropy coder metadata: backend_metadata: Input should be a valid string",
        ),
        (_set_invalid_base64, "not valid base64"),
        (_set_non_canonical_base64, "non-canonical base64"),
        (_set_corrupt_backend_metadata, "Invalid Golomb-Rice coder metadata"),
    ],
    ids=[
        "wrong-schema-version",
        "bool-schema-version",
        "missing-backend-metadata",
        "unexpected-key",
        "unknown-context-id",
        "non-string-context-id",
        "context-config-not-object",
        "context-config-missing-count",
        "zero-context-count",
        "bool-context-count",
        "context-config-extra-key",
        "unknown-mapper-id",
        "unknown-backend-id",
        "incompatible-mapper-backend",
        "non-bool-bias-flag",
        "bias-parameters-not-object",
        "wrong-bias-threshold",
        "bias-parameters-extra-key",
        "non-string-backend-metadata",
        "invalid-base64",
        "non-canonical-base64",
        "corrupt-backend-metadata",
    ],
)
def test_start_decoder_rejects_invalid_metadata_fields_before_decode_fails(
    mutator: Callable[[dict[str, object]], None],
    message: str,
) -> None:
    payload, metadata = _small_encoding()
    parsed = _parse_metadata(metadata)
    mutator(parsed)
    corrupted = canonical_json_bytes(parsed)
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    facade = _real_facade()

    with pytest.raises(ValueError, match=message):
        facade.start_decoder(payload, corrupted)

    with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
        facade.decode_residual(buffer, 0, 0, 0)


def test_start_decoder_rejects_metadata_mismatched_with_injected_components_fails() -> None:
    payload, metadata = _small_encoding()
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)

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

    hybrid_facade = EntropyCoderFacade(
        HybridTokenMapper(),
        ContextModel(),
        _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID),
    )
    hybrid_facade.begin_encoder()
    hybrid_payload = hybrid_facade.finish()
    hybrid_metadata = hybrid_facade.export_coder_metadata()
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


def test_start_decoder_rejects_context_count_and_bias_mismatch_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    stub_context = cast(ContextModel, _stub_context_attrs(context_count=5))
    stub_backend = _RecordingBackend(GOLOMB_RICE_BACKEND_ID, ZIGZAG_MAPPER_ID)
    stub_facade = EntropyCoderFacade(ZigzagMapper(), stub_context, stub_backend)
    stub_facade.begin_encoder()
    stub_payload = stub_facade.finish()
    stub_metadata = stub_facade.export_coder_metadata()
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

    payload, metadata = _small_encoding()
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


def test_facade_encoder_lifecycle_misuse_raises_clear_errors_fails() -> None:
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


def test_facade_decoder_lifecycle_misuse_raises_clear_errors_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    payload, metadata = _small_encoding()
    facade = _real_facade()

    with pytest.raises(RuntimeError, match="Entropy decoder is not active"):
        facade.decode_residual(buffer, 0, 0, 0)

    facade.start_decoder(payload, metadata)
    decoded = facade.decode_residual(buffer, 0, 0, 0)

    assert isinstance(decoded, int)
    with pytest.raises(RuntimeError, match="not active or already finished"):
        facade.finish()
    with pytest.raises(RuntimeError, match="metadata is unavailable"):
        facade.export_coder_metadata()


@pytest.mark.parametrize(
    ("payload", "metadata", "error", "message"),
    [
        ("payload", b"{}", TypeError, "payload must be bytes"),
        (b"payload", "metadata", TypeError, "coder_metadata must be bytes"),
        (b"payload", None, TypeError, "coder_metadata must be bytes"),
        (b"payload", b"", ValueError, "not valid JSON"),
    ],
    ids=["string-payload", "string-metadata", "none-metadata", "missing-metadata"],
)
def test_start_decoder_rejects_non_bytes_or_missing_inputs_fails(
    payload: object,
    metadata: object,
    error: type[Exception],
    message: str,
) -> None:
    facade = _real_facade()

    with pytest.raises(error, match=message):
        facade.start_decoder(cast(bytes, payload), cast(bytes, metadata))


@pytest.mark.parametrize(
    "residual",
    [True, False, 1.5, "0", None],
    ids=["true", "false", "float", "string", "none"],
)
def test_encode_residual_rejects_non_integer_residuals_fails(residual: object) -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    facade = _real_facade()
    facade.begin_encoder()

    with pytest.raises(TypeError, match="residual must be an integer"):
        facade.encode_residual(cast(int, residual), buffer, 0, 0, 0)


def test_encode_residual_rejects_zigzag_residual_outside_alphabet_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    facade = _real_facade()
    facade.begin_encoder()

    with pytest.raises(ValueError, match=r"Symbol must be in \[0, 510\]"):
        facade.encode_residual(1000, buffer, 0, 0, 0)


def test_encode_residual_rejects_hybrid_residual_out_of_range_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    facade = EntropyCoderFacade(
        HybridTokenMapper(),
        ContextModel(),
        _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID),
    )
    facade.begin_encoder()

    with pytest.raises(ValueError, match=r"Hybrid token residual must be in \[-255, 255\]"):
        facade.encode_residual(1000, buffer, 0, 0, 0)


def test_encode_residual_rejects_bias_adjusted_hybrid_residual_out_of_range_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    context_model = ContextModel(bias_correction=True)
    facade = EntropyCoderFacade(
        HybridTokenMapper(),
        context_model,
        _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID),
        bias_correction=True,
    )
    facade.begin_encoder()
    context_model.update_bias(-MAX_RESIDUAL, compute_context(buffer, (0, 0, 0)))

    with pytest.raises(
        ValueError,
        match=r"Hybrid token residual must be in \[-255, 255\]; got 510",
    ):
        facade.encode_residual(MAX_RESIDUAL, buffer, 0, 0, 0)


def test_encode_residual_rejects_non_integer_custom_mapper_token_before_backend_fails() -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
    mapper = _RecordingMapper(
        HYBRID_TOKEN_MAPPER_ID,
        lambda _residual: SimpleNamespace(token="1", sign=0, mantissa=0),
        lambda _token, _sign, _mantissa: 0,
    )
    backend = _RecordingBackend(RANGE_BACKEND_ID, HYBRID_TOKEN_MAPPER_ID)
    facade = EntropyCoderFacade(mapper, ContextModel(), backend)
    facade.begin_encoder()
    backend.events.clear()

    with pytest.raises(TypeError, match="token must be an integer"):
        facade.encode_residual(1, buffer, 0, 0, 0)

    assert backend.events == []


@pytest.mark.parametrize(
    ("mapper", "backend_id", "decode_symbols", "decode_bypass_values", "message"),
    [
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
    ],
    ids=[
        "zigzag-negative-symbol",
        "hybrid-token-out-of-range",
        "hybrid-invalid-sign",
        "hybrid-mantissa-too-large",
        "hybrid-zero-token-payload",
    ],
)
def test_decode_residual_rejects_invalid_injected_backend_symbols_fails(
    mapper: ZigzagMapper | HybridTokenMapper,
    backend_id: str,
    decode_symbols: list[int],
    decode_bypass_values: list[int],
    message: str,
) -> None:
    buffer = build_image(height=1, width=1, seed=DEFAULT_SEED)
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
