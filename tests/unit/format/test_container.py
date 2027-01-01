import json
import re
import struct
import zlib
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from jpg_compress.contracts import (
    ContainerHeaderSchema,
    ContextModelIdType,
    EntropyBackendIdType,
    PredictorIdType,
)
from jpg_compress.format import ContainerHeader, read_container, write_container
from jpg_compress.format.container import _encode_container
from tests.factories import build_container_bytes, build_container_header


def _write(path: Path, **overrides: object) -> None:
    values: dict[str, object] = {
        "payload": b"payload",
        "width": 4,
        "height": 3,
        "channels": 3,
        "bit_depth": 8,
        "predictor": "loco_i",
        "entropy": "rans",
        "context_model": "shared_causal",
        "coder_metadata": b"",
        "model_id": None,
        "model_version": None,
        "model_hash": None,
        "extra": None,
    }
    values.update(overrides)
    write_container(
        path,
        cast(bytes, values["payload"]),
        width=cast(int, values["width"]),
        height=cast(int, values["height"]),
        channels=cast(int, values["channels"]),
        bit_depth=cast(int, values["bit_depth"]),
        predictor=cast(str, values["predictor"]),
        entropy=cast(str, values["entropy"]),
        context_model=cast(str, values["context_model"]),
        coder_metadata=cast(bytes, values["coder_metadata"]),
        model_id=cast(str | None, values["model_id"]),
        model_version=cast(str | None, values["model_version"]),
        model_hash=cast(str | None, values["model_hash"]),
        extra=cast(dict[str, object] | None, values["extra"]),
    )


def _assert_rejects_raw(tmp_path: Path, raw: bytes, message: str) -> None:
    path = tmp_path / "invalid.mjc"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=re.escape(message)):
        read_container(path)


def _assert_rejects_many(
    tmp_path: Path,
    cases: list[tuple[bytes, str]],
) -> None:
    for raw, message in cases:
        _assert_rejects_raw(tmp_path, raw, message)


def test_container_header_accepts_typed_enums_and_is_frozen_slotted_passes() -> None:
    header = ContainerHeader(
        version=2,
        width=4,
        height=3,
        channels=3,
        bit_depth=8,
        predictor=PredictorIdType.LOCO_I,
        context_model=ContextModelIdType.SHARED_CAUSAL,
        entropy=EntropyBackendIdType.GOLOMB_RICE,
        model_id=None,
        model_version=None,
        model_hash=None,
        coder_metadata_length=0,
        payload_length=0,
        crc32=0,
        extra=None,
    )
    assert header.predictor is PredictorIdType.LOCO_I
    assert header.context_model is ContextModelIdType.SHARED_CAUSAL
    assert header.entropy is EntropyBackendIdType.GOLOMB_RICE
    assert header.predictor.value == "loco_i"
    assert header.coder_metadata == b""
    assert not hasattr(header, "__dict__")
    with pytest.raises(FrozenInstanceError):
        cast(Any, header).predictor = PredictorIdType.LINEAR

    typed = ContainerHeader(
        version=2,
        width=4,
        height=3,
        channels=3,
        bit_depth=8,
        predictor=PredictorIdType.LINEAR,
        context_model=ContextModelIdType.SHARED_CAUSAL,
        entropy=EntropyBackendIdType.RANS,
        model_id="linear",
        model_version="v1",
        model_hash="a" * 64,
        coder_metadata_length=4,
        payload_length=7,
        crc32=0,
        extra={"k": 1},
        coder_metadata=b"meta",
    )
    assert typed.predictor is PredictorIdType.LINEAR
    assert typed.context_model is ContextModelIdType.SHARED_CAUSAL
    assert typed.entropy is EntropyBackendIdType.RANS
    assert typed.coder_metadata == b"meta"
    assert not hasattr(typed, "__dict__")


def test_container_header_is_trusted_validation_free_dataclass_passes() -> None:
    header = ContainerHeader(
        version=2,
        width=0,
        height=3,
        channels=3,
        bit_depth=8,
        predictor=cast(PredictorIdType, "bogus"),
        context_model=cast(ContextModelIdType, "bogus"),
        entropy=cast(EntropyBackendIdType, "bogus"),
        model_id=None,
        model_version=None,
        model_hash=None,
        coder_metadata_length=0,
        payload_length=0,
        crc32=0,
        extra=None,
    )
    assert header.width == 0
    assert header.predictor == "bogus"
    assert not isinstance(header.predictor, PredictorIdType)
    assert header.context_model == "bogus"
    assert not isinstance(header.context_model, ContextModelIdType)
    assert header.entropy == "bogus"
    assert not isinstance(header.entropy, EntropyBackendIdType)


def test_container_header_schema_rejects_invalid_wire_ids_with_native_enum_errors_fails() -> None:
    header: dict[str, object] = {
        "version": 2,
        "width": 4,
        "height": 3,
        "channels": 3,
        "bit_depth": 8,
        "predictor": "loco_i",
        "context_model": "shared_causal",
        "entropy": "rans",
        "coder_metadata_length": 0,
        "payload_length": 0,
        "crc32": 0,
    }
    enum_messages = {
        "predictor": "Input should be 'loco_i', 'linear', 'gbdt' or 'masked_cnn'",
        "context_model": "Input should be 'shared_causal'",
        "entropy": "Input should be 'golomb_rice', 'range' or 'rans'",
    }
    for field, message in enum_messages.items():
        for invalid in ("bogus", 3):
            with pytest.raises(ValidationError) as exc_info:
                ContainerHeaderSchema.model_validate_json(json.dumps(header | {field: invalid}))
            errors = exc_info.value.errors()
            assert len(errors) == 1
            assert tuple(errors[0]["loc"]) == (field,)
            assert errors[0]["type"] == "enum"
            assert errors[0]["msg"] == message


def test_v2_container_roundtrip_deterministic_layout_and_absent_loco_model_fields_passes(
    tmp_path: Path,
) -> None:
    payload = b"\x00\x01payload\xff"
    coder_metadata = b'{"tables":[1,2,3]}'
    model_hash = "ab" * 32
    extra: dict[str, object] = {"note": "caf\u00e9", "nested": {"items": [1, True, None]}}
    first_path = tmp_path / "first.mjc"
    second_path = tmp_path / "second.mjc"
    reordered_path = tmp_path / "reordered.mjc"
    reordered_extra: dict[str, object] = {"nested": {"items": [1, True, None]}, "note": "caf\u00e9"}
    common: dict[str, object] = {
        "payload": payload,
        "width": 17,
        "height": 9,
        "channels": 3,
        "bit_depth": 12,
        "predictor": "masked_cnn",
        "context_model": "shared_causal",
        "entropy": "range",
        "coder_metadata": coder_metadata,
        "model_id": "masked_cnn",
        "model_version": "v2.1-final",
        "model_hash": model_hash,
    }
    _write(first_path, **common, extra=extra)
    _write(second_path, **common, extra=extra)
    _write(reordered_path, **common, extra=reordered_extra)

    raw = first_path.read_bytes()
    assert raw == second_path.read_bytes() == reordered_path.read_bytes()
    expected_raw = build_container_bytes(
        payload=payload,
        coder_metadata=coder_metadata,
        width=17,
        height=9,
        bit_depth=12,
        predictor="masked_cnn",
        context_model="shared_causal",
        entropy="range",
        model_id="masked_cnn",
        model_version="v2.1-final",
        model_hash=model_hash,
        extra=extra,
    )
    assert raw == expected_raw
    assert raw[:4] == b"MJPG"
    header_length = struct.unpack(">I", raw[4:8])[0]
    header_end = 8 + header_length
    header_bytes = raw[8:header_end]
    header_json = json.loads(header_bytes.decode("utf-8"))
    assert header_bytes.isascii()
    assert set(header_json) == {
        "version",
        "width",
        "height",
        "channels",
        "bit_depth",
        "predictor",
        "context_model",
        "entropy",
        "model_id",
        "model_version",
        "model_hash",
        "coder_metadata_length",
        "payload_length",
        "crc32",
        "extra",
    }
    assert raw[header_end : header_end + len(coder_metadata)] == coder_metadata
    assert raw[header_end + len(coder_metadata) :] == payload
    assert len(raw) == header_end + len(coder_metadata) + len(payload)

    header, decoded_payload = read_container(first_path)
    assert isinstance(header, ContainerHeader)
    assert header.version == 2
    assert (header.width, header.height, header.channels, header.bit_depth) == (17, 9, 3, 12)
    assert (header.predictor, header.context_model, header.entropy) == (
        "masked_cnn",
        "shared_causal",
        "range",
    )
    assert (header.model_id, header.model_version, header.model_hash) == (
        "masked_cnn",
        "v2.1-final",
        model_hash,
    )
    assert header.coder_metadata_length == len(coder_metadata)
    assert header.coder_metadata == coder_metadata
    assert header.payload_length == len(payload)
    assert header.crc32 == zlib.crc32(payload) & 0xFFFFFFFF
    assert header.extra == extra
    assert decoded_payload == payload

    absent = tmp_path / "absent.mjc"
    absent.write_bytes(
        build_container_bytes(
            payload=b"payload", omit_header_keys=("model_id", "model_version", "model_hash")
        )
    )
    absent_header, absent_payload = read_container(absent)
    assert (absent_header.model_id, absent_header.model_version, absent_header.model_hash) == (
        None,
        None,
        None,
    )
    assert absent_payload == b"payload"


@pytest.mark.parametrize(
    ("predictor", "entropy", "model_id", "model_version", "model_hash", "bit_depth"),
    [
        ("loco_i", "golomb_rice", None, None, None, 8),
        ("loco_i", "range", None, None, None, 1),
        ("linear", "rans", "linear", "v1", "a" * 64, 8),
        ("gbdt", "range", "gbdt", "1.2", "b" * 64, 16),
    ],
    ids=[
        "loco-i-golomb-rice",
        "loco-i-range-min-bit-depth",
        "linear-rans",
        "gbdt-range-max-bit-depth",
    ],
)
def test_valid_component_ids_model_references_and_bit_depth_roundtrip_passes(
    tmp_path: Path,
    predictor: str,
    entropy: str,
    model_id: str | None,
    model_version: str | None,
    model_hash: str | None,
    bit_depth: int,
) -> None:
    path = tmp_path / "components.mjc"
    _write(
        path,
        bit_depth=bit_depth,
        predictor=predictor,
        entropy=entropy,
        context_model="shared_causal",
        model_id=model_id,
        model_version=model_version,
        model_hash=model_hash,
    )
    header, decoded_payload = read_container(path)
    assert header.predictor == predictor
    assert header.context_model == "shared_causal"
    assert header.entropy == entropy
    assert (header.model_id, header.model_version, header.model_hash) == (
        model_id,
        model_version,
        model_hash,
    )
    assert header.bit_depth == bit_depth
    assert decoded_payload == b"payload"


@pytest.mark.parametrize(
    "case",
    ["non-bytes", "dimensions", "component-ids", "model-reference", "extra-metadata"],
    ids=["non-bytes", "dimensions", "component-ids", "model-reference", "extra-metadata"],
)
def test_write_rejects_invalid_input_before_creating_file_fails(tmp_path: Path, case: str) -> None:
    path = tmp_path / "must-not-exist.mjc"
    cases: list[tuple[dict[str, object], str]] = []
    if case == "non-bytes":
        for byte_overrides, message in (
            ({"payload": "not-bytes"}, "payload must be bytes; got str."),
            ({"coder_metadata": "not-bytes"}, "coder_metadata must be bytes; got str."),
        ):
            with pytest.raises(TypeError, match=re.escape(message)):
                _write(path, **byte_overrides)
            assert not path.exists()

    elif case == "dimensions":
        cases = [
            (
                {"width": 0},
                "Invalid container header: width: Input should be greater than or equal to 1",
            ),
            (
                {"height": -1},
                "Invalid container header: height: Input should be greater than or equal to 1",
            ),
            (
                {"channels": 4},
                "Invalid container header: channels: Input should be less than or equal to 3",
            ),
            (
                {"bit_depth": 0},
                "Invalid container header: bit_depth: Input should be greater than or equal to 1",
            ),
            (
                {"bit_depth": 17},
                "Invalid container header: bit_depth: Input should be less than or equal to 16",
            ),
        ]
        for dim_overrides, message in cases:
            with pytest.raises(ValueError, match=re.escape(message)):
                _write(path, **dim_overrides)
            assert not path.exists()

    elif case == "component-ids":
        cases = [
            (
                {"predictor": "bogus"},
                "'bogus' is not a valid PredictorIdType",
            ),
            (
                {"context_model": "bogus"},
                "'bogus' is not a valid ContextModelIdType",
            ),
            (
                {"entropy": "bogus"},
                "'bogus' is not a valid EntropyBackendIdType",
            ),
        ]
        for component_overrides, message in cases:
            with pytest.raises(ValueError, match=re.escape(message)):
                _write(path, **component_overrides)
            assert not path.exists()

    elif case == "model-reference":
        cases = [
            (
                {"model_id": "linear"},
                "Predictor 'loco_i' must not have a model reference; header field 'model_id' must be absent or null, got 'linear'.",
            ),
            (
                {"predictor": "linear"},
                "Predictor 'linear' requires a complete model reference (model_id, model_version, model_hash); missing or null model_id.",
            ),
            (
                {
                    "predictor": "linear",
                    "model_id": "gbdt",
                    "model_version": "v1",
                    "model_hash": "a" * 64,
                },
                "Model reference model_id 'gbdt' does not match predictor 'linear'.",
            ),
            (
                {
                    "predictor": "linear",
                    "model_id": "linear",
                    "model_version": "bad/version",
                    "model_hash": "a" * 64,
                },
                "Invalid container header: model_version: String should match pattern",
            ),
            (
                {
                    "predictor": "linear",
                    "model_id": "linear",
                    "model_version": "v1",
                    "model_hash": "A" * 64,
                },
                "Invalid container header: model_hash: String should match pattern",
            ),
        ]
        for model_overrides, message in cases:
            with pytest.raises(ValueError, match=re.escape(message)):
                _write(path, **model_overrides)
            assert not path.exists()

    else:
        cases = [
            (
                {"extra": {"value": 1.5}},
                "Container header extra.value must not contain floating-point values.",
            ),
            ({"extra": {1: "value"}}, "Container header extra keys must be strings; got int."),
            (
                {"extra": {"value": (1, 2)}},
                "Container header extra.value has unsupported JSON type tuple.",
            ),
        ]
        for extra_overrides, message in cases:
            with pytest.raises(ValueError, match=re.escape(message)):
                _write(path, **extra_overrides)
            assert not path.exists()

    payload = b"payload"
    header = build_container_header(payload=payload, coder_metadata=b"meta")
    with pytest.raises(ValueError, match="coder_metadata_length does not match"):
        _encode_container(
            build_container_header(
                payload=payload,
                coder_metadata=b"meta",
                coder_metadata_length=3,
            ),
            payload,
        )
    with pytest.raises(ValueError, match="payload_length does not match"):
        _encode_container(
            build_container_header(payload=payload, payload_length=6),
            payload,
        )
    with pytest.raises(ValueError, match="crc32 does not match"):
        _encode_container(build_container_header(payload=payload, crc32=0), payload)
    assert header.coder_metadata == b"meta"


@pytest.mark.parametrize(
    "case",
    [
        "bad-magic",
        "truncated-length",
        "oversized-header",
        "header-json",
        "duplicate-key",
        "header-keys",
    ],
    ids=[
        "bad-magic",
        "truncated-length",
        "oversized-header",
        "header-json",
        "duplicate-key",
        "header-keys",
    ],
)
def test_read_rejects_framing_json_and_key_errors_fails(tmp_path: Path, case: str) -> None:
    if case == "bad-magic":
        _assert_rejects_many(
            tmp_path,
            [
                (b"", "bad magic header"),
                (b"MJ", "bad magic header"),
                (build_container_bytes(magic=b"NOPE"), "bad magic header"),
            ],
        )
    elif case == "truncated-length":
        _assert_rejects_raw(
            tmp_path,
            build_container_bytes()[:6],
            "Truncated container header: missing 4-byte header length field.",
        )
    elif case == "oversized-header":
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(header_length=header_length),
                    "Truncated or oversized container header",
                )
                for header_length in (4096, 0xFFFFFFFF)
            ],
        )
    elif case == "header-json":
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(header_bytes=b"\xff\xfe", payload=b"payload"),
                    "Invalid UTF-8 in container header.",
                ),
                (
                    build_container_bytes(header_bytes=b"", payload=b"payload"),
                    "Invalid JSON in container header:",
                ),
                (
                    build_container_bytes(header_bytes=b"{not json", payload=b"payload"),
                    "Invalid JSON in container header:",
                ),
                (
                    build_container_bytes(header_bytes=b"[]", payload=b"payload"),
                    "Invalid container header: expected a JSON object.",
                ),
                (
                    build_container_bytes(header_bytes=b'"text"', payload=b"payload"),
                    "Invalid container header: expected a JSON object.",
                ),
                (
                    build_container_bytes(header_bytes=b'{"version":NaN}', payload=b"payload"),
                    "Invalid JSON constant in container header:",
                ),
                (
                    build_container_bytes(header_bytes=b'{"version":Infinity}', payload=b"payload"),
                    "Invalid JSON constant in container header:",
                ),
            ],
        )
    elif case == "duplicate-key":
        raw = build_container_bytes(payload=b"payload")
        header_length = struct.unpack(">I", raw[4:8])[0]
        header_bytes = raw[8 : 8 + header_length]
        duplicated = header_bytes[:-1] + b',"width":4}'
        _assert_rejects_raw(
            tmp_path,
            build_container_bytes(payload=b"payload", header_bytes=duplicated),
            "Duplicate container header JSON key 'width'.",
        )
    else:
        keys = (
            "version",
            "width",
            "height",
            "channels",
            "bit_depth",
            "predictor",
            "context_model",
            "entropy",
            "coder_metadata_length",
            "payload_length",
            "crc32",
        )
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(omit_header_keys=(key,)),
                    f"Invalid container header: {key}: Field required",
                )
                for key in keys
            ],
        )
        _assert_rejects_raw(
            tmp_path,
            build_container_bytes(header_overrides={"zeta": 1, "alpha": 2}),
            "Invalid container header: alpha: Extra inputs are not permitted; zeta: Extra inputs are not permitted",
        )


@pytest.mark.parametrize(
    "case",
    ["version-and-types", "image-bounds", "component-ids"],
    ids=["version-and-types", "image-bounds", "component-ids"],
)
def test_read_rejects_invalid_schema_fields_fails(tmp_path: Path, case: str) -> None:
    if case == "version-and-types":
        for version in (1, 0, 3):
            bound = "greater than or equal to 2" if version < 2 else "less than or equal to 2"
            _assert_rejects_raw(
                tmp_path,
                build_container_bytes(version=version),
                f"Invalid container header: version: Input should be {bound}",
            )
        type_cases = [
            ("version", True),
            ("version", "2"),
            ("version", 2.0),
            ("width", True),
            ("width", "4"),
            ("width", 4.5),
            ("height", None),
            ("height", [3]),
            ("channels", True),
            ("bit_depth", "8"),
            ("coder_metadata_length", True),
            ("payload_length", "11"),
            ("crc32", True),
        ]
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(header_overrides={field: value}),
                    f"Invalid container header: {field}: Input should be a valid integer",
                )
                for field, value in type_cases
            ],
        )
    elif case == "image-bounds":
        bounds = [
            ("width", 0, "greater than or equal to 1"),
            ("width", -5, "greater than or equal to 1"),
            ("height", 0, "greater than or equal to 1"),
            ("height", -1, "greater than or equal to 1"),
            ("channels", 0, "greater than or equal to 3"),
            ("channels", 4, "less than or equal to 3"),
            ("bit_depth", 0, "greater than or equal to 1"),
            ("bit_depth", 17, "less than or equal to 16"),
        ]
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(header_overrides={field: value}),
                    f"Invalid container header: {field}: Input should be {bound}",
                )
                for field, value, bound in bounds
            ],
        )
    else:
        enum_messages = {
            "predictor": "Input should be 'loco_i', 'linear', 'gbdt' or 'masked_cnn'",
            "context_model": "Input should be 'shared_causal'",
            "entropy": "Input should be 'golomb_rice', 'range' or 'rans'",
        }
        component_cases: list[tuple[str, object, str]] = [
            ("predictor", "", enum_messages["predictor"]),
            ("predictor", "bogus", enum_messages["predictor"]),
            ("context_model", "", enum_messages["context_model"]),
            ("context_model", "bogus", enum_messages["context_model"]),
            ("entropy", "", enum_messages["entropy"]),
            ("entropy", "bogus", enum_messages["entropy"]),
        ]
        for field, value in (
            ("predictor", 3),
            ("context_model", None),
            ("entropy", True),
        ):
            component_cases.append((field, value, enum_messages[field]))
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(header_overrides={field: value}),
                    f"Invalid container header: {field}: {message}",
                )
                for field, value, message in component_cases
            ],
        )


@pytest.mark.parametrize(
    "case",
    ["model-id-rules", "model-version-pattern", "model-hash-pattern"],
    ids=["model-id-rules", "model-version-pattern", "model-hash-pattern"],
)
def test_read_rejects_invalid_model_references_fails(tmp_path: Path, case: str) -> None:
    if case == "model-id-rules":
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(header_overrides={field: value}),
                    (
                        "Predictor 'loco_i' must not have a model reference; "
                        f"header field '{field}' must be absent or null, got {value!r}."
                    ),
                )
                for field, value in (
                    ("model_id", "linear"),
                    ("model_version", "v1"),
                    ("model_hash", "a" * 64),
                )
            ],
        )
        for predictor in ("linear", "gbdt", "masked_cnn"):
            for field in ("model_id", "model_version", "model_hash"):
                message = (
                    f"Predictor '{predictor}' requires a complete model reference "
                    f"(model_id, model_version, model_hash); missing or null {field}."
                )
                _assert_rejects_many(
                    tmp_path,
                    [
                        (
                            build_container_bytes(
                                predictor=predictor, header_overrides={field: None}
                            ),
                            message,
                        ),
                        (
                            build_container_bytes(predictor=predictor, omit_header_keys=(field,)),
                            message,
                        ),
                    ],
                )
        for predictor, mismatched_id in (
            ("linear", "gbdt"),
            ("gbdt", "masked_cnn"),
            ("masked_cnn", "loco_i"),
        ):
            _assert_rejects_raw(
                tmp_path,
                build_container_bytes(predictor=predictor, model_id=mismatched_id),
                f"Model reference model_id {mismatched_id!r} does not match predictor {predictor!r}.",
            )
    elif case == "model-version-pattern":
        cases = [
            ("", "Invalid container header: model_version: String should match pattern"),
            (3, "Invalid container header: model_version: Input should be a valid string"),
            ("bad/version", "Invalid container header: model_version: String should match pattern"),
            ("-v1", "Invalid container header: model_version: String should match pattern"),
            ("v1 v2", "Invalid container header: model_version: String should match pattern"),
            (".v1", "Invalid container header: model_version: String should match pattern"),
        ]
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(
                        predictor="linear", header_overrides={"model_version": value}
                    ),
                    message,
                )
                for value, message in cases
            ],
        )
    else:
        cases = [
            ("", "Invalid container header: model_hash: String should match pattern"),
            (3, "Invalid container header: model_hash: Input should be a valid string"),
            ("A" * 64, "Invalid container header: model_hash: String should match pattern"),
            ("a" * 63, "Invalid container header: model_hash: String should match pattern"),
            ("a" * 65, "Invalid container header: model_hash: String should match pattern"),
            ("g" * 64, "Invalid container header: model_hash: String should match pattern"),
            (
                "a" * 63 + "G",
                "Invalid container header: model_hash: String should match pattern",
            ),
        ]
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(
                        predictor="linear", header_overrides={"model_hash": value}
                    ),
                    message,
                )
                for value, message in cases
            ],
        )


@pytest.mark.parametrize(
    "case",
    ["lengths", "body", "extra"],
    ids=["lengths", "body", "extra"],
)
def test_read_rejects_invalid_lengths_body_crc_and_extra_metadata_fails(
    tmp_path: Path, case: str
) -> None:
    if case == "lengths":
        length_cases = [
            (
                "coder_metadata_length",
                -1,
                "Invalid container header: coder_metadata_length: Input should be greater than or equal to 0",
            ),
            (
                "payload_length",
                -1,
                "Invalid container header: payload_length: Input should be greater than or equal to 0",
            ),
            (
                "crc32",
                -1,
                "Invalid container header: crc32: Input should be greater than or equal to 0",
            ),
            (
                "crc32",
                0x100000000,
                "Invalid container header: crc32: Input should be less than or equal to 4294967295",
            ),
        ]
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(header_overrides={field: value}),
                    message,
                )
                for field, value, message in length_cases
            ],
        )
    elif case == "body":
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(payload=b"payload", trailing=b"!"),
                    "Trailing bytes after container payload",
                ),
                (
                    build_container_bytes(
                        payload=b"payload", header_overrides={"payload_length": 6}
                    ),
                    "Trailing bytes after container payload",
                ),
                (
                    build_container_bytes(
                        payload=b"payload",
                        coder_metadata=b"meta",
                        header_overrides={"coder_metadata_length": 3},
                    ),
                    "Trailing bytes after container payload",
                ),
                (
                    build_container_bytes(payload=b"", coder_metadata=b"\x01\x02\x03\x04")[:-1],
                    "Truncated coder metadata",
                ),
                (
                    build_container_bytes(payload=b"payload", coder_metadata=b"meta")[:-1],
                    "Truncated payload or length mismatch",
                ),
                (
                    build_container_bytes(payload=b"payload", header_overrides={"crc32": 0}),
                    "Suma kontrolna CRC32 danych nie zgadza się",
                ),
            ],
        )
        corrupted = bytearray(build_container_bytes(payload=b"payload"))
        corrupted[-1] ^= 0xFF
        _assert_rejects_raw(tmp_path, bytes(corrupted), "Suma kontrolna")
    else:
        cases = [
            ([], "Container header field 'extra' must be a JSON object or null; got list."),
            ("text", "Container header field 'extra' must be a JSON object or null; got str."),
            (3, "Container header field 'extra' must be a JSON object or null; got int."),
            (True, "Container header field 'extra' must be a JSON object or null; got bool."),
            (
                {"value": 1.5},
                "Container header extra.value must not contain floating-point values.",
            ),
            (
                {"nested": [1, {"bad": 2.5}]},
                "Container header extra.nested[1].bad must not contain floating-point values.",
            ),
        ]
        _assert_rejects_many(
            tmp_path,
            [
                (
                    build_container_bytes(header_overrides={"extra": extra}),
                    message,
                )
                for extra, message in cases
            ],
        )
