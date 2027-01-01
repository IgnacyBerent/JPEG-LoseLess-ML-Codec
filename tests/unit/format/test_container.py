import json
import re
import struct
import zlib
from pathlib import Path
from typing import cast

import pytest

from jpg_compress.format import ContainerHeader, read_container, write_container
from tests.factories import build_container_bytes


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

    with pytest.raises(ValueError, match=message):
        read_container(path)


def test_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "sample.mjc"
    payload = b"\x00\x01\x02payload"
    write_container(
        path,
        payload,
        width=4,
        height=3,
        channels=3,
        bit_depth=8,
        predictor="loco_i",
        entropy="rans",
    )

    header, decoded_payload = read_container(path)

    assert decoded_payload == payload
    assert (header.width, header.height) == (4, 3)
    assert header.predictor == "loco_i"
    assert header.entropy == "rans"


def test_detects_corruption(tmp_path: Path) -> None:
    path = tmp_path / "sample.mjc"
    write_container(
        path,
        b"payload",
        width=1,
        height=1,
        channels=3,
        bit_depth=8,
        predictor="loco_i",
        entropy="rans",
    )
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(data)

    with pytest.raises(ValueError, match="Suma kontrolna"):
        read_container(path)


def test_v2_roundtrip_preserves_all_header_fields_and_sections_passes(tmp_path: Path) -> None:
    path = tmp_path / "full.mjc"
    payload = b"\x00\x01payload\xff"
    coder_metadata = b'{"tables":[1,2,3]}'
    model_hash = "ab" * 32
    extra: dict[str, object] = {
        "note": "caf\u00e9",
        "nested": {"items": [1, True, None]},
    }

    _write(
        path,
        payload=payload,
        width=17,
        height=9,
        channels=3,
        bit_depth=12,
        predictor="masked_cnn",
        context_model="shared_causal",
        entropy="range",
        coder_metadata=coder_metadata,
        model_id="masked_cnn",
        model_version="v2.1-final",
        model_hash=model_hash,
        extra=extra,
    )

    header, decoded_payload = read_container(path)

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


@pytest.mark.parametrize(
    ("predictor", "entropy", "model_id", "model_version", "model_hash"),
    [
        ("loco_i", "golomb_rice", None, None, None),
        ("loco_i", "range", None, None, None),
        ("loco_i", "rans", None, None, None),
        ("linear", "rans", "linear", "v1", "a" * 64),
        ("gbdt", "range", "gbdt", "1.2", "b" * 64),
        ("masked_cnn", "golomb_rice", "masked_cnn", "v3", "c" * 64),
    ],
    ids=[
        "loco-i-golomb-rice",
        "loco-i-range",
        "loco-i-rans",
        "linear-rans",
        "gbdt-range",
        "masked-cnn-golomb-rice",
    ],
)
def test_valid_component_ids_and_model_references_roundtrip_passes(
    tmp_path: Path,
    predictor: str,
    entropy: str,
    model_id: str | None,
    model_version: str | None,
    model_hash: str | None,
) -> None:
    path = tmp_path / "components.mjc"

    _write(
        path,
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
    assert decoded_payload == b"payload"


@pytest.mark.parametrize("bit_depth", [1, 16], ids=["min-bit-depth", "max-bit-depth"])
def test_supported_bit_depth_bounds_roundtrip_passes(tmp_path: Path, bit_depth: int) -> None:
    path = tmp_path / "depth.mjc"

    _write(path, bit_depth=bit_depth)
    header, _ = read_container(path)

    assert header.bit_depth == bit_depth


def test_read_accepts_loco_i_with_absent_model_fields_passes(tmp_path: Path) -> None:
    payload = b"payload"
    raw = build_container_bytes(
        payload=payload,
        omit_header_keys=("model_id", "model_version", "model_hash"),
    )
    path = tmp_path / "absent-model.mjc"
    path.write_bytes(raw)

    header, decoded_payload = read_container(path)

    assert (header.model_id, header.model_version, header.model_hash) == (None, None, None)
    assert decoded_payload == payload


def test_write_is_deterministic_and_layout_is_exact_passes(tmp_path: Path) -> None:
    first_path = tmp_path / "first.mjc"
    second_path = tmp_path / "second.mjc"
    reordered_path = tmp_path / "reordered.mjc"
    payload = b"\x10\x20payload\x30"
    coder_metadata = b"\x00metadata\xff"
    model_hash = "12" * 32
    extra: dict[str, object] = {"b": 1, "a": {"y": 2, "x": 1}}
    reordered_extra: dict[str, object] = {"a": {"x": 1, "y": 2}, "b": 1}
    common: dict[str, object] = {
        "payload": payload,
        "width": 8,
        "height": 5,
        "channels": 3,
        "bit_depth": 8,
        "predictor": "linear",
        "context_model": "shared_causal",
        "entropy": "rans",
        "coder_metadata": coder_metadata,
        "model_id": "linear",
        "model_version": "v1",
        "model_hash": model_hash,
    }

    _write(first_path, **common, extra=extra)
    _write(second_path, **common, extra=extra)
    _write(reordered_path, **common, extra=reordered_extra)

    raw = first_path.read_bytes()
    assert raw == second_path.read_bytes()
    assert raw == reordered_path.read_bytes()
    expected_raw = build_container_bytes(
        payload=payload,
        coder_metadata=coder_metadata,
        width=8,
        height=5,
        predictor="linear",
        model_id="linear",
        model_version="v1",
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


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        (
            {"payload": "not-bytes"},
            TypeError,
            "payload must be bytes; got str.",
        ),
        (
            {"coder_metadata": "not-bytes"},
            TypeError,
            "coder_metadata must be bytes; got str.",
        ),
        (
            {"width": 0},
            ValueError,
            "Invalid container header: width: Input should be greater than or equal to 1",
        ),
        (
            {"height": -1},
            ValueError,
            "Invalid container header: height: Input should be greater than or equal to 1",
        ),
        (
            {"channels": 4},
            ValueError,
            "Invalid container header: channels: Input should be less than or equal to 3",
        ),
        (
            {"bit_depth": 0},
            ValueError,
            "Invalid container header: bit_depth: Input should be greater than or equal to 1",
        ),
        (
            {"bit_depth": 17},
            ValueError,
            "Invalid container header: bit_depth: Input should be less than or equal to 16",
        ),
        (
            {"predictor": "bogus"},
            ValueError,
            (
                "Invalid container header: predictor: Value error, Unknown container predictor "
                "ID 'bogus'; known IDs: loco_i, linear, gbdt, masked_cnn."
            ),
        ),
        (
            {"context_model": "bogus"},
            ValueError,
            (
                "Invalid container header: context_model: Value error, Unknown container "
                "context_model ID 'bogus'; known IDs: shared_causal."
            ),
        ),
        (
            {"entropy": "bogus"},
            ValueError,
            (
                "Invalid container header: entropy: Value error, Unknown container entropy "
                "ID 'bogus'; known IDs: golomb_rice, range, rans."
            ),
        ),
        (
            {"model_id": "linear"},
            ValueError,
            (
                "Predictor 'loco_i' must not have a model reference; "
                "header field 'model_id' must be absent or null, got 'linear'."
            ),
        ),
        (
            {"predictor": "linear"},
            ValueError,
            (
                r"Predictor 'linear' requires a complete model reference "
                r"\(model_id, model_version, model_hash\); missing or null model_id\."
            ),
        ),
        (
            {
                "predictor": "linear",
                "model_id": "gbdt",
                "model_version": "v1",
                "model_hash": "a" * 64,
            },
            ValueError,
            "Model reference model_id 'gbdt' does not match predictor 'linear'.",
        ),
        (
            {
                "predictor": "linear",
                "model_id": "linear",
                "model_version": "bad/version",
                "model_hash": "a" * 64,
            },
            ValueError,
            "Invalid container header: model_version: String should match pattern",
        ),
        (
            {
                "predictor": "linear",
                "model_id": "linear",
                "model_version": "v1",
                "model_hash": "A" * 64,
            },
            ValueError,
            "Invalid container header: model_hash: String should match pattern",
        ),
        (
            {"extra": {"value": 1.5}},
            ValueError,
            "Container header extra.value must not contain floating-point values.",
        ),
        (
            {"extra": {1: "value"}},
            ValueError,
            "Container header extra keys must be strings; got int.",
        ),
        (
            {"extra": {"value": (1, 2)}},
            ValueError,
            "Container header extra.value has unsupported JSON type tuple.",
        ),
    ],
    ids=[
        "non-bytes-payload",
        "non-bytes-coder-metadata",
        "zero-width",
        "negative-height",
        "unsupported-channels",
        "zero-bit-depth",
        "too-large-bit-depth",
        "unknown-predictor",
        "unknown-context-model",
        "unknown-entropy",
        "loco-i-with-model-id",
        "ml-missing-model-reference",
        "ml-mismatched-model-id",
        "ml-unsafe-model-version",
        "ml-invalid-model-hash",
        "extra-float",
        "extra-non-string-key",
        "extra-unsupported-type",
    ],
)
def test_write_rejects_invalid_input_before_creating_file_fails(
    tmp_path: Path,
    overrides: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    path = tmp_path / "must-not-exist.mjc"

    with pytest.raises(error, match=re.escape(message) if error is TypeError else message):
        _write(path, **overrides)

    assert not path.exists()


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"MJ",
        build_container_bytes(magic=b"NOPE"),
    ],
    ids=["empty-file", "truncated-magic", "wrong-magic"],
)
def test_read_rejects_bad_magic_fails(tmp_path: Path, raw: bytes) -> None:
    _assert_rejects_raw(tmp_path, raw, re.escape("bad magic header"))


def test_read_rejects_truncated_header_length_field_fails(tmp_path: Path) -> None:
    raw = build_container_bytes()[:6]

    _assert_rejects_raw(
        tmp_path,
        raw,
        re.escape("Truncated container header: missing 4-byte header length field."),
    )


@pytest.mark.parametrize(
    "header_length",
    [4096, 0xFFFFFFFF],
    ids=["oversized-header", "huge-header-length"],
)
def test_read_rejects_oversized_declared_header_length_fails(
    tmp_path: Path,
    header_length: int,
) -> None:
    raw = build_container_bytes(header_length=header_length)

    _assert_rejects_raw(
        tmp_path,
        raw,
        re.escape("Truncated or oversized container header"),
    )


@pytest.mark.parametrize(
    ("header_bytes", "message"),
    [
        (b"\xff\xfe", "Invalid UTF-8 in container header."),
        (b"", "Invalid JSON in container header:"),
        (b"{not json", "Invalid JSON in container header:"),
        (b"[]", "Invalid container header: expected a JSON object."),
        (b'"text"', "Invalid container header: expected a JSON object."),
        (b'{"version":NaN}', "Invalid JSON constant in container header:"),
        (b'{"version":Infinity}', "Invalid JSON constant in container header:"),
    ],
    ids=[
        "invalid-utf8",
        "empty-json",
        "malformed-json",
        "json-array",
        "json-string",
        "nan-constant",
        "infinity-constant",
    ],
)
def test_read_rejects_invalid_header_json_fails(
    tmp_path: Path,
    header_bytes: bytes,
    message: str,
) -> None:
    raw = build_container_bytes(header_bytes=header_bytes, payload=b"payload")

    _assert_rejects_raw(tmp_path, raw, re.escape(message))


def test_read_rejects_duplicate_header_key_fails(tmp_path: Path) -> None:
    raw = build_container_bytes(payload=b"payload")
    header_length = struct.unpack(">I", raw[4:8])[0]
    header_bytes = raw[8 : 8 + header_length]
    duplicated = header_bytes[:-1] + b',"width":4}'
    corrupted = build_container_bytes(payload=b"payload", header_bytes=duplicated)

    _assert_rejects_raw(
        tmp_path,
        corrupted,
        re.escape("Duplicate container header JSON key 'width'."),
    )


@pytest.mark.parametrize(
    "missing_key",
    [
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
    ],
    ids=[
        "version",
        "width",
        "height",
        "channels",
        "bit-depth",
        "predictor",
        "context-model",
        "entropy",
        "coder-metadata-length",
        "payload-length",
        "crc32",
    ],
)
def test_read_rejects_missing_required_header_key_fails(
    tmp_path: Path,
    missing_key: str,
) -> None:
    raw = build_container_bytes(omit_header_keys=(missing_key,))

    _assert_rejects_raw(
        tmp_path,
        raw,
        re.escape(f"Invalid container header: {missing_key}: Field required"),
    )


def test_read_rejects_unknown_header_keys_fails(tmp_path: Path) -> None:
    raw = build_container_bytes(header_overrides={"zeta": 1, "alpha": 2})

    _assert_rejects_raw(
        tmp_path,
        raw,
        re.escape(
            "Invalid container header: alpha: Extra inputs are not permitted; "
            "zeta: Extra inputs are not permitted"
        ),
    )


@pytest.mark.parametrize("version", [1, 0, 3], ids=["v1", "v0", "v3"])
def test_read_rejects_unsupported_version_fails(tmp_path: Path, version: int) -> None:
    raw = build_container_bytes(version=version)
    bound = "greater than or equal to 2" if version < 2 else "less than or equal to 2"

    _assert_rejects_raw(
        tmp_path,
        raw,
        re.escape(f"Invalid container header: version: Input should be {bound}"),
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("version", True),
        ("version", "2"),
        ("version", 2.0),
        ("width", True),
        ("width", "4"),
        ("width", 4.5),
        ("height", False),
        ("height", None),
        ("height", [3]),
        ("channels", True),
        ("channels", "3"),
        ("bit_depth", True),
        ("bit_depth", "8"),
        ("coder_metadata_length", True),
        ("coder_metadata_length", "0"),
        ("payload_length", True),
        ("payload_length", "11"),
        ("crc32", True),
        ("crc32", "0"),
    ],
    ids=[
        "version-bool",
        "version-string",
        "version-float",
        "width-bool",
        "width-string",
        "width-float",
        "height-bool",
        "height-null",
        "height-list",
        "channels-bool",
        "channels-string",
        "bit-depth-bool",
        "bit-depth-string",
        "coder-metadata-length-bool",
        "coder-metadata-length-string",
        "payload-length-bool",
        "payload-length-string",
        "crc32-bool",
        "crc32-string",
    ],
)
def test_read_rejects_non_integer_header_fields_fails(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    raw = build_container_bytes(header_overrides={field: value})

    _assert_rejects_raw(
        tmp_path,
        raw,
        re.escape(f"Invalid container header: {field}: Input should be a valid integer"),
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "width",
            0,
            "Invalid container header: width: Input should be greater than or equal to 1",
        ),
        (
            "width",
            -5,
            "Invalid container header: width: Input should be greater than or equal to 1",
        ),
        (
            "height",
            0,
            "Invalid container header: height: Input should be greater than or equal to 1",
        ),
        (
            "height",
            -1,
            "Invalid container header: height: Input should be greater than or equal to 1",
        ),
        (
            "channels",
            0,
            "Invalid container header: channels: Input should be greater than or equal to 3",
        ),
        (
            "channels",
            1,
            "Invalid container header: channels: Input should be greater than or equal to 3",
        ),
        (
            "channels",
            4,
            "Invalid container header: channels: Input should be less than or equal to 3",
        ),
        (
            "bit_depth",
            0,
            "Invalid container header: bit_depth: Input should be greater than or equal to 1",
        ),
        (
            "bit_depth",
            -1,
            "Invalid container header: bit_depth: Input should be greater than or equal to 1",
        ),
        (
            "bit_depth",
            17,
            "Invalid container header: bit_depth: Input should be less than or equal to 16",
        ),
        (
            "bit_depth",
            255,
            "Invalid container header: bit_depth: Input should be less than or equal to 16",
        ),
    ],
    ids=[
        "zero-width",
        "negative-width",
        "zero-height",
        "negative-height",
        "zero-channels",
        "one-channel",
        "four-channels",
        "zero-bit-depth",
        "negative-bit-depth",
        "seventeen-bit-depth",
        "max-byte-bit-depth",
    ],
)
def test_read_rejects_invalid_image_metadata_fails(
    tmp_path: Path,
    field: str,
    value: int,
    message: str,
) -> None:
    raw = build_container_bytes(header_overrides={field: value})

    _assert_rejects_raw(tmp_path, raw, re.escape(message))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "predictor",
            "",
            (
                "Invalid container header: predictor: Value error, Invalid container predictor: "
                "expected a non-empty string; got ''."
            ),
        ),
        (
            "predictor",
            "bogus",
            (
                "Invalid container header: predictor: Value error, Unknown container predictor "
                "ID 'bogus'; known IDs: loco_i, linear, gbdt, masked_cnn."
            ),
        ),
        (
            "predictor",
            3,
            (
                "Invalid container header: predictor: Value error, Invalid container predictor: "
                "expected a non-empty string; got 3."
            ),
        ),
        (
            "context_model",
            "",
            (
                "Invalid container header: context_model: Value error, Invalid container "
                "context_model: expected a non-empty string; got ''."
            ),
        ),
        (
            "context_model",
            "bogus",
            (
                "Invalid container header: context_model: Value error, Unknown container "
                "context_model ID 'bogus'; known IDs: shared_causal."
            ),
        ),
        (
            "context_model",
            None,
            (
                "Invalid container header: context_model: Value error, Invalid container "
                "context_model: expected a non-empty string; got None."
            ),
        ),
        (
            "entropy",
            "",
            (
                "Invalid container header: entropy: Value error, Invalid container entropy: "
                "expected a non-empty string; got ''."
            ),
        ),
        (
            "entropy",
            "bogus",
            (
                "Invalid container header: entropy: Value error, Unknown container entropy "
                "ID 'bogus'; known IDs: golomb_rice, range, rans."
            ),
        ),
        (
            "entropy",
            True,
            (
                "Invalid container header: entropy: Value error, Invalid container entropy: "
                "expected a non-empty string; got True."
            ),
        ),
    ],
    ids=[
        "empty-predictor",
        "unknown-predictor",
        "non-string-predictor",
        "empty-context-model",
        "unknown-context-model",
        "null-context-model",
        "empty-entropy",
        "unknown-entropy",
        "bool-entropy",
    ],
)
def test_read_rejects_invalid_component_ids_fails(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    raw = build_container_bytes(header_overrides={field: value})

    _assert_rejects_raw(tmp_path, raw, re.escape(message))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_id", "linear"),
        ("model_version", "v1"),
        ("model_hash", "a" * 64),
    ],
    ids=["model-id", "model-version", "model-hash"],
)
def test_read_rejects_loco_i_model_reference_fields_fails(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    raw = build_container_bytes(header_overrides={field: value})

    _assert_rejects_raw(
        tmp_path,
        raw,
        re.escape(
            "Predictor 'loco_i' must not have a model reference; "
            f"header field '{field}' must be absent or null, got {value!r}."
        ),
    )


@pytest.mark.parametrize(
    "predictor",
    ["linear", "gbdt", "masked_cnn"],
    ids=["linear", "gbdt", "masked-cnn"],
)
@pytest.mark.parametrize(
    "field",
    ["model_id", "model_version", "model_hash"],
    ids=["model-id", "model-version", "model-hash"],
)
def test_read_rejects_null_ml_model_reference_field_fails(
    tmp_path: Path,
    predictor: str,
    field: str,
) -> None:
    raw = build_container_bytes(predictor=predictor, header_overrides={field: None})

    _assert_rejects_raw(
        tmp_path,
        raw,
        re.escape(
            f"Predictor '{predictor}' requires a complete model reference "
            f"(model_id, model_version, model_hash); missing or null {field}."
        ),
    )


@pytest.mark.parametrize(
    "field",
    ["model_id", "model_version", "model_hash"],
    ids=["model-id", "model-version", "model-hash"],
)
def test_read_rejects_absent_ml_model_reference_field_fails(
    tmp_path: Path,
    field: str,
) -> None:
    raw = build_container_bytes(predictor="gbdt", omit_header_keys=(field,))

    _assert_rejects_raw(
        tmp_path,
        raw,
        re.escape(
            "Predictor 'gbdt' requires a complete model reference "
            f"(model_id, model_version, model_hash); missing or null {field}."
        ),
    )


@pytest.mark.parametrize(
    ("predictor", "mismatched_id"),
    [
        ("linear", "gbdt"),
        ("gbdt", "masked_cnn"),
        ("masked_cnn", "loco_i"),
    ],
    ids=["linear-gbdt", "gbdt-masked-cnn", "masked-cnn-loco-i"],
)
def test_read_rejects_mismatched_model_id_fails(
    tmp_path: Path,
    predictor: str,
    mismatched_id: str,
) -> None:
    raw = build_container_bytes(predictor=predictor, model_id=mismatched_id)

    _assert_rejects_raw(
        tmp_path,
        raw,
        re.escape(
            f"Model reference model_id {mismatched_id!r} does not match predictor {predictor!r}."
        ),
    )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (
            "",
            (
                "Invalid container header: model_version: String should match pattern "
                "'[A-Za-z0-9][A-Za-z0-9._-]*'"
            ),
        ),
        (
            3,
            "Invalid container header: model_version: Input should be a valid string",
        ),
        (
            "bad/version",
            "Invalid container header: model_version: String should match pattern",
        ),
        (
            "-v1",
            "Invalid container header: model_version: String should match pattern",
        ),
        (
            "v1 v2",
            "Invalid container header: model_version: String should match pattern",
        ),
        (
            ".v1",
            "Invalid container header: model_version: String should match pattern",
        ),
    ],
    ids=[
        "empty",
        "non-string",
        "slash",
        "leading-punctuation",
        "space",
        "leading-dot",
    ],
)
def test_read_rejects_invalid_ml_model_version_fails(
    tmp_path: Path,
    value: object,
    message: str,
) -> None:
    raw = build_container_bytes(predictor="linear", header_overrides={"model_version": value})

    _assert_rejects_raw(tmp_path, raw, re.escape(message))


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (
            "",
            "Invalid container header: model_hash: String should match pattern",
        ),
        (
            3,
            "Invalid container header: model_hash: Input should be a valid string",
        ),
        ("A" * 64, "Invalid container header: model_hash: String should match pattern"),
        ("a" * 63, "Invalid container header: model_hash: String should match pattern"),
        ("a" * 65, "Invalid container header: model_hash: String should match pattern"),
        ("g" * 64, "Invalid container header: model_hash: String should match pattern"),
        (
            "a" * 63 + "G",
            "Invalid container header: model_hash: String should match pattern",
        ),
    ],
    ids=[
        "empty",
        "non-string",
        "uppercase-hex",
        "too-short",
        "too-long",
        "non-hex",
        "mixed-case-hex",
    ],
)
def test_read_rejects_invalid_ml_model_hash_fails(
    tmp_path: Path,
    value: object,
    message: str,
) -> None:
    raw = build_container_bytes(predictor="linear", header_overrides={"model_hash": value})

    _assert_rejects_raw(tmp_path, raw, message)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "coder_metadata_length",
            -1,
            (
                "Invalid container header: coder_metadata_length: "
                "Input should be greater than or equal to 0"
            ),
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
    ],
    ids=[
        "negative-coder-metadata-length",
        "negative-payload-length",
        "negative-crc32",
        "too-large-crc32",
    ],
)
def test_read_rejects_out_of_range_lengths_and_crc_fails(
    tmp_path: Path,
    field: str,
    value: int,
    message: str,
) -> None:
    raw = build_container_bytes(header_overrides={field: value})

    _assert_rejects_raw(tmp_path, raw, re.escape(message))


@pytest.mark.parametrize(
    "raw",
    [
        build_container_bytes(payload=b"payload", trailing=b"!"),
        build_container_bytes(payload=b"payload", header_overrides={"payload_length": 6}),
        build_container_bytes(
            payload=b"payload",
            coder_metadata=b"meta",
            header_overrides={"coder_metadata_length": 3},
        ),
    ],
    ids=["extra-trailing-bytes", "declared-payload-shorter", "declared-metadata-shorter"],
)
def test_read_rejects_trailing_or_mismatched_body_length_fails(
    tmp_path: Path,
    raw: bytes,
) -> None:
    _assert_rejects_raw(tmp_path, raw, re.escape("Trailing bytes after container payload"))


def test_read_rejects_truncated_coder_metadata_fails(tmp_path: Path) -> None:
    raw = build_container_bytes(payload=b"", coder_metadata=b"\x01\x02\x03\x04")[:-1]

    _assert_rejects_raw(tmp_path, raw, re.escape("Truncated coder metadata"))


def test_read_rejects_truncated_payload_fails(tmp_path: Path) -> None:
    raw = build_container_bytes(payload=b"payload", coder_metadata=b"meta")[:-1]

    _assert_rejects_raw(tmp_path, raw, re.escape("Truncated payload or length mismatch"))


def test_read_rejects_crc_mismatch_with_clear_polish_message_fails(tmp_path: Path) -> None:
    payload = b"payload"
    raw = build_container_bytes(payload=payload, header_overrides={"crc32": 0})

    _assert_rejects_raw(tmp_path, raw, re.escape("Suma kontrolna CRC32 danych nie zgadza się"))


def test_read_rejects_payload_corruption_crc_mismatch_fails(tmp_path: Path) -> None:
    raw = bytearray(build_container_bytes(payload=b"payload"))
    raw[-1] ^= 0xFF

    _assert_rejects_raw(tmp_path, bytes(raw), "Suma kontrolna")


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (
            [],
            "Container header field 'extra' must be a JSON object or null; got list.",
        ),
        (
            "text",
            "Container header field 'extra' must be a JSON object or null; got str.",
        ),
        (
            3,
            "Container header field 'extra' must be a JSON object or null; got int.",
        ),
        (
            True,
            "Container header field 'extra' must be a JSON object or null; got bool.",
        ),
        (
            {"value": 1.5},
            "Container header extra.value must not contain floating-point values.",
        ),
        (
            {"nested": [1, {"bad": 2.5}]},
            "Container header extra.nested[1].bad must not contain floating-point values.",
        ),
    ],
    ids=[
        "list",
        "string",
        "integer",
        "boolean",
        "float-value",
        "nested-float-value",
    ],
)
def test_read_rejects_invalid_extra_metadata_fails(
    tmp_path: Path,
    extra: object,
    message: str,
) -> None:
    raw = build_container_bytes(header_overrides={"extra": extra})

    _assert_rejects_raw(tmp_path, raw, re.escape(message))
