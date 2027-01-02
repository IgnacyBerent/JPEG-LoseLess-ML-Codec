import json
import re
from pathlib import Path
from typing import cast

import pytest
from pydantic import BaseModel, ValidationError

from jpg_compress.contracts import (
    BACKEND_REQUIRED_MAPPER,
    SAFE_VERSION_PATTERN,
    SHA256_HEX_PATTERN,
    BenchmarkRequest,
    BiasParametersSchema,
    CoderMetadataSchema,
    CompressRequest,
    ContainerHeaderSchema,
    ContextModelConfigSchema,
    ContextModelIdType,
    DecompressRequest,
    EntropyBackendIdType,
    GolombRiceMetadataSchema,
    MapperIdType,
    ModelBundleMetadataSchema,
    PredictorIdType,
    format_validation_error,
)
from jpg_compress.entropy.context import CONTEXT_MODEL_ID
from jpg_compress.entropy.golomb_rice import GOLOMB_RICE_BACKEND_ID, GOLOMB_RICE_MAPPER_ID
from jpg_compress.entropy.mappers import HYBRID_TOKEN_MAPPER_ID, ZIGZAG_MAPPER_ID
from jpg_compress.format.container import CONTEXT_MODEL_IDS, ENTROPY_IDS, PREDICTOR_IDS
from tests.factories import build_model_metadata


def _container_header() -> dict[str, object]:
    return {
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


def _coder_metadata() -> dict[str, object]:
    return {
        "schema_version": 1,
        "context_model_id": "shared_causal",
        "context_model_config": {"context_count": 27},
        "mapper_id": "zigzag",
        "backend_id": "golomb_rice",
        "bias_correction": False,
        "bias_parameters": {"rescale_threshold": 256},
        "backend_metadata": "AA==",
    }


def _golomb_rice_metadata() -> dict[str, object]:
    return {
        "version": 1,
        "backend_id": "golomb_rice",
        "mapper_id": "zigzag",
        "context_count": 1,
        "alphabet_size": 2,
    }


def _json_text(payload: dict[str, object]) -> str:
    return json.dumps(payload, default=str)


def test_contract_enums_expose_stable_wire_ids_and_aliases_passes() -> None:
    assert [member.value for member in PredictorIdType] == [
        "loco_i",
        "linear",
        "gbdt",
        "masked_cnn",
    ]
    assert [member.value for member in ContextModelIdType] == ["shared_causal"]
    assert [member.value for member in MapperIdType] == ["zigzag", "hybrid_token"]
    assert [member.value for member in EntropyBackendIdType] == ["golomb_rice", "range", "rans"]
    assert str(PredictorIdType.LOCO_I) == "loco_i"
    assert ContextModelIdType.SHARED_CAUSAL.value == CONTEXT_MODEL_ID
    assert EntropyBackendIdType.GOLOMB_RICE.value == GOLOMB_RICE_BACKEND_ID
    assert MapperIdType.ZIGZAG.value == ZIGZAG_MAPPER_ID == GOLOMB_RICE_MAPPER_ID
    assert MapperIdType.HYBRID_TOKEN.value == HYBRID_TOKEN_MAPPER_ID
    assert {member.value for member in PredictorIdType} == PREDICTOR_IDS
    assert {member.value for member in ContextModelIdType} == CONTEXT_MODEL_IDS
    assert {member.value for member in EntropyBackendIdType} == ENTROPY_IDS
    assert dict(BACKEND_REQUIRED_MAPPER) == {
        EntropyBackendIdType.GOLOMB_RICE: MapperIdType.ZIGZAG,
        EntropyBackendIdType.RANGE: MapperIdType.HYBRID_TOKEN,
        EntropyBackendIdType.RANS: MapperIdType.HYBRID_TOKEN,
    }
    with pytest.raises(TypeError):
        cast(dict[EntropyBackendIdType, MapperIdType], BACKEND_REQUIRED_MAPPER)[
            EntropyBackendIdType.RANGE
        ] = MapperIdType.ZIGZAG


@pytest.mark.parametrize(
    ("schema", "payload", "expected_errors"),
    [
        (
            ContextModelConfigSchema,
            {"context_count": True, "extra": 1},
            {
                ("context_count",): "Input should be a valid integer",
                ("extra",): "Extra inputs are not permitted",
            },
        ),
        (
            ContextModelConfigSchema,
            {"context_count": 1.0},
            {("context_count",): "Input should be a valid integer"},
        ),
        (
            BiasParametersSchema,
            {"rescale_threshold": 256.0, "extra": 1},
            {
                ("rescale_threshold",): "Input should be a valid integer",
                ("extra",): "Extra inputs are not permitted",
            },
        ),
        (
            BiasParametersSchema,
            {"rescale_threshold": True},
            {("rescale_threshold",): "Input should be a valid integer"},
        ),
        (
            GolombRiceMetadataSchema,
            _golomb_rice_metadata() | {"version": True, "extra": 1},
            {
                ("version",): "Input should be a valid integer",
                ("extra",): "Extra inputs are not permitted",
            },
        ),
        (
            GolombRiceMetadataSchema,
            _golomb_rice_metadata() | {"alphabet_size": 2.0},
            {("alphabet_size",): "Input should be a valid integer"},
        ),
        (
            ContainerHeaderSchema,
            _container_header() | {"width": True, "version": 2.0, "unknown": 1},
            {
                ("width",): "Input should be a valid integer",
                ("version",): "Input should be a valid integer",
                ("unknown",): "Extra inputs are not permitted",
            },
        ),
        (
            CoderMetadataSchema,
            _coder_metadata() | {"bias_correction": 1, "schema_version": True, "extra": 1},
            {
                ("bias_correction",): "Input should be a valid boolean",
                ("schema_version",): "Input should be a valid integer",
                ("extra",): "Extra inputs are not permitted",
            },
        ),
    ],
    ids=[
        "context-config",
        "context-config-float",
        "bias-parameters",
        "bias-threshold-bool",
        "golomb-rice",
        "golomb-rice-alphabet-float",
        "container-header",
        "coder-metadata",
    ],
)
def test_strict_contract_schemas_reject_bool_floats_and_extra_keys_fails(
    schema: type[BaseModel],
    payload: dict[str, object],
    expected_errors: dict[tuple[str, ...], str],
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        schema.model_validate_json(_json_text(payload))
    errors = exc_info.value.errors()
    assert len(errors) == len(expected_errors)
    actual = {tuple(error["loc"]): error["msg"] for error in errors}
    assert set(actual) == set(expected_errors)
    for location, fragment in expected_errors.items():
        assert fragment in actual[location]


def test_strict_contract_models_are_frozen_and_bundle_metadata_accepts_passes() -> None:
    schema = ContainerHeaderSchema.model_validate_json(_json_text(_container_header()))
    assert schema.width == 4
    with pytest.raises(ValidationError, match=re.escape("Instance is frozen")):
        schema.width = 8
    for method in ("linear", "gbdt", "masked_cnn"):
        bundle_schema = ModelBundleMetadataSchema.model_validate_json(
            _json_text(build_model_metadata(method=method))
        )
        assert bundle_schema.predictor.value == method


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ({"predictor": "loco_i"}, "must be an ML predictor ID"),
        ({"channels": {"G": {"filename": "G.joblib", "sha256": "a" * 64}}}, "exactly G, R and B"),
        ({"schema_version": 999}, "Input should be 1"),
        ({"extra": 1}, "Extra inputs are not permitted"),
    ],
    ids=["loco-predictor", "incomplete-channels", "schema-version", "extra-key"],
)
def test_model_bundle_schema_rejects_invalid_metadata_fails(
    override: dict[str, object], fragment: str
) -> None:
    payload = build_model_metadata() | override
    with pytest.raises(ValidationError, match=re.escape(fragment)):
        ModelBundleMetadataSchema.model_validate_json(_json_text(payload))


def test_contract_patterns_require_full_string_without_trailing_newline_fails() -> None:
    hash_value = "a" * 64
    assert re.fullmatch(SAFE_VERSION_PATTERN, "v1") is not None
    assert re.fullmatch(SAFE_VERSION_PATTERN, "v1\n") is None
    assert re.fullmatch(SHA256_HEX_PATTERN, hash_value) is not None
    assert re.fullmatch(SHA256_HEX_PATTERN, f"{hash_value}\n") is None
    for field, value in (("version", "v1\n"), ("bundle_hash", f"{hash_value}\n")):
        with pytest.raises(ValidationError, match=re.escape("String should match pattern")):
            ModelBundleMetadataSchema.model_validate_json(
                _json_text(build_model_metadata() | {field: value})
            )


def test_cli_request_schemas_validate_ids_limit_and_paths_passes() -> None:
    folder = Path("input")
    output = Path("output")
    assert BenchmarkRequest(folder=folder, out=output).limit is None
    assert BenchmarkRequest(folder=folder, out=output, limit=1).limit == 1
    compress = CompressRequest.model_validate(
        {
            "input": folder,
            "output": output,
            "predictor": PredictorIdType.LOCO_I,
            "entropy": EntropyBackendIdType.RANS,
        }
    )
    assert compress.predictor is PredictorIdType.LOCO_I
    assert compress.entropy is EntropyBackendIdType.RANS
    assert compress.models_root == Path("models")
    decompress = DecompressRequest(input=folder, output=output)
    assert decompress.input == folder
    assert decompress.models_root == Path("models")
    models_root = Path("custom-models")
    assert (
        CompressRequest(
            input=folder,
            output=output,
            predictor=PredictorIdType.LOCO_I,
            entropy=EntropyBackendIdType.RANS,
            models_root=models_root,
        ).models_root
        == models_root
    )
    assert (
        DecompressRequest(input=folder, output=output, models_root=models_root).models_root
        == models_root
    )


@pytest.mark.parametrize(
    ("schema", "payload", "enum_fields"),
    [
        (
            ContainerHeaderSchema,
            _container_header(),
            {
                "predictor": PredictorIdType.LOCO_I,
                "context_model": ContextModelIdType.SHARED_CAUSAL,
                "entropy": EntropyBackendIdType.RANS,
            },
        ),
        (
            CoderMetadataSchema,
            _coder_metadata(),
            {
                "context_model_id": ContextModelIdType.SHARED_CAUSAL,
                "mapper_id": MapperIdType.ZIGZAG,
                "backend_id": EntropyBackendIdType.GOLOMB_RICE,
            },
        ),
        (
            GolombRiceMetadataSchema,
            _golomb_rice_metadata(),
            {
                "backend_id": EntropyBackendIdType.GOLOMB_RICE,
                "mapper_id": MapperIdType.ZIGZAG,
            },
        ),
        (
            ModelBundleMetadataSchema,
            build_model_metadata(),
            {"predictor": PredictorIdType.LINEAR},
        ),
        (
            CompressRequest,
            {
                "input": Path("in"),
                "output": Path("out"),
                "predictor": "loco_i",
                "entropy": "rans",
            },
            {
                "predictor": PredictorIdType.LOCO_I,
                "entropy": EntropyBackendIdType.RANS,
            },
        ),
    ],
    ids=[
        "container-header",
        "coder-metadata",
        "golomb-rice-metadata",
        "model-bundle",
        "compress-request",
    ],
)
def test_enum_contract_fields_require_enum_members_in_python_and_accept_wire_strings_in_json_passes(
    schema: type[BaseModel],
    payload: dict[str, object],
    enum_fields: dict[str, object],
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        schema.model_validate(payload)
    errors = exc_info.value.errors()
    assert {tuple(error["loc"]) for error in errors} == {(field,) for field in enum_fields}
    assert all(
        error["type"] == "is_instance_of"
        and error["msg"].startswith("Input should be an instance of ")
        for error in errors
    )

    typed_payload = payload | enum_fields
    from_enums = schema.model_validate(typed_payload)
    from_json = schema.model_validate_json(_json_text(payload))
    for field, member in enum_fields.items():
        assert getattr(from_enums, field) is member
        assert getattr(from_json, field) is member

    for field in enum_fields:
        for invalid in (b"loco_i", bytearray(b"loco_i"), 3, True, None):
            with pytest.raises(ValidationError) as invalid_exc:
                schema.model_validate(typed_payload | {field: invalid})
            invalid_errors = invalid_exc.value.errors()
            assert len(invalid_errors) == 1
            assert tuple(invalid_errors[0]["loc"]) == (field,)
            assert invalid_errors[0]["type"] == "is_instance_of"


@pytest.mark.parametrize(
    ("schema", "payload", "field", "message"),
    [
        (
            ContainerHeaderSchema,
            _container_header(),
            "predictor",
            "Input should be 'loco_i', 'linear', 'gbdt' or 'masked_cnn'",
        ),
        (
            ContainerHeaderSchema,
            _container_header(),
            "context_model",
            "Input should be 'shared_causal'",
        ),
        (
            ContainerHeaderSchema,
            _container_header(),
            "entropy",
            "Input should be 'golomb_rice', 'range' or 'rans'",
        ),
        (
            CoderMetadataSchema,
            _coder_metadata(),
            "context_model_id",
            "Input should be 'shared_causal'",
        ),
        (
            CoderMetadataSchema,
            _coder_metadata(),
            "mapper_id",
            "Input should be 'zigzag' or 'hybrid_token'",
        ),
        (
            CoderMetadataSchema,
            _coder_metadata(),
            "backend_id",
            "Input should be 'golomb_rice', 'range' or 'rans'",
        ),
        (
            GolombRiceMetadataSchema,
            _golomb_rice_metadata(),
            "backend_id",
            "Input should be 'golomb_rice', 'range' or 'rans'",
        ),
        (
            GolombRiceMetadataSchema,
            _golomb_rice_metadata(),
            "mapper_id",
            "Input should be 'zigzag' or 'hybrid_token'",
        ),
        (
            ModelBundleMetadataSchema,
            build_model_metadata(),
            "predictor",
            "Input should be 'loco_i', 'linear', 'gbdt' or 'masked_cnn'",
        ),
        (
            CompressRequest,
            {
                "input": Path("in"),
                "output": Path("out"),
                "predictor": "loco_i",
                "entropy": "rans",
            },
            "predictor",
            "Input should be 'loco_i', 'linear', 'gbdt' or 'masked_cnn'",
        ),
        (
            CompressRequest,
            {
                "input": Path("in"),
                "output": Path("out"),
                "predictor": "loco_i",
                "entropy": "rans",
            },
            "entropy",
            "Input should be 'golomb_rice', 'range' or 'rans'",
        ),
    ],
    ids=[
        "container-predictor",
        "container-context-model",
        "container-entropy",
        "coder-context-model",
        "coder-mapper",
        "coder-backend",
        "golomb-rice-backend",
        "golomb-rice-mapper",
        "model-bundle-predictor",
        "compress-predictor",
        "compress-entropy",
    ],
)
def test_enum_contract_fields_reject_unknown_values_with_native_enum_error_fails(
    schema: type[BaseModel],
    payload: dict[str, object],
    field: str,
    message: str,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        schema.model_validate_json(_json_text(payload | {field: "bogus"}))
    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert tuple(errors[0]["loc"]) == (field,)
    assert errors[0]["type"] == "enum"
    assert errors[0]["msg"] == message


@pytest.mark.parametrize(
    ("schema", "payload", "location", "fragment", "mode"),
    [
        (
            BenchmarkRequest,
            {"folder": Path("in"), "out": Path("out"), "limit": 0},
            "limit",
            "Input should be greater than 0",
            "python",
        ),
        (
            BenchmarkRequest,
            {"folder": Path("in"), "out": Path("out"), "limit": -1},
            "limit",
            "Input should be greater than 0",
            "python",
        ),
        (
            BenchmarkRequest,
            {"folder": Path("in"), "out": Path("out"), "limit": True},
            "limit",
            "Input should be a valid integer",
            "python",
        ),
        (
            CompressRequest,
            {
                "input": Path("in"),
                "output": Path("out"),
                "predictor": "bogus",
                "entropy": "rans",
            },
            "predictor",
            "Input should be 'loco_i', 'linear', 'gbdt' or 'masked_cnn'",
            "json",
        ),
        (
            CompressRequest,
            {
                "input": Path("in"),
                "output": Path("out"),
                "predictor": "loco_i",
                "entropy": "bogus",
            },
            "entropy",
            "Input should be 'golomb_rice', 'range' or 'rans'",
            "json",
        ),
        (
            CompressRequest,
            {
                "input": "in",
                "output": Path("out"),
                "predictor": PredictorIdType.LOCO_I,
                "entropy": EntropyBackendIdType.RANS,
            },
            "input",
            "Input should be an instance of Path",
            "python",
        ),
        (
            DecompressRequest,
            {"input": Path("in"), "output": Path("out"), "extra": 1},
            "extra",
            "Extra inputs are not permitted",
            "python",
        ),
    ],
    ids=[
        "zero-limit",
        "negative-limit",
        "bool-limit",
        "unknown-predictor",
        "unknown-entropy",
        "non-path-input",
        "decompress-extra",
    ],
)
def test_cli_request_schemas_reject_invalid_requests_fails(
    schema: type[BaseModel],
    payload: dict[str, object],
    location: str,
    fragment: str,
    mode: str,
) -> None:
    def _validate() -> BaseModel:
        if mode == "json":
            return schema.model_validate_json(_json_text(payload))
        return schema.model_validate(payload)

    with pytest.raises(ValidationError) as exc_info:
        _validate()
    locations = {".".join(str(part) for part in item["loc"]) for item in exc_info.value.errors()}
    assert location in locations
    assert fragment in str(exc_info.value)


def test_format_validation_error_renders_field_location_and_message_passes() -> None:
    with pytest.raises(ValidationError) as exc_info:
        BenchmarkRequest.model_validate({"folder": Path("in"), "out": Path("out"), "limit": 0})
    assert format_validation_error(exc_info.value) == "limit: Input should be greater than 0"
