import csv
import json
import re
import time
from collections.abc import Callable
from dataclasses import FrozenInstanceError, dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from jpg_compress.cli import benchmark as benchmark_module
from jpg_compress.cli.benchmark import (
    CODECS,
    SUMMARY_COLUMNS,
    PreparedOwnCodec,
    prepare_own_codecs,
)
from jpg_compress.cli.composition import CompositionSession, SelectionKey, build_codec
from jpg_compress.cli.main import build_parser
from jpg_compress.codecs import (
    BENCHMARK_CODECS,
    CUSTOM_ENTROPY_BACKENDS,
    CUSTOM_PREDICTORS,
    OWN_CODECS,
    OwnCodecSpec,
    own as own_module,
)
from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.contracts import (
    BenchmarkRequest,
    ContextModelIdType,
    EntropyBackendIdType,
    PredictorIdType,
)
from jpg_compress.format import ModelArtifactError, read_container
from tests.factories import (
    DEFAULT_SEED,
    build_image,
    build_model_bundle,
    write_linear_bundle,
)

EXTERNAL_CODECS = [
    "Raw (PPM)",
    "PNG (orig)",
    "PNG (opt)",
    "JPG (Q95)",
    "LJPEG (p4)",
    "JPEG-LS",
]
CUSTOM_CODECS = [
    "Own/loco_i/golomb_rice",
    "Own/loco_i/range",
    "Own/loco_i/rans",
    "Own/linear/golomb_rice",
    "Own/linear/range",
    "Own/linear/rans",
    "Own/gbdt/golomb_rice",
    "Own/gbdt/range",
    "Own/gbdt/rans",
    "Own/masked_cnn/golomb_rice",
    "Own/masked_cnn/range",
    "Own/masked_cnn/rans",
]
REQUIRED_COLUMNS = [
    "file",
    "width",
    "height",
    "codec",
    "family",
    "predictor",
    "entropy",
    "size_bytes",
    "size_kb",
    "bits_per_subpixel",
    "bpp",
    "ratio",
    "savings_pct",
    "encode_time_s",
    "decode_time_s",
    "model_artifact_bytes",
]
MODEL_ARTIFACT_BYTES = {
    PredictorIdType.LOCO_I: 0,
    PredictorIdType.LINEAR: 128,
    PredictorIdType.GBDT: 256,
    PredictorIdType.MASKED_CNN: 512,
}


@dataclass(frozen=True, slots=True)
class PrepareCall:
    predictor_id: str
    entropy_id: str
    context_model_id: str
    model: str | Path | None
    models_root: Path | None
    bit_depth: int


class _RoundTripCodec:
    def __init__(self, *, fail_decode: bool = False) -> None:
        self._fail_decode = fail_decode

    def encode(self, image: np.ndarray) -> EncodedPayload:
        return EncodedPayload(
            payload=np.ascontiguousarray(image).tobytes(),
            coder_metadata=b"fake-coder-metadata",
        )

    def decode(
        self,
        payload: bytes,
        coder_metadata: bytes,
        height: int,
        width: int,
    ) -> np.ndarray:
        assert coder_metadata == b"fake-coder-metadata"
        image = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3).copy()
        if self._fail_decode:
            image[0, 0, 0] ^= 1
        return image


class _FakeCompositionSession(CompositionSession):
    def __init__(self) -> None:
        super().__init__()
        self.prepare_calls: list[PrepareCall] = []
        self._codecs: dict[SelectionKey, Codec] = {}
        self._model_bytes: dict[SelectionKey, int] = {}

    def prepare(
        self,
        predictor_id: str,
        entropy_id: str,
        context_model_id: str = "shared_causal",
        *,
        model: str | Path | None = None,
        models_root: Path | None = None,
        bit_depth: int = 8,
    ) -> Codec:
        selection = SelectionKey.from_components(
            predictor_id,
            entropy_id,
            context_model_id,
            bit_depth=bit_depth,
            model=model,
            models_root=models_root,
        )
        self.prepare_calls.append(
            PrepareCall(
                predictor_id=str(predictor_id),
                entropy_id=str(entropy_id),
                context_model_id=str(context_model_id),
                model=model,
                models_root=models_root,
                bit_depth=bit_depth,
            )
        )
        codec = self._codecs.get(selection)
        if codec is None:
            codec = cast(Codec, _RoundTripCodec())
            self._codecs[selection] = codec
            self._model_bytes[selection] = MODEL_ARTIFACT_BYTES[selection.predictor_id]
        return codec

    def selection_with_model_reference(self, selection: SelectionKey) -> SelectionKey:
        if selection.predictor_id is PredictorIdType.LOCO_I:
            return selection
        return replace(
            selection,
            model_id=selection.predictor_id.value,
            model_version="v1",
            model_hash="a" * 64,
        )

    def model_artifact_bytes(self, selection: SelectionKey) -> int:
        return self._model_bytes.get(selection, 0)


def _selection_for_spec(spec: OwnCodecSpec) -> SelectionKey:
    selection = SelectionKey.from_components(
        spec.predictor_id,
        spec.entropy_id,
        spec.context_model_id,
        model=spec.model,
        models_root=spec.models_root,
    )
    if spec.predictor_id is PredictorIdType.LOCO_I:
        return selection
    return replace(
        selection,
        model_id=spec.predictor_id.value,
        model_version="v1",
        model_hash="a" * 64,
    )


def _make_prepared_codecs(
    *,
    fail_decode: bool = False,
    predictor_filter: PredictorIdType | None = None,
) -> tuple[PreparedOwnCodec, ...]:
    entries: list[PreparedOwnCodec] = []
    for name, spec in OWN_CODECS.items():
        if predictor_filter is not None and spec.predictor_id is not predictor_filter:
            continue
        entries.append(
            PreparedOwnCodec(
                name=name,
                selection=_selection_for_spec(spec),
                codec=cast(Codec, _RoundTripCodec(fail_decode=fail_decode)),
                model_artifact_bytes=MODEL_ARTIFACT_BYTES[spec.predictor_id],
            )
        )
    return tuple(entries)


def _fake_external_codec(
    name: str,
    index: int,
    calls: list[tuple[str, str, int]],
) -> Callable[[Path, Path, Path], tuple[Path, float]]:
    def encode(png_path: Path, _ppm_path: Path, tmp_dir: Path) -> tuple[Path, float]:
        size = 4 + index + (3 if png_path.name == "02.png" else 0)
        out = tmp_dir / f"external-{index}.bin"
        out.write_bytes(b"x" * size)
        calls.append((png_path.name, name, size))
        encode_time_s = 0.1 * (index + 1) + (0.05 if png_path.name == "02.png" else 0.0)
        return out, encode_time_s

    return encode


def _fake_external_codecs(
    calls: list[tuple[str, str, int]],
) -> dict[str, Callable[[Path, Path, Path], tuple[Path, float]]]:
    return {
        name: _fake_external_codec(name, index, calls) for index, name in enumerate(EXTERNAL_CODECS)
    }


def _install_png_io(
    monkeypatch: pytest.MonkeyPatch,
    images: dict[str, np.ndarray],
) -> None:
    def fake_dimensions(path: Path) -> tuple[int, int]:
        image = images[path.name]
        return int(image.shape[1]), int(image.shape[0])

    def fake_png_to_ppm(png_path: Path, ppm_path: Path) -> None:
        ppm_path.write_text(png_path.name, encoding="utf-8")

    def fake_read_ppm(ppm_path: Path) -> np.ndarray:
        return images[ppm_path.read_text(encoding="utf-8")]

    monkeypatch.setattr(benchmark_module, "get_png_dimensions", fake_dimensions)
    monkeypatch.setattr(benchmark_module, "png_to_ppm", fake_png_to_ppm)
    monkeypatch.setattr(benchmark_module, "read_ppm", fake_read_ppm)


def _fake_benchmark_row(file_name: str) -> dict[str, object]:
    return {
        "file": file_name,
        "width": 1,
        "height": 1,
        "codec": "Raw (PPM)",
        "family": "external",
        "predictor": "",
        "entropy": "",
        "size_bytes": 3,
        "size_kb": 0.0,
        "bits_per_subpixel": 8.0,
        "bpp": 24.0,
        "ratio": 1.0,
        "savings_pct": 0.0,
        "encode_time_s": 0.0,
        "decode_time_s": None,
        "model_artifact_bytes": 0,
    }


def test_benchmark_matrix_exposes_external_and_custom_combinations_passes() -> None:
    assert list(BENCHMARK_CODECS) == EXTERNAL_CODECS
    assert CUSTOM_PREDICTORS == ("loco_i", "linear", "gbdt", "masked_cnn")
    assert CUSTOM_ENTROPY_BACKENDS == ("golomb_rice", "range", "rans")
    assert list(OWN_CODECS) == CUSTOM_CODECS
    assert len(OWN_CODECS) == 12
    assert list(CODECS) == [*EXTERNAL_CODECS, *CUSTOM_CODECS]

    for name in CUSTOM_CODECS:
        predictor, entropy = name.removeprefix("Own/").split("/")
        spec = OWN_CODECS[name]
        assert isinstance(spec, OwnCodecSpec)
        assert spec.predictor_id == predictor
        assert spec.predictor_id is PredictorIdType(predictor)
        assert spec.entropy_id == entropy
        assert spec.entropy_id is EntropyBackendIdType(entropy)
        assert spec.context_model_id is ContextModelIdType.SHARED_CAUSAL
        assert (spec.model, spec.models_root) == (None, None)
        assert CODECS[name] is spec


@pytest.mark.parametrize(
    ("entropy_id", "mapper_id"),
    [
        ("golomb_rice", "zigzag"),
        ("range", "hybrid_token"),
        ("rans", "hybrid_token"),
    ],
    ids=["golomb-rice-zigzag", "range-hybrid", "rans-hybrid"],
)
def test_composition_root_pairs_entropy_backend_with_required_mapper_passes(
    entropy_id: str,
    mapper_id: str,
) -> None:
    codec = build_codec("loco_i", entropy_id, "shared_causal")
    encoded = codec.encode(build_image(height=2, width=2, seed=DEFAULT_SEED))

    metadata = json.loads(encoded.coder_metadata.decode("utf-8"))
    assert metadata["context_model_id"] == "shared_causal"
    assert metadata["backend_id"] == entropy_id
    assert metadata["mapper_id"] == mapper_id


def test_prepare_own_codecs_forwards_matrix_options_and_model_sizes_passes(
    tmp_path: Path,
) -> None:
    session = _FakeCompositionSession()
    models_root = tmp_path / "models"

    prepared = prepare_own_codecs(session, models_root=models_root)

    assert [entry.name for entry in prepared] == CUSTOM_CODECS
    assert len(session.prepare_calls) == len(CUSTOM_CODECS)
    for call, name in zip(session.prepare_calls, CUSTOM_CODECS, strict=True):
        spec = OWN_CODECS[name]
        assert call.predictor_id == spec.predictor_id.value
        assert call.entropy_id == spec.entropy_id.value
        assert call.context_model_id == spec.context_model_id.value
        assert call.model is None
        assert call.models_root == models_root
        assert call.bit_depth == 8
    for entry, name in zip(prepared, CUSTOM_CODECS, strict=True):
        spec = OWN_CODECS[name]
        assert entry.selection == session.selection_with_model_reference(
            SelectionKey.from_components(
                spec.predictor_id,
                spec.entropy_id,
                spec.context_model_id,
                model=spec.model,
                models_root=models_root,
            )
        )
        assert entry.model_artifact_bytes == MODEL_ARTIFACT_BYTES[spec.predictor_id]


def test_prepare_own_codecs_prefers_explicit_spec_models_root_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    explicit_root = tmp_path / "explicit-models"
    default_root = tmp_path / "default-models"
    explicit_spec = OwnCodecSpec(
        predictor_id=PredictorIdType.LOCO_I,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
        models_root=explicit_root,
    )
    monkeypatch.setattr(benchmark_module, "OWN_CODECS", {"Own/explicit": explicit_spec})
    session = _FakeCompositionSession()

    prepared = prepare_own_codecs(session, models_root=default_root)

    assert len(prepared) == 1
    assert session.prepare_calls[0].models_root == explicit_root
    assert prepared[0].selection.models_root == explicit_root


def test_own_codec_spec_is_trusted_frozen_dataclass_and_boundary_normalizes_wire_ids_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = OwnCodecSpec(
        predictor_id=cast(PredictorIdType, "loco_i"),
        entropy_id=cast(EntropyBackendIdType, "golomb_rice"),
        context_model_id=cast(ContextModelIdType, "shared_causal"),
    )
    assert spec.predictor_id == "loco_i"
    assert not isinstance(spec.predictor_id, PredictorIdType)
    assert spec.entropy_id == "golomb_rice"
    assert not isinstance(spec.entropy_id, EntropyBackendIdType)
    assert spec.context_model_id == "shared_causal"
    assert not isinstance(spec.context_model_id, ContextModelIdType)
    assert (spec.model, spec.models_root) == (None, None)
    assert not hasattr(spec, "__dict__")
    with pytest.raises(FrozenInstanceError):
        cast(Any, spec).predictor_id = PredictorIdType.LINEAR

    typed = OwnCodecSpec(
        predictor_id=PredictorIdType.LOCO_I,
        entropy_id=EntropyBackendIdType.GOLOMB_RICE,
    )
    assert typed.predictor_id is PredictorIdType.LOCO_I
    assert typed.entropy_id is EntropyBackendIdType.GOLOMB_RICE
    assert typed.context_model_id is ContextModelIdType.SHARED_CAUSAL
    assert not hasattr(typed, "__dict__")

    monkeypatch.setattr(benchmark_module, "OWN_CODECS", {"raw": spec})
    prepared = prepare_own_codecs(CompositionSession())
    assert prepared[0].selection.predictor_id is PredictorIdType.LOCO_I
    assert prepared[0].selection.entropy_id is EntropyBackendIdType.GOLOMB_RICE
    assert prepared[0].selection.context_model_id is ContextModelIdType.SHARED_CAUSAL


def test_own_codec_spec_invalid_wire_ids_are_rejected_at_boundary_fails() -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        (
            {"predictor_id": cast(PredictorIdType, "unknown")},
            "'unknown' is not a valid PredictorIdType",
        ),
        (
            {"entropy_id": cast(EntropyBackendIdType, "unknown")},
            "'unknown' is not a valid EntropyBackendIdType",
        ),
        (
            {"context_model_id": cast(ContextModelIdType, "unknown")},
            "'unknown' is not a valid ContextModelIdType",
        ),
    ]
    defaults: dict[str, Any] = {
        "predictor_id": PredictorIdType.LOCO_I,
        "entropy_id": EntropyBackendIdType.GOLOMB_RICE,
        "context_model_id": ContextModelIdType.SHARED_CAUSAL,
    }
    for overrides, message in cases:
        spec = OwnCodecSpec(**(defaults | overrides))
        with pytest.raises(ValueError, match=re.escape(message)) as exc_info:
            SelectionKey.from_components(
                spec.predictor_id,
                spec.entropy_id,
                spec.context_model_id,
            )
        assert str(exc_info.value) == message


def test_encode_custom_times_only_codec_encode_and_writes_outside_timer_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[str] = []
    encoded = EncodedPayload(payload=b"payload", coder_metadata=b"metadata")
    image = build_image(height=2, width=2, seed=DEFAULT_SEED)
    output_path = tmp_path / "out.mjc"
    written: list[tuple[Path, object, EncodedPayload]] = []
    clock = iter([10.0, 10.25])

    def fake_perf_counter() -> float:
        events.append("perf_counter")
        return next(clock)

    class FakeCodec:
        def encode(self, image_arg: object) -> EncodedPayload:
            assert image_arg is image
            events.append("encode")
            return encoded

    def fake_write(path: Path, image_arg: object, encoded_arg: EncodedPayload) -> None:
        events.append("write")
        written.append((path, image_arg, encoded_arg))

    monkeypatch.setattr(time, "perf_counter", fake_perf_counter)
    elapsed = own_module.encode_custom(
        image,
        output_path,
        codec=cast(Codec, FakeCodec()),
        write_encoded=fake_write,
    )
    assert elapsed == 0.25
    assert events == ["perf_counter", "encode", "perf_counter", "write"]
    assert written == [(output_path, image, encoded)]
    assert not output_path.exists()


def test_decode_custom_times_only_codec_decode_and_returns_image_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    payload = b"payload"
    coder_metadata = b"metadata"
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    returned_image = image.copy()
    clock = iter([20.0, 20.75])

    def fake_perf_counter() -> float:
        events.append("perf_counter")
        return next(clock)

    class FakeCodec:
        def decode(
            self,
            payload_arg: bytes,
            metadata_arg: bytes,
            height: int,
            width: int,
        ) -> np.ndarray:
            assert payload_arg is payload
            assert metadata_arg is coder_metadata
            assert (height, width) == (2, 3)
            events.append("decode")
            return returned_image

    monkeypatch.setattr(time, "perf_counter", fake_perf_counter)
    decoded, elapsed = own_module.decode_custom(
        payload,
        coder_metadata,
        height=2,
        width=3,
        codec=cast(Codec, FakeCodec()),
    )

    assert decoded is returned_image
    assert elapsed == 0.75
    assert events == ["perf_counter", "decode", "perf_counter"]


@pytest.mark.parametrize(
    ("context", "size_bytes", "encode_time_s", "decode_time_s", "model_bytes", "expected"),
    [
        (
            benchmark_module.BenchmarkRowContext(
                file_name="01.png",
                width=4,
                height=3,
                codec_name="Raw (PPM)",
                family="external",
            ),
            9,
            0.0,
            None,
            0,
            {
                "file": "01.png",
                "width": 4,
                "height": 3,
                "codec": "Raw (PPM)",
                "family": "external",
                "predictor": "",
                "entropy": "",
                "size_bytes": 9,
                "size_kb": 0.01,
                "bits_per_subpixel": 2.0,
                "bpp": 6.0,
                "ratio": 4.0,
                "savings_pct": 75.0,
                "encode_time_s": 0.0,
                "decode_time_s": None,
                "model_artifact_bytes": 0,
            },
        ),
        (
            benchmark_module.BenchmarkRowContext(
                file_name="02.png",
                width=5,
                height=3,
                codec_name="Own/linear/rans",
                family="custom",
                predictor="linear",
                entropy="rans",
            ),
            18,
            0.125,
            0.25,
            512,
            {
                "file": "02.png",
                "width": 5,
                "height": 3,
                "codec": "Own/linear/rans",
                "family": "custom",
                "predictor": "linear",
                "entropy": "rans",
                "size_bytes": 18,
                "size_kb": 0.02,
                "bits_per_subpixel": 3.2,
                "bpp": 9.6,
                "ratio": 2.5,
                "savings_pct": 60.0,
                "encode_time_s": 0.125,
                "decode_time_s": 0.25,
                "model_artifact_bytes": 512,
            },
        ),
    ],
    ids=["external", "custom"],
)
def test_benchmark_row_computes_exact_metrics_and_required_schema_passes(
    context: benchmark_module.BenchmarkRowContext,
    size_bytes: int,
    encode_time_s: float,
    decode_time_s: float | None,
    model_bytes: int,
    expected: dict[str, object],
) -> None:
    row = benchmark_module._benchmark_row(  # noqa: SLF001
        context,
        size_bytes=size_bytes,
        encode_time_s=encode_time_s,
        decode_time_s=decode_time_s,
        model_artifact_bytes=model_bytes,
    )

    assert list(row) == REQUIRED_COLUMNS
    assert row == expected
    assert list(SUMMARY_COLUMNS) == [
        "size_kb",
        "bits_per_subpixel",
        "bpp",
        "ratio",
        "savings_pct",
        "encode_time_s",
        "decode_time_s",
        "model_artifact_bytes",
    ]


def test_benchmark_row_keeps_model_artifact_bytes_separate_from_size_and_ratios_passes() -> None:
    context = benchmark_module.BenchmarkRowContext(
        file_name="01.png",
        width=5,
        height=3,
        codec_name="Own/linear/rans",
        family="custom",
        predictor="linear",
        entropy="rans",
    )

    without_model = benchmark_module._benchmark_row(  # noqa: SLF001
        context,
        size_bytes=18,
        encode_time_s=0.125,
        decode_time_s=0.25,
        model_artifact_bytes=0,
    )
    with_model = benchmark_module._benchmark_row(  # noqa: SLF001
        context,
        size_bytes=18,
        encode_time_s=0.125,
        decode_time_s=0.25,
        model_artifact_bytes=4096,
    )

    assert with_model["model_artifact_bytes"] == 4096
    for column in (
        "size_bytes",
        "size_kb",
        "bits_per_subpixel",
        "bpp",
        "ratio",
        "savings_pct",
    ):
        assert with_model[column] == without_model[column]


def test_composition_model_artifact_bytes_sums_only_bundle_files_passes(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    bundle_dir, _ = write_linear_bundle(models_root)
    session = CompositionSession()
    session.prepare("linear", "golomb_rice", models_root=models_root)
    session.prepare("loco_i", "golomb_rice")
    linear_selection, loco_selection = session.prepared_selections
    expected_bundle_bytes = (
        (bundle_dir / "metadata.json").stat().st_size
        + (bundle_dir / "G.joblib").stat().st_size
        + (bundle_dir / "R.joblib").stat().st_size
        + (bundle_dir / "B.joblib").stat().st_size
    )
    unprepared = SelectionKey(
        predictor_id=PredictorIdType.LINEAR,
        entropy_id=EntropyBackendIdType.RANS,
        models_root=models_root,
    )

    assert session.model_artifact_bytes(linear_selection) == expected_bundle_bytes
    assert expected_bundle_bytes > 0
    assert session.model_artifact_bytes(loco_selection) == 0
    assert session.model_artifact_bytes(unprepared) == 0


def test_benchmark_image_reuses_prepared_codecs_and_writes_complete_container_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    png_path = tmp_path / "01.png"
    prepared = _make_prepared_codecs(predictor_filter=PredictorIdType.LOCO_I)

    def fail_if_reprepared(_session: CompositionSession) -> tuple[PreparedOwnCodec, ...]:
        raise AssertionError("prepared custom codecs must be reused")

    monkeypatch.setattr(benchmark_module, "BENCHMARK_CODECS", {})
    monkeypatch.setattr(benchmark_module, "prepare_own_codecs", fail_if_reprepared)
    _install_png_io(monkeypatch, {"01.png": image})

    rows = benchmark_module.benchmark_image(png_path, tmp_path, prepared_own_codecs=prepared)

    assert len(rows) == len(prepared) == 3
    assert [row["codec"] for row in rows] == [
        "Own/loco_i/golomb_rice",
        "Own/loco_i/range",
        "Own/loco_i/rans",
    ]
    output_path = tmp_path / "out.mjc"
    header, payload = read_container(output_path)
    assert (header.width, header.height) == (3, 2)
    assert (header.predictor, header.entropy) == ("loco_i", "rans")
    assert (header.model_id, header.model_version, header.model_hash) == (None, None, None)
    assert rows[-1]["size_bytes"] == output_path.stat().st_size
    assert rows[-1]["size_bytes"] > len(payload)
    for row in rows:
        assert row["family"] == "custom"
        assert (row["width"], row["height"]) == (3, 2)
        assert cast(float, row["encode_time_s"]) >= 0.0
        assert cast(float, row["decode_time_s"]) >= 0.0
        assert row["model_artifact_bytes"] == 0


def test_benchmark_image_external_only_records_blank_decode_time_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    png_path = tmp_path / "01.png"

    def fake_external(_png_path: Path, _ppm_path: Path, _tmp_dir: Path) -> tuple[Path, float]:
        out_path = tmp_path / "external.raw"
        out_path.write_bytes(b"raw")
        return out_path, 0.5

    monkeypatch.setattr(benchmark_module, "BENCHMARK_CODECS", {"Raw (PPM)": fake_external})
    monkeypatch.setattr(benchmark_module, "get_png_dimensions", lambda _path: (3, 2))
    monkeypatch.setattr(benchmark_module, "png_to_ppm", lambda _png, _ppm: None)
    monkeypatch.setattr(benchmark_module, "read_ppm", lambda _path: image)

    rows = benchmark_module.benchmark_image(png_path, tmp_path, prepared_own_codecs=())

    assert len(rows) == 1
    assert rows[0]["codec"] == "Raw (PPM)"
    assert rows[0]["family"] == "external"
    assert rows[0]["predictor"] == ""
    assert rows[0]["entropy"] == ""
    assert rows[0]["size_bytes"] == 3
    assert rows[0]["encode_time_s"] == 0.5
    assert rows[0]["decode_time_s"] is None
    assert rows[0]["model_artifact_bytes"] == 0


def test_benchmark_image_verifies_custom_decode_and_records_both_timings_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    png_path = tmp_path / "01.png"
    prepared = _make_prepared_codecs(
        predictor_filter=PredictorIdType.LOCO_I,
    )[:1]
    clock = iter([1.0, 1.25, 2.0, 2.5])

    monkeypatch.setattr(benchmark_module, "BENCHMARK_CODECS", {})
    monkeypatch.setattr(time, "perf_counter", lambda: next(clock))
    _install_png_io(monkeypatch, {"01.png": image})

    rows = benchmark_module.benchmark_image(png_path, tmp_path, prepared_own_codecs=prepared)

    assert len(rows) == 1
    row = rows[0]
    assert row["codec"] == "Own/loco_i/golomb_rice"
    assert row["encode_time_s"] == 0.25
    assert row["decode_time_s"] == 0.5
    output_path = tmp_path / "out.mjc"
    assert row["size_bytes"] == output_path.stat().st_size
    header, payload = read_container(output_path)
    assert row["size_bytes"] == len(output_path.read_bytes())
    assert row["size_bytes"] > len(payload)
    assert header.payload_length == len(payload) > 0


def test_benchmark_image_rejects_lossy_custom_decode_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    png_path = tmp_path / "01.png"
    prepared = _make_prepared_codecs(
        fail_decode=True,
        predictor_filter=PredictorIdType.LOCO_I,
    )[:1]

    monkeypatch.setattr(benchmark_module, "BENCHMARK_CODECS", {})
    _install_png_io(monkeypatch, {"01.png": image})

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Custom codec 'Own/loco_i/golomb_rice' failed lossless decode verification for 01.png."
        ),
    ) as exc_info:
        benchmark_module.benchmark_image(png_path, tmp_path, prepared_own_codecs=prepared)
    assert str(exc_info.value) == (
        "Custom codec 'Own/loco_i/golomb_rice' failed lossless decode verification for 01.png."
    )


def test_benchmark_parser_and_limit_selection_passes(tmp_path: Path) -> None:
    parser = build_parser()
    default_args = parser.parse_args(["benchmark", str(tmp_path)])
    assert default_args.limit is None
    assert default_args.models_root == Path("models")
    assert parser.parse_args(["benchmark", str(tmp_path), "--limit", "2"]).limit == 2
    models_root = tmp_path / "alt-models"
    assert (
        parser.parse_args(
            ["benchmark", str(tmp_path), "--models-root", str(models_root)]
        ).models_root
        == models_root
    )


def _assert_csv_matrix_schema_and_rows(
    out: Path,
    df: pd.DataFrame,
    expected_codecs: list[str],
) -> None:
    assert out.is_file()
    assert list(df.columns) == REQUIRED_COLUMNS
    assert len(df) == 2 * 18
    assert list(df["file"]) == ["01.png"] * 18 + ["02.png"] * 18
    assert list(df["codec"]) == expected_codecs * 2
    assert list(df["family"]) == (["external"] * 6 + ["custom"] * 12) * 2

    with out.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == REQUIRED_COLUMNS
        csv_rows = list(reader)
    assert len(csv_rows) == 36
    for row in csv_rows:
        if row["family"] == "external":
            assert row["predictor"] == ""
            assert row["entropy"] == ""
            assert row["decode_time_s"] == ""
            assert row["model_artifact_bytes"] == "0"
            assert row["encode_time_s"] != ""
        else:
            predictor, entropy = row["codec"].removeprefix("Own/").split("/")
            assert row["predictor"] == predictor
            assert row["entropy"] == entropy
            assert float(row["encode_time_s"]) >= 0.0
            assert float(row["decode_time_s"]) >= 0.0
            assert (
                int(row["model_artifact_bytes"]) == MODEL_ARTIFACT_BYTES[PredictorIdType(predictor)]
            )
        size_bytes = int(row["size_bytes"])
        width = int(row["width"])
        height = int(row["height"])
        raw_bytes = width * height * 3
        assert float(row["size_kb"]) == round(size_bytes / 1024, 2)
        assert float(row["bits_per_subpixel"]) == round(size_bytes * 8 / raw_bytes, 3)
        assert float(row["bpp"]) == round(size_bytes * 8 / (width * height), 3)
        assert float(row["ratio"]) == round(raw_bytes / size_bytes, 3)
        assert float(row["savings_pct"]) == round((1 - size_bytes / raw_bytes) * 100, 2)
        if row["family"] == "custom":
            assert size_bytes > raw_bytes


def _assert_frame_timing_and_model_bytes(
    df: pd.DataFrame,
    external_calls: list[tuple[str, str, int]],
) -> None:
    assert df.loc[df["family"] == "external", "decode_time_s"].isna().all()
    assert df.loc[df["family"] == "custom", "decode_time_s"].notna().all()
    assert df.loc[df["family"] == "custom", "encode_time_s"].ge(0.0).all()
    assert df.loc[df["family"] == "custom", "decode_time_s"].ge(0.0).all()
    for predictor in ("linear", "gbdt", "masked_cnn"):
        rows = df[df["predictor"] == predictor]
        assert len(rows) == 2 * 3
        assert set(rows["model_artifact_bytes"]) == {
            MODEL_ARTIFACT_BYTES[PredictorIdType(predictor)]
        }
    loco_rows = df[df["predictor"] == "loco_i"]
    assert len(loco_rows) == 2 * 3
    assert set(loco_rows["model_artifact_bytes"]) == {0}
    assert list(external_calls) == [
        (file_name, codec_name, 4 + index + (3 if file_name == "02.png" else 0))
        for file_name in ("01.png", "02.png")
        for index, codec_name in enumerate(EXTERNAL_CODECS)
    ]


def _assert_summary_means(output: str, df: pd.DataFrame, expected_codecs: list[str]) -> None:
    lines = output.splitlines()
    header_index = lines.index("=== ŚREDNIE WYNIKI BENCHMARKU ===")
    parsed_summary: dict[str, list[float | None]] = {}
    for line in lines[header_index + 1 :]:
        stripped = line.strip()
        matched = next(
            (codec for codec in expected_codecs if stripped.startswith(codec)),
            None,
        )
        if matched is None:
            continue
        tokens = stripped[len(matched) :].split()
        assert len(tokens) == len(SUMMARY_COLUMNS)
        parsed_summary[matched] = [None if token == "NaN" else float(token) for token in tokens]
    assert list(parsed_summary) == expected_codecs
    expected_summary = df.groupby("codec", sort=False)[list(SUMMARY_COLUMNS)].mean().round(2)
    for codec_name, values in parsed_summary.items():
        for column, value in zip(SUMMARY_COLUMNS, values, strict=True):
            expected_value = expected_summary.loc[codec_name, column]
            if pd.isna(expected_value):
                assert value is None
            else:
                assert value == pytest.approx(cast(float, expected_value))


def test_run_benchmark_writes_complete_matrix_csv_schema_order_and_summary_passes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    folder = tmp_path / "images"
    folder.mkdir()
    for name in ("02.png", "01.png"):
        (folder / name).write_bytes(b"")
    images = {
        "01.png": build_image(height=2, width=3, seed=DEFAULT_SEED),
        "02.png": build_image(height=2, width=3, seed=DEFAULT_SEED + 1),
    }
    external_calls: list[tuple[str, str, int]] = []
    sessions: list[_FakeCompositionSession] = []

    def make_session() -> CompositionSession:
        session = _FakeCompositionSession()
        sessions.append(session)
        return session

    monkeypatch.setattr(benchmark_module, "check_dependencies", lambda: None)
    monkeypatch.setattr(benchmark_module, "CompositionSession", make_session)
    monkeypatch.setattr(
        benchmark_module,
        "BENCHMARK_CODECS",
        _fake_external_codecs(external_calls),
    )
    _install_png_io(monkeypatch, images)
    models_root = tmp_path / "models-root"
    out = tmp_path / "results" / "benchmark_results.csv"

    df = benchmark_module.run_benchmark(
        BenchmarkRequest(folder=folder, out=out, models_root=models_root)
    )

    assert len(sessions) == 1
    assert len(sessions[0].prepare_calls) == len(CUSTOM_CODECS)
    assert all(call.models_root == models_root for call in sessions[0].prepare_calls)
    expected_codecs = [*EXTERNAL_CODECS, *CUSTOM_CODECS]
    _assert_csv_matrix_schema_and_rows(out, df, expected_codecs)
    _assert_frame_timing_and_model_bytes(df, external_calls)
    _assert_summary_means(capsys.readouterr().out, df, expected_codecs)


def test_run_benchmark_prepares_one_session_before_image_iteration_and_reuses_codecs_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for name in ("01.png", "02.png"):
        (tmp_path / name).write_bytes(b"")
    sessions: list[_FakeCompositionSession] = []
    seen_prepared: list[tuple[PreparedOwnCodec, ...]] = []

    def make_session() -> CompositionSession:
        session = _FakeCompositionSession()
        sessions.append(session)
        return session

    def fake_benchmark_image(
        png_path: Path,
        _tmp_dir: Path,
        *,
        prepared_own_codecs: tuple[PreparedOwnCodec, ...] | None = None,
    ) -> list[dict[str, object]]:
        assert prepared_own_codecs is not None
        seen_prepared.append(prepared_own_codecs)
        return [_fake_benchmark_row(png_path.name)]

    monkeypatch.setattr(benchmark_module, "check_dependencies", lambda: None)
    monkeypatch.setattr(benchmark_module, "CompositionSession", make_session)
    monkeypatch.setattr(benchmark_module, "benchmark_image", fake_benchmark_image)
    df = benchmark_module.run_benchmark(
        BenchmarkRequest(
            folder=tmp_path,
            out=tmp_path / "out.csv",
            models_root=tmp_path / "models-root",
        )
    )

    assert len(sessions) == 1
    assert len(sessions[0].prepare_calls) == len(CUSTOM_CODECS)
    assert len(seen_prepared) == 2
    assert seen_prepared[0] is seen_prepared[1]
    assert len(seen_prepared[0]) == len(CUSTOM_CODECS)
    for prepared_entry, spec in zip(seen_prepared[0], OWN_CODECS.values(), strict=True):
        assert prepared_entry.selection.predictor_id is spec.predictor_id
        assert prepared_entry.selection.entropy_id is spec.entropy_id
        assert prepared_entry.model_artifact_bytes == MODEL_ARTIFACT_BYTES[spec.predictor_id]
    assert list(df["file"]) == ["01.png", "02.png"]


@pytest.mark.parametrize(
    ("case", "expected_fragment"),
    [
        ("limit-exceeds-count", "exceeds the number of PNG files (2)"),
        ("no-png-files", "Nie znaleziono plików .png"),
        ("missing-folder", "Nie znaleziono plików .png"),
    ],
    ids=["limit-exceeds-count", "no-png-files", "missing-folder"],
)
def test_run_benchmark_rejects_limit_exceeding_count_and_missing_images_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    case: str,
    expected_fragment: str,
) -> None:
    monkeypatch.setattr(benchmark_module, "check_dependencies", lambda: None)

    def fail_if_called(
        _png_path: Path,
        _tmp_dir: Path,
        *,
        prepared_own_codecs: tuple[PreparedOwnCodec, ...] | None = None,
    ) -> list[dict[str, object]]:
        _ = prepared_own_codecs
        raise AssertionError("benchmark_image should not be called")

    monkeypatch.setattr(benchmark_module, "benchmark_image", fail_if_called)
    folder = tmp_path / "missing-folder" if case == "missing-folder" else tmp_path
    if case == "no-png-files":
        folder.mkdir(exist_ok=True)
    elif case == "limit-exceeds-count":
        for name in ("01.png", "02.png"):
            (folder / name).write_bytes(b"")
    limit = 3 if case == "limit-exceeds-count" else None
    with pytest.raises(SystemExit) as exc_info:
        benchmark_module.run_benchmark(
            BenchmarkRequest(folder=folder, out=tmp_path / "out.csv", limit=limit)
        )
    assert exc_info.value.code == 1
    captured = capsys.readouterr().err
    assert expected_fragment in captured
    assert str(folder) in captured


def test_prepare_own_codecs_missing_models_root_names_path_and_method_fails(
    tmp_path: Path,
) -> None:
    missing_root = tmp_path / "missing-models"

    with pytest.raises(ModelArtifactError) as exc_info:
        prepare_own_codecs(CompositionSession(), models_root=missing_root)

    message = str(exc_info.value)
    assert "Model bundle directory does not exist" in message
    assert str(missing_root / "linear" / "v1") in message
    assert "linear" in message


def test_prepare_own_codecs_invalid_bundle_names_path_and_fails(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    bundle_dir = build_model_bundle(models_root, method="linear", mismatch="missing_channel")

    with pytest.raises(ModelArtifactError) as exc_info:
        prepare_own_codecs(CompositionSession(), models_root=models_root)

    message = str(exc_info.value)
    assert str(bundle_dir) in message
    assert "R.joblib" in message
