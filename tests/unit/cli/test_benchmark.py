import re
import time
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from jpg_compress.cli import benchmark as benchmark_module, composition as composition_module
from jpg_compress.cli.benchmark import CODECS, PreparedOwnCodec, prepare_own_codecs
from jpg_compress.cli.composition import CompositionSession, SelectionKey, decode_image
from jpg_compress.cli.main import build_parser
from jpg_compress.codecs import BENCHMARK_CODECS, OWN_CODECS, OwnCodecSpec, own as own_module
from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.contracts import (
    BenchmarkRequest,
    ContextModelIdType,
    EntropyBackendIdType,
    ModelBundleMetadataSchema,
    PredictorIdType,
)
from jpg_compress.format import read_container
from tests.factories import DEFAULT_SEED, build_image, write_linear_bundle

EXTERNAL_CODECS = [
    "Raw (PPM)",
    "PNG (orig)",
    "PNG (opt)",
    "JPG (Q95)",
    "LJPEG (p4)",
    "JPEG-LS",
]


@pytest.fixture(autouse=True)
def tiny_linear_models(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> ModelBundleMetadataSchema:
    models_root = tmp_path / "models"
    _, metadata = write_linear_bundle(models_root)
    monkeypatch.setattr(composition_module, "MODELS_DIR_NAME", str(models_root))
    return metadata


class _RecordingSession(CompositionSession):
    def __init__(self, events: list[object], prepared_codecs: list[Codec]) -> None:
        super().__init__()
        self._events = events
        self._prepared_codecs = prepared_codecs
        events.append("session")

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
        self._events.append("prepare")
        codec = super().prepare(
            predictor_id,
            entropy_id,
            context_model_id,
            model=model,
            models_root=models_root,
            bit_depth=bit_depth,
        )
        self._prepared_codecs.append(codec)
        return codec


def _fake_benchmark_row(file_name: str) -> dict[str, object]:
    return {
        "file": file_name,
        "width": 1,
        "height": 1,
        "codec": "Raw (PPM)",
        "size_bytes": 3,
        "size_kb": 0.0,
        "bpp": 24.0,
        "ratio": 1.0,
        "savings_pct": 0.0,
        "time_s": 0.0,
        "mp_per_s": 1.0,
    }


def test_codec_registries_and_prepare_own_codecs_use_session_cache_passes(
    tiny_linear_models: ModelBundleMetadataSchema,
) -> None:
    assert list(BENCHMARK_CODECS) == EXTERNAL_CODECS
    assert list(OWN_CODECS) == [
        "Own/loco_i/golomb_rice",
        "Own/loco_i/range",
        "Own/loco_i/rans",
        "Own/linear/golomb_rice",
        "Own/linear/range",
        "Own/linear/rans",
    ]
    assert list(CODECS) == [
        *EXTERNAL_CODECS,
        "Own/loco_i/golomb_rice",
        "Own/loco_i/range",
        "Own/loco_i/rans",
        "Own/linear/golomb_rice",
        "Own/linear/range",
        "Own/linear/rans",
    ]
    expected_specs = {
        "Own/loco_i/golomb_rice": (PredictorIdType.LOCO_I, EntropyBackendIdType.GOLOMB_RICE),
        "Own/loco_i/range": (PredictorIdType.LOCO_I, EntropyBackendIdType.RANGE),
        "Own/loco_i/rans": (PredictorIdType.LOCO_I, EntropyBackendIdType.RANS),
        "Own/linear/golomb_rice": (PredictorIdType.LINEAR, EntropyBackendIdType.GOLOMB_RICE),
        "Own/linear/range": (PredictorIdType.LINEAR, EntropyBackendIdType.RANGE),
        "Own/linear/rans": (PredictorIdType.LINEAR, EntropyBackendIdType.RANS),
    }
    for name, (predictor_id, entropy_id) in expected_specs.items():
        spec = OWN_CODECS[name]
        assert isinstance(spec, OwnCodecSpec)
        assert spec.predictor_id is predictor_id
        assert spec.entropy_id is entropy_id
        assert spec.context_model_id is ContextModelIdType.SHARED_CAUSAL
        assert (spec.model, spec.models_root) == (None, None)
        assert CODECS[name] is spec

    session = CompositionSession()
    prepared = prepare_own_codecs(session)
    selections: list[SelectionKey] = []
    for name, spec in OWN_CODECS.items():
        selection = SelectionKey.from_components(
            spec.predictor_id,
            spec.entropy_id,
            spec.context_model_id,
            model=spec.model,
            models_root=spec.models_root,
        )
        selections.append(selection)
        prepared_entry = prepared[len(selections) - 1]
        expected_selection = session.selection_with_model_reference(selection)
        assert prepared_entry.name == name
        assert prepared_entry.selection == expected_selection
        if spec.predictor_id is PredictorIdType.LINEAR:
            assert prepared_entry.selection.model_id == "linear"
            assert prepared_entry.selection.model_version == tiny_linear_models.version
            assert prepared_entry.selection.model_hash == tiny_linear_models.bundle_hash
        else:
            assert prepared_entry.selection == selection
            assert prepared_entry.selection.model_id is None
            assert prepared_entry.selection.model_version is None
            assert prepared_entry.selection.model_hash is None
        assert prepared_entry.codec is session.prepare(
            spec.predictor_id,
            spec.entropy_id,
            spec.context_model_id,
            model=spec.model,
            models_root=spec.models_root,
        )
    assert len(prepared) == len(OWN_CODECS)
    assert session.prepared_selections == tuple(selections)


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
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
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


@pytest.mark.parametrize("mode", ["own", "external-only"], ids=["own", "external-only"])
def test_benchmark_image_reuses_prepared_codec_and_writes_complete_container_passes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    tiny_linear_models: ModelBundleMetadataSchema,
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    png_path = tmp_path / "input.png"
    if mode == "own":
        session = CompositionSession()
        prepared = prepare_own_codecs(session)

        def fail_if_reprepared(_session: CompositionSession) -> tuple[PreparedOwnCodec, ...]:
            raise AssertionError("prepared custom codecs must be reused")

        monkeypatch.setattr(benchmark_module, "BENCHMARK_CODECS", {})
        monkeypatch.setattr(benchmark_module, "prepare_own_codecs", fail_if_reprepared)
    else:
        prepared = ()

        def fake_external(_png_path: Path, _ppm_path: Path, _tmp_dir: Path) -> tuple[Path, float]:
            out_path = tmp_path / "external.raw"
            out_path.write_bytes(b"raw")
            return out_path, 0.5

        monkeypatch.setattr(benchmark_module, "BENCHMARK_CODECS", {"Raw (PPM)": fake_external})
    monkeypatch.setattr(benchmark_module, "get_png_dimensions", lambda _path: (3, 2))
    monkeypatch.setattr(benchmark_module, "png_to_ppm", lambda _png, _ppm: None)
    monkeypatch.setattr(benchmark_module, "read_ppm", lambda _path: image)

    rows = benchmark_module.benchmark_image(png_path, tmp_path, prepared_own_codecs=prepared)

    if mode == "own":
        assert [entry.name for entry in prepared] == list(OWN_CODECS)
        assert len(rows) == len(prepared) == len(OWN_CODECS)
        output_path = tmp_path / "out.mjc"
        for row, prepared_entry in zip(rows, prepared, strict=True):
            assert row["codec"] == prepared_entry.name
            assert (row["width"], row["height"]) == (3, 2)
            assert cast(int, row["size_bytes"]) > 0
            assert cast(float, row["time_s"]) >= 0.0
        header, _ = read_container(output_path)
        assert (header.width, header.height) == (3, 2)
        assert (header.predictor, header.entropy) == ("linear", "rans")
        assert (header.model_id, header.model_version, header.model_hash) == (
            "linear",
            "v1",
            tiny_linear_models.bundle_hash,
        )
        np.testing.assert_array_equal(decode_image(output_path), image)
    else:
        assert len(rows) == 1
        assert rows[0]["codec"] == "Raw (PPM)"
        assert rows[0]["size_bytes"] == 3
        assert rows[0]["time_s"] == 0.5


def test_benchmark_parser_and_limit_selection_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    parser = build_parser()
    assert parser.parse_args(["benchmark", str(tmp_path), "--limit", "2"]).limit == 2
    assert parser.parse_args(["benchmark", str(tmp_path)]).limit is None

    for name in ("03.png", "01.png", "02.png"):
        (tmp_path / name).write_bytes(b"")
    calls: list[str] = []

    def fake_benchmark_image(
        png_path: Path,
        _tmp_dir: Path,
        *,
        prepared_own_codecs: tuple[PreparedOwnCodec, ...] | None = None,
    ) -> list[dict[str, object]]:
        assert prepared_own_codecs is not None
        calls.append(png_path.name)
        return [_fake_benchmark_row(png_path.name)]

    monkeypatch.setattr(benchmark_module, "check_dependencies", lambda: None)
    monkeypatch.setattr(benchmark_module, "benchmark_image", fake_benchmark_image)
    out = tmp_path / "out.csv"
    df = benchmark_module.run_benchmark(BenchmarkRequest(folder=tmp_path, out=out, limit=2))
    assert calls == ["01.png", "02.png"]
    assert list(df["file"]) == ["01.png", "02.png"]
    assert out.is_file()


def test_run_benchmark_prepares_one_session_before_image_iteration_and_reuses_codecs_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("01.png", "02.png"):
        (tmp_path / name).write_bytes(b"")
    events: list[object] = []
    prepared_codecs: list[Codec] = []
    sessions: list[_RecordingSession] = []

    def make_session() -> CompositionSession:
        session = _RecordingSession(events, prepared_codecs)
        sessions.append(session)
        return session

    seen_prepared: list[tuple[PreparedOwnCodec, ...]] = []

    def fake_benchmark_image(
        png_path: Path,
        _tmp_dir: Path,
        *,
        prepared_own_codecs: tuple[PreparedOwnCodec, ...] | None = None,
    ) -> list[dict[str, object]]:
        assert prepared_own_codecs is not None
        events.append("image")
        seen_prepared.append(prepared_own_codecs)
        return [_fake_benchmark_row(png_path.name)]

    monkeypatch.setattr(benchmark_module, "check_dependencies", lambda: None)
    monkeypatch.setattr(benchmark_module, "CompositionSession", make_session)
    monkeypatch.setattr(benchmark_module, "benchmark_image", fake_benchmark_image)
    df = benchmark_module.run_benchmark(BenchmarkRequest(folder=tmp_path, out=tmp_path / "out.csv"))
    assert len(sessions) == 1
    assert events == ["session", *(["prepare"] * len(OWN_CODECS)), "image", "image"]
    assert len(seen_prepared) == 2
    assert seen_prepared[0] is seen_prepared[1]
    assert len(seen_prepared[0]) == len(prepared_codecs) == len(OWN_CODECS)
    for prepared_entry, codec in zip(seen_prepared[0], prepared_codecs, strict=True):
        assert prepared_entry.codec is codec
    assert list(df["file"]) == ["01.png", "02.png"]


@pytest.mark.parametrize("case", ["limit-exceeds-count", "no-png-files"], ids=lambda case: case)
def test_run_benchmark_rejects_limit_exceeding_count_and_missing_images_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    case: str,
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
    if case == "no-png-files":
        with pytest.raises(SystemExit) as exc_info:
            benchmark_module.run_benchmark(
                BenchmarkRequest(folder=tmp_path, out=tmp_path / "out.csv")
            )
        assert exc_info.value.code == 1
        assert "Nie znaleziono plików .png" in capsys.readouterr().err
        return
    for name in ("01.png", "02.png"):
        (tmp_path / name).write_bytes(b"")
    with pytest.raises(SystemExit) as exc_info:
        benchmark_module.run_benchmark(
            BenchmarkRequest(folder=tmp_path, out=tmp_path / "out.csv", limit=3)
        )
    assert exc_info.value.code == 1
    assert "exceeds the number of PNG files (2)" in capsys.readouterr().err
