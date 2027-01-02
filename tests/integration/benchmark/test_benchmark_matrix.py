import csv
import importlib.util
import shutil
from pathlib import Path

import pandas as pd
import pytest

from jpg_compress.cli.benchmark import run_benchmark
from jpg_compress.codecs import BENCHMARK_CODECS, OWN_CODECS
from jpg_compress.contracts import BenchmarkRequest, PredictorIdType
from tests.factories import (
    DEFAULT_SEED,
    build_image,
    write_gbdt_bundle,
    write_linear_bundle,
    write_masked_cnn_bundle,
    write_png,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None
TORCH_SKIP_REASON = (
    "torch is not installed; run `uv sync --group models` to enable masked_cnn bundle benchmark"
)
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


def _assert_csv_rows_match_contract(
    out: Path,
    expected_model_bytes: dict[PredictorIdType, int],
) -> None:
    with out.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == REQUIRED_COLUMNS
        csv_rows = list(reader)
    assert len(csv_rows) == 24
    for row in csv_rows:
        size_bytes = int(row["size_bytes"])
        width = int(row["width"])
        height = int(row["height"])
        raw_bytes = width * height * 3
        assert (width, height) == (4, 3)
        assert size_bytes > 0
        assert float(row["size_kb"]) == round(size_bytes / 1024, 2)
        assert float(row["bits_per_subpixel"]) == round(size_bytes * 8 / raw_bytes, 3)
        assert float(row["bpp"]) == round(size_bytes * 8 / (width * height), 3)
        assert float(row["ratio"]) == round(raw_bytes / size_bytes, 3)
        assert float(row["savings_pct"]) == round((1 - size_bytes / raw_bytes) * 100, 2)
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
            assert float(row["encode_time_s"]) > 0.0
            assert float(row["decode_time_s"]) > 0.0
            assert (
                int(row["model_artifact_bytes"]) == expected_model_bytes[PredictorIdType(predictor)]
            )


def _assert_frame_matrix_contract(
    df: pd.DataFrame,
    expected_model_bytes: dict[PredictorIdType, int],
) -> None:
    data = df
    assert list(data.columns) == REQUIRED_COLUMNS
    assert len(data) == 2 * 12
    external_codecs = list(BENCHMARK_CODECS)
    custom_codecs = list(OWN_CODECS)
    assert len(external_codecs) == 6
    assert len(custom_codecs) == 6
    assert list(data["file"]) == ["01.png"] * 12 + ["02.png"] * 12
    assert list(data["codec"]) == [*external_codecs, *custom_codecs] * 2
    external_rows = data[data["family"] == "external"]
    assert external_rows.loc[external_rows["codec"] == "Raw (PPM)", "encode_time_s"].eq(0.0).all()
    assert external_rows.loc[external_rows["codec"] == "PNG (orig)", "encode_time_s"].eq(0.0).all()
    assert external_rows["decode_time_s"].isna().all()
    custom_rows = data[data["family"] == "custom"]
    assert custom_rows["encode_time_s"].gt(0.0).all()
    assert custom_rows["decode_time_s"].gt(0.0).all()
    combinations_per_image = {
        PredictorIdType.LOCO_I: 3,
        PredictorIdType.LINEAR: 1,
        PredictorIdType.GBDT: 1,
        PredictorIdType.MASKED_CNN: 1,
    }
    for predictor, expected_bytes in expected_model_bytes.items():
        predictor_rows = data[data["predictor"] == predictor.value]
        assert len(predictor_rows) == 2 * combinations_per_image[predictor]
        assert set(predictor_rows["model_artifact_bytes"]) == {expected_bytes}


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg not installed (required for JPEG-LS baseline)",
)
@pytest.mark.skipif(
    shutil.which("optipng") is None,
    reason="optipng not installed (required for PNG opt baseline)",
)
@pytest.mark.skipif(
    shutil.which("cjpeg") is None,
    reason="cjpeg not installed (required for JPEG/LJPEG baselines)",
)
@pytest.mark.skipif(not HAS_TORCH, reason=TORCH_SKIP_REASON)
@pytest.mark.integration
def test_benchmark_matrix_tiny_png_and_bundles_writes_csv_and_lossless_roundtrip_passes(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "images"
    folder.mkdir()
    write_png(folder / "01.png", build_image(height=3, width=4, seed=DEFAULT_SEED), filter_type=1)
    write_png(
        folder / "02.png",
        build_image(height=3, width=4, seed=DEFAULT_SEED + 1),
        filter_type=4,
    )
    models_root = tmp_path / "models"
    write_linear_bundle(models_root)
    write_gbdt_bundle(models_root)
    write_masked_cnn_bundle(models_root)
    expected_model_bytes = {
        PredictorIdType.LOCO_I: 0,
        PredictorIdType.LINEAR: sum(
            path.stat().st_size for path in (models_root / "linear" / "v1").iterdir()
        ),
        PredictorIdType.GBDT: sum(
            path.stat().st_size for path in (models_root / "gbdt" / "v1").iterdir()
        ),
        PredictorIdType.MASKED_CNN: sum(
            path.stat().st_size for path in (models_root / "masked_cnn" / "v1").iterdir()
        ),
    }
    out = tmp_path / "results" / "benchmark_results.csv"

    df = run_benchmark(BenchmarkRequest(folder=folder, out=out, models_root=models_root))

    assert out.is_file()
    _assert_frame_matrix_contract(df, expected_model_bytes)
    _assert_csv_rows_match_contract(out, expected_model_bytes)
