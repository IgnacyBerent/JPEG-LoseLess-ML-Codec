import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from jpg_compress.cli.composition import decode_image, encode_image
from jpg_compress.contracts import EntropyBackendIdType, PredictorIdType
from jpg_compress.format import read_container, validate_bundle
from jpg_compress.training.__main__ import main as training_main
from jpg_compress.training.dataset import load_dataset_image
from tests.factories import DEFAULT_SEED, build_kodak_png_dataset

ROOT = Path(__file__).resolve().parents[3]
DATASET_IMAGE = ROOT / "dataset" / "01.png"
DATASET_SKIP_REASON = "Kodak dataset image dataset/01.png unavailable"
CHECKPOINT_COMBINATIONS = (
    ("loco_i", "golomb_rice"),
    ("loco_i", "range"),
    ("loco_i", "rans"),
    ("linear", "golomb_rice"),
    ("linear", "range"),
    ("linear", "rans"),
)


@dataclass(frozen=True, slots=True)
class Checkpoint3Setup:
    root: Path
    models_root: Path
    bundle_dir: Path
    bundle_hash: str
    original: np.ndarray
    metadata_path: Path


@pytest.fixture(scope="module")
def checkpoint3_setup(tmp_path_factory: pytest.TempPathFactory) -> Checkpoint3Setup:
    root = tmp_path_factory.mktemp("checkpoint3")
    dataset_dir = root / "dataset"
    build_kodak_png_dataset(
        dataset_dir,
        height=2,
        width=2,
        seed=DEFAULT_SEED,
        cycle_filters=True,
    )
    models_root = root / "models"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="An ill-conditioned matrix detected.*")
        code = training_main(
            [
                "--method",
                "linear",
                "--dataset",
                str(dataset_dir),
                "--models-root",
                str(models_root),
                "--version",
                "v1",
            ]
        )
    assert code == 0
    bundle_dir = models_root / "linear" / "v1"
    metadata = validate_bundle(
        bundle_dir,
        expected_method="linear",
        expected_version="v1",
    )
    original = load_dataset_image(DATASET_IMAGE).image
    return Checkpoint3Setup(
        root=root,
        models_root=models_root,
        bundle_dir=bundle_dir,
        bundle_hash=metadata.bundle_hash,
        original=original,
        metadata_path=bundle_dir / "metadata.json",
    )


@pytest.mark.skipif(not DATASET_IMAGE.is_file(), reason=DATASET_SKIP_REASON)
@pytest.mark.integration
@pytest.mark.parametrize(
    ("predictor_id", "entropy_id"),
    CHECKPOINT_COMBINATIONS,
    ids=[f"{predictor}-{entropy}" for predictor, entropy in CHECKPOINT_COMBINATIONS],
)
def test_checkpoint3_benchmark_roundtrip_size_bits_and_timing_passes(
    checkpoint3_setup: Checkpoint3Setup,
    tmp_path: Path,
    predictor_id: str,
    entropy_id: str,
) -> None:
    container = tmp_path / f"{predictor_id}-{entropy_id}.mjc"
    models_root = checkpoint3_setup.models_root if predictor_id == "linear" else None

    encode_start = time.perf_counter()
    encode_image(
        checkpoint3_setup.original,
        container,
        predictor_id=predictor_id,
        entropy_id=entropy_id,
        models_root=models_root,
    )
    encode_seconds = time.perf_counter() - encode_start
    decode_start = time.perf_counter()
    decoded = decode_image(container, models_root=models_root)
    decode_seconds = time.perf_counter() - decode_start

    header, payload = read_container(container)
    height, width, channels = checkpoint3_setup.original.shape
    size_bytes = container.stat().st_size
    bits_per_subpixel = size_bytes * 8 / (height * width * channels)

    np.testing.assert_array_equal(decoded, checkpoint3_setup.original)
    assert header.version == 2
    assert (header.width, header.height, header.channels, header.bit_depth) == (
        width,
        height,
        channels,
        8,
    )
    assert header.predictor is PredictorIdType(predictor_id)
    assert header.entropy is EntropyBackendIdType(entropy_id)
    if predictor_id == "linear":
        assert (header.model_id, header.model_version, header.model_hash) == (
            "linear",
            "v1",
            checkpoint3_setup.bundle_hash,
        )
    else:
        assert (header.model_id, header.model_version, header.model_hash) == (None, None, None)
    assert header.payload_length == len(payload) > 0
    assert checkpoint3_setup.metadata_path.is_file()
    assert container.stat().st_size == len(container.read_bytes())
    assert size_bytes > 0
    assert math.isfinite(bits_per_subpixel)
    assert bits_per_subpixel > 0
    assert encode_seconds > 0
    assert decode_seconds > 0
