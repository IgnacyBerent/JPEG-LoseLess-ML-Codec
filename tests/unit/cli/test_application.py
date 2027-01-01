from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from jpg_compress.cli import application as application_module
from jpg_compress.cli.application import compress_file
from jpg_compress.contracts import CompressRequest, EntropyBackendIdType, PredictorIdType


def test_compress_file_rejects_explicit_model_for_loco_i_before_file_or_codec_work_fails(
    mocker: MockerFixture,
    tmp_path: Path,
) -> None:
    read_image = mocker.patch.object(
        application_module,
        "read_image",
        side_effect=AssertionError("image must not be read"),
    )
    construct_codec = mocker.patch(
        "jpg_compress.cli.composition.Codec",
        side_effect=AssertionError("codec must not be constructed"),
    )
    source = tmp_path / "missing.ppm"
    output = tmp_path / "must-not-exist.mjc"

    with pytest.raises(ValueError, match="requires no model"):
        compress_file(
            CompressRequest(
                input=source,
                output=output,
                predictor=PredictorIdType.LOCO_I,
                entropy=EntropyBackendIdType.GOLOMB_RICE,
                model_path=Path("models/linear/v1"),
            )
        )

    read_image.assert_not_called()
    construct_codec.assert_not_called()
    assert not output.exists()
