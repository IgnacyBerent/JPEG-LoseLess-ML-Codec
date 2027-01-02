import re
from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from jpg_compress.cli import application as application_module
from jpg_compress.cli.application import (
    compress_file,
    decompress_file,
    validate_compress_request,
    validate_decompress_request,
)
from jpg_compress.contracts import (
    CompressRequest,
    DecompressRequest,
    EntropyBackendIdType,
    PredictorIdType,
)
from tests.factories import DEFAULT_SEED, build_image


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


@pytest.mark.parametrize(
    ("model_path", "expected_model"),
    [
        (None, None),
        (Path("custom/bundle"), "custom/bundle"),
    ],
    ids=["default-models-root", "explicit-model-path"],
)
def test_compress_file_forwards_selection_options_to_composition_root_passes(
    mocker: MockerFixture,
    tmp_path: Path,
    model_path: Path | None,
    expected_model: str | None,
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    source = tmp_path / "input.ppm"
    output = tmp_path / "output.mjc"
    models_root = tmp_path / "models"
    session_class = mocker.patch.object(application_module, "CompositionSession")
    session = session_class.return_value
    read_image = mocker.patch.object(application_module, "read_image", return_value=image)
    encode_image = mocker.patch.object(application_module, "encode_image")

    compress_file(
        CompressRequest(
            input=source,
            output=output,
            predictor=PredictorIdType.LINEAR,
            entropy=EntropyBackendIdType.RANGE,
            model_path=model_path,
            models_root=models_root,
        )
    )

    session_class.assert_called_once_with()
    session.prepare.assert_called_once_with(
        PredictorIdType.LINEAR,
        EntropyBackendIdType.RANGE,
        model=expected_model,
        models_root=models_root,
    )
    read_image.assert_called_once_with(source)
    assert encode_image.call_count == 1
    args, kwargs = encode_image.call_args
    assert args == (image, output)
    assert kwargs == {
        "predictor_id": PredictorIdType.LINEAR,
        "entropy_id": EntropyBackendIdType.RANGE,
        "model": expected_model,
        "models_root": models_root,
        "session": session,
    }


def test_decompress_file_derives_components_from_header_and_writes_via_io_wrapper_passes(
    mocker: MockerFixture,
    tmp_path: Path,
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    container = tmp_path / "input.mjc"
    output = tmp_path / "decoded.png"
    models_root = tmp_path / "models"
    session_class = mocker.patch.object(application_module, "CompositionSession")
    session = session_class.return_value
    decode_image = mocker.patch.object(application_module, "decode_image", return_value=image)
    write_image = mocker.patch.object(application_module, "write_image")

    decompress_file(
        DecompressRequest(
            input=container,
            output=output,
            models_root=models_root,
        )
    )

    session_class.assert_called_once_with()
    decode_image.assert_called_once_with(
        container,
        models_root=models_root,
        session=session,
    )
    write_image.assert_called_once_with(output, image)


def test_decompress_file_leaves_no_output_when_decode_fails_fails(
    mocker: MockerFixture,
    tmp_path: Path,
) -> None:
    container = tmp_path / "input.mjc"
    output = tmp_path / "must-not-exist.ppm"
    message = (
        "Decoded sample out of range at (channel=0, row=0, col=0): "
        "256 is not in [0, 255]; corrupt or mismatched payload."
    )
    mocker.patch.object(application_module, "decode_image", side_effect=ValueError(message))
    write_image = mocker.patch.object(
        application_module,
        "write_image",
        side_effect=AssertionError("output must not be written"),
    )

    with pytest.raises(ValueError, match=re.escape(message)):
        decompress_file(DecompressRequest(input=container, output=output))

    write_image.assert_not_called()
    assert not output.exists()


def test_compress_file_leaves_no_output_when_encoding_fails_fails(
    mocker: MockerFixture,
    tmp_path: Path,
) -> None:
    image = build_image(height=2, width=3, seed=DEFAULT_SEED)
    source = tmp_path / "input.ppm"
    output = tmp_path / "must-not-exist.mjc"
    mocker.patch.object(application_module, "read_image", return_value=image)
    mocker.patch.object(
        application_module,
        "encode_image",
        side_effect=ValueError("container encoding failed"),
    )

    with pytest.raises(ValueError, match="container encoding failed"):
        compress_file(
            CompressRequest(
                input=source,
                output=output,
                predictor=PredictorIdType.LOCO_I,
                entropy=EntropyBackendIdType.RANS,
            )
        )

    assert not output.exists()


def test_validate_compress_and_decompress_requests_reject_unsupported_extensions_fails(
    tmp_path: Path,
) -> None:
    models_root = tmp_path / "models"
    with pytest.raises(
        ValueError,
        match=re.escape("Unsupported image extension '.jpg'"),
    ):
        validate_compress_request(
            CompressRequest(
                input=tmp_path / "input.jpg",
                output=tmp_path / "output.mjc",
                predictor=PredictorIdType.LOCO_I,
                entropy=EntropyBackendIdType.RANS,
                models_root=models_root,
            )
        )
    with pytest.raises(
        ValueError,
        match=re.escape("Unsupported container extension '.png'"),
    ):
        validate_compress_request(
            CompressRequest(
                input=tmp_path / "input.ppm",
                output=tmp_path / "output.png",
                predictor=PredictorIdType.LOCO_I,
                entropy=EntropyBackendIdType.RANS,
                models_root=models_root,
            )
        )
    with pytest.raises(
        ValueError,
        match=re.escape("Unsupported container extension '.ppm'"),
    ):
        validate_decompress_request(
            DecompressRequest(
                input=tmp_path / "input.ppm",
                output=tmp_path / "output.ppm",
                models_root=models_root,
            )
        )
    with pytest.raises(
        ValueError,
        match=re.escape("Unsupported image extension '.bmp'"),
    ):
        validate_decompress_request(
            DecompressRequest(
                input=tmp_path / "input.mjc",
                output=tmp_path / "output.bmp",
                models_root=models_root,
            )
        )
