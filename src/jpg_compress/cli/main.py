"""CLI parser, request validation and command dispatch for the codec.

Wires CLI options through the composition root (C-ADR-0001), reports version 2
container/model-reference failures clearly (C-ADR-0003), forwards benchmark
`--models-root`/matrix options (C-ADR-0005) and documents the optional models
dependency group required by masked-CNN artifacts (C-ADR-0006). Runtime
failures are reported as concise stderr messages with exit code 1; argparse
usage errors keep exit code 2.
"""

import argparse
import sys
from pathlib import Path
from types import ModuleType

from pydantic import ValidationError

from jpg_compress.cli.application import (
    compress_file,
    decompress_file,
    validate_compress_request,
    validate_decompress_request,
)
from jpg_compress.cli.benchmark import run_benchmark
from jpg_compress.contracts import (
    BenchmarkRequest,
    CompressRequest,
    DecompressRequest,
    EntropyBackendIdType,
    PredictorIdType,
    format_validation_error,
)

_PREDICTOR_CHOICES = tuple(PredictorIdType)
_ENTROPY_CHOICES = tuple(EntropyBackendIdType)
_PREDICTOR_METAVAR = "{" + ",".join(member.value for member in PredictorIdType) + "}"
_ENTROPY_METAVAR = "{" + ",".join(member.value for member in EntropyBackendIdType) + "}"


class _CallableCliModule(ModuleType):
    """Keep ``jpg_compress.cli.main`` callable after submodule import.

    Importing the submodule attaches the module as package ``main``; callability
    preserves the ``jpg_compress.cli:main`` entrypoint.
    """

    def __call__(self, argv: list[str] | None = None) -> int:
        return main(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the parsed CLI command and return its exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        try:
            benchmark_request = BenchmarkRequest(
                folder=args.folder,
                out=args.out,
                limit=args.limit,
                models_root=args.models_root,
                workers=args.workers,
            )
        except ValidationError as exc:
            parser.error(f"Invalid benchmark request: {format_validation_error(exc)}")
        try:
            run_benchmark(benchmark_request)
        except (ValueError, RuntimeError, OSError) as exc:
            _report_error(str(exc))
            return 1
        return 0

    try:
        if args.command == "compress":
            _run_compress(args)
        elif args.command == "decompress":
            _run_decompress(args)
    except ValidationError as exc:
        _report_error(format_validation_error(exc))
        return 1
    except (ValueError, RuntimeError, OSError) as exc:
        _report_error(str(exc))
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser with documented codec/model options."""
    parser = argparse.ArgumentParser(
        prog="jpg-compress",
        description="Lossless image compression with custom prediction methods.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compress = subparsers.add_parser(
        "compress",
        help="Compress an image into a .mjc container.",
        description=(
            "Compress a lossless .ppm or .png image into a version 2 .mjc container. "
            "ML predictors load a validated G/R/B model bundle from --model or "
            "<models-root>/<method>/v1/. The masked_cnn predictor requires the "
            "optional models dependency group: run `uv sync --group models`."
        ),
    )
    compress.add_argument("input", type=Path, help="Input image path (.ppm or .png).")
    compress.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output container path (.mjc).",
    )
    compress.add_argument(
        "--predictor",
        default=PredictorIdType.LOCO_I.value,
        metavar=_PREDICTOR_METAVAR,
        help="Predictor stable ID (default: loco_i). masked_cnn needs the models group.",
    )
    compress.add_argument(
        "--entropy",
        default=EntropyBackendIdType.RANS.value,
        metavar=_ENTROPY_METAVAR,
        help="Entropy coder stable ID: rans, range or golomb_rice (default: rans).",
    )
    compress.add_argument(
        "--model",
        type=Path,
        default=None,
        help=(
            "Optional validated model bundle directory for ML predictors. If omitted, "
            "resolve <models-root>/<method>/v1. Rejected for loco_i."
        ),
    )
    compress.add_argument(
        "--models-root",
        type=Path,
        default=Path("models"),
        help=(
            "Root directory for model bundles resolved as <models-root>/<method>/v1 "
            "(default: models). masked_cnn requires `uv sync --group models`."
        ),
    )

    decompress = subparsers.add_parser(
        "decompress",
        help="Decompress a .mjc container into an image.",
        description=(
            "Decompress a version 2 .mjc container into a lossless .ppm or .png image. "
            "The predictor, context model, entropy coder and model reference are read "
            "from the validated header; ML predictors load the matching bundle from "
            "--models-root and verify its method, version and content hash. The "
            "masked_cnn predictor requires the optional models dependency group: run "
            "`uv sync --group models`."
        ),
    )
    decompress.add_argument("input", type=Path, help="Input container path (.mjc).")
    decompress.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Output image path (.ppm or .png).",
    )
    decompress.add_argument(
        "--models-root",
        type=Path,
        default=Path("models"),
        help=(
            "Root directory for model bundles referenced by the container header "
            "(default: models). masked_cnn requires `uv sync --group models`."
        ),
    )

    benchmark = subparsers.add_parser("benchmark", help="Run codec benchmark.")
    benchmark.add_argument("folder", type=Path, help="Folder with PNG files.")
    benchmark.add_argument(
        "--out",
        type=Path,
        default=Path("results/benchmark_results.csv"),
    )
    benchmark.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of PNG files to benchmark (default: all).",
    )
    benchmark.add_argument(
        "--models-root",
        type=Path,
        default=Path("models"),
        help=(
            "Root directory for model bundles resolved as <models-root>/<method>/v1 "
            "(default: models). masked_cnn requires `uv sync --group models`."
        ),
    )
    benchmark.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of spawn-based worker processes for independent (image, codec) "
            "benchmark tasks (default: 1, serial)."
        ),
    )

    return parser


def _run_compress(args: argparse.Namespace) -> None:
    request = CompressRequest(
        input=args.input,
        output=args.output,
        predictor=_parse_predictor_id(args.predictor),
        entropy=_parse_entropy_id(args.entropy),
        model_path=args.model,
        models_root=args.models_root,
    )
    validate_compress_request(request)
    compress_file(request)


def _run_decompress(args: argparse.Namespace) -> None:
    request = DecompressRequest(
        input=args.input,
        output=args.output,
        models_root=args.models_root,
    )
    validate_decompress_request(request)
    decompress_file(request)


def _parse_predictor_id(value: str) -> PredictorIdType:
    try:
        return PredictorIdType(value)
    except ValueError:
        choices = ", ".join(member.value for member in _PREDICTOR_CHOICES)
        raise ValueError(f"Unknown predictor ID {value!r}; expected one of: {choices}.") from None


def _parse_entropy_id(value: str) -> EntropyBackendIdType:
    try:
        return EntropyBackendIdType(value)
    except ValueError:
        choices = ", ".join(member.value for member in _ENTROPY_CHOICES)
        raise ValueError(
            f"Unknown entropy coder ID {value!r}; expected one of: {choices}."
        ) from None


def _report_error(message: str) -> None:
    concise = " ".join(message.splitlines()).strip() or "Unknown error"
    print(f"Error: {concise}", file=sys.stderr)


sys.modules[__name__].__class__ = _CallableCliModule

if __name__ == "__main__":
    raise SystemExit(main())
