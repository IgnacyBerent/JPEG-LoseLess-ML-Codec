"""Command-line interface for jpg-compress."""

import argparse
import sys
from pathlib import Path
from types import ModuleType

from pydantic import ValidationError

from jpg_compress.cli.application import compress_file, decompress_file
from jpg_compress.cli.benchmark import run_benchmark
from jpg_compress.contracts import (
    BenchmarkRequest,
    CompressRequest,
    DecompressRequest,
    EntropyBackendIdType,
    PredictorIdType,
    format_validation_error,
)

_PREDICTOR_CHOICES = tuple(member.value for member in PredictorIdType)
_ENTROPY_CHOICES = tuple(member.value for member in EntropyBackendIdType)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jpg-compress",
        description="Lossless image compression with custom prediction methods.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compress = subparsers.add_parser("compress", help="Compress an image.")
    compress.add_argument("input", type=Path)
    compress.add_argument("-o", "--output", type=Path, required=True)
    compress.add_argument("--predictor", default="loco_i", choices=_PREDICTOR_CHOICES)
    compress.add_argument("--entropy", default="rans", choices=_ENTROPY_CHOICES)
    compress.add_argument("--model", type=Path, default=None)

    decompress = subparsers.add_parser("decompress", help="Decompress an image.")
    decompress.add_argument("input", type=Path)
    decompress.add_argument("-o", "--output", type=Path, required=True)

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

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "compress":
        try:
            request = CompressRequest(
                input=args.input,
                output=args.output,
                predictor=args.predictor,
                entropy=args.entropy,
                model_path=args.model,
            )
        except ValidationError as exc:
            parser.error(f"Invalid compress request: {format_validation_error(exc)}")
        compress_file(
            request.input,
            request.output,
            predictor=request.predictor.value,
            entropy=request.entropy.value,
            model=str(request.model_path) if request.model_path is not None else None,
        )
    elif args.command == "decompress":
        try:
            decompress_request = DecompressRequest(
                input=args.input,
                output=args.output,
            )
        except ValidationError as exc:
            parser.error(f"Invalid decompress request: {format_validation_error(exc)}")
        decompress_file(decompress_request.input, decompress_request.output)
    elif args.command == "benchmark":
        try:
            benchmark_request = BenchmarkRequest(
                folder=args.folder,
                out=args.out,
                limit=args.limit,
            )
        except ValidationError as exc:
            parser.error(f"Invalid benchmark request: {format_validation_error(exc)}")
        run_benchmark(
            benchmark_request.folder,
            benchmark_request.out,
            limit=benchmark_request.limit,
        )


class _CallableCliModule(ModuleType):
    """Keep ``jpg_compress.cli.main`` callable after submodule import.

    Importing this submodule attaches the module object as the package
    ``main`` attribute; making the module callable preserves the
    ``jpg_compress.cli:main`` entrypoint behavior.
    """

    def __call__(self, argv: list[str] | None = None) -> None:
        main(argv)


sys.modules[__name__].__class__ = _CallableCliModule

if __name__ == "__main__":
    main()
