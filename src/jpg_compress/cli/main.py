"""CLI parser, request validation and command dispatch."""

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

_PREDICTOR_CHOICES = tuple(PredictorIdType)
_ENTROPY_CHOICES = tuple(EntropyBackendIdType)


class _CallableCliModule(ModuleType):
    """Keep ``jpg_compress.cli.main`` callable after submodule import.

    Importing the submodule attaches the module as package ``main``; callability
    preserves the ``jpg_compress.cli:main`` entrypoint.
    """

    def __call__(self, argv: list[str] | None = None) -> None:
        main(argv)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "compress":
        try:
            compress_file(
                CompressRequest(
                    input=args.input,
                    output=args.output,
                    predictor=args.predictor,
                    entropy=args.entropy,
                    model_path=args.model,
                )
            )
        except ValidationError as exc:
            parser.error(f"Invalid compress request: {format_validation_error(exc)}")
    elif args.command == "decompress":
        try:
            decompress_file(
                DecompressRequest(
                    input=args.input,
                    output=args.output,
                )
            )
        except ValidationError as exc:
            parser.error(f"Invalid decompress request: {format_validation_error(exc)}")
    elif args.command == "benchmark":
        try:
            run_benchmark(
                BenchmarkRequest(
                    folder=args.folder,
                    out=args.out,
                    limit=args.limit,
                )
            )
        except ValidationError as exc:
            parser.error(f"Invalid benchmark request: {format_validation_error(exc)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jpg-compress",
        description="Lossless image compression with custom prediction methods.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compress = subparsers.add_parser("compress", help="Compress an image.")
    compress.add_argument("input", type=Path)
    compress.add_argument("-o", "--output", type=Path, required=True)
    compress.add_argument(
        "--predictor",
        type=PredictorIdType,
        default=PredictorIdType.LOCO_I,
        choices=_PREDICTOR_CHOICES,
    )
    compress.add_argument(
        "--entropy",
        type=EntropyBackendIdType,
        default=EntropyBackendIdType.RANS,
        choices=_ENTROPY_CHOICES,
    )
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


sys.modules[__name__].__class__ = _CallableCliModule

if __name__ == "__main__":
    main()
