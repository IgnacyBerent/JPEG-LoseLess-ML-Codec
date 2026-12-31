"""Command-line interface for jpg-compress."""

import argparse
from pathlib import Path

from jpg_compress.cli.benchmark import run_benchmark
from jpg_compress.codecs.own import compress_file, decompress_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jpg-compress",
        description="Lossless image compression with custom prediction methods.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compress = subparsers.add_parser("compress", help="Compress an image.")
    compress.add_argument("input", type=Path)
    compress.add_argument("-o", "--output", type=Path, required=True)
    compress.add_argument("--predictor", default="loco_i")
    compress.add_argument("--entropy", default="rans")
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
    args = build_parser().parse_args(argv)

    if args.command == "compress":
        compress_file(
            args.input,
            args.output,
            predictor=args.predictor,
            entropy=args.entropy,
            model=str(args.model) if args.model is not None else None,
        )
    elif args.command == "decompress":
        decompress_file(args.input, args.output)
    elif args.command == "benchmark":
        run_benchmark(args.folder, args.out, limit=args.limit)


if __name__ == "__main__":
    main()
