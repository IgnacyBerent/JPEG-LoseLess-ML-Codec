"""Benchmark orchestration for comparing image codecs."""

import sys
import tempfile
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from jpg_compress.codecs import BENCHMARK_CODECS, OWN_CODECS
from jpg_compress.contracts import BenchmarkRequest, format_validation_error
from jpg_compress.utils.images import get_png_dimensions, png_to_ppm
from jpg_compress.utils.process import check_dependencies

CODECS = {**BENCHMARK_CODECS, **OWN_CODECS}


def benchmark_image(png_path: Path, tmp_dir: Path) -> list[dict[str, object]]:
    width, height = get_png_dimensions(png_path)
    pixels = width * height
    raw_bytes = pixels * 3  # Surowe 24-bitowe RGB

    ppm_path = tmp_dir / "input.ppm"
    png_to_ppm(png_path, ppm_path)

    rows: list[dict[str, object]] = []
    for codec_name, encode_fn in CODECS.items():
        out_path, dt = encode_fn(png_path, ppm_path, tmp_dir)
        size_bytes = out_path.stat().st_size
        bpp = (size_bytes * 8) / pixels

        rows.append(
            {
                "file": png_path.name,
                "width": width,
                "height": height,
                "codec": codec_name,
                "size_bytes": size_bytes,
                "size_kb": round(size_bytes / 1024, 2),
                "bpp": round(bpp, 3),
                "ratio": round(raw_bytes / size_bytes, 3),
                "savings_pct": round((1 - size_bytes / raw_bytes) * 100, 2),
                "time_s": round(dt, 4),
                "mp_per_s": round((pixels / 1e6) / dt, 2) if dt > 0 else None,
            }
        )

    return rows


def run_benchmark(folder: Path, out: Path, *, limit: int | None = None) -> pd.DataFrame:
    try:
        request = BenchmarkRequest(folder=folder, out=out, limit=limit)
    except ValidationError as exc:
        print(f"Invalid benchmark request: {format_validation_error(exc)}", file=sys.stderr)
        sys.exit(1)
    folder, out, limit = request.folder, request.out, request.limit
    check_dependencies()

    png_files = sorted(folder.glob("*.png"))
    if not png_files:
        print(f"Nie znaleziono plików .png w {folder}", file=sys.stderr)
        sys.exit(1)

    if limit is not None:
        if limit > len(png_files):
            print(
                f"Limit {limit} exceeds the number of PNG files ({len(png_files)}) in {folder}.",
                file=sys.stderr,
            )
            sys.exit(1)
        png_files = png_files[:limit]

    all_rows: list[dict[str, object]] = []
    for i, png_path in enumerate(png_files, 1):
        print(
            f"[{i}/{len(png_files)}] Przetwarzanie: {png_path.name}...",
            end="\r",
            flush=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            all_rows.extend(benchmark_image(png_path, Path(tmp)))

    print(" " * 60, end="\r")

    df = pd.DataFrame(all_rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    # Podsumowanie średnich dla każdego kodera
    summary = (
        df.groupby("codec", sort=False)[
            ["size_kb", "bpp", "ratio", "savings_pct", "time_s", "mp_per_s"]
        ]
        .mean()
        .round(2)
    )

    print("\n=== ŚREDNIE WYNIKI BENCHMARKU ===")
    print(summary.to_string())
    print(f"\nPełne wyniki zapisano do: {out}")
    return df
