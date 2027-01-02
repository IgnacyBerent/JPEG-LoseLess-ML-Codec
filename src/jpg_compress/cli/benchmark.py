"""Benchmark orchestration for comparing image codecs.

Runs the protocol of C-ADR-0005 with one per-run composition session and
prepared codecs reused sequentially per C-ADR-0008. Setup and container writing
are excluded from custom-codec timing; reported sizes are full container sizes.
"""

import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from jpg_compress.cli.composition import (
    CompositionSession,
    SelectionKey,
    write_encoded_image,
)
from jpg_compress.codecs import BENCHMARK_CODECS, OWN_CODECS, CodecFn
from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.codecs.own import OwnCodecSpec, encode_custom
from jpg_compress.contracts import BenchmarkRequest
from jpg_compress.utils.images import get_png_dimensions, png_to_ppm, read_ppm
from jpg_compress.utils.process import check_dependencies

type CodecRegistryEntry = CodecFn | OwnCodecSpec


@dataclass(frozen=True, slots=True)
class PreparedOwnCodec:
    """A custom benchmark codec prepared once for a whole benchmark run."""

    name: str
    selection: SelectionKey
    codec: Codec


def run_benchmark(request: BenchmarkRequest) -> pd.DataFrame:
    """Run the benchmark matrix over sorted PNG files in the requested folder.

    Args:
        request: Validated benchmark request supplying folder, output CSV path
            and optional PNG file limit.

    Returns:
        DataFrame containing all benchmark rows.
    """
    check_dependencies()

    png_files = sorted(request.folder.glob("*.png"))
    if not png_files:
        print(f"Nie znaleziono plików .png w {request.folder}", file=sys.stderr)
        sys.exit(1)

    if request.limit is not None:
        if request.limit > len(png_files):
            print(
                f"Limit {request.limit} exceeds the number of PNG files ({len(png_files)}) in {request.folder}.",
                file=sys.stderr,
            )
            sys.exit(1)
        png_files = png_files[: request.limit]

    session = CompositionSession()
    prepared_own_codecs = prepare_own_codecs(session)

    all_rows: list[dict[str, object]] = []
    for i, png_path in enumerate(png_files, 1):
        print(
            f"[{i}/{len(png_files)}] Przetwarzanie: {png_path.name}...",
            end="\r",
            flush=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            all_rows.extend(
                benchmark_image(
                    png_path,
                    Path(tmp),
                    prepared_own_codecs=prepared_own_codecs,
                )
            )

    print(" " * 60, end="\r")

    df = pd.DataFrame(all_rows)
    request.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(request.out, index=False)

    summary = (
        df.groupby("codec", sort=False)[
            ["size_kb", "bpp", "ratio", "savings_pct", "time_s", "mp_per_s"]
        ]
        .mean()
        .round(2)
    )

    print("\n=== ŚREDNIE WYNIKI BENCHMARKU ===")
    print(summary.to_string())
    print(f"\nPełne wyniki zapisano do: {request.out}")
    return df


def benchmark_image(
    png_path: Path,
    tmp_dir: Path,
    *,
    prepared_own_codecs: tuple[PreparedOwnCodec, ...] | None = None,
) -> list[dict[str, object]]:
    """Benchmark every codec on one PNG image and return one row per codec.

    When ``prepared_own_codecs`` is omitted, a one-shot session prepares custom
    codecs for this call.
    """
    own_codecs = (
        prepared_own_codecs
        if prepared_own_codecs is not None
        else prepare_own_codecs(CompositionSession())
    )
    width, height = get_png_dimensions(png_path)

    ppm_path = tmp_dir / "input.ppm"
    png_to_ppm(png_path, ppm_path)
    canonical_image = read_ppm(ppm_path) if own_codecs else None

    rows: list[dict[str, object]] = []
    for codec_name, encode_fn in BENCHMARK_CODECS.items():
        out_path, dt = encode_fn(png_path, ppm_path, tmp_dir)
        rows.append(
            _benchmark_row(
                png_path.name,
                width=width,
                height=height,
                codec_name=codec_name,
                size_bytes=out_path.stat().st_size,
                elapsed=dt,
            )
        )

    if canonical_image is not None:
        for prepared in own_codecs:
            out_path = tmp_dir / "out.mjc"
            dt = encode_custom(
                canonical_image,
                out_path,
                codec=prepared.codec,
                write_encoded=_output_writer(prepared.selection),
            )
            rows.append(
                _benchmark_row(
                    png_path.name,
                    width=width,
                    height=height,
                    codec_name=prepared.name,
                    size_bytes=out_path.stat().st_size,
                    elapsed=dt,
                )
            )

    return rows


def prepare_own_codecs(session: CompositionSession) -> tuple[PreparedOwnCodec, ...]:
    """Resolve and prepare all custom codec configurations in registry order."""
    prepared: list[PreparedOwnCodec] = []
    for name, spec in OWN_CODECS.items():
        selection = SelectionKey.from_components(
            spec.predictor_id,
            spec.entropy_id,
            spec.context_model_id,
            model=spec.model,
            models_root=spec.models_root,
        )
        codec = session.prepare(
            spec.predictor_id,
            spec.entropy_id,
            spec.context_model_id,
            model=spec.model,
            models_root=spec.models_root,
        )
        prepared.append(
            PreparedOwnCodec(
                name=name,
                selection=session.selection_with_model_reference(selection),
                codec=codec,
            )
        )
    return tuple(prepared)


def _output_writer(
    selection: SelectionKey,
) -> Callable[[Path, np.ndarray, EncodedPayload], None]:
    def _write(output_path: Path, image: np.ndarray, encoded: EncodedPayload) -> None:
        write_encoded_image(output_path, image, encoded, selection)

    return _write


def _benchmark_row(
    file_name: str,
    *,
    width: int,
    height: int,
    codec_name: str,
    size_bytes: int,
    elapsed: float,
) -> dict[str, object]:
    pixels = width * height
    raw_bytes = pixels * 3
    bpp = (size_bytes * 8) / pixels
    return {
        "file": file_name,
        "width": width,
        "height": height,
        "codec": codec_name,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024, 2),
        "bpp": round(bpp, 3),
        "ratio": round(raw_bytes / size_bytes, 3),
        "savings_pct": round((1 - size_bytes / raw_bytes) * 100, 2),
        "time_s": round(elapsed, 4),
        "mp_per_s": round((pixels / 1e6) / elapsed, 2) if elapsed > 0 else None,
    }


CODECS: dict[str, CodecRegistryEntry] = {**BENCHMARK_CODECS, **OWN_CODECS}
