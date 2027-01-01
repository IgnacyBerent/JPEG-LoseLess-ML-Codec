"""Benchmark orchestration for comparing image codecs.

Implements the benchmark protocol of C-ADR-0005 and the composition-session
and prepared-codec lifecycle of C-ADR-0008. One composition session is owned
by each benchmark run: all custom codec configurations/models are prepared and
validated before iterating images, and prepared codecs are reused sequentially
across every image and configuration without parallel or reentrant use.

Timing convention: setup work (session creation, component resolution and
verification, codec graph construction, model loading/validation,
PNG-to-PPM conversion, reading the input image and output path setup) is never
counted. For custom codecs the timed scope is exactly ``Codec.encode`` (stream
entry/reset through entropy finish); container serialization/writing runs
outside the timer while the reported size is the full written container. For
external codec adapters, their existing self-reported command/codec duration is
used.
"""

import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from jpg_compress.cli.composition import (
    CompositionSession,
    SelectionKey,
    write_encoded_image,
)
from jpg_compress.codecs import BENCHMARK_CODECS, OWN_CODECS, CodecFn
from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.codecs.own import OwnCodecSpec, encode_custom
from jpg_compress.contracts import BenchmarkRequest, format_validation_error
from jpg_compress.utils.images import get_png_dimensions, png_to_ppm, read_ppm
from jpg_compress.utils.process import check_dependencies

type CodecRegistryEntry = CodecFn | OwnCodecSpec

CODECS: dict[str, CodecRegistryEntry] = {**BENCHMARK_CODECS, **OWN_CODECS}


@dataclass(frozen=True)
class PreparedOwnCodec:
    """A custom benchmark codec prepared once for a whole benchmark run."""

    name: str
    selection: SelectionKey
    codec: Codec


def prepare_own_codecs(session: CompositionSession) -> tuple[PreparedOwnCodec, ...]:
    """Resolve and prepare all custom benchmark codec configurations.

    Args:
        session: Composition session owned by the current benchmark run.

    Returns:
        Prepared custom codecs in ``OWN_CODECS`` registry order.
    """
    prepared: list[PreparedOwnCodec] = []
    for name, spec in OWN_CODECS.items():
        selection = SelectionKey(
            predictor_id=spec.predictor_id,
            entropy_id=spec.entropy_id,
            context_model_id=spec.context_model_id,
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
        prepared.append(PreparedOwnCodec(name=name, selection=selection, codec=codec))
    return tuple(prepared)


def benchmark_image(
    png_path: Path,
    tmp_dir: Path,
    *,
    prepared_own_codecs: tuple[PreparedOwnCodec, ...] | None = None,
) -> list[dict[str, object]]:
    """Benchmark every codec on one PNG image.

    Args:
        png_path: Source PNG image path.
        tmp_dir: Temporary directory for PPM and codec outputs.
        prepared_own_codecs: Prepared custom codecs reused from the owning
            benchmark run. When omitted, a one-shot session prepares them for
            this direct call.

    Returns:
        One result row per external and custom codec.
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


def run_benchmark(folder: Path, out: Path, *, limit: int | None = None) -> pd.DataFrame:
    """Run the benchmark matrix over PNG files in ``folder``.

    Args:
        folder: Directory containing PNG files.
        out: Destination CSV path.
        limit: Optional maximum number of sorted PNG files to process.

    Returns:
        DataFrame containing all benchmark rows.
    """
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
