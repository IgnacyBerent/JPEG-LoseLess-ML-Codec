"""Benchmark orchestration for comparing external baselines and custom codecs.

Runs the full matrix protocol of C-ADR-0005 with one per-run composition session
and prepared codecs reused sequentially per C-ADR-0008: the six external
baseline adapters plus six custom combinations (twelve rows per image). The
custom combinations pair ``loco_i`` with all three entropy backends from
E-ADR-0001 (``golomb_rice``, ``range``, ``rans``) and each ML predictor from
P-ADR-0001 (``linear``, ``gbdt``, ``masked_cnn``) with only the ``range``
backend, composed through the dependency-injected codec root of C-ADR-0001 and
the per-channel model bundles of P-ADR-0005 / C-ADR-0006. Custom codec
identifiers have the exact format ``Own/<predictor>/<entropy>`` with stable
snake_case wire IDs. An opt-in
``workers`` request field (``--workers`` on the CLI) executes independent
``(image, codec)`` tasks with ``ProcessPoolExecutor`` using the ``spawn``
multiprocessing context while preserving the serial matrix order, CSV schema
and metric semantics; the default ``workers=1`` keeps the serial in-process
path.

Compressed ``size_bytes`` is always the full produced file size, including
container magic/header/component IDs/model reference/coder metadata/tables/
payload length/CRC (never payload-only), and ``model_artifact_bytes`` is
reported separately from compressed size, ratio and savings. ``size_kb`` is
``size_bytes / 1024``; ``bits_per_subpixel`` is
``size_bytes * 8 / (width * height * 3)``; the existing ``bpp`` convention is
bits per pixel across all three RGB channels
(``size_bytes * 8 / (width * height)``, i.e. three times bits per subpixel);
``ratio`` and ``savings_pct`` compare against raw 24-bit RGB
(``width * height * 3`` bytes).

Timing uses ``time.perf_counter()`` around the actual codec operation only:
setup, image conversion, container writing/reading and lossless verification
are excluded for custom combinations. External baselines report their adapter's
encode time (including the existing zero-time convention for untouched raw/PPM
and PNG copies); external baselines have no decode adapter, so their
``decode_time_s`` is blank/NA.
"""

import multiprocessing
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from jpg_compress.cli.composition import (
    CompositionSession,
    SelectionKey,
    write_encoded_image,
)
from jpg_compress.codecs import BENCHMARK_CODECS, OWN_CODECS, CodecFn
from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.codecs.own import OwnCodecSpec, decode_custom, encode_custom
from jpg_compress.contracts import BenchmarkRequest
from jpg_compress.format import read_container
from jpg_compress.utils.images import get_png_dimensions, png_to_ppm, read_ppm
from jpg_compress.utils.process import check_dependencies

EXTERNAL_FAMILY: Final = "external"
CUSTOM_FAMILY: Final = "custom"
SUMMARY_COLUMNS: Final[tuple[str, ...]] = (
    "size_kb",
    "bits_per_subpixel",
    "bpp",
    "ratio",
    "savings_pct",
    "encode_time_s",
    "decode_time_s",
    "model_artifact_bytes",
)

type CodecRegistryEntry = CodecFn | OwnCodecSpec


@dataclass(frozen=True, slots=True)
class PreparedOwnCodec:
    """A custom benchmark codec prepared once for a whole benchmark run."""

    name: str
    selection: SelectionKey
    codec: Codec
    model_artifact_bytes: int = 0


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    """One independent ``(image, codec)`` benchmark task for parallel execution."""

    png_path: Path
    codec_name: str
    models_root: Path


@dataclass(frozen=True, slots=True)
class BenchmarkRowContext:
    """Identity and dimensions shared by one benchmark row."""

    file_name: str
    width: int
    height: int
    codec_name: str
    family: str
    predictor: str = ""
    entropy: str = ""


def run_benchmark(request: BenchmarkRequest) -> pd.DataFrame:
    """Run the benchmark matrix over sorted PNG files in the requested folder.

    Args:
        request: Validated benchmark request supplying folder, output CSV path,
            optional PNG file limit and model root directory.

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

    if request.workers == 1:
        session = CompositionSession()
        prepared_own_codecs = prepare_own_codecs(session, models_root=request.models_root)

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
    else:
        all_rows = _run_parallel_benchmark(
            png_files,
            models_root=request.models_root,
            workers=request.workers,
        )

    df = pd.DataFrame(all_rows)
    request.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(request.out, index=False)

    summary = df.groupby("codec", sort=False)[list(SUMMARY_COLUMNS)].mean().round(2)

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

    Runs all external baselines first and then every custom combination in
    deterministic registry order. Each custom combination is encoded, decoded
    from its written ``.mjc`` container, and verified losslessly against the
    canonical input pixels; a mismatch raises ``ValueError`` and fails the run.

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
        rows.append(
            _benchmark_external_row(
                png_path=png_path,
                ppm_path=ppm_path,
                tmp_dir=tmp_dir,
                codec_name=codec_name,
                encode_fn=encode_fn,
                width=width,
                height=height,
            )
        )

    if canonical_image is not None:
        rows.extend(
            _benchmark_custom_row(
                png_path,
                canonical_image=canonical_image,
                tmp_dir=tmp_dir,
                prepared=prepared,
            )
            for prepared in own_codecs
        )

    return rows


def _run_parallel_benchmark(
    png_files: list[Path],
    *,
    models_root: Path,
    workers: int,
) -> list[dict[str, object]]:
    matrix_codecs = (*BENCHMARK_CODECS, *OWN_CODECS)
    tasks = [
        BenchmarkTask(png_path=png_path, codec_name=codec_name, models_root=models_root)
        for png_path in png_files
        for codec_name in matrix_codecs
    ]
    # Spawn avoids inheriting ROCm/torch runtime state across forked workers.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        return list(executor.map(_run_benchmark_task, tasks, chunksize=1))


def _run_benchmark_task(task: BenchmarkTask) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ppm_path = tmp_dir / "input.ppm"
        png_to_ppm(task.png_path, ppm_path)
        if task.codec_name in BENCHMARK_CODECS:
            width, height = get_png_dimensions(task.png_path)
            return _benchmark_external_row(
                png_path=task.png_path,
                ppm_path=ppm_path,
                tmp_dir=tmp_dir,
                codec_name=task.codec_name,
                encode_fn=BENCHMARK_CODECS[task.codec_name],
                width=width,
                height=height,
            )
        if task.codec_name not in OWN_CODECS:
            raise ValueError(f"Unknown benchmark codec {task.codec_name!r}.")
        prepared = _prepare_own_codec(
            CompositionSession(),
            task.codec_name,
            OWN_CODECS[task.codec_name],
            models_root=task.models_root,
        )
        return _benchmark_custom_row(
            task.png_path,
            canonical_image=read_ppm(ppm_path),
            tmp_dir=tmp_dir,
            prepared=prepared,
        )


def _benchmark_external_row(
    *,
    png_path: Path,
    ppm_path: Path,
    tmp_dir: Path,
    codec_name: str,
    encode_fn: CodecFn,
    width: int,
    height: int,
) -> dict[str, object]:
    out_path, encode_time_s = encode_fn(png_path, ppm_path, tmp_dir)
    return _benchmark_row(
        BenchmarkRowContext(
            file_name=png_path.name,
            width=width,
            height=height,
            codec_name=codec_name,
            family=EXTERNAL_FAMILY,
        ),
        size_bytes=out_path.stat().st_size,
        encode_time_s=encode_time_s,
        decode_time_s=None,
        model_artifact_bytes=0,
    )


def prepare_own_codecs(
    session: CompositionSession,
    *,
    models_root: Path | None = None,
) -> tuple[PreparedOwnCodec, ...]:
    """Resolve and prepare all custom codec configurations in registry order.

    Args:
        session: Owning per-run composition session caching prepared codecs.
        models_root: Optional benchmark model root overriding undefined
            per-spec roots; an explicit per-spec root takes precedence.
    """
    return tuple(
        _prepare_own_codec(session, name, spec, models_root=models_root)
        for name, spec in OWN_CODECS.items()
    )


def _prepare_own_codec(
    session: CompositionSession,
    name: str,
    spec: OwnCodecSpec,
    *,
    models_root: Path | None = None,
) -> PreparedOwnCodec:
    effective_models_root = spec.models_root if spec.models_root is not None else models_root
    selection = SelectionKey.from_components(
        spec.predictor_id,
        spec.entropy_id,
        spec.context_model_id,
        model=spec.model,
        models_root=effective_models_root,
    )
    codec = session.prepare(
        spec.predictor_id,
        spec.entropy_id,
        spec.context_model_id,
        model=spec.model,
        models_root=effective_models_root,
    )
    return PreparedOwnCodec(
        name=name,
        selection=session.selection_with_model_reference(selection),
        codec=codec,
        model_artifact_bytes=session.model_artifact_bytes(selection),
    )


def _benchmark_custom_row(
    png_path: Path,
    *,
    canonical_image: np.ndarray,
    tmp_dir: Path,
    prepared: PreparedOwnCodec,
) -> dict[str, object]:
    out_path = tmp_dir / "out.mjc"
    encode_time_s = encode_custom(
        canonical_image,
        out_path,
        codec=prepared.codec,
        write_encoded=_output_writer(prepared.selection),
    )
    header, payload = read_container(out_path)
    decoded, decode_time_s = decode_custom(
        payload,
        header.coder_metadata,
        height=header.height,
        width=header.width,
        codec=prepared.codec,
    )
    if not np.array_equal(decoded, canonical_image):
        raise ValueError(
            f"Custom codec {prepared.name!r} failed lossless decode verification "
            f"for {png_path.name}."
        )
    return _benchmark_row(
        BenchmarkRowContext(
            file_name=png_path.name,
            width=int(canonical_image.shape[1]),
            height=int(canonical_image.shape[0]),
            codec_name=prepared.name,
            family=CUSTOM_FAMILY,
            predictor=prepared.selection.predictor_id.value,
            entropy=prepared.selection.entropy_id.value,
        ),
        size_bytes=out_path.stat().st_size,
        encode_time_s=encode_time_s,
        decode_time_s=decode_time_s,
        model_artifact_bytes=prepared.model_artifact_bytes,
    )


def _output_writer(
    selection: SelectionKey,
) -> Callable[[Path, np.ndarray, EncodedPayload], None]:
    def _write(output_path: Path, image: np.ndarray, encoded: EncodedPayload) -> None:
        write_encoded_image(output_path, image, encoded, selection)

    return _write


def _benchmark_row(
    context: BenchmarkRowContext,
    *,
    size_bytes: int,
    encode_time_s: float,
    decode_time_s: float | None,
    model_artifact_bytes: int,
) -> dict[str, object]:
    pixels = context.width * context.height
    raw_bytes = pixels * 3
    return {
        "file": context.file_name,
        "width": context.width,
        "height": context.height,
        "codec": context.codec_name,
        "family": context.family,
        "predictor": context.predictor,
        "entropy": context.entropy,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024, 2),
        "bits_per_subpixel": round((size_bytes * 8) / raw_bytes, 3),
        "bpp": round((size_bytes * 8) / pixels, 3),
        "ratio": round(raw_bytes / size_bytes, 3),
        "savings_pct": round((1 - size_bytes / raw_bytes) * 100, 2),
        "encode_time_s": encode_time_s,
        "decode_time_s": decode_time_s,
        "model_artifact_bytes": model_artifact_bytes,
    }


CODECS: dict[str, CodecRegistryEntry] = {**BENCHMARK_CODECS, **OWN_CODECS}
