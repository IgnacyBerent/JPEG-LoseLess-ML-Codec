"""Command-line entrypoint for deterministic off-line predictor training.

Exposes the stage-1 ``linear`` training pipeline of C-ADR-0004, C-ADR-0005 and
C-ADR-0006 with the shared metric/context contract of E-ADR-0004 and the
predictor contracts of P-ADR-0001, P-ADR-0002, P-ADR-0003, P-ADR-0004,
P-ADR-0005 and P-ADR-0006, and extends method selection to ``gbdt``,
``masked_cnn`` and combined all-method orchestration. ``--help`` and
unsupported-method rejection work without importing training libraries or
torch; masked CNN training requires the optional ``models`` group.
"""

import argparse
import sys
from pathlib import Path
from typing import Any

from jpg_compress.format.artifacts import DEFAULT_VERSION

TRAINABLE_METHODS: tuple[str, ...] = ("linear", "gbdt", "masked_cnn")
COMBINED_METHODS: tuple[str, ...] = ("all", "combined")
SUPPORTED_METHODS: tuple[str, ...] = TRAINABLE_METHODS


def build_parser() -> argparse.ArgumentParser:
    """Build the ``python -m jpg_compress.training`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m jpg_compress.training",
        description=(
            "Deterministic in-sample training and evaluation pipeline for lossless "
            "image compression predictors (C-ADR-0005): linear, gbdt, masked_cnn "
            "or combined all-method orchestration."
        ),
    )
    parser.add_argument(
        "--method",
        default="linear",
        help=(
            "Predictor method to train (default: linear). Supported: linear, gbdt, "
            "masked_cnn, or all/combined to train all three in order."
        ),
    )
    parser.add_argument(
        "--version",
        "--model-version",
        dest="version",
        default=DEFAULT_VERSION,
        help="Model bundle version path component under models/<method>/ (default: v1).",
    )
    parser.add_argument(
        "--models-root",
        type=Path,
        default=Path("models"),
        help="Root directory for model bundles (default: models).",
    )
    parser.add_argument(
        "--dataset",
        "--dataset-dir",
        dest="dataset",
        type=Path,
        default=Path("dataset"),
        help="Directory containing the 24 Kodak PNG images 01.png..24.png (default: dataset).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the requested deterministic training pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)
    method = str(args.method)
    if method in COMBINED_METHODS:
        methods = TRAINABLE_METHODS
    elif method in SUPPORTED_METHODS:
        methods = (method,)
    else:
        parser.error(
            f"Unsupported method {method!r} (not supported); supported methods: "
            f"{', '.join(SUPPORTED_METHODS)} and combined aliases "
            f"{', '.join(COMBINED_METHODS)}."
        )

    def _write(message: str) -> None:
        sys.stdout.write(f"{message}\n")
        sys.stdout.flush()

    try:
        if "masked_cnn" in methods:
            from jpg_compress.training.masked_cnn import require_torch  # noqa: PLC0415

            require_torch()
        results = [
            (selected_method, _run_method(selected_method, args, _write))
            for selected_method in methods
        ]
    except (TypeError, ValueError, ImportError) as exc:
        sys.stderr.write(f"Training failed: {exc}\n")
        return 1
    _write("Training summary:")
    for selected_method, result in results:
        _write_result_summary(_write, selected_method, result)
    return 0


def _run_method(method: str, args: argparse.Namespace, progress: Any) -> Any:
    if method == "linear":
        from jpg_compress.training.linear_pipeline import (  # noqa: PLC0415
            run_linear_training,
        )

        return run_linear_training(
            dataset_dir=args.dataset,
            models_root=args.models_root,
            version=args.version,
            progress=progress,
        )
    if method == "gbdt":
        from jpg_compress.training.gbdt_pipeline import (  # noqa: PLC0415
            run_gbdt_training,
        )

        return run_gbdt_training(
            dataset_dir=args.dataset,
            models_root=args.models_root,
            version=args.version,
            progress=progress,
        )
    if method == "masked_cnn":
        from jpg_compress.training.masked_cnn_pipeline import (  # noqa: PLC0415
            run_masked_cnn_training,
        )

        return run_masked_cnn_training(
            dataset_dir=args.dataset,
            models_root=args.models_root,
            version=args.version,
            progress=progress,
        )
    raise ValueError(f"Unsupported method {method!r}.")


def _write_result_summary(write: Any, method: str, result: Any) -> None:
    write(f"  method: {method}")
    write(f"  selected_configuration: {result.selected_config.as_metadata()}")
    write(f"  validation_entropy: {result.validation_metrics.entropy:.6f} bits/subpixel")
    write(f"  validation_mae: {result.validation_metrics.mae:.6f}")
    write(f"  bundle_dir: {result.bundle_dir}")
    write(f"  bundle_hash: {result.metadata.bundle_hash}")


if __name__ == "__main__":
    raise SystemExit(main())
