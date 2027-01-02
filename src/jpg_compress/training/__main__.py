"""Command-line entrypoint for deterministic off-line predictor training.

Exposes the stage-1 ``linear`` training pipeline of C-ADR-0004, C-ADR-0005 and
C-ADR-0006 with the shared metric/context contract of E-ADR-0004 and the
predictor contracts of P-ADR-0001, P-ADR-0002, P-ADR-0005 and P-ADR-0006.
``--help`` and unsupported-method rejection work without importing training
libraries or torch.
"""

import argparse
import sys
from pathlib import Path

from jpg_compress.format.artifacts import DEFAULT_VERSION

SUPPORTED_METHODS: tuple[str, ...] = ("linear",)
_KNOWN_FUTURE_METHODS: tuple[str, ...] = ("gbdt", "masked_cnn")


def build_parser() -> argparse.ArgumentParser:
    """Build the ``python -m jpg_compress.training`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m jpg_compress.training",
        description=(
            "Deterministic in-sample training and evaluation pipeline for lossless "
            "image compression predictors (C-ADR-0005)."
        ),
    )
    parser.add_argument(
        "--method",
        default="linear",
        help=(
            "Predictor method to train (default: linear). gbdt and masked_cnn are added by T-0017."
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
    if method not in SUPPORTED_METHODS:
        if method in _KNOWN_FUTURE_METHODS:
            parser.error(
                f"Method {method!r} is unsupported at this training stage "
                f"(not yet supported); supported methods: {', '.join(SUPPORTED_METHODS)}. "
                "GBDT and masked_cnn training are added by T-0017."
            )
        parser.error(
            f"Unsupported method {method!r} (not supported); supported methods: "
            f"{', '.join(SUPPORTED_METHODS)}."
        )

    from jpg_compress.training.linear_pipeline import run_linear_training  # noqa: PLC0415

    def _write(message: str) -> None:
        sys.stdout.write(f"{message}\n")
        sys.stdout.flush()

    try:
        result = run_linear_training(
            dataset_dir=args.dataset,
            models_root=args.models_root,
            version=args.version,
            progress=_write,
        )
    except (TypeError, ValueError) as exc:
        sys.stderr.write(f"Training failed: {exc}\n")
        return 1
    _write("Training summary:")
    _write(f"  method: {method}")
    _write(f"  selected_configuration: {result.selected_config.as_metadata()}")
    _write(f"  validation_entropy: {result.validation_metrics.entropy:.6f} bits/subpixel")
    _write(f"  validation_mae: {result.validation_metrics.mae:.6f}")
    _write(f"  bundle_dir: {result.bundle_dir}")
    _write(f"  bundle_hash: {result.metadata.bundle_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
