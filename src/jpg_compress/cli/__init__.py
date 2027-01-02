"""Command-line interface public entrypoint.

Cites C-ADR-0001, C-ADR-0003 and C-ADR-0006 for CLI composition, container
error reporting and optional model-group behavior.
"""

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    """Run the CLI entrypoint, importing implementation dependencies lazily."""
    from jpg_compress.cli.main import main as cli_main  # noqa: PLC0415

    return cli_main(argv)
