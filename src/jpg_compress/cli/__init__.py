"""Command-line interface public entrypoint."""

__all__ = ["main"]


def main(argv: list[str] | None = None) -> None:
    """Run the CLI entrypoint, importing implementation dependencies lazily."""
    from jpg_compress.cli.main import main as cli_main  # noqa: PLC0415

    cli_main(argv)
