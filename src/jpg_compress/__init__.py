"""Lossless image compression package with lazy CLI entrypoint resolution."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jpg_compress.cli.main import main

__all__ = ["main"]


def __getattr__(name: str) -> object:
    if name == "main":
        from jpg_compress.cli import main as cli_main  # noqa: PLC0415

        return cli_main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
