"""Helpers for running external commands used by benchmark codecs."""

import shutil
import subprocess
import sys
import time


def run_cmd(cmd: list[str]) -> float:
    """Run a command and return its duration in seconds.

    Prints stderr to the caller's stderr when the command fails.
    """
    t0 = time.perf_counter()
    try:
        subprocess.run(  # noqa: S603 - commands are internal, fixed tool arguments
            cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError as e:
        print(
            f"\nBłąd komendy: {' '.join(cmd)}\n{e.stderr.decode(errors='replace')}",
            file=sys.stderr,
        )
        raise
    return time.perf_counter() - t0


def check_dependencies(
    tools: tuple[str, ...] = ("ffmpeg", "optipng", "cjpeg"),
) -> None:
    """Exit with an error message if a required external tool is missing."""
    missing = [tool for tool in tools if shutil.which(tool) is None]
    if missing:
        print(f"Brakuje narzędzi w PATH: {', '.join(missing)}", file=sys.stderr)
        print(
            "Zainstaluj je: sudo pacman -S ffmpeg optipng libjpeg-turbo",
            file=sys.stderr,
        )
        sys.exit(1)
