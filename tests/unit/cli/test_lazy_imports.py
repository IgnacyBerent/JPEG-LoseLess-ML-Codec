import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "jpg_compress.cli",
        "jpg_compress.cli.composition",
        "jpg_compress.cli.application",
        "jpg_compress",
    ],
    ids=["cli-package", "composition", "application", "package"],
)
def test_cli_imports_do_not_eagerly_load_benchmark_or_pandas_passes(module: str) -> None:
    script = (
        "import importlib, sys\n"
        f"importlib.import_module({module!r})\n"
        "loaded = [\n"
        "    name\n"
        "    for name in ('jpg_compress.cli.benchmark', 'jpg_compress.cli.main', 'pandas')\n"
        "    if name in sys.modules\n"
        "]\n"
        "print(','.join(loaded))\n"
    )

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""
