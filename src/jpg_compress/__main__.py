"""Module execution entrypoint propagating CLI exit status.

Cites C-ADR-0001, C-ADR-0003 and C-ADR-0006 for CLI composition, container
error reporting and optional model-group behavior.
"""

from jpg_compress.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
