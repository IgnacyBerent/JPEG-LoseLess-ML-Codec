# Docstrings

Docstrings and comments are the closest documentation to the code, so they are
reserved for what only code can say: the contract of a symbol and the *why*
behind it. Anything broader belongs in a `.md` file.

## Google style

Docstrings use [Google style](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)
sections:

```python
def decode_residual(reconstructed: ndarray, row: int, col: int, channel: int) -> int:
    """Decode the next residual and reconstruct one subpixel in place.

    Args:
        reconstructed: Causal image buffer; positions later than `(row, col,
            channel)` in G -> R -> B raster order must remain untouched.
        row: Raster row of the subpixel being decoded.
        col: Raster column of the subpixel being decoded.
        channel: Channel index in the fixed G -> R -> B order.

    Returns:
        The reconstructed integer sample in `[0, (1 << bit_depth) - 1]`.

    Raises:
        ValueError: If the container header or coder metadata is invalid.
    """
```

Only include the sections that carry information. A one-line summary is enough
when the signature and name say the rest.

## What goes in code

- **One symbol's contract** — preconditions, mutation of buffers, causal
  ordering, rounding and clamping, side effects, and what is raised. Nothing
  about how the codec as a whole works.
- **The why** — a format constraint, a causal-safety rationale, a protocol
  quirk, a numeric tie-breaking choice, or a deliberate deviation. If a comment
  explains *what* the next line does, delete it and rename the line.
- **Module docstrings for modules implementing an ADR decision** — state the
  governing ADR ID (for example `C-ADR-0002`) and the contract the module owns.
  The rationale stays in the ADR; do not copy it into the docstring.
- **Module docstrings for infrastructure and contract modules** — container
  format, causal extraction, interfaces and boundary helpers. Optional
  elsewhere; never a restatement of the filename.
- **No step-number comments, decorative banners, or docstrings that restate
  filenames or signatures.** Types already document shape (`mypy --strict`).

## What goes in `.md`

- Anything spanning more than one symbol, module, or pipeline stage.
- Anything a reader needs before or after reading the code: traversal and
  channel order, container layout, model artifact bundling, determinism rules,
  benchmark protocol, procedures, invariants, configuration.
- Links to tickets, standards and ADRs. In Markdown use relative clickable links
  with ADR IDs as link text, for example
  [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), and
  never duplicate the ADR's rationale.

## The test

Ask two questions of every sentence you are about to write in code:

1. **Would it still be true after a refactor that keeps behaviour?** If no, it
   belongs next to the line it describes or nowhere.
2. **Would a reader get it faster from a `.md`?** If yes, write it there and
   leave a one-line pointer.

Suppressions carry their code and, when non-obvious, a short reason. These rules
and the rest of the code conventions live in [code.md](code.md).
