# T-0002 — Canonical pixel buffer, G→R→B traversal and shared causal neighborhood

- **Type:** implementation
- **Depends on:** [T-0001](T-0001-test-harness-and-ci.md)
- **Governing ADRs:** [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md)

## Goal

Provide the canonical in-memory pixel buffer, deterministic raster traversal, and the single shared causal-neighborhood extraction utility used by all predictors and context models. Follow-up tests are written in [T-0002-T](T-0002-T-canonical-pixel-buffer-and-causal-neighborhood.md); this ticket adds production code only.

## Context

All later predictors, context models and the codec loop must agree on channel order, traversal, causal offsets and boundary fallback before any prediction or coding logic is added. [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md) fixes raster traversal and progressive G→R→B channel order and requires one shared causal-neighborhood helper. [coding standards](../standards/code.md) places shared causal helpers in `src/jpg_compress/utils/` below predictors, entropy and format.

## In scope

- `src/jpg_compress/utils/pixels.py` (or an equivalent shared `utils/` module) for the canonical buffer, channel conversion, traversal and neighborhood extraction.
- Public in-memory representation and pure helper API; no I/O, codec or predictor dependencies.
- Boundary and fallback policy documentation in module docstring/code contract and in this ticket.

## Requirements

- Canonical buffer: an `numpy.ndarray` with shape `(height, width, 3)`, integer dtype matching the declared bit depth (8-bit `uint8` for the Kodak scope), channel axis in internal order **G at index 0, R at index 1, B at index 2**. Input/output RGB↔G→R→B conversion at the I/O boundary must be lossless and explicit; never mix RGB and G→R→B arrays silently.
- Traversal contract: channel-major progressive order **G → R → B**, then row-major top-to-bottom, left-to-right within each channel plane. At `(channel, row, col)`:
  - the current channel may use only already reconstructed causal pixels;
  - previous channels are fully available because their entire planes are decoded first;
  - current pixel, future pixels, future rows and later channels are never readable.
- Provide traversal cursor/iterator helpers that yield `(channel, row, col)` in this exact order, shared by encoder and decoder and later by tests. Do not fork order in callers.
- Shared causal-neighborhood extraction utility supports scalar/stream extraction at a cursor and batch extraction for a channel plane, with exact equality between batch and stream results, including boundaries.
- Supported raster-safe spatial offsets include left `(0,-1)`, north `(-1,0)`, north-west `(-1,-1)`, north-east `(-1,+1)`, two-north `(-2,0)` and two-left `(0,-2)`, and arbitrary offsets restricted to strictly causal positions of the current channel (`dr < 0`, or `dr == 0 and dc < 0`). Reading a current/future offset or later channel must raise a clear error rather than silently returning a value.
- Boundary/fallback policy, shared by encoder and decoder and tests: for any spatial coordinate outside the image bounds (`row < 0`, `row >= height`, `col < 0`, `col >= width`) return the deterministic fixed fallback sample `1 << (bit_depth - 1)` (128 for 8-bit). Previous-channel reads at any in-bounds coordinate return that channel's value; out-of-bounds previous-channel coordinates use the same fixed fallback. No clamping that could point at the current or a future pixel is allowed.
- Tiny images (`1x1`, `2x2`, single row/column) must work with the same policy: every unavailable spatial neighbor yields the fixed fallback and previous channels remain addressable.
- Functions must be deterministic, pure over explicit inputs, free of global state and free of I/O; boundaries must not depend on whether the caller is encoder or decoder.
- Module docstrings cite the governing ADR IDs in the form required by [docstring standards](../standards/docstrings.md) and [coding standards](../standards/code.md).

## Out of scope

- Predictor implementations, MED/LOCO-I, ML features, context models, residual mappers, entropy coding, container format and file I/O.
- Bit depths beyond the 8-bit scope beyond rejecting unsupported values clearly; generic bit-depth helpers may be parameterized but need not add multi-bit-depth codecs.
- Any change to tests; tests belong to [T-0002-T](T-0002-T-canonical-pixel-buffer-and-causal-neighborhood.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing test suite stays green (`uv run pytest --random -m "not integration and not static"`).
- Module docstrings cite applicable ADR IDs and explain the traversal/boundary contract without duplicating ADR rationale.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0002-T](T-0002-T-canonical-pixel-buffer-and-causal-neighborhood.md)).
- Read [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md) before editing.
- Keep shared causal code under `utils/`; do not import predictors, entropy, codecs, CLI or benchmark modules.
- Cite governing ADR IDs in module docstrings. Report changed files and commands run using [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Do not expand scope; stop and ask if a boundary or interface detail is ambiguous.
