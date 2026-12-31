# T-0011 — Static context-conditioned rANS backend

- **Type:** implementation
- **Governing ADRs:** [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0002](../adr/entropy/E0002-context-conditioned-rans.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md)

## Goal

Implement the static context-conditioned rANS backend: 32-bit state, normalized power-of-two per-context frequency tables serialized in coder metadata, reverse encode / forward decode, separate bypass stream and streaming decode. Follow-up tests are written in [T-0011-T](T-0011-T-static-context-conditioned-rans-backend.md); this ticket changes production code only.

## Context

[E-ADR-0002](../adr/entropy/E0002-context-conditioned-rans.md) selects context-conditioned rANS with hybrid integer coding as the primary backend. It consumes shared `HybridTokenMapper` tokens and context IDs from [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), builds static per-context tables over the image, accounts for all table/header overhead in compressed size ([C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md)), and implements the pure backend protocol from T-0006.

## In scope

- `src/jpg_compress/entropy/rans.py`: rANS table normalization, serialization, reverse encode/forward decode, bypass stream and streaming decoder.
- Deterministic compact metadata/table encoding and payload framing.
- Pure symbol backend only; no pixel reads, context computation or mapper logic.
- Wire the `rans` entropy ID into the existing single composition root (`cli/composition.py`) with `HybridTokenMapper`/`shared_causal`/rANS backend construction; other modules still must not construct concrete components.

## Requirements

- Implement the `EntropyBackend` protocol from T-0006: stable `backend_id = "rans"`, `mapper_id = "hybrid_token"`, encoder/decoder lifecycle, `encode_symbol`, `encode_bypass`, `finish() -> (coder_metadata, payload)`, `start_decoder`, streaming `decode_symbol`, streaming `decode_bypass`.
- 32-bit rANS and tables per [E-ADR-0002](../adr/entropy/E0002-context-conditioned-rans.md):
  - Use a 32-bit rANS state with standard byte-wise renormalization and lower bound appropriate for the chosen normalized probability bits (e.g. `PROB_BITS = 12`, total frequency `2**12 = 4096`; document exact constants).
  - Per context build static histograms over observed magnitude tokens during encoding (`start_encoder` buffers/collects tokens+contexts as needed); normalize to power-of-two total frequencies with every alphabet symbol receiving at least frequency 1 (reserve 1 per symbol, distribute remainder deterministically by largest remainder, tie-break by ascending symbol index). Reject `alphabet_size > total` or `context_count` outside the moderate supported limit (shared `ContextModel` uses 27; enforce a documented upper bound such as 64 to control table overhead).
  - Serialize normalized tables deterministically in `coder_metadata` using a compact binary layout (no platform-dependent floats/timestamps/order); metadata includes backend/mapper IDs, context count, alphabet size, probability bits and table sums/entries. Decoder validates schema, IDs, bounds and that every context table sums exactly to the power-of-two total before decoding.
  - Encode tokens in reverse order and decode forward in raster/stream order, recovering the exact token sequence; flush enough state for streaming decoder initialization and reject truncated/overrun payloads/invalid contexts/symbols clearly.
- Separate bypass stream for sign and mantissa bits per [E-ADR-0002](../adr/entropy/E0002-context-conditioned-rans.md):
  - `encode_bypass(value, nbits)` writes raw bits to a separate bit-packed stream (MSB-first, deterministic zero padding); `decode_bypass(nbits)` reads them in identical order with validation.
  - Deterministically frame range-coded bytes and bypass bytes in `payload` and record split lengths/bit counts in metadata; bypass bits do not enter rANS state.
- Static table overhead (metadata bytes) must be accounted as part of the coder metadata section and benchmark size, never hidden or trimmed from reported compressed size.
- All arithmetic integer-only; deterministic metadata/payload for identical inputs/settings; modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Composition root wiring: resolve entropy ID `rans` with the hybrid-token mapper and shared context model, validate unknown/mismatched IDs clearly before coding, and keep construction exclusively in the composition root per [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md).

## Out of scope

- Facade composition/metadata serialization, mappers/context model, adaptive range/Golomb-Rice backends, tANS exploration.
- Tests; tests belong to [T-0011-T](T-0011-T-static-context-conditioned-rans-backend.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Backend is pure, integer-only, implements the shared protocol, normalizes/serializes tables deterministically and streams decode forward.

## Handoff

- Production code only; do not add or modify tests (tests are written in [T-0011-T](T-0011-T-static-context-conditioned-rans-backend.md)).
- Read [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0002](../adr/entropy/E0002-context-conditioned-rans.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; no imports from predictors/codecs/CLI/benchmark.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if table serialization/framing details are ambiguous.
