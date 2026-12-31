# T-0007 — Entropy facade composition and coder metadata serialization

- **Type:** implementation
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md)

## Goal

Implement the high-level `EntropyCoder` facade composing an injected residual mapper, shared context model and entropy backend, with streaming encode/decode residual APIs and deterministic coder metadata serialization. Follow-up tests are written in [T-0007-T](T-0007-T-entropy-facade-and-coder-metadata.md); this ticket changes production code only.

## Context

[C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md) defines the codec-boundary `EntropyCoder` interface; [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md) defines its three injected components and responsibilities. The container stores coder-specific metadata in a separate section per [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), so the facade must serialize decode parameters deterministically alongside the backend metadata/tables.

## In scope

- `src/jpg_compress/entropy/base.py`: update the `EntropyCoder` high-level protocol to the codec-boundary contract from [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md) (coexisting with `EntropyBackend` from T-0006).
- `src/jpg_compress/entropy/facade.py`: facade implementation with constructor DI of mapper, context model, backend and optional bias correction; metadata serialization; validation.
- Pure component composition; no image loading, model loading, container I/O or concrete backend instantiation.

## Requirements

- Constructor dependency injection: facade receives a `ResidualMapper` instance, a `ContextModel` instance, an `EntropyBackend` instance and bias-correction configuration (default disabled). It must not instantiate concrete collaborators or reach for global state.
- Validate composition: backend `mapper_id` must match the injected mapper's stable ID (`zigzag` for `golomb_rice`; `hybrid_token` for `range`/`rans`); unknown/mismatched/missing IDs raise clear errors. Validate backend/context model IDs are stable wire values. The generic mapper/backend compatibility table and metadata schema cover `range`/`rans` even though real backends are implemented later (T-0010/T-0011); stage-1 tests exercise the real Golomb-Rice backend and stub backends for compatibility validation.
- High-level streaming API (per [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md) and [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md)):
  - Encoder: `begin_encoder(...)`/reset starts a fresh image stream (using context model context count and mapper alphabet size); `encode_residual(residual: int, reconstructed_image: np.ndarray, channel: int, row: int, col: int) -> None` computes the causal context ID from the reconstructed buffer at the position, applies optional causal bias correction, maps the adjusted residual with the injected mapper, feeds symbol/bypass calls to the backend (hybrid mapper sends magnitude token via `encode_symbol`, sign then mantissa bits via `encode_bypass`; zigzag sends mapped integer via `encode_symbol`), and updates bias state using the raw residual when enabled.
  - Decoder: `start_decoder(payload: bytes, coder_metadata: bytes) -> None` resets state, parses/validates metadata and initializes backend decoder; `decode_residual(reconstructed_image: np.ndarray, channel: int, row: int, col: int) -> int` computes context from the reconstructed buffer, decodes symbols/bypass bits, inverse-maps, applies inverse bias correction, updates bias state identically, and returns the signed residual. The codec loop owns reconstruction and writing the current pixel.
  - `finish() -> bytes` finalizes the backend and returns the encoded payload bytes; expose deterministic serialized coder metadata (`export_coder_metadata() -> bytes` or equivalent documented method) for the container metadata section. Metadata must be available/serialized after encoding finalization without requiring a second encode; repeated `finish` or wrong lifecycle calls raise clear errors.
  - Streaming decode is symbol-by-symbol and requires no future pixels; contexts/bias updates in encoder and decoder exactly match; batch context helper from T-0005 must equal facade streaming context computation.
- Coder metadata serialization:
  - Deterministic, self-describing, versioned schema containing at least: metadata schema version, context model stable ID/configuration, mapper ID, backend ID, bias-correction flag/parameters, and all backend decode parameters/tables from backend `finish()` metadata. Use canonical deterministic encoding (e.g. compact sorted-key JSON with base64 for binary backend metadata, or equivalent documented deterministic binary/JSON format); no timestamps, platform floats or unordered iteration.
  - `start_decoder` validates schema version, component IDs, mapper/backend compatibility and backend metadata before decoding; unknown/corrupt/truncated metadata raises clear errors. Identical inputs/settings/mapper/context/backend produce identical metadata and payload bytes.
  - Metadata/table bytes are part of compressed size accounting and must not be dropped or hidden ([C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md)).
- Integer-only contract path (apart from deterministic metadata encoding); modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Implementing or changing mappers/context model/backends themselves.
- Concrete backend/mapper/context construction (composition root belongs to T-0009).
- Container v2 framing/validation (T-0008), codec loop and CLI.
- Tests; tests belong to [T-0007-T](T-0007-T-entropy-facade-and-coder-metadata.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Facade composes injected components without concrete construction, streams encode/decode residual APIs, validates metadata/components and produces deterministic metadata/payload.

## Handoff

- Production code only; do not add or modify tests (tests are written in [T-0007-T](T-0007-T-entropy-facade-and-coder-metadata.md)).
- Read [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [E-ADR-0005](../adr/entropy/E0005-adaptive-golomb-rice.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; facade lives in `entropy/`, must not import predictors/codecs/CLI/benchmark or concrete backend construction sites.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if metadata schema or lifecycle method names are ambiguous.
