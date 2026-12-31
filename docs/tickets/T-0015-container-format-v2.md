# T-0015 — Container format v2 with strict pre-decode validation

- **Type:** implementation
- **Depends on:** [T-0004](T-0004-fixed-point-primitives-and-predictor-contract.md), [T-0009](T-0009-entropy-facade-and-coder-metadata.md), [T-0010](T-0010-model-artifact-bundle-infrastructure.md)
- **Governing ADRs:** [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md)

## Goal

Upgrade the `.mjc` container to version 2 with all required header fields, a coder metadata section, payload length and CRC32, and strict validation before any decoding. Follow-up tests are written in [T-0015-T](T-0015-T-container-format-v2.md); this ticket changes production code only.

## Context

[C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md) requires the container to store version, image metadata, component IDs, model artifact ID/version/hash, coder-specific metadata, payload length/bytes and payload CRC32, and to validate identifiers before decoding. [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) and coding standards require deterministic bit-exact serialization; existing `src/jpg_compress/format/container.py` implements only v1 (magic, header len, JSON header, payload, CRC) and its existing test must keep working through compatible defaults.

## In scope

- `src/jpg_compress/format/container.py` and `src/jpg_compress/format/__init__.py`: container v2 serialization/validation/reading.
- Update `src/jpg_compress/format/container.py` module docstring to document exact v2 layout and field contract.
- Keep backward-compatible call shapes where practical for the existing `write_container`/`read_container` unit test (defaults for new optional arguments).

## Requirements

- File layout v2: magic bytes `MJPG` | header length (4-byte big-endian unsigned) | UTF-8 JSON header | coder metadata section | payload bytes. Header JSON records exact `coder_metadata_length` and `payload_length`; file has no trailing or truncated bytes. CRC32 is computed over the payload bytes (`zlib.crc32(payload) & 0xFFFFFFFF`).
- Header schema (strict, version `2`):
  - Required fields: `version` (must equal 2), `width`, `height`, `channels`, `bit_depth`, `predictor`, `context_model`, `entropy`, `model_id`, `model_version`, `model_hash`, `coder_metadata_length`, `payload_length`, `crc32`. Optional `extra` (JSON object or null) may remain for compatibility but must be validated.
  - Image metadata: integer width/height > 0, channels = 3 for the current codec, bit_depth integer in supported range (1..16; codec currently uses 8), booleans rejected as ints.
  - Component IDs must be known stable wire IDs for this format version: predictor in `{loco_i, linear, gbdt, masked_cnn}`, context_model `shared_causal`, entropy in `{golomb_rice, range, rans}`; reject unknown/empty/malformed IDs before decode.
  - Model reference: for ML predictors (`linear`, `gbdt`, `masked_cnn`), `model_id` must equal the predictor method ID, `model_version` must be a non-empty safe version identifier, and `model_hash` must be a 64-character lowercase hexadecimal SHA-256 content hash; all three model fields are required for ML predictors. For `loco_i` all three model fields must be absent/null. Reject partial/mismatched model references.
  - `coder_metadata_length` and `payload_length` non-negative integers; validate against actual file size exactly.
- Write API: `write_container(path, payload, *, width, height, channels, bit_depth, predictor, entropy, context_model="shared_causal", coder_metadata=b"", model_id=None, model_version=None, model_hash=None, extra=None)` (names/order compatible with existing callers) writes deterministic v2 bytes; validates its own header before writing; same inputs produce identical bytes. Reject invalid model reference fields for the predictor.
- Read API: `read_container(path)` returns `(header, payload)` with header exposing all fields including `coder_metadata` bytes reconstructed from the metadata section; keep existing test expectations (`header.width`, `header.predictor`, `header.entropy`, CRC error message containing `Suma kontrolna`). Optionally provide pure bytes encode/decode helpers for later codec use, but path API must validate strictly.
- Strict validation before returning/decoding: reject bad magic, unsupported version (including v1), truncated/oversized header, invalid UTF-8/JSON or duplicate/missing/unknown JSON keys, wrong field types/ranges, unknown component IDs, invalid model reference/hash format, length mismatch/trailing bytes, truncated coder metadata/payload, and CRC mismatch. Errors must be specific and raised before any entropy/pixel decoding starts.
- Serialization is deterministic and locale/platform independent (no timestamps, floats, dict-order drift). No predictor/entropy/codec implementation imports or logic in `format/`.
- Module docstrings cite governing ADR IDs and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Codec loop/composition/image I/O (T-0016), CLI (T-0017), benchmark (T-0018).
- Parceling/parsing coder metadata contents (owned by entropy facade T-0009).
- Model artifact bundle validation internals (T-0010).
- Tests; tests belong to [T-0015-T](T-0015-T-container-format-v2.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing tests pass, including existing `tests/unit/format/test_container.py` via compatible defaults (`uv run pytest --random -m "not integration and not static"`).
- Valid v2 files roundtrip header/coder metadata/payload deterministically; invalid headers/lengths/CRC/IDs/model refs fail with specific errors before decode.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0015-T](T-0015-T-container-format-v2.md)).
- Read [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; format layer must contain no predictor/entropy/codec implementation logic and no I/O beyond reading/writing the provided path.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if field names or validation ranges are ambiguous.
