# T-0009 — Codec loop, composition root and lossless image I/O

- **Type:** implementation
- **Governing ADRs:** [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md), [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [E-ADR-0001](../adr/entropy/E0001-selected-entropy-coders.md), [E-ADR-0004](../adr/entropy/E0004-entropy-facade.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md)

## Goal

Implement the dependency-injected codec loop, the single composition root wiring components/container, and lossless PPM/PNG image I/O so images can be compressed and decompressed end to end through the v2 container. Stage 1 provides the first runnable POC: `loco_i` × `golomb_rice`. Entropy IDs `range`/`rans` are wired later by T-0010/T-0011, and ML predictors plus model artifact loading by T-0012/T-0013/T-0015/T-0016. Follow-up tests are written in [T-0009-T](T-0009-T-codec-loop-composition-and-image-io.md); this ticket changes production code only.

## Context

[C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md) requires `Codec` to receive injected `Predictor` and `EntropyCoder` components and the composition root to be the only place constructing them. [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md) fixes G→R→B/raster traversal and reconstruction; [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) requires deterministic integer prediction and bit-exact reconstruction. The codec uses the entropy facade (T-0007), container v2 (T-0008), canonical buffer (T-0002), and the `loco_i` predictor contract from T-0003/T-0004.

## In scope

- `src/jpg_compress/codecs/codec.py`: `Codec` loop owning traversal, canonical reconstructed buffer and residual/reconstruction logic via injected interfaces.
- `src/jpg_compress/cli/composition.py`: single composition root for predictor/entropy/container construction; stage 1 wires `loco_i` + `golomb_rice` and later tickets extend the same root. No other module constructs concrete components.
- `src/jpg_compress/utils/images.py`: lossless PPM P6 read/write and PNG↔PPM conversion via existing external tools (`png_to_ppm` already exists; add lossless counterpart and image read/write helpers).
- `src/jpg_compress/codecs/own.py`: file-level compress/decompress wrappers using I/O + composition + codec + container (preserve existing function signatures where practical).

## Requirements

- `Codec` loop per [C-ADR-0001](../adr/core/C0001-codec-dependency-injection.md) and [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md):
  - Constructor receives injected predictor and entropy facade; owns canonical `(height,width,3)` G→R→B buffer, traversal order (channel-major G→R→B, row-major raster), prediction finalization, residual computation and reconstruction; does not know entropy facade internals or construct collaborators.
  - Encoding traversal uses a reconstructed buffer updated with actual pixels in traversal order (not reading future/current values); for each position calls predictor prediction (streaming path, clamped integer per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md)), computes `residual = actual - predicted`, calls entropy `encode_residual(residual, reconstructed_buffer, channel, row, col)`, writes actual to the buffer; finishes entropy and returns payload + coder metadata. Predictor batch and sequential paths must agree (T-0004) so encoder/decoder bit-exactness holds.
  - Decoding traversal starts from an empty/zero reconstructed buffer; at each position calls predictor prediction from already reconstructed pixels, decodes residual via entropy `decode_residual`, reconstructs `actual = predicted + residual`, validates result is in `[0, (1 << bit_depth) - 1]` (raise clear corruption error otherwise) and writes to buffer; returns canonical image. No file I/O, model loading or container logic inside codec loop.
  - Codec supports `bit_depth=8` currently and rejects unsupported bit depth clearly.
- Composition root:
  - Single wiring module in CLI/entry layer (`cli/composition.py`) constructs concrete predictors via registry, entropy facade with mapper/context/backend per stable IDs, `Codec`, container and image I/O; other modules must not instantiate concrete collaborators or use global mutable state.
  - Stage-1 resolution: resolve predictor ID `loco_i`, context `shared_causal`, and entropy ID `golomb_rice` using `ZigzagMapper`+`shared_causal`+Golomb-Rice backend with bias correction default disabled. Unknown or not-yet-wired IDs raise clear errors before any coding; later tickets extend this same root with `range` (T-0010), `rans` (T-0011), `linear` (T-0013), `gbdt` (T-0015) and `masked_cnn` (T-0016).
  - Model handling for stage 1: `loco_i` requires no model; reject an explicit model reference/path clearly. ML predictor model resolution/loading/validation (`models/<method>/v1/`, method/version/hash checks, per-channel bundles via T-0012) is added when the first ML predictor is wired in T-0013 and must fail clearly before encoding/decoding.
  - Encoding writes v2 container via T-0008 with image metadata, component IDs, model reference fields (null for `loco_i`), coder metadata section from entropy facade, payload bytes, payload length and CRC32. Decoding strictly validates container (magic/version/fields/lengths/CRC/IDs/model ref) and selected component IDs before decoding; container bytes deterministic for identical image/components/settings.
  - `codecs/own.py` `compress_file`/`decompress_file` implement file path workflow (with optional models root/model path where applicable) using composition root; decompress derives predictor/entropy/context/model from header and writes output losslessly; no hidden overhead exclusion.
- Lossless image I/O:
  - Read/write binary PPM P6 8-bit RGB: parse header whitespace/comments, require maxval 255 and exact payload size, reject truncated/extra bytes or malformed headers; write canonical P6 with whitespace and exact RGB bytes. Convert RGB↔canonical G→R→B losslessly at the I/O boundary via T-0002.
  - Support `.ppm` and `.png` read/write: PNG conversion uses existing external tools (`ffmpeg` via existing `utils/process.py`/`utils/images.py` helpers) through temporary PPM; verify dimensions/losslessness; unsupported extension or failed tool command raises clear error. Do not alter external tool expectations.
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Wiring additional entropy backends (`range` T-0010, `rans` T-0011), ML predictors/model artifact loading (T-0012/T-0013/T-0015/T-0016), CLI argument parsing/exit-code presentation (T-0018), benchmark matrix (T-0019), training/full artifacts (T-0014/T-0017/T-0020).
- New entropy/predictor algorithms or format changes beyond integration.
- Tests; tests belong to [T-0009-T](T-0009-T-codec-loop-composition-and-image-io.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Codec composes injected components only, encodes/decodes losslessly for `loco_i` × `golomb_rice` through v2 container with strict pre-decode validation, and PPM/PNG I/O preserves pixels.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0009-T](T-0009-T-codec-loop-composition-and-image-io.md)).
- Read governing ADRs above, [coding standards](../standards/code.md), [docstring standards](../standards/docstrings.md) and [testing standards](../standards/testing.md).
- Cite governing ADR IDs in module docstrings; keep composition root the only construction site; codec loop does no I/O/model loading; image/tool I/O stays in utils/codec adapter boundary, not predictors/entropy/format.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if model path resolution or image format behavior is ambiguous.
