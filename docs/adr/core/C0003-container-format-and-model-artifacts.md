# C-ADR-0003 — Versioned container header references external model artifacts

- **Category:** Core

## Context

Compressed files must be self-describing enough for the decoder to select the
predictor, context model and entropy coder. ML predictors require trained model
artifacts whose size and lifecycle differ from the image payload. Embedding
large model weights in every compressed image would distort compression ratios
and duplicate data.

Existing codec container scaffolding already uses a magic header, version, JSON
metadata and CRC32.

## Decision

Use the versioned `.mjc` container format, currently version **2**. The exact
version 2 byte layout is:

```text
magic bytes "MJPG" (4 bytes)
| header length (4-byte big-endian unsigned integer)
| UTF-8 JSON header (header length bytes)
| coder metadata section (coder_metadata_length bytes)
| payload (payload_length bytes)
```

### Header JSON schema and canonical serialization

The header is a UTF-8 JSON object with the exact keys emitted on write:

```text
version, width, height, channels, bit_depth, predictor, context_model,
entropy, model_id, model_version, model_hash, coder_metadata_length,
payload_length, crc32, extra
```

- Canonical writer rules: `sort_keys=True`, `separators=(",", ":")`,
  `ensure_ascii=True`, `allow_nan=False`, encoded as UTF-8. No timestamps or
  floating-point values may appear; identical inputs must produce byte-identical
  files across locales and platforms. The encoded header length must fit in the
  unsigned 4-byte field (`<= 0xFFFFFFFF`).
- Decoder JSON rules: the header must decode as a JSON object; duplicate keys,
  invalid UTF-8, invalid JSON and non-finite JSON constants are rejected.
- Unknown header keys are rejected. The required non-model keys are `version`,
  `width`, `height`, `channels`, `bit_depth`, `predictor`, `context_model`,
  `entropy`, `coder_metadata_length`, `payload_length` and `crc32`. The model
  reference keys are `model_id`, `model_version` and `model_hash`; `extra` is
  optional.
- `extra` is either `null`/absent or a JSON object whose values may contain only
  `null`, booleans, integers, strings, arrays and objects with string keys.
  Floating-point values anywhere in `extra` are rejected.
- Integer header fields must be JSON integers, not booleans: `version == 2`,
  `width >= 1`, `height >= 1`, `channels == 3`, `bit_depth` in `[1, 16]`,
  `coder_metadata_length >= 0`, `payload_length >= 0`, and `crc32` in
  `[0, 0xFFFFFFFF]`.
- Stable component IDs are:
  - `predictor`: one of `loco_i`, `linear`, `gbdt`, `masked_cnn`;
  - `context_model`: exactly `shared_causal`;
  - `entropy`: one of `golomb_rice`, `range`, `rans`.
- Model reference rules:
  - `loco_i` requires all three model fields to be absent or `null`;
  - each ML predictor (`linear`, `gbdt`, `masked_cnn`) requires all three
    non-empty string fields, with `model_id` equal to the predictor ID,
    `model_version` matching `[A-Za-z0-9][A-Za-z0-9._-]*`, and `model_hash`
    being exactly 64 lowercase hexadecimal characters (`[0-9a-f]{64}`) holding
    the SHA-256 content hash of the model artifact.

### Framing, integrity and validation order

- The file must begin with `MJPG`, followed by the 4-byte big-endian header
  length and that many header bytes.
- The bytes remaining after the header must equal exactly
  `coder_metadata_length + payload_length`; trailing bytes, truncated metadata
  and truncated payloads are rejected. The coder metadata section is the first
  `coder_metadata_length` bytes after the header and the payload is the
  remaining `payload_length` bytes.
- The `crc32` field must equal `zlib.crc32(payload) & 0xFFFFFFFF`, computed over
  the payload bytes only.
- All header, identifier, model reference, length, framing and CRC validation
  completes before any coder metadata or pixel decoding. Readers return the
  reconstructed coder metadata bytes and payload bytes only after validation.
- Writers validate the constructed header, lengths and CRC before writing any
  bytes. This module performs no I/O beyond reading/writing the supplied path.

Model artifacts live under top-level `models/` as per-channel bundles
([P-ADR-0005](../predictors/P0005-per-channel-model-artifacts.md)); metadata and serialization are defined in [C-ADR-0006](C0006-ml-libraries-and-model-serialization.md). The
container references the predictor method/bundle by ID/version/hash. Decoding
without a matching artifact fails with a clear error. Component/version
identifiers are validated before decoding.

## Consequences

- Compressed files stay compact and the same trained model can be reused
  across all dataset images.
- Lossless decoding requires the matching `models/` artifact; CLI documentation
  must make this explicit.
- Changing component or model versions is backward-compatible via the header
  version and explicit IDs.
- Decoders must implement the exact key set, canonical JSON, framing and CRC
  checks above; changing the schema, component IDs or canonical serialization
  requires a new container version.
- If single-file, model-embedded archives are required later, that is a new
  ADR because it materially changes compression-ratio accounting.

## References

- ISO/IEC 14495-1 / ITU-T T.87, *JPEG-LS lossless and near-lossless image
  compression*, 1998.
- Alakuijala et al., *The JPEG XL Image Coding System: History, Features,
  Coding Tools, Design Rationale, and Future*, arXiv:2506.05987, 2025.
- Mentzer et al., *Practical Full Resolution Learned Lossless Image
  Compression (L3C)*, CVPR 2019.
