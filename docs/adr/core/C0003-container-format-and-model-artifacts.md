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

Use the versioned `.mjc` container format, currently version **2**, with a
header that references predictor artifacts by stable method ID, version and
content hash instead of embedding model weights. The exact version 2 byte
layout, header JSON schema, canonical serialization, component IDs, model
reference rules, framing, integrity checks and validation order are normative
in [container-format.md](../../specs/container-format.md).

All header, identifier, model-reference, length, framing and CRC validation
completes before any coder metadata or pixel decoding, and writers validate the
constructed header, lengths and CRC before writing any bytes. Container code
owns container/header/framing/integrity validation only: it performs no
predictor or entropy implementation logic and no I/O beyond the supplied path.

Model artifacts live under top-level `models/` as per-channel bundles
([P-ADR-0005](../predictors/P0005-per-channel-model-artifacts.md)); metadata and
serialization are defined in
[C-ADR-0006](C0006-ml-libraries-and-model-serialization.md). The container
references the predictor method/bundle by ID/version/hash. Decoding without a
matching artifact fails with a clear error. Component/version identifiers are
validated before decoding.

## Consequences

- Compressed files stay compact and the same trained model can be reused
  across all dataset images.
- Lossless decoding requires the matching `models/` artifact; CLI documentation
  must make this explicit.
- Changing component or model versions is backward-compatible via the header
  version and explicit IDs.
- Decoders must implement the exact key set, canonical JSON, framing and CRC
  checks in [container-format.md](../../specs/container-format.md); changing the
  schema, component IDs or canonical serialization requires a new container
  version.
- If single-file, model-embedded archives are required later, that is a new
  ADR because it materially changes compression-ratio accounting.

## References

- ISO/IEC 14495-1 / ITU-T T.87, *JPEG-LS lossless and near-lossless image
  compression*, 1998.
- Alakuijala et al., *The JPEG XL Image Coding System: History, Features,
  Coding Tools, Design Rationale, and Future*, arXiv:2506.05987, 2025.
- Mentzer et al., *Practical Full Resolution Learned Lossless Image
  Compression (L3C)*, CVPR 2019.
