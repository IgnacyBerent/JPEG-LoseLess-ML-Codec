# CORE-ADR-0003 — Versioned container header references external model artifacts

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

Use the versioned `.mjc` container format:

- magic bytes and format version,
- image metadata: width, height, channels, bit depth,
- component IDs: predictor, context model, entropy coder,
- model artifact ID, version and content hash when a predictor requires one,
- coder-specific metadata section (e.g. rANS context histograms),
- payload length and payload bytes,
- CRC32 over the payload.

Model artifacts live under top-level `models/` as per-channel bundles
(P-ADR-0004) with JSON metadata recording predictor name, version, training
dataset files, random seed, hyperparameters and code references; artifact
files use library-native serialization (CORE-ADR-0006). The container
references the predictor method/bundle by ID/version/hash. Decoding without a
matching artifact fails with a clear error.

Benchmark reporting distinguishes compressed image size from model artifact
size so both accounting views are visible. Component/version identifiers are
validated before decoding.

## Consequences

- Compressed files stay compact and the same trained model can be reused
  across all dataset images.
- Lossless decoding requires the matching `models/` artifact; CLI documentation
  must make this explicit.
- Changing component or model versions is backward-compatible via the header
  version and explicit IDs.
- If single-file, model-embedded archives are required later, that is a new
  ADR because it materially changes compression-ratio accounting.

## References

- ISO/IEC 14495-1 / ITU-T T.87, *JPEG-LS lossless and near-lossless image
  compression*, 1998.
- Alakuijala et al., *The JPEG XL Image Coding System: History, Features,
  Coding Tools, Design Rationale, and Future*, arXiv:2506.05987, 2025.
- Mentzer et al., *Practical Full Resolution Learned Lossless Image
  Compression (L3C)*, CVPR 2019.
