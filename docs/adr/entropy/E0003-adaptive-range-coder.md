# E-ADR-0003 — Adaptive context-conditioned range coder backend

- **Category:** Entropy coding

## Context

Static rANS needs histogram transmission and two encoding passes. An adaptive
range/arithmetic coder can adapt probabilities online, avoiding table overhead
and suiting one-pass coding. Literature places arithmetic/range coding very
close to ANS, and adaptive arithmetic coding is used in CALIC and modern codecs.

## Decision

Use an **adaptive context-conditioned range coder** as the second entropy
backend, sharing the hybrid token/sign/mantissa representation and context ids
from [E-ADR-0004](E0004-entropy-facade.md).

- Per context, maintain adaptive frequencies over the small magnitude-token
  alphabet.
- Initialize with a small smoothing distribution; update counts after each
  token; rescale at a threshold.
- Encode tokens with a range coder; sign and mantissa bits are raw/bypass bits
  (optionally adaptive binary models later).
- Encoder and decoder perform identical update/rescale operations.
- Decoder exposes streaming `decode_symbol(context)` through the shared
  `EntropyBackend` interface.
- Implement a carry-safe range coder and test with randomized roundtrip cases.

## Consequences

- No histogram header overhead; good for small images and larger context counts.
- One-pass encoding and automatic adaptation to each image's statistics.
- Update-order bugs cause immediate desynchronization, so tests must cover
  rescaling boundaries and long random streams.
- Provides a clean comparison against static rANS and Golomb-Rice
  baseline.

## References

- Wu, Memon, *Context-based, adaptive, lossless image coding (CALIC)*, IEEE
  Transactions on Communications, 1997.
- Sneyers, Wuille, *FLIF — Free Lossless Image Format*, 2015–2016.
- *Comparison of entropy coders for lossless grayscale image compression*,
  CDICS 2023.
- *Recent Developments in Context-Based Predictive Techniques for Lossless
  Image Compression*, The Computer Journal, 1997.
- Alakuijala et al., *The JPEG XL Image Coding System*, arXiv:2506.05987, 2025.
