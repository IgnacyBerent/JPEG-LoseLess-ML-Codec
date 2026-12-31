# E-ADR-0002 — Context-conditioned rANS backend with hybrid integer coding

- **Category:** Entropy coding

## Context

Prediction residuals concentrate around zero and their distribution depends on
local image activity. The codec needs entropy coding close to the residual
entropy while keeping the token alphabet and model overhead small.

Comparative work on JPEG-LS residuals reports ANS slightly ahead of arithmetic
coding and both ahead of simpler schemes. JPEG XL uses rANS with context
modeling and hybrid integer coding (entropy-coded tokens plus raw extra bits).
LOCO-ANS likewise optimizes JPEG-LS using ANS.

## Decision

Use a **context-conditioned rANS backend** that consumes the shared
`HybridTokenMapper` representation and `ContextModel` ids from [E-ADR-0004](E0004-entropy-facade.md).

- Entropy-code only the magnitude token with rANS using normalized per-context
  frequency tables; sign and mantissa bits use the mapper's raw/bypass stream.
- Use a 32-bit rANS state and normalized frequencies summing to a power of two
  (e.g. `2**12` or `2**14`).
- Encoder builds static per-context histograms over the image in a first pass,
  serializes compact tables, then encodes tokens in reverse order.
- Decoder initializes from serialized tables and decodes forward in raster
  order using context ids computed from reconstructed pixels.
- Keep context count moderate (e.g. 16–32) or merge contexts to control rANS
  table overhead.

The backend implements the pure `EntropyBackend` interface; it does not read
pixels or own mapper/context logic.

## Consequences

- Compression should approach arithmetic coding efficiency.
- Two-pass encoder and frequency table header overhead must be included in size
  measurements ([C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md)).
- Reverse-order rANS encoding and forward decoding must be roundtrip-tested.
- Raw bits and rANS tokens use separate logical streams for simplicity and
  determinism.
- tANS could be explored later for speed, but rANS is simpler for arbitrary
  context tables.

## References

- Duda, *Asymmetric numeral systems*, arXiv:1311.2540, 2013.
- *Comparison of entropy coders for lossless grayscale image compression*,
  CDICS 2023.
- *LOCO-ANS: An Optimization of JPEG-LS Using an Efficient and Low-Complexity
  Coder Based on ANS*, IEEE Access 2021.
- Alakuijala et al., *The JPEG XL Image Coding System*, arXiv:2506.05987, 2025.
- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm*, IEEE TIP, 2000.
