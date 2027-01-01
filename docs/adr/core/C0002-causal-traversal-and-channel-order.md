# C-ADR-0002 — Causal raster traversal and progressive G→R→B channel order

- **Category:** Core

## Context

Lossless predictive decoding can only use pixels that have already been
reconstructed. Encoder and decoder must therefore agree on traversal order,
neighborhood availability, boundary behavior and color-channel ordering.
LOCO-I/JPEG-LS uses raster scan with left (`a`), up (`b`), upper-left (`c`) and
upper-right (`d`) neighbors, which is the standard causal neighborhood for
MED prediction.

Cross-channel correlation is also important in color images. Progressive
channel coding in the literature predicts later channels conditioned on
already reconstructed earlier channels.

## Decision

Use **raster-scan traversal** (row by row, left to right) and process color
channels progressively in order **G → R → B**. Traversal is channel-major:
all of G in row-major raster order, then all of R, then all of B. Canonical
buffers are `(height, width, 3)` NumPy arrays whose last axis is G, R, B at
indices 0, 1, 2; RGB conversion at the I/O boundary is explicit and lossless.

Encoder, decoder, predictors and context models share one causal-neighborhood
extraction helper and a single causality contract: only already reconstructed
values are readable, spatial offsets are strictly causal for the current
channel, channel offsets may read only earlier channels, and out-of-bounds
samples use a fixed midpoint fallback. Wavefront or block-parallel decoding may
be added later as an optimization only if it preserves identical raster-causal
semantics.

The exact canonical layout, RGB index permutation, standard offsets, offset
rejection rules, boundary fallback formula and shared-extraction requirements are
normative in
[causal-traversal.md](../../specs/causal-traversal.md).

## Consequences

- Matches LOCO-I/MED and allows the strong north-east neighbor in features.
- G is predicted spatially first; R uses G; B uses G and R, exploiting color
  redundancy without an explicit reversible color transform.
- Boundary behavior must be covered by tests on tiny 1×1, 2×2 and edge images.
- Border features and contexts depend on the exact midpoint fallback
  `1 << (bit_depth - 1)`; changing it changes bitstreams.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- Sneyers, Wuille, *FLIF — Free Lossless Image Format*, 2015–2016.
- Kim et al., *Channel-Wise Progressive Learning for Lossless Image
  Compression*, ICIP 2020.
- Kim et al., *Lossless Image Compression by Joint Prediction of Pixel and
  Context Using Duplex Neural Networks*, IEEE Access 2021.
