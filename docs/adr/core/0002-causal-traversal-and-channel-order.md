# CORE-ADR-0002 — Causal raster traversal and progressive G→R→B channel order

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
channels progressively in order **G → R → B**.

Causality contract:

- At pixel `(row, col, channel)`, only already reconstructed values are valid
  inputs:
  - current channel: left, previous rows and previously visited pixels in the
    same row,
  - previous channels: the entire already-decoded channel is available,
  - standard raster-safe spatial offsets include left, north, north-west,
    north-east, two-north and two-left.
- Current pixel and future pixels/rows must never be read by a predictor or
  context model.
- Boundary pixels use deterministic boundary handling (replicate nearest valid
  neighbor or a documented fixed fallback); encoder and decoder share the same
  helper.
- One shared causal-neighborhood extraction utility is used across predictors
  and context models; tests must fail if any feature accesses future pixels or
  channels.
- Wavefront or block-parallel decoding may be added later as an optimization
  only if it preserves identical raster-causal semantics.

## Consequences

- Matches LOCO-I/MED and allows the strong north-east neighbor in features.
- G is predicted spatially first; R uses G; B uses G and R, exploiting color
  redundancy without an explicit reversible color transform.
- Masked CNN decoding is sequential in raster order; performance optimizations
  must not alter numerical predictions or bitstream semantics.
- Boundary behavior must be covered by tests on tiny 1×1, 2×2 and edge images.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- Sneyers, Wuille, *FLIF — Free Lossless Image Format*, 2015–2016.
- Kim et al., *Channel-Wise Progressive Learning for Lossless Image
  Compression*, ICIP 2020.
- Kim et al., *Lossless Image Compression by Joint Prediction of Pixel and
  Context Using Duplex Neural Networks*, IEEE Access 2021.
