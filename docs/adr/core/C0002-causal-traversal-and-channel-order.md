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
indices 0, 1, 2. RGB conversion at the I/O boundary is explicit and lossless
(RGB index order maps `(1, 0, 2)` to canonical G, R, B).

Causality contract:

- At pixel `(row, col, channel)`, only already reconstructed values are valid
  inputs:
  - current channel: left, previous rows and previously visited pixels in the
    same row,
  - previous channels: the entire already-decoded channel is available,
  - standard raster-safe spatial offsets, in shared extraction order, are:
    `LEFT = (0, -1)`, `NORTH = (-1, 0)`, `NORTH_WEST = (-1, -1)`,
    `NORTH_EAST = (-1, 1)`, `TWO_NORTH = (-2, 0)` and `TWO_LEFT = (0, -2)`.
- Spatial offsets `(dr, dc)` read the current channel and are strictly causal
  only when `dr < 0` or `(dr == 0 and dc < 0)`; otherwise they are rejected.
  Channel offsets `(channel_delta, dr, dc)` must have `channel_delta <= 0`
  and must resolve to a channel `>= 0`. Negative `channel_delta` reads an
  earlier channel at any spatial offset (including `(0, 0)`); positive
  `channel_delta` (a later channel) is rejected.
- Current pixel and future pixels/rows must never be read by a predictor or
  context model.
- Boundary and out-of-bounds samples use the fixed fallback
  `1 << (bit_depth - 1)` (128 for 8-bit), with no clamping. This applies to any
  spatial coordinate outside the image bounds and to out-of-bounds
  previous-channel reads. In-bounds previous-channel coordinates always return
  that channel's sample. `boundary_fallback` accepts a `bit_depth` argument and
  computes the formula from that declared bit depth, but `validate_bit_depth`
  currently accepts only 8-bit samples, so 8-bit is the currently accepted
  contract while the fallback formula remains expressed in terms of the
  declared bit depth.
- Encoder and decoder share the same causal-neighborhood extraction helper.
- One shared causal-neighborhood extraction utility is used across predictors
  and context models; tests must fail if any feature accesses future pixels or
  channels.
- Wavefront or block-parallel decoding may be added later as an optimization
  only if it preserves identical raster-causal semantics.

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
