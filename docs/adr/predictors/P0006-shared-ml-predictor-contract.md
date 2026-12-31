# P-ADR-0006 — Shared ML predictor target, features and interface contract

- **Category:** Predictor models

## Context

Linear regression, GBDT and masked CNN are compared with the same entropy
coders and benchmark. If each predictor chose a different residual target or
causal feature definition, compression differences would conflate model quality
with changed problem setup. Literature on learned residual coding trains models
relative to a traditional predictor and emphasizes causal neighborhood/
cross-channel features.

## Decision

All ML predictors share the following contract:

- **Target:** predict the correction to the MED/LOCO-I prediction:
  `target = actual_pixel - MED_prediction`; final prediction is
  `MED_prediction + model_correction`, rounded and clamped per [C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md).
- **Features:** use the shared causal neighborhood and progressive `G → R → B`
  channel layout from [C-ADR-0002](../core/C0002-causal-traversal-and-channel-order.md). Feature families include causal spatial
  neighbors, local gradients/activity/variance, MED value and already-decoded
  previous-channel values. Each predictor ADR chooses its model-specific input
  shape/subset and model architecture, but must not redefine causality.

  The shared feature contract version is `v1`; every feature value is an
  integer and feature arrays have dtype `int64`. For a pixel at cursor
  `(channel, row, col)`, the vector order is fixed as follows:
  1. Six spatial neighbors from `STANDARD_OFFSETS`, in order:
     `spatial_left` = `LEFT = (0, -1)`, `spatial_north` = `NORTH = (-1, 0)`,
     `spatial_north_west` = `NORTH_WEST = (-1, -1)`,
     `spatial_north_east` = `NORTH_EAST = (-1, 1)`,
     `spatial_two_north` = `TWO_NORTH = (-2, 0)`, and
     `spatial_two_left` = `TWO_LEFT = (0, -2)`. Out-of-bounds values use the
     shared fixed fallback from [C-ADR-0002](../core/C0002-causal-traversal-and-channel-order.md).
  2. Three gradients, in order: `gradient_ne = north_east - north`,
     `gradient_nw = north - north_west`, `gradient_w = north_west - left`.
  3. Activity: `activity = abs(gradient_ne) + abs(gradient_nw) + abs(gradient_w)`.
  4. Local variance `local_variance`: integer floor of the population variance
     over the six spatial neighbor values `x_i`, using `N = 6`:
     `local_variance = (N * sum(x_i^2) - (sum(x_i))^2) // (N * N)`
     (integer floor division by 36).
  5. `med_prediction`: the clamped MED/LOCO-I prediction computed from
     `a = left`, `b = north`, `c = north_west`: `min(a, b)` when
     `c >= max(a, b)`, `max(a, b)` when `c <= min(a, b)`, otherwise
     `a + b - c`, then clamped to `[0, (1 << bit_depth) - 1]` per
     [C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md). It
     does not use `north_east`.
  6. Already-decoded previous-channel values at the same spatial coordinate in
     `G → R → B` order: no slots for G (channel 0), `prev_g` for R (channel 1),
     and `prev_g` followed by `prev_r` for B (channel 2). Unavailable previous
     channels have no slots and are never fabricated.

  Batch feature extraction has shape
  `(height, width, len(feature_names(channel)))` and dtype `int64`, and equals
  streaming extraction pixel for pixel including boundaries. `feature_names`
  returns the base names in the order above followed by the previous-channel
  slots for that channel.

  The supervised target is exactly `actual_pixel - MED_prediction` where
  `MED_prediction` is the same clamped MED prediction above.
- **Output:** one integer point prediction per subpixel (optional distribution
  heads may be explored only as an extension ADR).
- **Training/evaluation:** follow [C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md) in-sample constraints and use
  per-channel bundles per [P-ADR-0005](P0005-per-channel-model-artifacts.md).
- **Interface:** predictor is injected into codec per [C-ADR-0001](../core/C0001-codec-dependency-injection.md); quantized
  deterministic inference per [C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md).

## Consequences

- Predictor results are directly comparable: same target, same channel order,
  same causal information availability.
- Method-specific ADRs only define model family, feature selection/architecture,
  loss and optimization rather than repeating the shared contract.
- Changing the shared target or feature contract requires retraining all ML
  predictors and updating this ADR.
- The exact feature order, variance formula, boundary fallback and clamped MED
  feature are part of the model input contract; changing them changes trained
  model behavior and requires retraining.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- *Nonlinear Prediction of Multidimensional Signals via Deep Regression with
  Applications to Image Coding (PredNet)*, arXiv:1810.12568, 2018.
- Kim et al., *Channel-Wise Progressive Learning for Lossless Image
  Compression*, ICIP 2020.
- Ulacha, Łazoryszczak, *Lossless Image Compression Using Context-Dependent
  Linear Prediction Based on Mean Absolute Error Minimization*, Entropy, 2024.
