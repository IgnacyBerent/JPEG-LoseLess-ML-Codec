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
  `MED_prediction + model_correction`, rounded and clamped per
  [C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md).
- **Features:** use the shared causal neighborhood and progressive `G → R → B`
  channel layout from
  [C-ADR-0002](../core/C0002-causal-traversal-and-channel-order.md). Feature
  contract version `v1` uses integer features and `int64` feature arrays with
  causal spatial neighbors, local gradients/activity/variance, MED value and
  already-decoded previous-channel values. Each predictor ADR chooses its
  model-specific input shape/subset and model architecture, but must not
  redefine causality. The exact feature order, formulas, batch shape and
  previous-channel slots are normative in
  [fixedpoint-and-predictor-contracts.md](../../specs/fixedpoint-and-predictor-contracts.md).
- **Output:** one integer point prediction per subpixel (optional distribution
  heads may be explored only as an extension ADR).
- **Training/evaluation:** follow
  [C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md)
  in-sample constraints and use per-channel bundles per
  [P-ADR-0005](P0005-per-channel-model-artifacts.md).
- **Interface:** predictor is injected into codec per
  [C-ADR-0001](../core/C0001-codec-dependency-injection.md); quantized
  deterministic inference per
  [C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md).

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
