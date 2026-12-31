# P-ADR-0005 — Shared ML predictor target, features and interface contract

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
  `MED_prediction + model_correction`, rounded and clamped per CORE-ADR-0004.
- **Features:** use the shared causal neighborhood and progressive `G → R → B`
  channel layout from CORE-ADR-0002. Feature families include causal spatial
  neighbors, local gradients/activity/variance, MED value and already-decoded
  previous-channel values. Each predictor ADR chooses its model-specific input
  shape/subset and model architecture, but must not redefine causality.
- **Output:** one integer point prediction per subpixel (optional distribution
  heads may be explored only as an extension ADR).
- **Training/evaluation:** follow CORE-ADR-0005 in-sample constraints and use
  per-channel bundles per P-ADR-0004.
- **Interface:** predictor is injected into codec per CORE-ADR-0001; quantized
  deterministic inference per CORE-ADR-0004.

## Consequences

- Predictor results are directly comparable: same target, same channel order,
  same causal information availability.
- Method-specific ADRs only define model family, feature selection/architecture,
  loss and optimization rather than repeating the shared contract.
- Changing the shared target or feature contract requires retraining all ML
  predictors and updating this ADR.

## References

- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm: Principles and Standardization into JPEG-LS*, IEEE TIP, 2000.
- *Nonlinear Prediction of Multidimensional Signals via Deep Regression with
  Applications to Image Coding (PredNet)*, arXiv:1810.12568, 2018.
- Kim et al., *Channel-Wise Progressive Learning for Lossless Image
  Compression*, ICIP 2020.
- Ulacha, Łazoryszczak, *Lossless Image Compression Using Context-Dependent
  Linear Prediction Based on Mean Absolute Error Minimization*, Entropy, 2024.
