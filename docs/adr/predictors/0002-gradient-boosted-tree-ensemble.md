# P-ADR-0002 — Gradient-boosted tree ensemble predictor

- **Category:** Predictor models

## Context

Linear predictors miss nonlinear interactions among neighbors, gradients,
edges and color channels. Tree ensembles are a standard tabular ML family that
captures such interactions with shallow trees.

Direct lossless-image-coding literature focuses more on linear/context
regression, kernel methods and neural predictors; GBDT pixel predictors are less
established in codec literature. It is chosen as a practical nonlinear family
with scikit-learn. Gaussian process regression is a literature-backed kernel
alternative (DCC 2014) but scales poorly to full-resolution per-pixel coding.

## Decision

Implement a **gradient-boosted tree ensemble predictor**.

- Use scikit-learn `HistGradientBoostingRegressor` (preferred) or
  `ExtraTreesRegressor` for comparison.
- Target and feature contract: shared MED-residual target and causal
  cross-channel features (P-ADR-0005), with the model learning nonlinear
  interactions among them.
- Trained per channel as one `gbdt` predictor bundle (P-ADR-0004); no
  channel-identity feature is used.
- Loss: test squared error and absolute error (L1 aligns with Laplacian residual
  entropy).
- Keep trees shallow and train on sampled patches/pixels from the dataset to
  limit artifact size and runtime (CORE-ADR-0005).
- Persist joblib artifacts and metadata per CORE-ADR-0006; deterministic
  quantized inference per CORE-ADR-0004.

## Consequences

- Captures nonlinear interactions missed by linear model.
- Larger total artifact size and slower inference than linear, so subsampling
  and shallow trees are needed for CPU feasibility.
- Per-pixel sklearn inference in Python can be slow; decoder may use batched or
  wavefront evaluation where causality permits.
- Literature grounding is weaker than linear/neural; ADR records this tradeoff.

## References

- *A Study of Prediction Methods Based on Machine Learning Techniques for
  Lossless Image Coding*, ICIP 2020.
- *Adaptive prediction trees for image compression*, IEEE TIP, 2006.
- Dai, Xiong, *Gaussian Process Regression Based Prediction for Lossless Image
  Coding*, DCC 2014 (kernel alternative).
- Ulacha, Łazoryszczak, *Lossless Image Compression Using Context-Dependent
  Linear Prediction Based on Mean Absolute Error Minimization*, Entropy, 2024
  (L1/MAE objective motivation).
