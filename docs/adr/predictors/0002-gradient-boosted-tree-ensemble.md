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
- Target: residual relative to MED/LOCO-I, matching other predictors.
- Features: causal spatial neighborhood, gradients, local activity/variance,
  MED value, progressive G→R→B cross-channel values.
- Train separate per-channel models for G, R and B as one `gbdt` predictor
  bundle (P-ADR-0004); no channel-identity feature is used.
- Loss: test squared error and absolute error (L1 aligns with Laplacian residual
  entropy).
- Keep trees shallow and train on sampled patches/pixels from the dataset to
  limit artifact size and runtime.
- Serialize model artifacts with joblib and metadata (CORE-ADR-0006); quantize
  leaf outputs/ensure deterministic inference; reference bundle method/version
  and hash in container header.
- Train and evaluate only on dataset images used for training.

## Consequences

- Captures nonlinear interactions missed by linear model.
- Produces 3 channel artifacts bundled as one `gbdt` predictor method; larger
  total artifact size and slower inference than linear, so subsampling and
  shallow trees are needed for CPU feasibility.
- Per-pixel sklearn inference in Python can be slow; decoder may use batched or
  wavefront evaluation where causality permits.
- Report model artifact size separately from compressed payload size.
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
