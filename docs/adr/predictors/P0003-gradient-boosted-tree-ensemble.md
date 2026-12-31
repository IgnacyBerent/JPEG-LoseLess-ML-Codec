# P-ADR-0003 — Gradient-boosted tree ensemble predictor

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

- Use scikit-learn `HistGradientBoostingRegressor`.
- Target and feature contract: shared MED-residual target and causal
  cross-channel features ([P-ADR-0006](P0006-shared-ml-predictor-contract.md)), with the model learning nonlinear
  interactions among them.
- Trained per channel as one `gbdt` predictor bundle ([P-ADR-0005](P0005-per-channel-model-artifacts.md)); no
  channel-identity feature is used.
- Loss: test squared error and absolute error (L1 aligns with Laplacian residual
  entropy).
- Keep trees shallow and train on sampled patches/pixels from the dataset to
  limit artifact size and runtime ([C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md)).
- Persist joblib artifacts and metadata per [C-ADR-0006](../core/C0006-ml-libraries-and-model-serialization.md); deterministic
  quantized inference per [C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md).

## Training and hyperparameters

Shared split, seed, metric and tuning protocol:
[C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md).

Fixed settings:

- estimator: scikit-learn `HistGradientBoostingRegressor`;
- features: shared causal feature contract
  ([P-ADR-0006](P0006-shared-ml-predictor-contract.md));
- `max_bins = 255`, `early_stopping = False`, `random_state = 42`;
- tuning sample: 250,000 pixels per channel sampled uniformly from the training
  split;
- final artifact sample: up to 1,000,000 pixels per channel sampled uniformly
  from all dataset pixels with `seed = 42`;
- quantized inference: leaf outputs quantized to signed Q8 fixed-point int32,
  accumulated as int64; tree thresholds from the serialized sklearn model;
  deterministic rounding/clamp per
  [C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md).

Tuned grid (exhaustive, 32 configurations):

| Hyperparameter | Values |
| --- | --- |
| loss | `squared_error`, `absolute_error` |
| learning rate | 0.05, 0.1 |
| max iterations | 150, 300 |
| max leaf nodes | 31, 63 |
| min samples per leaf | 50 |
| L2 regularization | 0.0, 0.1 |

One configuration is selected per predictor method using the average validation
metric across G/R/B channels; final G/R/B artifacts are retrained with that
configuration on all dataset pixels per
[C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md).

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
