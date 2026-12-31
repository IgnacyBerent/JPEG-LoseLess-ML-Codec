# P-ADR-0002 — Context-conditioned linear regression predictor

- **Category:** Predictor models

## Context

LOCO-I uses a fixed median-edge predictor (MED). Literature shows adaptive and
context-conditioned linear prediction improves on fixed predictors: ALPC
combines context classification with locally optimized linear predictors;
context-based regression (ICASSP 2012) finds quantile/L1 regression over
clustered contexts beats least squares; recent work minimizes MAE with
context-dependent linear prediction because residual entropy relates to L1
error.

## Decision

Implement a **context-conditioned linear/ridge regression predictor**.

- Target and feature contract: shared MED-residual target and causal
  cross-channel features ([P-ADR-0006](P0006-shared-ml-predictor-contract.md)), giving linear input features from
  neighbors, gradients, activity, MED value and previous channels.
- Contexts: quantized gradients or K-means clustering over causal features,
  e.g. 8–32 contexts.
- Training: fit ridge regression per context (training protocol in
  [C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md)); experiment with IRLS/L1/MAE objective and quantile regression
  based on literature.
- Per-channel layout: each channel artifact contains its context-specific
  regression coefficients, bundled under predictor method `linear`
  ([P-ADR-0005](P0005-per-channel-model-artifacts.md)).
- Inference: determine context, dot product with quantized fixed-point weights
  ([C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md)), add MED, deterministic round/clamp.
- Persist sklearn/joblib artifacts per [C-ADR-0006](../core/C0006-ml-libraries-and-model-serialization.md).

## Training and hyperparameters

Shared split, seed, metric and tuning protocol:
[C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md).

Fixed settings:

- estimator: scikit-learn ridge / closed-form ridge per context;
- features: shared causal feature contract
  ([P-ADR-0006](P0006-shared-ml-predictor-contract.md));
- training sample: up to 2,000,000 pixels per channel sampled uniformly from
  the training split with `seed = 42`;
- quantized inference: signed Q16.16 fixed-point weights and bias stored as
  int32, int64 dot-product accumulation, documented deterministic rounding and
  clamp per [C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md).

Tuned grid (exhaustive):

| Hyperparameter | Values |
| --- | --- |
| context count `K` | 4, 8, 16, 32 |
| context construction | quantized gradients, K-means |
| ridge `alpha` | 1e-6, 1e-3, 1e-1, 1, 10 |
| loss | L2 ridge, IRLS L1 (10 iterations, epsilon 1e-3) |

K-means uses `seed = 42`, `max_iter = 100`, deterministic initialization. One
configuration is selected per predictor method using the average validation
metric across G/R/B channels; final G/R/B artifacts are refit on all dataset
pixels per [C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md).

## Consequences

- Fast, small, deterministic model with strong baseline gains over MED.
- Too many contexts overfit 24 images; tune context count and regularization.
- Serves as the classical linear-ML reference for tree and neural predictors.

## References

- *Adaptive linear prediction and classification (ALPC)*, Proceedings of the
  IEEE, 2000.
- *A Study of Prediction Methods Based on Machine Learning Techniques for
  Lossless Image Coding*, ICIP 2020.
- *Context-based regression for lossless image compression*, ICASSP 2012
  (K-means contexts; quantile/L1 regression best).
- Ulacha, Łazoryszczak, *Lossless Image Compression Using Context-Dependent
  Linear Prediction Based on Mean Absolute Error Minimization*, Entropy, 2024.
- Dai, Xiong, *Gaussian Process Regression Based Prediction for Lossless Image
  Coding*, DCC 2014 (nonlinear alternative).
