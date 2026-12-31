# P-ADR-0001 — Context-conditioned linear regression predictor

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
  cross-channel features (P-ADR-0005), giving linear input features from
  neighbors, gradients, activity, MED value and previous channels.
- Contexts: quantized gradients or K-means clustering over causal features,
  e.g. 8–32 contexts.
- Training: fit ridge regression per context (training protocol in
  CORE-ADR-0005); experiment with IRLS/L1/MAE objective and quantile regression
  based on literature.
- Per-channel layout: each channel artifact contains its context-specific
  regression coefficients, bundled under predictor method `linear`
  (P-ADR-0004).
- Inference: determine context, dot product with quantized fixed-point weights
  (CORE-ADR-0004), add MED, deterministic round/clamp.
- Persist sklearn/joblib artifacts per CORE-ADR-0006.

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
