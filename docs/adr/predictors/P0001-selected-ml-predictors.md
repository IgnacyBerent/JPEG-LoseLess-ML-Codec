# P-ADR-0001 — Selected ML predictors: linear regression, GBDT and masked CNN

- **Category:** Predictor models

## Context

The assignment requires at least three different types of machine learning
predictor methods more sophisticated than LOCO-I/MED. This ADR is the single
selection point for the ML predictor methods; generic core/facade ADRs reference
this document instead of listing concrete model names.

## Decision

Select three ML predictor methods, exposed as ML predictor IDs:

- **Linear/ridge regression**:
  [P-ADR-0002](P0002-context-conditioned-linear-regression.md)
- **Gradient-boosted tree ensemble (GBDT)**:
  [P-ADR-0003](P0003-gradient-boosted-tree-ensemble.md)
- **Masked CNN**:
  [P-ADR-0004](P0004-masked-cnn-predictor.md)

Supporting decisions shared by these predictors:

- Non-ML baseline predictor: LOCO-I/MED (classical baseline, not counted among
  the three ML methods).
- Per-channel model bundles: [P-ADR-0005](P0005-per-channel-model-artifacts.md)
  — each selected ML method consists of G/R/B channel artifacts.
- Shared target/features/interface contract:
  [P-ADR-0006](P0006-shared-ml-predictor-contract.md).
- Predictor injection into codec:
  [C-ADR-0001](../core/C0001-codec-dependency-injection.md).
- Training/evaluation/hyperparameter selection protocol:
  [C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md).

Library mapping and serialization:

| Selected predictor | Library | Serialization |
| --- | --- | --- |
| Linear/ridge | scikit-learn | `joblib.dump` / `joblib.load` |
| GBDT | scikit-learn | `joblib.dump` / `joblib.load` |
| Masked CNN | PyTorch | `torch.save` / `torch.load(weights_only=True)` |

Serialization details, metadata and checksums follow
[C-ADR-0006](../core/C0006-ml-libraries-and-model-serialization.md).

## Consequences

- The codec exposes three distinct ML predictor types: linear parametric, tree
  ensemble and neural network, covering the assignment requirement.
- Generic core/facade/benchmark ADRs reference this selection ADR instead of
  duplicating the predictor list.
- Model-specific ADRs define architectures, optimizers and hyperparameter grids;
  per-channel layout and shared contract remain separate ADRs.

## References

- *Adaptive linear prediction and classification (ALPC)*, Proceedings of the
  IEEE, 2000.
- *A Study of Prediction Methods Based on Machine Learning Techniques for
  Lossless Image Coding*, ICIP 2020.
- *Nonlinear Prediction of Multidimensional Signals via Deep Regression with
  Applications to Image Coding (PredNet)*, arXiv:1810.12568, 2018.
- Rhee et al., *A Learned Pixel-by-Pixel Lossless Image Compression Method with
  59K Parameters and Parallel Decoding (LPPLIC)*, arXiv:2212.01185, 2022.
- Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 2011.
- Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning
  Library*, NeurIPS 2019.
