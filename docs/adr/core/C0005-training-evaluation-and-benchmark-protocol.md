# C-ADR-0005 — In-sample training, hyperparameter selection and benchmark protocol

- **Category:** Core

## Context

The assignment explicitly forbids evaluating custom methods on images that were
not used to train their models. The dataset contains 24 Kodak images. Results
must compare against PNG, JPEG, lossless JPEG and JPEG-LS, and must fairly isolate
the predictor contribution and the entropy-coder contribution. Hyperparameter
selection must also be deterministic and unambiguous.

## Decision

### Dataset and split protocol

- Use all 24 Kodak dataset images; no unseen images.
- Process channels progressively `G → R → B` per
  [C-ADR-0002](C0002-causal-traversal-and-channel-order.md).
- Fixed random seed: `seed = 42` for sampling, model initialization, clustering
  and PyTorch/sklearn randomness.
- Hyperparameter selection split: deterministic **90% train / 10% validation
  pixels per image** (both splits drawn from the same 24 images; every image
  contributes training pixels).
- Validation pixels are used for hyperparameter selection and early stopping.
- After selecting hyperparameters, final deployment artifacts are refit on all
  pixels of all 24 images.
- Final benchmark evaluates all pixels of the same 24 images; report results
  explicitly as in-sample per assignment constraint.

### Hyperparameter tuning protocol

- Fixed, exhaustive grid search over the model-specific grids stated in
  [P-ADR-0002](../predictors/P0002-context-conditioned-linear-regression.md),
  [P-ADR-0003](../predictors/P0003-gradient-boosted-tree-ensemble.md) and
  [P-ADR-0004](../predictors/P0004-masked-cnn-predictor.md). No random search.
- Tune one configuration per predictor method using the average validation
  metric across G/R/B channels; then train the three per-channel artifacts
  ([P-ADR-0005](../predictors/P0005-per-channel-model-artifacts.md)) with that
  configuration.
- Primary selection metric: validation empirical conditional residual entropy
  in bits per subpixel under the shared context model.
- Tie-breakers: validation mean absolute residual error, then smaller model
  artifact / faster inference.
- Selected configuration, full grid results, seed, split rule and validation
  metrics are stored in model `metadata.json`
  ([C-ADR-0006](C0006-ml-libraries-and-model-serialization.md)).

### Benchmark matrix

1. Existing baselines: Raw PPM, PNG original, PNG optipng, JPG Q95, lossless
   JPEG, JPEG-LS.
2. LOCO-I/MED baseline predictor combined with every selected entropy coder
   ([E-ADR-0001](../entropy/E0001-selected-entropy-coders.md)).
3. Every selected ML predictor method
   ([P-ADR-0001](../predictors/P0001-selected-ml-predictors.md)) combined with
   every selected entropy coder.
4. Entropy ablation: identical predictor/contexts encoded by each selected
   backend using its appropriate residual representation
   ([E-ADR-0004](../entropy/E0004-entropy-facade.md)).
5. Predictor ablation: same entropy coder with all selected predictors.
6. Number of custom combinations is derived from the two selection ADRs; the
   full matrix is reported in benchmark results.

### Metrics

- bits per subpixel (and keep existing bpp convention documented),
- compression ratio vs raw 24-bit RGB,
- savings percentage,
- encode and decode times,
- compressed payload size including container/header/table overhead,
- model artifact size reported separately from compressed payload size.

## Consequences

- Every compressed file is accounted for completely; histogram/header overhead
  is not hidden.
- In-sample results may look stronger than generalization; this is intentional
  per assignment rules and must be documented in the report.
- Hyperparameter tuning is reproducible and not ambiguous.
- Results identify whether gains come from better prediction or better entropy
  coding.

## References

- ISO/IEC 14495-1 / ITU-T T.87, *JPEG-LS*, 1998.
- *Comparison of entropy coders for lossless grayscale image compression*,
  CDICS 2023.
- Mentzer et al., *Practical Full Resolution Learned Lossless Image
  Compression (L3C)*, CVPR 2019.
- Ulacha, Łazoryszczak, *Lossless Image Compression Using Context-Dependent
  Linear Prediction Based on Mean Absolute Error Minimization*, Entropy, 2024.
