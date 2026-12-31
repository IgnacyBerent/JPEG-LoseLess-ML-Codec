# CORE-ADR-0005 — In-sample training/evaluation and structured codec benchmark

- **Category:** Core

## Context

The assignment explicitly forbids evaluating custom methods on images that were
not used to train their models. The dataset contains 24 Kodak images. Results
must compare against PNG, JPEG, lossless JPEG and JPEG-LS, and must fairly isolate
the predictor contribution and the entropy-coder contribution.

## Decision

Training and evaluation protocol:

- train each ML predictor on the provided dataset images and evaluate only on
  those same images, as required by the assignment;
- report results honestly as in-sample; make no claims about unseen images;
- use fixed random seeds and persist training provenance in model metadata
  (CORE-ADR-0006);
- use the same training samples/features and same causal channel order across
  linear, GBDT and masked CNN predictors where possible.

Benchmark matrix:

1. Existing baselines: Raw PPM, PNG original, PNG optipng, JPG Q95, lossless
   JPEG, JPEG-LS.
2. LOCO-I/MED predictor with all three entropy coders: rANS, adaptive range
   coder and adaptive Golomb-Rice baseline.
3. Each ML predictor method with all three entropy coders.
4. Entropy ablation: identical predictor/contexts encoded by rANS vs adaptive
   range coder vs adaptive Golomb-Rice (each backend uses its appropriate
   residual representation from E-ADR-0003).
5. Predictor ablation: same entropy coder with all predictors.
6. This yields 12 custom codec combinations (`4 predictors × 3 entropy
   coders`) plus the 6 existing baselines.

Metrics:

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
- Benchmark runs are reproducible via seeds and saved metadata.
- Results can identify whether gains come from better prediction or better
  entropy coding.

## References

- ISO/IEC 14495-1 / ITU-T T.87, *JPEG-LS*, 1998.
- *Comparison of entropy coders for lossless grayscale image compression*,
  CDICS 2023.
- Mentzer et al., *Practical Full Resolution Learned Lossless Image
  Compression (L3C)*, CVPR 2019.
- Ulacha, Łazoryszczak, *Lossless Image Compression Using Context-Dependent
  Linear Prediction Based on Mean Absolute Error Minimization*, Entropy, 2024.
