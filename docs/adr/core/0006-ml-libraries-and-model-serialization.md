# CORE-ADR-0006 — scikit-learn and PyTorch with library-native model serialization

- **Category:** Core

## Context

The project uses scikit-learn for linear/ridge and gradient-boosted tree
predictors and PyTorch for the masked CNN. Trained models must be saved under
`models/`, loaded deterministically at encode/decode time, versioned, and
mapped to channel artifacts (P-ADR-0004) while preserving bit-exact
quantized inference (CORE-ADR-0004).

## Decision

Use the libraries both for training and for artifact serialization:

- **scikit-learn** (`sklearn`) for linear/ridge and GBDT models;
  save/load artifacts with `joblib.dump` / `joblib.load`.
- **PyTorch** (`torch`) for masked CNN training;
  save model weights/state with `torch.save` and load with
  `torch.load(..., weights_only=True)`.
- Model architecture/hyperparameters, channel, predictor method, library
  versions, dataset files, seed, quantization scales, and checksums live in
  `metadata.json` next to the model files.
- Post-training fixed-point/integer quantization (CORE-ADR-0004) is applied
  before final deployment artifacts are saved; quantized coefficients/tensors
  are stored through the library-native serializers and inference uses the
  deterministic integer path.
- Add runtime dependencies with `uv`:
  - `scikit-learn`
  - `torch` (CPU-appropriate wheel preferred; verify Python 3.14 wheel
    availability before locking)
  - `joblib` explicitly declared even if normally installed with scikit-learn
- Validate artifact checksums and library/version metadata before loading.
- Tests cover save → load → predict equality and encoder/decoder prediction
  equality.

## Consequences

- Uses standard, well-understood ML tooling and serialization formats.
- PyTorch/scikit-learn become runtime dependencies because compress/decompress
  loads trained predictors; installation footprint and Python 3.14 wheel
  compatibility must be verified.
- Serialized joblib/pickle artifacts are trusted local files; `torch.load` uses
  `weights_only=True` to avoid arbitrary code execution.
- Quantized state must be tested for cross-run determinism; raw floating
  training checkpoints are not deployment artifacts.
- Library version changes are tracked in artifact metadata for reproducibility.

## References

- Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 2011.
- Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning
  Library*, NeurIPS 2019.
- Weinberger, Seroussi, Sapiro, *The LOCO-I Lossless Image Compression
  Algorithm*, IEEE TIP, 2000 (integer/bit-exact coding requirements).
