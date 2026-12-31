# P-ADR-0004 — Masked CNN predictor

- **Category:** Predictor models

## Context

Neural predictors are strongly documented for lossless image coding:

- PredNet uses a causal DCNN and shows L1 training better minimizes residual
  entropy than L2/L∞, outperforming CALIC/GAP and MDL-PAR.
- Channel-wise progressive learning (ICIP 2020) predicts pixels and contexts
  progressively per channel with adaptive arithmetic coding.
- Duplex neural networks (IEEE Access 2021) jointly predict pixels and coding
  contexts.
- LPPLIC (arXiv 2022) uses a tiny masked CNN (~59K parameters) over a 5×5
  causal neighborhood predicting distribution parameters, achieving competitive
  Kodak results.
- L3C (CVPR 2019) and DLIC (2022) show full learned probabilistic codecs.

A plain MLP was initially considered, but masked convolution provides better
spatial inductive bias, matches LPPLIC/PredNet literature, and keeps parameter
count manageable.

## Decision

Use a **masked CNN predictor** as the neural predictor family.

- Input: 5×5 causal neighborhood in current channel plus already-decoded
  previous channels under the shared contract ([P-ADR-0006](P0006-shared-ml-predictor-contract.md), [C-ADR-0002](../core/C0002-causal-traversal-and-channel-order.md)).
- Causal masked convolution masks out current pixel and all future positions; only
  decoder-available values enter the network.
- Small architecture: 2–3 masked/pointwise convolution layers and 32–64 hidden
  channels, selected from the grid below; target tens of thousands of
  parameters.
- Target: shared MED-residual target
  ([P-ADR-0006](P0006-shared-ml-predictor-contract.md)); Laplace NLL variant
  predicts mean/log-scale and uses the mean as point prediction.
- Loss: L1/MAE or Laplace negative log-likelihood, selected from the grid below.
- Per-channel layout: masked CNN bundle per [P-ADR-0005](P0005-per-channel-model-artifacts.md); training protocol per
  [C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md).
- Fixed-point/integer inference per [C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md); quantized state persisted
  with `torch.save` and metadata per [C-ADR-0006](../core/C0006-ml-libraries-and-model-serialization.md).
- Raster-order sequential decoding; performance optimizations must preserve
  identical numerics and bitstream ([C-ADR-0002](../core/C0002-causal-traversal-and-channel-order.md)).

## Training and hyperparameters

Shared split, seed, metric and tuning protocol:
[C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md).

Fixed settings:

- framework: PyTorch, CPU training, deterministic settings, `seed = 42`;
- input: 5×5 causal current-channel neighborhood plus previous channels per
  [P-ADR-0006](P0006-shared-ml-predictor-contract.md);
- architecture: first masked 5×5 convolution, subsequent pointwise 1×1
  convolutions, LeakyReLU activation slope 0.1;
- optimizer: AdamW; `weight_decay = 1e-4`; `batch_size = 256`;
- training examples: 200,000 causal patches per channel per epoch from training
  split; validation examples: 20,000 per channel;
- max epochs 100, early stopping patience 10 on validation metric, gradient
  clipping norm 1.0;
- quantized inference: symmetric per-tensor int16 weights and int16 activations,
  int32 accumulation; per-tensor scales calibrated on validation split and saved
  in metadata; deterministic rounding/clamp per
  [C-ADR-0004](../core/C0004-determinism-and-quantized-inference.md).

Tuned grid (exhaustive, 16 configurations):

| Hyperparameter | Values |
| --- | --- |
| masked/pointwise layers | 2, 3 |
| hidden channels | 32, 64 |
| loss | L1, Laplace NLL (two-head mean/log-scale) |
| learning rate | 1e-4, 3e-4 |

One configuration is selected per predictor method using the average validation
metric across G/R/B channels; final G/R/B artifacts are retrained with that
configuration on all dataset pixels per
[C-ADR-0005](../core/C0005-training-evaluation-and-benchmark-protocol.md).

## Consequences

- Best compression potential among predictors; learns spatial and color
  nonlinear features.
- Higher compute/implementation cost; CPU decoding may be slow, requiring small
  channels, batched causal evaluation or future parallel decoding optimization.
- Directly supported by lossless-coding literature, unlike GBDT.

## References

- *Nonlinear Prediction of Multidimensional Signals via Deep Regression with
  Applications to Image Coding (PredNet)*, arXiv:1810.12568, 2018.
- Kim et al., *Channel-Wise Progressive Learning for Lossless Image
  Compression*, ICIP 2020.
- Kim et al., *Lossless Image Compression by Joint Prediction of Pixel and
  Context Using Duplex Neural Networks*, IEEE Access 2021.
- Rhee et al., *A Learned Pixel-by-Pixel Lossless Image Compression Method with
  59K Parameters and Parallel Decoding (LPPLIC)*, arXiv:2212.01185, 2022.
- Mentzer et al., *Practical Full Resolution Learned Lossless Image
  Compression (L3C)*, CVPR 2019.
- *Accelerated Deep Lossless Image Coding with Unified Parallelized GPU Coding
  Architecture (DLIC)*, arXiv:2207.05152, 2022.
