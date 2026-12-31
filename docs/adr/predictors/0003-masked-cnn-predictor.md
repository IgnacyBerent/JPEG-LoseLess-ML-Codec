# P-ADR-0003 — Masked CNN predictor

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
  previous channels in G→R→B order.
- Causal masked convolution masks out current pixel and all future positions; only
  decoder-available values enter the network.
- Small architecture: 2–4 masked/pointwise convolution layers, moderate channel
  width, target tens of thousands to ~100K parameters.
- Target: residual correction relative to MED/LOCO-I; optionally predict
  residual distribution parameters (mean/scale or GMM) if entropy pipeline is
  extended.
- Loss: L1/MAE first; optionally compare Laplace/GMM negative log-likelihood or
  L2.
- Per-channel layout: train separate masked CNNs for G, R and B as one
  `masked_cnn` predictor bundle (P-ADR-0004).
- Train on sampled causal patches from provided dataset; evaluate only on
  training images per assignment constraint.
- Quantize weights/activations to fixed-point/integer inference for bit-exact
  encode/decode; save quantized state via `torch.save` and metadata under
  `models/` (CORE-ADR-0006).
- Raster-order sequential decoding initially; performance optimizations must
  preserve identical numerics and bitstream.

## Consequences

- Best compression potential among predictors; learns spatial and color
  nonlinear features.
- Higher compute/implementation cost; CPU decoding may be slow, requiring small
  channels, batched causal evaluation or future parallel decoding optimization.
- Fixed-point quantization required for deterministic lossless reconstruction.
- Produces 3 channel artifacts bundled as one masked-CNN predictor method.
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
