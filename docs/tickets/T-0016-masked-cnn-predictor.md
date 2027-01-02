# T-0016 — Masked CNN predictor

- **Type:** implementation
- **Governing ADRs:** [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md)

## Goal

Implement the masked CNN predictor end to end: deterministic CPU PyTorch training, masked 5×5 plus pointwise architecture, L1/Laplace NLL losses, int16/rational-scale quantization with integer inference, `weights_only=True` torch artifacts and per-channel G/R/B bundle under predictor ID `masked_cnn`. Follow-up tests are written in [T-0016-T](T-0016-T-masked-cnn-predictor.md); this ticket changes production code only.

## Context

[P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md) selects the neural predictor architecture, grid and quantization; [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md) and [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md) enforce a 5×5 causal current-channel neighborhood plus fully decoded previous channels and MED-residual target. [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) requires `torch.save`/`torch.load(..., weights_only=True)` and optional `models` dependency group; [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) requires deterministic integer inference.

## In scope

- `src/jpg_compress/predictors/masked_cnn.py`: registered `masked_cnn` predictor with deterministic integer inference, quantized state, batch/stream prediction (no torch dependency required at import time).
- `src/jpg_compress/training/masked_cnn.py`: PyTorch CPU training, quantization, torch save/load helpers and architecture configs (training-only; lazy torch imports).
- `masked_cnn` bundle saving/loading through T-0012; `G/R/B` `.pt` artifacts + metadata under method `masked_cnn`, version `v1`.
- Composition root wiring in `cli/composition.py`: resolve predictor ID `masked_cnn`, resolve/validate the matching per-channel G/R/B model bundle through T-0012 (explicit bundle path or `models/masked_cnn/v1/` under the provided models root, method/version/hash validation, loaded once and injected), update container model reference fields, and keep all concrete construction in the composition root; missing torch fails clearly mentioning `uv sync --group models`.

## Requirements

- Input/causality contract:
  - Target is shared MED residual `actual_pixel - MED_prediction`; final prediction `clamp(round_integer(MED + model_correction), 0, (1 << bit_depth) - 1)` per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) and [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md).
  - Input tensor planes in G→R→B order up to current channel: G uses current G plane only; R uses G and current R; B uses G, R and current B. Current-channel 5×5 convolution kernel is masked so output at `(row, col)` depends only on strict causal current-channel offsets (5×5 positions above or left of current pixel; current and future offsets have zero weight). Previous channels are fully decoded and may be used without masking; later channels/current future pixels never enter. No channel-identity feature; per-channel model sees only its allowed planes.
  - Model architecture: 2 or 3 layers total; first layer masked 5×5 convolution, subsequent layers pointwise 1×1 convolutions; LeakyReLU slope `0.1`; hidden channels `32` or `64`; parameters in tens-of-thousands range; Laplace NLL variant has two heads (mean/log-scale) and uses mean as point prediction.
  - Grid (16 configurations, enumerated by T-0017): layers `{2, 3}`, hidden channels `{32, 64}`, loss `{L1, Laplace NLL}`, learning rate `{1e-4, 3e-4}`.
- Training per [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md) / [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md):
  - PyTorch CPU training with deterministic settings, `seed = 42`, optimizer AdamW with `weight_decay = 1e-4`, `batch_size = 256`, examples 200,000 causal patches per channel per epoch from training split, validation 20,000 patches per channel, max epochs 100, early stopping patience 10 on validation metric, gradient clipping norm `1.0`. Validation metric comes from T-0014's protocol (conditional residual entropy with MAE tie-break); expose injection/hook so T-0017 can drive early stopping without circular imports.
  - Training code runs only with optional `models` group (`torch==2.14.1`); importing package/deployed predictor must not require torch. Missing torch during training/masked_cnn load raises clear error mentioning `uv sync --group models`.
  - Raw float training checkpoints are never deployment artifacts.
- Quantization and deterministic integer inference:
  - Symmetric per-tensor int16 weights and int16 activations with int32 accumulation (choose/document per-tensor scales and any intermediate requantization so accumulators remain bounded/deterministic; rational/integer scale handling must be exact and shared); per-tensor scales calibrated on validation split and saved in metadata; deterministic rounding/clamp per [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md) and T-0004.
  - Deployed inference implements masked 5×5/pointwise integer operations in integer/NumPy integer code without calling PyTorch forward passes or floating-point inference; encoder batch and decoder sequential predictions are bit-identical.
  - Persist quantized state/tensors with `torch.save` and load with `torch.load(..., weights_only=True)` through T-0012; loaded state is injected and immutable; no torch calls/F I/O per pixel in inference.
- Predictor contract: implement T-0004 protocol under ID `masked_cnn`; batch/stream parity; sentinel current/future/later-channel values never affect outputs; G/R/B bundle metadata/checksum valid per [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md) and [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md).
- Composition/model-loading contract: explicit model path must be a valid bundle directory; otherwise resolve `models/masked_cnn/v1/` under the provided models root. Validate method/version/hash and inject the loaded bundle once; missing/invalid/mismatch fails clearly before encoding/decoding per [C-ADR-0003](../adr/core/C0003-container-format-and-model-artifacts.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md) and [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md). Missing torch/`models` group fails clearly with `uv sync --group models` guidance; do not construct concrete components outside the composition root.
- Modules cite governing ADR IDs in module docstrings and follow [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).

## Out of scope

- Training/evaluation pipeline orchestration, dataset split/sampling, grid search/selection/refit and committed deployment artifacts (T-0014/T-0017).
- Linear/GBDT predictors, other entropy coding, CLI, benchmark.
- GPU/ROCm training requirements or parallel/wavefront decoding optimization.
- Tests; tests belong to [T-0016-T](T-0016-T-masked-cnn-predictor.md).

## Acceptance

- `uv run ruff format --check .` passes.
- `uv run ruff check .` passes.
- `uv run mypy src tests` passes.
- Existing unit/static tests pass (`uv run pytest --random -m "not integration and not static"`).
- Predictor ID `masked_cnn` registered and wired through the composition root with lazy torch boundary and validated model bundle loading, supports 16 grid configurations via training helper, builds quantized int16 per-channel `.pt` artifacts with `weights_only=True` loading, and integer inference is deterministic with batch/stream parity.

## Handoff

- Production code only; do not write or edit tests (tests are written in [T-0016-T](T-0016-T-masked-cnn-predictor.md)).
- Read [C-ADR-0002](../adr/core/C0002-causal-traversal-and-channel-order.md), [C-ADR-0004](../adr/core/C0004-determinism-and-quantized-inference.md), [C-ADR-0005](../adr/core/C0005-training-evaluation-and-benchmark-protocol.md), [C-ADR-0006](../adr/core/C0006-ml-libraries-and-model-serialization.md), [P-ADR-0001](../adr/predictors/P0001-selected-ml-predictors.md), [P-ADR-0004](../adr/predictors/P0004-masked-cnn-predictor.md), [P-ADR-0005](../adr/predictors/P0005-per-channel-model-artifacts.md), [P-ADR-0006](../adr/predictors/P0006-shared-ml-predictor-contract.md), [coding standards](../standards/code.md) and [docstring standards](../standards/docstrings.md).
- Cite governing ADR IDs in module docstrings; do not import torch at module import time in deployed predictor/package paths; keep training helpers isolated; integer inference has no torch forward/float calls or I/O.
- Report changed files and commands run in the format from [ticket workflow](../../.agent/skills/ticket-workflow/SKILL.md). Stop and ask if mask layout, quantization arithmetic or early-stopping hook is ambiguous.
