"""PyTorch CPU training, quantization and bundle export for the masked CNN.

Implements the exhaustive 16-configuration masked CNN grid, deterministic CPU
training, early-stopping hook and per-channel bundle provenance of C-ADR-0005
and P-ADR-0004, symmetric per-tensor int16 weight/activation quantization with
exact rational scales and round-half-away-from-zero rules of C-ADR-0004, torch
serialization and metadata of C-ADR-0006, P-ADR-0001 and P-ADR-0005, the
shared causal MED-residual target/features of P-ADR-0006 and C-ADR-0002, and
validation evaluation integration of E-ADR-0004 and P-ADR-0002. This
training-only module is never imported by deployed predictor, entropy, codec or
format paths; PyTorch is imported lazily only when training or export helpers
run. Raw floating-point training checkpoints are never deployment artifacts.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version as installed_version
from pathlib import Path
from typing import Any, Final

import numpy as np

from jpg_compress.contracts import ModelBundleMetadataSchema
from jpg_compress.format.artifacts import (
    DEFAULT_VERSION,
    SCHEMA_VERSION,
    bundle_directory,
    channel_filename,
    channel_path,
    compute_bundle_hash,
    save_channel_artifact,
    sha256_file,
    validate_metadata,
    write_bundle_metadata,
)
from jpg_compress.predictors.features import FEATURE_CONTRACT_VERSION, extract_target_plane
from jpg_compress.predictors.loco_i import _med_plane
from jpg_compress.predictors.masked_cnn import (
    _INPUT_TERMS_BY_CHANNEL,
    ACCUMULATOR_BITS,
    CAUSAL_KERNEL_MASK,
    INT16_SYMMETRIC_MAX,
    INT16_SYMMETRIC_MIN,
    KERNEL_SIZE,
    LAYER_KIND_MASKED_CONV,
    LAYER_KIND_POINTWISE,
    LEAKY_RELU_SLOPE_DENOMINATOR,
    LEAKY_RELU_SLOPE_NUMERATOR,
    LOSS_L1,
    LOSS_LAPLACE_NLL,
    MASKED_CNN_ARTIFACT_FORMAT,
    MASKED_CNN_FORMAT_VERSION,
    MASKED_CNN_LOSSES,
    POINTWISE_KERNEL_SIZE,
    QUANTIZATION_FORMAT,
    MaskedCNNChannelModel,
    MaskedCNNLayer,
    RationalScale,
    _accumulate_batch,
    _apply_activation_requantization,
    _finalize_batch,
    _first_layer_batch,
    _quantize_activation_array,
    channel_model_from_artifact,
)
from jpg_compress.predictors.registry import MASKED_CNN_ID
from jpg_compress.utils.fixedpoint import INT32_MAX, INT32_MIN, round_div
from jpg_compress.utils.pixels import (
    CHANNEL_ORDER,
    DEFAULT_BIT_DEPTH,
    extract_causal_plane,
)

TRAINING_SEED: Final = 42
MASKED_CNN_SEED: Final = TRAINING_SEED

MASKED_CNN_LAYERS: Final[tuple[int, ...]] = (2, 3)
MASKED_CNN_HIDDEN_CHANNELS: Final[tuple[int, ...]] = (32, 64)
MASKED_CNN_LOSS_L1: Final = LOSS_L1
MASKED_CNN_LOSS_LAPLACE_NLL: Final = LOSS_LAPLACE_NLL
MASKED_CNN_LEARNING_RATES: Final[tuple[float, ...]] = (1e-4, 3e-4)

MASKED_CNN_OPTIMIZER: Final = "adamw"
MASKED_CNN_WEIGHT_DECAY: Final = 1e-4
MASKED_CNN_BATCH_SIZE: Final = 256
MASKED_CNN_TRAIN_EXAMPLES_PER_CHANNEL: Final = 200_000
MASKED_CNN_VALIDATION_EXAMPLES_PER_CHANNEL: Final = 20_000
MASKED_CNN_MAX_EPOCHS: Final = 100
MASKED_CNN_EARLY_STOPPING_PATIENCE: Final = 10
MASKED_CNN_GRADIENT_CLIP_NORM: Final = 1.0

QUANTIZATION_METADATA_FORMAT: Final = QUANTIZATION_FORMAT
SCALE_SIGNIFICAND_BITS: Final = 15
_ZERO_TENSOR_SCALE: Final = RationalScale(numerator=1, denominator=1 << SCALE_SIGNIFICAND_BITS)

MISSING_TORCH_MESSAGE: Final = (
    "PyTorch is required to train masked_cnn models; "
    "install the optional models group with `uv sync --group models`."
)

_CHANNEL_INDEX: Final[Mapping[str, int]] = {"G": 0, "R": 1, "B": 2}
_REQUIRED_LIBRARIES: Final[tuple[str, ...]] = ("numpy", "torch")
_PATCH_DIMENSIONS: Final = 4
_TARGET_DIMENSIONS: Final = 1
_KERNEL_AXES: Final = KERNEL_SIZE
_ALL_KERNEL_OFFSETS: Final[tuple[tuple[int, int, int, int], ...]] = tuple(
    (
        kernel_row,
        kernel_col,
        kernel_row - (KERNEL_SIZE - 1) // 2,
        kernel_col - (KERNEL_SIZE - 1) // 2,
    )
    for kernel_row in range(KERNEL_SIZE)
    for kernel_col in range(KERNEL_SIZE)
)
_MASKED_KERNEL_OFFSETS: Final[tuple[tuple[int, int, int, int], ...]] = tuple(
    entry for entry in _ALL_KERNEL_OFFSETS if bool(CAUSAL_KERNEL_MASK[entry[0], entry[1]])
)
_VALIDATION_CALIBRATION_BATCH: Final = 4096
_TRAINING_BATCH_CHUNK: Final = 4096

type ValidationMetricValue = float | tuple[float, ...] | list[float]
type ValidationMetricHook = Callable[[MaskedCNNChannelModel], ValidationMetricValue]


@dataclass(frozen=True, slots=True)
class MaskedCNNConfig:
    """One point of the exhaustive 16-configuration masked CNN grid.

    Grid fields are ``layers`` in ``{2, 3}``, ``hidden_channels`` in
    ``{32, 64}``, ``loss`` in ``{"l1", "laplace_nll"}`` and ``learning_rate``
    in ``{1e-4, 3e-4}``. Fixed protocol settings default to AdamW,
    ``weight_decay = 1e-4``, ``batch_size = 256``, 200,000 training / 20,000
    validation examples per channel, 100 maximum epochs, early-stopping
    patience 10, gradient clipping norm 1.0 and seed 42 (P-ADR-0004,
    C-ADR-0005). Resource fields may be lowered for tiny deterministic smoke
    runs; fixed defaults are recorded in metadata.
    """

    layers: int
    hidden_channels: int
    loss: str
    learning_rate: float
    optimizer: str = MASKED_CNN_OPTIMIZER
    weight_decay: float = MASKED_CNN_WEIGHT_DECAY
    batch_size: int = MASKED_CNN_BATCH_SIZE
    train_examples_per_channel: int = MASKED_CNN_TRAIN_EXAMPLES_PER_CHANNEL
    validation_examples_per_channel: int = MASKED_CNN_VALIDATION_EXAMPLES_PER_CHANNEL
    max_epochs: int = MASKED_CNN_MAX_EPOCHS
    early_stopping_patience: int = MASKED_CNN_EARLY_STOPPING_PATIENCE
    gradient_clip_norm: float = MASKED_CNN_GRADIENT_CLIP_NORM
    seed: int = MASKED_CNN_SEED

    def __post_init__(self) -> None:
        if self.layers not in MASKED_CNN_LAYERS:
            raise ValueError(
                f"Unsupported masked CNN layer count {self.layers!r}; "
                f"expected one of {MASKED_CNN_LAYERS}."
            )
        if self.hidden_channels not in MASKED_CNN_HIDDEN_CHANNELS:
            raise ValueError(
                f"Unsupported masked CNN hidden channel count {self.hidden_channels!r}; "
                f"expected one of {MASKED_CNN_HIDDEN_CHANNELS}."
            )
        if self.loss not in MASKED_CNN_LOSSES:
            raise ValueError(
                f"Unsupported masked CNN loss {self.loss!r}; expected one of {MASKED_CNN_LOSSES}."
            )
        if self.learning_rate not in MASKED_CNN_LEARNING_RATES:
            raise ValueError(
                f"Unsupported masked CNN learning rate {self.learning_rate!r}; "
                f"expected one of {MASKED_CNN_LEARNING_RATES}."
            )
        if self.optimizer != MASKED_CNN_OPTIMIZER:
            raise ValueError(
                f"Masked CNN optimizer must be {MASKED_CNN_OPTIMIZER!r}; got {self.optimizer!r}."
            )
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(
                f"Masked CNN weight decay must be finite and non-negative; got {self.weight_decay!r}."
            )
        _require_positive_int(self.batch_size, "batch_size")
        _require_positive_int(self.train_examples_per_channel, "train_examples_per_channel")
        _require_positive_int(
            self.validation_examples_per_channel, "validation_examples_per_channel"
        )
        _require_positive_int(self.max_epochs, "max_epochs")
        _require_positive_int(self.early_stopping_patience, "early_stopping_patience")
        if not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0.0:
            raise ValueError(
                "Masked CNN gradient clip norm must be finite and positive; "
                f"got {self.gradient_clip_norm!r}."
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"Masked CNN seed must be an integer; got {type(self.seed).__name__}.")

    def as_metadata(self) -> dict[str, object]:
        """Return the deterministic JSON-serializable configuration mapping."""
        return {
            "layers": self.layers,
            "hidden_channels": self.hidden_channels,
            "loss": self.loss,
            "learning_rate": self.learning_rate,
            "optimizer": self.optimizer,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "train_examples_per_channel": self.train_examples_per_channel,
            "validation_examples_per_channel": self.validation_examples_per_channel,
            "max_epochs": self.max_epochs,
            "early_stopping_patience": self.early_stopping_patience,
            "gradient_clip_norm": self.gradient_clip_norm,
            "seed": self.seed,
        }


@dataclass(frozen=True, slots=True)
class MaskedCNNChannelFit:
    """Deployable quantized masked CNN channel model plus fit metadata."""

    model: MaskedCNNChannelModel
    metadata: dict[str, object]


@dataclass(frozen=True, slots=True)
class MaskedCNNBundleProvenance:
    """Caller-supplied provenance fields written into T-0012 bundle metadata."""

    dataset_files: tuple[str, ...] = ()
    seed: int = TRAINING_SEED
    split: Mapping[str, object] = field(default_factory=dict)
    tuning: Mapping[str, object] = field(default_factory=dict)
    architecture: Mapping[str, object] = field(default_factory=dict)
    hyperparameters: Mapping[str, object] = field(default_factory=dict)


def enumerate_masked_cnn_configs() -> tuple[MaskedCNNConfig, ...]:
    """Enumerate all 16 exhaustive masked CNN grid configurations."""
    return tuple(
        MaskedCNNConfig(
            layers=layers,
            hidden_channels=hidden_channels,
            loss=loss,
            learning_rate=learning_rate,
        )
        for layers in MASKED_CNN_LAYERS
        for hidden_channels in MASKED_CNN_HIDDEN_CHANNELS
        for loss in MASKED_CNN_LOSSES
        for learning_rate in MASKED_CNN_LEARNING_RATES
    )


def masked_cnn_fixed_settings() -> dict[str, object]:
    """Return the fixed masked CNN protocol settings recorded in metadata."""
    return {
        "optimizer": MASKED_CNN_OPTIMIZER,
        "weight_decay": MASKED_CNN_WEIGHT_DECAY,
        "batch_size": MASKED_CNN_BATCH_SIZE,
        "train_examples_per_channel": MASKED_CNN_TRAIN_EXAMPLES_PER_CHANNEL,
        "validation_examples_per_channel": MASKED_CNN_VALIDATION_EXAMPLES_PER_CHANNEL,
        "max_epochs": MASKED_CNN_MAX_EPOCHS,
        "early_stopping_patience": MASKED_CNN_EARLY_STOPPING_PATIENCE,
        "gradient_clip_norm": MASKED_CNN_GRADIENT_CLIP_NORM,
        "seed": MASKED_CNN_SEED,
    }


def masked_cnn_quantization_metadata() -> dict[str, object]:
    """Return the normative int16/rational-scale quantization description."""
    return {
        "format": QUANTIZATION_METADATA_FORMAT,
        "weights_dtype": "int16",
        "activations_dtype": "int16",
        "bias_dtype": "int32",
        "accumulator": "int32",
        "accumulator_bits": ACCUMULATOR_BITS,
        "accumulation": "exact_integer_dot_plus_bias_saturated_to_signed_int32",
        "weights_symmetric_range": [INT16_SYMMETRIC_MIN, INT16_SYMMETRIC_MAX],
        "activations_symmetric_range": [INT16_SYMMETRIC_MIN, INT16_SYMMETRIC_MAX],
        "weight_scale": "per_tensor_symmetric_rational",
        "activation_scale": "per_tensor_symmetric_rational_calibrated_on_validation_split",
        "bias_scale": "input_activation_scale_times_weight_scale",
        "scale_representation": "rational_numerator_over_denominator",
        "scale_significand_bits": SCALE_SIGNIFICAND_BITS,
        "rounding": "round-half-away-from-zero",
        "requantization": "exact_rational_round_div",
        "saturation": "symmetric_int16_tensors_and_signed_int32_accumulator",
        "leaky_relu_slope": {
            "numerator": LEAKY_RELU_SLOPE_NUMERATOR,
            "denominator": LEAKY_RELU_SLOPE_DENOMINATOR,
        },
        "raw_float_checkpoints_deployable": False,
    }


def rational_scale_from_max(max_abs: float) -> RationalScale:
    """Choose an exact positive dyadic rational scale for a tensor maximum.

    The scale maps ``max_abs`` into the symmetric int16 range with a bounded
    15-bit significand and power-of-two denominator, keeping all later
    inference ratios exact and representable in signed int64 (C-ADR-0004).
    """
    if isinstance(max_abs, bool) or not isinstance(max_abs, (int, float)):
        raise TypeError(f"max_abs must be a real number; got {type(max_abs).__name__}.")
    value = float(max_abs)
    if not math.isfinite(value):
        raise ValueError(f"Cannot calibrate a scale from non-finite value {value!r}.")
    if value < 0.0:
        raise ValueError(f"Scale calibration maximum must be non-negative; got {value!r}.")
    if value == 0.0:
        return _ZERO_TENSOR_SCALE
    numerator, denominator = value.as_integer_ratio()
    _mantissa_exponent, binary_exponent = math.frexp(value)
    shift = (2 * SCALE_SIGNIFICAND_BITS) - binary_exponent
    if shift >= 0:
        scaled_denominator = denominator * INT16_SYMMETRIC_MAX
        scaled_numerator = numerator << shift if shift > 0 else numerator
        mantissa = round_div(scaled_numerator, scaled_denominator)
    else:
        scaled_num = numerator
        scaled_den = (denominator * INT16_SYMMETRIC_MAX) << (-shift)
        mantissa = round_div(scaled_num, scaled_den)
    if mantissa >= (1 << SCALE_SIGNIFICAND_BITS):
        mantissa = mantissa // 2
        shift -= 1
    if mantissa <= 0:
        mantissa = 1
    if shift >= 0:
        scale_denominator = 1 << shift
        scale_numerator = mantissa
    else:
        scale_numerator = mantissa << (-shift)
        scale_denominator = 1
    divisor = math.gcd(scale_numerator, scale_denominator)
    return RationalScale(
        numerator=scale_numerator // divisor,
        denominator=scale_denominator // divisor,
    )


def quantize_symmetric_int16(values: np.ndarray, scale: RationalScale) -> np.ndarray:
    """Quantize real values to symmetric int16 with exact rational rounding.

    Each value is rounded half away from zero after dividing by ``scale`` and
    clamped to ``[-32767, 32767]`` (C-ADR-0004).
    """
    source = _real_array(values, "values")
    quantized = np.empty(source.shape, dtype=np.int16)
    flat_source = source.reshape(-1)
    flat_quantized = quantized.reshape(-1)
    for index in range(flat_source.shape[0]):
        numerator, denominator = _real_ratio(flat_source[index])
        scaled = round_div(
            numerator * scale.denominator,
            denominator * scale.numerator,
        )
        flat_quantized[index] = np.int16(_clamp_symmetric_int16(scaled))
    return quantized


def quantize_symmetric_int32(values: np.ndarray, scale: RationalScale) -> np.ndarray:
    """Quantize real bias values to signed int32 with exact rational rounding."""
    source = _real_array(values, "values")
    quantized = np.empty(source.shape, dtype=np.int32)
    flat_source = source.reshape(-1)
    flat_quantized = quantized.reshape(-1)
    for index in range(flat_source.shape[0]):
        numerator, denominator = _real_ratio(flat_source[index])
        scaled = round_div(
            numerator * scale.denominator,
            denominator * scale.numerator,
        )
        flat_quantized[index] = np.int32(_clamp_int32(scaled))
    return quantized


def extract_masked_cnn_patches(
    buffer: np.ndarray,
    channel: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> np.ndarray:
    """Extract full 5x5 causal input patches for one channel.

    Returns an ``int64`` array of shape ``(height, width, channel + 1, 5, 5)``
    in G -> R -> B plane order up to the current channel. Previous-channel
    patches use all 25 offsets because those planes are already decoded;
    current-channel patches contain only strict causal offsets, with masked
    current/future offsets left at zero and never read from ``buffer``.
    """
    if channel not in (0, 1, 2):
        raise ValueError(f"Channel index must be 0, 1 or 2; got {channel!r}.")
    height = int(buffer.shape[0])
    width = int(buffer.shape[1])
    patches = np.zeros((height, width, channel + 1, KERNEL_SIZE, KERNEL_SIZE), dtype=np.int64)
    for plane in range(channel + 1):
        if plane == channel:
            spatial_offsets: tuple[tuple[int, int], ...] = tuple(
                (row, col) for _r, _c, row, col in _MASKED_KERNEL_OFFSETS
            )
            extracted = extract_causal_plane(
                buffer,
                channel,
                spatial_offsets,
                bit_depth=bit_depth,
            )
            for index, (kernel_row, kernel_col, _dr, _dc) in enumerate(_MASKED_KERNEL_OFFSETS):
                patches[..., plane, kernel_row, kernel_col] = extracted[..., index]
        else:
            channel_offsets: tuple[tuple[int, int, int], ...] = tuple(
                (plane - channel, row, col) for _r, _c, row, col in _ALL_KERNEL_OFFSETS
            )
            extracted = extract_causal_plane(
                buffer,
                channel,
                channel_offsets,
                bit_depth=bit_depth,
            )
            for index, (kernel_row, kernel_col, _dr, _dc) in enumerate(_ALL_KERNEL_OFFSETS):
                patches[..., plane, kernel_row, kernel_col] = extracted[..., index]
    return patches


def extract_masked_cnn_channel_data(
    buffer: np.ndarray,
    channel: int,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened causal patches and shared MED-residual targets.

    The result is ``(patches, targets)`` where patches have shape
    ``(height * width, channel + 1, 5, 5)`` and targets have shape
    ``(height * width,)``.
    """
    patches = extract_masked_cnn_patches(buffer, channel, bit_depth=bit_depth)
    targets = extract_target_plane(buffer, channel, bit_depth=bit_depth)
    height = int(buffer.shape[0])
    width = int(buffer.shape[1])
    return (
        np.asarray(patches.reshape(height * width, patches.shape[2], KERNEL_SIZE, KERNEL_SIZE)),
        np.asarray(targets.reshape(height * width), dtype=np.int64),
    )


def build_masked_cnn_network(config: MaskedCNNConfig, *, channel: str) -> Any:
    """Build the deterministic floating-point PyTorch training network."""
    _require_config(config)
    if channel not in CHANNEL_ORDER:
        raise ValueError(f"Unsupported channel {channel!r}; expected one of {CHANNEL_ORDER}.")
    torch = _import_torch()
    _configure_torch(torch, config.seed)
    return _build_network(torch, config, _CHANNEL_INDEX[channel] + 1, _CHANNEL_INDEX[channel])


def quantize_masked_cnn_channel(
    network: Any,
    *,
    channel: str,
    config: MaskedCNNConfig,
    validation_patches: np.ndarray,
) -> MaskedCNNChannelModel:
    """Quantize a trained float network into a deployable int16 channel model.

    Weight scales come from each tensor's maximum magnitude; activation scales
    are calibrated from float validation-split patches; biases share the exact
    rational pre-activation scale (P-ADR-0004, C-ADR-0004).
    """
    _require_config(config)
    if channel not in CHANNEL_ORDER:
        raise ValueError(f"Unsupported channel {channel!r}; expected one of {CHANNEL_ORDER}.")
    channel_index = _CHANNEL_INDEX[channel]
    torch = _import_torch()
    validation = _validate_patch_matrix(
        validation_patches,
        input_channels=channel_index + 1,
        label="validation_patches",
    )
    float_layers = _extract_float_layers(network, torch, channel_index)
    activation_scales = _calibrate_activation_scales(
        torch,
        network,
        validation,
        config,
    )
    layers: list[MaskedCNNLayer] = []
    for layer_index, (weights, bias) in enumerate(float_layers):
        weight_scale = rational_scale_from_max(_max_abs(weights))
        weights_q = quantize_symmetric_int16(weights, weight_scale)
        if layer_index == 0:
            # Causal current-channel mask; previous channels stay fully unmasked.
            weights_q[:, channel_index, ~CAUSAL_KERNEL_MASK] = 0
            kind = LAYER_KIND_MASKED_CONV
            kernel = KERNEL_SIZE
        else:
            kind = LAYER_KIND_POINTWISE
            kernel = POINTWISE_KERNEL_SIZE
        input_scale = activation_scales[layer_index]
        output_scale = activation_scales[layer_index + 1]
        preactivation_scale = _multiply_scales(input_scale, weight_scale)
        bias_q = quantize_symmetric_int32(bias, preactivation_scale)
        layers.append(
            MaskedCNNLayer(
                kind=kind,
                in_channels=int(weights.shape[1]),
                out_channels=int(weights.shape[0]),
                kernel_size=kernel,
                weights_q=weights_q,
                bias_q=bias_q,
                input_scale=input_scale,
                weight_scale=weight_scale,
                output_scale=output_scale,
            )
        )
    return MaskedCNNChannelModel(
        channel=channel,
        layers=tuple(layers),
        loss=config.loss,
        feature_contract_version=FEATURE_CONTRACT_VERSION,
        format_version=MASKED_CNN_FORMAT_VERSION,
    )


def predict_masked_cnn_patches(
    model: MaskedCNNChannelModel,
    patches: np.ndarray,
) -> np.ndarray:
    """Predict pixels from pre-extracted causal patches using integer inference.

    Applies the same quantized integer layer arithmetic and final MED-residual
    combination as the deployed masked CNN predictor (C-ADR-0004, P-ADR-0006),
    but consumes an ``(N, channel + 1, 5, 5)`` patch matrix so offline
    validation can score candidate channel models without materializing image
    planes. The returned ``int64`` predictions are in ``[0, 255]``.
    """
    if not isinstance(model, MaskedCNNChannelModel):
        raise TypeError(f"model must be a MaskedCNNChannelModel; got {type(model).__name__}.")
    channel_index = _CHANNEL_INDEX[model.channel]
    patch_data = _validate_patch_matrix(
        patches,
        input_channels=channel_index + 1,
        label="patches",
    )
    terms = _INPUT_TERMS_BY_CHANNEL[channel_index]
    raw_columns = np.empty((int(patch_data.shape[0]), len(terms)), dtype=np.int64)
    for column, (plane, kernel_row, kernel_col, _offset) in enumerate(terms):
        raw_columns[:, column] = patch_data[:, plane, kernel_row, kernel_col]
    first = model.layers[0]
    quantized = _quantize_activation_array(raw_columns, first.input_scale)
    first_weights = np.asarray(
        [
            [int(first.weights_q[output, plane, row, col]) for plane, row, col, _offset in terms]
            for output in range(first.out_channels)
        ],
        dtype=np.int64,
    )
    accumulators = _first_layer_batch(first, quantized, first_weights)
    accumulators = _apply_activation_requantization(accumulators, first)
    for layer_index in range(1, len(model.layers)):
        layer = model.layers[layer_index]
        weights = np.asarray(
            layer.weights_q[:, :, 0, 0],
            dtype=np.int64,
        ).reshape(layer.out_channels, layer.in_channels)
        accumulators = _accumulate_batch(layer, accumulators, weights)
        if layer_index < len(model.layers) - 1:
            accumulators = _apply_activation_requantization(accumulators, layer)
    center = KERNEL_SIZE // 2
    med_values = _med_plane(
        patch_data[:, channel_index, center, center - 1],
        patch_data[:, channel_index, center - 1, center],
        patch_data[:, channel_index, center - 1, center - 1],
        bit_depth=DEFAULT_BIT_DEPTH,
    )
    return np.asarray(
        _finalize_batch(
            accumulators[:, 0],
            final_layer=model.layers[-1],
            med_values=np.asarray(med_values, dtype=np.int64),
            bit_depth=DEFAULT_BIT_DEPTH,
        ),
        dtype=np.int64,
    )


def fit_masked_cnn_channel(
    train_patches: np.ndarray,
    train_targets: np.ndarray,
    validation_patches: np.ndarray,
    validation_targets: np.ndarray,
    *,
    channel: str,
    config: MaskedCNNConfig,
    validation_metric_hook: ValidationMetricHook | None = None,
) -> MaskedCNNChannelFit:
    """Train, early-stop, quantize and describe one per-channel masked CNN.

    Args:
        train_patches: Integer patches of shape ``(N, channel + 1, 5, 5)``.
        train_targets: Shared MED-residual targets of shape ``(N,)``.
        validation_patches: Validation patch matrix for scale calibration.
        validation_targets: Validation MED-residual targets of shape ``(M,)``.
        channel: Channel name ``G``, ``R`` or ``B``.
        config: One exhaustive-grid configuration with protocol settings.
        validation_metric_hook: Optional hook receiving the quantized candidate
            model each epoch and returning a lower-is-better primary metric or
            a tuple whose lexicographic order implements tie-breaking. T-0017
            injects validation entropy/MAE through this hook without importing
            this module from metrics.

    Returns:
        The quantized channel model and deterministic fit metadata.

    Raises:
        ImportError: If PyTorch / the optional ``models`` group is missing.
        TypeError: If arrays, config or hook results have invalid types.
        ValueError: If inputs are empty/malformed or hook values are non-finite.
    """
    _require_config(config)
    if channel not in CHANNEL_ORDER:
        raise ValueError(f"Unsupported channel {channel!r}; expected one of {CHANNEL_ORDER}.")
    channel_index = _CHANNEL_INDEX[channel]
    input_channels = channel_index + 1
    train_data = _validate_patch_matrix(
        train_patches,
        input_channels=input_channels,
        label="train_patches",
    )
    validation_data = _validate_patch_matrix(
        validation_patches,
        input_channels=input_channels,
        label="validation_patches",
    )
    train_target_data = _validate_target_vector(train_targets, int(train_data.shape[0]))
    validation_target_data = _validate_target_vector(
        validation_targets,
        int(validation_data.shape[0]),
    )
    torch = _import_torch()
    _configure_torch(torch, config.seed)
    network = _build_network(torch, config, input_channels, channel_index)
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    train_patch_tensor = torch.from_numpy(np.asarray(train_data, dtype=np.float32))
    train_target_tensor = torch.from_numpy(np.asarray(train_target_data, dtype=np.float32))
    validation_patch_tensor = torch.from_numpy(np.asarray(validation_data, dtype=np.float32))
    validation_target_tensor = torch.from_numpy(
        np.asarray(validation_target_data, dtype=np.float32)
    )
    best_state: dict[str, Any] | None = None
    best_metric: tuple[float, ...] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    epochs_run = 0
    early_stopped = False
    for epoch in range(config.max_epochs):
        epochs_run = epoch + 1
        _train_one_epoch(
            torch,
            network,
            optimizer,
            config,
            train_patch_tensor,
            train_target_tensor,
        )
        network.eval()
        if validation_metric_hook is not None:
            candidate = quantize_masked_cnn_channel(
                network,
                channel=channel,
                config=config,
                validation_patches=validation_data,
            )
            metric = _normalize_metric(validation_metric_hook(candidate))
        else:
            metric = (
                _evaluate_validation_loss(
                    torch,
                    network,
                    config,
                    validation_patch_tensor,
                    validation_target_tensor,
                ),
            )
        if best_metric is None or metric < best_metric:
            best_metric = metric
            best_epoch = epoch
            best_state = {
                key: value.detach().clone() for key, value in network.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.early_stopping_patience:
                early_stopped = True
                break
    if best_state is not None:
        network.load_state_dict(best_state)
    model = quantize_masked_cnn_channel(
        network,
        channel=channel,
        config=config,
        validation_patches=validation_data,
    )
    metadata = _channel_fit_metadata(
        model,
        config=config,
        channel=channel,
        sample_count=int(train_target_data.shape[0]),
        validation_sample_count=int(validation_target_data.shape[0]),
        best_epoch=best_epoch,
        epochs_run=epochs_run,
        best_metric=best_metric,
        early_stopped=early_stopped,
    )
    return MaskedCNNChannelFit(model=model, metadata=metadata)


def serialize_masked_cnn_channel_artifact(model: MaskedCNNChannelModel) -> dict[str, object]:
    """Serialize one quantized channel model into a torch-safe plain mapping.

    The returned mapping contains only strings, integers, nested mappings/lists
    and torch tensors so ``torch.save``/``torch.load(..., weights_only=True)``
    roundtrips through T-0012 without arbitrary Python object pickles.
    """
    if not isinstance(model, MaskedCNNChannelModel):
        raise TypeError(f"model must be a MaskedCNNChannelModel; got {type(model).__name__}.")
    torch = _import_torch()
    encoded_layers: list[dict[str, object]] = []
    for layer in model.layers:
        weights_tensor = torch.from_numpy(np.array(layer.weights_q, copy=True))
        bias_tensor = torch.from_numpy(np.array(layer.bias_q, copy=True))
        encoded_layers.append(
            {
                "kind": layer.kind,
                "in_channels": layer.in_channels,
                "out_channels": layer.out_channels,
                "kernel_size": layer.kernel_size,
                "weights": weights_tensor,
                "bias": bias_tensor,
                "input_scale": _scale_metadata(layer.input_scale),
                "weight_scale": _scale_metadata(layer.weight_scale),
                "output_scale": _scale_metadata(layer.output_scale),
            }
        )
    return {
        "format": MASKED_CNN_ARTIFACT_FORMAT,
        "format_version": MASKED_CNN_FORMAT_VERSION,
        "quantization_format": QUANTIZATION_FORMAT,
        "channel": model.channel,
        "loss": model.loss,
        "feature_contract_version": model.feature_contract_version,
        "layers": encoded_layers,
    }


def deserialize_masked_cnn_channel_artifact(
    channel: str,
    artifact: object,
) -> MaskedCNNChannelModel:
    """Parse and validate a torch-loaded quantized masked CNN channel artifact."""
    return channel_model_from_artifact(channel, artifact)


def save_masked_cnn_bundle(
    models_root: Path,
    channel_models: Mapping[str, MaskedCNNChannelModel],
    *,
    version: str = DEFAULT_VERSION,
    provenance: MaskedCNNBundleProvenance | None = None,
) -> ModelBundleMetadataSchema:
    """Write G/R/B ``.pt`` artifacts and validated ``metadata.json`` via T-0012.

    Args:
        models_root: Root directory under which ``masked_cnn/<version>/`` is
            created.
        channel_models: Mapping containing exactly ``G``, ``R`` and ``B``
            quantized masked CNN channel models.
        version: Safe bundle version path component, default ``v1``.
        provenance: Optional dataset, split, tuning and architecture metadata.

    Returns:
        The validated bundle metadata written next to the channel artifacts.

    Raises:
        ImportError: If PyTorch / the optional ``models`` group is missing.
        ValueError: If the model mapping is incomplete or metadata is invalid.
    """
    _validate_channel_models(channel_models)
    _import_torch()
    details = provenance if provenance is not None else MaskedCNNBundleProvenance()
    bundle_dir = bundle_directory(models_root, MASKED_CNN_ID, version)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for channel in CHANNEL_ORDER:
        artifact = serialize_masked_cnn_channel_artifact(channel_models[channel])
        save_channel_artifact(bundle_dir, channel, MASKED_CNN_ID, artifact)
    channel_entries: dict[str, dict[str, str]] = {}
    for channel in CHANNEL_ORDER:
        artifact_path = channel_path(bundle_dir, channel, MASKED_CNN_ID)
        channel_entries[channel] = {
            "filename": channel_filename(channel, MASKED_CNN_ID),
            "sha256": sha256_file(artifact_path),
        }
    bundle_hash = compute_bundle_hash(
        method=MASKED_CNN_ID,
        version=version,
        schema_version=SCHEMA_VERSION,
        channels=channel_entries,
    )
    metadata_mapping: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "predictor": MASKED_CNN_ID,
        "version": version,
        "channels": channel_entries,
        "bundle_hash": bundle_hash,
        "libraries": _installed_library_versions(),
        "dataset_files": list(details.dataset_files),
        "seed": details.seed,
        "split": dict(details.split),
        "tuning": dict(details.tuning),
        "quantization": _bundle_quantization_metadata(channel_models),
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "architecture": _bundle_architecture(channel_models, details),
    }
    metadata = validate_metadata(metadata_mapping)
    write_bundle_metadata(bundle_dir, metadata)
    return metadata


def _build_network(
    torch: Any,
    config: MaskedCNNConfig,
    input_channels: int,
    channel_index: int,
) -> Any:
    nn = torch.nn
    functional = torch.nn.functional
    output_channels = 1 if config.loss == LOSS_L1 else 2
    mask_array = np.ones((1, 1, KERNEL_SIZE, KERNEL_SIZE), dtype=np.float32)
    mask_array[0, 0] = CAUSAL_KERNEL_MASK.astype(np.float32)

    class _MaskedCNNNetwork(nn.Module):  # type: ignore[name-defined, misc]
        def __init__(self) -> None:
            super().__init__()
            self.channel_index = channel_index
            convolutions: list[Any] = []
            in_channels = input_channels
            for layer_index in range(config.layers):
                if layer_index == 0:
                    out_channels = config.hidden_channels
                    kernel = KERNEL_SIZE
                elif layer_index == config.layers - 1:
                    out_channels = output_channels
                    kernel = POINTWISE_KERNEL_SIZE
                else:
                    out_channels = config.hidden_channels
                    kernel = POINTWISE_KERNEL_SIZE
                convolutions.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel))
                in_channels = out_channels
            self.layers = nn.ModuleList(convolutions)
            self.register_buffer("causal_mask", torch.from_numpy(mask_array))
            with torch.no_grad():
                first_weight = self.layers[0].weight
                first_weight[:, self.channel_index, :, :] *= self.causal_mask[0, 0]

        def masked_first_weight(self) -> Any:
            weight = self.layers[0].weight
            mask = torch.ones_like(weight)
            mask[:, self.channel_index, :, :] = self.causal_mask[0, 0]
            return weight * mask

        def forward(self, inputs: Any) -> Any:
            values = inputs
            for index, convolution in enumerate(self.layers):
                if index == 0:
                    values = functional.conv2d(
                        values,
                        self.masked_first_weight(),
                        convolution.bias,
                    )
                else:
                    values = convolution(values)
                if index < len(self.layers) - 1:
                    values = functional.leaky_relu(values, negative_slope=0.1)
            return values.reshape(values.shape[0], -1)

    return _MaskedCNNNetwork()


def _extract_float_layers(
    network: Any,
    torch: Any,
    channel_index: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    with torch.no_grad():
        for index, convolution in enumerate(network.layers):
            weights_tensor = network.masked_first_weight() if index == 0 else convolution.weight
            weights = np.asarray(weights_tensor.detach().cpu().numpy(), dtype=np.float64)
            bias = np.asarray(convolution.bias.detach().cpu().numpy(), dtype=np.float64)
            if index == 0:
                weights = np.array(weights, copy=True)
                weights[:, channel_index, ~CAUSAL_KERNEL_MASK] = 0.0
            layers.append(
                (
                    np.asarray(weights, dtype=np.float64),
                    np.asarray(bias, dtype=np.float64),
                )
            )
    return layers


def _calibrate_activation_scales(
    torch: Any,
    network: Any,
    validation_patches: np.ndarray,
    config: MaskedCNNConfig,
) -> tuple[RationalScale, ...]:
    network.eval()
    input_max = int(np.max(np.abs(validation_patches))) if validation_patches.size else 0
    scales: list[RationalScale] = [rational_scale_from_max(float(input_max))]
    output_maxima = [0.0] * config.layers
    validation_tensor = torch.from_numpy(np.asarray(validation_patches, dtype=np.float32))
    functional = torch.nn.functional
    with torch.no_grad():
        for start in range(0, int(validation_patches.shape[0]), _VALIDATION_CALIBRATION_BATCH):
            stop = min(start + _VALIDATION_CALIBRATION_BATCH, int(validation_patches.shape[0]))
            values = validation_tensor[start:stop]
            for index, convolution in enumerate(network.layers):
                if index == 0:
                    values = functional.conv2d(
                        values,
                        network.masked_first_weight(),
                        convolution.bias,
                    )
                else:
                    values = convolution(values)
                if index < config.layers - 1:
                    values = functional.leaky_relu(values, negative_slope=0.1)
                current_max = float(values.abs().max().item()) if values.numel() else 0.0
                output_maxima[index] = max(output_maxima[index], current_max)
    scales.extend(rational_scale_from_max(value) for value in output_maxima)
    return tuple(scales)


def _train_one_epoch(
    torch: Any,
    network: Any,
    optimizer: Any,
    config: MaskedCNNConfig,
    train_patches: Any,
    train_targets: Any,
) -> None:
    network.train()
    sample_count = int(train_patches.shape[0])
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed + 1)
    permutation = torch.randperm(sample_count, generator=generator)
    for start in range(0, sample_count, config.batch_size):
        indices = permutation[start : start + config.batch_size]
        inputs = train_patches.index_select(0, indices)
        targets = train_targets.index_select(0, indices)
        optimizer.zero_grad()
        outputs = network(inputs)
        loss = _loss_value(torch, config, outputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), config.gradient_clip_norm)
        optimizer.step()


def _loss_value(
    torch: Any,
    config: MaskedCNNConfig,
    outputs: Any,
    targets: Any,
) -> Any:
    mean = outputs[:, 0]
    if config.loss == LOSS_L1:
        return torch.nn.functional.l1_loss(mean, targets)
    log_scale = torch.clamp(outputs[:, 1], min=-10.0, max=10.0)
    absolute_residual = torch.abs(targets - mean)
    nll = absolute_residual * torch.exp(-log_scale) + log_scale + math.log(2.0)
    return torch.mean(nll)


def _evaluate_validation_loss(
    torch: Any,
    network: Any,
    config: MaskedCNNConfig,
    validation_patches: Any,
    validation_targets: Any,
) -> float:
    network.eval()
    sample_count = int(validation_patches.shape[0])
    total_loss = 0.0
    with torch.no_grad():
        for start in range(0, sample_count, _TRAINING_BATCH_CHUNK):
            stop = min(start + _TRAINING_BATCH_CHUNK, sample_count)
            outputs = network(validation_patches[start:stop])
            loss = _loss_value(
                torch,
                config,
                outputs,
                validation_targets[start:stop],
            )
            total_loss += float(loss.item()) * (stop - start)
    return total_loss / sample_count


def _channel_fit_metadata(  # noqa: PLR0913 - fit provenance fields mirror metadata
    model: MaskedCNNChannelModel,
    *,
    config: MaskedCNNConfig,
    channel: str,
    sample_count: int,
    validation_sample_count: int,
    best_epoch: int,
    epochs_run: int,
    best_metric: tuple[float, ...] | None,
    early_stopped: bool,
) -> dict[str, object]:
    quantization = dict(masked_cnn_quantization_metadata())
    quantization["activation_scales"] = [
        _scale_metadata(layer.input_scale) for layer in model.layers
    ] + [_scale_metadata(model.layers[-1].output_scale)]
    quantization["weight_scales"] = [_scale_metadata(layer.weight_scale) for layer in model.layers]
    return {
        "channel": channel,
        "predictor": MASKED_CNN_ID,
        "selected_hyperparameters": config.as_metadata(),
        "fixed_settings": masked_cnn_fixed_settings(),
        "quantization": quantization,
        "feature_contract_version": FEATURE_CONTRACT_VERSION,
        "architecture": _channel_architecture(model),
        "sample_count": sample_count,
        "validation_sample_count": validation_sample_count,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "best_validation_metric": list(best_metric) if best_metric is not None else [],
        "early_stopped": early_stopped,
        "parameter_count": _parameter_count(model),
    }


def _channel_architecture(model: MaskedCNNChannelModel) -> dict[str, object]:
    return {
        "type": MASKED_CNN_ID,
        "format": MASKED_CNN_ARTIFACT_FORMAT,
        "format_version": model.format_version,
        "loss": model.loss,
        "output_channels": model.layers[-1].out_channels,
        "layers": len(model.layers),
        "hidden_channels": model.layers[0].out_channels,
        "input_channels": model.layers[0].in_channels,
        "kernel_size": KERNEL_SIZE,
        "leaky_relu_slope": {
            "numerator": LEAKY_RELU_SLOPE_NUMERATOR,
            "denominator": LEAKY_RELU_SLOPE_DENOMINATOR,
        },
        "activation_scales": [_scale_metadata(layer.input_scale) for layer in model.layers]
        + [_scale_metadata(model.layers[-1].output_scale)],
        "weight_scales": [_scale_metadata(layer.weight_scale) for layer in model.layers],
        "parameter_count": _parameter_count(model),
    }


def _bundle_quantization_metadata(
    channel_models: Mapping[str, MaskedCNNChannelModel],
) -> dict[str, object]:
    metadata = dict(masked_cnn_quantization_metadata())
    metadata["per_channel_scales"] = {
        channel: {
            "activation_scales": [
                _scale_metadata(layer.input_scale) for layer in channel_models[channel].layers
            ]
            + [_scale_metadata(channel_models[channel].layers[-1].output_scale)],
            "weight_scales": [
                _scale_metadata(layer.weight_scale) for layer in channel_models[channel].layers
            ],
        }
        for channel in CHANNEL_ORDER
    }
    return metadata


def _bundle_architecture(
    channel_models: Mapping[str, MaskedCNNChannelModel],
    details: MaskedCNNBundleProvenance,
) -> dict[str, object]:
    architecture = dict(details.architecture)
    architecture.setdefault("type", MASKED_CNN_ID)
    architecture.setdefault("feature_contract_version", FEATURE_CONTRACT_VERSION)
    architecture.setdefault("layers", len(channel_models["G"].layers))
    architecture.setdefault("hidden_channels", channel_models["G"].layers[0].out_channels)
    architecture.setdefault("loss", channel_models["G"].loss)
    architecture.setdefault("hyperparameters", dict(details.hyperparameters))
    architecture.setdefault(
        "channels",
        {channel: _channel_architecture(channel_models[channel]) for channel in CHANNEL_ORDER},
    )
    return architecture


def _scale_metadata(scale: RationalScale) -> dict[str, int]:
    return {"numerator": scale.numerator, "denominator": scale.denominator}


def _multiply_scales(left: RationalScale, right: RationalScale) -> RationalScale:
    numerator = left.numerator * right.numerator
    denominator = left.denominator * right.denominator
    divisor = math.gcd(numerator, denominator)
    return RationalScale(numerator=numerator // divisor, denominator=denominator // divisor)


def _parameter_count(model: MaskedCNNChannelModel) -> int:
    return sum(int(layer.weights_q.size) + int(layer.bias_q.size) for layer in model.layers)


def _validate_channel_models(channel_models: Mapping[str, MaskedCNNChannelModel]) -> None:
    if not isinstance(channel_models, Mapping):
        raise TypeError("channel_models must be a mapping of G/R/B channel models.")
    if set(channel_models) != set(CHANNEL_ORDER):
        raise ValueError("channel_models must contain exactly channels G, R and B.")
    for channel in CHANNEL_ORDER:
        model = channel_models[channel]
        if not isinstance(model, MaskedCNNChannelModel):
            raise TypeError(
                f"Channel {channel!r} model must be a MaskedCNNChannelModel; "
                f"got {type(model).__name__}."
            )
        if model.channel != channel:
            raise ValueError(
                f"Channel {channel!r} mapping contains a model for channel {model.channel!r}."
            )


def _installed_library_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in _REQUIRED_LIBRARIES:
        try:
            versions[name] = installed_version(name)
        except PackageNotFoundError as exc:
            if name == "torch":
                raise ImportError(MISSING_TORCH_MESSAGE) from exc
            raise
    return versions


def require_torch() -> None:
    """Raise a models-group hint ``ImportError`` when PyTorch is unavailable."""
    _import_torch()


def _validate_patch_matrix(
    patches: np.ndarray,
    *,
    input_channels: int,
    label: str,
) -> np.ndarray:
    if not isinstance(patches, np.ndarray):
        raise TypeError(f"{label} must be a numpy.ndarray; got {type(patches).__name__}.")
    if patches.ndim != _PATCH_DIMENSIONS:
        raise ValueError(f"{label} must be 4-D; got {patches.ndim} dimensions.")
    if not np.issubdtype(patches.dtype, np.integer):
        raise TypeError(f"{label} must have an integer dtype; got {patches.dtype}.")
    if patches.shape[0] == 0:
        raise ValueError(f"Masked CNN training requires at least one {label} sample.")
    if tuple(patches.shape[1:]) != (input_channels, KERNEL_SIZE, KERNEL_SIZE):
        raise ValueError(
            f"{label} trailing shape must be {(input_channels, KERNEL_SIZE, KERNEL_SIZE)}; "
            f"got {tuple(patches.shape[1:])}."
        )
    return np.asarray(patches, dtype=np.int64)


def _validate_target_vector(targets: np.ndarray, sample_count: int) -> np.ndarray:
    if not isinstance(targets, np.ndarray):
        raise TypeError(f"targets must be a numpy.ndarray; got {type(targets).__name__}.")
    if targets.ndim != _TARGET_DIMENSIONS:
        raise ValueError(f"targets must be 1-D; got {targets.ndim} dimensions.")
    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError(f"targets must have an integer dtype; got {targets.dtype}.")
    if targets.shape[0] != sample_count:
        raise ValueError(
            f"Target count {targets.shape[0]} does not match patch sample count {sample_count}."
        )
    return np.asarray(targets, dtype=np.int64)


def _real_array(values: np.ndarray, label: str) -> np.ndarray:
    if not isinstance(values, np.ndarray):
        raise TypeError(f"{label} must be a numpy.ndarray; got {type(values).__name__}.")
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
        values.dtype, np.complexfloating
    ):
        raise TypeError(f"{label} must have a real numeric dtype; got {values.dtype}.")
    return np.asarray(values, dtype=np.float64)


def _real_ratio(value: object) -> tuple[int, int]:
    if isinstance(value, bool):
        raise TypeError("Cannot quantize a boolean value.")
    if isinstance(value, (int, np.integer)):
        return int(value), 1
    real = float(value)  # type: ignore[arg-type]
    if not math.isfinite(real):
        raise ValueError(f"Cannot quantize non-finite value {value!r}.")
    return real.as_integer_ratio()


def _max_abs(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.max(np.abs(values)))


def _normalize_metric(value: ValidationMetricValue) -> tuple[float, ...]:
    raw: tuple[float, ...]
    if isinstance(value, bool):
        raise TypeError("Validation metric hook must return real numbers, not bool.")
    if isinstance(value, (int, float)):
        raw = (float(value),)
    elif isinstance(value, (tuple, list)) and len(value) > 0:
        raw_list: list[float] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise TypeError("Validation metric hook values must be real numbers.")
            raw_list.append(float(item))
        raw = tuple(raw_list)
    else:
        raise TypeError(
            "Validation metric hook must return a float or a non-empty sequence of floats."
        )
    if not all(math.isfinite(item) for item in raw):
        raise ValueError(f"Validation metric hook returned non-finite value {raw!r}.")
    return raw


def _import_torch() -> Any:
    try:
        return import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name == "torch" or (exc.name is not None and exc.name.startswith("torch.")):
            raise ImportError(MISSING_TORCH_MESSAGE) from exc
        raise
    except ImportError as exc:
        raise ImportError(MISSING_TORCH_MESSAGE) from exc


def _configure_torch(torch: Any, seed: int) -> None:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(mode=True)


def _require_config(config: MaskedCNNConfig) -> None:
    if not isinstance(config, MaskedCNNConfig):
        raise TypeError(f"config must be a MaskedCNNConfig; got {type(config).__name__}.")


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Masked CNN {name} must be a positive integer; got {value!r}.")
    return value


def _clamp_symmetric_int16(value: int) -> int:
    if value < INT16_SYMMETRIC_MIN:
        return INT16_SYMMETRIC_MIN
    if value > INT16_SYMMETRIC_MAX:
        return INT16_SYMMETRIC_MAX
    return value


def _clamp_int32(value: int) -> int:
    if value < INT32_MIN:
        return INT32_MIN
    if value > INT32_MAX:
        return INT32_MAX
    return value


__all__ = [
    "MASKED_CNN_BATCH_SIZE",
    "MASKED_CNN_EARLY_STOPPING_PATIENCE",
    "MASKED_CNN_GRADIENT_CLIP_NORM",
    "MASKED_CNN_HIDDEN_CHANNELS",
    "MASKED_CNN_LAYERS",
    "MASKED_CNN_LEARNING_RATES",
    "MASKED_CNN_LOSSES",
    "MASKED_CNN_LOSS_L1",
    "MASKED_CNN_LOSS_LAPLACE_NLL",
    "MASKED_CNN_MAX_EPOCHS",
    "MASKED_CNN_OPTIMIZER",
    "MASKED_CNN_SEED",
    "MASKED_CNN_TRAIN_EXAMPLES_PER_CHANNEL",
    "MASKED_CNN_VALIDATION_EXAMPLES_PER_CHANNEL",
    "MASKED_CNN_WEIGHT_DECAY",
    "MISSING_TORCH_MESSAGE",
    "QUANTIZATION_METADATA_FORMAT",
    "SCALE_SIGNIFICAND_BITS",
    "TRAINING_SEED",
    "MaskedCNNBundleProvenance",
    "MaskedCNNChannelFit",
    "MaskedCNNConfig",
    "ValidationMetricHook",
    "ValidationMetricValue",
    "build_masked_cnn_network",
    "deserialize_masked_cnn_channel_artifact",
    "enumerate_masked_cnn_configs",
    "extract_masked_cnn_channel_data",
    "extract_masked_cnn_patches",
    "fit_masked_cnn_channel",
    "masked_cnn_fixed_settings",
    "masked_cnn_quantization_metadata",
    "predict_masked_cnn_patches",
    "quantize_masked_cnn_channel",
    "quantize_symmetric_int16",
    "quantize_symmetric_int32",
    "rational_scale_from_max",
    "require_torch",
    "save_masked_cnn_bundle",
    "serialize_masked_cnn_channel_artifact",
]
