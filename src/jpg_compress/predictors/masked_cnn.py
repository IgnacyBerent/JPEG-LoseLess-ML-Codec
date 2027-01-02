"""Masked CNN predictor with deterministic int16 integer inference.

Implements the masked 5x5 causal current-channel and progressive G -> R -> B
channel contract of C-ADR-0002 and P-ADR-0006, the masked CNN architecture,
L1/Laplace NLL heads and per-channel bundle layout of P-ADR-0001, P-ADR-0004
and P-ADR-0005, deterministic signed int16/rational-scale integer inference of
C-ADR-0004, and torch-serialized quantized state of C-ADR-0006 and the
training-only boundary of C-ADR-0005. Deployed inference performs no
floating-point arithmetic, ML-framework calls, file I/O or model loading;
training helpers live outside this package and inject validated quantized
models. Previous channels are fully decoded and unmasked, while current-channel
future/current pixels and later channels are never read.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import gcd
from typing import Final

import numpy as np

from jpg_compress.predictors.features import FEATURE_CONTRACT_VERSION
from jpg_compress.predictors.loco_i import (
    predict_channel as predict_med_channel,
    predict_pixel as predict_med_pixel,
)
from jpg_compress.predictors.registry import MASKED_CNN_ID
from jpg_compress.utils.fixedpoint import (
    INT32_MAX,
    INT32_MIN,
    finalize_prediction,
    round_div,
)
from jpg_compress.utils.pixels import (
    CHANNEL_ORDER,
    DEFAULT_BIT_DEPTH,
    Cursor,
    extract_causal_neighborhood,
    extract_causal_plane,
)

PREDICTOR_ID: Final = MASKED_CNN_ID

QUANTIZATION_FORMAT: Final = "int16"
MASKED_CNN_ARTIFACT_FORMAT: Final = "masked_cnn_int16"
MASKED_CNN_FORMAT_VERSION: Final = 1

INT16_SYMMETRIC_MAX: Final = 32767
INT16_SYMMETRIC_MIN: Final = -32767
ACCUMULATOR_BITS: Final = 32

KERNEL_SIZE: Final = 5
_MIN_LAYER_COUNT: Final = 2
POINTWISE_KERNEL_SIZE: Final = 1
KERNEL_RADIUS: Final = 2

LEAKY_RELU_SLOPE_NUMERATOR: Final = 1
LEAKY_RELU_SLOPE_DENOMINATOR: Final = 10

LOSS_L1: Final = "l1"
LOSS_LAPLACE_NLL: Final = "laplace_nll"
MASKED_CNN_LOSSES: Final[tuple[str, ...]] = (LOSS_L1, LOSS_LAPLACE_NLL)

LAYER_KIND_MASKED_CONV: Final = "masked_conv5x5"
LAYER_KIND_POINTWISE: Final = "pointwise1x1"

_CHANNEL_INDEX: Final[Mapping[str, int]] = {"G": 0, "R": 1, "B": 2}
_ARTIFACT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "format",
        "format_version",
        "quantization_format",
        "channel",
        "loss",
        "feature_contract_version",
        "layers",
    }
)
_LAYER_KEYS: Final[frozenset[str]] = frozenset(
    {
        "kind",
        "in_channels",
        "out_channels",
        "kernel_size",
        "weights",
        "bias",
        "input_scale",
        "weight_scale",
        "output_scale",
    }
)
_SCALE_KEYS: Final[frozenset[str]] = frozenset({"numerator", "denominator"})
_INT64_LIMIT: Final = (1 << 63) - 1


def _causal_kernel_mask() -> np.ndarray:
    mask = np.zeros((KERNEL_SIZE, KERNEL_SIZE), dtype=np.bool_)
    for kernel_row in range(KERNEL_SIZE):
        for kernel_col in range(KERNEL_SIZE):
            row_offset = kernel_row - KERNEL_RADIUS
            col_offset = kernel_col - KERNEL_RADIUS
            # Strictly causal: earlier row anywhere, or same row strictly left.
            if row_offset < 0 or (row_offset == 0 and col_offset < 0):
                mask[kernel_row, kernel_col] = True
    mask.setflags(write=False)
    return mask


CAUSAL_KERNEL_MASK: Final[np.ndarray] = _causal_kernel_mask()
CAUSAL_KERNEL_OFFSETS: Final[tuple[tuple[int, int], ...]] = tuple(
    (kernel_row - KERNEL_RADIUS, kernel_col - KERNEL_RADIUS)
    for kernel_row in range(KERNEL_SIZE)
    for kernel_col in range(KERNEL_SIZE)
    if bool(CAUSAL_KERNEL_MASK[kernel_row, kernel_col])
)


def _input_terms(
    channel: int,
) -> tuple[tuple[int, int, int, tuple[int, int] | tuple[int, int, int]], ...]:
    terms: list[tuple[int, int, int, tuple[int, int] | tuple[int, int, int]]] = []
    for plane in range(channel + 1):
        for kernel_row in range(KERNEL_SIZE):
            for kernel_col in range(KERNEL_SIZE):
                if plane == channel and not bool(CAUSAL_KERNEL_MASK[kernel_row, kernel_col]):
                    continue
                row_offset = kernel_row - KERNEL_RADIUS
                col_offset = kernel_col - KERNEL_RADIUS
                if plane == channel:
                    offset: tuple[int, int] | tuple[int, int, int] = (row_offset, col_offset)
                else:
                    offset = (plane - channel, row_offset, col_offset)
                terms.append((plane, kernel_row, kernel_col, offset))
    return tuple(terms)


_INPUT_TERMS_BY_CHANNEL: Final = tuple(_input_terms(channel) for channel in range(3))


@dataclass(frozen=True, slots=True)
class RationalScale:
    """Exact positive rational quantization scale ``numerator / denominator``.

    Scales are shared by encoder and decoder and never converted to floating
    point during deployed inference (C-ADR-0004).
    """

    numerator: int
    denominator: int

    def __post_init__(self) -> None:
        _require_positive_int(self.numerator, "scale numerator")
        _require_positive_int(self.denominator, "scale denominator")


@dataclass(frozen=True, slots=True)
class MaskedCNNLayer:
    """One quantized convolution layer of a per-channel masked CNN model.

    ``weights_q`` stores symmetric int16 weights in ``(out, in, kernel,
    kernel)`` order and ``bias_q`` stores signed int32 biases in units of the
    pre-activation scale ``input_scale * weight_scale``. Dot products are
    summed exactly as integer values and the sum plus bias is saturated to
    signed int32 before requantization (C-ADR-0004). Hidden activations apply
    LeakyReLU with exact rational slope ``1/10`` and are requantized to the
    next int16 per-tensor activation scale with round-half-away-from-zero.
    """

    kind: str
    in_channels: int
    out_channels: int
    kernel_size: int
    weights_q: np.ndarray
    bias_q: np.ndarray
    input_scale: RationalScale
    weight_scale: RationalScale
    output_scale: RationalScale
    preactivation_scale: RationalScale = field(init=False, repr=False)
    positive_ratio_num: int = field(init=False, repr=False)
    positive_ratio_den: int = field(init=False, repr=False)
    negative_ratio_num: int = field(init=False, repr=False)
    negative_ratio_den: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind not in (LAYER_KIND_MASKED_CONV, LAYER_KIND_POINTWISE):
            raise ValueError(f"Unsupported masked CNN layer kind {self.kind!r}.")
        expected_kernel = (
            KERNEL_SIZE if self.kind == LAYER_KIND_MASKED_CONV else POINTWISE_KERNEL_SIZE
        )
        if self.kernel_size != expected_kernel:
            raise ValueError(
                f"Layer kind {self.kind!r} requires kernel size {expected_kernel}; "
                f"got {self.kernel_size}."
            )
        _require_positive_int(self.in_channels, "layer in_channels")
        _require_positive_int(self.out_channels, "layer out_channels")
        weights = _as_int_array(
            self.weights_q,
            np.dtype(np.int16),
            "layer weights",
            shape=(
                self.out_channels,
                self.in_channels,
                self.kernel_size,
                self.kernel_size,
            ),
        )
        bias = _as_int_array(
            self.bias_q,
            np.dtype(np.int32),
            "layer bias",
            shape=(self.out_channels,),
        )
        object.__setattr__(self, "weights_q", weights)
        object.__setattr__(self, "bias_q", bias)
        preactivation = _multiply_scales(self.input_scale, self.weight_scale)
        object.__setattr__(self, "preactivation_scale", preactivation)
        positive_num, positive_den = _ratio_between_scales(preactivation, self.output_scale)
        negative_den = positive_den * LEAKY_RELU_SLOPE_DENOMINATOR
        divisor = gcd(positive_num, negative_den)
        object.__setattr__(self, "positive_ratio_num", positive_num)
        object.__setattr__(self, "positive_ratio_den", positive_den)
        object.__setattr__(self, "negative_ratio_num", positive_num // divisor)
        object.__setattr__(self, "negative_ratio_den", negative_den // divisor)


@dataclass(frozen=True, slots=True)
class MaskedCNNChannelModel:
    """One immutable deployable quantized per-channel masked CNN artifact.

    The model holds an ordered tuple of int16 weighted/biased layers and exact
    rational per-tensor activation and weight scales calibrated on the
    validation split (P-ADR-0004, P-ADR-0005, C-ADR-0006). First-layer weights
    for the current channel have zero values at current/future kernel offsets;
    previous-channel inputs are unmasked.
    """

    channel: str
    layers: tuple[MaskedCNNLayer, ...]
    loss: str = LOSS_L1
    feature_contract_version: str = FEATURE_CONTRACT_VERSION
    format_version: int = MASKED_CNN_FORMAT_VERSION

    def __post_init__(self) -> None:
        if self.channel not in CHANNEL_ORDER:
            raise ValueError(
                f"Masked CNN model channel must be one of {CHANNEL_ORDER}; got {self.channel!r}."
            )
        if self.loss not in MASKED_CNN_LOSSES:
            raise ValueError(
                f"Unsupported masked CNN loss {self.loss!r}; expected one of {MASKED_CNN_LOSSES}."
            )
        if self.feature_contract_version != FEATURE_CONTRACT_VERSION:
            raise ValueError(
                "Masked CNN model feature contract version must be "
                f"{FEATURE_CONTRACT_VERSION!r}; got {self.feature_contract_version!r}."
            )
        if self.format_version != MASKED_CNN_FORMAT_VERSION:
            raise ValueError(
                "Masked CNN model format version must be "
                f"{MASKED_CNN_FORMAT_VERSION}; got {self.format_version!r}."
            )
        if not isinstance(self.layers, tuple) or len(self.layers) < _MIN_LAYER_COUNT:
            raise ValueError("Masked CNN model requires at least two layers.")
        for layer in self.layers:
            if not isinstance(layer, MaskedCNNLayer):
                raise TypeError(
                    "Masked CNN model layers must be MaskedCNNLayer instances; "
                    f"got {type(layer).__name__}."
                )
        _validate_model_architecture(self)


class MaskedCNNPredictor:
    """Concrete masked CNN predictor implementing the protocol.

    Satisfies the injected ``Predictor`` protocol under stable wire ID
    ``masked_cnn`` and holds one validated quantized model per G/R/B channel
    bundle. Methods trust canonical buffers, cursors and bit depths validated at
    real boundaries and perform no I/O, model loading or floating-point work.
    """

    predictor_id: Final = PREDICTOR_ID

    def __init__(
        self,
        models: tuple[MaskedCNNChannelModel, MaskedCNNChannelModel, MaskedCNNChannelModel],
    ) -> None:
        """Bind the validated per-channel models in G -> R -> B order."""
        self._models = models

    def predict(
        self,
        buffer: np.ndarray,
        cursor: Cursor,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> int:
        """Predict one subpixel at ``cursor`` using only causal inputs.

        Returns:
            The clamped integer prediction in ``[0, (1 << bit_depth) - 1]``.
        """
        channel, _row, _col = cursor
        model = self._models[channel]
        return _predict_scalar(model, buffer, cursor, bit_depth=bit_depth)

    def predict_channel(
        self,
        buffer: np.ndarray,
        channel: int,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> np.ndarray:
        """Predict one channel plane in batch (matches :meth:`predict` per position)."""
        model = self._models[channel]
        return _predict_plane(model, buffer, channel, bit_depth=bit_depth)


def channel_model_from_artifact(channel: str, artifact: object) -> MaskedCNNChannelModel:
    """Build a validated channel model from a torch-loaded quantized artifact.

    Accepts an existing :class:`MaskedCNNChannelModel` or the plain mapping of
    tensors, integers and scale rationals produced by the training exporter.
    Raw floating-point checkpoints and malformed state are rejected.

    Raises:
        ValueError: If the artifact layout, identity or masked weights are invalid.
        TypeError: If tensors/scales have unsupported types or dtypes.
    """
    if channel not in CHANNEL_ORDER:
        raise ValueError(f"Unsupported channel {channel!r}; expected one of {CHANNEL_ORDER}.")
    if isinstance(artifact, MaskedCNNChannelModel):
        if artifact.channel != channel:
            raise ValueError(
                f"Masked CNN bundle channel {channel!r} contains a model for {artifact.channel!r}."
            )
        return artifact
    if not isinstance(artifact, Mapping):
        raise TypeError(
            f"Masked CNN channel artifact for {channel!r} must be a mapping or "
            f"MaskedCNNChannelModel; got {type(artifact).__name__}."
        )
    keys = frozenset(artifact)
    if keys != _ARTIFACT_KEYS:
        raise ValueError(
            f"Masked CNN channel {channel!r} artifact keys mismatch: expected "
            f"{sorted(_ARTIFACT_KEYS)}, got {sorted(keys)}. Raw training checkpoints are not "
            "deployment artifacts."
        )
    if artifact["format"] != MASKED_CNN_ARTIFACT_FORMAT:
        raise ValueError(
            f"Masked CNN channel {channel!r} artifact format must be "
            f"{MASKED_CNN_ARTIFACT_FORMAT!r}; got {artifact['format']!r}."
        )
    format_version = artifact["format_version"]
    if (
        isinstance(format_version, bool)
        or not isinstance(format_version, int)
        or format_version != MASKED_CNN_FORMAT_VERSION
    ):
        raise ValueError(
            f"Masked CNN channel {channel!r} artifact format_version must be "
            f"{MASKED_CNN_FORMAT_VERSION}; got {format_version!r}."
        )
    if artifact["quantization_format"] != QUANTIZATION_FORMAT:
        raise ValueError(
            f"Masked CNN channel {channel!r} quantization_format must be "
            f"{QUANTIZATION_FORMAT!r}; got {artifact['quantization_format']!r}."
        )
    if artifact["channel"] != channel:
        raise ValueError(
            f"Masked CNN channel {channel!r} artifact declares channel {artifact['channel']!r}."
        )
    loss = artifact["loss"]
    if not isinstance(loss, str):
        raise TypeError(f"Masked CNN loss must be a string; got {type(loss).__name__}.")
    feature_version = artifact["feature_contract_version"]
    if not isinstance(feature_version, str):
        raise TypeError(
            "Masked CNN feature_contract_version must be a string; "
            f"got {type(feature_version).__name__}."
        )
    raw_layers = artifact["layers"]
    if not isinstance(raw_layers, Sequence) or isinstance(raw_layers, (str, bytes)):
        raise TypeError("Masked CNN artifact layers must be a sequence of layer mappings.")
    layers = tuple(_layer_from_artifact(entry, channel) for entry in raw_layers)
    return MaskedCNNChannelModel(
        channel=channel,
        layers=layers,
        loss=loss,
        feature_contract_version=feature_version,
        format_version=MASKED_CNN_FORMAT_VERSION,
    )


def create_masked_cnn_predictor(*, bundle: object | None = None) -> MaskedCNNPredictor:
    """Construct the masked CNN predictor from one validated G/R/B bundle.

    Raises:
        ValueError: If ``bundle`` is missing, is not a validated ``masked_cnn``
            bundle, has an incompatible feature contract version, or its
            per-channel artifacts are invalid.
        TypeError: If bundle channels or channel artifact types are invalid.
    """
    if bundle is None:
        raise ValueError("Predictor 'masked_cnn' requires a validated G/R/B model bundle.")
    method = getattr(bundle, "method", None)
    if method != MASKED_CNN_ID:
        raise ValueError(
            f"Predictor {MASKED_CNN_ID!r} requires a model bundle with method "
            f"{MASKED_CNN_ID!r}; got {method!r}."
        )
    metadata = getattr(bundle, "metadata", None)
    if metadata is not None:
        feature_version = getattr(metadata, "feature_contract_version", None)
        if feature_version != FEATURE_CONTRACT_VERSION:
            raise ValueError(
                "Masked CNN model bundle feature contract version mismatch: expected "
                f"{FEATURE_CONTRACT_VERSION!r}, got {feature_version!r}."
            )
    channels = getattr(bundle, "channels", None)
    if not isinstance(channels, Mapping):
        raise TypeError("Masked CNN model bundle must expose a G/R/B channel mapping.")
    models: list[MaskedCNNChannelModel] = []
    for channel in CHANNEL_ORDER:
        if channel not in channels:
            raise ValueError(f"Masked CNN model bundle is missing channel {channel!r}.")
        models.append(channel_model_from_artifact(channel, channels[channel]))
    return MaskedCNNPredictor((models[0], models[1], models[2]))


def requantize_activation_scalar(
    accumulator: int,
    *,
    positive_ratio_num: int,
    positive_ratio_den: int,
    negative_ratio_num: int,
    negative_ratio_den: int,
) -> int:
    """Apply LeakyReLU ``1/10`` and requantize one int32 accumulator to int16.

    Uses exact rational round-half-away-from-zero rounding and symmetric int16
    saturation ``[-32767, 32767]`` (C-ADR-0004).
    """
    if accumulator >= 0:
        value = round_div(accumulator * positive_ratio_num, positive_ratio_den)
    else:
        value = round_div(accumulator * negative_ratio_num, negative_ratio_den)
    return _clamp_int16(value)


def quantize_activation_scalar(value: int, scale: RationalScale) -> int:
    """Quantize one integer activation value to symmetric int16 using ``scale``."""
    return _clamp_int16(round_div(int(value) * scale.denominator, scale.numerator))


def _layer_from_artifact(entry: object, channel: str) -> MaskedCNNLayer:
    if not isinstance(entry, Mapping):
        raise TypeError(
            f"Masked CNN channel {channel!r} layer entry must be a mapping; "
            f"got {type(entry).__name__}."
        )
    keys = frozenset(entry)
    if keys != _LAYER_KEYS:
        raise ValueError(
            f"Masked CNN channel {channel!r} layer keys mismatch: expected "
            f"{sorted(_LAYER_KEYS)}, got {sorted(keys)}."
        )
    kind = _require_string(entry["kind"], "layer kind")
    in_channels = _require_positive_int(entry["in_channels"], "layer in_channels")
    out_channels = _require_positive_int(entry["out_channels"], "layer out_channels")
    kernel_size = _require_positive_int(entry["kernel_size"], "layer kernel_size")
    weights = _artifact_tensor(entry["weights"], np.dtype(np.int16), "weights")
    bias = _artifact_tensor(entry["bias"], np.dtype(np.int32), "bias")
    return MaskedCNNLayer(
        kind=kind,
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        weights_q=weights,
        bias_q=bias,
        input_scale=_scale_from_artifact(entry["input_scale"], "input_scale"),
        weight_scale=_scale_from_artifact(entry["weight_scale"], "weight_scale"),
        output_scale=_scale_from_artifact(entry["output_scale"], "output_scale"),
    )


def _scale_from_artifact(value: object, label: str) -> RationalScale:
    if not isinstance(value, Mapping):
        raise TypeError(f"Masked CNN {label} must be a rational scale mapping.")
    if frozenset(value) != _SCALE_KEYS:
        raise ValueError(f"Masked CNN {label} requires exactly numerator and denominator.")
    numerator = _require_positive_int(value["numerator"], f"{label} numerator")
    denominator = _require_positive_int(value["denominator"], f"{label} denominator")
    return RationalScale(numerator=numerator, denominator=denominator)


def _artifact_tensor(value: object, dtype: np.dtype[np.generic], label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != dtype:
        raise TypeError(
            f"Masked CNN layer {label} must have dtype {dtype}; got {array.dtype}. "
            "Raw floating-point training checkpoints are not deployment artifacts."
        )
    return array


def _validate_model_architecture(model: MaskedCNNChannelModel) -> None:
    channel_index = _CHANNEL_INDEX[model.channel]
    expected_output_channels = 1 if model.loss == LOSS_L1 else 2
    first = model.layers[0]
    if first.kind != LAYER_KIND_MASKED_CONV or first.kernel_size != KERNEL_SIZE:
        raise ValueError("Masked CNN first layer must be a masked 5x5 convolution.")
    if first.in_channels != channel_index + 1:
        raise ValueError(
            f"Masked CNN channel {model.channel!r} first layer expects "
            f"{channel_index + 1} input planes; got {first.in_channels}."
        )
    previous_out = first.out_channels
    for index, layer in enumerate(model.layers[1:], start=1):
        if layer.kind != LAYER_KIND_POINTWISE or layer.kernel_size != POINTWISE_KERNEL_SIZE:
            raise ValueError(
                "Masked CNN layers after the first must be pointwise 1x1 convolutions."
            )
        if layer.in_channels != previous_out:
            raise ValueError(
                f"Masked CNN layer {index} expects {previous_out} input channels; "
                f"got {layer.in_channels}."
            )
        if index < len(model.layers) - 1 and layer.out_channels != layer.in_channels:
            raise ValueError("Masked CNN intermediate pointwise layers must preserve hidden width.")
        previous_out = layer.out_channels
        if index > 0 and model.layers[index - 1].output_scale != layer.input_scale:
            raise ValueError("Masked CNN layer activation scales must match between layers.")
    if model.layers[-1].out_channels != expected_output_channels:
        raise ValueError(
            f"Masked CNN loss {model.loss!r} requires {expected_output_channels} output "
            f"channel(s); got {model.layers[-1].out_channels}."
        )
    current_weights = first.weights_q[:, channel_index]
    forbidden = ~CAUSAL_KERNEL_MASK
    if bool(np.any(current_weights[:, forbidden] != 0)):
        raise ValueError(
            f"Masked CNN channel {model.channel!r} first-layer current-channel weights must be "
            "zero at current and future kernel offsets."
        )


def _predict_scalar(
    model: MaskedCNNChannelModel,
    buffer: np.ndarray,
    cursor: Cursor,
    *,
    bit_depth: int,
) -> int:
    channel, _row, _col = cursor
    terms = _INPUT_TERMS_BY_CHANNEL[channel]
    offsets = tuple(term[3] for term in terms)
    raw_values = extract_causal_neighborhood(buffer, cursor, offsets, bit_depth=bit_depth)
    first = model.layers[0]
    activations = [quantize_activation_scalar(value, first.input_scale) for value in raw_values]
    for layer_index, layer in enumerate(model.layers):
        next_activations: list[int] = []
        if layer_index == 0:
            input_vector = activations
            weights = [
                [
                    int(layer.weights_q[output_index, plane, row, col])
                    for plane, row, col, _offset in terms
                ]
                for output_index in range(layer.out_channels)
            ]
        else:
            input_vector = activations
            weights = [
                [
                    int(layer.weights_q[output_index, input_index, 0, 0])
                    for input_index in range(layer.in_channels)
                ]
                for output_index in range(layer.out_channels)
            ]
        accumulator_values = _accumulate_scalar(layer, weights, input_vector)
        if layer_index < len(model.layers) - 1:
            next_activations = [
                requantize_activation_scalar(
                    value,
                    positive_ratio_num=layer.positive_ratio_num,
                    positive_ratio_den=layer.positive_ratio_den,
                    negative_ratio_num=layer.negative_ratio_num,
                    negative_ratio_den=layer.negative_ratio_den,
                )
                for value in accumulator_values
            ]
        else:
            return _finalize_from_accumulator(
                accumulator_values[0],
                final_layer=layer,
                med_value=predict_med_pixel(buffer, cursor, bit_depth=bit_depth),
                bit_depth=bit_depth,
            )
        activations = next_activations
    raise AssertionError("Masked CNN scalar prediction requires at least two layers.")


def _predict_plane(
    model: MaskedCNNChannelModel,
    buffer: np.ndarray,
    channel: int,
    *,
    bit_depth: int,
) -> np.ndarray:
    height = int(buffer.shape[0])
    width = int(buffer.shape[1])
    terms = _INPUT_TERMS_BY_CHANNEL[channel]
    offsets = tuple(term[3] for term in terms)
    raw_plane = extract_causal_plane(buffer, channel, offsets, bit_depth=bit_depth)
    first = model.layers[0]
    quantized_plane = _quantize_activation_array(raw_plane, first.input_scale)
    first_weights = np.asarray(
        [
            [int(first.weights_q[output, plane, row, col]) for plane, row, col, _o in terms]
            for output in range(first.out_channels)
        ],
        dtype=np.int64,
    )
    pixel_count = height * width
    flat_patches = quantized_plane.reshape(pixel_count, len(terms))
    flattened_predictions = np.empty(pixel_count, dtype=np.int64)
    med_plane = predict_med_channel(buffer, channel, bit_depth=bit_depth).reshape(pixel_count)
    chunk_size = 4096
    for start in range(0, pixel_count, chunk_size):
        stop = min(start + chunk_size, pixel_count)
        chunk_patches = np.asarray(flat_patches[start:stop], dtype=np.int64)
        activations = _first_layer_batch(first, chunk_patches, first_weights)
        activations = _apply_activation_requantization(activations, first)
        for layer_index in range(1, len(model.layers)):
            layer = model.layers[layer_index]
            weights = np.asarray(
                layer.weights_q[:, :, 0, 0],
                dtype=np.int64,
            ).reshape(layer.out_channels, layer.in_channels)
            accumulators = _accumulate_batch(layer, activations, weights)
            if layer_index < len(model.layers) - 1:
                activations = _apply_activation_requantization(accumulators, layer)
            else:
                flattened_predictions[start:stop] = _finalize_batch(
                    accumulators[:, 0],
                    final_layer=layer,
                    med_values=med_plane[start:stop],
                    bit_depth=bit_depth,
                )
    return np.asarray(flattened_predictions.reshape(height, width), dtype=np.int64)


def _accumulate_scalar(
    layer: MaskedCNNLayer,
    weights: Sequence[Sequence[int]],
    input_vector: Sequence[int],
) -> list[int]:
    results: list[int] = []
    for output_index in range(layer.out_channels):
        total = 0
        row_weights = weights[output_index]
        for input_index, weight in enumerate(row_weights):
            total += weight * int(input_vector[input_index])
        total += int(layer.bias_q[output_index])
        results.append(_saturate_int32(total))
    return results


def _first_layer_batch(
    layer: MaskedCNNLayer,
    patches: np.ndarray,
    weight_matrix: np.ndarray,
) -> np.ndarray:
    # int16*int16 products summed over at most 75 terms fit signed int64 exactly.
    dot_products = patches @ weight_matrix.T
    return _saturate_int32_array(dot_products + np.asarray(layer.bias_q, dtype=np.int64))


def _accumulate_batch(
    layer: MaskedCNNLayer,
    activations: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    dot_products = activations @ weights.T
    return _saturate_int32_array(dot_products + np.asarray(layer.bias_q, dtype=np.int64))


def _apply_activation_requantization(
    accumulators: np.ndarray,
    layer: MaskedCNNLayer,
) -> np.ndarray:
    positive = _round_div_ratio_array(
        accumulators,
        layer.positive_ratio_num,
        layer.positive_ratio_den,
    )
    negative = _round_div_ratio_array(
        accumulators,
        layer.negative_ratio_num,
        layer.negative_ratio_den,
    )
    values = np.where(accumulators >= 0, positive, negative)
    return np.asarray(np.clip(values, INT16_SYMMETRIC_MIN, INT16_SYMMETRIC_MAX), dtype=np.int64)


def _quantize_activation_array(values: np.ndarray, scale: RationalScale) -> np.ndarray:
    quantized = _round_div_ratio_array(values, scale.denominator, scale.numerator)
    return np.asarray(np.clip(quantized, INT16_SYMMETRIC_MIN, INT16_SYMMETRIC_MAX), dtype=np.int64)


def _finalize_from_accumulator(
    accumulator: int,
    *,
    final_layer: MaskedCNNLayer,
    med_value: int,
    bit_depth: int,
) -> int:
    scale = final_layer.preactivation_scale
    total_numerator = med_value * scale.denominator + accumulator * scale.numerator
    rounded = round_div(total_numerator, scale.denominator)
    return int(finalize_prediction(rounded, bit_depth=bit_depth))


def _finalize_batch(
    accumulators: np.ndarray,
    *,
    final_layer: MaskedCNNLayer,
    med_values: np.ndarray,
    bit_depth: int,
) -> np.ndarray:
    scale = final_layer.preactivation_scale
    med = np.asarray(med_values, dtype=np.int64)
    total_numerator = (
        med * scale.denominator + np.asarray(accumulators, dtype=np.int64) * scale.numerator
    )
    rounded = _round_div_ratio_array(total_numerator, 1, scale.denominator)
    return np.asarray(finalize_prediction(rounded, bit_depth=bit_depth), dtype=np.int64)


def _round_div_ratio_array(
    values: np.ndarray,
    ratio_num: int,
    ratio_den: int,
) -> np.ndarray:
    data = np.asarray(values, dtype=np.int64)
    if data.size == 0:
        return np.asarray(data.copy(), dtype=np.int64)
    max_magnitude = int(np.max(np.abs(data)))
    fast_limit = _INT64_LIMIT - ratio_den // 2
    if ratio_num <= fast_limit // max(1, max_magnitude):
        numerator = data * np.int64(ratio_num)
        magnitude = np.abs(numerator)
        # Adding half the positive denominator before floor division rounds half away from zero.
        rounded = (magnitude + np.int64(ratio_den // 2)) // np.int64(ratio_den)
        return np.asarray(np.where(numerator < 0, -rounded, rounded), dtype=np.int64)
    flat_values = [round_div(int(value) * ratio_num, ratio_den) for value in data.reshape(-1)]
    return np.asarray(np.asarray(flat_values, dtype=np.int64).reshape(data.shape), dtype=np.int64)


def _saturate_int32(value: int) -> int:
    if value < INT32_MIN:
        return INT32_MIN
    if value > INT32_MAX:
        return INT32_MAX
    return value


def _saturate_int32_array(values: np.ndarray) -> np.ndarray:
    return np.asarray(np.clip(values, INT32_MIN, INT32_MAX), dtype=np.int64)


def _clamp_int16(value: int) -> int:
    if value < INT16_SYMMETRIC_MIN:
        return INT16_SYMMETRIC_MIN
    if value > INT16_SYMMETRIC_MAX:
        return INT16_SYMMETRIC_MAX
    return value


def _as_int_array(
    value: np.ndarray,
    dtype: np.dtype[np.generic],
    label: str,
    *,
    shape: tuple[int, ...],
) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"Masked CNN {label} must be a numpy.ndarray; got {type(value).__name__}.")
    if value.dtype != dtype:
        raise TypeError(f"Masked CNN {label} must use dtype {dtype}; got {value.dtype}.")
    if value.shape != shape:
        raise ValueError(
            f"Masked CNN {label} shape mismatch: expected {shape}, got {tuple(value.shape)}."
        )
    copied = np.array(value, copy=True)
    copied.setflags(write=False)
    return copied


def _multiply_scales(left: RationalScale, right: RationalScale) -> RationalScale:
    numerator = left.numerator * right.numerator
    denominator = left.denominator * right.denominator
    divisor = gcd(numerator, denominator)
    return RationalScale(numerator=numerator // divisor, denominator=denominator // divisor)


def _ratio_between_scales(left: RationalScale, right: RationalScale) -> tuple[int, int]:
    numerator = left.numerator * right.denominator
    denominator = left.denominator * right.numerator
    divisor = gcd(numerator, denominator)
    return numerator // divisor, denominator // divisor


def _require_positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Masked CNN {label} must be a positive integer; got {value!r}.")
    return value


def _require_string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"Masked CNN {label} must be a string; got {type(value).__name__}.")
    return value


__all__ = [
    "ACCUMULATOR_BITS",
    "CAUSAL_KERNEL_MASK",
    "CAUSAL_KERNEL_OFFSETS",
    "INT16_SYMMETRIC_MAX",
    "INT16_SYMMETRIC_MIN",
    "KERNEL_SIZE",
    "LAYER_KIND_MASKED_CONV",
    "LAYER_KIND_POINTWISE",
    "LEAKY_RELU_SLOPE_DENOMINATOR",
    "LEAKY_RELU_SLOPE_NUMERATOR",
    "LOSS_L1",
    "LOSS_LAPLACE_NLL",
    "MASKED_CNN_ARTIFACT_FORMAT",
    "MASKED_CNN_FORMAT_VERSION",
    "MASKED_CNN_LOSSES",
    "POINTWISE_KERNEL_SIZE",
    "PREDICTOR_ID",
    "QUANTIZATION_FORMAT",
    "MaskedCNNChannelModel",
    "MaskedCNNLayer",
    "MaskedCNNPredictor",
    "RationalScale",
    "channel_model_from_artifact",
    "create_masked_cnn_predictor",
    "quantize_activation_scalar",
    "requantize_activation_scalar",
]
