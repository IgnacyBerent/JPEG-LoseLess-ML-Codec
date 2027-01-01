"""Single composition root for predictors, entropy facade, codec and container.

Implements the constructor dependency-injection and composition-root-only
construction contract of C-ADR-0001, the causal G -> R -> B codec boundary of
C-ADR-0002, the versioned container and model-reference validation of
C-ADR-0003, the deterministic integer path of C-ADR-0004, the model artifact
boundary of C-ADR-0006, the selected entropy backends and facade composition of
E-ADR-0001 and E-ADR-0004, the predictor selection/per-channel artifact
boundaries of P-ADR-0001 and P-ADR-0005, and the composition-session and
prepared-codec lifecycle of C-ADR-0008.

Component resolution validates known/wired stable IDs, protocols, bit depth and
entropy compatibility once when a codec is prepared. A :class:`CompositionSession`
owned by one CLI command or benchmark run caches the configured ``Codec`` graph
by immutable :class:`SelectionKey` so it can be reused sequentially across
streams. Container/header/model-reference validation stays in the format layer,
and image validation stays at the codec boundary. Explicit CLI/API selection
model arguments are rejected for model-free predictors at the selection edge.

Lazy imports are narrow: predictor factories resolve through the lazy registry,
and context/facade/backend classes are imported in builders, but importing this
module may still load entropy/codecs package modules for interfaces and stable
wire-ID constants. Only the CLI package entrypoint and ``cli.benchmark``/pandas
are kept lazy by the CLI package.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.entropy.base import EntropyCoder
from jpg_compress.entropy.context import CONTEXT_MODEL_ID
from jpg_compress.entropy.golomb_rice import GOLOMB_RICE_BACKEND_ID
from jpg_compress.format import ContainerHeader, read_container, write_container
from jpg_compress.format.container import CONTEXT_MODEL_IDS, ENTROPY_IDS
from jpg_compress.predictors.base import Predictor
from jpg_compress.predictors.registry import (
    LOCO_I_ID,
    get_predictor_descriptor,
    get_predictor_factory,
)
from jpg_compress.utils.pixels import CHANNEL_COUNT, DEFAULT_BIT_DEPTH, validate_bit_depth

if TYPE_CHECKING:
    from jpg_compress.entropy.context import ContextModel

WIRED_PREDICTOR_IDS: Final[tuple[str, ...]] = (LOCO_I_ID,)
WIRED_CONTEXT_MODEL_IDS: Final[tuple[str, ...]] = (CONTEXT_MODEL_ID,)
WIRED_ENTROPY_IDS: Final[tuple[str, ...]] = (GOLOMB_RICE_BACKEND_ID,)


@dataclass(frozen=True)
class SelectionKey:
    """Immutable identity of one configured codec graph in a session cache.

    Attributes:
        predictor_id: Stable predictor wire ID.
        entropy_id: Stable entropy-backend wire ID.
        context_model_id: Stable context-model wire ID.
        bit_depth: Declared sample bit depth.
        model: Optional explicit model reference/path for artifact resolution.
        models_root: Optional model root directory for artifact lookup.
        model_id: Validated container-header model ID for decode selections.
        model_version: Validated container-header model version for decode.
        model_hash: Validated container-header model hash for decode.
    """

    predictor_id: str
    entropy_id: str
    context_model_id: str = CONTEXT_MODEL_ID
    bit_depth: int = DEFAULT_BIT_DEPTH
    model: str | Path | None = None
    models_root: Path | None = None
    model_id: str | None = None
    model_version: str | None = None
    model_hash: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.model, Path):
            object.__setattr__(self, "model", str(self.model))
        elif self.model is not None and not isinstance(self.model, str):
            raise TypeError(
                f"model must be a string, pathlib.Path or None; got {type(self.model).__name__}."
            )
        if self.models_root is not None and not isinstance(self.models_root, Path):
            raise TypeError(
                f"models_root must be a pathlib.Path or None; "
                f"got {type(self.models_root).__name__}."
            )

    @classmethod
    def from_header(
        cls,
        header: ContainerHeader,
        *,
        models_root: Path | None = None,
    ) -> SelectionKey:
        """Build a decode selection key from a validated container header.

        Model-reference fields are copied from the trusted header; the format
        layer is their sole validator (C-ADR-0003, C-ADR-0007).
        """
        return cls(
            predictor_id=header.predictor,
            entropy_id=header.entropy,
            context_model_id=header.context_model,
            bit_depth=header.bit_depth,
            models_root=models_root,
            model_id=header.model_id,
            model_version=header.model_version,
            model_hash=header.model_hash,
        )


class CompositionSession:
    """Owns prepared codec graphs for one sequential CLI or benchmark run.

    A session caches one configured ``Codec`` per immutable
    :class:`SelectionKey`. Prepared codecs must be used sequentially; never
    share one prepared codec across threads or run nested/reentrant streams
    (C-ADR-0008). Sessions are not thread-safe and must not be module-level
    shared state.
    """

    def __init__(self) -> None:
        """Create an empty per-run session cache."""
        self._prepared: dict[SelectionKey, Codec] = {}

    def prepare(
        self,
        predictor_id: str,
        entropy_id: str,
        context_model_id: str = CONTEXT_MODEL_ID,
        *,
        model: str | Path | None = None,
        models_root: Path | None = None,
        bit_depth: int = DEFAULT_BIT_DEPTH,
    ) -> Codec:
        """Prepare and cache one configured codec graph.

        Args:
            predictor_id: Stable predictor wire ID.
            entropy_id: Stable entropy-backend wire ID.
            context_model_id: Stable context-model wire ID.
            model: Optional explicit model reference/path.
            models_root: Optional model root directory for artifact lookup.
            bit_depth: Declared sample bit depth.

        Returns:
            The cached prepared ``Codec`` for the immutable selection key.

        Raises:
            TypeError: If ``models_root`` is not a ``Path`` or a resolved
                component fails protocol verification.
            ValueError: If a component ID is unknown/not wired, the bit depth
                is unsupported, or entropy component compatibility fails.
        """
        selection = SelectionKey(
            predictor_id=predictor_id,
            entropy_id=entropy_id,
            context_model_id=context_model_id,
            bit_depth=bit_depth,
            model=model,
            models_root=models_root,
        )
        return self.prepare_key(selection)

    def prepare_key(self, selection: SelectionKey) -> Codec:
        """Return the cached codec for ``selection``, building it once.

        Explicit selection model arguments are validated against the predictor
        descriptor before the codec is built or cached. Header-derived model
        references are validated by the format layer and use
        :meth:`prepare_for_header` instead.

        Args:
            selection: Immutable codec selection key.

        Returns:
            The cached prepared ``Codec``.

        Raises:
            TypeError: If a resolved component fails protocol verification.
            ValueError: If the selection has an unknown/not-wired ID,
                unsupported bit depth, incompatible entropy components, or an
                unsupported explicit model/model reference for a model-free
                predictor.
        """
        _validate_selection_model_input(selection)
        return self._get_or_build(selection)

    def prepare_for_header(
        self,
        header: ContainerHeader,
        *,
        models_root: Path | None = None,
    ) -> Codec:
        """Resolve a validated container header to a prepared codec.

        The header has already been validated by the format layer; no header
        or model-reference validation is duplicated here. Entropy metadata is
        still validated per untrusted file by the codec's decoder stream entry.

        Args:
            header: Validated v2 container header.
            models_root: Optional model root directory for artifact lookup.

        Returns:
            The cached prepared ``Codec`` matching the header selection.

        Raises:
            TypeError: If a resolved component fails protocol verification.
            ValueError: If the header selects an unknown/not-wired component
                ID, unsupported bit depth or incompatible entropy components.
        """
        selection = SelectionKey.from_header(header, models_root=models_root)
        return self._get_or_build(selection)

    @property
    def prepared_selections(self) -> tuple[SelectionKey, ...]:
        """Return immutable selection keys currently cached in this session."""
        return tuple(self._prepared)

    def _get_or_build(self, selection: SelectionKey) -> Codec:
        prepared = self._prepared.get(selection)
        if prepared is None:
            prepared = _build_codec(selection)
            self._prepared[selection] = prepared
        return prepared


def build_codec(
    predictor_id: str,
    entropy_id: str,
    context_model_id: str = CONTEXT_MODEL_ID,
    *,
    model: str | Path | None = None,
    models_root: Path | None = None,
    bit_depth: int = DEFAULT_BIT_DEPTH,
) -> Codec:
    """Resolve component IDs and construct a configured ``Codec``.

    One-shot convenience wrapper around a fresh :class:`CompositionSession`.

    Returns:
        A configured ``Codec`` owning the injected predictor and entropy
        facade.
    """
    return CompositionSession().prepare(
        predictor_id,
        entropy_id,
        context_model_id,
        model=model,
        models_root=models_root,
        bit_depth=bit_depth,
    )


def build_codec_from_header(
    header: ContainerHeader,
    *,
    models_root: Path | None = None,
) -> Codec:
    """Construct a codec from validated container header component IDs."""
    return CompositionSession().prepare_for_header(header, models_root=models_root)


def encode_image(  # noqa: PLR0913 - options mirror codec and container fields
    image: np.ndarray,
    output_path: Path,
    *,
    predictor_id: str = LOCO_I_ID,
    entropy_id: str = GOLOMB_RICE_BACKEND_ID,
    context_model_id: str = CONTEXT_MODEL_ID,
    model: str | Path | None = None,
    models_root: Path | None = None,
    bit_depth: int = DEFAULT_BIT_DEPTH,
    session: CompositionSession | None = None,
) -> None:
    """Encode a canonical image and write a deterministic v2 container file.

    Image validation is owned by the codec boundary.

    Args:
        image: ``(height, width, 3)`` ``uint8`` canonical G -> R -> B image.
        output_path: Destination ``.mjc`` path.
        predictor_id: Stable predictor wire ID.
        entropy_id: Stable entropy-backend wire ID.
        context_model_id: Stable context-model wire ID.
        model: Optional explicit model reference/path.
        models_root: Optional model root directory.
        bit_depth: Declared sample bit depth.
        session: Optional owning composition session; a fresh session is used
            for a one-shot call when omitted.

    Raises:
        TypeError: If ``image`` is not a NumPy array, ``models_root`` is not a
            ``Path`` or a component fails protocol verification.
        ValueError: If component resolution, image validation or container
            validation fails.
    """
    active_session = session if session is not None else CompositionSession()
    selection = SelectionKey(
        predictor_id=predictor_id,
        entropy_id=entropy_id,
        context_model_id=context_model_id,
        bit_depth=bit_depth,
        model=model,
        models_root=models_root,
    )
    codec = active_session.prepare_key(selection)
    encoded = codec.encode(image)
    write_encoded_image(output_path, image, encoded, selection)


def write_encoded_image(
    output_path: Path,
    image: np.ndarray,
    encoded: EncodedPayload,
    selection: SelectionKey,
) -> None:
    """Serialize an encoded payload into a v2 container with selection metadata.

    Args:
        output_path: Destination ``.mjc`` path.
        image: Original canonical image providing width and height.
        encoded: Encoded payload and coder metadata from a prepared codec.
        selection: Selection key supplying component IDs, bit depth and model
            reference header fields.
    """
    height = int(image.shape[0])
    width = int(image.shape[1])
    write_container(
        output_path,
        encoded.payload,
        width=width,
        height=height,
        channels=CHANNEL_COUNT,
        bit_depth=selection.bit_depth,
        predictor=selection.predictor_id,
        context_model=selection.context_model_id,
        entropy=selection.entropy_id,
        coder_metadata=encoded.coder_metadata,
        model_id=selection.model_id,
        model_version=selection.model_version,
        model_hash=selection.model_hash,
    )


def decode_image(
    input_path: Path,
    *,
    models_root: Path | None = None,
    session: CompositionSession | None = None,
) -> np.ndarray:
    """Read, validate and decode a v2 container into a canonical image.

    Container magic, version, metadata, component IDs, model reference,
    lengths and CRC32 are validated by :func:`read_container` before any
    coder metadata or pixel decoding occurs.

    Args:
        input_path: Source ``.mjc`` path.
        models_root: Optional model root directory for artifact lookup.
        session: Optional owning composition session; a fresh session is used
            for a one-shot call when omitted.

    Returns:
        The reconstructed ``(height, width, 3)`` ``uint8`` canonical
        G -> R -> B image.
    """
    header, payload = read_container(input_path)
    active_session = session if session is not None else CompositionSession()
    codec = active_session.prepare_for_header(header, models_root=models_root)
    return codec.decode(
        payload,
        header.coder_metadata,
        height=header.height,
        width=header.width,
    )


def _build_codec(selection: SelectionKey) -> Codec:
    validate_bit_depth(selection.bit_depth)
    _validate_selection_ids(selection)
    bundle = _load_model_bundle(selection)
    predictor = _build_predictor(selection.predictor_id, bundle)
    context_model = _build_context_model(selection.context_model_id)
    entropy = _build_entropy(selection.entropy_id, context_model)
    return Codec(predictor, entropy, bit_depth=selection.bit_depth)


def _validate_selection_model_input(selection: SelectionKey) -> None:
    descriptor = get_predictor_descriptor(selection.predictor_id)
    if descriptor.requires_model_bundle:
        return
    if selection.model is not None:
        raise ValueError(
            f"Predictor {selection.predictor_id!r} requires no model; "
            f"explicit model reference {selection.model!s} is unsupported."
        )
    reference_fields = (
        ("model_id", selection.model_id),
        ("model_version", selection.model_version),
        ("model_hash", selection.model_hash),
    )
    supplied = [(name, value) for name, value in reference_fields if value is not None]
    if supplied:
        details = ", ".join(f"{name}={value!r}" for name, value in supplied)
        raise ValueError(
            f"Predictor {selection.predictor_id!r} requires no model reference; "
            f"unsupported selection model reference fields: {details}."
        )


def _validate_selection_ids(selection: SelectionKey) -> None:
    descriptor = get_predictor_descriptor(selection.predictor_id)
    if descriptor.predictor_id not in WIRED_PREDICTOR_IDS:
        wired = ", ".join(WIRED_PREDICTOR_IDS)
        raise ValueError(
            f"Predictor {selection.predictor_id!r} is not wired in stage 1; "
            f"wired predictor IDs: {wired}."
        )
    if selection.context_model_id not in WIRED_CONTEXT_MODEL_IDS:
        wired = ", ".join(WIRED_CONTEXT_MODEL_IDS)
        if selection.context_model_id in CONTEXT_MODEL_IDS:
            raise ValueError(
                f"Context model {selection.context_model_id!r} is not wired in stage 1; "
                f"wired context model IDs: {wired}."
            )
        raise ValueError(
            f"Unknown or not-yet-wired context model ID {selection.context_model_id!r}; "
            f"wired context model IDs: {wired}."
        )
    if selection.entropy_id not in ENTROPY_IDS:
        known = ", ".join(sorted(ENTROPY_IDS))
        raise ValueError(
            f"Unknown entropy coder ID {selection.entropy_id!r}; known entropy IDs: {known}."
        )
    if selection.entropy_id not in WIRED_ENTROPY_IDS:
        wired = ", ".join(WIRED_ENTROPY_IDS)
        raise ValueError(
            f"Entropy coder {selection.entropy_id!r} is not wired in stage 1; "
            f"wired entropy IDs: {wired}."
        )


def _load_model_bundle(_selection: SelectionKey) -> object | None:
    """Resolve and load model artifacts for a selection (T-0012 seam).

    T-0012 owns explicit model-reference and container-header model-reference
    artifact resolution, validation, loading and caching under
    ``selection.models_root``. No ML predictor is wired yet, so this seam
    returns no bundle without performing artifact I/O.
    """
    return None


def _build_predictor(predictor_id: str, bundle: object | None) -> Predictor:
    predictor = get_predictor_factory(predictor_id)(bundle=bundle)
    if not isinstance(predictor, Predictor):
        raise TypeError(
            f"Resolved predictor for {predictor_id!r} does not implement the Predictor protocol."
        )
    if predictor.predictor_id != predictor_id:
        raise ValueError(
            f"Resolved predictor ID {predictor.predictor_id!r} does not match "
            f"requested predictor ID {predictor_id!r}."
        )
    return predictor


def _build_context_model(context_model_id: str) -> ContextModel:
    if context_model_id not in WIRED_CONTEXT_MODEL_IDS:
        wired = ", ".join(WIRED_CONTEXT_MODEL_IDS)
        raise ValueError(
            f"Context model {context_model_id!r} is not wired; wired context model IDs: {wired}."
        )
    from jpg_compress.entropy.context import ContextModel  # noqa: PLC0415

    return ContextModel(bias_correction=False)


def _build_entropy(entropy_id: str, context_model: ContextModel) -> EntropyCoder:
    if entropy_id not in WIRED_ENTROPY_IDS:
        wired = ", ".join(WIRED_ENTROPY_IDS)
        raise ValueError(f"Entropy coder {entropy_id!r} is not wired; wired entropy IDs: {wired}.")
    from jpg_compress.entropy.facade import EntropyCoderFacade  # noqa: PLC0415
    from jpg_compress.entropy.golomb_rice import GolombRiceBackend  # noqa: PLC0415
    from jpg_compress.entropy.mappers import ZigzagMapper  # noqa: PLC0415

    entropy = EntropyCoderFacade(
        ZigzagMapper(),
        context_model,
        GolombRiceBackend(),
        bias_correction=False,
    )
    if not isinstance(entropy, EntropyCoder):
        raise TypeError(
            f"Resolved entropy coder for {entropy_id!r} does not implement the "
            "EntropyCoder protocol."
        )
    return entropy
