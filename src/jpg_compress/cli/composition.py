"""Single composition root for predictors, entropy facade, codec and container.

Resolves stable IDs once into a cached ``Codec`` per immutable
:class:`SelectionKey`, owned by one CLI command or benchmark run and reused
sequentially across streams (C-ADR-0001, C-ADR-0002, C-ADR-0003, C-ADR-0004,
C-ADR-0005, C-ADR-0006, C-ADR-0007, C-ADR-0008, E-ADR-0001, E-ADR-0004,
P-ADR-0001, P-ADR-0002, P-ADR-0003, P-ADR-0004, P-ADR-0005, P-ADR-0006).
Container validation stays in the format layer; image validation stays at the
codec boundary.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np

from jpg_compress.codecs.codec import Codec, EncodedPayload
from jpg_compress.contracts import (
    ContextModelIdType,
    EntropyBackendIdType,
    PredictorIdType,
)
from jpg_compress.entropy.base import EntropyCoder
from jpg_compress.entropy.context import CONTEXT_MODEL_ID
from jpg_compress.entropy.golomb_rice import GOLOMB_RICE_BACKEND_ID
from jpg_compress.entropy.range_coder import RANGE_BACKEND_ID
from jpg_compress.entropy.rans import RANS_BACKEND_ID
from jpg_compress.format import (
    ContainerHeader,
    LoadedModelBundle,
    load_bundle,
    load_model_bundle,
    load_referenced_bundle,
    read_container,
    write_container,
)
from jpg_compress.format.artifacts import DEFAULT_VERSION, METADATA_FILENAME, MODELS_DIR_NAME
from jpg_compress.format.container import CONTEXT_MODEL_IDS, ENTROPY_IDS
from jpg_compress.predictors.base import Predictor
from jpg_compress.predictors.registry import (
    GBDT_ID,
    LINEAR_ID,
    LOCO_I_ID,
    MASKED_CNN_ID,
    get_predictor_descriptor,
    get_predictor_factory,
)
from jpg_compress.utils.pixels import CHANNEL_COUNT, DEFAULT_BIT_DEPTH, validate_bit_depth

if TYPE_CHECKING:
    from jpg_compress.entropy.context import ContextModel

WIRED_PREDICTOR_IDS: Final[tuple[str, ...]] = (
    LOCO_I_ID,
    LINEAR_ID,
    GBDT_ID,
    MASKED_CNN_ID,
)
WIRED_CONTEXT_MODEL_IDS: Final[tuple[str, ...]] = (CONTEXT_MODEL_ID,)
WIRED_ENTROPY_IDS: Final[tuple[str, ...]] = (
    GOLOMB_RICE_BACKEND_ID,
    RANGE_BACKEND_ID,
    RANS_BACKEND_ID,
)


@dataclass(frozen=True, slots=True)
class SelectionKey:
    """Immutable identity of one configured codec graph in a session cache.

    Component IDs are typed wire enums normalized by the selection boundary or
    header factory before construction. Model-reference fields carry validated
    container-header values for decode selections.
    """

    predictor_id: PredictorIdType
    entropy_id: EntropyBackendIdType
    context_model_id: ContextModelIdType = ContextModelIdType.SHARED_CAUSAL
    bit_depth: int = DEFAULT_BIT_DEPTH
    model: str | None = None
    models_root: Path | None = None
    model_id: str | None = None
    model_version: str | None = None
    model_hash: str | None = None

    @classmethod
    def from_components(
        cls,
        predictor_id: str,
        entropy_id: str,
        context_model_id: str = CONTEXT_MODEL_ID,
        *,
        bit_depth: int = DEFAULT_BIT_DEPTH,
        model: str | Path | None = None,
        models_root: Path | None = None,
    ) -> SelectionKey:
        """Normalize wire IDs and paths at the selection boundary into a trusted key."""
        return cls(
            predictor_id=PredictorIdType(predictor_id),
            entropy_id=EntropyBackendIdType(entropy_id),
            context_model_id=ContextModelIdType(context_model_id),
            bit_depth=bit_depth,
            model=_normalize_model(model),
            models_root=_require_models_root(models_root),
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
            models_root=_require_models_root(models_root),
            model_id=header.model_id,
            model_version=header.model_version,
            model_hash=header.model_hash,
        )


class CompositionSession:
    """Owns prepared codec graphs for one sequential CLI or benchmark run.

    Prepared codecs are cached by :class:`SelectionKey` and used sequentially
    only; the session is not thread-safe and must not be module-global
    (C-ADR-0008).
    """

    def __init__(self) -> None:
        """Create an empty per-run session cache."""
        self._prepared: dict[SelectionKey, Codec] = {}
        self._loaded_bundles: dict[SelectionKey, LoadedModelBundle | None] = {}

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

        Returns the cached prepared ``Codec`` for the immutable selection key.

        Raises:
            TypeError: If ``models_root`` is not a ``Path``.
            ValueError: If a component ID is unknown/not wired, the bit depth
                is unsupported, or entropy compatibility fails.
        """
        selection = SelectionKey.from_components(
            predictor_id,
            entropy_id,
            context_model_id,
            bit_depth=bit_depth,
            model=model,
            models_root=models_root,
        )
        return self.prepare_key(selection)

    def prepare_key(self, selection: SelectionKey) -> Codec:
        """Return the cached codec for ``selection``, building it once.

        Explicit selection model arguments are validated against the predictor
        descriptor before construction; header-derived model references use
        :meth:`prepare_for_header`.

        Raises:
            ValueError: If the selection has unknown/not-wired IDs, unsupported
                bit depth, incompatible entropy components or unsupported model
                input.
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

        Header and model-reference validation is owned by the format layer;
        entropy metadata is still validated per untrusted file by the decoder
        stream entry.

        Raises:
            ValueError: If the header selects unknown/not-wired component IDs,
                unsupported bit depth or incompatible entropy components.
        """
        selection = SelectionKey.from_header(header, models_root=models_root)
        return self._get_or_build(selection)

    @property
    def prepared_selections(self) -> tuple[SelectionKey, ...]:
        """Return immutable selection keys currently cached in this session."""
        return tuple(self._prepared)

    def selection_with_model_reference(self, selection: SelectionKey) -> SelectionKey:
        """Return ``selection`` with the loaded bundle's container model reference fields.

        Selections without a loaded model bundle are returned unchanged. This
        supplies the model ID, version and bundle hash written into encoded
        container headers without loading the bundle a second time.
        """
        bundle = self._loaded_bundles.get(selection)
        if bundle is None:
            return selection
        metadata = bundle.metadata
        return replace(
            selection,
            model_id=str(metadata.predictor),
            model_version=metadata.version,
            model_hash=metadata.bundle_hash,
        )

    def model_artifact_bytes(self, selection: SelectionKey) -> int:
        """Return total disk size of the loaded model bundle for ``selection``.

        Sums the three per-channel artifact files and ``metadata.json``. Returns
        0 for model-free or unprepared selections; bundle bytes stay separate
        from compressed container size (P-ADR-0005).
        """
        bundle = self._loaded_bundles.get(selection)
        if bundle is None:
            return 0
        metadata_path = bundle.bundle_dir / METADATA_FILENAME
        channel_paths = tuple(
            bundle.bundle_dir / entry.filename for entry in bundle.metadata.channels.values()
        )
        return sum(path.stat().st_size for path in (metadata_path, *channel_paths))

    def _get_or_build(self, selection: SelectionKey) -> Codec:
        prepared = self._prepared.get(selection)
        if prepared is None:
            validate_bit_depth(selection.bit_depth)
            _validate_selection_ids(selection)
            bundle = _load_model_bundle(selection)
            prepared = _build_codec(selection, bundle)
            self._prepared[selection] = prepared
            self._loaded_bundles[selection] = bundle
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
        image: Canonical ``(height, width, 3)`` ``uint8`` G -> R -> B image.
        output_path: Destination ``.mjc`` path.
        predictor_id: Stable predictor wire ID.
        entropy_id: Stable entropy-backend wire ID.
        context_model_id: Stable context-model wire ID.
        model: Optional explicit model reference/path.
        models_root: Optional model root directory.
        bit_depth: Declared sample bit depth.
        session: Optional owning session for one-shot or reused encoding.

    Raises:
        TypeError: If ``image`` is not a NumPy array or ``models_root`` is not a
            ``Path``.
        ValueError: If component resolution, image validation or container
            validation fails.
    """
    active_session = session if session is not None else CompositionSession()
    selection = SelectionKey.from_components(
        predictor_id,
        entropy_id,
        context_model_id,
        bit_depth=bit_depth,
        model=model,
        models_root=models_root,
    )
    codec = active_session.prepare_key(selection)
    encoded = codec.encode(image)
    write_encoded_image(
        output_path,
        image,
        encoded,
        active_session.selection_with_model_reference(selection),
    )


def write_encoded_image(
    output_path: Path,
    image: np.ndarray,
    encoded: EncodedPayload,
    selection: SelectionKey,
) -> None:
    """Serialize an encoded payload into a v2 container with selection metadata."""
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

    Container header, model reference, lengths and CRC32 are validated by
    :func:`read_container` before any coder metadata or pixel decoding occurs.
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


def _normalize_model(model: str | Path | None) -> str | None:
    if model is None:
        return None
    if isinstance(model, Path):
        return str(model)
    if isinstance(model, str):
        return model
    raise TypeError(f"model must be a string, pathlib.Path or None; got {type(model).__name__}.")


def _require_models_root(models_root: Path | None) -> Path | None:
    if models_root is not None and not isinstance(models_root, Path):
        raise TypeError(
            f"models_root must be a pathlib.Path or None; got {type(models_root).__name__}."
        )
    return models_root


def _build_codec(selection: SelectionKey, bundle: LoadedModelBundle | None) -> Codec:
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
            f"Predictor {str(selection.predictor_id)!r} requires no model; "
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
            f"Predictor {str(selection.predictor_id)!r} requires no model reference; "
            f"unsupported selection model reference fields: {details}."
        )


def _validate_selection_ids(selection: SelectionKey) -> None:
    descriptor = get_predictor_descriptor(selection.predictor_id)
    if descriptor.predictor_id not in WIRED_PREDICTOR_IDS:
        wired = ", ".join(WIRED_PREDICTOR_IDS)
        raise ValueError(
            f"Predictor {str(selection.predictor_id)!r} is not wired in stage 1; "
            f"wired predictor IDs: {wired}."
        )
    context_model_id = selection.context_model_id
    if context_model_id not in WIRED_CONTEXT_MODEL_IDS:
        wired = ", ".join(WIRED_CONTEXT_MODEL_IDS)
        if context_model_id in CONTEXT_MODEL_IDS:
            raise ValueError(
                f"Context model {str(context_model_id)!r} is not wired in stage 1; "
                f"wired context model IDs: {wired}."
            )
        raise ValueError(
            f"Unknown or not-yet-wired context model ID {str(context_model_id)!r}; "
            f"wired context model IDs: {wired}."
        )
    entropy_id = selection.entropy_id
    if entropy_id not in ENTROPY_IDS:
        known = ", ".join(sorted(ENTROPY_IDS))
        raise ValueError(
            f"Unknown entropy coder ID {str(entropy_id)!r}; known entropy IDs: {known}."
        )
    if entropy_id not in WIRED_ENTROPY_IDS:
        wired = ", ".join(WIRED_ENTROPY_IDS)
        raise ValueError(
            f"Entropy coder {str(entropy_id)!r} is not wired in stage 1; "
            f"wired entropy IDs: {wired}."
        )


def _load_model_bundle(selection: SelectionKey) -> LoadedModelBundle | None:
    """Resolve and load model artifacts for a selection.

    Model-bundle resolution, validation, loading and caching follow P-ADR-0005
    and C-ADR-0006 under the explicit bundle path or
    ``<models_root>/<method>/<version>/``. Model-free predictors return ``None``.
    """
    descriptor = get_predictor_descriptor(selection.predictor_id)
    if not descriptor.requires_model_bundle:
        return None
    method = descriptor.model_method
    if method is None:
        raise ValueError(
            f"Predictor {str(selection.predictor_id)!r} requires a model bundle "
            "but has no model method descriptor."
        )
    if selection.model_id is not None and selection.model_id != method:
        raise ValueError(
            f"Model reference method mismatch: expected {method!r}, got {selection.model_id!r}."
        )
    if selection.model is not None:
        expected_version = selection.model_version or DEFAULT_VERSION
        return load_bundle(
            Path(selection.model),
            expected_method=method,
            expected_version=expected_version,
            expected_hash=selection.model_hash,
        )
    models_root = (
        selection.models_root if selection.models_root is not None else Path(MODELS_DIR_NAME)
    )
    has_reference = any(
        value is not None
        for value in (selection.model_id, selection.model_version, selection.model_hash)
    )
    if has_reference:
        if selection.model_version is None or selection.model_hash is None:
            raise ValueError(
                "Model reference for predictor "
                f"{str(selection.predictor_id)!r} must provide model_id, model_version and "
                "model_hash."
            )
        return load_referenced_bundle(
            models_root,
            method=method,
            version=selection.model_version,
            bundle_hash=selection.model_hash,
        )
    return load_model_bundle(models_root, method, DEFAULT_VERSION)


def _build_predictor(predictor_id: str, bundle: object | None) -> Predictor:
    predictor = get_predictor_factory(predictor_id)(bundle=bundle)
    if predictor.predictor_id != predictor_id:
        raise ValueError(
            f"Resolved predictor ID {predictor.predictor_id!r} does not match "
            f"requested predictor ID {str(predictor_id)!r}."
        )
    return predictor


def _build_context_model(context_model_id: str) -> ContextModel:
    if context_model_id not in WIRED_CONTEXT_MODEL_IDS:
        wired = ", ".join(WIRED_CONTEXT_MODEL_IDS)
        raise ValueError(
            f"Context model {str(context_model_id)!r} is not wired; "
            f"wired context model IDs: {wired}."
        )
    from jpg_compress.entropy.context import ContextModel  # noqa: PLC0415

    return ContextModel(bias_correction=False)


def _build_entropy(entropy_id: str, context_model: ContextModel) -> EntropyCoder:
    if entropy_id not in WIRED_ENTROPY_IDS:
        wired = ", ".join(WIRED_ENTROPY_IDS)
        raise ValueError(
            f"Entropy coder {str(entropy_id)!r} is not wired; wired entropy IDs: {wired}."
        )
    from jpg_compress.entropy.facade import EntropyCoderFacade  # noqa: PLC0415

    if entropy_id == GOLOMB_RICE_BACKEND_ID:
        from jpg_compress.entropy.golomb_rice import GolombRiceBackend  # noqa: PLC0415
        from jpg_compress.entropy.mappers import ZigzagMapper  # noqa: PLC0415

        return EntropyCoderFacade(
            ZigzagMapper(),
            context_model,
            GolombRiceBackend(),
            bias_correction=False,
        )
    from jpg_compress.entropy.mappers import HybridTokenMapper  # noqa: PLC0415

    if entropy_id == RANGE_BACKEND_ID:
        from jpg_compress.entropy.range_coder import RangeBackend  # noqa: PLC0415

        return EntropyCoderFacade(
            HybridTokenMapper(),
            context_model,
            RangeBackend(),
            bias_correction=False,
        )
    if entropy_id == RANS_BACKEND_ID:
        from jpg_compress.entropy.rans import RansBackend  # noqa: PLC0415

        return EntropyCoderFacade(
            HybridTokenMapper(),
            context_model,
            RansBackend(),
            bias_correction=False,
        )
    wired = ", ".join(WIRED_ENTROPY_IDS)
    raise ValueError(f"Entropy coder {str(entropy_id)!r} is not wired; wired entropy IDs: {wired}.")
