"""Stable predictor ID registry and per-channel bundle contract.

Implements the stable component-ID composition contract of C-ADR-0001, the
selected method list of P-ADR-0001, the per-channel bundle model of P-ADR-0005
and the shared predictor contract of P-ADR-0006.

Stable wire IDs are module-level ``Final`` constants, never derived from class
names: ``loco_i`` requires no model bundle, while ``linear``, ``gbdt`` and
``masked_cnn`` each resolve one conceptual predictor method to one validated
G/R/B bundle loaded through T-0012 and identified by the matching ``linear``,
``gbdt`` or ``masked_cnn`` model method layout key. Predictor methods use no
channel-identity feature; channel availability comes only from the progressive
G -> R -> B order of P-ADR-0006.

The registry is a pure immutable lookup of descriptors and lazy factories. It
never constructs concrete predictors; only the composition root resolves a
factory and invokes it with any validated bundle.
"""

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, cast

from jpg_compress.predictors.base import Predictor, PredictorFactory

LOCO_I_ID: Final = "loco_i"
LINEAR_ID: Final = "linear"
GBDT_ID: Final = "gbdt"
MASKED_CNN_ID: Final = "masked_cnn"

PREDICTOR_IDS: Final[tuple[str, ...]] = (
    LOCO_I_ID,
    LINEAR_ID,
    GBDT_ID,
    MASKED_CNN_ID,
)
MODEL_BUNDLE_CHANNELS: Final[tuple[str, str, str]] = ("G", "R", "B")


@dataclass(frozen=True)
class PredictorDescriptor:
    """Immutable registry descriptor for one stable predictor ID.

    Attributes:
        predictor_id: Stable wire predictor ID stored in container headers.
        method: Human-readable conceptual predictor method.
        requires_model_bundle: Whether the predictor needs a trained model
            bundle loaded and validated by the composition root.
        model_method: Per-channel bundle layout key per P-ADR-0005
            (``linear``, ``gbdt`` or ``masked_cnn``), or ``None`` for model-free
            predictors.
        requires_per_channel_bundle: Whether one conceptual predictor ID must
            resolve to one validated G/R/B bundle.
        factory_path: Lazy factory resolution contract in
            ``module:attribute`` form; the attribute is called with a keyword
            ``bundle`` argument by the composition root.
    """

    predictor_id: str
    method: str
    requires_model_bundle: bool
    model_method: str | None
    requires_per_channel_bundle: bool
    factory_path: str


_DESCRIPTOR_SEQUENCE: Final[tuple[PredictorDescriptor, ...]] = (
    PredictorDescriptor(
        predictor_id=LOCO_I_ID,
        method="LOCO-I/MED",
        requires_model_bundle=False,
        model_method=None,
        requires_per_channel_bundle=False,
        factory_path="jpg_compress.predictors.loco_i:create_loco_i_predictor",
    ),
    PredictorDescriptor(
        predictor_id=LINEAR_ID,
        method="linear/ridge regression",
        requires_model_bundle=True,
        model_method=LINEAR_ID,
        requires_per_channel_bundle=True,
        factory_path="jpg_compress.predictors.linear:create_linear_predictor",
    ),
    PredictorDescriptor(
        predictor_id=GBDT_ID,
        method="gradient-boosted tree ensemble",
        requires_model_bundle=True,
        model_method=GBDT_ID,
        requires_per_channel_bundle=True,
        factory_path="jpg_compress.predictors.gbdt:create_gbdt_predictor",
    ),
    PredictorDescriptor(
        predictor_id=MASKED_CNN_ID,
        method="masked CNN",
        requires_model_bundle=True,
        model_method=MASKED_CNN_ID,
        requires_per_channel_bundle=True,
        factory_path="jpg_compress.predictors.masked_cnn:create_masked_cnn_predictor",
    ),
)

PREDICTOR_DESCRIPTORS: Final[Mapping[str, PredictorDescriptor]] = MappingProxyType(
    {descriptor.predictor_id: descriptor for descriptor in _DESCRIPTOR_SEQUENCE}
)


def known_predictor_ids() -> tuple[str, ...]:
    """Return every stable predictor ID in deterministic order."""
    return PREDICTOR_IDS


def get_predictor_descriptor(predictor_id: str) -> PredictorDescriptor:
    """Return the immutable descriptor for a stable predictor ID.

    Args:
        predictor_id: Stable wire predictor ID.

    Returns:
        The descriptor registered for ``predictor_id``.

    Raises:
        ValueError: If ``predictor_id`` is unknown; the message lists all known
            predictor IDs.
    """
    try:
        return PREDICTOR_DESCRIPTORS[predictor_id]
    except KeyError:
        known = ", ".join(known_predictor_ids())
        raise ValueError(
            f"Unknown predictor ID {predictor_id!r}; known predictor IDs: {known}."
        ) from None


def get_predictor_factory(predictor_id: str) -> PredictorFactory:
    """Return a lazy composition-root factory for a stable predictor ID.

    The registry itself performs no construction or module loading. The
    returned callable imports the declared factory only when the composition
    root invokes it, then passes through the optional validated bundle.

    Args:
        predictor_id: Stable wire predictor ID.

    Returns:
        A callable accepting keyword ``bundle`` and returning a ``Predictor``.

    Raises:
        ValueError: If ``predictor_id`` is unknown; the message lists all known
            predictor IDs, or if its factory resolution contract is malformed.
    """
    descriptor = get_predictor_descriptor(predictor_id)
    module_name, separator, attribute_name = descriptor.factory_path.partition(":")
    if not separator or not module_name or not attribute_name:
        raise ValueError(
            f"Invalid factory path {descriptor.factory_path!r} for predictor "
            f"{descriptor.predictor_id!r}."
        )

    def _lazy_factory(*, bundle: object | None = None) -> Predictor:
        module = importlib.import_module(module_name)
        try:
            factory = getattr(module, attribute_name)
        except AttributeError as exc:
            raise ImportError(
                f"Predictor factory {descriptor.factory_path!r} for "
                f"{descriptor.predictor_id!r} is missing attribute {attribute_name!r}."
            ) from exc
        if not callable(factory):
            raise TypeError(
                f"Predictor factory {descriptor.factory_path!r} for "
                f"{descriptor.predictor_id!r} is not callable."
            )
        resolved_factory = cast(PredictorFactory, factory)
        return resolved_factory(bundle=bundle)

    return _lazy_factory
