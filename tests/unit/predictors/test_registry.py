import importlib
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from typing import cast

import pytest
from pytest_mock import MockerFixture

from jpg_compress.predictors import (
    GBDT_ID,
    LINEAR_ID,
    LOCO_I_ID,
    MASKED_CNN_ID,
    MODEL_BUNDLE_CHANNELS,
    PREDICTOR_DESCRIPTORS,
    PREDICTOR_IDS,
    Predictor,
    PredictorDescriptor,
    get_predictor_descriptor,
    get_predictor_factory,
    known_predictor_ids,
)
from tests.factories import CHANNEL_ORDER

EXPECTED_DESCRIPTOR_CONTRACT = {
    "loco_i": (False, None, False),
    "linear": (True, "linear", True),
    "gbdt": (True, "gbdt", True),
    "masked_cnn": (True, "masked_cnn", True),
}


def test_stable_predictor_ids_are_wire_values_passes() -> None:
    assert LOCO_I_ID == "loco_i"
    assert LINEAR_ID == "linear"
    assert GBDT_ID == "gbdt"
    assert MASKED_CNN_ID == "masked_cnn"
    assert PREDICTOR_IDS == (LOCO_I_ID, LINEAR_ID, GBDT_ID, MASKED_CNN_ID)
    assert known_predictor_ids() == PREDICTOR_IDS
    assert MODEL_BUNDLE_CHANNELS == ("G", "R", "B")
    assert MODEL_BUNDLE_CHANNELS == CHANNEL_ORDER


def test_registry_descriptors_cover_exactly_stable_ids_passes() -> None:
    assert len(PREDICTOR_DESCRIPTORS) == len(EXPECTED_DESCRIPTOR_CONTRACT)
    assert list(PREDICTOR_DESCRIPTORS) == list(PREDICTOR_IDS)
    assert set(PREDICTOR_DESCRIPTORS) == set(EXPECTED_DESCRIPTOR_CONTRACT)


@pytest.mark.parametrize(
    "predictor_id",
    list(EXPECTED_DESCRIPTOR_CONTRACT),
    ids=list(EXPECTED_DESCRIPTOR_CONTRACT),
)
def test_predictor_descriptor_contract_passes(predictor_id: str) -> None:
    descriptor = get_predictor_descriptor(predictor_id)

    assert isinstance(descriptor, PredictorDescriptor)
    assert descriptor is PREDICTOR_DESCRIPTORS[predictor_id]
    assert descriptor.predictor_id == predictor_id
    assert (
        descriptor.requires_model_bundle,
        descriptor.model_method,
        descriptor.requires_per_channel_bundle,
    ) == EXPECTED_DESCRIPTOR_CONTRACT[predictor_id]
    assert descriptor.method
    module_name, separator, attribute_name = descriptor.factory_path.partition(":")
    assert separator == ":"
    assert module_name.startswith("jpg_compress.predictors.")
    assert attribute_name


def test_predictor_descriptor_and_registry_are_immutable_passes() -> None:
    descriptor = get_predictor_descriptor(LOCO_I_ID)
    field_name = "method"

    with pytest.raises(FrozenInstanceError):
        setattr(descriptor, field_name, "changed")
    with pytest.raises(TypeError):
        cast(dict[str, PredictorDescriptor], PREDICTOR_DESCRIPTORS)["extra"] = descriptor


@pytest.mark.parametrize(
    "resolver",
    [get_predictor_descriptor, get_predictor_factory],
    ids=["descriptor", "factory"],
)
@pytest.mark.parametrize(
    "predictor_id",
    ["unknown", "Loco_I", "loco-i", ""],
    ids=["unknown", "wrong-case", "wrong-separator", "empty"],
)
def test_unknown_predictor_id_fails_listing_known_ids(
    resolver: Callable[[str], object],
    predictor_id: str,
) -> None:
    with pytest.raises(ValueError, match="Unknown predictor ID") as exc_info:
        resolver(predictor_id)

    message = str(exc_info.value)
    assert repr(predictor_id) in message
    for known_id in PREDICTOR_IDS:
        assert known_id in message


def test_registry_returns_lazy_factories_without_constructing_predictors_passes(
    mocker: MockerFixture,
) -> None:
    import_module = mocker.patch(
        "jpg_compress.predictors.registry.importlib.import_module",
        wraps=importlib.import_module,
    )

    factories = {
        predictor_id: get_predictor_factory(predictor_id) for predictor_id in PREDICTOR_IDS
    }

    assert import_module.call_count == 0
    for factory in factories.values():
        assert callable(factory)
        assert not isinstance(factory, Predictor)

    predictor = factories[LOCO_I_ID]()

    assert import_module.call_count == 1
    assert isinstance(predictor, Predictor)
    assert predictor.predictor_id == LOCO_I_ID


def test_loco_i_factory_rejects_unexpected_model_bundle_fails() -> None:
    factory = get_predictor_factory(LOCO_I_ID)

    with pytest.raises(ValueError, match="does not use a model bundle"):
        factory(bundle=object())
