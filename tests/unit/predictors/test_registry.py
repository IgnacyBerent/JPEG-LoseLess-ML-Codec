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
    registry as registry_module,
)
from tests.factories import CHANNEL_ORDER

EXPECTED_DESCRIPTOR_CONTRACT = {
    "loco_i": (False, None, False),
    "linear": (True, "linear", True),
    "gbdt": (True, "gbdt", True),
    "masked_cnn": (True, "masked_cnn", True),
}


def test_stable_ids_and_registry_descriptors_cover_expected_contract_passes() -> None:
    assert LOCO_I_ID == "loco_i"
    assert LINEAR_ID == "linear"
    assert GBDT_ID == "gbdt"
    assert MASKED_CNN_ID == "masked_cnn"
    assert PREDICTOR_IDS == (LOCO_I_ID, LINEAR_ID, GBDT_ID, MASKED_CNN_ID)
    assert known_predictor_ids() == PREDICTOR_IDS
    assert MODEL_BUNDLE_CHANNELS == ("G", "R", "B")
    assert MODEL_BUNDLE_CHANNELS == CHANNEL_ORDER
    assert len(PREDICTOR_DESCRIPTORS) == len(EXPECTED_DESCRIPTOR_CONTRACT)
    assert list(PREDICTOR_DESCRIPTORS) == list(PREDICTOR_IDS)
    assert set(PREDICTOR_DESCRIPTORS) == set(EXPECTED_DESCRIPTOR_CONTRACT)

    for predictor_id, expected in EXPECTED_DESCRIPTOR_CONTRACT.items():
        descriptor = get_predictor_descriptor(predictor_id)
        assert isinstance(descriptor, PredictorDescriptor)
        assert descriptor is PREDICTOR_DESCRIPTORS[predictor_id]
        assert descriptor.predictor_id == predictor_id
        assert (
            descriptor.requires_model_bundle,
            descriptor.model_method,
            descriptor.requires_per_channel_bundle,
        ) == expected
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
def test_unknown_predictor_ids_fail_listing_known_ids_fails(
    resolver: Callable[[str], object],
) -> None:
    for predictor_id in ("unknown", "Loco_I", "loco-i", ""):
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


def test_lazy_factory_resolution_errors_are_reported_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = get_predictor_descriptor(LOCO_I_ID)

    class _FakeModule:
        not_callable = 1

    real_import_module = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda _name: _FakeModule())
    bad_path = PredictorDescriptor(
        predictor_id=base.predictor_id,
        method=base.method,
        requires_model_bundle=base.requires_model_bundle,
        model_method=base.model_method,
        requires_per_channel_bundle=base.requires_per_channel_bundle,
        factory_path="bad",
    )
    monkeypatch.setattr(
        registry_module,
        "PREDICTOR_DESCRIPTORS",
        {**PREDICTOR_DESCRIPTORS, LOCO_I_ID: bad_path},
    )
    with pytest.raises(ValueError, match="Invalid factory path"):
        get_predictor_factory(LOCO_I_ID)

    missing_path = PredictorDescriptor(
        predictor_id=base.predictor_id,
        method=base.method,
        requires_model_bundle=base.requires_model_bundle,
        model_method=base.model_method,
        requires_per_channel_bundle=base.requires_per_channel_bundle,
        factory_path="jpg_compress.predictors.registry:missing_factory",
    )
    monkeypatch.setattr(
        registry_module,
        "PREDICTOR_DESCRIPTORS",
        {**PREDICTOR_DESCRIPTORS, LOCO_I_ID: missing_path},
    )
    with pytest.raises(ImportError, match="missing attribute 'missing_factory'"):
        get_predictor_factory(LOCO_I_ID)()

    monkeypatch.setattr(importlib, "import_module", real_import_module)
    non_callable_path = PredictorDescriptor(
        predictor_id=base.predictor_id,
        method=base.method,
        requires_model_bundle=base.requires_model_bundle,
        model_method=base.model_method,
        requires_per_channel_bundle=base.requires_per_channel_bundle,
        factory_path="jpg_compress.predictors.registry:LOCO_I_ID",
    )
    monkeypatch.setattr(
        registry_module,
        "PREDICTOR_DESCRIPTORS",
        {**PREDICTOR_DESCRIPTORS, LOCO_I_ID: non_callable_path},
    )
    with pytest.raises(TypeError, match="not callable"):
        get_predictor_factory(LOCO_I_ID)()
