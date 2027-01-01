"""Predictor interfaces, registry and LOCO-I exports."""

from jpg_compress.predictors.adapters import PublicPredictorAdapter
from jpg_compress.predictors.base import Predictor, PredictorFactory, TrustedPredictor
from jpg_compress.predictors.registry import (
    GBDT_ID,
    LINEAR_ID,
    LOCO_I_ID,
    MASKED_CNN_ID,
    MODEL_BUNDLE_CHANNELS,
    PREDICTOR_DESCRIPTORS,
    PREDICTOR_IDS,
    PredictorDescriptor,
    get_predictor_descriptor,
    get_predictor_factory,
    known_predictor_ids,
)

__all__ = [
    "GBDT_ID",
    "LINEAR_ID",
    "LOCO_I_ID",
    "MASKED_CNN_ID",
    "MODEL_BUNDLE_CHANNELS",
    "PREDICTOR_DESCRIPTORS",
    "PREDICTOR_IDS",
    "Predictor",
    "PredictorDescriptor",
    "PredictorFactory",
    "PublicPredictorAdapter",
    "TrustedPredictor",
    "get_predictor_descriptor",
    "get_predictor_factory",
    "known_predictor_ids",
]
