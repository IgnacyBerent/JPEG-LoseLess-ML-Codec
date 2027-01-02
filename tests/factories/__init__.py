"""Facade for deterministic test-data factories."""

from tests.factories.bundles import (
    build_channel_artifacts,
    build_model_bundle,
    build_model_metadata,
    compute_bundle_hash,
)
from tests.factories.containers import (
    DEFAULT_MAGIC,
    DEFAULT_PAYLOAD,
    DEFAULT_VERSION,
    build_container_bytes,
    build_container_header,
)
from tests.factories.features import build_training_samples
from tests.factories.gbdt import (
    build_gbdt_channel_model,
    build_gbdt_channel_models,
    build_gbdt_leaf_tree,
    build_gbdt_split_tree,
    build_gbdt_tree,
    write_gbdt_bundle,
)
from tests.factories.helpers import DEFAULT_SEED, canonical_json_bytes, make_rng, sha256_hex
from tests.factories.images import (
    CHANNEL_INDEX,
    CHANNEL_ORDER,
    build_causal_buffer,
    build_image,
    build_residual_stream,
    build_sample_image,
    mutate_non_causal,
)
from tests.factories.io import (
    PNG_SIGNATURE,
    build_kodak_png_dataset,
    build_png_bytes,
    build_ppm,
    write_png,
    write_ppm,
)
from tests.factories.linear import (
    build_linear_channel_model,
    build_linear_channel_models,
    build_linear_training_samples,
    write_linear_bundle,
)
from tests.factories.masked_cnn import (
    build_masked_cnn_channel_model,
    build_masked_cnn_channel_models,
    build_masked_cnn_layer,
    write_masked_cnn_bundle,
)

__all__ = [
    "CHANNEL_INDEX",
    "CHANNEL_ORDER",
    "DEFAULT_MAGIC",
    "DEFAULT_PAYLOAD",
    "DEFAULT_SEED",
    "DEFAULT_VERSION",
    "PNG_SIGNATURE",
    "build_causal_buffer",
    "build_channel_artifacts",
    "build_container_bytes",
    "build_container_header",
    "build_gbdt_channel_model",
    "build_gbdt_channel_models",
    "build_gbdt_leaf_tree",
    "build_gbdt_split_tree",
    "build_gbdt_tree",
    "build_image",
    "build_kodak_png_dataset",
    "build_linear_channel_model",
    "build_linear_channel_models",
    "build_linear_training_samples",
    "build_masked_cnn_channel_model",
    "build_masked_cnn_channel_models",
    "build_masked_cnn_layer",
    "build_model_bundle",
    "build_model_metadata",
    "build_png_bytes",
    "build_ppm",
    "build_residual_stream",
    "build_sample_image",
    "build_training_samples",
    "canonical_json_bytes",
    "compute_bundle_hash",
    "make_rng",
    "mutate_non_causal",
    "sha256_hex",
    "write_gbdt_bundle",
    "write_linear_bundle",
    "write_masked_cnn_bundle",
    "write_png",
    "write_ppm",
]
