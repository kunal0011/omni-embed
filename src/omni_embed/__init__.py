"""OmniEmbed: 4-modality Matryoshka + binary/int8 embedding model."""

from omni_embed.configuration_omni_embed import OmniEmbedConfig
from omni_embed.modeling_omni_embed import (
    ModalityProjectionHead,
    OmniEmbedModel,
    TemporalVideoAdapter,
)
from omni_embed.processing_omni_embed import OmniEmbedProcessor

__version__ = "0.1.0"

__all__ = [
    "ModalityProjectionHead",
    "OmniEmbedConfig",
    "OmniEmbedModel",
    "OmniEmbedProcessor",
    "TemporalVideoAdapter",
    "__version__",
]
