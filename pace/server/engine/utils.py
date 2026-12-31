# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    conlist,
    field_validator,
    model_validator,
)
from typing import List, Union, Optional
from typing import Dict, Any

from uuid import UUID

from transformers import AutoConfig

from pace.llm.generation.config import (
    GenerationBackendConfig,
    resolve_generation_backend_config,
)
from pace.llm.models.base_embedding_model import BaseModelForEmbedding
from pace.llm.models.model_list import get_encoder_model_class


class PrefillItem(BaseModel):
    """A single prefill entry. Reused by ``/step`` and ``/step_auto_mixed``."""

    req_id: str
    prompt: List[int] = Field(default_factory=list)
    generation_config: Optional[Dict[str, Any]] = None
    is_prefill: bool = True

    class Config:
        extra = "ignore"


class PrefillRequest(BaseModel):
    """Internal engine prefill interface (used by ``DecodeExecutor.prefill``)."""

    prompt: List[int] = Field(..., min_length=1)
    request_id: Union[str, UUID]
    gen_config: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        extra = "forbid"


class StepRequest(BaseModel):
    """Schema for ``POST /step``."""

    is_decode: bool = False
    prefill_batch: Optional[List[PrefillItem]] = None

    class Config:
        extra = "ignore"


class MixedStepRequest(BaseModel):
    """Schema for ``POST /step_auto_mixed``."""

    prefill_batch: List[PrefillItem] = Field(default_factory=list)
    chunk_info_map: Dict[str, conlist(int, min_length=2, max_length=2)] = Field(
        default_factory=dict
    )

    class Config:
        extra = "ignore"

    @model_validator(mode="after")
    def _validate_chunks(self) -> "MixedStepRequest":
        for rid, (start, size) in self.chunk_info_map.items():
            if start < 0:
                raise ValueError(
                    f"chunk_info_map[{rid}]: chunk_start must be >= 0 (got {start})"
                )
            if size <= 0:
                raise ValueError(
                    f"chunk_info_map[{rid}]: chunk_size must be > 0 (got {size})"
                )
        return self


class ModelConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    modelId: str
    dataType: str = "bf16"
    kvCacheType: Optional[str] = None
    # Backend / cache fields default to None, meaning "use the framework
    # defaults" (DEFAULT_LLM_BACKENDS in pace.llm.configs).
    # This keeps the defaults defined in exactly one place.
    norm_backend: Optional[str] = None
    qkv_projection_backend: Optional[str] = None
    attention_backend: Optional[str] = None
    gated_deltanet_backend: Optional[str] = None
    out_projection_backend: Optional[str] = None
    mlp_backend: Optional[str] = None
    lm_head_backend: Optional[str] = None
    rope_backend: Optional[str] = None
    spec_config: Optional[Dict[str, Any]] = None
    kv_cache_memory_gb: Optional[float] = None
    generation_backend_config: Optional[GenerationBackendConfig] = None

    @field_validator("generation_backend_config", mode="before")
    @classmethod
    def _resolve_generation_backend_config(cls, value):
        if value is None:
            return None
        return resolve_generation_backend_config(value)


class ServerConfig(BaseModel):
    modelConfig: ModelConfig


def _is_encoder_arch(model_id: str) -> bool:
    """Return True if ``model_id`` maps to an encoder (embedding/classification)
    architecture served via :class:`EmbeddingModel` rather than a decoder LLM.

    Encoder models attend bidirectionally and have no KV cache, so the decode
    pipeline (prefill/decode queues, SlabPool cache) does not apply to them.
    """
    try:
        config = AutoConfig.from_pretrained(model_id)
        architectures = getattr(config, "architectures", None) or []
        if not architectures:
            return False
        model_class = get_encoder_model_class(architectures[0])
    except (ModuleNotFoundError, OSError, ValueError, IndexError):
        return False
    return isinstance(model_class, type) and issubclass(
        model_class, BaseModelForEmbedding
    )
