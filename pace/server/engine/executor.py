# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Shared foundation for the one model an engine process serves.

Each engine process binds exactly one concrete executor after
``/config_server``: :class:`~pace.server.engine.decode_executor.DecodeExecutor`
(KV cache + decode queues) or
:class:`~pace.server.engine.encoder_executor.EncoderExecutor` (embedding /
classification). The base here carries only shared identity and the op-config
builder both families use at load time; neither decode-step nor encode-forward
APIs live on it.
"""

from typing import Any, Dict, Optional

from pace.llm.attention import AttentionBackendType
from pace.llm.configs import LLMOperatorType, OperatorConfig
from pace.llm.ops import LLMBackendType
from pace.server.engine.utils import ModelConfig
from pace.utils.logging import PACE_LLM_ASSERT


def normalize_encoder_key(key: str) -> str:
    """Canonical lookup form for a model name (case/whitespace insensitive)."""
    return str(key).strip().lower()


class ModelFamilyConflictError(RuntimeError):
    """Raised when /config_server asks a loaded engine to serve a different model."""


class Executor:
    """Base for the one model an engine process serves.

    Concrete subclasses are ``DecodeExecutor`` and ``EncoderExecutor``; each
    exposes only the APIs of its own family.
    """

    name: str = ""
    key: str = ""
    dtype_name: Optional[str] = None
    model_config: Any = None
    _tokenizer: Any = None

    @property
    def tokenizer(self):
        return self._tokenizer

    def describe(self) -> Dict[str, Any]:
        return {"key": self.key, "name": self.name}

    def shutdown(self) -> None:
        """Release engine resources. Overridden by families that hold any."""


def _resolve_llm_backend(field: str, value: str) -> LLMBackendType:
    """Resolve an op-config backend string to LLMBackendType, failing fast with
    the valid options on an unknown value."""
    key = value.upper()
    PACE_LLM_ASSERT(
        key in LLMBackendType.__members__,
        f"Invalid value '{value}' for '{field}'. "
        f"Valid backends: {list(LLMBackendType.__members__)}",
    )
    return LLMBackendType[key]


def _resolve_attention_backend(field: str, value: str) -> AttentionBackendType:
    """Resolve an op-config attention backend string to AttentionBackendType,
    failing fast with the valid options on an unknown value."""
    key = value.upper()
    PACE_LLM_ASSERT(
        key in AttentionBackendType.__members__,
        f"Invalid value '{value}' for '{field}'. "
        f"Valid attention backends: {list(AttentionBackendType.__members__)}",
    )
    return AttentionBackendType[key]


# Maps each LLM operator to its ModelConfig field and resolver. Used to build a
# partial OperatorConfig from only the backends the user explicitly set; unset
# operators (value is None) are filled from DEFAULT_LLM_BACKENDS by finalize().
_SERVER_BACKEND_FIELDS = {
    LLMOperatorType.Norm: ("norm_backend", _resolve_llm_backend),
    LLMOperatorType.QKVProjection: ("qkv_projection_backend", _resolve_llm_backend),
    LLMOperatorType.Attention: ("attention_backend", _resolve_attention_backend),
    LLMOperatorType.GatedDeltaNet: ("gated_deltanet_backend", _resolve_llm_backend),
    LLMOperatorType.OutProjection: ("out_projection_backend", _resolve_llm_backend),
    LLMOperatorType.MLP: ("mlp_backend", _resolve_llm_backend),
    LLMOperatorType.LMHead: ("lm_head_backend", _resolve_llm_backend),
    LLMOperatorType.RoPE: ("rope_backend", _resolve_llm_backend),
}


def build_operator_config(mConfig: ModelConfig) -> OperatorConfig:
    """Build an OperatorConfig from a ModelConfig, using only the backends that
    were explicitly set. Unset operators (field is None) are filled from
    DEFAULT_LLM_BACKENDS when the config is finalized downstream."""
    op_overrides = {}
    for op, (field, resolve) in _SERVER_BACKEND_FIELDS.items():
        value = getattr(mConfig, field)
        if value is not None:
            op_overrides[op] = resolve(field, value)
    return OperatorConfig(**op_overrides)
