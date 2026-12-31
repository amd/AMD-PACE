# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Process-global executor holder and the factory that binds one to a model.

Each engine process serves exactly one model. ``/config_server`` calls
:func:`configure_executor`, which builds a ``DecodeExecutor`` or
``EncoderExecutor`` once and keeps it; asking a loaded engine for any other
model or family raises :class:`ModelFamilyConflictError`.
"""

from typing import Optional

from pace.server.engine.decode_executor import (
    DecodeExecutor,
    inference_config_to_sampling_config,
    resolve_kv_cache_type,
)
from pace.server.engine.encoder_executor import EncoderExecutor
from pace.server.engine.executor import (
    Executor,
    ModelFamilyConflictError,
    build_operator_config,
    normalize_encoder_key,
)
from pace.server.engine.utils import ModelConfig, _is_encoder_arch
from pace.utils.logging import PACE_INFO

__all__ = [
    "Executor",
    "DecodeExecutor",
    "EncoderExecutor",
    "ModelFamilyConflictError",
    "build_operator_config",
    "resolve_kv_cache_type",
    "inference_config_to_sampling_config",
    "create_executor",
    "configure_executor",
    "get_executor",
    "set_executor",
    "reset_executor",
    "_is_encoder_arch",
]


_executor: Optional[Executor] = None


def get_executor() -> Optional[Executor]:
    """Return the executor this process is bound to, or None before config."""
    return _executor


def set_executor(executor: Optional[Executor]) -> None:
    """Bind (or clear) the process executor. Primarily a test seam."""
    global _executor
    _executor = executor


def reset_executor() -> None:
    set_executor(None)


def _build(mConfig: ModelConfig, wants_encoder: bool) -> Executor:
    if wants_encoder:
        return EncoderExecutor.load(mConfig)
    executor = DecodeExecutor()
    executor.load_model(mConfig)
    return executor


def create_executor(mConfig: ModelConfig) -> Executor:
    """Build the concrete executor for ``mConfig``'s model family."""
    return _build(mConfig, _is_encoder_arch(mConfig.modelId))


def configure_executor(mConfig: ModelConfig) -> Executor:
    """Bind this process to ``mConfig``'s model, or no-op if already resident.

    Raises :class:`ModelFamilyConflictError` when the engine already holds a
    different model or family: each engine process serves exactly one.
    """
    global _executor
    if _executor is not None:
        if _executor.key == normalize_encoder_key(mConfig.modelId):
            PACE_INFO("Model already loaded, skipping load.")
            return _executor
        raise ModelFamilyConflictError(
            f"This engine already serves model '{_executor.name}'; it cannot "
            f"load '{mConfig.modelId}'. Start another engine for it."
        )
    _executor = _build(mConfig, _is_encoder_arch(mConfig.modelId))
    return _executor
