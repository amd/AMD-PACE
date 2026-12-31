# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from abc import ABC, abstractmethod
from typing import Dict, List

from torch import nn
from transformers import PretrainedConfig

from pace.llm.configs import OperatorConfig, WeightFormat
from pace.ops.base import BackendBase
from pace.utils.logging import PACE_LLM_ASSERT, PACE_LLM_DEBUG


class BaseModel(ABC, nn.Module):
    """
    Abstract base class for all models.

    Subclasses differ in what a forward pass means -- autoregressive against a
    KV cache (:class:`BaseModelForCausalLM`) or a single bidirectional pass
    over the whole sequence (:class:`BaseModelForEmbedding`) -- so `forward` is
    declared by those subclasses. Everything around it is the same for both
    families and lives here: config handling, checkpoint name mapping, and
    backend preprocessing.
    """

    rename_layers: Dict[str, str] = None

    def __init__(self, config: PretrainedConfig):

        super().__init__()
        PACE_LLM_ASSERT(
            isinstance(config, PretrainedConfig),
            f"Config should be an instance of PretrainedConfig., got {type(config)}",
        )
        self.config = config

    @classmethod
    def auto_weight_format(
        cls, config: PretrainedConfig, opconfig: OperatorConfig
    ) -> WeightFormat:
        """
        Weight format to run in when the model is loaded with dtype="auto".
        Models that can run a checkpoint's compact format override this; all
        others run dense BF16.

        Args:
            config: The checkpoint's HF config.
            opconfig: The finalized OperatorConfig the model is built with.

        Returns:
            WeightFormat: The format to build the model with.
        """
        return WeightFormat.DENSE

    def get_config(
        self,
    ) -> PretrainedConfig:
        """
        Returns the model configuration.

        Returns:
            PretrainedConfig: The model configuration.
        """
        return self.config

    @abstractmethod
    def load_weights(self, *args, **kwargs):
        pass

    def rename_fused_params(self, param_name: str) -> str:
        if not self.rename_layers:
            return param_name

        for old_name, new_name in self.rename_layers.items():
            if old_name in param_name:
                param_name = param_name.replace(old_name, new_name)

        return param_name

    def preprocess_weights(
        self,
    ):

        for _, module in self.named_modules():
            backend = getattr(module, "backend", None)
            if isinstance(backend, BackendBase):
                PACE_LLM_DEBUG(
                    f"Preprocessing module: {module.__class__.__name__} "
                    f"with backend: {backend.__class__.__name__}"
                )
                backend.preprocess(module)


class BaseModelForCausalLM(BaseModel):
    """
    Abstract base class for autoregressive (decoder) models.

    All such models should subclass this class and should implement
    the forward and load_weights methods.
    """

    target_map: Dict[str, List[str]] = None
    supports_eviction_rope: bool = False
    supports_selected_hidden_states: bool = False
    supports_embedding_residual: bool = False

    @abstractmethod
    def forward(self, input_ids, positions, kv_cache):
        """
        Forward pass for the model.

        Args:
            input_ids (torch.LongTensor): Only the new (unprocessed) token IDs.
                The caller is responsible for sending only tokens not yet in the
                KV cache. Shape: [batch_size, num_new_tokens].
            positions (torch.LongTensor): Absolute position indices for each token
                in input_ids. Computed by the caller from a num_computed_tokens
                counter. Shape: [batch_size, num_new_tokens].
            kv_cache: The key-value cache manager (KVCacheManager or list of them).

        Returns:
            ModelOutput: The model outputs containing logits.
        """
        pass
