# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import os
from typing import Any, Optional

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoConfig

from pace.llm.attention import KVCacheType, KVCacheManager
from pace.llm.attention.paged.utils import (
    build_paged_attention_metadata,
)
from pace.llm.configs import (
    SpecDecodeConfig,
    PardSpecDecodeConfig,
)
from pace.llm.models.hf_utils import resolve_model_path
from pace.llm.models.model_utils import init_model
from pace.llm.outputs import ModelOutput
from pace.llm.generation.validation import validate_model_inputs
from pace.ops.linear import Linear
from pace.utils.logging import PACE_LLM_INFO, PACE_LLM_ASSERT


@dataclass
class SpeculationOutput:
    """
    Output of the speculate step. Contains the extended input (original +
    speculated tokens).
    """

    extended_input: torch.Tensor


@dataclass
class VerificationOutput:
    """
    Output of the verify step. Contains the accepted tokens and
    instructions for the caller to adjust target model state.

    Attributes:
        accepted_tokens: Token IDs that passed verification.
        target_kv_cache_trim: Number of entries to remove from the target
            model's KV cache (0 means no removal needed).
    """

    accepted_tokens: torch.Tensor
    target_kv_cache_trim: int
    commit_data: Optional[object] = None


@dataclass
class SpeculativeRequestState:
    kv_cache_manager: Any
    num_computed_tokens: torch.Tensor
    data: Optional[torch.Tensor] = None


class SpeculativeDecoder(ABC):
    """
    Abstract base class for speculative decoding algorithms.

    Subclasses implement a specific speculation strategy (e.g. draft-model
    based, Medusa heads, lookahead, etc.).

    A single decoder instance owns the draft model. Per-request cache and
    position state is supplied explicitly by the generation backend.
    """

    supports_mixed_batch = False
    supports_prefix_cache = True
    speculates_during_prefill = True
    requires_target_hidden_states = False

    @property
    @abstractmethod
    def num_speculative_tokens(self) -> int:
        """Number of speculative tokens generated per step."""
        ...

    @property
    @abstractmethod
    def max_position_embeddings(self) -> int:
        """Largest context the draft model can index."""
        ...

    @property
    def target_hidden_layers(self) -> Optional[list[int]]:
        return None

    def validate_target_model(self, target_config) -> None:
        pass

    def reserve_draft_pool(self, kv_cache_type: KVCacheType) -> None:
        pass

    def commit(
        self,
        state: SpeculativeRequestState,
        verification: VerificationOutput,
        keep_count: int,
    ) -> None:
        pass

    @abstractmethod
    def prepare_draft_batch(
        self,
        max_seq_length: int,
        kv_cache_type: KVCacheType,
        batch_size: int,
    ) -> None: ...

    @abstractmethod
    def create_request_state(
        self,
        max_seq_length: int,
        kv_cache_type: KVCacheType,
        device: torch.device,
    ) -> SpeculativeRequestState: ...

    @abstractmethod
    def release_request_state(self, state: SpeculativeRequestState) -> None: ...

    @abstractmethod
    def prefill_request(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        state: SpeculativeRequestState,
        target_hidden_states: Optional[torch.Tensor] = None,
    ) -> None: ...

    @abstractmethod
    def speculate_request(
        self,
        model_input: torch.Tensor,
        state: SpeculativeRequestState,
        initial_positions: Optional[torch.Tensor] = None,
    ) -> SpeculationOutput: ...

    @abstractmethod
    def verify_request(
        self,
        sampled_tokens: torch.Tensor,
        speculated_input: torch.Tensor,
        state: SpeculativeRequestState,
        target_hidden_states: Optional[torch.Tensor] = None,
    ) -> VerificationOutput: ...


# ---------------------------------------------------------------------------
# PARD (PARallel Draft) speculative decoding
# ---------------------------------------------------------------------------


class PardSpeculativeDecoder(SpeculativeDecoder):
    """
    Speculative decoder using the PARD (PARallel Draft) algorithm.

    Initialised **once** (loads the draft model).  Per-sequence state
    (draft KV cache, position counter) is created externally and passed
    in via ``speculate()`` / ``verify()`` / ``draft_prefill()``.

    Args:
        config: PARD-specific configuration.
        dtype: Torch dtype for the draft model.
        opconfig: Operator configuration for the draft model.
    """

    supports_mixed_batch = True

    def __init__(
        self,
        config: PardSpecDecodeConfig,
        dtype: torch.dtype = torch.bfloat16,
        opconfig=None,
        cache_type=None,
        model_path=None,
    ):
        from pace.llm.configs import OperatorConfig

        self.config = config
        self._use_paged = cache_type == KVCacheType.PAGED
        self.model_path = (
            model_path
            if model_path is not None
            else resolve_model_path(config.model_name_or_path)
        )
        validate_model_inputs(self.model_path, None, dtype)

        if opconfig is None:
            opconfig = OperatorConfig().finalize(cache_type=cache_type)
        elif not getattr(opconfig, "_finalized", False):
            opconfig = opconfig.finalize(cache_type=cache_type)
        self._opconfig = opconfig
        self.model = init_model(self.model_path, dtype=dtype, opconfig=opconfig)

        self.config.pard_token = getattr(
            self.model.config, "pard_token", self.config.pard_token
        )
        PACE_LLM_ASSERT(
            self.config.pard_token is not None,
            "PARD token must be set either in the model config or in the "
            "speculative decode config (pard_token). Cannot initialise "
            "PardSpeculativeDecoder without it.",
        )
        self._pard_token_list = [self.config.pard_token for _ in range(32)]
        self._draft_size = self.config.num_speculative_tokens

        self._draft_cache_backend = None

        PACE_LLM_INFO(f"PARD speculative decoder loaded, config: {self.config}")

    @property
    def num_speculative_tokens(self) -> int:
        return self._draft_size

    @property
    def max_position_embeddings(self) -> int:
        return self.model.config.max_position_embeddings

    @property
    def _draft_block_size(self) -> int:
        return getattr(self.model.config, "block_size", 16)

    def create_request_state(
        self,
        max_seq_length: int,
        kv_cache_type: KVCacheType,
        device: torch.device,
    ) -> SpeculativeRequestState:
        kv_cache = self.create_draft_kv_cache(max_seq_length, kv_cache_type)
        try:
            counter = torch.zeros(1, dtype=torch.long, device=device)
        except Exception:
            self.remove_draft_context(kv_cache)
            raise
        return SpeculativeRequestState(
            kv_cache_manager=kv_cache,
            num_computed_tokens=counter,
        )

    def release_request_state(self, state: SpeculativeRequestState) -> None:
        self.remove_draft_context(state.kv_cache_manager)

    def prefill_request(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        state: SpeculativeRequestState,
        target_hidden_states: Optional[torch.Tensor] = None,
    ) -> None:
        pending_data = self.draft_prefill(
            input_ids,
            positions,
            state.kv_cache_manager,
            target_hidden_states=target_hidden_states,
            request_data=state.data,
            draft_num_computed=state.num_computed_tokens,
        )
        state.num_computed_tokens += input_ids.shape[-1]
        if pending_data is not None:
            state.data = pending_data

    def speculate_request(
        self,
        model_input: torch.Tensor,
        state: SpeculativeRequestState,
        initial_positions: Optional[torch.Tensor] = None,
    ) -> SpeculationOutput:
        return self.speculate(
            model_input,
            state.kv_cache_manager,
            state.num_computed_tokens,
            initial_positions=initial_positions,
            request_data=state.data,
        )

    def verify_request(
        self,
        sampled_tokens: torch.Tensor,
        speculated_input: torch.Tensor,
        state: SpeculativeRequestState,
        target_hidden_states: Optional[torch.Tensor] = None,
    ) -> VerificationOutput:
        return self.verify(
            sampled_tokens,
            speculated_input,
            state.kv_cache_manager,
            state.num_computed_tokens,
            target_hidden_states=target_hidden_states,
        )

    def prepare_draft_batch(
        self,
        max_seq_length: int,
        kv_cache_type: KVCacheType,
        batch_size: int,
    ) -> None:
        draft_max = max_seq_length + self._draft_size * 2

        self._ensure_draft_cache_backend(kv_cache_type)
        self._draft_cache_backend.prepare_batch(draft_max, batch_size)

    def _ensure_draft_cache_backend(self, kv_cache_type: KVCacheType):
        if self._draft_cache_backend is not None:
            return self._draft_cache_backend
        from pace.llm.attention import create_cache

        cache_kwargs = {"dtype": next(self.model.parameters()).dtype}
        if self.config.draft_kv_cache_memory_gb is not None:
            cache_kwargs["kv_cache_memory_gb"] = self.config.draft_kv_cache_memory_gb
        if kv_cache_type == KVCacheType.PAGED:
            cache_kwargs["block_size"] = self._draft_block_size
        self._draft_cache_backend = create_cache(
            kv_cache_type,
            model_config=self.model.config,
            **cache_kwargs,
        )
        return self._draft_cache_backend

    def reserve_draft_pool(self, kv_cache_type: KVCacheType) -> None:
        backend = self._ensure_draft_cache_backend(kv_cache_type)
        reserve = getattr(backend, "reserve_pool", None)
        if reserve is not None:
            reserve()

    def create_draft_kv_cache(
        self,
        max_seq_length: int,
        kv_cache_type: KVCacheType,
    ):
        # 2x draft_size headroom: draft_size for speculated tokens plus
        # draft_size buffer for edge cases where accepted tokens exceed one round.
        draft_max = max_seq_length + self._draft_size * 2

        self.prepare_draft_batch(max_seq_length, kv_cache_type, 1)
        return self._draft_cache_backend.create_context(
            self.model.config,
            draft_max,
            batch_size=1,
        )

    def remove_draft_context(self, context) -> None:
        """Release a draft KV cache context (used by server cleanup)."""
        if self._draft_cache_backend is not None:
            self._draft_cache_backend.remove_context(context)

    def _prefill_embedding_residual(
        self,
        target_hidden_states: Optional[torch.Tensor],
        request_data,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        return None, None

    def _speculation_embedding_residual(
        self,
        model_input: torch.Tensor,
        pard_input: torch.Tensor,
        request_data,
    ) -> Optional[torch.Tensor]:
        return None

    def _verification_commit_data(
        self,
        target_hidden_states: Optional[torch.Tensor],
        keep_count: int,
    ) -> Optional[torch.Tensor]:
        return None

    def draft_prefill(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        draft_kv_cache: KVCacheManager,
        target_hidden_states: Optional[torch.Tensor] = None,
        request_data=None,
        draft_num_computed: Optional[torch.Tensor] = None,
    ):
        """Run draft model forward on full prompt (KV warm-up, no sampling)."""
        paged_attn_metadata = None
        if self._use_paged:
            draft_dtype = next(self.model.parameters()).dtype
            block_size = self._draft_block_size
            paged_attn_metadata = build_paged_attention_metadata(
                draft_kv_cache,
                self.model.config,
                torch.tensor([input_ids.shape[-1]], dtype=torch.long),
                draft_dtype,
                block_size,
                past_lengths=draft_num_computed,
            )
        pa_kwargs = (
            {"paged_attn_metadata": paged_attn_metadata}
            if paged_attn_metadata is not None
            else {}
        )
        embedding_residual, pending_features = self._prefill_embedding_residual(
            target_hidden_states,
            request_data,
        )
        if embedding_residual is not None:
            pa_kwargs["embedding_residual"] = embedding_residual
        self.model(input_ids, positions, kv_cache=draft_kv_cache, **pa_kwargs)
        return pending_features

    def prepare_draft_input(self, model_input: torch.Tensor) -> torch.Tensor:
        """Append PARD padding tokens to the last generated token."""
        unused_tokenids = torch.tensor([self._pard_token_list])[
            :, : self._draft_size - 1
        ]
        return torch.cat([model_input, unused_tokenids], dim=-1)

    def speculate(
        self,
        model_input: torch.Tensor,
        draft_kv_cache: KVCacheManager,
        draft_num_computed: torch.Tensor,
        initial_positions: Optional[torch.Tensor] = None,
        request_data=None,
    ) -> SpeculationOutput:
        kv_cache = draft_kv_cache
        num_computed = draft_num_computed

        pard_input = self.prepare_draft_input(model_input)
        embedding_residual = self._speculation_embedding_residual(
            model_input,
            pard_input,
            request_data,
        )

        spec_count = pard_input.shape[-1] - model_input.shape[-1]
        if initial_positions is not None:
            # Prefill path: use padding-aware positions for the prompt tokens so
            # _compute_pad_lens inside the attention backend correctly detects
            # leading padding and masks those positions.  Sequential positions
            # ([0, 1, ..., prompt_len-1]) would make pad_len appear to be zero,
            # causing the draft model to attend to garbage pad tokens and
            # producing wrong speculated tokens and corrupting num_computed
            # for every subsequent decode step.
            actual_lengths = initial_positions[:, -1:] + 1  # [B, 1]
            spec_pos = actual_lengths + torch.arange(spec_count, dtype=torch.long)
            pard_positions = torch.cat([initial_positions, spec_pos], dim=-1)
            num_computed_delta = actual_lengths.squeeze(1) + spec_count
        else:
            pard_positions = self._compute_positions(pard_input.shape[-1], num_computed)
            num_computed_delta = pard_input.shape[-1]

        draft_paged_meta = None
        if getattr(self, "_use_paged", False):
            if initial_positions is not None:
                # Prefill with left-padding: pack the input to strip pad
                # tokens so the paged metadata query lengths reflect real
                # token counts, matching packed native prefill.
                per_seq_lengths = num_computed_delta
                packed_tokens = []
                packed_positions = []
                for i in range(pard_input.shape[0]):
                    seq_len_i = int(per_seq_lengths[i].item())
                    packed_tokens.append(pard_input[i, -seq_len_i:])
                    packed_positions.append(
                        torch.arange(
                            seq_len_i, dtype=torch.long, device=pard_input.device
                        )
                    )
                pard_input = torch.cat(packed_tokens).unsqueeze(0)
                pard_positions = torch.cat(packed_positions).unsqueeze(0)
                draft_query_len = per_seq_lengths
                draft_past = None
            else:
                draft_query_len = torch.tensor([pard_input.shape[-1]], dtype=torch.long)
                draft_past = torch.tensor(
                    [int(num_computed[0].item())], dtype=torch.long
                )
            draft_dtype = next(self.model.parameters()).dtype
            draft_block_size = self._draft_block_size
            draft_paged_meta = build_paged_attention_metadata(
                kv_cache,
                self.model.config,
                draft_query_len,
                draft_dtype,
                draft_block_size,
                past_lengths=draft_past,
            )

        pa_kwargs = (
            {"paged_attn_metadata": draft_paged_meta}
            if draft_paged_meta is not None
            else {}
        )
        if embedding_residual is not None:
            pa_kwargs["embedding_residual"] = embedding_residual
        speculated_output: ModelOutput = self.model(
            pard_input, pard_positions, kv_cache=kv_cache, **pa_kwargs
        )

        num_computed += num_computed_delta

        speculated_tokens = speculated_output.logits[:, -self._draft_size :].argmax(
            dim=-1
        )

        extended_input = torch.cat([model_input, speculated_tokens], dim=-1)
        return SpeculationOutput(extended_input=extended_input)

    def verify(
        self,
        sampled_tokens: torch.Tensor,
        speculated_input: torch.Tensor,
        draft_kv_cache: KVCacheManager,
        draft_num_computed: torch.Tensor,
        target_hidden_states: Optional[torch.Tensor] = None,
    ) -> VerificationOutput:
        kv_cache = draft_kv_cache
        num_computed = draft_num_computed

        PACE_LLM_ASSERT(
            sampled_tokens.dim() == 2,
            f"sampled_tokens must be 2D (batch, seq), got {sampled_tokens.dim()}D",
        )
        PACE_LLM_ASSERT(
            sampled_tokens.shape[1] >= self._draft_size + 1,
            f"sampled_tokens must have at least draft_size+1={self._draft_size + 1} "
            f"tokens (draft verification + bonus), got {sampled_tokens.shape[1]}",
        )

        speculated_tokens = speculated_input[:, -self._draft_size :]

        check_len = self._draft_size
        matches = sampled_tokens[0, :check_len] == speculated_tokens[0, :check_len]
        num_accepted = matches.long().cumprod(0).sum().item()

        # Accepted draft tokens + target model's token at the rejection point
        keep_token_ids = sampled_tokens[:, : num_accepted + 1]

        remove_count = self._draft_size - keep_token_ids.shape[1]
        target_kv_cache_trim = remove_count + 1

        # Clean up draft KV cache (in-place on the passed-in cache)
        kv_cache.remove_cache(self._draft_size - 1)
        num_computed -= self._draft_size - 1
        commit_data = self._verification_commit_data(
            target_hidden_states,
            keep_token_ids.shape[1],
        )

        return VerificationOutput(
            accepted_tokens=keep_token_ids,
            target_kv_cache_trim=target_kv_cache_trim,
            commit_data=commit_data,
        )

    @staticmethod
    def _compute_positions(num_tokens: int, num_computed: torch.Tensor) -> torch.Tensor:
        offsets = torch.arange(num_tokens, dtype=torch.long)
        return num_computed.unsqueeze(1) + offsets.unsqueeze(0)


class Pard2SpeculativeDecoder(PardSpeculativeDecoder):
    supports_prefix_cache = False
    speculates_during_prefill = False
    requires_target_hidden_states = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        model_is_pard2 = bool(
            getattr(self.model.config, "pard2", False)
            or getattr(self.model.config, "spd_type", None) == "pard2"
        )
        PACE_LLM_ASSERT(
            model_is_pard2,
            "Dependent PARD2 mode requires a PARD2 draft checkpoint.",
        )
        PACE_LLM_ASSERT(
            getattr(self.model, "supports_embedding_residual", False),
            "PARD2 draft model must support embedding residual injection.",
        )
        dtype = next(self.model.parameters()).dtype
        self._init_projection(dtype)

    def _resolve_warp_path(self) -> str:
        local_path = os.path.join(self.model_path, "warp_model.bin")
        if os.path.exists(local_path):
            return local_path
        if os.path.isdir(self.config.model_name_or_path):
            raise FileNotFoundError(f"Missing PARD2 projection: {local_path}")
        revision = None
        model_path = os.path.realpath(self.model_path)
        snapshot_marker = f"{os.sep}snapshots{os.sep}"
        if snapshot_marker in model_path:
            revision = model_path.split(snapshot_marker, 1)[1].split(os.sep, 1)[0]
        return hf_hub_download(
            repo_id=self.config.model_name_or_path,
            filename="warp_model.bin",
            revision=revision,
        )

    def _init_projection(self, dtype: torch.dtype) -> None:
        layers = getattr(self.model.config, "pard2_target_layers", None)
        PACE_LLM_ASSERT(
            layers is not None and len(layers) > 0,
            "PARD2 draft config must define pard2_target_layers.",
        )
        self._target_hidden_layers = [int(layer) for layer in layers]
        self._target_dim = int(
            getattr(
                self.model.config,
                "pard2_target_dim",
                getattr(self.model.config, "pard_target_dim", 0),
            )
        )
        PACE_LLM_ASSERT(
            self._target_dim > 0,
            "PARD2 draft config must define a positive pard2_target_dim.",
        )
        # Published PARD2 checkpoints set pard2_scale=0.02; keep that as the final fallback.
        self._target_projection_scale = float(
            getattr(
                self.model.config,
                "pard2_scale",
                getattr(
                    self.model.config,
                    "pard_scale",
                    getattr(self.model.config, "feat_scale", 0.02),
                ),
            )
        )
        PACE_LLM_ASSERT(
            math.isfinite(self._target_projection_scale),
            "PARD2 projection scale must be finite.",
        )
        projection_uses_bias = bool(
            getattr(
                self.model.config,
                "pard2_proj_bias",
                getattr(self.model.config, "proj_bias", False),
            )
        )
        warp_path = self._resolve_warp_path()
        expected_elements = self.model.config.hidden_size * self._target_dim + (
            self.model.config.hidden_size if projection_uses_bias else 0
        )
        PACE_LLM_ASSERT(
            os.path.getsize(warp_path) <= expected_elements * 4 + 1024**2,
            "warp_model.bin is larger than the configured projection.",
        )
        state = torch.load(
            warp_path,
            map_location="cpu",
            weights_only=True,
        )
        PACE_LLM_ASSERT(
            set(state).issubset({"target_proj.weight", "target_proj.bias"}),
            "warp_model.bin contains unsupported tensors.",
        )
        weight = state.get("target_proj.weight")
        bias = state.get("target_proj.bias")
        PACE_LLM_ASSERT(weight is not None, "warp_model.bin has no target_proj.weight.")
        PACE_LLM_ASSERT(
            weight.layout == torch.strided
            and weight.is_floating_point()
            and torch.isfinite(weight).all().item(),
            "target_proj.weight must be a dense finite floating-point tensor.",
        )
        PACE_LLM_ASSERT(
            projection_uses_bias == (bias is not None),
            "target_proj.bias does not match pard2_proj_bias.",
        )
        expected_shape = (self.model.config.hidden_size, self._target_dim)
        PACE_LLM_ASSERT(
            tuple(weight.shape) == expected_shape,
            f"target_proj.weight must have shape {expected_shape}, got {weight.shape}.",
        )
        if bias is not None:
            PACE_LLM_ASSERT(
                tuple(bias.shape) == (self.model.config.hidden_size,)
                and bias.layout == torch.strided
                and bias.is_floating_point()
                and torch.isfinite(bias).all().item(),
                "target_proj.bias must match draft hidden size and be finite.",
            )
        # Reuse OutProjection so TPP packing/preprocess apply
        projection = Linear(
            self._target_dim,
            self.model.config.hidden_size,
            bias=bias is not None,
            dtype=dtype,
            backend_impl=self._opconfig.out_projection,
        )
        projection.weight.data.copy_(weight.to(dtype=dtype))
        if bias is not None:
            projection.bias.data.copy_(bias.to(dtype=dtype))
        if projection.backend is not None:
            projection.backend.preprocess(projection)
        self._target_projection = projection

    @property
    def target_hidden_layers(self) -> list[int]:
        return self._target_hidden_layers

    def validate_target_model(self, target_model) -> None:
        PACE_LLM_ASSERT(
            getattr(target_model, "supports_selected_hidden_states", False),
            "PARD2 target model must support selected hidden-state extraction.",
        )
        target_config = target_model.config
        PACE_LLM_ASSERT(
            self.max_position_embeddings >= target_config.max_position_embeddings,
            "Dependent PARD2 draft context "
            f"({self.max_position_embeddings}) must cover the target context "
            f"({target_config.max_position_embeddings}).",
        )
        PACE_LLM_ASSERT(
            target_config.vocab_size == self.model.config.vocab_size,
            "PARD2 target and draft vocabulary sizes must match.",
        )
        num_states = target_config.num_hidden_layers + 1
        normalized_layers = [
            layer if layer >= 0 else num_states + layer
            for layer in self._target_hidden_layers
        ]
        PACE_LLM_ASSERT(
            len(set(normalized_layers)) == len(normalized_layers)
            and all(0 <= layer < num_states for layer in normalized_layers),
            "PARD2 target layers must be unique valid hidden-state indices.",
        )
        expected_dim = target_config.hidden_size * len(self._target_hidden_layers)
        PACE_LLM_ASSERT(
            expected_dim == self._target_dim,
            f"PARD2 target feature size must be {self._target_dim}, got {expected_dim}.",
        )

    def _project_target_features(self, features: torch.Tensor) -> torch.Tensor:
        return (
            self._target_projection(features.contiguous())
            * self._target_projection_scale
        )

    def _prefill_embedding_residual(
        self,
        target_hidden_states: Optional[torch.Tensor],
        request_data,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        PACE_LLM_ASSERT(
            target_hidden_states is not None,
            "Dependent PARD2 draft prefill requires target hidden states.",
        )
        if request_data is None:
            first_feature = self._project_target_features(
                torch.zeros_like(target_hidden_states[:, :1])
            )
        else:
            first_feature = request_data[:, -1:]
        projected = self._project_target_features(target_hidden_states)
        embedding_residual = torch.cat([first_feature, projected[:, :-1]], dim=1)
        # A view would keep the whole prompt's projection alive in state.data.
        return embedding_residual, projected[:, -1:].clone()

    def _speculation_embedding_residual(
        self,
        model_input: torch.Tensor,
        pard_input: torch.Tensor,
        request_data,
    ) -> torch.Tensor:
        PACE_LLM_ASSERT(
            request_data is not None,
            "Dependent PARD2 speculation requires target features.",
        )
        PACE_LLM_ASSERT(
            request_data.shape[:2] == model_input.shape,
            "PARD2 target features must align with draft input tokens.",
        )
        num_padding_tokens = pard_input.shape[-1] - model_input.shape[-1]
        return torch.cat(
            [
                request_data,
                request_data[:, -1:].expand(-1, num_padding_tokens, -1),
            ],
            dim=1,
        )

    def _verification_commit_data(
        self,
        target_hidden_states: Optional[torch.Tensor],
        keep_count: int,
    ) -> torch.Tensor:
        PACE_LLM_ASSERT(
            target_hidden_states is not None,
            "Dependent PARD2 verification requires target hidden states.",
        )
        return self._project_target_features(target_hidden_states[:, :keep_count])

    def commit(
        self,
        state: SpeculativeRequestState,
        verification: VerificationOutput,
        keep_count: int,
    ) -> None:
        if verification.commit_data is not None:
            state.data = verification.commit_data[:, :keep_count]


# Factory
def create_speculative_decoder(
    config: SpecDecodeConfig,
    dtype: torch.dtype = torch.bfloat16,
    opconfig=None,
    cache_type=None,
) -> SpeculativeDecoder:
    """Create a :class:`SpeculativeDecoder` from a config object."""
    if isinstance(config, PardSpecDecodeConfig):
        mode = config.pard2_mode
        PACE_LLM_ASSERT(
            mode in {"auto", "independent", "dependent"},
            "pard2_mode must be 'auto', 'independent', or 'dependent'.",
        )
        decoder_class = PardSpeculativeDecoder
        model_path = None
        if mode != "independent":
            model_path = resolve_model_path(config.model_name_or_path)
            model_config = AutoConfig.from_pretrained(model_path)
            model_is_pard2 = bool(
                getattr(model_config, "pard2", False)
                or getattr(model_config, "spd_type", None) == "pard2"
            )
            if mode == "dependent":
                PACE_LLM_ASSERT(
                    model_is_pard2,
                    "Dependent PARD2 mode requires a PARD2 draft checkpoint.",
                )
            if model_is_pard2:
                decoder_class = Pard2SpeculativeDecoder
        return decoder_class(
            config=config,
            dtype=dtype,
            opconfig=opconfig,
            cache_type=cache_type,
            model_path=model_path,
        )
    raise ValueError(
        f"Unknown speculative decoding config type: {type(config).__name__}. "
        "Expected a subclass of SpecDecodeConfig with a registered decoder."
    )
