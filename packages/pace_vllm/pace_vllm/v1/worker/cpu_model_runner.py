# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""PaceModelRunner: vLLM v1 CPU model runner subclass.

Owns the slab-backed KV state. vLLM receives zero-sized placeholders for
attention layers (real K/V lives in `SlabPool`) while it allocates native
Mamba / linear-attention state. `initialize_kv_cache` builds the `PaceKVCache`
and populates the attention backend's layer registry; MRV2 request hooks fan
out create / remove / reset events to the slab.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, contextmanager, nullcontext
import threading
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.cpu.model_runner import CPUModelRunner
from vllm.v1.worker.gpu import model_runner as gpu_model_runner
from vllm.v1.worker.gpu.attn_utils import (
    bind_kv_caches,
    get_shared_kv_cache_layers,
)
from vllm.v1.worker.utils import KVBlockZeroer, allocate_kv_cache

from pace_vllm.v1.attention.layer_registry import (
    clear_layer_registry,
    register_layer,
    set_current_kv_cache,
)
from pace_vllm.v1.kv_cache import PaceKVCache, is_slab_attention_spec

if TYPE_CHECKING:  # pragma: no cover
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger("pace_vllm.v1.worker.cpu_model_runner")

_KV_INIT_LOCK = threading.RLock()
_KV_INIT_STATE = threading.local()
_NATIVE_INIT_KV_CACHE: Callable[..., dict[str, Any]] | None = None


def _attention_layer_names(kv_cache_config: KVCacheConfig) -> set[str]:
    """Layers whose KV is a zero-sized placeholder because SlabPool owns it.

    Encoder-only and cross-attention stay out of this set so
    ``allocate_kv_cache`` keeps vLLM's native tensors for them.
    """
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    attention_layers: set[str] = set()
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            layer_specs = tuple(spec.kv_cache_specs.values())
            if layer_specs and all(
                is_slab_attention_spec(layer_spec) for layer_spec in layer_specs
            ):
                attention_layers.update(group.layer_names)
            else:
                attention_layers.update(
                    name
                    for name, layer_spec in spec.kv_cache_specs.items()
                    if is_slab_attention_spec(layer_spec)
                )
        elif is_slab_attention_spec(spec):
            attention_layers.update(group.layer_names)
    return attention_layers


def _pace_init_kv_cache(
    forward_context: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    kernel_block_sizes: list[int],
    vllm_config: VllmConfig,
    kv_cache_allocation_context: AbstractContextManager | None = None,
    *,
    block_tables=None,
    attn_groups: Iterable = (),
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> dict[str, Any]:
    if vllm_config.attention_config.hisparse_config is not None:
        raise NotImplementedError("pace-vllm does not support HiSparse KV cache.")
    if allocate is not None:
        raise NotImplementedError(
            "pace-vllm does not support extensible or custom KV allocation."
        )

    attention_layers = _attention_layer_names(kv_cache_config)
    all_layers = {
        layer_name
        for group in kv_cache_config.kv_cache_groups
        for layer_name in group.layer_names
    }
    kv_caches: dict[str, torch.Tensor] = {}
    if all_layers - attention_layers:
        allocation_context = kv_cache_allocation_context or nullcontext()
        with allocation_context:
            kv_caches = allocate_kv_cache(
                kv_cache_config,
                device,
                vllm_config.cache_config.get_resolved_kv_cache_layout(),
                kernel_block_sizes,
            )

    for layer_name in attention_layers:
        kv_caches[layer_name] = torch.empty(0, dtype=torch.int8, device=device)

    bound = bind_kv_caches(
        kv_caches,
        forward_context,
        kv_cache_config,
        vllm_config,
        attn_groups,
    )
    logger.info(
        "pace-vllm: bound %d zero-sized KV placeholders (slab owns attention KV).",
        len(attention_layers),
    )
    return bound


def _dispatch_init_kv_cache(*args, **kwargs):
    pace_initializer = getattr(_KV_INIT_STATE, "pace_initializer", None)
    if pace_initializer is not None:
        return pace_initializer(*args, **kwargs)
    if _NATIVE_INIT_KV_CACHE is None:
        raise RuntimeError("pace-vllm KV initializer dispatcher is not installed.")
    return _NATIVE_INIT_KV_CACHE(*args, **kwargs)


@contextmanager
def _install_pace_kv_initializer():
    global _NATIVE_INIT_KV_CACHE
    with _KV_INIT_LOCK:
        current = gpu_model_runner.init_kv_cache
        owns_replacement = current is not _dispatch_init_kv_cache
        if owns_replacement:
            _NATIVE_INIT_KV_CACHE = current
            gpu_model_runner.init_kv_cache = _dispatch_init_kv_cache
        previous = getattr(_KV_INIT_STATE, "pace_initializer", None)
        _KV_INIT_STATE.pace_initializer = _pace_init_kv_cache
        try:
            yield
        finally:
            if previous is None:
                del _KV_INIT_STATE.pace_initializer
            else:
                _KV_INIT_STATE.pace_initializer = previous
            if owns_replacement:
                gpu_model_runner.init_kv_cache = current


class PaceModelRunner(CPUModelRunner):
    """PACE-aware CPU model runner."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        self.pace_kv_cache: PaceKVCache | None = None
        self._pace_connector = None
        self._pace_active_req_ids: tuple[str, ...] | None = None
        self._pace_real_batch_active = False
        self._pace_sample_req_ids: tuple[str, ...] | None = None
        logger.info("pace-vllm: PaceModelRunner active.")

    def _init_kv_zero_meta(self) -> None:
        """Install the no-op zeroer required by vLLM's request update path.

        Attention KV lives in SlabPool, so its zero-sized placeholders must
        not be inspected by KVBlockZeroer. Native zeroing already excludes
        Mamba state, making an empty zeroer correct for hybrid models too.
        """
        self.kv_block_zeroer = KVBlockZeroer(
            self.device,
            attn_groups_iter=(),
            kernel_block_sizes=[],
            static_forward_context={},
            num_blocks=self.kv_cache_config.num_blocks,
        )

    def load_model(self, *args, **kwargs) -> None:
        super().load_model(*args, **kwargs)

        # Encoder models (BERT/bge, ModernBERT/mmBERT) use plain
        # torch.nn.LayerNorm, which has no CustomOp OOT hook; the swap routes
        # those through torch.ops.pace.layernorm. Auto-enable it for pooling /
        # encoder models (where it is the intended target and a safe bf16 win)
        # while leaving decoder LLMs -- including OPT/GPT-J/Phi, which also use
        # torch.nn.LayerNorm -- off by default (the bf16 kernel would change
        # their numerics). PACE_VLLM_ACCELERATE_LAYERNORM overrides either way.
        from pace_vllm._env import env_flag
        from pace_vllm.model_executor.layers.layernorm import (
            _PACE_LAYERNORM_ENV,
            replace_layernorms,
        )

        if self.model is not None:
            is_pooling = getattr(self.model_config, "runner_type", None) == "pooling"
            if env_flag(_PACE_LAYERNORM_ENV, default=is_pooling):
                swapped = replace_layernorms(self.model)
                if swapped:
                    logger.info(
                        "pace-vllm: accelerated %d LayerNorm(s) (pooling_model=%s).",
                        swapped,
                        is_pooling,
                    )

    @staticmethod
    def _has_slab_serviceable_groups(kv_cache_config: KVCacheConfig) -> bool:
        """True when any KV-cache group needs a SlabPool (causal decode).

        Encoder-only and cross-attention groups are not serviceable: the
        platform sends them to vLLM's native CPU backend, and their KV must
        not be replaced by a slab.
        """
        from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

        for group in kv_cache_config.kv_cache_groups:
            raw = group.kv_cache_spec
            if isinstance(raw, UniformTypeKVCacheSpecs):
                if any(is_slab_attention_spec(s) for s in raw.kv_cache_specs.values()):
                    return True
            elif is_slab_attention_spec(raw):
                return True
        return False

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager | None = None,
        extensible: bool = False,
    ) -> None:
        if extensible:
            raise NotImplementedError("pace-vllm does not support extensible KV cache.")
        # Install the placeholder allocator only when some group is slab-backed.
        # Doing it unconditionally runs before the skip below and would bind
        # zero-sized tensors for encoder-only and cross-attention layers.
        slab_groups = self._has_slab_serviceable_groups(kv_cache_config)
        init_ctx = _install_pace_kv_initializer() if slab_groups else nullcontext()
        with init_ctx:
            super().initialize_kv_cache(
                kv_cache_config,
                is_profiling,
                kv_cache_allocation_context=kv_cache_allocation_context,
                extensible=False,
            )

        if is_profiling:
            return

        # No causal-decode group: encoder-only, cross-attention, or non-attention
        # state. Leave pace_kv_cache=None so PaceAttentionImpl is never engaged.
        if not slab_groups:
            self.pace_kv_cache = None
            logger.info(
                "pace-vllm: no SlabPool-serviceable KV groups; skipping "
                "PaceKVCache. Native CPU allocation is used for encoder-only, "
                "cross-attention, and non-attention groups."
            )
            return

        clear_layer_registry()
        shared_kv_cache_layers = get_shared_kv_cache_layers(self.vllm_config)
        self.pace_kv_cache = PaceKVCache.from_kv_cache_config(
            self.kv_cache_config,
            self.vllm_config,
            shared_kv_cache_layers=shared_kv_cache_layers,
        )
        self.pace_kv_cache.set_owner(self)
        set_current_kv_cache(self.pace_kv_cache)

        for name in self.pace_kv_cache.layer_names:
            pool = self.pace_kv_cache.pool_for_layer(
                self.pace_kv_cache.layer_idx_of(name)
            )
            register_layer(name, self.pace_kv_cache, pool)

        # KV-sharing followers alias the target's pool so
        # `lookup_layer(follower)` returns the shared SlabPool. The
        # factory excluded followers from per-pool allocation.
        for follower, target in shared_kv_cache_layers.items():
            # Hybrid models may declare KV-sharing among non-attention
            # layers (Mamba/SSM groups) that SlabPool doesn't service;
            # the factory's existing raises cover the cases that should
            # fail loud (attention follower targeting an unknown layer).
            if target not in self.pace_kv_cache.layer_names:
                continue
            target_pool = self.pace_kv_cache.pool_for_layer(
                self.pace_kv_cache.layer_idx_of(target)
            )
            register_layer(follower, self.pace_kv_cache, target_pool)

        kv_transfer_config = self.vllm_config.kv_transfer_config
        expects_pace_connector = (
            kv_transfer_config is not None
            and kv_transfer_config.kv_connector == "PaceSlabConnector"
        )
        if expects_pace_connector and not is_profiling:
            from pace_vllm.v1.connector import PaceSlabConnector

            if not has_kv_transfer_group():
                raise RuntimeError(
                    "pace-vllm: PaceSlabConnector worker instance is unavailable."
                )
            connector = get_kv_transfer_group()
            if not isinstance(connector, PaceSlabConnector):
                raise RuntimeError(
                    "pace-vllm: worker initialized an unexpected KV connector."
                )
            connector.register_pace_kv_cache(self.pace_kv_cache)
            self._pace_connector = connector

    def shutdown(self) -> None:
        """Run vLLM's runner shutdown with its accelerator-only calls stubbed
        out so teardown completes cleanly on CPU.

        ``GPUModelRunner.shutdown()`` calls ``torch.accelerator.synchronize()``
        directly and reaches ``torch.accelerator.empty_cache()`` through
        ``free_before_shutdown``. On a CPU-only host both raise ``RuntimeError:
        Cannot access accelerator device when none is available.`` The
        EngineCore also runs ``shutdown()`` on its *failure* teardown path, so a
        raise here replaces (masks) the real initialization exception, leaving
        only an opaque "Engine core initialization failed" with no root cause.

        There is genuinely nothing to synchronize or empty on CPU, so both are
        stubbed to no-ops for the duration of the inherited shutdown (teardown is
        single-threaded). All the real work -- clearing ``kv_caches``, the
        forward-context tensors, dropping the model and ``gc.collect()`` -- still
        runs, and any *genuine* shutdown error propagates unchanged. The stubs
        are restored in a ``finally`` even if the inherited shutdown raises.
        """
        accel = getattr(torch, "accelerator", None)
        if accel is None:  # pragma: no cover - torch always ships accelerator
            super().shutdown()
            return

        def _noop(*args, **kwargs) -> None:
            return None

        sentinel = object()
        saved = {
            name: getattr(accel, name, sentinel)
            for name in ("synchronize", "empty_cache")
        }
        for name in saved:
            setattr(accel, name, _noop)
        try:
            super().shutdown()
        finally:
            for name, value in saved.items():
                if value is sentinel:
                    if hasattr(accel, name):
                        delattr(accel, name)
                else:
                    setattr(accel, name, value)

    def prepare_inputs(self, *args, **kwargs):
        input_batch = super().prepare_inputs(*args, **kwargs)
        self._pace_active_req_ids = tuple(input_batch.req_ids[: input_batch.num_reqs])
        return input_batch

    def execute_model(self, scheduler_output, *args, **kwargs):
        # CommonAttentionMetadata derivatives used by speculative decoding and
        # KV-sharing fast prefill can omit req_idx. Keep the current real
        # batch's ordered request IDs available to the PACE metadata builder.
        dummy_run = bool(kwargs.get("dummy_run", args[1] if len(args) > 1 else False))
        self._pace_sample_req_ids = None
        self._pace_active_req_ids = None
        self._pace_real_batch_active = not dummy_run
        try:
            result = super().execute_model(scheduler_output, *args, **kwargs)
            state = getattr(self, "execute_model_state", None)
            if not dummy_run and state is not None:
                input_batch = state.input_batch
                self._pace_sample_req_ids = tuple(
                    input_batch.req_ids[: input_batch.num_reqs]
                )
            return result
        finally:
            self._pace_active_req_ids = None
            self._pace_real_batch_active = False

    def sample_tokens(self, *args, **kwargs):
        req_ids = self._pace_sample_req_ids
        self._pace_sample_req_ids = None
        if req_ids is None:
            return super().sample_tokens(*args, **kwargs)

        self._pace_active_req_ids = req_ids
        self._pace_real_batch_active = True
        try:
            return super().sample_tokens(*args, **kwargs)
        finally:
            self._pace_active_req_ids = None
            self._pace_real_batch_active = False

    def finish_requests(self, scheduler_output: "SchedulerOutput") -> None:
        connector_metadata = self._get_connector_metadata(scheduler_output)
        if self._pace_connector is not None and connector_metadata is not None:
            self._pace_connector.apply_worker_retains(connector_metadata)

        if self.pace_kv_cache is not None:
            for req_id in scheduler_output.preempted_req_ids or ():
                self.pace_kv_cache.reset_sequence(req_id)
            for req_id in scheduler_output.finished_req_ids:
                self.pace_kv_cache.remove_sequence(req_id)

        if self._pace_connector is not None and connector_metadata is not None:
            self._pace_connector.apply_worker_releases(connector_metadata)
        super().finish_requests(scheduler_output)

    def add_requests(self, scheduler_output: "SchedulerOutput") -> None:
        super().add_requests(scheduler_output)
        if self.pace_kv_cache is not None:
            for new_req in scheduler_output.scheduled_new_reqs:
                self.pace_kv_cache.create_sequence(
                    new_req.req_id, self.model_config.max_model_len
                )

        connector_metadata = self._get_connector_metadata(scheduler_output)
        if self._pace_connector is not None and connector_metadata is not None:
            self._pace_connector.apply_worker_assignments(connector_metadata)

    def _get_connector_metadata(self, scheduler_output: "SchedulerOutput"):
        from pace_vllm.v1.connector import PaceSlabMetadata

        meta = getattr(scheduler_output, "kv_connector_metadata", None)
        if not isinstance(meta, PaceSlabMetadata):
            return None
        return meta
