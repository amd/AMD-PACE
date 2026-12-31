# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""FastAPI application lifecycle and entry-point for the PACE router.

Responsibilities limited to:
  - app creation and route registration
  - startup (engine configuration, scheduler launch)
  - shutdown
  - CLI argument parsing
  - uvicorn launch

API route handlers live under request_handler.py and per-API packages;
scheduling in scheduler.py; engine communication in decode_client.py.
"""

import argparse
import asyncio
import json

import uvicorn
from fastapi import FastAPI
from prometheus_client import make_asgi_app

import uvloop

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())

from pace.server import transport
from pace.server.engine.utils import _is_encoder_arch
from pace.server.router.continuous_batch_scheduler import ContinuousBatchScheduler
from pace.server.router.decode_client import _make_timeout
from pace.server.router.encoder_runtime import (
    close_encoder_backends,
    set_engine_instances,
)
from pace.server.router.request_handler import (
    router as api_router,
    set_dependencies,
)
from pace.server.router.scheduler import IterativeScheduler, PrefillFirstScheduler
from pace.server.router.stream_drain import set_scheduler
from pace.server.router.tool_parsers import ToolParserManager
from pace.server.router.tokenizer_utils import init_tokenizer
from pace.server.router.utils import engine_request_url, engine_session
from pace.server.utils import build_engine_instance_urls
from pace.llm.generation.config import resolve_generation_backend_config
from pace.llm.models.hf_utils import load_tokenizer
from pace.utils.logging import PACE_DEBUG, PACE_INFO, PACE_WARNING

app = FastAPI()
app.include_router(api_router)

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


def resolve_engine_urls(args) -> list[str]:
    """Backend engine URLs from ``--server_host/--server_port/--server_uds``.

    Instance *i* listens on ``server_port + i`` (TCP) or ``<server_uds>.<i>`` (UDS).
    """
    return build_engine_instance_urls(
        host=args.server_host,
        base_port=args.server_port,
        uds_base=getattr(args, "server_uds", None),
        num_instances=args.num_engine_instances,
    )


def instance_model_config(primary_config: dict, model: str, is_encoder: bool) -> dict:
    config = dict(primary_config, modelId=model)
    if is_encoder:
        config.pop("spec_config", None)
        config.pop("generation_backend_config", None)
    return config


async def configure_engine_instance(
    instance_id: int,
    engine_url: str,
    primary_config: dict,
    model: str,
    is_encoder: bool,
) -> None:
    """Load the model on one engine; raises if an encoder engine rejects it."""
    PACE_INFO(
        f"Configuring engine instance {instance_id} at {engine_url} "
        f"(model={model}, encoder={is_encoder})"
    )
    async with engine_session(engine_url, timeout=_make_timeout()) as client:
        async with client.post(
            engine_request_url(engine_url, "/config_server"),
            json={
                "modelConfig": instance_model_config(primary_config, model, is_encoder)
            },
        ) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"engine instance {instance_id} rejected its config: "
                    f"{response.status} - {await response.text()}"
                )
            PACE_INFO(
                f"Engine instance {instance_id} configured: {await response.json()}"
            )
        if not is_encoder:
            return
        async with client.get(
            engine_request_url(engine_url, "/encoder_models")
        ) as response:
            body = await response.json() if response.status == 200 else {}
        served = {
            str(item.get("key") or item.get("name") or "").strip().lower()
            for item in (body.get("models") or [])
            if isinstance(item, dict)
        }
        if model.strip().lower() not in served:
            raise RuntimeError(
                f"engine instance {instance_id} does not serve encoder '{model}' "
                f"(it reports: {sorted(served) or 'none'})"
            )


def _optional_json(value, warning):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        PACE_WARNING(warning)
        return {}


def build_model_config(args):
    """Build the engine payload without assuming a concrete generation backend."""

    op_config = _optional_json(
        getattr(args, "op_config", "{}"),
        "Invalid op_config JSON. Proceeding with default operator backends.",
    )
    spec_config = _optional_json(
        getattr(args, "spec_config", "{}"),
        "Invalid spec_config JSON. Proceeding without speculative decoding.",
    )
    backend_value = json.loads(getattr(args, "generation_backend_config", "{}"))
    generation_backend_config = (
        resolve_generation_backend_config(backend_value)
        if backend_value != {}
        else None
    )
    model_config = {
        "modelId": args.model,
        "dataType": args.dtype.lower(),
    }
    for key in (
        "norm_backend",
        "qkv_projection_backend",
        "attention_backend",
        "gated_deltanet_backend",
        "out_projection_backend",
        "mlp_backend",
        "lm_head_backend",
        "rope_backend",
    ):
        if key in op_config:
            model_config[key] = op_config[key]
    if getattr(args, "kv_cache_type", None) is not None:
        model_config["kvCacheType"] = args.kv_cache_type
    if spec_config:
        model_config["spec_config"] = spec_config
    if generation_backend_config is not None:
        model_config["generation_backend_config"] = (
            generation_backend_config.model_dump(mode="json")
        )
    if getattr(args, "kv_cache_memory_gb", None) is not None:
        model_config["kv_cache_memory_gb"] = args.kv_cache_memory_gb
    return model_config


def resolve_serve_type(args) -> str:
    """The scheduler to run: the one requested, unless the generation backend only works under the iterative scheduler."""
    backend_value = json.loads(getattr(args, "generation_backend_config", "{}"))
    if backend_value == {} or args.serve_type == "iterative":
        return args.serve_type
    backend_config = resolve_generation_backend_config(backend_value)
    if getattr(backend_config, "requires_iterative_scheduler", False):
        PACE_WARNING(
            f"generation backend '{backend_config.type}' serves one request at a time, which only the iterative scheduler does; overriding serve_type '{args.serve_type}' to 'iterative'"
        )
        return "iterative"
    return args.serve_type


async def configure_engines(
    engine_urls: list[str],
    primary_config: dict,
    model: str,
    is_encoder: bool,
    *,
    encoder_pack: bool = False,
    encoder_max_num_seqs: int = 64,
    encoder_max_num_tokens: int = 0,
) -> None:
    """Configure every backend instance and register URLs for request routing."""
    PACE_INFO(f"Configuring {len(engine_urls)} engine instance(s)")
    for instance_id, engine_url in enumerate(engine_urls):
        try:
            await configure_engine_instance(
                instance_id, engine_url, primary_config, model, is_encoder
            )
        except Exception as e:
            if is_encoder:
                raise RuntimeError(
                    f"Encoder engine instance {instance_id} ({model}) failed to "
                    f"start: {e}"
                ) from e
            PACE_DEBUG(f"Error configuring engine instance {instance_id}: {e!r}")
            PACE_WARNING(
                f"Engine instance {instance_id} will start without pre-loading model."
            )
    set_engine_instances(
        model,
        engine_urls,
        is_encoder,
        encoder_pack=encoder_pack and is_encoder,
        encoder_max_num_seqs=encoder_max_num_seqs,
        encoder_max_num_tokens=encoder_max_num_tokens,
    )


def startup_event_wrapper(args):
    @app.on_event("startup")
    async def startup_event():
        """Configure all backend engine instances and start the scheduler."""
        await configure_engines(
            args._engine_urls,
            build_model_config(args),
            args.model,
            args._is_encoder,
            encoder_pack=args.encoder_pack,
            encoder_max_num_seqs=args.encoder_max_num_seqs,
            encoder_max_num_tokens=args.encoder_max_num_tokens,
        )
        PACE_INFO("All engine instance(s) configured. You can now send requests.")

        asyncio.create_task(scheduler.start())
        PACE_INFO("Frontend started and scheduler initialized")


@app.on_event("shutdown")
async def shutdown_event():
    """Stop the scheduler gracefully."""
    await scheduler.stop()
    await close_encoder_backends()
    PACE_INFO("Frontend shutting down")


def main(args):
    if args.fastapi_log_level == "None":
        PACE_INFO("Disabling FastAPI/uvicorn logging")
        args.fastapi_log_level = None
    else:
        PACE_INFO("Setting FastAPI/uvicorn log level to DEFAULT")
        args.fastapi_log_level = uvicorn.config.LOGGING_CONFIG
    transport.run_app(
        app,
        host=args.router_host,
        port=args.router_port,
        uds=getattr(args, "router_uds", None),
        log_config=args.fastapi_log_level,
    )


def parse_router_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--router_host", type=str, help="Host address to bind the server"
    )
    parser.add_argument("--router_port", type=int, help="Port to bind the server")
    parser.add_argument(
        "--router_uds",
        type=str,
        default=None,
        help="Path to a Unix domain socket for the router (XOR: when set, "
        "the router listens on UDS only, no TCP).",
    )
    parser.add_argument(
        "--server_host",
        type=str,
        help="Host address to bind the backend inference server",
    )
    parser.add_argument(
        "--server_port", type=int, help="Port to bind the backend inference server"
    )
    parser.add_argument(
        "--server_uds",
        type=str,
        default=None,
        help="Socket base path of the backend engines: instance i listens on "
        "<base>.<i> (UDS only, no TCP).",
    )
    parser.add_argument("--model", type=str, help="Model name to load")
    parser.add_argument("--dtype", type=str, help="Data type for the model")
    parser.add_argument(
        "--kv_cache_type",
        type=str,
        default=None,
        help="KV cache type",
    )
    parser.add_argument(
        "--serve_type",
        type=str,
        default="iterative",
        choices=["iterative", "continuous_prefill_first", "continuous_batch"],
        help="Type of scheduler to use",
    )
    parser.add_argument(
        "--op_config", type=str, help="Operator backend configuration in JSON format"
    )
    parser.add_argument(
        "--scheduler_metrics_enabled",
        type=str,
        help="Enable scheduler metrics collection",
    )
    parser.add_argument(
        "--fastapi_log_level", type=str, help="Log level for FastAPI/uvicorn"
    )
    parser.add_argument(
        "--num_engine_instances",
        type=int,
        default=1,
        help="Number of engine instances running",
    )
    parser.add_argument(
        "--spec_config", type=str, default="{}", help="Speculative decoding config JSON"
    )
    parser.add_argument(
        "--generation_backend_config",
        type=str,
        default="{}",
        help="Generation backend configuration as JSON",
    )
    parser.add_argument(
        "--kv_cache_memory_gb",
        type=float,
        default=None,
        help="Memory budget for SLAB KV cache pool in GB",
    )
    parser.add_argument(
        "--token_budget",
        type=int,
        default=2048,
        help="Max tokens per step for continuous_batch scheduler",
    )
    parser.add_argument(
        "--max_num_running_reqs",
        type=int,
        default=128,
        help="Hard cap on concurrent decode sequences per engine for continuous_batch",
    )
    parser.add_argument(
        "--max_prefill_chunk",
        type=int,
        default=0,
        help="Max prefill chunk size (0=no cap) for continuous_batch scheduler",
    )
    parser.add_argument(
        "--encoder_pack",
        action="store_true",
        help=(
            "Coalesce concurrent encode requests per replica while a forward is "
            "in flight (encoder models only)."
        ),
    )
    parser.add_argument(
        "--encoder_max_num_seqs",
        type=int,
        default=64,
        help="Max sequences per packed encode forward when --encoder_pack is set",
    )
    parser.add_argument(
        "--encoder_max_num_tokens",
        type=int,
        default=0,
        help=(
            "Max total tokens per packed encode forward when --encoder_pack is "
            "set; 0 means no token-sum cap"
        ),
    )

    parser.add_argument(
        "--enable_auto_tool_choice",
        action="store_true",
        help="Let the model choose tools on /v1/chat/completions and /v1/responses",
    )
    parser.add_argument(
        "--tool_call_parser",
        type=str,
        default=None,
        help=(
            "Tool-call parser name when --enable_auto_tool_choice is set "
            f"({{{','.join(ToolParserManager.list_registered())}}}). Defaults to "
            "architecture-based selection when omitted."
        ),
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_router_arguments()
    if args.scheduler_metrics_enabled in ["True", "true", "1"]:
        args.scheduler_metrics_enabled = True
    else:
        args.scheduler_metrics_enabled = False
    args.serve_type = resolve_serve_type(args)
    PACE_INFO(f"Using {args.serve_type} scheduler")
    PACE_INFO(f"Scheduler-Wide statistics enabled: {args.scheduler_metrics_enabled}")

    args._engine_urls = resolve_engine_urls(args)
    args._is_encoder = _is_encoder_arch(args.model)
    engine_urls = [] if args._is_encoder else args._engine_urls

    PACE_INFO(
        f"Initializing scheduler with {len(engine_urls)} engine instance(s): {engine_urls}"
    )

    try:
        spec_config = json.loads(args.spec_config)
    except json.JSONDecodeError:
        spec_config = {}

    if args.serve_type == "continuous_batch":
        if args.kv_cache_type is not None:
            kv_type = args.kv_cache_type.lower()
            if kv_type not in ("paged", "slab_pool"):
                PACE_WARNING(
                    f"'continuous_batch' scheduler only works with non-contiguous KV "
                    f"cache backends ('PAGED' or 'SLAB_POOL'). Got '{args.kv_cache_type}'. "
                    f"Overriding to 'SLAB_POOL'."
                )
                args.kv_cache_type = "SLAB_POOL"
        spec_tokens = 1
        if spec_config:
            spec_tokens = spec_config.get("num_speculative_tokens", 12) + 1
        scheduler = ContinuousBatchScheduler(
            engine_url=engine_urls,
            scheduler_metrics_enabled=args.scheduler_metrics_enabled,
            max_num_running_reqs=args.max_num_running_reqs,
            token_budget=args.token_budget,
            max_prefill_chunk=args.max_prefill_chunk,
            tokens_per_decode=spec_tokens,
        )
    elif args.serve_type == "iterative":
        scheduler = IterativeScheduler(
            engine_urls,
            args.scheduler_metrics_enabled,
        )
    elif args.serve_type == "continuous_prefill_first":
        scheduler = PrefillFirstScheduler(
            engine_urls,
            args.scheduler_metrics_enabled,
        )
    else:
        raise ValueError(f"Unknown serve_type: {args.serve_type}")

    PACE_INFO(f"Loading tokenizer for model: {args.model}")
    tokenizer = load_tokenizer(args.model)
    PACE_INFO("Tokenizer loaded successfully")

    init_tokenizer(tokenizer)
    set_dependencies(scheduler, args, tokenizer)
    set_scheduler(scheduler)

    startup_event_wrapper(args)
    main(args)
