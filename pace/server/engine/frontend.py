# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portion of this file consist of AI-Generated code.
# ******************************************************************************

import uuid
import time
import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from fastapi import HTTPException
from typing import List, Dict, Any
import uvloop

asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())


class PydanticConfig:
    arbitrary_types_allowed = True


from pace.utils.logging import PACE_INFO, PACE_DEBUG, PACE_WARNING
from pace.server.engine.utils import (
    ServerConfig,
    StepRequest,
    MixedStepRequest,
    PrefillRequest,
)
from pace.server.engine import server as engine
from pace.server.engine.decode_executor import DecodeExecutor
from pace.server.engine.executor import ModelFamilyConflictError
from pace.server.engine.encoder_executor import (
    EncoderExecutor,
    UnknownEncoderModelError,
    _coerce_token_id_batch,
    normalize_encoder_key,
)

from pace.server import transport

app = FastAPI()

_model_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pace-model")


def on_model_thread(function):
    """Serve a blocking endpoint on ``_model_thread`` instead of FastAPI's pool."""

    @functools.wraps(function)
    async def endpoint(*args, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(
            _model_thread, functools.partial(function, *args, **kwargs)
        )

    return endpoint


@app.on_event("startup")
def startup_event():
    PACE_INFO("Inference engine started: FastAPI app is running...")
    return


def _decode_executor() -> DecodeExecutor:
    """The resident decoder, or 400 if this engine serves an encoder (or none)."""
    executor = engine.get_executor()
    if not isinstance(executor, DecodeExecutor):
        raise HTTPException(
            status_code=400,
            detail="This engine does not serve a decoder model; "
            "decode and sequence endpoints are unavailable.",
        )
    return executor


@app.post("/config_server")
@on_model_thread
def config_server(config: ServerConfig):
    modelConfig = config.modelConfig
    PACE_INFO("Received model configuration: Starting model setup...")
    PACE_DEBUG(f"Model config: {modelConfig}")

    try:
        executor = engine.configure_executor(modelConfig)
    except ModelFamilyConflictError as e:
        raise HTTPException(status_code=409, detail=str(e))
    PACE_INFO(f"Model Config: {executor.model_config} loaded successfully.")
    return {"status": "Server configured successfully"}


@app.post("/step")
@on_model_thread
def step(req: StepRequest):
    """Iterative scheduler step: either a decode or a batch of prefills."""
    try:
        executor = _decode_executor()
        if req.is_decode:
            result = executor.decode()
            return {"status": "success", "step_type": "decode", "result": result}

        if not req.prefill_batch:
            raise HTTPException(
                status_code=400,
                detail="Request must specify either 'is_decode=true' or contain 'prefill_batch'",
            )

        results = []
        for pr in req.prefill_batch:
            rid = pr.req_id
            generation_config = pr.generation_config or {}
            gen_config_dict = (
                {k: v for k, v in generation_config.items() if v is not None}
                if generation_config
                else {}
            )
            try:
                req_uuid = uuid.UUID(rid)
                result = executor.prefill(
                    PrefillRequest(
                        request_id=req_uuid,
                        prompt=pr.prompt,
                        gen_config=gen_config_dict,
                    )
                )
                results.append({"req_id": rid, "result": result})
            except Exception as e:
                results.append({"req_id": rid, "error": str(e)})

        return {
            "status": "success",
            "step_type": "prefill_batch",
            "results": results,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/step_auto_mixed")
@on_model_thread
def step_auto_mixed(req: MixedStepRequest):
    """Continuous batching: prefill new requests + decode existing ones in one forward."""
    try:
        executor = _decode_executor()
        prefill_requests = req.prefill_batch
        PACE_DEBUG(
            f"[step_auto_mixed] prefill_count={len(prefill_requests)}, "
            f"decode_queue_size={len(executor.decode_queue)}"
        )
        chunk_info_map = (
            {k: tuple(v) for k, v in req.chunk_info_map.items()}
            if req.chunk_info_map
            else None
        )

        decode_sequences = list(executor.decode_queue.values())

        prefill_sequences: List = []
        prefill_errors: Dict[str, Any] = {}
        validated_prefills = []
        for pr in prefill_requests:
            try:
                req_uuid = uuid.UUID(pr.req_id)
            except Exception as error:
                prefill_errors[str(pr.req_id)] = {
                    "status": "ERROR",
                    "error": str(error),
                }
                continue
            validated_prefills.append((pr, req_uuid))

        request_ids = [req_uuid for _, req_uuid in validated_prefills]
        if len(request_ids) != len(set(request_ids)):
            raise HTTPException(
                status_code=400,
                detail="duplicate request IDs in prefill batch",
            )

        for pr, req_uuid in validated_prefills:
            rid = pr.req_id
            prompt_token_ids = pr.prompt
            generation_config = pr.generation_config or {}
            gen_config_dict = (
                {k: v for k, v in generation_config.items() if v is not None}
                if generation_config
                else {}
            )
            try:
                existing_seq = executor.prefill_queue.get(req_uuid)
                if existing_seq is not None:
                    prefill_sequences.append(existing_seq)
                    continue

                seq = executor.create_sequence(
                    req_uuid,
                    prompt_token_ids,
                    gen_config_dict if gen_config_dict else None,
                )
                executor.prefill_queue[req_uuid] = seq
                prefill_sequences.append(seq)
            except Exception as e:
                PACE_WARNING(f"Failed to create sequence for {rid}: {e}")
                prefill_errors[str(rid)] = {
                    "status": "ERROR",
                    "error": str(e),
                }

        if not prefill_sequences and not decode_sequences:
            return {
                "status": "success",
                "step_type": "auto_mixed",
                "prefill_result": prefill_errors,
                "decode_result": {},
                "stats": {"num_prefill": 0, "num_decode": 0, "total_in_batch": 0},
            }

        prefill_result, decode_result = executor.prefill_decode_mixed_batch(
            prefill_sequences, decode_sequences, chunk_info_map
        )
        prefill_result.update(prefill_errors)

        return {
            "status": "success",
            "step_type": "auto_mixed",
            "prefill_result": prefill_result,
            "decode_result": decode_result,
            "stats": {
                "num_prefill": len(prefill_result),
                "num_decode": len(decode_result),
                "total_in_batch": len(prefill_result) + len(decode_result),
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _resident_encoder(req: Dict[str, Any], model_hint: str) -> EncoderExecutor:
    encoder = engine.get_executor()
    if not isinstance(encoder, EncoderExecutor):
        raise HTTPException(
            status_code=400,
            detail=f"The configured model is not an encoder; use {model_hint}.",
        )
    requested = req.get("model")
    if requested and normalize_encoder_key(requested) != encoder.key:
        raise HTTPException(
            status_code=404,
            detail=str(UnknownEncoderModelError(requested, [encoder.name])),
        )
    return encoder


def _serve_encoder(
    req: Dict[str, Any], method: str, model_hint: str, **params
) -> Dict[str, Any]:
    """Run one forward for an encoder endpoint from token-id sequences.

    ``{"input": ...}`` is one request and returns ``result``. The router packer
    sends ``{"batch": [input, ...]}`` (one entry per coalesced request) and gets
    ``results`` back in the same order.
    """
    try:
        encoder = _resident_encoder(req, model_hint)
        if "batch" in req:
            batch = req["batch"]
            if not isinstance(batch, list) or not batch:
                raise ValueError("batch must be a non-empty list of inputs.")
            input_lists = [_coerce_token_id_batch(item) for item in batch]
        elif "input" in req:
            input_lists = [_coerce_token_id_batch(req["input"])]
        else:
            raise HTTPException(
                status_code=400, detail="Request must include 'input' or 'batch'."
            )
        results = getattr(encoder, method)(input_lists, **params)
        if "batch" in req:
            return {"status": "success", "results": results}
        return {"status": "success", "result": results[0]}
    except HTTPException:
        raise
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/embeddings")
@on_model_thread
def embeddings(req: Dict[str, Any]):
    """Sentence embeddings from token-id sequences (router tokenizes)."""
    return _serve_encoder(
        req,
        "embed_many",
        "a BERT/ModernBERT embedding model",
        pooling=req.get("pooling"),
        normalize=req.get("normalize"),
    )


@app.post("/classify")
@on_model_thread
def classify(req: Dict[str, Any]):
    """Sequence classification from token-id sequences (router tokenizes)."""
    return _serve_encoder(
        req,
        "classify_many",
        "a *ForSequenceClassification model",
        return_probabilities=req.get("return_probabilities", True),
    )


@app.post("/classify_tokens")
@on_model_thread
def classify_tokens(req: Dict[str, Any]):
    """Per-token classification from token-id sequences (router tokenizes)."""
    return _serve_encoder(
        req,
        "classify_tokens_many",
        "a *ForTokenClassification model",
        return_probabilities=req.get("return_probabilities", True),
    )


@app.get("/encoder_models")
@on_model_thread
def encoder_models():
    """List the encoder model resident on this engine instance."""
    encoder = engine.get_executor()
    if isinstance(encoder, EncoderExecutor):
        return {"status": "success", "models": [encoder.describe()]}
    return {"status": "success", "models": []}


@app.post("/remove_sequence")
@on_model_thread
def remove_sequences(req: Dict[str, List[str]]):
    executor = _decode_executor()
    try:
        sequence_ids = req.get("sequence_ids")
        if not sequence_ids:
            raise HTTPException(
                status_code=400, detail="Missing 'sequence_ids' in request."
            )

        uuid_list = []
        for seq_id in sequence_ids:
            try:
                uuid_list.append(uuid.UUID(seq_id))
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid UUID format for sequence_id: {seq_id}",
                )

        result = executor.remove_sequences(uuid_list)

        return {
            "status": "success",
            "removed_sequence_ids": sequence_ids,
            "result": result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/get_models")
def list_models():
    """Report the model this engine loaded, in OpenAI list shape."""
    executor = engine.get_executor()
    models = []
    if executor is not None and executor.name:
        models.append(
            {
                "id": executor.name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local",
                "dtypes": [executor.dtype_name] if executor.dtype_name else [],
            }
        )
    return {"data": models, "object": "list"}


@app.get("/cache_stats")
@on_model_thread
def get_cache_stats():
    """Return KV cache pool and prefix cache statistics.

    Internal engine endpoint (no OpenAI equivalent). The router consumes it for
    ``/v1/server_metrics`` and to feed the standard Prometheus ``/metrics``
    gauges (``pace_prefix_cache_*``, ``pace_kv_cache_usage_perc``).
    """
    stats = {}
    backend = _decode_executor().cache_backend
    if backend is not None:
        stats = backend.get_stats()
    return {"status": "success", "cache_stats": stats}


@app.get("/get_sequences")
@on_model_thread
def get_sequences():
    """Get information about all sequences currently in the system."""
    executor = _decode_executor()
    try:
        prefill_sequences = []
        decode_sequences = []

        for seq_id, sequence in executor.prefill_queue.items():
            prefill_sequences.append(
                {
                    "id": str(seq_id),
                    "state": "PREFILL",
                    "input_length": sequence.prompt_length,
                    "max_new_tokens": (
                        sequence.sampling_config.max_new_tokens
                        if hasattr(sequence, "sampling_config")
                        else 0
                    ),
                    "total_tokens": sequence.token_count,
                }
            )

        for seq_id, sequence in executor.decode_queue.items():
            decode_sequences.append(
                {
                    "id": str(seq_id),
                    "state": "DECODING",
                    "input_length": sequence.prompt_length,
                    "max_new_tokens": (
                        sequence.sampling_config.max_new_tokens
                        if hasattr(sequence, "sampling_config")
                        else 0
                    ),
                    "total_tokens": sequence.token_count,
                }
            )

        return {
            "status": "success",
            "total_sequences": len(prefill_sequences) + len(decode_sequences),
            "prefill_queue": {
                "count": len(prefill_sequences),
                "sequences": prefill_sequences,
            },
            "decode_queue": {
                "count": len(decode_sequences),
                "sequences": decode_sequences,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/get_sequences/summary")
@on_model_thread
def get_sequences_summary():
    """Get a summary of sequences currently in the system."""
    executor = _decode_executor()
    try:
        prefill_count = len(executor.prefill_queue)
        decode_count = len(executor.decode_queue)
        total_count = prefill_count + decode_count

        return {
            "status": "success",
            "summary": {
                "total_sequences": total_count,
                "prefill_queue_count": prefill_count,
                "decode_queue_count": decode_count,
                "server_status": "active" if total_count > 0 else "idle",
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/get_sequences/{sequence_id}")
@on_model_thread
def get_sequence_by_id(sequence_id: str):
    """Get detailed information about a specific sequence."""
    executor = _decode_executor()
    try:
        try:
            seq_uuid = uuid.UUID(sequence_id)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid sequence ID format. Must be a valid UUID.",
            )

        if seq_uuid in executor.prefill_queue:
            sequence = executor.prefill_queue[seq_uuid]
            return {
                "status": "success",
                "sequence": {
                    "id": str(seq_uuid),
                    "state": "PREFILL",
                    "queue": "prefill",
                    "input_length": sequence.prompt_length,
                    "max_new_tokens": (
                        sequence.sampling_config.max_new_tokens
                        if hasattr(sequence, "sampling_config")
                        else 0
                    ),
                    "total_tokens": sequence.token_count,
                    "sampling_config": (
                        {
                            "temperature": (
                                sequence.sampling_config.temperature
                                if hasattr(sequence, "sampling_config")
                                else None
                            ),
                            "top_p": (
                                sequence.sampling_config.top_p
                                if hasattr(sequence, "sampling_config")
                                else None
                            ),
                            "top_k": (
                                sequence.sampling_config.top_k
                                if hasattr(sequence, "sampling_config")
                                else None
                            ),
                        }
                        if hasattr(sequence, "sampling_config")
                        else {}
                    ),
                },
            }

        elif seq_uuid in executor.decode_queue:
            sequence = executor.decode_queue[seq_uuid]
            return {
                "status": "success",
                "sequence": {
                    "id": str(seq_uuid),
                    "state": "DECODING",
                    "queue": "decode",
                    "input_length": sequence.prompt_length,
                    "max_new_tokens": (
                        sequence.sampling_config.max_new_tokens
                        if hasattr(sequence, "sampling_config")
                        else 0
                    ),
                    "total_tokens": sequence.token_count,
                    "sampling_config": (
                        {
                            "temperature": (
                                sequence.sampling_config.temperature
                                if hasattr(sequence, "sampling_config")
                                else None
                            ),
                            "top_p": (
                                sequence.sampling_config.top_p
                                if hasattr(sequence, "sampling_config")
                                else None
                            ),
                            "top_k": (
                                sequence.sampling_config.top_k
                                if hasattr(sequence, "sampling_config")
                                else None
                            ),
                        }
                        if hasattr(sequence, "sampling_config")
                        else {}
                    ),
                },
            }

        else:
            raise HTTPException(
                status_code=404, detail="Sequence not found in any queue."
            )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tokenizer_status")
@on_model_thread
def get_tokenizer_status():
    """Get basic tokenizer status information."""
    try:
        executor = engine.get_executor()
        tokenizer = executor.tokenizer if executor is not None else None
        if tokenizer is None:
            return {
                "status": "not_loaded",
                "message": "Tokenizer not loaded. Please configure the server first.",
            }

        return {
            "status": "loaded",
            "tokenizer_class": str(type(tokenizer)),
            "model_name": getattr(tokenizer, "name_or_path", "Unknown"),
            "vocab_size": tokenizer.vocab_size,
            "special_tokens": {
                "pad_token": tokenizer.pad_token,
                "eos_token": tokenizer.eos_token,
                "bos_token": getattr(tokenizer, "bos_token", None),
                "unk_token": getattr(tokenizer, "unk_token", None),
            },
            "settings": {
                "padding_side": tokenizer.padding_side,
                "truncation_side": getattr(tokenizer, "truncation_side", "Unknown"),
            },
        }

    except Exception as e:
        return {"status": "error", "error": str(e)}


import argparse


def main():
    parser = argparse.ArgumentParser(description="Inference Server for LLMs")
    parser.add_argument("--host", type=str, help="Host address to bind the server")
    parser.add_argument("--port", type=int, help="Port to bind the server")
    parser.add_argument(
        "--fastapi_log_level",
        type=str,
        help="Log level for FastAPI",
    )
    parser.add_argument(
        "--uds",
        type=str,
        default=None,
        help="Path to a Unix domain socket to serve on. When set, the engine "
        "listens on this socket only (XOR: no TCP listener).",
    )
    args = parser.parse_args()
    if args.fastapi_log_level == "None":
        args.fastapi_log_level = None
    else:
        import uvicorn

        args.fastapi_log_level = uvicorn.config.LOGGING_CONFIG
    transport.run_app(
        app,
        host=args.host,
        port=args.port,
        uds=args.uds,
        log_config=args.fastapi_log_level,
    )


if __name__ == "__main__":
    main()
