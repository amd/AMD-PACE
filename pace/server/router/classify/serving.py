# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Serving logic for pace-server's vLLM-SR ``/classify`` contract.

vLLM-SR POSTs ``{"inputs": "<text>"}`` and expects ``label_distribution.v1`` for a
sequence classifier or ``token_spans.v1`` for a token classifier. The router already
runs the model through the encoder engine; this only reshapes the reply. The contract
is chosen from the loaded model and labels come from its ``id2label``.
"""

from typing import Any, Dict, List, Union

from fastapi.responses import JSONResponse

from pace.server.router.classify.protocol import (
    LabelScore,
    SrClassifyRequest,
    TokenSpan,
    TokenSpansResponse,
)
from pace.server.router.encoder_runtime import encoder_tokenizer, run_encoder
from pace.server.router.serving_helpers import runtime

_sr_config = None


def _sr_model():
    """Cached ``(mode, labels)`` for the served model, read once from its HF config.

    ``mode`` is ``"tokens"`` for a token classifier (PII), else ``"seq"``; ``labels``
    is the ordered ``id2label`` list used to name a sequence classifier's scores.
    """
    global _sr_config
    if _sr_config is None:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(runtime.args.model)
        archs = cfg.architectures or []
        mode = "tokens" if any("TokenClassification" in a for a in archs) else "seq"
        labels = [cfg.id2label[i] for i in range(len(cfg.id2label))]
        _sr_config = (mode, labels)
    return _sr_config


def _text_inputs(
    raw: Union[str, List[str], List[int], List[List[int]]],
) -> List[str]:
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list) and raw and isinstance(raw[0], str):
        return list(raw)
    return []


def _attach_char_spans(
    raw_input: Union[str, List[str], List[int], List[List[int]]],
    tokens_per_input: List[List[Dict[str, Any]]],
    tokenizer,
) -> None:
    """Fill start/end/text from the tokenizer when the engine hop is ids-only."""
    texts = _text_inputs(raw_input)
    if not texts or tokenizer is None:
        return
    for text, token_list in zip(texts, tokens_per_input):
        try:
            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                add_special_tokens=True,
            )
        except Exception:
            continue
        offsets = enc.get("offset_mapping") or []
        for tok in token_list:
            if tok.get("start") is not None:
                continue
            j = tok.get("index")
            if not isinstance(j, int) or j < 0 or j >= len(offsets):
                continue
            start, end = offsets[j]
            tok["start"] = int(start)
            tok["end"] = int(end)
            tok["text"] = text[start:end]


def _merge_bio(tokens: List[Dict[str, Any]], text: str) -> List[TokenSpan]:
    """Merge per-token BIO predictions into character spans.

    ``B-X`` opens a span, ``I-X`` extends it and ``O`` closes it. A span's score is the
    max token score, so it is flagged as soon as one token clears the router's threshold.
    """
    spans: List[Dict[str, Any]] = []
    cur = None
    for t in tokens:
        lab = t["label"]
        if lab == "O":
            cur = None
            continue
        typ = lab[2:] if lab[:2] in ("B-", "I-") else lab
        if lab.startswith("I-") and cur is not None and cur["label"] == typ:
            cur["end"] = t["end"]
            cur["_s"].append(float(t["score"]))
        else:
            cur = {
                "label": typ,
                "start": t["start"],
                "end": t["end"],
                "_s": [float(t["score"])],
            }
            spans.append(cur)
    return [
        TokenSpan(
            label=sp["label"],
            score=max(sp["_s"]),
            start=sp["start"],
            end=sp["end"],
            text=text[sp["start"] : sp["end"]],
        )
        for sp in spans
    ]


async def create_sr_classification(request: SrClassifyRequest):
    """vLLM-SR ``http_classify`` entry point (SR-only; the OpenAI classify API is not served)."""
    text = request.inputs
    mode, labels = _sr_model()

    if mode == "seq":
        result = await run_encoder(
            "/classify",
            runtime.args.model,
            text,
            {"return_probabilities": True},
            "classification",
        )
        if isinstance(result, JSONResponse):
            return result
        probs = result["probabilities"][0]
        return [
            LabelScore(label=labels[i], score=float(p)) for i, p in enumerate(probs)
        ]

    result = await run_encoder(
        "/classify_tokens",
        runtime.args.model,
        text,
        {"return_probabilities": True},
        "token-classification",
    )
    if isinstance(result, JSONResponse):
        return result
    tokens_per_input = result.get("tokens", [])
    _attach_char_spans(text, tokens_per_input, encoder_tokenizer())
    tokens = tokens_per_input[0] if tokens_per_input else []
    return TokenSpansResponse(spans=_merge_bio(tokens, text))
