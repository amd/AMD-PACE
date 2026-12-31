#!/usr/bin/env python3
# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Serve a token-classification (NER / PII) model through the pace_vllm plugin.

Token classification is an encoder-only *pooling* task: one label per token.

Run it with the plugin (``VLLM_PLUGINS=pace``) to exercise the in-process PACE
path, or without the plugin to validate on stock vLLM.

Usage:
    # The plugin auto-registers via its entry point; VLLM_PLUGINS=pace makes it
    # explicit and excludes other plugins.
    VLLM_PLUGINS=pace \\
    python examples/token_classification_pii.py \\
        --model <hf-id-or-path-to-a-*ForTokenClassification-checkpoint> \\
        --text "My email is john@x.com and my SSN is 123-45-6789"

What it prints:
    * the per-token label (argmax over the head logits) with its score, and
    * entities formed by grouping consecutive same-label tokens, with the exact
      character span sliced from the original text (via the fast tokenizer's
      offset mapping).
"""

from __future__ import annotations

import argparse

import torch


def _group_entities(tokens):
    """Merge consecutive same-label tokens (ignoring 'O'/no-PII) into spans.

    A ``B-`` tag always starts a new span, so ``B-EMAIL, B-EMAIL`` stays two
    entities. Only an ``I-`` continuation extends the current entity.

    `tokens` is a list of dicts with keys: label, start, end, score, text.
    Returns a list of entity dicts: {label, start, end, text, score}.
    """
    entities = []
    current = None
    for tok in tokens:
        label = tok["label"]
        is_pii = label is not None and label.upper() not in ("O", "OUTSIDE", "NONE")
        # Strip BIO prefixes (B-EMAIL / I-EMAIL -> EMAIL) for grouping.
        base = label.split("-", 1)[-1] if label and "-" in label else label
        continues = (
            is_pii
            and current is not None
            and current["label"] == base
            and not str(label).upper().startswith("B-")
        )
        if continues:
            current["end"] = tok["end"]
            current["score"] = min(current["score"], tok["score"])
        else:
            if current is not None:
                entities.append(current)
                current = None
            if is_pii:
                current = {
                    "label": base,
                    "start": tok["start"],
                    "end": tok["end"],
                    "score": tok["score"],
                }
    if current is not None:
        entities.append(current)
    return entities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="HF id or local path of a *ForTokenClassification checkpoint.",
    )
    parser.add_argument(
        "--text",
        default="My email is john@x.com and my SSN is 123-45-6789",
        help="Input sentence to label.",
    )
    parser.add_argument("--dtype", default="bfloat16", help="Model dtype.")
    args = parser.parse_args()

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM

    # id2label lets us turn class ids into human labels (EMAIL / SSN / ...).
    hf_config = AutoConfig.from_pretrained(args.model)
    id2label = getattr(hf_config, "id2label", None) or {}

    # A fast tokenizer gives character offsets so each token maps back to an
    # exact span of the original text (needed to record PII positions).
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        print(
            "WARNING: tokenizer is not 'fast'; character offsets unavailable, "
            "labels will be printed without spans."
        )
    enc = tokenizer(
        args.text,
        return_offsets_mapping=tokenizer.is_fast,
        return_special_tokens_mask=True,
    )
    offsets = enc.get("offset_mapping")
    special = enc.get("special_tokens_mask")

    # Pooling runner + token_classify task -> per-token logits [n_tokens, n_labels].
    llm = LLM(model=args.model, runner="pooling", dtype=args.dtype)
    outputs = llm.encode(args.text, pooling_task="token_classify")
    data = outputs[0].outputs.data  # torch.Tensor [n_tokens, n_labels]
    if not isinstance(data, torch.Tensor):
        data = torch.as_tensor(data)
    # vLLM's token_classify pooler already applies the classification activation
    # (softmax), so `data` is a probability distribution per token -- do NOT
    # softmax again or a real 0.97 collapses to ~0.07.
    probs = data.float()
    pred = probs.argmax(dim=-1).tolist()
    n_tokens = data.shape[0]

    def label_of(class_id: int):
        return id2label.get(class_id, id2label.get(str(class_id), str(class_id)))

    print(f"\nInput: {args.text}")
    print(f"Tokens: {n_tokens} | Labels: {data.shape[-1]}\n")

    tokens = []
    print(f"{'token':<16}{'label':<16}{'score':>7}  span")
    print("-" * 56)
    for j in range(n_tokens):
        if special is not None and j < len(special) and special[j] == 1:
            continue  # [CLS] / [SEP] / pad
        class_id = pred[j]
        label = label_of(class_id)
        score = float(probs[j, class_id])
        start = end = None
        text = ""
        if offsets is not None and j < len(offsets):
            start, end = offsets[j]
            text = args.text[start:end]
        tokens.append(
            {"label": label, "start": start, "end": end, "score": score, "text": text}
        )
        span = f"[{start}:{end}]" if start is not None else ""
        print(f"{text:<16}{str(label):<16}{score:>7.3f}  {span}")

    if offsets is not None:
        print("\nEntities (grouped, with positions):")
        ents = _group_entities(tokens)
        if not ents:
            print("  (none)")
        for e in ents:
            print(
                f"  {e['label']:<10} {args.text[e['start']:e['end']]!r} "
                f"@ [{e['start']}:{e['end']}] (min score {e['score']:.3f})"
            )


if __name__ == "__main__":
    main()
