# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Serving logic for the one encoder model an engine process holds.

The router tokenizes; this executor pads token-id sequences, runs one forward,
and returns results. Callers are serialized by the engine's model thread.
"""

from typing import Any, Dict, List, Optional, Tuple

import torch

from pace.llm import EmbeddingModel
from pace.server.engine.executor import (
    Executor,
    build_operator_config,
    normalize_encoder_key,
)
from pace.server.engine.utils import ModelConfig
from pace.utils.dtype import TorchDtypeResolver, runtime_dtype
from pace.utils.logging import PACE_INFO


def _per_row_tokens(enc) -> List[int]:
    """Per-row non-pad token counts for a BatchEncoding-like dict."""
    attn = enc.get("attention_mask")
    if attn is not None:
        return [int(x) for x in attn.sum(dim=1).tolist()]
    ids = enc["input_ids"]
    return [int(ids.shape[1])] * int(ids.shape[0])


def _flatten_id_lists(
    input_lists: List[List[List[int]]],
) -> Tuple[List[List[int]], List[Tuple[int, int]]]:
    flat: List[List[int]] = []
    offsets: List[Tuple[int, int]] = []
    for sequences in input_lists:
        offsets.append((len(flat), len(sequences)))
        flat.extend(sequences)
    return flat, offsets


def _coerce_token_id_batch(inputs) -> List[List[int]]:
    """One request's inputs: a token-id sequence or a list of sequences."""
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("input must contain at least one token-id sequence.")
    if all(isinstance(tok, int) for tok in inputs):
        return [list(inputs)]
    if all(isinstance(seq, list) for seq in inputs):
        sequences: List[List[int]] = []
        for seq in inputs:
            if not seq:
                raise ValueError("token-id sequences must be non-empty.")
            if not all(isinstance(tok, int) for tok in seq):
                raise TypeError("token-id sequences must contain only integers.")
            sequences.append(list(seq))
        return sequences
    raise TypeError(
        "input must be a list of token ids or a list of token-id lists, "
        f"got {type(inputs).__name__}."
    )


def _pad_token_id_lists(
    id_lists: List[List[int]], pad_token_id: int = 0
) -> Dict[str, torch.Tensor]:
    max_len = max(len(seq) for seq in id_lists)
    input_ids: List[List[int]] = []
    attention_mask: List[List[int]] = []
    for seq in id_lists:
        pad = max_len - len(seq)
        input_ids.append(list(seq) + [pad_token_id] * pad)
        attention_mask.append([1] * len(seq) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


class UnknownEncoderModelError(LookupError):
    """Raised when a request names an encoder model this engine does not hold."""

    def __init__(self, requested: Optional[str], available: List[str]):
        self.requested = requested
        self.available = list(available)
        if not available:
            message = (
                "No encoder model is loaded; cannot serve embedding or "
                "classification requests."
            )
        elif requested is None:
            message = (
                "No model was specified and no default encoder model is set. "
                f"Available models: {', '.join(available)}."
            )
        else:
            message = (
                f"Encoder model '{requested}' is not loaded. "
                f"Available models: {', '.join(available)}."
            )
        super().__init__(message)


class EncoderExecutor(Executor):
    """Embedding, sequence- and token-classification for one EmbeddingModel."""

    def __init__(self, name: str, model, config=None, tokenizer=None):
        self.name = name
        self.key = normalize_encoder_key(name)
        self.model = model
        self.config = config if config is not None else model.get_config()
        self.model_config = self.config
        self._tokenizer = tokenizer if tokenizer is not None else model.get_tokenizer()

    @classmethod
    def load(cls, mConfig: ModelConfig) -> "EncoderExecutor":
        """Build the one encoder model this engine serves (no KV cache)."""
        dtype = TorchDtypeResolver.resolve(mConfig.dataType)
        model = EmbeddingModel(
            mConfig.modelId,
            dtype=dtype,
            opconfig=build_operator_config(mConfig),
        )
        PACE_INFO(
            f"Loaded encoder model '{mConfig.modelId}' for embedding/"
            f"classification serving (no KV cache)."
        )
        executor = cls(mConfig.modelId, model)
        executor.dtype_name = str(runtime_dtype(dtype)).replace("torch.", "")
        return executor

    def describe(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "num_labels": getattr(self.config, "num_labels", None),
            "id2label": getattr(self.config, "id2label", None),
        }

    def _label(self, label_id: int) -> str:
        id2label = getattr(self.config, "id2label", None) or {}
        return id2label.get(label_id, id2label.get(str(label_id), str(label_id)))

    def _pad_id(self) -> int:
        tok = self._tokenizer
        if tok is None:
            return 0
        pad = getattr(tok, "pad_token_id", None)
        if pad is not None:
            return int(pad)
        eos = getattr(tok, "eos_token_id", None)
        return int(eos) if eos is not None else 0

    def _encoding(self, input_lists: List[List[List[int]]]):
        flat, offsets = _flatten_id_lists(input_lists)
        if not flat:
            raise ValueError("batch must contain at least one token-id sequence.")
        return _pad_token_id_lists(flat, self._pad_id()), offsets, flat

    def embed_many(
        self,
        input_lists: List[List[List[int]]],
        pooling: Optional[str] = None,
        normalize: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        enc, offsets, _flat = self._encoding(input_lists)
        embeddings = self.model.encode(enc, pooling=pooling, normalize=normalize)
        rows = embeddings.float().cpu().tolist()
        per_row = _per_row_tokens(enc)
        dim = len(rows[0]) if rows else 0
        return [
            {
                "embeddings": rows[start : start + count],
                "prompt_tokens": int(sum(per_row[start : start + count])),
                "dim": dim,
            }
            for start, count in offsets
        ]

    def classify_many(
        self,
        input_lists: List[List[List[int]]],
        return_probabilities: bool = True,
    ) -> List[Dict[str, Any]]:
        enc, offsets, _flat = self._encoding(input_lists)
        output = self.model.classify(enc, return_probabilities=return_probabilities)

        logits = output.logits.float().cpu().tolist()
        probabilities = (
            output.probabilities.float().cpu().tolist()
            if output.probabilities is not None
            else None
        )
        predicted = (
            output.predicted_class_ids.cpu().tolist()
            if output.predicted_class_ids is not None
            else None
        )
        has_labels = bool(getattr(self.config, "id2label", None))
        per_row = _per_row_tokens(enc)
        num_labels = output.logits.shape[-1]

        results: List[Dict[str, Any]] = []
        for start, count in offsets:
            end = start + count
            sl_pred = predicted[start:end] if predicted is not None else None
            results.append(
                {
                    "logits": logits[start:end],
                    "probabilities": (
                        probabilities[start:end] if probabilities is not None else None
                    ),
                    "predicted_class_ids": sl_pred,
                    "labels": (
                        [self._label(p) for p in sl_pred]
                        if sl_pred is not None and has_labels
                        else None
                    ),
                    "prompt_tokens": int(sum(per_row[start:end])),
                    "num_labels": num_labels,
                }
            )
        return results

    def classify_tokens_many(
        self,
        input_lists: List[List[List[int]]],
        return_probabilities: bool = True,
    ) -> List[Dict[str, Any]]:
        """Per-token labels (NER / PII). Character spans omitted (ids-only hop)."""
        enc, offsets, flat = self._encoding(input_lists)
        output = self.model.classify_tokens(
            enc, return_probabilities=return_probabilities
        )

        predicted = (
            output.predicted_class_ids.cpu().tolist()
            if output.predicted_class_ids is not None
            else None
        )
        scores = None
        if output.probabilities is not None and output.predicted_class_ids is not None:
            chosen = output.predicted_class_ids.to(
                device=output.probabilities.device, dtype=torch.long
            ).unsqueeze(-1)
            scores = (
                output.probabilities.gather(-1, chosen)
                .squeeze(-1)
                .float()
                .cpu()
                .tolist()
            )
        attn_rows = enc["attention_mask"].cpu().tolist()
        input_rows = enc["input_ids"].cpu().tolist()
        special_ids = set()
        tok = self._tokenizer
        if tok is not None:
            for attr in (
                "cls_token_id",
                "sep_token_id",
                "pad_token_id",
                "bos_token_id",
                "eos_token_id",
            ):
                value = getattr(tok, attr, None)
                if value is not None:
                    special_ids.add(int(value))

        num_labels = output.logits.shape[-1]
        seq_len = output.logits.shape[1]
        has_labels = bool(getattr(self.config, "id2label", None))

        def _build_row(row: int) -> List[Dict[str, Any]]:
            tokens: List[Dict[str, Any]] = []
            for j in range(seq_len):
                if attn_rows[row][j] == 0:
                    continue
                tid = int(input_rows[row][j])
                if tid in special_ids:
                    continue
                label_id = predicted[row][j] if predicted is not None else None
                tokens.append(
                    {
                        "index": j,
                        "label_id": label_id,
                        "label": (
                            self._label(label_id)
                            if label_id is not None and has_labels
                            else None
                        ),
                        "score": (
                            float(scores[row][j])
                            if scores is not None and label_id is not None
                            else None
                        ),
                    }
                )
            return tokens

        per_row = _per_row_tokens(enc)
        return [
            {
                "tokens": [_build_row(start + k) for k in range(count)],
                "num_labels": num_labels,
                "has_offsets": False,
                "prompt_tokens": int(sum(per_row[start : start + count])),
            }
            for start, count in offsets
        ]
