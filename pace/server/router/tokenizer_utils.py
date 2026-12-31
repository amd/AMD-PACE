# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Router-side tokenization, detokenization, and stop-string helpers."""

from typing import Any, FrozenSet, List, Optional, Union

_tokenizer = None

_DEFAULT_TEXT_PART_TYPES: FrozenSet[str] = frozenset({"text"})


def normalize_text_content(
    content: Any,
    *,
    text_part_types: FrozenSet[str] = _DEFAULT_TEXT_PART_TYPES,
    allow_string_parts: bool = False,
    api: str = "PACE",
) -> Optional[str]:
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: List[str] = []
        for part in content:
            if allow_string_parts and isinstance(part, str):
                texts.append(part)
                continue
            if not isinstance(part, dict):
                raise ValueError("Each content part must be an object")
            ptype = part.get("type")
            if ptype in text_part_types:
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValueError("Text content part requires a 'text' string")
                texts.append(text)
            else:
                raise ValueError(
                    f"Unsupported content part type {ptype!r}; "
                    f"{api} supports text content only"
                )
        return "".join(texts)
    raise ValueError("content must be a string or an array of content parts")


class NoChatTemplateError(ValueError):
    """Raised when the tokenizer has no chat template configured.

    Distinct from generic rendering errors so callers can return a precise
    ``no_chat_template`` response instead of conflating a missing template with
    malformed ``messages`` input.
    """


# Keys that control tokenization and output shape.  Allowing a client to
# override these via ``chat_template_kwargs`` could make ``apply_chat_template``
# return a string or dict (or raise ``TypeError`` for a duplicate keyword),
# instead of the flat list of token IDs the scheduler/detokenizer expect.
_RESERVED_TEMPLATE_KWARGS = frozenset(
    {
        "tokenize",
        "add_generation_prompt",
        "return_dict",
        "return_tensors",
        "return_assistant_tokens_mask",
        # ``tools`` is reserved for the request's own ``tools`` field: smuggling
        # a catalog in through kwargs would advertise tools to the model that
        # the router does not know to parse back out.
        "tools",
    }
)


def init_tokenizer(tokenizer) -> None:
    global _tokenizer
    _tokenizer = tokenizer


def get_tokenizer():
    return _tokenizer


def normalize_prompts(
    prompt: Union[str, List[str], List[int], List[List[int]]],
    tokenizer=None,
    *,
    truncation: bool = False,
) -> List[List[int]]:
    """Normalize the four OpenAI prompt formats into a list of token-ID lists.

    - ``str``              -> ``[tokenizer.encode(s)]``
    - ``list[str]``        -> ``[tokenizer.encode(s) for s in list]``
    - ``list[int]``        -> ``[list]``  (single prompt already tokenized)
    - ``list[list[int]]``  -> pass through

    ``truncation=True`` matches encoder ``EmbeddingModel._tokenize`` (drop
    tokens past the model max length). Already-tokenized id lists are unchanged.
    """
    tok = tokenizer or _tokenizer
    if tok is None:
        raise RuntimeError("Tokenizer not initialized. Call init_tokenizer() first.")

    if isinstance(prompt, str):
        return [tok.encode(prompt, truncation=truncation)]

    if isinstance(prompt, list) and len(prompt) == 0:
        return [tok.encode("", truncation=truncation)]

    first = prompt[0]

    if isinstance(first, str):
        return [tok.encode(s, truncation=truncation) for s in prompt]

    if isinstance(first, int):
        return [list(prompt)]

    if isinstance(first, list):
        return [list(ids) for ids in prompt]

    return [tok.encode(str(prompt), truncation=truncation)]


def decode_token_ids(
    token_ids: List[int],
    skip_special_tokens: bool = True,
    tokenizer=None,
) -> str:
    tok = tokenizer or _tokenizer
    if tok is None:
        raise RuntimeError("Tokenizer not initialized. Call init_tokenizer() first.")
    return tok.decode(token_ids, skip_special_tokens=skip_special_tokens)


def eos_token_ids(tokenizer=None) -> frozenset:
    tok = tokenizer or _tokenizer
    if tok is None:
        return frozenset()
    raw = getattr(tok, "eos_token_id", None)
    if raw is None:
        return frozenset()
    return frozenset(raw) if isinstance(raw, (list, tuple, set)) else frozenset({raw})


def drop_eos_tokens(token_ids: List[int], tokenizer=None) -> List[int]:
    """Remove terminating tokens so they never surface in response text.

    Needed because tool parsers require ``skip_special_tokens=False`` to see
    their tag tokens, which would otherwise also render the model's end-of-turn
    marker (``<|im_end|>`` for Qwen) into the content.  OpenAI never includes
    the stop token in output, so this keeps both modes consistent.
    """
    stop_ids = eos_token_ids(tokenizer)
    if not stop_ids:
        return token_ids
    return [t for t in token_ids if t not in stop_ids]


def decode_logprobs_step(step: dict, tokenizer=None):
    """Detokenize engine logprobs; caller owns ``text_offset`` accumulation."""
    token_ids = step.get("token_ids", [])
    token_logprobs = list(step.get("token_logprobs", []))
    raw_top = step.get("top_logprobs", [])

    tokens = [decode_token_ids([tid], tokenizer=tokenizer) for tid in token_ids]
    top_logprobs = []
    for top in raw_top:
        top_map = {}
        for cand_id, logprob in top:
            top_map[decode_token_ids([int(cand_id)], tokenizer=tokenizer)] = logprob
        top_logprobs.append(top_map)
    return tokens, token_logprobs, top_logprobs


def render_chat_prompt(
    messages: List[dict],
    add_generation_prompt: bool = True,
    chat_template_kwargs: Optional[dict] = None,
    tokenizer=None,
    tools: Optional[List[dict]] = None,
) -> List[int]:
    """Render messages to token IDs; raises ``NoChatTemplateError`` if missing."""
    tok = tokenizer or _tokenizer
    if tok is None:
        raise RuntimeError("Tokenizer not initialized. Call init_tokenizer() first.")
    if getattr(tok, "chat_template", None) is None:
        raise NoChatTemplateError("model has no chat template; use /v1/completions")
    extra = {
        k: v
        for k, v in (chat_template_kwargs or {}).items()
        if k not in _RESERVED_TEMPLATE_KWARGS
    }
    if tools:
        extra["tools"] = tools
    rendered = tok.apply_chat_template(
        messages,
        add_generation_prompt=add_generation_prompt,
        tokenize=True,
        return_dict=True,
        **extra,
    )
    input_ids = rendered["input_ids"]
    if input_ids and isinstance(input_ids[0], (list, tuple)):
        input_ids = input_ids[0]
    return [int(t) for t in input_ids]


def check_stop_strings(
    generated_text: str,
    stop_strings: Optional[List[str]],
) -> Optional[str]:
    if not stop_strings:
        return None
    for s in stop_strings:
        if s in generated_text:
            return s
    return None


def truncate_at_stop_string(
    text: str,
    stop_strings: Optional[List[str]],
) -> str:
    if not stop_strings:
        return text
    earliest_pos = len(text)
    for s in stop_strings:
        pos = text.find(s)
        if pos != -1 and pos < earliest_pos:
            earliest_pos = pos
    return text[:earliest_pos]
