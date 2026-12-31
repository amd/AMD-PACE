# *******************************************************************************
# Modifications Copyright (c) 2026 Advanced Micro Devices, Inc. All rights
# reserved. Notified per clause 4(b) of the license.
# Portions of this file consist of AI-generated content
# *******************************************************************************

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Text helpers shared by hermes and llama3_json tool parsers."""

import json
from json import JSONDecodeError, JSONDecoder
from typing import Any, Tuple

import partial_json_parser
from partial_json_parser.core.options import Allow


def partial_tag_overlap(text: str, tag: str) -> int:
    """Longest prefix of ``tag`` that is a suffix of ``text`` (0 if none)."""
    max_check = min(len(tag) - 1, len(text))
    for k in range(max_check, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


def find_common_prefix(s1: str, s2: str) -> str:
    prefix = ""
    for c1, c2 in zip(s1, s2):
        if c1 != c2:
            break
        prefix += c1
    return prefix


def is_complete_json(input_str: str) -> bool:
    try:
        json.loads(input_str)
        return True
    except JSONDecodeError:
        return False


def partial_json_loads(input_str: str, flags: Allow) -> Tuple[Any, int]:
    """Parse truncated JSON; return (value, chars_consumed)."""
    try:
        return partial_json_parser.loads(input_str, flags), len(input_str)
    except JSONDecodeError as e:
        if "Extra data" in e.msg:
            return JSONDecoder().raw_decode(input_str)
        raise
