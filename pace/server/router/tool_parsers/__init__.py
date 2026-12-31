# *******************************************************************************
# Modifications Copyright (c) 2026 Advanced Micro Devices, Inc. All rights
# reserved. Notified per clause 4(b) of the license.
# Portions of this file consist of AI-generated content
# *******************************************************************************

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tool parser registry. Entries are lazy-loaded on first use."""

from typing import Dict, Optional, Tuple, Type

from pace.server.router.tool_parsers.abstract_tool_parser import (
    ToolParser,
    ToolParserManager,
)
from pace.utils.logging import PACE_INFO, PACE_WARNING

__all__ = [
    "ToolParser",
    "ToolParserManager",
    "default_parser_for_architecture",
    "resolve_tool_parser",
]


_TOOL_PARSERS_TO_REGISTER: Dict[str, Tuple[str, str]] = {
    "hermes": ("hermes_tool_parser", "Hermes2ProToolParser"),
    "llama3_json": ("llama_tool_parser", "Llama3JsonToolParser"),
    "llama4_json": ("llama_tool_parser", "Llama3JsonToolParser"),
}

_ARCHITECTURE_DEFAULT_PARSER: Dict[str, str] = {
    "Qwen2ForCausalLM": "hermes",
    "Qwen3ForCausalLM": "hermes",
    "Qwen3MoeForCausalLM": "hermes",
    "LlamaForCausalLM": "llama3_json",
    "Llama4ForCausalLM": "llama4_json",
    "Llama4ForConditionalGeneration": "llama4_json",
}


def default_parser_for_architecture(architecture: Optional[str]) -> Optional[str]:
    if not architecture:
        return None
    return _ARCHITECTURE_DEFAULT_PARSER.get(architecture)


def resolve_tool_parser(
    *,
    tool_call_parser: Optional[str],
    architecture: Optional[str],
) -> Optional[Type[ToolParser]]:
    """Resolve the parser class at startup, or None if tools cannot be enabled."""
    name = tool_call_parser or default_parser_for_architecture(architecture)
    if name is None:
        PACE_WARNING(
            "--enable_auto_tool_choice was set but no tool parser is known for "
            f"architecture {architecture!r}; pass --tool_call_parser explicitly "
            f"(choose from {', '.join(ToolParserManager.list_registered())}). "
            "Tool calling is disabled."
        )
        return None

    parser_cls = ToolParserManager.get_tool_parser(name)
    PACE_INFO(f"Tool calling enabled with the {name!r} parser.")
    return parser_cls


def register_lazy_tool_parsers() -> None:
    for name, (file_name, class_name) in _TOOL_PARSERS_TO_REGISTER.items():
        ToolParserManager.register_lazy_module(
            name, f"pace.server.router.tool_parsers.{file_name}", class_name
        )


register_lazy_tool_parsers()
