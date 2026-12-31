# *******************************************************************************
# Modifications Copyright (c) 2026 Advanced Micro Devices, Inc. All rights
# reserved. Notified per clause 4(b) of the license.
# Portions of this file consist of AI-generated content
# *******************************************************************************

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tool parser ABC and name-keyed lazy registry."""

import importlib
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

from pace.server.router.chat_completion.protocol import DeltaMessage
from pace.server.router.protocol import ExtractedToolCallInformation
from pace.utils.logging import PACE_WARNING


class ToolParser:
    """Extract tool calls from generated text. One subclass per model family."""

    def __init__(self, tokenizer: Any, tools: Optional[List[Any]] = None):
        self.model_tokenizer = tokenizer
        self.tools: List[Any] = list(tools or [])
        self.prev_tool_call_arr: List[Dict[str, Any]] = []
        self.current_tool_id: int = -1
        self.current_tool_name_sent: bool = False
        self.streamed_args_for_tool: List[str] = []

    @property
    def vocab(self) -> Dict[str, int]:
        return self.model_tokenizer.get_vocab()

    def adjust_request(self, request: Any) -> Any:
        return request

    def extract_tool_calls(
        self, model_output: str, request: Any
    ) -> ExtractedToolCallInformation:
        raise NotImplementedError

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: Any,
    ) -> Optional[DeltaMessage]:
        raise NotImplementedError

    def finish_streaming(self) -> Optional[DeltaMessage]:
        """Flush held text at end of stream. Default: nothing buffered."""
        return None


class ToolParserManager:
    tool_parsers: Dict[str, Type[ToolParser]] = {}
    lazy_parsers: Dict[str, Tuple[str, str]] = {}

    @classmethod
    def get_tool_parser(cls, name: str) -> Type[ToolParser]:
        if name in cls.tool_parsers:
            return cls.tool_parsers[name]
        if name in cls.lazy_parsers:
            return cls._load_lazy_parser(name)
        raise KeyError(
            f"Tool parser {name!r} not found (choose from "
            f"{', '.join(cls.list_registered())})"
        )

    @classmethod
    def _load_lazy_parser(cls, name: str) -> Type[ToolParser]:
        module_path, class_name = cls.lazy_parsers[name]
        try:
            module = importlib.import_module(module_path)
            parser_cls = getattr(module, class_name)
        except Exception as exc:
            PACE_WARNING(
                f"Failed to import tool parser {name!r} from {module_path}: {exc}"
            )
            raise
        if not issubclass(parser_cls, ToolParser):
            raise TypeError(
                f"{class_name} in {module_path} is not a ToolParser subclass."
            )
        cls.tool_parsers[name] = parser_cls
        return parser_cls

    @classmethod
    def register_lazy_module(cls, name: str, module_path: str, class_name: str) -> None:
        cls.lazy_parsers[name] = (module_path, class_name)

    @classmethod
    def register_module(cls, name: str, module: Type[ToolParser]) -> Type[ToolParser]:
        if not issubclass(module, ToolParser):
            raise TypeError(f"module must be a ToolParser subclass, got {type(module)}")
        cls.tool_parsers[name] = module
        return module

    @classmethod
    def list_registered(cls) -> List[str]:
        return sorted(set(cls.tool_parsers) | set(cls.lazy_parsers))
