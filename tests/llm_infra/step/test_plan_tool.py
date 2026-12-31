# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import contextlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from torch.testing._internal.common_utils import TestCase
from transformers import Llama4TextConfig, LlamaConfig

from pace.utils.logging import suppress_logging_cls

TOOL = Path(__file__).resolve().parents[3] / "tools" / "step_plan.py"


def chunked_config(attention_chunk_size):
    # As in Llama Guard 4: every layer is a RoPE layer, which Llama 4 labels chunked.
    return Llama4TextConfig(
        hidden_size=64,
        intermediate_size=128,
        intermediate_size_mlp=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        max_position_embeddings=512,
        num_local_experts=0,
        moe_layers=[],
        interleave_moe_layer_step=0,
        no_rope_layers=[1, 1],
        attention_chunk_size=attention_chunk_size,
    )


@unittest.skipUnless(TOOL.exists(), "needs the repository's tools directory")
@suppress_logging_cls()
class TestPlanningTool(TestCase):

    def _run(self, config, *arguments, grouped=None):
        """Run the tool on a checkpoint with `config`. Returns the `context` line it prints and the keyword arguments it passed to `plan_split`."""
        spec = importlib.util.spec_from_file_location("step_plan", TOOL)
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        printed = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(sys, "argv", [str(TOOL), "checkpoint", *arguments])
            )
            stack.enter_context(
                patch.object(
                    tool,
                    "AutoConfig",
                    SimpleNamespace(from_pretrained=lambda name: config),
                )
            )
            stack.enter_context(patch.object(tool, "gpu_available", return_value=False))
            if grouped is not None:
                stack.enter_context(
                    patch.object(tool, "use_grouped_attention", return_value=grouped)
                )
            planned = stack.enter_context(
                patch.object(tool, "plan_split", wraps=tool.plan_split)
            )
            stack.enter_context(contextlib.redirect_stdout(printed))
            self.assertEqual(tool.main(), 0)
        context = next(
            line
            for line in printed.getvalue().splitlines()
            if line.startswith("context")
        )
        return context, planned.call_args.kwargs

    def test_a_missing_chunk_size_is_planned_as_one_chunk_like_the_runtime(self):
        budget = ("--vram-budget-gb", "0.0625")
        unset, _ = self._run(chunked_config(None), *budget)
        spanning, _ = self._run(chunked_config(512), *budget)
        self.assertEqual(unset, spanning)

    def test_the_plan_gets_the_forward_sizes_of_a_decode_round(self):
        budget = ("--vram-budget-gb", "0.0625")
        for arguments, grouped, queries in (
            ((), None, [1, 2, 3, 4, 3, 6, 16]),
            (("--speculation", "off"), None, [1]),
            ((), False, []),
        ):
            with self.subTest(arguments=arguments, grouped=grouped):
                _, given = self._run(
                    chunked_config(512), *budget, *arguments, grouped=grouped
                )
                self.assertEqual(list(given["decode_queries"]), queries)

    def test_a_float32_plan_counts_the_masks_its_prefill_builds(self):
        config = LlamaConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=256,
        )
        budget = ("--vram-budget-gb", "0.0625")
        for dtype, masked in (("bfloat16", False), ("float32", True)):
            with self.subTest(dtype=dtype):
                _, given = self._run(config, *budget, "--dtype", dtype)
                self.assertEqual(given["masked_prefill"], masked)
