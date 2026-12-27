# ******************************************************************************
# Copyright (c) 2025 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import tempfile
from unittest.mock import patch

import torch
from hypothesis import given
from hypothesis import strategies as st
from pace.utils.logging import suppress_logging_cls
from torch.testing._internal.common_utils import TestCase
from transformers import AutoModelForCausalLM, LlamaConfig

from pace.llm import LLMBackendType, LLMOperatorType, OperatorConfig
from pace.llm.models.model_utils import init_model, set_default_torch_dtype
from pace.ops import DataType, MergedMLP
from pace.ops.base import OperatorBase


@suppress_logging_cls()
class TestModelUtils(TestCase):

    @given(dtype=st.sampled_from([torch.float32, torch.bfloat16]))
    def test_set_default_torch_dtype(self, dtype):
        old_dtype = torch.get_default_dtype()
        with set_default_torch_dtype(dtype):
            self.assertEqual(torch.get_default_dtype(), dtype)
        self.assertEqual(torch.get_default_dtype(), old_dtype)


@suppress_logging_cls()
class TestDF11Model(TestCase):
    """init_model with DataType.DFLOAT11, on a tiny random Llama checkpoint."""

    def load(self, dtype, mlp_backend=LLMBackendType.TPP):
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
        opconfig = OperatorConfig(**{LLMOperatorType.MLP: mlp_backend}).finalize()
        with tempfile.TemporaryDirectory() as path:
            torch.manual_seed(0)
            model = AutoModelForCausalLM.from_config(config).to(torch.bfloat16)
            model.save_pretrained(path)
            return init_model(path, dtype, opconfig, disable_tqdm=True)

    def test_only_the_mlps_use_df11(self):
        bf16, df11 = self.load(torch.bfloat16), self.load(DataType.DFLOAT11)
        n_mlps = 0
        for a, b in zip(bf16.modules(), df11.modules()):
            if isinstance(b, MergedMLP):
                n_mlps += 1
                self.assertEqual(b.dtype, DataType.DFLOAT11)
                for name in ("gate_proj", "up_proj", "down_proj"):
                    record = getattr(b, f"{name}_weight_chunks")
                    packed = getattr(a, f"{name}_weight_chunks")
                    self.assertTrue(torch.equal(record.to_bf16(), packed))
            elif isinstance(b, OperatorBase):
                self.assertEqual(b.dtype, DataType.BFLOAT16)
        self.assertEqual(n_mlps, 2)

    def test_warns_once_when_mlps_stay_in_bf16(self):
        for backend, n_warnings in (
            (LLMBackendType.TPP, 0),
            (LLMBackendType.NATIVE, 1),
        ):
            with patch("pace.llm.models.model_utils.PACE_LLM_WARNING") as warning:
                self.load(DataType.DFLOAT11, backend)
            self.assertEqual(warning.call_count, n_warnings)
