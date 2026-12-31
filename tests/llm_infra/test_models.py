# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from unittest.mock import patch

import torch
from hypothesis import given
from hypothesis import strategies as st
from transformers import Gemma3TextConfig, OPTConfig
from pace.utils.logging import suppress_logging_cls
from torch.testing._internal.common_utils import TestCase
from pace.llm.models.model_utils import set_default_torch_dtype
from pace.llm.models.gemma3 import Gemma3Model
from pace.llm.models.opt import OPTDecoder
from pace.llm.configs import OperatorConfig
from pace.ops.enum import BackendType, DataType


@suppress_logging_cls()
class TestModelUtils(TestCase):

    @given(dtype=st.sampled_from([torch.float32, torch.bfloat16]))
    def test_set_default_torch_dtype(self, dtype):
        old_dtype = torch.get_default_dtype()
        with set_default_torch_dtype(dtype):
            self.assertEqual(torch.get_default_dtype(), dtype)
        self.assertEqual(torch.get_default_dtype(), old_dtype)


@suppress_logging_cls()
class TestOPTBackendDefaults(TestCase):
    def test_decoder_uses_centralized_backends_for_model_specific_ops(self):
        config = OPTConfig(
            vocab_size=128,
            hidden_size=64,
            word_embed_proj_dim=32,
            ffn_dim=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            max_position_embeddings=64,
            do_layer_norm_before=True,
            _remove_final_layer_norm=False,
        )
        opconfig = OperatorConfig().finalize()

        with set_default_torch_dtype(torch.bfloat16):
            decoder = OPTDecoder(config, opconfig)

        self.assertEqual(decoder.final_layer_norm.backend_impl, BackendType.AVX512)
        self.assertEqual(decoder.project_in.backend_impl, BackendType.TPP)
        self.assertEqual(decoder.project_out.backend_impl, BackendType.TPP)


@suppress_logging_cls()
class TestGemma3ResidualStreamDtype(TestCase):
    """Gemma3's residual stream passes the fp16 max, so its ops run in FP32."""

    def _model(self, dtype):
        config = Gemma3TextConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=64,
        )
        # FLOAT16 lookups need AVX512_FP16; only construction is exercised.
        with (
            patch("pace.ops.registry._fp16_simd_supported", return_value=True),
            set_default_torch_dtype(dtype),
        ):
            return Gemma3Model(config, OperatorConfig().finalize())

    def test_float16_runs_residual_stream_ops_in_float32(self):
        model = self._model(torch.float16)
        layer = model.layers[0]
        for op in (layer.input_layernorm, layer.pre_feedforward_layernorm, model.norm):
            self.assertEqual(op.dtype, DataType.FLOAT32)
            self.assertEqual(op.weight.dtype, torch.float32)
        for op in (layer.post_attention_layernorm, layer.post_feedforward_layernorm):
            self.assertEqual(op.dtype, DataType.FLOAT16)

    def test_bfloat16_keeps_model_dtype(self):
        model = self._model(torch.bfloat16)
        layer = model.layers[0]
        for op in (layer.input_layernorm, layer.pre_feedforward_layernorm, model.norm):
            self.assertEqual(op.dtype, DataType.BFLOAT16)
