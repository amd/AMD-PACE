# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from unittest.mock import patch

import torch
from torch.testing._internal.common_utils import TestCase
from transformers import GptOssConfig, LlamaConfig

from pace.llm.configs import LLMOperatorType, OperatorConfig, WeightFormat
from pace.llm.models import model_utils
from pace.llm.models.gpt_oss import GptOssForCausalLM
from pace.llm.models.llama import LlamaForCausalLM
from pace.ops.enum import BackendType
from pace.utils.dtype import TorchDtypeResolver, runtime_dtype
from pace.utils.logging import suppress_logging_cls


def tiny_gpt_oss_config(mxfp4: bool) -> GptOssConfig:
    config = GptOssConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        layer_types=["full_attention"],
    )
    config.architectures = ["GptOssForCausalLM"]
    if mxfp4:
        config.quantization_config = {"quant_method": "mxfp4"}
    return config


def opconfig(mlp: BackendType = BackendType.TPP) -> OperatorConfig:
    return OperatorConfig(**{LLMOperatorType.MLP: mlp}).finalize()


@suppress_logging_cls()
class TestRuntimeDtype(TestCase):

    def test_auto_runs_in_bfloat16(self):
        self.assertEqual(runtime_dtype("auto"), torch.bfloat16)
        self.assertEqual(runtime_dtype("AUTO"), torch.bfloat16)

    def test_explicit_dtypes_pass_through(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            self.assertEqual(runtime_dtype(dtype), dtype)

    def test_other_strings_are_refused(self):
        with self.assertRaises(ValueError):
            runtime_dtype("bf16")

    def test_non_dtypes_are_refused(self):
        for value in (None, 16, object()):
            with self.assertRaises(ValueError):
                runtime_dtype(value)

    def test_resolver_keeps_auto(self):
        self.assertEqual(TorchDtypeResolver.resolve("Auto"), "auto")
        self.assertEqual(TorchDtypeResolver.resolve("bf16"), torch.bfloat16)
        with self.assertRaises(ValueError):
            TorchDtypeResolver.resolve("int4")


@suppress_logging_cls()
class TestAutoWeightFormat(TestCase):

    def test_models_default_to_dense(self):
        config = LlamaConfig()
        config.quantization_config = {"quant_method": "mxfp4"}
        self.assertEqual(
            LlamaForCausalLM.auto_weight_format(config, opconfig()),
            WeightFormat.DENSE,
        )

    def test_gpt_oss_mxfp4_checkpoint_on_tpp_keeps_mxfp4(self):
        self.assertEqual(
            GptOssForCausalLM.auto_weight_format(
                tiny_gpt_oss_config(mxfp4=True), opconfig()
            ),
            WeightFormat.MXFP4,
        )

    def test_gpt_oss_bf16_checkpoint_is_dense(self):
        self.assertEqual(
            GptOssForCausalLM.auto_weight_format(
                tiny_gpt_oss_config(mxfp4=False), opconfig()
            ),
            WeightFormat.DENSE,
        )

    def test_gpt_oss_without_tpp_mlp_falls_back_to_dense(self):
        self.assertEqual(
            GptOssForCausalLM.auto_weight_format(
                tiny_gpt_oss_config(mxfp4=True), opconfig(BackendType.NATIVE)
            ),
            WeightFormat.DENSE,
        )

    def test_operator_config_defaults_to_dense(self):
        self.assertEqual(OperatorConfig().weight_format, WeightFormat.DENSE)
        self.assertEqual(opconfig().weight_format, WeightFormat.DENSE)


@suppress_logging_cls()
class TestInitModelDtype(TestCase):

    def build(self, dtype, ops):
        with (
            patch.object(
                model_utils.AutoConfig,
                "from_pretrained",
                return_value=tiny_gpt_oss_config(mxfp4=True),
            ),
            patch.object(model_utils, "load_weights", side_effect=lambda m, **_: m),
        ):
            return model_utils.init_model("unused", dtype=dtype, opconfig=ops)

    def test_auto_builds_mxfp4_experts_in_bfloat16(self):
        ops = opconfig()
        model = self.build("auto", ops)
        self.assertTrue(model.model.layers[0].mlp.experts._mxfp4_tile)
        self.assertEqual(model.lm_head.weight.dtype, torch.bfloat16)
        self.assertEqual(ops.weight_format, WeightFormat.DENSE)

    def test_explicit_bfloat16_builds_dense_experts(self):
        model = self.build(torch.bfloat16, opconfig())
        self.assertFalse(model.model.layers[0].mlp.experts._mxfp4_tile)
