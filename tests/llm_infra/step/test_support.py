# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import json
import tempfile

import torch
from torch.testing._internal.common_utils import TestCase
from transformers import (
    BitNetConfig,
    Gemma3TextConfig,
    Gemma3nTextConfig,
    LlamaConfig,
    Mamba2Config,
    MixtralConfig,
    OPTConfig,
    Phi3Config,
    Qwen3NextConfig,
    RecurrentGemmaConfig,
    T5Config,
)

from pace.llm.step.support import (
    check_dtype,
    check_supported,
    check_tokenizer,
    supported_config,
)
from pace.utils.logging import suppress_logging_cls

SMALL = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
    max_position_embeddings=128,
)


@suppress_logging_cls()
class TestCheckSupported(TestCase):

    def test_models_step_can_split_pass(self):
        for config in (
            LlamaConfig(**SMALL),
            Phi3Config(**SMALL, pad_token_id=0),
            OPTConfig(
                hidden_size=64,
                ffn_dim=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                vocab_size=128,
                word_embed_proj_dim=64,
            ),
        ):
            with self.subTest(model=config.model_type):
                check_supported(config)

    def test_each_model_that_cannot_be_split_is_refused_with_its_reason(self):
        quantized = LlamaConfig(**SMALL)
        quantized.quantization_config = {"quant_method": "awq", "bits": 4}
        cases = (
            (T5Config(), "encoder-decoder"),
            (quantized, "quantized with awq"),
            (MixtralConfig(**SMALL, num_local_experts=4), "routes to experts"),
            (
                Qwen3NextConfig(
                    **SMALL,
                    head_dim=16,
                    num_experts=4,
                    layer_types=["linear_attention"] * 3 + ["full_attention"],
                ),
                "linear_attention",
            ),
            (
                RecurrentGemmaConfig(
                    hidden_size=64,
                    intermediate_size=128,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    vocab_size=128,
                    lru_width=64,
                    block_types=["recurrent", "recurrent", "attention"],
                ),
                "recurrent layers",
            ),
            (
                Gemma3nTextConfig(
                    **SMALL,
                    head_dim=16,
                    activation_sparsity_pattern=[0.95, 0.0, 0.0, 0.0],
                ),
                "above a threshold",
            ),
            (BitNetConfig(**SMALL), "normalizes its channels"),
            (
                Mamba2Config(
                    hidden_size=64,
                    num_hidden_layers=2,
                    vocab_size=128,
                    num_heads=8,
                    head_dim=16,
                    state_size=16,
                    expand=2,
                    n_groups=1,
                ),
                "mamba",
            ),
        )
        for config, reason in cases:
            with self.subTest(model=config.model_type):
                with self.assertRaisesRegex(AssertionError, reason):
                    check_supported(config)

    def test_float16_is_refused_for_models_whose_activations_overflow_it(self):
        gemma3 = Gemma3TextConfig(**SMALL, head_dim=16)
        with self.assertRaisesRegex(AssertionError, "overflows float16"):
            check_dtype(gemma3, torch.float16)
        check_dtype(gemma3, torch.bfloat16)
        check_dtype(LlamaConfig(**SMALL), torch.float16)

    def test_a_checkpoint_that_needs_its_own_code_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            with open(f"{root}/config.json", "w") as handle:
                json.dump(
                    {
                        "model_type": "made_up",
                        "auto_map": {
                            "AutoConfig": "configuration_made_up.MadeUpConfig"
                        },
                    },
                    handle,
                )
            with self.assertRaisesRegex(AssertionError, "code of its own"):
                supported_config(root)

    def test_a_tokenizer_with_more_tokens_than_the_model_embeds_is_refused(self):
        config = LlamaConfig(**SMALL)
        with self.assertRaisesRegex(AssertionError, "mistral-common"):
            check_tokenizer(range(129), config)
        check_tokenizer(range(128), config)
