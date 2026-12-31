# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import torch
import torch.nn as nn
from torch.testing._internal.common_utils import TestCase
from transformers import OPTConfig, OPTForCausalLM, Phi3Config, PhiConfig
from transformers.models.phi.modeling_phi import PhiMLP
from transformers.models.phi3.modeling_phi3 import Phi3MLP

from pace.llm.step.hf_modules import (
    GatedFFN,
    PlainFFN,
    find_decoder_layers,
    find_ffn_blocks,
    unfused,
)
from pace.utils.logging import suppress_logging_cls


class GatedMLP(nn.Module):
    def __init__(self, d_model=16, channels=8):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, channels, bias=False)
        self.up_proj = nn.Linear(d_model, channels, bias=False)
        self.down_proj = nn.Linear(channels, d_model, bias=False)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = GatedMLP()


class Decoder(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.layers = nn.ModuleList([Layer() for _ in range(count)])


class PlainCausalLM(nn.Module):
    def __init__(self, count=3):
        super().__init__()
        self.model = Decoder(count)


class VisionTower(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.layers = nn.ModuleList([Layer() for _ in range(count)])


class MultimodalLM(nn.Module):
    """Mirrors the HF layout where a vision tower sits beside the text decoder."""

    def __init__(self, text_layers=4, vision_layers=2):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = Decoder(text_layers)
        self.model.vision_tower = VisionTower(vision_layers)


def phi3_mlp():
    torch.manual_seed(0)
    return Phi3MLP(Phi3Config(hidden_size=16, intermediate_size=8)).eval()


@suppress_logging_cls()
class TestDecoderDiscovery(TestCase):

    def test_plain_model_resolves_model_layers(self):
        path, layers = find_decoder_layers(PlainCausalLM(count=3))
        self.assertEqual(path, "model.layers")
        self.assertEqual(len(layers), 3)

    def test_multimodal_model_resolves_the_language_model(self):
        path, layers = find_decoder_layers(MultimodalLM(text_layers=4, vision_layers=2))
        self.assertEqual(path, "model.language_model.layers")
        self.assertEqual(len(layers), 4)

    def test_unknown_layouts_report_no_decoder(self):
        path, layers = find_decoder_layers(nn.Linear(4, 4))
        self.assertIsNone(path)
        self.assertIsNone(layers)


@suppress_logging_cls()
class TestFindFfnBlocks(TestCase):

    def test_vision_tower_mlps_are_not_collected(self):
        found = find_ffn_blocks(MultimodalLM(text_layers=4, vision_layers=2))
        self.assertEqual(len(found), 4)
        for name, _ in found:
            self.assertIn("language_model", name)
            self.assertNotIn("vision", name)

    def test_names_are_fully_qualified(self):
        found = find_ffn_blocks(PlainCausalLM(count=2))
        self.assertEqual(
            [name for name, _ in found], ["model.layers.0.mlp", "model.layers.1.mlp"]
        )

    def test_a_model_without_a_known_layer_path_is_scanned_whole(self):
        loose = nn.Module()
        loose.block = GatedMLP()
        found = find_ffn_blocks(loose)
        self.assertEqual(len(found), 1)

    def test_a_model_without_ffn_blocks_yields_nothing(self):
        plain = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
        self.assertEqual(find_ffn_blocks(plain), [])

    def test_mixture_of_experts_is_refused(self):
        model = PlainCausalLM(count=2)
        model.model.layers[0].mlp.experts = nn.ModuleList([GatedMLP(), GatedMLP()])
        with self.assertRaises(AssertionError):
            find_ffn_blocks(model)

    def test_a_fused_gate_up_projection_is_found(self):
        loose = nn.Module()
        loose.mlp = phi3_mlp()
        self.assertEqual([name for name, _ in find_ffn_blocks(loose)], ["mlp"])

    @torch.no_grad()
    def test_an_ffn_without_a_gate_is_found_in_its_own_module(self):
        loose = nn.Module()
        loose.mlp = PhiMLP(PhiConfig(hidden_size=16, intermediate_size=8)).eval()
        ((name, ffn),) = find_ffn_blocks(loose)
        self.assertEqual(name, "mlp")
        self.assertIsInstance(ffn, PlainFFN)
        self.assertFalse(ffn.inline)
        self.assertIs(ffn.up_proj, loose.mlp.fc1)
        hidden = torch.randn(2, 5, 16)
        self.assertEqual(ffn(hidden), loose.mlp(hidden))

    def test_an_ffn_computed_by_its_decoder_layer_is_found_inline(self):
        # OPT runs fc1, its activation and fc2 in the decoder layer, beside attention and layer norms.
        model = OPTForCausalLM(
            OPTConfig(
                hidden_size=16,
                ffn_dim=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                vocab_size=64,
                word_embed_proj_dim=16,
                max_position_embeddings=32,
            )
        )
        found = find_ffn_blocks(model)
        self.assertEqual(
            [name for name, _ in found],
            ["model.decoder.layers.0", "model.decoder.layers.1"],
        )
        self.assertTrue(
            all(isinstance(ffn, PlainFFN) and ffn.inline for _, ffn in found)
        )

    def test_an_ffn_that_normalizes_its_channels_is_refused(self):
        # BitNet's FFN normalizes the activated channels before down_proj.
        model = PlainCausalLM(count=1)
        model.model.layers[0].mlp.ffn_sub_norm = nn.RMSNorm(8)
        with self.assertRaisesRegex(AssertionError, "normalizes its channels"):
            find_ffn_blocks(model)


@suppress_logging_cls()
class TestUnfused(TestCase):

    @torch.no_grad()
    def test_the_unfused_block_computes_what_the_fused_one_does(self):
        block = phi3_mlp()
        hidden = torch.randn(2, 5, 16)
        separate = unfused(block)
        self.assertIsInstance(separate, GatedFFN)
        self.assertEqual(separate.gate_proj.out_features, 8)
        self.assertEqual(separate(hidden), block(hidden))

    @torch.no_grad()
    def test_a_fused_bias_is_split_with_its_rows(self):
        block = phi3_mlp()
        block.gate_up_proj = nn.Linear(16, 16, bias=True)
        hidden = torch.randn(2, 5, 16)
        self.assertEqual(unfused(block)(hidden), block(hidden))

    def test_it_shares_the_fused_weight_rather_than_copying_it(self):
        block = phi3_mlp()
        separate = unfused(block)
        fused = block.gate_up_proj.weight
        self.assertEqual(separate.gate_proj.weight.data_ptr(), fused.data_ptr())
        self.assertEqual(separate.up_proj.weight, fused[8:])
