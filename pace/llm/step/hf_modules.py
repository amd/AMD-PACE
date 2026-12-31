# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from typing import List, Optional, Tuple

import torch.nn as nn

from pace.utils.logging import PACE_LLM_ASSERT

# Where the text decoder's layer list lives, across the wrappers HF uses for plain causal LMs and for multimodal models.
_DECODER_LAYER_PATHS = (
    "model.language_model.layers",
    "language_model.model.layers",
    "model.text_model.layers",
    "model.decoder.layers",
    "model.layers",
    "layers",
)


def find_decoder_layers(model: nn.Module):
    """
    Locate the text decoder's layer list in a HuggingFace model.

    Multimodal checkpoints carry a vision tower whose MLPs are also gated. Those are excluded, since STeP splits the language model only.

    Args:
        model: A causal LM, possibly multimodal.

    Returns:
        tuple: (dotted path, ModuleList), or (None, None) if no known path matches.
    """
    for path in _DECODER_LAYER_PATHS:
        try:
            module = model.get_submodule(path)
        except AttributeError:
            continue
        if isinstance(module, nn.ModuleList) and len(module) > 0:
            return path, module
    return None, None


class GatedFFN(nn.Module):
    """A gated FFN with separate gate, up and down projections."""

    def __init__(self, gate_proj, up_proj, down_proj, act_fn):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.act_fn = act_fn

    def forward(self, hidden_states):
        return self.down_proj(
            self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


class PlainFFN(nn.Module):
    """
    An FFN without a gate, `down(act(up(x)))`, over the `fc1` and `fc2` of models such as OPT and Phi-2.

    Args:
        up_proj: The block's `fc1`.
        down_proj: The block's `fc2`.
        act_fn: The block's activation.
        inline: The FFN is computed inside the decoder layer, as in OPT and XGLM, rather than by a module of its own.
    """

    def __init__(self, up_proj, down_proj, act_fn, inline: bool = False):
        super().__init__()
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.act_fn = act_fn
        self.inline = inline

    def forward(self, hidden_states):
        return self.down_proj(self.act_fn(self.up_proj(hidden_states)))


def _as_ffn(module: nn.Module) -> Optional[nn.Module]:
    """
    The FFN `module` computes, or None.

    A module holding gate, up and down projections, or a fused `gate_up_proj` and `down_proj`, is its own FFN. One holding `fc1`, `fc2` and an activation is wrapped in a `PlainFFN`.
    """
    if all(
        isinstance(getattr(module, attr, None), nn.Linear)
        for attr in ("gate_proj", "up_proj", "down_proj")
    ):
        return module
    down = getattr(module, "down_proj", None)
    fused = getattr(module, "gate_up_proj", None)
    if (
        isinstance(fused, nn.Linear)
        and isinstance(down, nn.Linear)
        and fused.out_features == 2 * down.in_features
    ):
        return module
    up, down = getattr(module, "fc1", None), getattr(module, "fc2", None)
    act = getattr(module, "activation_fn", None)
    if (
        isinstance(up, nn.Linear)
        and isinstance(down, nn.Linear)
        and up.out_features == down.in_features
        and act is not None
    ):
        inline = any(
            child is not up and child is not down and child is not act
            for child in module.children()
        )
        return PlainFFN(up, down, act, inline=inline)
    return None


def find_ffn_blocks(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """
    Locate the dense FFN blocks whose channels can be reordered and split.

    A gated FFN computes `down(act(gate(x)) * up(x))` through `gate_proj`, `up_proj` and `down_proj`, whichever activation it uses, or through one `gate_up_proj` holding the gate rows and then the up rows, as Phi-3 does. An FFN without a gate computes `fc2(act(fc1(x)))` and comes back as a `PlainFFN` over those projections. Restricted to the text decoder when one can be identified, so a vision tower's MLPs are not swept up.

    Args:
        model: A causal LM.

    Returns:
        list: (qualified name of the module holding the projections, the FFN) in model definition order.
    """
    path, layers = find_decoder_layers(model)
    root = layers if layers is not None else model
    prefix = f"{path}." if path else ""

    found = []
    for name, module in root.named_modules():
        qualified = f"{prefix}{name}" if name else prefix.rstrip(".")
        PACE_LLM_ASSERT(
            not isinstance(getattr(module, "experts", None), nn.Module),
            f"{qualified} routes to experts; STeP does not split mixture-of-experts FFNs",
        )
        ffn = _as_ffn(module)
        if ffn is None:
            continue
        # An inline FFN's module is the decoder layer, whose own norms are not the FFN's.
        if not (isinstance(ffn, PlainFFN) and ffn.inline):
            PACE_LLM_ASSERT(
                not any("Norm" in type(child).__name__ for child in module.children()),
                f"{qualified} normalizes its channels before down_proj, which needs all of them at once, so STeP cannot split it",
            )
        found.append((qualified, ffn))
    return found


def unfused(block: nn.Module) -> nn.Module:
    """
    The same FFN with a fused `gate_up_proj` as separate gate and up projections, which STeP splits row by row.

    Args:
        block: A block `find_ffn_blocks` found.

    Returns:
        nn.Module: A `GatedFFN` sharing the block's weights, or the block itself if it has no fused projection.
    """
    fused = getattr(block, "gate_up_proj", None)
    if fused is None:
        return block
    channels = block.down_proj.in_features
    biases = fused.bias.data.split(channels) if fused.bias is not None else (None, None)
    projections = []
    for rows, bias in zip(fused.weight.data.split(channels), biases):
        projection = nn.Linear(
            fused.in_features, channels, bias=bias is not None, device="meta"
        )
        projection.weight = nn.Parameter(rows, requires_grad=False)
        if bias is not None:
            projection.bias = nn.Parameter(bias, requires_grad=False)
        projections.append(projection)
    return GatedFFN(*projections, block.down_proj, block.activation_fn)
