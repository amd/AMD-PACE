# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""MXFP4 MoE engine tests: the same weights run once as MXFP4 codes and once as
the BF16 values they decode to, and the outputs must agree to bf16 rounding.

PACE_MOE_FLAT_THRESHOLD (read once per process) picks the FLAT or SEQ
schedule; test_forced_schedules reruns the cases in fresh processes with each
schedule forced.
"""

import os
import subprocess
import sys
import unittest

import torch
import pace  # noqa: F401
from pace.ops.backends.tpp import (
    _pack_mxfp4_codes_for_block_size,
    _pack_weight_for_block_size,
)
from pace.utils.mxfp4 import FP4_VALUES
from torch.testing._internal.common_utils import TestCase

BLOCK_SIZE = 32
MX_GROUP = 32


def _rand_codes(out_features, in_features, gen):
    """Random MXFP4 codes for a [out, in] weight, grouped by 32 along in."""
    nib = torch.randint(
        0, 16, (out_features, in_features), dtype=torch.uint8, generator=gen
    )
    n_groups = in_features // MX_GROUP
    # Keep exponents near 127 (scale ~1) so decoded magnitudes stay tame.
    grp = torch.randint(
        123, 131, (out_features, n_groups), dtype=torch.uint8, generator=gen
    )
    exp = grp.repeat_interleave(MX_GROUP, dim=1).contiguous()
    return nib, exp


def _decode(nib, exp):
    """FP4_VALUES[nib] * 2^(exp-127), the value the kernel's unpack reproduces."""
    lut = torch.tensor(FP4_VALUES, dtype=torch.float32)
    vals = lut[nib.long()]
    scale = torch.exp2(exp.float() - 127.0)
    return (vals * scale).to(torch.bfloat16)


def _pack_codes(nib_list, exp_list, block_size=BLOCK_SIZE):
    """Replicate TPPFusedMoE's compact code packing (see backends/tpp.py)."""
    nibs, exps = [], []
    for nib, exp in zip(nib_list, exp_list):
        npk = _pack_mxfp4_codes_for_block_size(nib, block_size)  # [Nk,Nc,32,Hk,2]
        epk = _pack_mxfp4_codes_for_block_size(exp, block_size)
        nb = torch.bitwise_or(
            npk[..., 0] & 0xF, torch.bitwise_left_shift(npk[..., 1] & 0xF, 4)
        )
        e0 = epk[:, :, 0, :, 0]
        e1 = epk[:, :, 16, :, 0]
        assert bool((epk[:, :, :16] == e0[:, :, None, :, None]).all())
        assert bool((epk[:, :, 16:] == e1[:, :, None, :, None]).all())
        nibs.append(nb)
        exps.append(torch.stack([e0, e1], dim=2))
    nib = torch.stack(nibs)
    torch.ops.pace.mxfp4_repack_codes_(nib)
    return nib, torch.stack(exps)


class TestFusedMoEMXFP4(TestCase):
    def _run(
        self,
        num_tokens,
        hidden_size,
        inter_size,
        num_experts,
        topk,
        activation="gptoss_glu",
        gated=True,
        block_size=BLOCK_SIZE,
        bias=False,
    ):
        gen = torch.Generator().manual_seed(1234)
        h = (
            torch.randn(num_tokens, hidden_size, dtype=torch.float32, generator=gen)
            * 0.05
        ).to(torch.bfloat16)
        r = (
            torch.randn(num_tokens, num_experts, dtype=torch.float32, generator=gen)
            * 0.5
        ).to(torch.bfloat16)

        g_nib, g_exp, u_nib, u_exp, d_nib, d_exp = [], [], [], [], [], []
        wg_bf, wu_bf, wd_bf = [], [], []
        for _ in range(num_experts):
            if gated:
                n, e = _rand_codes(inter_size, hidden_size, gen)
                g_nib.append(n)
                g_exp.append(e)
                wg_bf.append(_pack_weight_for_block_size(_decode(n, e), block_size))
            n, e = _rand_codes(inter_size, hidden_size, gen)
            u_nib.append(n)
            u_exp.append(e)
            wu_bf.append(_pack_weight_for_block_size(_decode(n, e), block_size))
            n, e = _rand_codes(hidden_size, inter_size, gen)
            d_nib.append(n)
            d_exp.append(e)
            wd_bf.append(_pack_weight_for_block_size(_decode(n, e), block_size))

        nib_g, exp_g = _pack_codes(g_nib, g_exp, block_size) if gated else (None, None)
        nib_u, exp_u = _pack_codes(u_nib, u_exp, block_size)
        nib_d, exp_d = _pack_codes(d_nib, d_exp, block_size)

        def _rand_bias(n):
            b = torch.randn(num_experts, n, dtype=torch.float32, generator=gen)
            return (b * 0.05).to(torch.bfloat16)

        b_g = _rand_bias(inter_size) if bias and gated else None
        b_u = _rand_bias(inter_size) if bias else None
        b_d = _rand_bias(hidden_size) if bias else None

        ids, weights = torch.ops.pace.moe_route_softmax(r, topk)

        out_q = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16)
        torch.ops.pace.libxsmm_moe_engine_mxfp4(
            out_q,
            h,
            ids,
            weights,
            nib_g,
            exp_g,
            nib_u,
            exp_u,
            nib_d,
            exp_d,
            b_g,
            b_u,
            b_d,
            activation,
            num_experts,
        )

        out_b = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16)
        torch.ops.pace.libxsmm_moe_engine(
            out_b,
            h,
            ids,
            weights,
            torch.stack(wg_bf) if gated else None,
            torch.stack(wu_bf),
            torch.stack(wd_bf),
            b_g,
            b_u,
            b_d,
            activation,
            num_experts,
        )

        # The two paths can take different FLAT/SEQ schedules, which round the
        # intermediates differently: allow two BF16 ulps of the output scale.
        atol = 2e-3 + out_b.float().abs().max().item() * 2**-6
        torch.testing.assert_close(out_q.float(), out_b.float(), atol=atol, rtol=2e-2)

    def test_gptoss_glu_decode(self):
        self._run(4, 128, 256, 8, 2, "gptoss_glu")

    def test_gptoss_glu_batch(self):
        self._run(64, 128, 256, 8, 4, "gptoss_glu")

    def test_gptoss_glu_prefill(self):
        self._run(512, 128, 256, 8, 4, "gptoss_glu")

    def test_gptoss_glu_decode_bias(self):
        self._run(4, 128, 256, 8, 2, "gptoss_glu", bias=True)

    def test_gptoss_glu_prefill_bias(self):
        self._run(512, 128, 256, 8, 4, "gptoss_glu", bias=True)

    def test_silu_gated(self):
        self._run(64, 128, 256, 4, 2, "silu")

    def test_relu_ungated_bias(self):
        self._run(64, 128, 256, 4, 2, "relu", gated=False, bias=True)

    def test_single_token(self):
        self._run(1, 128, 256, 4, 1, "gptoss_glu")

    # hk = 16 and 64 use different kernel instantiations.
    def test_block16_decode(self):
        self._run(4, 128, 256, 8, 2, "gptoss_glu", block_size=16)

    def test_block16_prefill(self):
        self._run(512, 128, 256, 8, 4, "gptoss_glu", block_size=16)

    def test_block64_decode(self):
        self._run(4, 128, 256, 8, 2, "gptoss_glu", block_size=64)

    def test_block64_prefill(self):
        self._run(512, 128, 256, 8, 4, "gptoss_glu", block_size=64)

    def test_forced_schedules(self):
        """Rerun the other cases in fresh processes with FLAT, then SEQ, forced."""
        names = [
            f"TestFusedMoEMXFP4.{n}"
            for n in unittest.TestLoader().getTestCaseNames(TestFusedMoEMXFP4)
            if n != "test_forced_schedules"
        ]
        for threshold in ("100000", "0"):
            with self.subTest(threshold=threshold):
                env = dict(os.environ, PACE_MOE_FLAT_THRESHOLD=threshold)
                result = subprocess.run(
                    [sys.executable, os.path.abspath(__file__), *names],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
