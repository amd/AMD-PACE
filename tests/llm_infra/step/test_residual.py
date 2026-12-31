# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from unittest import mock
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.testing._internal.common_utils import TestCase

from pace.ops.backends.tpp import _pack_weight_for_block_size
from pace.llm.step.residual import ResidualFFN, rows_per_call, unpack_weight
from pace.utils.logging import suppress_logging_cls

D_MODEL = 256
CHANNELS = 128


def weights(channels=CHANNELS, d_model=D_MODEL, dtype=torch.bfloat16):
    torch.manual_seed(0)
    gate = torch.randn(channels, d_model, dtype=dtype) * 0.02
    up = torch.randn(channels, d_model, dtype=dtype) * 0.02
    down = torch.randn(d_model, channels, dtype=dtype) * 0.02
    return gate, up, down


def reference(hidden, gate, up, down, activation=F.silu):
    hidden = hidden.float()
    inter = activation(F.linear(hidden, gate.float())) * F.linear(hidden, up.float())
    return F.linear(inter, down.float())


def relative_error(got, want):
    return ((got.float() - want.float()).norm() / want.float().norm()).item()


def _skip_without_avx512_fp16(test):
    if not torch.ops.pace.cpu_has_avx512fp16():
        test.skipTest("AVX512_FP16 required for TPP float16")


@suppress_logging_cls()
class TestWeightPacking(TestCase):

    def test_round_trip_is_exact(self):
        gate, _, down = weights()
        for weight in (gate, down):
            packed = _pack_weight_for_block_size(weight, 32)
            self.assertIsNotNone(packed)
            self.assertEqual(packed.dim(), 5)
            self.assertTrue(torch.equal(unpack_weight(packed), weight))

    def test_unpack_rejects_unpacked_input(self):
        gate, _, _ = weights()
        with self.assertRaises(AssertionError):
            unpack_weight(gate)


@suppress_logging_cls()
class TestResidualFFN(TestCase):

    def test_pace_and_torch_agree_with_reference(self):
        gate, up, down = weights()
        hidden = torch.randn(1, 7, D_MODEL, dtype=torch.bfloat16) * 0.5
        want = reference(hidden, gate, up, down)
        for backend in ("pace", "torch"):
            ffn = ResidualFFN(gate, up, down, "silu", backend=backend)
            self.assertLess(relative_error(ffn.forward(hidden), want), 5e-2)

    def test_tokens_without_a_batch_dimension_take_every_path(self):
        gate, up, down = weights()
        hidden = torch.randn(7, D_MODEL, dtype=torch.bfloat16) * 0.5
        # 96 channels do not pack, so the unpacked kernels run as well as the fused one.
        for channels in (CHANNELS, 96):
            g, u, d = gate[:channels], up[:channels], down[:, :channels]
            want = reference(hidden, g, u, d)
            for backend in ("pace", "torch"):
                with self.subTest(channels=channels, backend=backend):
                    got = ResidualFFN(g, u, d, "silu", backend=backend).forward(hidden)
                    self.assertEqual(got.shape, hidden.shape)
                    self.assertLess(relative_error(got, want), 5e-2)

    def test_aligned_widths_take_the_fused_path(self):
        gate, up, down = weights()
        self.assertTrue(ResidualFFN(gate, up, down, "silu", backend="pace").fused)

    def test_non_bfloat16_falls_back_to_torch(self):
        gate, up, down = weights(dtype=torch.float32)
        ffn = ResidualFFN(gate, up, down, "silu", backend="auto")
        self.assertFalse(ffn.use_kernels)
        hidden = torch.randn(1, 4, D_MODEL, dtype=torch.float32)
        want = reference(hidden, gate, up, down)
        self.assertLess(relative_error(ffn.forward(hidden), want), 1e-5)

    def test_pace_backend_rejects_non_bfloat16(self):
        gate, up, down = weights(dtype=torch.float32)
        with self.assertRaises(AssertionError):
            ResidualFFN(gate, up, down, "silu", backend="pace")

    def test_fp16_forward_matches_reference(self):
        _skip_without_avx512_fp16(self)
        gate, up, down = weights(dtype=torch.float16)
        hidden = torch.randn(1, 7, D_MODEL, dtype=torch.float16) * 0.5
        want = reference(hidden, gate, up, down)
        for backend in ("pace", "torch"):
            with self.subTest(backend=backend):
                ffn = ResidualFFN(gate, up, down, "silu", backend=backend)
                if backend == "pace":
                    self.assertTrue(ffn.use_kernels)
                    self.assertEqual(ffn.up.dim(), 5)
                got = ffn.forward(hidden)
                self.assertLess(relative_error(got, want), 5e-2)

    def test_fp16_without_avx512_fp16_falls_back_or_rejects(self):
        gate, up, down = weights(dtype=torch.float16)
        hidden = torch.randn(1, 4, D_MODEL, dtype=torch.float16)
        want = reference(hidden, gate, up, down)
        with mock.patch(
            "pace.llm.step.residual._cpu_has_avx512fp16", return_value=False
        ):
            ffn = ResidualFFN(gate, up, down, "silu", backend="auto")
            self.assertFalse(ffn.use_kernels)
            self.assertEqual(ffn.up.dim(), 2)
            self.assertTrue(torch.equal(ffn.up, up))
            self.assertLess(relative_error(ffn.forward(hidden), want), 5e-2)
            with self.assertRaises(AssertionError):
                ResidualFFN(gate, up, down, "silu", backend="pace")

    def test_mismatched_shapes_are_rejected(self):
        gate, up, down = weights()
        with self.assertRaises(AssertionError):
            ResidualFFN(gate, up, down[:, :64], "silu")
        with self.assertRaises(AssertionError):
            ResidualFFN(gate[:64], up, down, "silu")

    def test_an_activation_with_no_implementation_is_rejected_at_construction(self):
        gate, up, down = weights()
        for backend in ("auto", "torch", "pace"):
            with self.assertRaises(AssertionError):
                ResidualFFN(gate, up, down, "quick_gelu", backend=backend)

    def test_empty_residual_contributes_nothing(self):
        gate, up, down = weights(channels=0)
        ffn = ResidualFFN(gate, up, down, "silu", backend="torch")
        hidden = torch.randn(1, 3, D_MODEL, dtype=torch.bfloat16)
        self.assertEqual(ffn.channels, 0)
        self.assertTrue(torch.equal(ffn.forward(hidden), torch.zeros_like(hidden)))

    def test_gelu_activation_is_supported(self):
        gate, up, down = weights()
        hidden = torch.randn(1, 5, D_MODEL, dtype=torch.bfloat16) * 0.5
        want = reference(hidden, gate, up, down, activation=F.gelu)
        ffn = ResidualFFN(gate, up, down, "gelu_pytorch_tanh", backend="pace")
        self.assertEqual(ffn.activation, "gelu")
        self.assertLess(relative_error(ffn.forward(hidden), want), 5e-2)


@suppress_logging_cls()
class TestResidualEviction(TestCase):

    def test_absorbing_channels_reconstructs_the_whole_residual(self):
        gate, up, down = weights()
        hidden = torch.randn(1, 6, D_MODEL, dtype=torch.bfloat16) * 0.5
        want = reference(hidden, gate, up, down)

        split = 64
        ffn = ResidualFFN(gate[split:], up[split:], down[:, split:], "silu", "pace")
        self.assertEqual(ffn.channels, CHANNELS - split)
        ffn.absorb(gate[:split], up[:split], down[:, :split])
        self.assertEqual(ffn.channels, CHANNELS)
        self.assertLess(relative_error(ffn.forward(hidden), want), 5e-2)

    def test_absorbing_keeps_weights_recoverable(self):
        gate, up, down = weights()
        ffn = ResidualFFN(gate[64:], up[64:], down[:, 64:], "silu", "pace")
        ffn.absorb(gate[:64], up[:64], down[:, :64])
        got_gate, got_up, got_down = ffn.weights_2d()
        self.assertTrue(torch.equal(got_gate, gate))
        self.assertTrue(torch.equal(got_up, up))
        self.assertTrue(torch.equal(got_down, down))

    def test_fp16_absorb_and_release_preserve_weights(self):
        _skip_without_avx512_fp16(self)
        gate, up, down = weights(dtype=torch.float16)
        ffn = ResidualFFN(gate[64:], up[64:], down[:, 64:], "silu", "pace")
        self.assertEqual(ffn.up.dim(), 5)
        ffn.absorb(gate[:64], up[:64], down[:, :64])
        got_gate, got_up, got_down = ffn.weights_2d()
        self.assertTrue(torch.equal(got_gate, gate))
        self.assertTrue(torch.equal(got_up, up))
        self.assertTrue(torch.equal(got_down, down))
        released = ffn.release(64)
        self.assertTrue(torch.equal(released.gate, gate[:64]))
        self.assertTrue(torch.equal(released.up, up[:64]))
        self.assertTrue(torch.equal(released.down, down[:, :64]))
        kept_gate, kept_up, kept_down = ffn.weights_2d()
        self.assertTrue(torch.equal(kept_gate, gate[64:]))
        self.assertTrue(torch.equal(kept_up, up[64:]))
        self.assertTrue(torch.equal(kept_down, down[:, 64:]))

    def test_absorb_requires_a_gate_when_one_exists(self):
        gate, up, down = weights()
        ffn = ResidualFFN(gate[64:], up[64:], down[:, 64:], "silu", "pace")
        with self.assertRaises(AssertionError):
            ffn.absorb(None, up[:64], down[:, :64])


@suppress_logging_cls()
class TestResidualRelease(TestCase):

    def test_release_hands_back_the_leading_channels(self):
        gate, up, down = weights()
        ffn = ResidualFFN(gate, up, down, "silu", "pace")
        released = ffn.release(64)
        self.assertTrue(torch.equal(released.gate, gate[:64]))
        self.assertTrue(torch.equal(released.up, up[:64]))
        self.assertTrue(torch.equal(released.down, down[:, :64]))
        self.assertIsNone(released.up_bias)
        self.assertEqual(ffn.channels, CHANNELS - 64)
        kept_gate, kept_up, kept_down = ffn.weights_2d()
        self.assertTrue(torch.equal(kept_gate, gate[64:]))
        self.assertTrue(torch.equal(kept_up, up[64:]))
        self.assertTrue(torch.equal(kept_down, down[:, 64:]))

    def test_release_undoes_absorb(self):
        gate, up, down = weights()
        ffn = ResidualFFN(gate[64:], up[64:], down[:, 64:], "silu", "pace")
        ffn.absorb(gate[:64], up[:64], down[:, :64])
        ffn.release(64)
        kept_gate, _, _ = ffn.weights_2d()
        self.assertTrue(torch.equal(kept_gate, gate[64:]))
        self.assertTrue(ffn.fused)

    def test_the_remainder_still_computes_its_share(self):
        gate, up, down = weights()
        hidden = torch.randn(1, 6, D_MODEL, dtype=torch.bfloat16) * 0.5
        ffn = ResidualFFN(gate, up, down, "silu", "pace")
        ffn.release(64)
        want = reference(hidden, gate[64:], up[64:], down[:, 64:])
        self.assertLess(relative_error(ffn.forward(hidden), want), 5e-2)

    def test_the_kept_rows_do_not_hold_the_released_ones(self):
        gate, up, down = weights(dtype=torch.float32)
        ffn = ResidualFFN(gate, up, down, "silu", "torch")
        ffn.release(64)
        for weight in ffn.weights_2d():
            self.assertEqual(
                weight.untyped_storage().nbytes(),
                weight.numel() * weight.element_size(),
            )

    def test_releasing_more_than_is_held_is_rejected(self):
        gate, up, down = weights()
        ffn = ResidualFFN(gate, up, down, "silu", "pace")
        with self.assertRaises(AssertionError):
            ffn.release(CHANNELS + 1)


def biases(channels=CHANNELS, dtype=torch.bfloat16):
    torch.manual_seed(1)
    return (
        torch.randn(channels, dtype=dtype) * 0.5,
        torch.randn(channels, dtype=dtype) * 0.5,
    )


@suppress_logging_cls()
class TestResidualWithBiases(TestCase):
    """FFNs with biases, such as OPT's and Phi-2's, which have no gate."""

    def test_an_ffn_without_a_gate_matches_the_reference(self):
        _, up, down = weights()
        _, up_bias = biases()
        hidden = torch.randn(1, 7, D_MODEL, dtype=torch.bfloat16) * 0.5
        for activation, function in (("relu", F.relu), ("gelu", F.gelu)):
            inter = function(F.linear(hidden.float(), up.float(), up_bias.float()))
            want = F.linear(inter, down.float())
            for backend in ("pace", "torch"):
                with self.subTest(activation=activation, backend=backend):
                    ffn = ResidualFFN(
                        None, up, down, activation, backend=backend, up_bias=up_bias
                    )
                    self.assertLess(relative_error(ffn.forward(hidden), want), 5e-2)

    def test_gate_and_up_biases_are_applied_on_every_path(self):
        gate, up, down = weights()
        gate_bias, up_bias = biases()
        hidden = torch.randn(1, 7, D_MODEL, dtype=torch.bfloat16) * 0.5
        # 96 channels do not pack, so the unpacked kernels run as well as the fused one.
        for channels in (CHANNELS, 96):
            g, u, d = gate[:channels], up[:channels], down[:, :channels]
            gb, ub = gate_bias[:channels], up_bias[:channels]
            inter = F.silu(F.linear(hidden.float(), g.float(), gb.float()))
            inter = inter * F.linear(hidden.float(), u.float(), ub.float())
            want = F.linear(inter, d.float())
            for backend in ("pace", "torch"):
                with self.subTest(channels=channels, backend=backend):
                    ffn = ResidualFFN(
                        g, u, d, "silu", backend=backend, gate_bias=gb, up_bias=ub
                    )
                    self.assertLess(relative_error(ffn.forward(hidden), want), 5e-2)

    def test_biases_move_with_their_channels(self):
        _, up, down = weights()
        _, up_bias = biases()
        ffn = ResidualFFN(
            None, up[64:], down[:, 64:], "relu", "pace", up_bias=up_bias[64:]
        )
        ffn.absorb(None, up[:64], down[:, :64], up_bias=up_bias[:64])
        self.assertTrue(torch.equal(ffn.up_bias, up_bias))
        released = ffn.release(32)
        self.assertTrue(torch.equal(released.up_bias, up_bias[:32]))
        self.assertTrue(torch.equal(ffn.up_bias, up_bias[32:]))
        self.assertEqual(ffn.channels, CHANNELS - 32)

    def test_channels_must_agree_with_the_held_ones_on_biases(self):
        _, up, down = weights()
        _, up_bias = biases()
        biased = ResidualFFN(
            None, up[64:], down[:, 64:], "relu", "pace", up_bias=up_bias[64:]
        )
        plain = ResidualFFN(None, up[64:], down[:, 64:], "relu", "pace")
        for ffn, given in ((biased, None), (plain, up_bias[:64])):
            with self.subTest(held_with_biases=ffn.up_bias is not None):
                with self.assertRaisesRegex(AssertionError, "disagree"):
                    ffn.absorb(None, up[:64], down[:, :64], up_bias=given)


@suppress_logging_cls()
class TestRowsPerCall(TestCase):

    def test_buffers_of_one_call_stay_under_32_mib(self):
        for channels, d_model in ((4096, 3072), (14336, 8192), (28672, 12288)):
            with self.subTest(channels=channels, d_model=d_model):
                rows = rows_per_call(channels, d_model, torch.bfloat16)
                self.assertEqual(rows % 128, 0)
                self.assertLess(rows * max(channels, d_model) * 2, 32 * 1024 * 1024)
                self.assertGreaterEqual(
                    (rows + 128) * max(channels, d_model) * 2, 32 * 1024 * 1024
                )

    def test_a_prompt_longer_than_one_call_gives_the_same_result(self):
        gate, up, down = weights()
        batched = torch.randn(1, 300, D_MODEL, dtype=torch.bfloat16) * 0.5
        # OPT and Galactica flatten the batch before their FFN.
        for backend, hidden in (
            ("pace", batched),
            ("torch", batched),
            ("pace", batched[0]),
            ("torch", batched[0]),
        ):
            with self.subTest(backend=backend, dims=hidden.dim()):
                ffn = ResidualFFN(gate, up, down, "silu", backend=backend)
                whole = ffn.forward(hidden)
                # 128 rows of 256 bfloat16 values per call.
                with patch("pace.llm.step.residual._CALL_BYTES", 128 * D_MODEL * 2):
                    self.assertEqual(
                        rows_per_call(CHANNELS, D_MODEL, torch.bfloat16), 128
                    )
                    pieces = ffn.forward(hidden)
                torch.testing.assert_close(pieces, whole)

    def test_a_batch_too_large_for_one_call_runs_one_sequence_at_a_time(self):
        gate, up, down = weights()
        hidden = torch.randn(2, 100, D_MODEL, dtype=torch.bfloat16) * 0.5
        for backend in ("pace", "torch"):
            with self.subTest(backend=backend):
                ffn = ResidualFFN(gate, up, down, "silu", backend=backend)
                whole = ffn.forward(hidden)
                with (
                    patch("pace.llm.step.residual._CALL_BYTES", 128 * D_MODEL * 2),
                    patch.object(
                        ffn, "_forward_rows", wraps=ffn._forward_rows
                    ) as calls,
                ):
                    pieces = ffn.forward(hidden)
                rows = [
                    call.args[0].numel() // D_MODEL for call in calls.call_args_list
                ]
                self.assertEqual(rows, [100, 100])
                torch.testing.assert_close(pieces, whole)

    def test_the_result_is_written_to_the_given_buffer(self):
        gate, up, down = weights()
        hidden = torch.randn(1, 300, D_MODEL, dtype=torch.bfloat16) * 0.5
        ffn = ResidualFFN(gate, up, down, "silu", backend="pace")
        want = ffn.forward(hidden)
        for call_bytes in (128 * D_MODEL * 2, 32 * 1024 * 1024):
            with self.subTest(call_bytes=call_bytes):
                out = torch.empty_like(hidden)
                with patch("pace.llm.step.residual._CALL_BYTES", call_bytes):
                    self.assertIs(ffn.forward(hidden, out), out)
                torch.testing.assert_close(out, want)
