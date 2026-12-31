# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import torch
from hypothesis import given
from hypothesis import strategies as st
from torch.testing._internal.common_utils import TestCase
import math
from unittest.mock import patch

from pace.llm.configs import SamplingConfig, SamplingMode
from pace.llm.outputs import SamplerOutput
from pace.llm.sampler import BatchSamplingConfig, Sampler, TopKFilter
from pace.utils.logging import suppress_logging_cls

input_tensor = torch.randint(
    low=0,
    high=5,
    size=(2, 5),
    dtype=torch.int64,
)


def sample_requests(samplers, histories, logits):
    device = logits.device if isinstance(logits, torch.Tensor) else logits[0].device
    first_logits = logits if isinstance(logits, torch.Tensor) else logits[0]
    candidates = first_logits.shape[-2] if first_logits.dim() == 3 else 1
    return Sampler.sample(
        logits,
        BatchSamplingConfig.from_requests(samplers, histories, device, candidates),
    )


def sample(sampler, input_encodings, logits):
    batch_size = logits.shape[0]
    outputs, valid = sample_requests(
        [sampler] * batch_size,
        [input_encodings[index : index + 1] for index in range(batch_size)],
        logits,
    )
    if not valid.all():
        raise AssertionError("Invalid logits")
    return SamplerOutput(
        next_tokens=torch.cat([output.next_tokens for output in outputs]),
        probs=(
            torch.cat([output.probs for output in outputs])
            if outputs[0].probs is not None
            else None
        ),
        logprobs=(
            torch.cat([output.logprobs for output in outputs])
            if outputs[0].logprobs is not None
            else None
        ),
    )


@suppress_logging_cls()
class TestSampler(TestCase):
    def test_greedy_search(self):
        config = SamplingConfig(
            do_sample=False,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            min_p=0,
            eos_token_id=[0],
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler = Sampler(config, input_tensor)
        logits = torch.randn(2, 5)
        output = sample(sampler, input_tensor, logits)
        self.assertEqual(output.next_tokens.shape, (2, 1))
        # Greedy fast path returns None for probs/logprobs (no softmax needed).
        self.assertIsNone(output.probs)
        self.assertIsNone(output.logprobs)

    def test_random_sampling(self):
        config = SamplingConfig(
            do_sample=True,
            temperature=0.7,
            top_k=0,
            top_p=1.0,
            min_p=0,
            eos_token_id=[0],
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler = Sampler(config, input_tensor)
        logits = torch.randn(2, 5)
        output = sample(sampler, input_tensor, logits)
        self.assertEqual(output.next_tokens.shape, (2, 1))
        self.assertIsNotNone(output.probs)
        self.assertIsNotNone(output.logprobs)

    @given(
        temperature=st.floats(min_value=0.01, max_value=5.0),
        batch_size=st.integers(min_value=1, max_value=1024),
        vocab_size=st.integers(min_value=2, max_value=1_000),
        min_p=st.floats(min_value=0.0, max_value=1.0),
        top_p=st.floats(min_value=0.0, max_value=1.0),
        top_k=st.integers(min_value=0, max_value=1_000),
    )
    def test_sampling_params(
        self, temperature, batch_size, vocab_size, min_p, top_p, top_k
    ):
        config = SamplingConfig(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            eos_token_id=[0],
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler = Sampler(config, input_tensor)
        logits = torch.randn(batch_size, vocab_size)
        output = sample(sampler, input_tensor, logits)
        self.assertEqual(output.next_tokens.shape, (batch_size, 1))
        if config.sampling_mode == SamplingMode.RANDOM_SAMPLING:
            self.assertIsNotNone(output.probs)
            self.assertIsNotNone(output.logprobs)

    def test_seed_reproducibility(self):
        config = SamplingConfig(
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            min_p=0,
            eos_token_id=[0],
            seed=42,
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler1 = Sampler(config, input_tensor)
        logits = torch.randn(2, 5)
        output1 = sample(sampler1, input_tensor, logits)

        # Reset the seed in a new sampler
        sampler2 = Sampler(config, input_tensor)
        output2 = sample(sampler2, input_tensor, logits)

        self.assertTrue(torch.equal(output1.next_tokens, output2.next_tokens))

    def test_seed_does_not_mutate_global_rng(self):
        config = SamplingConfig(
            do_sample=True,
            temperature=1.0,
            eos_token_id=[0],
            seed=42,
        )
        config.verify_max_new_tokens()
        config.finalize()
        torch.manual_seed(7)
        expected = torch.rand(4)
        torch.manual_seed(7)

        sampler = Sampler(config, input_tensor)
        sample(sampler, input_tensor, torch.ones(2, 5))

        self.assertEqual(torch.rand(4), expected)

    def test_samplers_can_share_one_seeded_stream(self):
        config = SamplingConfig(
            do_sample=True,
            temperature=1.0,
            eos_token_id=[0],
            seed=42,
        )
        config.verify_max_new_tokens()
        config.finalize()
        first = Sampler(config, input_tensor)
        second = Sampler(config, input_tensor)
        second.share_rng_with(first)
        logits = torch.ones(2, 100)

        sample(first, input_tensor, logits)
        generator = first._generators["cpu"]
        state_after_first = generator.get_state().clone()
        sample(second, input_tensor, logits)

        self.assertIs(second._generators["cpu"], generator)
        self.assertFalse(torch.equal(generator.get_state(), state_after_first))

    def test_large_top_k_sampling(self):
        config = SamplingConfig(
            do_sample=True,
            temperature=1.0,
            top_k=2**63,
            top_p=1.0,
            min_p=0,
            eos_token_id=[0],
            seed=7,
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler = Sampler(config, input_tensor)
        logits = torch.randn(3, 4)
        output = sample(sampler, input_tensor, logits)
        self.assertEqual(output.next_tokens.shape, (3, 1))

    def test_per_row_top_k(self):
        logits = torch.tensor(
            [
                [4.0, 3.0, 2.0, 1.0],
                [1.0, 4.0, 3.0, 2.0],
                [1.0, 2.0, 3.0, 4.0],
            ]
        )

        rows = torch.tensor([0, 1])
        values = torch.tensor([1, 2])
        filtered = Sampler._apply_top_k(
            logits.clone(),
            TopKFilter(
                rows,
                values,
                [(1, rows[:1]), (2, rows[1:])],
            ),
        )

        minimum = torch.finfo(logits.dtype).min
        self.assertEqual(
            filtered,
            torch.tensor(
                [
                    [4.0, minimum, minimum, minimum],
                    [minimum, 4.0, 3.0, minimum],
                    [1.0, 2.0, 3.0, 4.0],
                ]
            ),
        )

    def test_top_k_fake_tensor(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            logits = torch.empty(2, 8)
            rows = torch.tensor([0, 1])
            output = torch.ops.pace.topk_(logits, rows, torch.tensor([1, 2]))

        self.assertIs(output, logits)

    def test_speculative_top_p_preserves_batch_and_candidate_axes(self):
        config = SamplingConfig(
            do_sample=True,
            top_p=0.9,
            eos_token_id=[0],
            return_logprobs=True,
            seed=7,
        )
        config.verify_max_new_tokens()
        config.finalize()
        for batch_size, vocab_size in ((1, 10), (2, 8)):
            with self.subTest(batch_size=batch_size):
                inputs = input_tensor[:batch_size]
                sampler = Sampler(config, inputs)
                output = sample(
                    sampler,
                    inputs,
                    torch.randn(batch_size, 3, vocab_size),
                )

                self.assertEqual(
                    output.next_tokens.shape,
                    (batch_size, 3, 1),
                )
                self.assertEqual(
                    output.probs.shape,
                    (batch_size, 3, vocab_size),
                )
                self.assertEqual(
                    output.logprobs.shape,
                    (batch_size, 3, vocab_size),
                )

    def test_zero_temperature(self):
        config = SamplingConfig(
            temperature=0.0000001,
            top_k=0,
            top_p=1.0,
            min_p=0,
            eos_token_id=[0],
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler = Sampler(config, input_tensor)
        logits = torch.randn(3, 5)
        output = sample(sampler, input_tensor, logits)
        self.assertEqual(output.next_tokens.shape, (3, 1))

    def test_infinite_logits(self):
        config = SamplingConfig(
            temperature=1.0,
            top_k=2,
            top_p=1.0,
            min_p=0,
            eos_token_id=[0],
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler = Sampler(config, input_tensor)
        logits = torch.randn(2, 5)
        logits[0, 3] = torch.nan
        with self.assertRaisesRegex(AssertionError, "Invalid logits"):
            sample(sampler, input_tensor, logits)

    def test_min_new_tokens(self):
        config = SamplingConfig(
            max_new_tokens=50,
            do_sample=True,
            temperature=0,
            top_k=50,
            random_seed=123,
            eos_token_id=1,
            min_new_tokens=4,
            return_logprobs=True,  # Force slow path to verify EOS suppression
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler = Sampler(config, input_tensor)
        logits = torch.tensor(
            [[1.3, 0.41, -0.651, 0.1, 9.1], [1.21, 3.41, 0.71, 0.87, 0.1]]
        )
        output = sample(sampler, input_tensor, logits)
        self.assertEqual(output.logprobs[0][1], -math.inf)
        self.assertEqual(output.logprobs[1][1], -math.inf)

    def test_repetition_penalty_application(self):
        config = SamplingConfig(
            max_new_tokens=50,
            do_sample=True,
            temperature=0,
            eos_token_id=3,
            repetition_penalty=1.87,
            return_probs=True,
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler = Sampler(config, input_tensor)
        logits = torch.tensor(
            [[1.3, 0.22, 1.78, 12, 1.2], [-1.7, 1.43, 1.45, 0.651, 0.41]]
        )
        output = sample(sampler, input_tensor, logits)
        logit = torch.gather(logits, 1, input_tensor)
        logit = torch.where(
            logit > 0,
            logit / config.repetition_penalty,
            logit * config.repetition_penalty,
        )
        processed_logits = logits.scatter(1, input_tensor, logit)
        processed_logits = torch.softmax(processed_logits, dim=-1, dtype=torch.float)
        self.assertEqual(processed_logits, output.probs)

    def test_greedy_masks_eos_until_min_tokens(self):
        prompt = torch.tensor([[4, 5]])
        config = SamplingConfig(
            do_sample=False,
            min_new_tokens=2,
            eos_token_id=[0],
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler = Sampler(config, prompt)
        logits = torch.tensor([[10.0, 9.0, 1.0]])

        before_min = sample(sampler, prompt, logits)
        at_min = sample(sampler, torch.tensor([[4, 5, 1, 1]]), logits)

        self.assertEqual(before_min.next_tokens.item(), 1)
        self.assertEqual(at_min.next_tokens.item(), 0)

    def test_eos_tensor_shapes_and_dtypes(self):
        prompt = torch.tensor([[1]])
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        cases = (
            (torch.tensor([2], dtype=torch.int16), 1),
            (torch.tensor(2), 1),
            ([], 2),
        )

        for eos_token_id, expected in cases:
            with self.subTest(eos_token_id=eos_token_id):
                config = SamplingConfig(
                    do_sample=False,
                    min_new_tokens=1,
                    eos_token_id=eos_token_id,
                    pad_token_id=0,
                )
                config.verify_max_new_tokens()
                config.finalize()

                output = sample(Sampler(config, prompt), prompt, logits)

                self.assertEqual(output.next_tokens.item(), expected)

    def test_greedy_batch_masks_only_rows_below_min_tokens(self):
        prompt = torch.tensor([[4]])
        config = SamplingConfig(
            do_sample=False,
            min_new_tokens=2,
            eos_token_id=[0],
        )
        config.verify_max_new_tokens()
        config.finalize()
        samplers = [Sampler(config, prompt), Sampler(config, prompt)]
        logits = torch.tensor([[10.0, 9.0], [10.0, 9.0]])

        outputs, valid = sample_requests(
            samplers,
            [prompt, torch.tensor([[4, 1, 1]])],
            logits,
        )

        tokens = torch.cat([output.next_tokens for output in outputs]).reshape(-1)
        self.assertEqual(tokens, torch.tensor([1, 0]))
        self.assertTrue(valid.all())

    def test_greedy_batch_applies_request_penalties(self):
        histories = [
            torch.tensor([[0, 1]]),
            torch.tensor([[2, 3, 3, 4]]),
        ]
        configs = [
            SamplingConfig(
                do_sample=False,
                repetition_penalty=1.7,
                eos_token_id=[5],
            ),
            SamplingConfig(
                do_sample=False,
                frequency_penalty=0.4,
                eos_token_id=[5],
            ),
        ]
        for config in configs:
            config.verify_max_new_tokens()
            config.finalize()
        samplers = [
            Sampler(config, history[:, :1])
            for config, history in zip(configs, histories)
        ]
        logits = torch.tensor(
            [[1.0, 5.0, 2.0, 3.0, 4.0, 0.0], [0.0, 1.0, 2.0, 5.0, 4.8, 0.0]]
        )

        outputs, valid = sample_requests(samplers, histories, logits)
        tokens = torch.cat([output.next_tokens for output in outputs]).reshape(-1)

        expected = []
        for sampler, history, row in zip(
            samplers,
            histories,
            [logits[0:1], logits[1:2]],
        ):
            processed = row.float()
            if sampler.repetition_penalty != 1.0:
                selected = torch.gather(processed, 1, history)
                selected = torch.where(
                    selected > 0,
                    selected / sampler.repetition_penalty,
                    selected * sampler.repetition_penalty,
                )
                processed.scatter_(1, history, selected)
            if sampler.frequency_penalty != 0.0:
                output_tokens = history[:, sampler.initial_input_length :]
                counts = torch.zeros_like(processed)
                counts.scatter_add_(
                    1,
                    output_tokens,
                    torch.ones_like(output_tokens, dtype=processed.dtype),
                )
                processed -= sampler.frequency_penalty * counts
            expected.append(torch.argmax(processed, dim=-1))
        self.assertTrue(valid.all())
        self.assertEqual(tokens, torch.cat(expected))

    def test_random_requests_share_one_grouped_draw(self):
        prompt = torch.tensor([[1]])
        config = SamplingConfig(
            do_sample=True,
            temperature=0.8,
            eos_token_id=[0],
            seed=17,
        )
        config.verify_max_new_tokens()
        config.finalize()
        samplers = [Sampler(config, prompt), Sampler(config, prompt)]
        samplers[1].share_rng_with(samplers[0])
        logits = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]])
        generator = torch.Generator().manual_seed(17)
        expected = torch.multinomial(
            torch.softmax(logits / 0.8, dim=-1),
            num_samples=1,
            generator=generator,
        )

        with patch("torch.multinomial", wraps=torch.multinomial) as multinomial:
            outputs, valid = sample_requests(
                samplers,
                [prompt, prompt],
                logits,
            )

        multinomial.assert_called_once()
        self.assertTrue(valid.all())
        self.assertEqual(
            torch.cat([output.next_tokens for output in outputs]),
            expected,
        )

    def test_independent_random_generators_draw_separately(self):
        prompt = torch.tensor([[1]])
        config = SamplingConfig(
            do_sample=True,
            temperature=0.8,
            eos_token_id=[0],
            seed=17,
        )
        config.verify_max_new_tokens()
        config.finalize()
        samplers = [Sampler(config, prompt), Sampler(config, prompt)]

        with patch("torch.multinomial", wraps=torch.multinomial) as multinomial:
            outputs, valid = sample_requests(
                samplers,
                [prompt, prompt],
                torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]]),
            )

        self.assertEqual(multinomial.call_count, 2)
        self.assertTrue(valid.all())
        self.assertEqual(len(outputs), 2)

    def test_mixed_greedy_and_random_requests(self):
        prompt = torch.tensor([[1]])
        greedy = SamplingConfig(do_sample=False, eos_token_id=[0])
        random_config = SamplingConfig(
            do_sample=True,
            temperature=0.7,
            eos_token_id=[0],
            seed=3,
        )
        for config in (greedy, random_config):
            config.verify_max_new_tokens()
            config.finalize()

        outputs, valid = sample_requests(
            [Sampler(greedy, prompt), Sampler(random_config, prompt)],
            [prompt, prompt],
            torch.tensor([[0.0, 3.0, 1.0], [1.0, 2.0, 3.0]]),
        )

        self.assertTrue(valid.all())
        self.assertEqual(outputs[0].next_tokens, torch.tensor([[1]]))
        self.assertIsNone(outputs[0].probs)
        self.assertIsNotNone(outputs[1].probs)

    def test_mixed_filter_rows_match_independent_sampling(self):
        prompt = torch.tensor([[1]])
        configs = [
            SamplingConfig(do_sample=True, top_k=2, eos_token_id=[0], seed=1),
            SamplingConfig(do_sample=False, eos_token_id=[0]),
            SamplingConfig(do_sample=True, top_p=0.6, eos_token_id=[0], seed=2),
            SamplingConfig(do_sample=True, min_p=0.4, eos_token_id=[0], seed=3),
        ]
        for config in configs:
            config.verify_max_new_tokens()
            config.finalize()
        logits = torch.tensor(
            [
                [[5.0, 4.0, 3.0, 2.0], [2.0, 5.0, 4.0, 3.0]],
                [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]],
                [[4.0, 3.0, 2.0, 1.0], [1.0, 4.0, 3.0, 2.0]],
                [[3.0, 2.0, 1.0, 0.0], [0.0, 3.0, 2.0, 1.0]],
            ]
        )
        samplers = [Sampler(config, prompt) for config in configs]

        outputs, valid = sample_requests(samplers, [prompt] * len(samplers), logits)

        self.assertTrue(valid.all())
        self.assertIsNone(outputs[1].probs)
        for row in (0, 2, 3):
            expected = sample(
                Sampler(configs[row], prompt),
                prompt,
                logits[row : row + 1],
            )
            self.assertEqual(outputs[row].probs, expected.probs)

    def test_greedy_ignores_random_filters_in_mixed_batch(self):
        prompt = torch.tensor([[1]])
        greedy = SamplingConfig(
            do_sample=False,
            temperature=0.7,
            top_p=0.1,
            return_logprobs=True,
            eos_token_id=[0],
        )
        random_config = SamplingConfig(
            do_sample=True,
            temperature=0.7,
            top_p=0.1,
            eos_token_id=[0],
            seed=3,
        )
        for config in (greedy, random_config):
            config.verify_max_new_tokens()
            config.finalize()

        logits = torch.tensor([[5.0, 5.0, 0.0], [1.0, 2.0, 3.0]])
        outputs, valid = sample_requests(
            [Sampler(greedy, prompt), Sampler(random_config, prompt)],
            [prompt, prompt],
            logits,
        )

        self.assertTrue(valid.all())
        self.assertEqual(outputs[0].next_tokens, torch.tensor([[0]]))
        self.assertEqual(
            outputs[0].probs,
            torch.softmax(logits[:1], dim=-1),
        )

    def test_greedy_near_tie_uses_logits_in_mixed_batch(self):
        prompt = torch.tensor([[1]])
        greedy = SamplingConfig(do_sample=False, eos_token_id=[0])
        with_logprobs = SamplingConfig(
            do_sample=False,
            return_logprobs=True,
            eos_token_id=[0],
        )
        for config in (greedy, with_logprobs):
            config.verify_max_new_tokens()
            config.finalize()

        outputs, valid = sample_requests(
            [Sampler(greedy, prompt), Sampler(with_logprobs, prompt)],
            [prompt, prompt],
            torch.tensor([[0.0, 1e-8], [1.0, 2.0]]),
        )

        self.assertTrue(valid.all())
        self.assertEqual(outputs[0].next_tokens, torch.tensor([[1]]))

    def test_distributions_only_compute_requested_rows(self):
        prompt = torch.tensor([[1]])
        plain = SamplingConfig(do_sample=False, eos_token_id=[0])
        with_logprobs = SamplingConfig(
            do_sample=False,
            return_logprobs=True,
            eos_token_id=[0],
        )
        for config in (plain, with_logprobs):
            config.verify_max_new_tokens()
            config.finalize()
        samplers = [Sampler(plain, prompt) for _ in range(3)]
        samplers.append(Sampler(with_logprobs, prompt))

        with patch("torch.softmax", wraps=torch.softmax) as softmax:
            outputs, valid = sample_requests(
                samplers,
                [prompt] * 4,
                torch.randn(4, 8),
            )

        self.assertTrue(valid.all())
        self.assertEqual(softmax.call_args.args[0].shape[0], 1)
        self.assertTrue(all(output.probs is None for output in outputs[:3]))
        self.assertIsNotNone(outputs[3].logprobs)

    def test_tensor_logits_batch_must_match_sampler_count(self):
        prompt = torch.tensor([[1]])
        config = SamplingConfig(do_sample=False, eos_token_id=[0])
        config.verify_max_new_tokens()
        config.finalize()

        with self.assertRaisesRegex(
            ValueError, "logits batch size must match samplers"
        ):
            sample_requests(
                [Sampler(config, prompt)],
                [prompt],
                torch.ones(2, 4),
            )

    def test_invalid_random_request_does_not_consume_group_rng(self):
        prompt = torch.tensor([[1]])
        config = SamplingConfig(
            do_sample=True,
            temperature=1.0,
            eos_token_id=[0],
            seed=2,
        )
        config.verify_max_new_tokens()
        config.finalize()
        samplers = [Sampler(config, prompt), Sampler(config, prompt)]
        samplers[1].share_rng_with(samplers[0])
        reference = torch.multinomial(
            torch.softmax(torch.tensor([[0.0, 1.0, 2.0]]), dim=-1),
            num_samples=1,
            generator=torch.Generator().manual_seed(2),
        )

        outputs, valid = sample_requests(
            samplers,
            [prompt, prompt],
            torch.tensor([[torch.nan, 0.0, 0.0], [0.0, 1.0, 2.0]]),
        )

        self.assertEqual(valid, torch.tensor([False, True]))
        self.assertEqual(outputs[1].next_tokens, reference)

    def test_greedy_fast_path_matches_slow_path(self):
        """Greedy fast path produces same tokens as full pipeline."""
        test_input = torch.tensor([[0, 1, 2, 3, 4]])
        logits = torch.randn(1, 10)

        # Fast path (default greedy)
        fast_config = SamplingConfig(do_sample=False, eos_token_id=[0])
        fast_config.verify_max_new_tokens()
        fast_config.finalize()
        fast_sampler = Sampler(fast_config, test_input)
        fast_out = sample(fast_sampler, test_input, logits.clone())

        # Slow path (greedy + return_logprobs forces slow path)
        slow_config = SamplingConfig(
            do_sample=False, return_logprobs=True, eos_token_id=[0]
        )
        slow_config.verify_max_new_tokens()
        slow_config.finalize()
        slow_sampler = Sampler(slow_config, test_input)
        slow_out = sample(slow_sampler, test_input, logits.clone())

        self.assertEqual(fast_out.next_tokens, slow_out.next_tokens)
        self.assertIsNone(fast_out.probs)
        self.assertIsNotNone(slow_out.probs)

    def test_frequency_penalty_application(self):
        prompt_tokens = torch.tensor([[0, 1, 2, 3, 4]])
        prompt_and_output = torch.tensor([[0, 1, 2, 3, 4, 2, 2, 3]])

        config = SamplingConfig(
            max_new_tokens=50,
            do_sample=True,
            temperature=0,
            eos_token_id=3,
            frequency_penalty=0.5,
            return_probs=True,
        )
        config.verify_max_new_tokens()
        config.finalize()
        sampler = Sampler(config, prompt_tokens)

        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])

        output = sample(sampler, prompt_and_output, logits)

        # Output tokens are indices [5:] = [2, 2, 3]
        # Token 2 appears 2 times, token 3 appears 1 time
        expected_logits = logits.clone()
        bin_counts = torch.zeros_like(expected_logits)
        output_tokens = prompt_and_output[:, prompt_tokens.shape[-1] :]
        bin_counts.scatter_add_(
            1,
            output_tokens,
            torch.ones_like(output_tokens, dtype=expected_logits.dtype),
        )
        expected_logits = expected_logits - 0.5 * bin_counts
        expected_probs = torch.softmax(expected_logits, dim=-1, dtype=torch.float)
        self.assertEqual(expected_probs, output.probs)
