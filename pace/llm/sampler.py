# *******************************************************************************
# Modifications Copyright (c) 2026 Advanced Micro Devices, Inc. All rights
# reserved. Notified per clause 4(b) of the license.
# Portions of this file consist of AI-generated content
# *******************************************************************************

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import math

from pace.llm.configs import SamplingConfig, SamplingMode
from pace.llm.outputs import SamplerOutput


class _Filter:
    rows: torch.Tensor

    @property
    def enabled(self) -> bool:
        return self.rows.shape[0] > 0


@dataclass
class TopKFilter(_Filter):
    rows: torch.Tensor
    values: torch.Tensor
    groups: Sequence[Tuple[int, torch.Tensor]] = ()


@dataclass
class TopPFilter(_Filter):
    rows: torch.Tensor
    values: torch.Tensor


@dataclass
class MinPFilter(_Filter):
    rows: torch.Tensor
    values: torch.Tensor


def _build_filters(
    configs: Sequence[SamplingConfig],
    random_rows: Sequence[bool],
    distribution_requests: Sequence[int],
    candidates: int,
    device: torch.device,
) -> Tuple[TopKFilter, TopPFilter, MinPFilter]:
    top_k_entries = []
    top_p_entries = []
    min_p_entries = []
    for offset, row in enumerate(distribution_requests):
        if not random_rows[row]:
            continue
        config = configs[row]
        for candidate in range(candidates):
            flat_row = offset * candidates + candidate
            if config.top_k > 0:
                value = min(config.top_k, torch.iinfo(torch.int64).max)
                top_k_entries.append((flat_row, value))
            if config.top_p < 1.0:
                top_p_entries.append((flat_row, config.top_p))
            if config.min_p > 0.0:
                min_p_entries.append((flat_row, config.min_p))

    def tensors(entries, dtype):
        rows, values = zip(*entries) if entries else ((), ())
        return (
            torch.tensor(rows, dtype=torch.long, device=device),
            torch.tensor(values, dtype=dtype, device=device),
        )

    top_k_rows, top_k_values = tensors(top_k_entries, torch.long)
    group_rows = defaultdict(list)
    for row, value in top_k_entries:
        group_rows[value].append(row)
    top_p_rows, top_p_values = tensors(top_p_entries, torch.float32)
    min_p_rows, min_p_values = tensors(min_p_entries, torch.float32)
    return (
        TopKFilter(
            rows=top_k_rows,
            values=top_k_values,
            groups=[
                (value, torch.tensor(rows, dtype=torch.long, device=device))
                for value, rows in group_rows.items()
            ],
        ),
        TopPFilter(
            rows=top_p_rows,
            values=top_p_values,
        ),
        MinPFilter(
            rows=min_p_rows,
            values=min_p_values,
        ),
    )


@dataclass
class BatchSamplingConfig:
    samplers: Sequence["Sampler"]
    histories: Sequence[torch.Tensor]
    repeated_temperatures: Optional[torch.Tensor]
    top_k: TopKFilter
    top_p: TopPFilter
    min_p: MinPFilter
    distribution_requests: Sequence[int]
    distribution_offsets: Dict[int, int]
    distribution_flat_rows: Optional[torch.Tensor]
    frequency_penalties: Optional[torch.Tensor]
    random_rows: Sequence[bool]
    all_greedy: bool
    has_penalties: bool
    return_logprobs: Sequence[bool]
    eos_token_ids: Sequence[torch.Tensor]
    generators: Sequence[Optional[torch.Generator]]

    @classmethod
    def from_requests(
        cls,
        samplers: Sequence["Sampler"],
        histories: Sequence[torch.Tensor],
        device: torch.device,
        candidates: int = 1,
    ) -> "BatchSamplingConfig":
        if len(samplers) != len(histories):
            raise ValueError("samplers and histories must have equal length")
        configs = [sampler.sampling_config for sampler in samplers]
        random_rows = [
            config.sampling_mode == SamplingMode.RANDOM_SAMPLING for config in configs
        ]
        has_penalties = any(
            sampler.repetition_penalty != 1.0 or sampler.frequency_penalty != 0.0
            for sampler in samplers
        )
        has_frequency_penalties = any(
            sampler.frequency_penalty != 0.0 for sampler in samplers
        )
        distribution_requests = [
            row
            for row in range(len(samplers))
            if random_rows[row]
            or configs[row].return_probs
            or configs[row].return_logprobs
        ]
        distribution_offsets = {
            row: offset for offset, row in enumerate(distribution_requests)
        }
        needs_distributions = bool(distribution_requests)
        distribution_request_rows = torch.tensor(
            distribution_requests,
            dtype=torch.long,
            device=device,
        )
        distribution_flat_rows = (
            (
                distribution_request_rows.unsqueeze(1) * candidates
                + torch.arange(candidates, device=device)
            ).reshape(-1)
            if needs_distributions
            else None
        )

        def repeated(values, dtype):
            if not needs_distributions:
                return None
            return torch.tensor(values, dtype=dtype, device=device).repeat_interleave(
                candidates
            )

        top_k, top_p, min_p = _build_filters(
            configs,
            random_rows,
            distribution_requests,
            candidates,
            device,
        )
        return cls(
            samplers=samplers,
            histories=histories,
            repeated_temperatures=repeated(
                [
                    configs[row].temperature if random_rows[row] else 1.0
                    for row in distribution_requests
                ],
                torch.float32,
            ),
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            distribution_requests=distribution_requests,
            distribution_offsets=distribution_offsets,
            distribution_flat_rows=distribution_flat_rows,
            frequency_penalties=(
                torch.tensor(
                    [sampler.frequency_penalty for sampler in samplers],
                    dtype=torch.float32,
                    device=device,
                )
                if has_frequency_penalties
                else None
            ),
            random_rows=random_rows,
            all_greedy=not any(random_rows),
            has_penalties=has_penalties,
            return_logprobs=[config.return_logprobs for config in configs],
            eos_token_ids=[config.eos_token_id for config in configs],
            generators=[
                sampler._generator_for(device) if random_rows[index] else None
                for index, sampler in enumerate(samplers)
            ],
        )


class Sampler(object):
    """
    Sampler class to sample from the model's output logits. The sampler can be configured to use
    different sampling strategies like Greedy Search, Random Sampling, Top-k, Top-p, Min-p sampling.

    Args:
        sampling_config: SamplingConfig object with sampling configuration.
    """

    def __init__(
        self,
        sampling_config: SamplingConfig,
        input_encodings: torch.Tensor,
    ) -> None:
        self.sampling_config = sampling_config
        self._sampling_seed = sampling_config.sampling_seed
        self._generators: Dict[str, torch.Generator] = {}
        self.repetition_penalty = self.sampling_config.repetition_penalty
        self.frequency_penalty = self.sampling_config.frequency_penalty
        self.initial_input_length = input_encodings.shape[-1]

    def _generator_for(self, device: torch.device) -> Optional[torch.Generator]:
        if self._sampling_seed is None:
            return None
        key = str(device)
        generator = self._generators.get(key)
        if generator is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(self._sampling_seed)
            self._generators[key] = generator
        return generator

    def share_rng_with(self, other: "Sampler") -> None:
        if self._sampling_seed == other._sampling_seed:
            self._generators = other._generators

    @staticmethod
    def _apply_repetition_penalty(
        logits: torch.Tensor,
        rows: torch.Tensor,
        tokens: torch.Tensor,
        penalties: torch.Tensor,
    ) -> torch.Tensor:
        selected = logits[rows, tokens]
        logits[rows, tokens] = torch.where(
            selected > 0,
            selected / penalties,
            selected * penalties,
        )
        return logits

    @staticmethod
    def _apply_frequency_penalty(
        logits: torch.Tensor,
        flat_ids: torch.Tensor,
        frequency_penalties: torch.Tensor,
        candidates: int,
    ) -> torch.Tensor:
        vocab_size = logits.shape[-1]
        unique_ids, counts = torch.unique(flat_ids, return_counts=True)
        rows = torch.div(unique_ids, vocab_size, rounding_mode="floor")
        tokens = unique_ids.remainder(vocab_size)
        request_rows = torch.div(rows, candidates, rounding_mode="floor")
        logits[rows, tokens] -= frequency_penalties[request_rows] * counts.to(
            logits.dtype
        )
        return logits

    @staticmethod
    def _apply_min_tokens(
        logits: torch.Tensor,
        rows: torch.Tensor,
        tokens: torch.Tensor,
        copy: bool,
    ) -> torch.Tensor:
        if copy:
            logits = logits.clone()
        logits[rows, tokens] = -math.inf
        return logits

    @staticmethod
    def _apply_temperature(
        logits: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> torch.Tensor:
        return logits / temperatures.unsqueeze(1)

    @staticmethod
    def _apply_top_k(
        logits: torch.Tensor,
        metadata: TopKFilter,
    ) -> torch.Tensor:
        vocab_size = logits.shape[-1]
        if logits.device.type == "cpu":
            return torch.ops.pace.topk_(logits, metadata.rows, metadata.values)

        for value, value_rows in metadata.groups:
            value = min(value, vocab_size)
            if value >= vocab_size:
                continue
            value_logits = logits[value_rows]
            thresholds = torch.topk(value_logits, value, dim=-1).values[:, -1:]
            logits[value_rows] = value_logits.masked_fill(
                value_logits < thresholds,
                torch.finfo(logits.dtype).min,
            )
        return logits

    @staticmethod
    def _apply_top_p(
        logits: torch.Tensor,
        metadata: TopPFilter,
    ) -> torch.Tensor:
        row_logits = logits[metadata.rows]
        sorted_logits, sorted_indices = torch.sort(row_logits, descending=False)
        cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cumulative_probs <= (1 - metadata.values.unsqueeze(1))
        remove[:, -1:] = False
        remove = torch.zeros_like(remove).scatter_(1, sorted_indices, remove)
        logits[metadata.rows] = row_logits.masked_fill(
            remove, torch.finfo(logits.dtype).min
        )
        return logits

    @staticmethod
    def _apply_min_p(
        logits: torch.Tensor,
        metadata: MinPFilter,
    ) -> torch.Tensor:
        row_logits = logits[metadata.rows]
        probs = torch.softmax(row_logits, dim=-1)
        thresholds = (
            metadata.values.unsqueeze(1) * probs.max(dim=-1, keepdim=True).values
        )
        remove = probs < thresholds
        logits[metadata.rows] = row_logits.masked_fill(
            remove, torch.finfo(logits.dtype).min
        )
        return logits

    @staticmethod
    def sample(
        logits: Union[torch.Tensor, Sequence[torch.Tensor]],
        batch_config: BatchSamplingConfig,
    ) -> Tuple[Sequence[SamplerOutput], torch.Tensor]:
        batch_size = len(batch_config.samplers)
        if isinstance(logits, torch.Tensor):
            if logits.shape[0] != batch_size:
                raise ValueError("logits batch size must match samplers")
            batched_logits = logits
        else:
            if len(logits) != batch_size:
                raise ValueError("logits and samplers must have equal length")
            shapes = {tuple(row.shape[1:]) for row in logits}
            if len(shapes) != 1:
                raise ValueError("all logits rows must have equal shapes")
            batched_logits = torch.cat(list(logits))

        speculative = batched_logits.dim() == 3
        candidates = batched_logits.shape[1] if speculative else 1
        vocab_size = batched_logits.shape[-1]
        # max() propagates NaN, so a row holds a NaN iff its max is NaN. The same
        # pass yields the greedy tokens unless the logits change below; it is one
        # read of the logits instead of isnan().any() plus argmax.
        row_max, row_argmax = batched_logits.reshape(-1, vocab_size).max(dim=-1)
        valid = ~torch.isnan(row_max).reshape(batch_size, -1).any(dim=-1)
        logits_changed = not bool(valid.all())
        if logits_changed:
            batched_logits = torch.where(
                valid.reshape(batch_size, *([1] * (batched_logits.dim() - 1))),
                batched_logits,
                torch.zeros_like(batched_logits),
            )

        has_penalties = batch_config.has_penalties
        needs_distributions = bool(batch_config.distribution_requests)
        if has_penalties or needs_distributions:
            batched_logits = batched_logits.to(dtype=torch.float32, copy=True)

        flat_logits = batched_logits.reshape(batch_size * candidates, vocab_size)
        repetition_rows = []
        repetition_tokens = []
        repetition_values = []
        frequency_ids = []
        eos_rows = []
        eos_tokens = []
        for row, (sampler, history, eos_ids) in enumerate(
            zip(
                batch_config.samplers,
                batch_config.histories,
                batch_config.eos_token_ids,
            )
        ):
            history = history.reshape(-1)
            history_length = history.numel()
            uses_history_values = (
                sampler.repetition_penalty != 1.0 or sampler.frequency_penalty != 0.0
            )
            history_values = (
                history.to(flat_logits.device) if uses_history_values else None
            )
            min_token_limit = (
                sampler.initial_input_length + sampler.sampling_config.min_new_tokens
            )
            needs_eos_mask = history_length < min_token_limit
            invalid_history = bool(
                uses_history_values
                and history_length
                and bool(
                    (history_values < 0).any() or (history_values >= vocab_size).any()
                )
            )
            invalid_eos = bool(
                needs_eos_mask
                and eos_ids.numel()
                and bool((eos_ids < 0).any() or (eos_ids >= vocab_size).any())
            )
            if invalid_history or invalid_eos:
                valid[row] = False
                continue
            masked_eos_ids = (
                eos_ids.to(flat_logits.device)
                if needs_eos_mask and eos_ids.numel()
                else eos_ids
            )
            for candidate in range(candidates):
                flat_row = row * candidates + candidate
                if sampler.repetition_penalty != 1.0:
                    repetition_rows.append(
                        torch.full_like(history_values, flat_row, dtype=torch.long)
                    )
                    repetition_tokens.append(history_values)
                    repetition_values.append(
                        torch.full(
                            (history_length,),
                            sampler.repetition_penalty,
                            dtype=flat_logits.dtype,
                            device=flat_logits.device,
                        )
                    )
                if sampler.frequency_penalty != 0.0:
                    output_tokens = history_values[sampler.initial_input_length :]
                    if output_tokens.numel():
                        frequency_ids.append(output_tokens + flat_row * vocab_size)
                if (
                    masked_eos_ids.numel()
                    and history_length + candidate < min_token_limit
                ):
                    eos_rows.append(
                        torch.full(
                            (masked_eos_ids.numel(),),
                            flat_row,
                            dtype=torch.long,
                            device=flat_logits.device,
                        )
                    )
                    eos_tokens.append(masked_eos_ids)

        if repetition_rows:
            flat_logits = Sampler._apply_repetition_penalty(
                flat_logits,
                torch.cat(repetition_rows),
                torch.cat(repetition_tokens),
                torch.cat(repetition_values),
            )
        if frequency_ids:
            assert batch_config.frequency_penalties is not None
            flat_logits = Sampler._apply_frequency_penalty(
                flat_logits,
                torch.cat(frequency_ids),
                batch_config.frequency_penalties,
                candidates,
            )
        if eos_rows:
            flat_logits = Sampler._apply_min_tokens(
                flat_logits,
                torch.cat(eos_rows),
                torch.cat(eos_tokens),
                copy=not has_penalties and not needs_distributions,
            )

        if logits_changed or repetition_rows or frequency_ids or eos_rows:
            row_argmax = flat_logits.max(dim=-1).indices
        greedy_tokens = row_argmax.unsqueeze(-1)
        distribution_requests = batch_config.distribution_requests
        distribution_offsets = batch_config.distribution_offsets
        if distribution_requests:
            assert batch_config.distribution_flat_rows is not None
            assert batch_config.repeated_temperatures is not None
            distribution_logits = flat_logits[batch_config.distribution_flat_rows]
            distribution_logits = Sampler._apply_temperature(
                distribution_logits, batch_config.repeated_temperatures
            )
            if batch_config.top_k.enabled:
                distribution_logits = Sampler._apply_top_k(
                    distribution_logits,
                    batch_config.top_k,
                )
            if batch_config.top_p.enabled:
                distribution_logits = Sampler._apply_top_p(
                    distribution_logits,
                    batch_config.top_p,
                )
            if batch_config.min_p.enabled:
                distribution_logits = Sampler._apply_min_p(
                    distribution_logits,
                    batch_config.min_p,
                )
            distribution_probs = torch.softmax(
                distribution_logits, dim=-1, dtype=torch.float
            )
            distribution_logprobs = torch.log_softmax(
                distribution_logits, dim=-1, dtype=torch.float
            )
            distribution_valid = (
                torch.isfinite(distribution_probs)
                .reshape(len(distribution_requests), -1)
                .all(dim=-1)
            )
            valid[batch_config.distribution_requests] &= distribution_valid
        else:
            distribution_probs = None
            distribution_logprobs = None

        next_tokens = greedy_tokens.clone()
        if not batch_config.all_greedy:
            valid_rows = valid.cpu().tolist()
            generator_groups = defaultdict(list)
            for row, (is_random, generator) in enumerate(
                zip(batch_config.random_rows, batch_config.generators)
            ):
                if not is_random or not valid_rows[row]:
                    continue
                generator_groups[id(generator)].append(
                    (row, distribution_offsets[row], generator)
                )
            for entries in generator_groups.values():
                target_rows = torch.tensor(
                    [
                        row * candidates + candidate
                        for row, _, _ in entries
                        for candidate in range(candidates)
                    ],
                    dtype=torch.long,
                    device=flat_logits.device,
                )
                source_rows = torch.tensor(
                    [
                        offset * candidates + candidate
                        for _, offset, _ in entries
                        for candidate in range(candidates)
                    ],
                    dtype=torch.long,
                    device=flat_logits.device,
                )
                next_tokens[target_rows] = torch.multinomial(
                    distribution_probs[source_rows],
                    num_samples=1,
                    generator=entries[0][2],
                )

        outputs = []
        for row in range(batch_size):
            start = row * candidates
            end = start + candidates
            token_row = next_tokens[start:end]
            distribution_offset = distribution_offsets.get(row)
            if distribution_offset is None:
                prob_row = None
                logprob_row = None
            else:
                distribution_start = distribution_offset * candidates
                distribution_end = distribution_start + candidates
                prob_row = distribution_probs[distribution_start:distribution_end]
                logprob_row = (
                    distribution_logprobs[distribution_start:distribution_end]
                    if batch_config.random_rows[row]
                    or batch_config.return_logprobs[row]
                    else None
                )
            if speculative:
                token_row = token_row.reshape(1, candidates, 1)
                if prob_row is not None:
                    prob_row = prob_row.reshape(1, candidates, vocab_size)
                if logprob_row is not None:
                    logprob_row = logprob_row.reshape(1, candidates, vocab_size)
            outputs.append(SamplerOutput(token_row, prob_row, logprob_row))
        return outputs, valid
