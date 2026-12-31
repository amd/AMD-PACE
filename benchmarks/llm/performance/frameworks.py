# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import time
from abc import ABC, abstractmethod
from statistics import fmean

import torch
from transformers import BatchEncoding

from datastructs import GenerationArgs, GeneratorOutput, ModelArgs, TokenArgs
from metrics import TokenLatencyStreamer
from utils import PACE_LLM_ASSERT, suppress_logging_fn


class BenchmarkOfflineFramework(ABC):
    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def generate(self, inputs: BatchEncoding) -> GeneratorOutput:
        pass


class HuggingFaceOfflineFramework(BenchmarkOfflineFramework):
    def __init__(
        self,
        model_args: ModelArgs,
        generation_args: GenerationArgs,
        token_args: TokenArgs,
    ):
        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name, torch_dtype=model_args.dtype
        )
        if generation_args.manual_seed is not None:
            from transformers import set_seed

            set_seed(generation_args.manual_seed)

        self.token_args = token_args
        self.streamer = TokenLatencyStreamer() if token_args != TokenArgs() else None
        self.gen_kwargs = {
            "max_new_tokens": generation_args.output_tokens,
            "min_new_tokens": generation_args.output_tokens,
            "streamer": self.streamer,
            "do_sample": generation_args.do_sample and model_args.spec_config is None,
        }

    def generate(self, inputs: torch.Tensor) -> GeneratorOutput:
        inputs, attention_mask = inputs["input_ids"], inputs["attention_mask"]
        self.gen_kwargs["attention_mask"] = attention_mask
        start_time = time.perf_counter()
        out = self.model.generate(inputs, **self.gen_kwargs)
        end_time = time.perf_counter()
        ttft = (
            self.streamer.end_time_first_token - start_time
            if self.token_args.time_to_first_token
            else None
        )
        time_per_tokens = (
            self.streamer.time_per_tokens if self.token_args.time_per_tokens else None
        )
        return GeneratorOutput(
            total_time=end_time - start_time,
            time_per_tokens=time_per_tokens,
            ttft=ttft,
            input_tokens=inputs.shape[1],
            total_tokens=out.shape[1],
        )


class PACEOfflineFramework(BenchmarkOfflineFramework):
    def __init__(
        self,
        model_args: ModelArgs,
        generation_args: GenerationArgs,
        token_args: TokenArgs,
    ):
        from pace.llm import (
            KVCacheType,
            LLMModel,
            OperatorConfig,
            PardSpecDecodeConfig,
            SamplingConfig,
        )

        cache_types = {
            "BMC": KVCacheType.BMC,
            "SLAB_POOL": KVCacheType.SLAB_POOL,
            "PAGED": KVCacheType.PAGED,
        }
        kv_cache_type = cache_types.get(
            generation_args.kv_cache_type.upper(), KVCacheType.DYNAMIC
        )
        spec_config = None
        if model_args.spec_config is not None:
            spec_config = PardSpecDecodeConfig(
                model_name_or_path=model_args.spec_config["model_name"],
                num_speculative_tokens=model_args.spec_config["num_speculated_tokens"],
            )
        self.model = LLMModel(
            model_args.model_name,
            dtype=model_args.dtype,
            kv_cache_type=kv_cache_type,
            opconfig=OperatorConfig(**model_args.llm_operators),
            spec_config=spec_config,
        )
        self.token_args = token_args
        self.streamer = TokenLatencyStreamer() if token_args != TokenArgs() else None
        self.sampling_config = SamplingConfig(
            max_new_tokens=generation_args.output_tokens,
            min_new_tokens=generation_args.output_tokens,
            streamer=self.streamer,
            do_sample=generation_args.do_sample and spec_config is None,
            temperature=(
                torch.rand(1).item()
                if generation_args.do_sample and spec_config is None
                else 0
            ),
            seed=generation_args.manual_seed,
        )

    @suppress_logging_fn
    def generate(self, inputs: BatchEncoding) -> GeneratorOutput:
        start_time = time.perf_counter()
        out = self.model.generate(
            inputs, self.sampling_config, text_streamer=self.streamer
        )
        end_time = time.perf_counter()
        ttft = (
            self.streamer.end_time_first_token - start_time
            if self.token_args.time_to_first_token
            else None
        )
        time_per_tokens = (
            self.streamer.time_per_tokens if self.token_args.time_per_tokens else None
        )
        return GeneratorOutput(
            total_time=end_time - start_time,
            ttft=ttft,
            time_per_tokens=time_per_tokens,
            input_tokens=inputs["input_ids"].shape[1],
            total_tokens=out.output_token_ids.shape[1],
            mean_accepted_tokens=(
                out.speculative_stats.mean_accepted_tokens
                if out.speculative_stats
                else None
            ),
        )


class VLLMOfflineFramework(BenchmarkOfflineFramework):
    def __init__(
        self,
        model_args: ModelArgs,
        generation_args: GenerationArgs,
        token_args: TokenArgs,
    ):
        from vllm import LLM, SamplingParams

        speculative_config = None
        if model_args.spec_config is not None:
            speculative_config = {
                "model": model_args.spec_config["model_name"],
                "num_speculative_tokens": model_args.spec_config[
                    "num_speculated_tokens"
                ],
                "method": "draft_model",
                "parallel_drafting": True,
            }
        llm_kwargs = {
            "dtype": model_args.dtype,
            "seed": (
                generation_args.manual_seed
                if generation_args.manual_seed is not None
                else 1
            ),
            "enable_prefix_caching": False,
            "disable_log_stats": not token_args.time_to_first_token,
            "speculative_config": speculative_config,
        }
        try:
            self.model = LLM(model_args.model_name, **llm_kwargs)
        except TypeError as error:
            if "disable_log_stats" not in str(error):
                raise
            llm_kwargs.pop("disable_log_stats")
            self.model = LLM(model_args.model_name, **llm_kwargs)

        self.sampling_params = SamplingParams(
            max_tokens=generation_args.output_tokens,
            min_tokens=generation_args.output_tokens,
            temperature=(
                0.0
                if speculative_config is not None or not generation_args.do_sample
                else torch.rand(1).item()
            ),
        )
        self.token_args = token_args

    def generate(self, inputs: BatchEncoding) -> GeneratorOutput:
        from vllm.inputs import TokensPrompt

        inputs = inputs["input_ids"]
        prompts = [
            TokensPrompt(prompt_token_ids=prompt_token_ids.tolist())
            for prompt_token_ids in inputs
        ]
        start_time = time.perf_counter()
        out = self.model.generate(prompts, self.sampling_params, use_tqdm=False)
        end_time = time.perf_counter()
        ttft = None
        if self.token_args.time_to_first_token:
            ttfts = []
            for response in out:
                metrics = response.metrics
                latency = getattr(metrics, "first_token_latency", None)
                if latency is None:
                    latency = metrics.first_token_time - metrics.arrival_time
                ttfts.append(latency)
            ttft = fmean(ttfts)
        output_tokens = torch.tensor(
            [response.outputs[0].token_ids for response in out]
        ).shape[-1]
        return GeneratorOutput(
            total_time=end_time - start_time,
            ttft=ttft,
            time_per_tokens=[],
            input_tokens=inputs.shape[1],
            total_tokens=inputs.shape[1] + output_tokens,
        )


class VLLMZenTorchOfflineFramework(VLLMOfflineFramework):
    def __init__(
        self,
        model_args: ModelArgs,
        generation_args: GenerationArgs,
        token_args: TokenArgs,
    ):
        import zentorch  # noqa: F401

        super().__init__(model_args, generation_args, token_args)


class ZenTorchOfflineFramework(BenchmarkOfflineFramework):
    def __init__(
        self,
        model_args: ModelArgs,
        generation_args: GenerationArgs,
        token_args: TokenArgs,
    ):
        import zentorch
        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(
            model_args.model_name, torch_dtype=model_args.dtype
        )
        if generation_args.manual_seed is not None:
            from transformers import set_seed

            set_seed(generation_args.manual_seed)

        self.token_args = token_args
        self.streamer = TokenLatencyStreamer() if token_args != TokenArgs() else None
        self.gen_kwargs = {
            "max_new_tokens": generation_args.output_tokens,
            "min_new_tokens": generation_args.output_tokens,
            "streamer": self.streamer,
            "do_sample": generation_args.do_sample and model_args.spec_config is None,
        }
        self.model = zentorch.llm.optimize(self.model, self.model.dtype)
        self.model.forward = torch.compile(self.model.forward, backend="zentorch")

    def generate(self, inputs: torch.Tensor) -> GeneratorOutput:
        inputs, attention_mask = inputs["input_ids"], inputs["attention_mask"]
        self.gen_kwargs["attention_mask"] = attention_mask
        start_time = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(inputs, **self.gen_kwargs)
        end_time = time.perf_counter()
        ttft = (
            self.streamer.end_time_first_token - start_time
            if self.token_args.time_to_first_token
            else None
        )
        time_per_tokens = (
            self.streamer.time_per_tokens if self.token_args.time_per_tokens else None
        )
        return GeneratorOutput(
            total_time=end_time - start_time,
            time_per_tokens=time_per_tokens,
            ttft=ttft,
            input_tokens=inputs.shape[1],
            total_tokens=out.shape[1],
        )


def create_framework(
    framework: str,
    model_args: ModelArgs,
    generation_args: GenerationArgs,
    token_args: TokenArgs,
) -> BenchmarkOfflineFramework:
    framework_types = {
        "hf": HuggingFaceOfflineFramework,
        "pace": PACEOfflineFramework,
        "vllm": VLLMOfflineFramework,
        "vllm_zentorch": VLLMZenTorchOfflineFramework,
        "zentorch": ZenTorchOfflineFramework,
    }
    PACE_LLM_ASSERT(framework in framework_types, f"Unsupported framework: {framework}")
    return framework_types[framework](model_args, generation_args, token_args)
