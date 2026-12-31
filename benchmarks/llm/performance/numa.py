# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from datastructs import MultiInstanceArgs
from utils import PACE_LLM_ASSERT


@dataclass(frozen=True)
class InstanceBinding:
    physcpubind: str
    membind: str
    num_threads: int


def parse_cpu_spec(spec: str) -> List[int]:
    cpus = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        PACE_LLM_ASSERT(part, f"Invalid empty CPU range in '{spec}'.")
        if "-" in part:
            lo_raw, hi_raw = part.split("-", 1)
            lo, hi = int(lo_raw), int(hi_raw)
            PACE_LLM_ASSERT(lo <= hi, f"Invalid CPU range '{part}'.")
            cpus.extend(range(lo, hi + 1))
        else:
            cpus.append(int(part))
    PACE_LLM_ASSERT(
        len(cpus) == len(set(cpus)), f"CPU binding '{spec}' contains duplicates."
    )
    return cpus


def format_cpu_spec(cpus: List[int]) -> str:
    ranges = []
    start = previous = cpus[0]
    for cpu in cpus[1:]:
        if cpu != previous + 1:
            ranges.append((start, previous))
            start = cpu
        previous = cpu
    ranges.append((start, previous))
    return ",".join(str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in ranges)


def _expand_override(
    value: Optional[str], num_instances: int, *, allow_broadcast: bool
) -> Optional[List[str]]:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(";")]
    if allow_broadcast and len(parts) == 1:
        return parts * num_instances
    PACE_LLM_ASSERT(
        len(parts) == num_instances,
        f"Expected {num_instances} semicolon-separated values, got {len(parts)}.",
    )
    PACE_LLM_ASSERT(all(parts), "Binding values cannot be empty.")
    return parts


def _numa_node_for_cpu(cpu_id: int) -> str:
    cpu_dir = Path(f"/sys/devices/system/cpu/cpu{cpu_id}")
    try:
        nodes = sorted(
            entry.name[4:]
            for entry in cpu_dir.iterdir()
            if entry.name.startswith("node") and entry.name[4:].isdigit()
        )
    except OSError:
        nodes = []
    return nodes[0] if nodes else "0"


def _derive_membind(cpu_spec: str) -> str:
    nodes = {_numa_node_for_cpu(cpu_id) for cpu_id in parse_cpu_spec(cpu_spec)}
    return ",".join(sorted(nodes, key=int))


def resolve_bindings(config: MultiInstanceArgs) -> List[InstanceBinding]:
    core_overrides = _expand_override(
        config.numa_corebind, config.num_instances, allow_broadcast=False
    )
    if core_overrides is None:
        allowed = sorted(os.sched_getaffinity(0))
        PACE_LLM_ASSERT(
            config.total_cores <= len(allowed),
            f"total_cores={config.total_cores} exceeds the {len(allowed)} CPUs "
            "this process is allowed to use.",
        )
        quotient, remainder = divmod(config.total_cores, config.num_instances)
        core_overrides = []
        start = 0
        for instance_id in range(config.num_instances):
            count = quotient + (1 if instance_id < remainder else 0)
            core_overrides.append(format_cpu_spec(allowed[start : start + count]))
            start += count

    seen_cpus = set()
    for spec in core_overrides:
        cpus = set(parse_cpu_spec(spec))
        overlap = seen_cpus & cpus
        PACE_LLM_ASSERT(
            not overlap, f"CPU bindings overlap on cores {sorted(overlap)}."
        )
        seen_cpus.update(cpus)

    mem_overrides = _expand_override(
        config.numa_membind, config.num_instances, allow_broadcast=True
    )
    if mem_overrides is None:
        mem_overrides = [_derive_membind(spec) for spec in core_overrides]

    return [
        InstanceBinding(
            physcpubind=core_spec,
            membind=mem_spec,
            num_threads=len(parse_cpu_spec(core_spec)),
        )
        for core_spec, mem_spec in zip(core_overrides, mem_overrides)
    ]


def worker_env(binding: InstanceBinding, authkey: bytes) -> Dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(binding.num_threads)
    env["OMP_WAIT_POLICY"] = "active"
    env["PACE_BENCH_AUTHKEY"] = authkey.hex()
    # Overrides parent/auto so vLLM OpenMP stays on this instance's cores.
    env["VLLM_CPU_OMP_THREADS_BIND"] = binding.physcpubind
    return env


def worker_command(
    binding: InstanceBinding,
    framework: str,
    instance_id: int,
    control_socket: str,
) -> List[str]:
    worker_path = Path(__file__).with_name("multi_instance_worker.py")
    return [
        "numactl",
        f"--physcpubind={binding.physcpubind}",
        f"--membind={binding.membind}",
        "--",
        sys.executable,
        str(worker_path),
        "--framework",
        framework,
        "--instance-id",
        str(instance_id),
        "--control-socket",
        control_socket,
    ]
