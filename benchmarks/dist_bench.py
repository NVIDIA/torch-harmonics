# coding=utf-8
# SPDX-FileCopyrightText: Copyright (c) 2026 The torch-harmonics Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""
Distributed benchmarks: entries, results and the runner.

Kept apart from the serial suite in ``bench.py``, whose timer, device resolution and grids
they reuse: a distributed entry runs on a polar x azimuth process grid, every rank times
its own share, and a result records the decomposition, the communication mode and the
slowest rank's time. ``run_distributed.py`` launches them.
"""

import dataclasses
import itertools
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from bench import Timer, _get_cpu_name, _zero_grads

import torch_harmonics.distributed as thd

# ------------------------------------------------------------------------------
# Entry and result
# ------------------------------------------------------------------------------


@dataclasses.dataclass
class DistributedBenchmarkEntry:
    name: str

    # "cpu" or "cuda"; a "cuda" entry is skipped in a run without GPUs
    device: str

    dtype: torch.dtype

    # setup(device, dtype, mode) -> state dict, called once per mode on every rank after
    # torch_harmonics.distributed is initialized; mode is a dict of the entry's options, e.g.
    # {"polar_exchange": "transpose"}. The state's "module", if any, is measured for its buffers.
    setup: Callable[[torch.device, torch.dtype, dict], dict[str, Any]]

    # forward(state) -> output tensor of this rank
    forward: Callable[[dict], torch.Tensor]

    # backward(state, fwd_output) -> None   (optional)
    backward: Optional[Callable[[dict, torch.Tensor], None]] = None

    # option name -> the values to run; every combination is a separate result
    modes: dict = dataclasses.field(default_factory=dict)

    tags: list = dataclasses.field(default_factory=list)

    def mode_combinations(self) -> list[dict]:
        names = list(self.modes)
        return [dict(zip(names, values)) for values in itertools.product(*(self.modes[n] for n in names))]


@dataclasses.dataclass
class DistributedBenchmarkResult:
    name: str
    arch: str  # GPU model name, or the CPU's
    backend: str  # "nccl" or "gloo"
    world_size: int
    polar: int  # ranks of the polar group
    azimuth: int  # ranks of the azimuth group
    mode: str  # the entry's options, e.g. "polar_exchange=transpose", or "" without any
    dtype: str
    fwd_ms: float  # mean over the iterations of the slowest rank's time
    bwd_ms: Optional[float]
    buffers_mib: Optional[float]  # buffers of the state's module on the rank with the most, e.g. the SHT tables
    peak_mib: Optional[float]  # peak CUDA memory allocated during the timed runs on any rank; None on the CPU


def format_mode(mode: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in mode.items())


# ------------------------------------------------------------------------------
# Registry
# ------------------------------------------------------------------------------

_REGISTRY: list[DistributedBenchmarkEntry] = []


def register(entry: DistributedBenchmarkEntry) -> DistributedBenchmarkEntry:
    _REGISTRY.append(entry)
    return entry


def get_entries(name_filter: Optional[str] = None, tags: Optional[list] = None) -> list[DistributedBenchmarkEntry]:
    entries = list(_REGISTRY)
    if name_filter:
        entries = [e for e in entries if name_filter in e.name]
    if tags:
        entries = [e for e in entries if any(t in e.tags for t in tags)]
    return entries


# ------------------------------------------------------------------------------
# Inputs
# ------------------------------------------------------------------------------


def local_field(grid, leading: tuple, device: torch.device, dtype: torch.dtype, seed: int = 0) -> torch.Tensor:
    """
    A random tile of shape ``(*leading, nlat, nlon)`` of this rank's piece of ``grid``.

    Drawn on the tile alone, so that setup memory shrinks with the decomposition; the ranks'
    tiles do not form one consistent global field, which timing does not need.
    """
    shard = grid.shard(polar=(thd.polar_group_rank(), thd.polar_group_size()), azimuth=(thd.azimuth_group_rank(), thd.azimuth_group_size()))
    generator = torch.Generator().manual_seed(seed + dist.get_rank())
    return torch.randn(*leading, shard.nlat, shard.nlon, generator=generator, dtype=dtype).to(device)


# ------------------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------------------


def _max_over_ranks(value: float, device: torch.device) -> float:
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def _sync(device: torch.device) -> None:
    """Start every timed iteration together: a barrier as a collective on the benchmark's own device."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dist.all_reduce(torch.zeros(1, device=device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _buffer_mib(module: Optional[nn.Module]) -> Optional[float]:
    if module is None:
        return None
    return sum(b.numel() * b.element_size() for b in module.buffers()) / 2**20


def run_entry(entry: DistributedBenchmarkEntry, mode: dict, device: torch.device, warmup: int = 3, iters: int = 20) -> DistributedBenchmarkResult:
    """
    Time ``entry`` in ``mode`` on every rank; a collective, to be called on all ranks alike.

    Every iteration starts after a barrier, and each rank times its own forward (and
    backward); the reported time of an iteration is that of the slowest rank, averaged over
    the iterations.
    """
    if device.type == "cuda":
        torch.cuda.empty_cache()
        arch = torch.cuda.get_device_properties(device).name
    else:
        arch = _get_cpu_name()

    state = entry.setup(device, entry.dtype, mode)

    for _ in range(warmup):
        out = entry.forward(state)
        if entry.backward is not None:
            _zero_grads(state)
            entry.backward(state, out)
        del out

    # the peak of the timed runs: what setup and warmup allocated and freed again does not count,
    # what they keep, the layer's tables and the inputs, does
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    fwd_times = []
    for _ in range(iters):
        _zero_grads(state)
        _sync(device)
        with Timer(device) as t:
            out = entry.forward(state)
        fwd_times.append(_max_over_ranks(t.elapsed_ms, device))
        del out

    bwd_ms = None
    if entry.backward is not None:
        bwd_times = []
        for _ in range(iters):
            out = entry.forward(state)
            _zero_grads(state)
            _sync(device)
            with Timer(device) as t:
                entry.backward(state, out)
            bwd_times.append(_max_over_ranks(t.elapsed_ms, device))
            del out
        bwd_ms = sum(bwd_times) / len(bwd_times)

    buffers = _buffer_mib(state.get("module"))
    buffers = _max_over_ranks(buffers, device) if buffers is not None else None
    peak = _max_over_ranks(torch.cuda.max_memory_allocated(device) / 2**20, device) if device.type == "cuda" else None

    return DistributedBenchmarkResult(
        name=entry.name,
        arch=arch,
        backend=dist.get_backend(),
        world_size=dist.get_world_size(),
        polar=thd.polar_group_size(),
        azimuth=thd.azimuth_group_size(),
        mode=format_mode(mode),
        dtype=str(entry.dtype),
        fwd_ms=sum(fwd_times) / len(fwd_times),
        bwd_ms=bwd_ms,
        buffers_mib=buffers,
        peak_mib=peak,
    )
