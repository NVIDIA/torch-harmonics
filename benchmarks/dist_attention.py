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
Distributed global and neighborhood attention, with both key/value exchanges.

``kv_exchange="all-gather"`` gathers the keys and values a rank's queries need before attending;
``"ring"`` passes them around the ranks in blocks and attends to each as it arrives, holding only
one block at a time. The configurations follow the serial ones in ``attention.py``. An entry of
dtype float16 or bfloat16 runs float32 data and layers under autocast.
"""

import torch
from bench import EQUIANGULAR_GRID_1DEG, EQUIANGULAR_GRID_HDEG, EQUIANGULAR_GRID_QDEG, maybe_autocast
from dist_bench import DistributedBenchmarkEntry, local_field, register

import torch_harmonics.distributed as thd

KV_EXCHANGES = ["all-gather", "ring"]
_LOW_PRECISION = (torch.float16, torch.bfloat16)


def _global_setup(grid, batch, channels, num_heads):
    def setup(device, dtype, mode):
        torch.manual_seed(0)
        attn = thd.DistributedAttentionS2(grid, grid, channels, num_heads, kv_exchange=mode["kv_exchange"]).to(device)
        data_dtype = torch.float32 if dtype in _LOW_PRECISION else dtype
        x = local_field(grid, (batch, channels), device, data_dtype).requires_grad_(True)
        return {"module": attn, "x": x, "autocast": (device.type, dtype)}

    return setup


def _neighborhood_setup(grid, batch, channels, num_heads, theta_cutoff):
    def setup(device, dtype, mode):
        torch.manual_seed(0)
        attn = thd.DistributedNeighborhoodAttentionS2(grid, grid, channels, num_heads, theta_cutoff=theta_cutoff, kv_exchange=mode["kv_exchange"]).to(device)
        data_dtype = torch.float32 if dtype in _LOW_PRECISION else dtype
        x = local_field(grid, (batch, channels), device, data_dtype).requires_grad_(True)
        return {"module": attn, "x": x, "autocast": (device.type, dtype)}

    return setup


def _forward(state):
    # self-attention: the keys and values are the queries
    with maybe_autocast(*state["autocast"]):
        return state["module"](state["x"])


def _backward(state, out):
    out.backward(torch.ones_like(out))


_CONFIGS = [
    # global attention: quadratic in the number of grid points, so one degree, as in the serial suite
    dict(kind="global", name="dist_attn_global_1deg_b1_c64_h1_float32_cuda", dtype=torch.float32, grid=EQUIANGULAR_GRID_1DEG, batch=1, channels=64, num_heads=1),
    dict(kind="global", name="dist_attn_global_1deg_b1_c64_h1_float16_cuda", dtype=torch.float16, grid=EQUIANGULAR_GRID_1DEG, batch=1, channels=64, num_heads=1),
    # neighborhood attention, up to a quarter degree
    dict(
        kind="neighborhood",
        name="dist_nattn_1deg_b1_c64_h1_tc0017_float32_cuda",
        dtype=torch.float32,
        grid=EQUIANGULAR_GRID_1DEG,
        batch=1,
        channels=64,
        num_heads=1,
        theta_cutoff=0.017,
    ),
    dict(
        kind="neighborhood",
        name="dist_nattn_hdeg_b1_c64_h1_tc003_float16_cuda",
        dtype=torch.float16,
        grid=EQUIANGULAR_GRID_HDEG,
        batch=1,
        channels=64,
        num_heads=1,
        theta_cutoff=0.03,
    ),
    dict(
        kind="neighborhood",
        name="dist_nattn_qdeg_b1_c64_h1_tc0017_float16_cuda",
        dtype=torch.float16,
        grid=EQUIANGULAR_GRID_QDEG,
        batch=1,
        channels=64,
        num_heads=1,
        theta_cutoff=0.017,
    ),
]

for cfg in _CONFIGS:
    if cfg["kind"] == "global":
        setup = _global_setup(cfg["grid"], cfg["batch"], cfg["channels"], cfg["num_heads"])
    else:
        setup = _neighborhood_setup(cfg["grid"], cfg["batch"], cfg["channels"], cfg["num_heads"], cfg["theta_cutoff"])
    register(
        DistributedBenchmarkEntry(
            name=cfg["name"],
            device="cuda",
            dtype=cfg["dtype"],
            setup=setup,
            forward=_forward,
            backward=_backward,
            modes={"kv_exchange": KV_EXCHANGES},
            tags=["distributed", "attention", cfg["kind"]],
        )
    )
