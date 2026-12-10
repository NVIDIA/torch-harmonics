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
Distributed DISCO convolutions, with both polar modes and the fused and unfused contraction.

``polar_mode="halo-exchange"`` gives each polar rank the latitude rows its outputs reach from its
neighbours and keeps the work local; ``"reduce-scatter"`` computes every output row's partial
sum on every polar rank and completes it with one reduce-scatter, with no bound on the reach.
The configurations follow the serial ones in ``disco.py``, the production shapes among them.
An entry of dtype float16 or bfloat16 runs float32 data and layers under autocast.
"""

import torch
from bench import EQUIANGULAR_GRID_1DEG, EQUIANGULAR_GRID_HDEG, EQUIANGULAR_GRID_QDEG, maybe_autocast
from dist_bench import DistributedBenchmarkEntry, local_field, register

import torch_harmonics.distributed as thd

POLAR_MODES = ["halo-exchange", "reduce-scatter"]
_LOW_PRECISION = (torch.float16, torch.bfloat16)


def _setup(grid_in, grid_out, batch, in_ch, out_ch, groups, theta_cutoff):
    def setup(device, dtype, mode):
        torch.manual_seed(0)
        conv = thd.DistributedDiscreteContinuousConvS2(
            grid_in,
            grid_out,
            in_ch,
            out_ch,
            (3, 3),
            basis_type="harmonic",
            basis_norm_mode="mean",
            groups=groups,
            theta_cutoff=theta_cutoff,
            fused=mode["fused"],
            polar_mode=mode["polar_mode"],
        ).to(device)
        data_dtype = torch.float32 if dtype in _LOW_PRECISION else dtype
        x = local_field(grid_in, (batch, in_ch), device, data_dtype).requires_grad_(True)
        return {"module": conv, "x": x, "autocast": (device.type, dtype)}

    return setup


def _forward(state):
    with maybe_autocast(*state["autocast"]):
        return state["module"](state["x"])


def _backward(state, out):
    out.backward(torch.ones_like(out))


_CONFIGS = [
    # CPU, over gloo
    dict(
        name="dist_disco_1deg_b1_c32_tc003_float32_cpu",
        device="cpu",
        dtype=torch.float32,
        grid_in=EQUIANGULAR_GRID_1DEG,
        grid_out=EQUIANGULAR_GRID_1DEG,
        batch=1,
        in_ch=32,
        out_ch=32,
        groups=1,
        theta_cutoff=0.03,
        tags=["cpu"],
    ),
    # GPU, half degree: a self-convolution and the downsampling to one degree
    dict(
        name="dist_disco_hdeg_b1_c256_tc003_float16_cuda",
        device="cuda",
        dtype=torch.float16,
        grid_in=EQUIANGULAR_GRID_HDEG,
        grid_out=EQUIANGULAR_GRID_HDEG,
        batch=1,
        in_ch=256,
        out_ch=256,
        groups=1,
        theta_cutoff=0.03,
        tags=["fp16"],
    ),
    dict(
        name="dist_disco_h1deg_b1_c256_tc003_float16_cuda",
        device="cuda",
        dtype=torch.float16,
        grid_in=EQUIANGULAR_GRID_HDEG,
        grid_out=EQUIANGULAR_GRID_1DEG,
        batch=1,
        in_ch=256,
        out_ch=256,
        groups=1,
        theta_cutoff=0.03,
        tags=["fp16"],
    ),
    # GPU, the production shapes of disco.py
    dict(
        name="dist_disco_prod_encoder_qhdeg_b1_c65_o780_g65_tc0028_float16_cuda",
        device="cuda",
        dtype=torch.float16,
        grid_in=EQUIANGULAR_GRID_QDEG,
        grid_out=EQUIANGULAR_GRID_HDEG,
        batch=1,
        in_ch=65,
        out_ch=780,
        groups=65,
        theta_cutoff=0.02771993517873347,
        tags=["production", "fp16"],
    ),
    dict(
        name="dist_disco_prod_local_conv_hdeg_b1_c828_o828_g1_tc0028_float16_cuda",
        device="cuda",
        dtype=torch.float16,
        grid_in=EQUIANGULAR_GRID_HDEG,
        grid_out=EQUIANGULAR_GRID_HDEG,
        batch=1,
        in_ch=828,
        out_ch=828,
        groups=1,
        theta_cutoff=0.02771993517873347,
        tags=["production", "fp16"],
    ),
]

for cfg in _CONFIGS:
    register(
        DistributedBenchmarkEntry(
            name=cfg["name"],
            device=cfg["device"],
            dtype=cfg["dtype"],
            setup=_setup(cfg["grid_in"], cfg["grid_out"], cfg["batch"], cfg["in_ch"], cfg["out_ch"], cfg["groups"], cfg["theta_cutoff"]),
            forward=_forward,
            backward=_backward,
            modes={"polar_mode": POLAR_MODES, "fused": [False, True]},
            tags=["distributed", "disco"] + cfg["tags"],
        )
    )
