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
Distributed SHT, inverse SHT and spectral convolution, with both polar exchanges.

``polar_exchange="reduce-scatter"`` keeps the Legendre tables split over the polar group and
completes the sums with one reduce-scatter; ``"transpose"`` replicates them and trades the
data in two all-to-alls instead. Which is faster depends on the polar group size, the
resolution, the batch and channel count and the interconnect, which these entries measure.
An entry of dtype float16 or bfloat16 runs float32 data and layers under autocast.
"""

import torch
from bench import EQUIANGULAR_GRID_1DEG, EQUIANGULAR_GRID_HDEG, EQUIANGULAR_GRID_QDEG, maybe_autocast
from dist_bench import DistributedBenchmarkEntry, local_field, register

import torch_harmonics.distributed as thd

POLAR_EXCHANGES = ["reduce-scatter", "transpose"]
_LOW_PRECISION = (torch.float16, torch.bfloat16)


def _data_dtype(dtype):
    """Data and layers stay in float32 for an autocast entry."""
    return torch.float32 if dtype in _LOW_PRECISION else dtype


def _sht_setup(grid, leading):
    def setup(device, dtype, mode):
        module = thd.DistributedRealSHT(grid, polar_exchange=mode["polar_exchange"]).to(device)
        x = local_field(grid, leading, device, _data_dtype(dtype)).requires_grad_(True)
        return {"module": module, "x": x, "autocast": (device.type, dtype)}

    return setup


def _isht_setup(grid, leading):
    def setup(device, dtype, mode):
        sht = thd.DistributedRealSHT(grid, polar_exchange=mode["polar_exchange"]).to(device)
        with torch.no_grad():
            x = sht(local_field(grid, leading, device, _data_dtype(dtype)))
        module = thd.DistributedInverseRealSHT(grid, polar_exchange=mode["polar_exchange"]).to(device)
        return {"module": module, "x": x.requires_grad_(True), "autocast": (device.type, dtype)}

    return setup


def _spectral_conv_setup(grid, batch, channels):
    def setup(device, dtype, mode):
        torch.manual_seed(0)
        module = thd.DistributedSpectralConvS2(grid, grid, channels, channels, polar_exchange=mode["polar_exchange"]).to(device)
        x = local_field(grid, (batch, channels), device, _data_dtype(dtype)).requires_grad_(True)
        return {"module": module, "x": x, "autocast": (device.type, dtype)}

    return setup


def _forward(state):
    with maybe_autocast(*state["autocast"]):
        return state["module"](state["x"])


def _backward(state, out):
    # a real gradient of the same shape, for the complex coefficients too
    out.backward(torch.ones_like(out))


# ------------------------------------------------------------------------------
# Configs: the SHTs act on (batch, channels, nlat, nlon), so the channels set the volume
# every collective moves
# ------------------------------------------------------------------------------

_CONFIGS = [
    # CPU, over gloo
    dict(kind="sht", name="dist_sht_fwd_bwd_1deg_b1_c32_float32_cpu", device="cpu", dtype=torch.float32, grid=EQUIANGULAR_GRID_1DEG, batch=1, channels=32, tags=["sht", "cpu"]),
    dict(kind="isht", name="dist_isht_fwd_bwd_1deg_b1_c32_float32_cpu", device="cpu", dtype=torch.float32, grid=EQUIANGULAR_GRID_1DEG, batch=1, channels=32, tags=["isht", "cpu"]),
    dict(
        kind="specconv",
        name="dist_specconv_fwd_bwd_1deg_b1_c32_float32_cpu",
        device="cpu",
        dtype=torch.float32,
        grid=EQUIANGULAR_GRID_1DEG,
        batch=1,
        channels=32,
        tags=["specconv", "cpu"],
    ),
    # GPU, half degree
    dict(kind="sht", name="dist_sht_fwd_bwd_hdeg_b1_c256_float32_cuda", device="cuda", dtype=torch.float32, grid=EQUIANGULAR_GRID_HDEG, batch=1, channels=256, tags=["sht"]),
    dict(kind="isht", name="dist_isht_fwd_bwd_hdeg_b1_c256_float32_cuda", device="cuda", dtype=torch.float32, grid=EQUIANGULAR_GRID_HDEG, batch=1, channels=256, tags=["isht"]),
    dict(
        kind="specconv",
        name="dist_specconv_fwd_bwd_hdeg_b1_c256_float32_cuda",
        device="cuda",
        dtype=torch.float32,
        grid=EQUIANGULAR_GRID_HDEG,
        batch=1,
        channels=256,
        tags=["specconv"],
    ),
    # GPU, quarter degree (ERA5, 721 x 1440): a few channels and many
    dict(kind="sht", name="dist_sht_fwd_bwd_qdeg_b1_c16_float32_cuda", device="cuda", dtype=torch.float32, grid=EQUIANGULAR_GRID_QDEG, batch=1, channels=16, tags=["sht"]),
    dict(kind="sht", name="dist_sht_fwd_bwd_qdeg_b1_c256_float32_cuda", device="cuda", dtype=torch.float32, grid=EQUIANGULAR_GRID_QDEG, batch=1, channels=256, tags=["sht"]),
    dict(kind="isht", name="dist_isht_fwd_bwd_qdeg_b1_c256_float32_cuda", device="cuda", dtype=torch.float32, grid=EQUIANGULAR_GRID_QDEG, batch=1, channels=256, tags=["isht"]),
    dict(
        kind="specconv",
        name="dist_specconv_fwd_bwd_qdeg_b1_c64_float32_cuda",
        device="cuda",
        dtype=torch.float32,
        grid=EQUIANGULAR_GRID_QDEG,
        batch=1,
        channels=64,
        tags=["specconv"],
    ),
    # GPU, quarter degree under autocast: the reduce-scatter promotes its partial sums to
    # float32, the transpose moves bfloat16
    dict(
        kind="sht", name="dist_sht_fwd_bwd_qdeg_b1_c256_bfloat16_cuda", device="cuda", dtype=torch.bfloat16, grid=EQUIANGULAR_GRID_QDEG, batch=1, channels=256, tags=["sht", "amp"]
    ),
    dict(
        kind="isht",
        name="dist_isht_fwd_bwd_qdeg_b1_c256_bfloat16_cuda",
        device="cuda",
        dtype=torch.bfloat16,
        grid=EQUIANGULAR_GRID_QDEG,
        batch=1,
        channels=256,
        tags=["isht", "amp"],
    ),
]

for cfg in _CONFIGS:
    if cfg["kind"] == "sht":
        setup = _sht_setup(cfg["grid"], (cfg["batch"], cfg["channels"]))
    elif cfg["kind"] == "isht":
        setup = _isht_setup(cfg["grid"], (cfg["batch"], cfg["channels"]))
    else:
        setup = _spectral_conv_setup(cfg["grid"], cfg["batch"], cfg["channels"])
    register(
        DistributedBenchmarkEntry(
            name=cfg["name"],
            device=cfg["device"],
            dtype=cfg["dtype"],
            setup=setup,
            forward=_forward,
            backward=_backward,
            modes={"polar_exchange": POLAR_EXCHANGES},
            tags=["distributed"] + cfg["tags"],
        )
    )
