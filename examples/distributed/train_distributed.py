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
#


"""
Train a small model on 8 ranks: 2 data-parallel replicas, each a 2 x 2 spatial process grid
(2 polar x 2 azimuth ranks). Launch with

    torchrun --nproc_per_node=8 train_distributed.py

on GPUs (NCCL) or CPUs (gloo, when no GPU is visible).
"""

import os

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

import torch_harmonics as th
import torch_harmonics.distributed as thd

NUM_REPLICAS, NUM_POLAR, NUM_AZIMUTH = 2, 2, 2
NUM_SPATIAL = NUM_POLAR * NUM_AZIMUTH


def setup():
    """Initialize torch.distributed and torch-harmonics; return the device and the data-parallel group."""
    cuda = torch.cuda.is_available()
    if cuda:
        # bind this rank to its GPU before NCCL communicates on it
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl" if cuda else "gloo")
    rank = dist.get_rank()
    assert dist.get_world_size() == NUM_REPLICAS * NUM_SPATIAL

    # global rank = replica * NUM_SPATIAL + polar * NUM_AZIMUTH + azimuth. Every rank creates
    # every group, in the same order, and keeps the ones it belongs to.
    polar_group = azimuth_group = data_group = None
    for replica in range(NUM_REPLICAS):
        base = replica * NUM_SPATIAL
        for p in range(NUM_POLAR):
            ranks = [base + p * NUM_AZIMUTH + a for a in range(NUM_AZIMUTH)]
            group = dist.new_group(ranks)
            azimuth_group = group if rank in ranks else azimuth_group
        for a in range(NUM_AZIMUTH):
            ranks = [base + p * NUM_AZIMUTH + a for p in range(NUM_POLAR)]
            group = dist.new_group(ranks)
            polar_group = group if rank in ranks else polar_group
    # the ranks holding the same tile in every replica average their gradients
    for tile in range(NUM_SPATIAL):
        ranks = [replica * NUM_SPATIAL + tile for replica in range(NUM_REPLICAS)]
        group = dist.new_group(ranks)
        data_group = group if rank in ranks else data_group

    # registers the polar and azimuth groups and builds the spatial group; a collective
    # over all ranks
    thd.init(polar_group, azimuth_group)
    return torch.device("cuda" if cuda else "cpu"), data_group


class Model(nn.Module):
    """Pointwise lifting, a DISCO convolution, a spectral convolution, pointwise projection."""

    def __init__(self, grid, width=8):
        super().__init__()
        # the distributed DISCO convolutions need at least one channel per azimuth rank, so
        # lift the single input channel pointwise first
        self.lift = nn.Conv2d(1, width, 1)
        self.disco = thd.DistributedDiscreteContinuousConvS2(grid, grid, width, width, kernel_shape=3)
        self.spectral = thd.DistributedSpectralConvS2(grid, grid, width, width)
        self.project = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        x = torch.nn.functional.gelu(self.lift(x))
        x = x + torch.nn.functional.gelu(self.disco(x))
        x = x + torch.nn.functional.gelu(self.spectral(x))
        return self.project(x)


def global_batch(step, replica, grid, batch_size):
    """
    This replica's batch at ``step``, on the whole grid: smooth random fields and, as the target,
    their heat-equation solution at time 0.01. A real data loader reads only this rank's tile.
    """
    generator = torch.Generator().manual_seed(1000 * step + replica)
    sht, isht = th.RealSHT(grid), th.InverseRealSHT(grid)
    coeffs = torch.randn(batch_size, 1, sht.lmax, sht.mmax, dtype=torch.complex64, generator=generator)
    degree = torch.arange(sht.lmax, dtype=torch.float32).reshape(-1, 1)
    coeffs = coeffs / (1 + degree) ** 2
    x = isht(coeffs)
    y = isht(coeffs * torch.exp(-0.01 * degree * (degree + 1)))
    return x, y


def gather_field(local, shard):
    """The whole field on every spatial rank, assembled from the tiles: for plotting or saving, not for training."""
    tiles = [None] * thd.spatial_group_size()
    dist.all_gather_object(tiles, (shard.lat_offset, shard.lon_offset, local.detach().cpu()), group=thd.spatial_group())
    field = torch.empty(*local.shape[:-2], *shard.grid.shape)
    for lat, lon, piece in tiles:
        field[..., lat : lat + piece.shape[-2], lon : lon + piece.shape[-1]] = piece
    return field


def full_state_dict(model):
    """
    The model's state dict with the spectral weights gathered along the degrees across the
    polar ranks, as the serial model has them: a checkpoint the serial model, or any process
    grid, can load. (In "diagonal" mode they are split along the orders across the azimuth
    ranks too.)
    """
    state = {}
    for name, value in model.state_dict().items():
        if name.endswith("spectral.weight"):
            pieces = [None] * thd.polar_group_size()
            dist.all_gather_object(pieces, value.cpu(), group=thd.polar_group())
            value = torch.cat(pieces, dim=-1)
        state[name] = value.cpu()
    return state


def load_full_state_dict(model, state):
    """
    Load a checkpoint of ``full_state_dict`` into the distributed model, on any process grid:
    every rank keeps the degrees of the spectral weights its polar rank holds.
    """
    state = dict(state)
    for name, module in model.named_modules():
        if isinstance(module, thd.DistributedSpectralConvS2):
            key = f"{name}.weight" if name else "weight"
            start = sum(module.l_shapes[: module.comm_rank_polar])
            state[key] = state[key][..., start : start + module.lmax_local]
    model.load_state_dict(state)


def main(steps=5, batch_size=2):
    device, data_group = setup()
    replica = dist.get_rank() // NUM_SPATIAL

    # the layers take the global grid; this rank holds the tile its shard describes
    grid = th.as_grid("equiangular", nlat=33, nlon=64)
    shard = grid.shard(polar=(thd.polar_group_rank(), NUM_POLAR), azimuth=(thd.azimuth_group_rank(), NUM_AZIMUTH))

    def tile(field):
        return field[..., shard.lat_offset : shard.lat_offset + shard.nlat, shard.lon_offset : shard.lon_offset + shard.nlon]

    # the same initialization on every run; across the ranks, broadcast_parameters aligns it
    torch.manual_seed(0)
    model = Model(grid).to(device)
    # resume from the checkpoint of an earlier run, on this process grid or any other. The
    # first rank wrote it, so the first rank reads it and sends it to all: on another node,
    # the file may not be there
    state = [torch.load("checkpoint.pt") if dist.get_rank() == 0 and os.path.exists("checkpoint.pt") else None]
    dist.broadcast_object_list(state, src=0)
    if state[0] is not None:
        load_full_state_dict(model, state[0])
        if dist.get_rank() == 0:
            print("resuming from checkpoint.pt")
    # parameters shared by several spatial ranks start alike on them ...
    thd.broadcast_parameters(model)
    # ... and DDP over the data-parallel group makes the replicas start alike and averages
    # their gradients in the backward pass
    model = DistributedDataParallel(model, process_group=data_group)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    # the integral over the sphere, normalized, completed across the spatial ranks: the same
    # value on all of them
    integrate = thd.DistributedQuadratureS2(grid, normalize=True).to(device)

    for step in range(steps):
        x, y = global_batch(step, replica, grid, batch_size)
        x, y = tile(x).to(device), tile(y).to(device)

        optimizer.zero_grad()
        loss = integrate((model(x) - y) ** 2).mean()
        loss.backward()
        # complete the gradients over the spatial ranks; DDP has averaged them over replicas
        thd.reduce_parameter_gradients(model)
        optimizer.step()

        if dist.get_rank() == 0:
            print(f"step {step}: loss {loss.item():.6f} (replica 0)")

    # a single-file checkpoint of the whole model, written by the first rank
    state = full_state_dict(model.module)
    if dist.get_rank() == 0:
        torch.save(state, "checkpoint.pt")

    # the prediction for the last batch, assembled on every spatial rank
    with torch.no_grad():
        prediction = gather_field(model(x), shard)
    if dist.get_rank() == 0:
        print(f"prediction on the whole grid: {tuple(prediction.shape)}")

    # wait for every rank before tearing down: the first rank hosts the rendezvous store, and
    # ranks still shutting down on other nodes would find it gone if it exited first
    dist.barrier()
    thd.finalize()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
