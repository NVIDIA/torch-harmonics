# coding=utf-8

# SPDX-FileCopyrightText: Copyright (c) 2022 The torch-harmonics Authors. All rights reserved.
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


from typing import Optional, Tuple, Union

import torch

from torch_harmonics.attention.global_attention import AttentionS2, _log_point_weights
from torch_harmonics.cache import shared_table
from torch_harmonics.grid import GridS2, RegularGridS2, _rejects_legacy_signature

from .primitives import gather_from_copy_to_spatial_region
from .utils import _shard_grid_pair, is_distributed_spatial, spatial_group_size, spatial_rank_grid

#: the K/V exchanges DistributedAttentionS2 offers; "ring" will follow
_KV_EXCHANGES = ("all-gather",)


def _block_points(grid: GridS2, polar: Tuple[int, int], azimuth: Tuple[int, int]) -> Tuple[int, ...]:
    """
    The global flat indices of the points of one block of ``grid``, in the order the block
    lays them out: row by row (latitude-major) for a regular grid, the band's pixels in ring
    order for a ragged one. The order of a field's points once moved to the last axis.
    """
    shard = grid.shard(polar=polar, azimuth=azimuth)
    if isinstance(grid, RegularGridS2):
        lats = torch.arange(shard.lat_offset, shard.lat_offset + shard.nlat)
        lons = torch.arange(shard.lon_offset, shard.lon_offset + shard.nlon)
        return tuple((lats[:, None] * grid.nlon + lons[None, :]).reshape(-1).tolist())
    return tuple(range(shard.pixel_offset, shard.pixel_offset + shard.npoints))


def _gather_order(grid: GridS2, layout: Tuple[Tuple[int, int], ...], polar_size: int, azimuth_size: int) -> Tuple[Tuple[int, ...], ...]:
    """
    The points of every spatial rank's block, in the order of the spatial group's ranks:
    ``layout[r]`` is the (polar, azimuth) block that spatial rank ``r`` holds.
    """
    return tuple(_block_points(grid, (p, polar_size), (a, azimuth_size)) for p, a in layout)


@shared_table
def _gathered_log_point_weights(grid: GridS2, layout: Tuple[Tuple[int, int], ...], polar_size: int, azimuth_size: int) -> torch.Tensor:
    """
    The log-weight mask of ``grid`` with its points in the order in which the gathered keys
    arrive (see :func:`_gather_order`), ``(1, 1, 1, npoints)`` float32. Shared between layers
    that gather the same grid over the same layout.
    """
    order = [point for block in _gather_order(grid, layout, polar_size, azimuth_size) for point in block]
    return _log_point_weights(grid)[..., torch.tensor(order, dtype=torch.int64)].contiguous()


class DistributedAttentionS2(AttentionS2):
    r"""
    Distributed global attention on the 2-sphere.

    The fields are split over the process grid as for every distributed layer: along
    latitude and longitude on a pair of regular grids, into polar bands of whole rings on
    HEALPix. The query, key and value projections act point by point and run on every
    rank's own points; the keys and values are then brought together over the spatial group,
    :func:`~torch_harmonics.distributed.spatial_group`, and every rank attends with its own
    queries to all of them, so that the output is split like the queries.

    How the keys and values are brought together is chosen by ``kv_exchange``. With
    ``"all-gather"``, the only exchange so far, they are all-gathered over the spatial
    group in one collective (keys and values stacked), and attention is one ordinary call
    of :func:`torch.nn.functional.scaled_dot_product_attention`, with everything the serial
    layer offers: the fused kernels, cuDNN for the log-weight mask, dropout, autocast. Its
    backward reduce-scatters the gradients of the keys and values to the ranks owning them.
    Every rank holds the keys and values of the whole input grid; the attention scores are
    never materialized beyond what the fused kernels hold.

    The log-weight mask of the serial layer is assembled once, in the order in which the
    gathered keys arrive; on an equal-area input grid there is none, as in the serial layer.
    The result agrees with :class:`~torch_harmonics.AttentionS2` up to the order of summation.

    .. seealso::
        :class:`torch_harmonics.AttentionS2`
            Serial counterpart with full parameter documentation.

    Parameters
    ----------
    kv_exchange : str, optional
        How the keys and values of the other spatial ranks reach a rank; ``"all-gather"``
        (default), see above. Every other parameter is the serial layer's.
    """

    # never had a pre-v1.0.0 signature of its own, but a call written for the serial layer's
    # old one is answered the same way
    @_rejects_legacy_signature(
        'in_channels, num_heads, in_shape, out_shape, grid_in="equiangular", grid_out="equiangular", scale=None, '
        "use_qknorm=False, bias=True, k_channels=None, out_channels=None, drop_rate=0.0",
        grid_in="in_shape",
        grid_out="out_shape",
    )
    def __init__(
        self,
        grid_in: GridS2,
        grid_out: GridS2,
        in_channels: int,
        num_heads: int,
        scale: Optional[Union[float, torch.Tensor]] = None,
        use_qknorm: Optional[bool] = False,
        bias: Optional[bool] = True,
        k_channels: Optional[int] = None,
        out_channels: Optional[int] = None,
        drop_rate: Optional[float] = 0.0,
        kv_exchange: str = "all-gather",
    ):
        if kv_exchange not in _KV_EXCHANGES:
            raise ValueError(f"DistributedAttentionS2: kv_exchange must be one of {_KV_EXCHANGES}, got {kv_exchange!r}")

        super().__init__(
            grid_in,
            grid_out,
            in_channels,
            num_heads,
            scale=scale,
            use_qknorm=use_qknorm,
            bias=bias,
            k_channels=k_channels,
            out_channels=out_channels,
            drop_rate=drop_rate,
        )
        self.kv_exchange = kv_exchange

        # this rank's shards; a HEALPix side refuses an azimuth split here
        _shard_grid_pair(self)
        self._field_in, self._field_out = self.shard_in, self.shard_out

        # The order in which the gathered keys arrive: the spatial group's ranks in turn,
        # each with its block's points in the order its field lays them out. spatial_rank_grid
        # says which block every spatial rank holds.
        grid = spatial_rank_grid()
        block_of = {rank: (p, a) for p, row in enumerate(grid) for a, rank in enumerate(row)}
        polar_size, azimuth_size = len(grid), len(grid[0])
        layout = tuple(block_of[r] for r in range(spatial_group_size()))
        # the number of input points every spatial rank holds, the chunks of the gather; read off
        # the shards, which know it, rather than by listing the points, which only the cached mask
        # builder needs to do, and only for a grid with a mask
        self.kv_point_shapes = [self.grid_in.shard(polar=(p, polar_size), azimuth=(a, azimuth_size)).npoints for p, a in layout]

        # the serial mask, in that order; None on an equal-area input grid stays None
        if self.log_point_weights is not None:
            self.register_shared_buffer("log_point_weights", _gathered_log_point_weights(self.grid_in, layout, polar_size, azimuth_size))

    def extra_repr(self):
        return f"{super().extra_repr()}, kv_exchange={self.kv_exchange!r}"

    def _exchange_kv(self, key: torch.Tensor, value: torch.Tensor):
        """All-gather the keys and values over the spatial group, stacked into one collective; see the class docstring."""
        if not is_distributed_spatial():
            return key, value
        # (batch, heads, npoints_local, C_k + C_v): one gather instead of two
        k_channels = key.shape[-1]
        kv = gather_from_copy_to_spatial_region(torch.cat((key, value), dim=-1), 2, self.kv_point_shapes)
        return kv[..., :k_channels], kv[..., k_channels:]
