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

"""
Spatially distributed global attention on the 2-sphere, :class:`DistributedAttentionS2`,
with the keys and values exchanged over the spatial group by an all-gather or a ring.
"""

import contextlib
from typing import List, Optional, Tuple, Union

import torch

from torch_harmonics._backend import _create_graph_requested
from torch_harmonics.attention.global_attention import AttentionS2, _log_point_weights, _masked_sdpa_dispatch
from torch_harmonics.cache import shared_table
from torch_harmonics.grid import GridS2, RegularGridS2, _rejects_legacy_signature

from ._sdpa_lse import SdpaStep, _acc_dtype, merge_partial
from .primitives import gather_from_copy_to_spatial_region, ring_chunks, ring_shift
from .utils import _shard_grid_pair, is_distributed_spatial, spatial_group, spatial_group_rank, spatial_group_size, spatial_rank_grid

#: the K/V exchanges DistributedAttentionS2 offers
_KV_EXCHANGES = ("all-gather", "ring")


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


class _RingAttentionFn(torch.autograd.Function):
    """
    Attention of this rank's queries to the keys and values of every rank of a ring, with the
    keys and values travelling around it, and the backward ring.

    The forward walks the ring with :func:`~torch_harmonics.distributed.ring_chunks`: at every
    step it attends to the block of keys and values it holds, with :class:`SdpaStep`, and
    folds the partial output into the running one by the blocks' log-sum-exps
    (:func:`merge_partial`), in float32 (float64 for float64 inputs). It keeps the final
    output and log-sum-exp.

    The backward walks the ring again. With the final output and log-sum-exp, the backward
    of a block gives that block's exact share of the gradients: of the queries, summed here
    over the blocks, and of the block's keys and values, summed into accumulators that
    travel with the block and, one hop after the last step, arrive back at the rank owning
    it -- a ring reduce-scatter. The accumulators are float32 (float64), sent as such.

    query : (batch, heads, nq, c_k), key / value : (batch, heads, nk_local, c_k / c_v), one dtype
    biases : the additive mask over the keys of every group rank's block, (1, 1, 1, nk_r) in
             the dtype of the query, or None
    states : an empty dict, which the forward fills with what the backward of every block
             needs besides its inputs, by group rank (the kernels' random-number state and
             the like); an input, so that it stays with this call's graph
    """

    @staticmethod
    def forward(query, key, value, biases, step: SdpaStep, group, shapes: List[Tuple[Tuple[int, ...], Tuple[int, ...]]], states: dict):
        out = lse = lse_raw = None
        with torch.autocast(query.device.type, enabled=False):
            for _, source, (key_block, value_block) in ring_chunks((key.contiguous(), value.contiguous()), group, shapes):
                bias = None if biases is None else biases[source]
                out_block, lse_block, states[source] = step.forward(query, key_block, value_block, bias)
                if lse_raw is None:
                    # every block's log-sum-exp has the same layout, that of the queries; the
                    # first one's is the template the backward kernels get the final one in
                    lse_raw = lse_block
                out, lse = merge_partial(out, lse, out_block, step.lse_view(lse_block))
            step.lse_view(lse_raw).copy_(lse)
        return out.to(query.dtype), lse_raw

    @staticmethod
    def setup_context(ctx, inputs, output):
        query, key, value, biases, step, group, shapes, states = inputs
        out, lse_raw = output
        ctx.mark_non_differentiable(lse_raw)
        ctx.save_for_backward(query, key, value, out, lse_raw)
        ctx.biases, ctx.step, ctx.group, ctx.shapes, ctx.states = biases, step, group, shapes, states

    @staticmethod
    def backward(ctx, grad_out, _grad_lse):
        if _create_graph_requested():
            raise RuntimeError(
                "DistributedAttentionS2 with kv_exchange='ring' does not support double backward (create_graph=True): "
                "its backward runs the fused attention kernels' backward ops, which autograd cannot differentiate; "
                "use kv_exchange='all-gather'."
            )
        query, key, value, out, lse_raw = ctx.saved_tensors
        biases, step, group, shapes, states = ctx.biases, ctx.step, ctx.group, ctx.shapes, ctx.states
        size, rank = len(shapes), spatial_group_rank()
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        if not (needs_q or needs_k or needs_v):
            return (None,) * 8

        acc_dtype = _acc_dtype(query.dtype)
        grad_out = grad_out.contiguous()
        dq = torch.zeros(query.shape, device=query.device, dtype=acc_dtype) if needs_q else None
        # the accumulators of the block held at step 0, this rank's own
        dk = torch.zeros(key.shape, device=key.device, dtype=acc_dtype) if needs_k else None
        dv = torch.zeros(value.shape, device=value.device, dtype=acc_dtype) if needs_v else None

        with torch.autocast(query.device.type, enabled=False):
            for step_index, source, (key_block, value_block) in ring_chunks((key.contiguous(), value.contiguous()), group, shapes):
                bias = None if biases is None else biases[source]
                dq_block, dk_block, dv_block = step.backward(grad_out, query, key_block, value_block, bias, out, lse_raw, states[source])
                if needs_q:
                    dq.add_(dq_block)
                if needs_k:
                    dk.add_(dk_block)
                if needs_v:
                    dv.add_(dv_block)
                # the accumulators follow the blocks, to the size of the one held next
                if (needs_k or needs_v) and step_index < size - 1:
                    following = shapes[(source + 1) % size]
                    dk, dv = ring_shift((dk, dv), group, following)
            # one more hop brings every accumulator home: after the last step a rank holds
            # the one of the block of rank - 1, which is where it sends to
            if (needs_k or needs_v) and size > 1:
                dk, dv = ring_shift((dk, dv), group, shapes[rank])

        dq = dq.to(query.dtype) if needs_q else None
        dk = dk.to(key.dtype) if needs_k else None
        dv = dv.to(value.dtype) if needs_v else None
        return dq, dk, dv, None, None, None, None, None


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
    ``"all-gather"`` they are all-gathered over the spatial group in one collective (keys
    and values stacked), and attention is one ordinary call of
    :func:`torch.nn.functional.scaled_dot_product_attention`, with everything the serial
    layer offers: the fused kernels, cuDNN for the log-weight mask, dropout, autocast. Its
    backward reduce-scatters the gradients of the keys and values to the ranks owning them.
    Every rank holds the keys and values of the whole input grid; the attention scores are
    never materialized beyond what the fused kernels hold.

    With ``"ring"`` the blocks of keys and values travel around the spatial group instead,
    one hop per step, each hop overlapping the attention to the block before it, so that a
    rank holds a few blocks rather than the whole grid: its own, the one it attends to, the
    one in flight, and briefly a copy of the received one, at most four. Every step attends to one block with the fused kernel
    SDPA would choose, cuDNN first with the mask, and the partial outputs are merged by
    their blocks' log-sum-exps. The backward walks the ring again, running the kernels'
    backward per block with the merged output and log-sum-exp, and the gradients of every
    block, summed in float32 as they travel with it, arrive back at its owner. Autocast
    applies as in the serial layer; attention dropout and double backward are not
    supported.

    The log-weight mask of the serial layer is assembled once, in the order of the spatial
    group's ranks; on an equal-area input grid there is none, as in the serial layer.
    The result agrees with :class:`~torch_harmonics.AttentionS2` up to the order of summation.

    Shapes: ``grid_in`` and ``grid_out`` describe the global grids, while query, key, value
    and the output are this rank's local shards. On regular grids the query is
    ``(batch, in_channels, nlat_out_local, nlon_out_local)``, key and value
    ``(batch, in_channels, nlat_in_local, nlon_in_local)`` and the output
    ``(batch, out_channels, nlat_out_local, nlon_out_local)``; on HEALPix the spatial axes
    are one flat axis of ``npoints_local`` points of this rank's band.

    .. seealso::
        :class:`torch_harmonics.AttentionS2`
            Serial counterpart with full parameter documentation.

    Parameters
    ----------
    kv_exchange : str, optional
        How the keys and values of the other spatial ranks reach a rank: ``"all-gather"``
        (default) or ``"ring"``, see above; ``"ring"`` refuses ``drop_rate > 0``. Every other
        parameter is the serial layer's.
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
        if kv_exchange == "ring" and drop_rate:
            # attention dropout would need every block's random-number state kept for its
            # backward, which the ring does not do yet
            raise ValueError(f"DistributedAttentionS2: kv_exchange='ring' does not support attention dropout yet, got drop_rate={drop_rate}; use kv_exchange='all-gather'")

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

    def _attend(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """The serial layer's attention for ``"all-gather"``, through :meth:`_exchange_kv`; the ring for ``"ring"``."""
        if self.kv_exchange != "ring" or not is_distributed_spatial():
            return super()._attend(query, key, value)
        return self._ring_attend(query, key, value)

    @torch.compiler.disable()
    def _ring_attend(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """Ring attention over the spatial group, see the class docstring and :class:`_RingAttentionFn`."""
        query, scale = self._scaled_query(query)
        # what SDPA does under autocast, which the ring's kernels are not covered by: all
        # three in the autocast dtype, except float64, which autocast leaves alone, so that a
        # float64 layer stays float64 as the serial one does; outside autocast they share
        # one dtype already
        device_type = query.device.type
        if torch.is_autocast_enabled(device_type):
            autocast_dtype = torch.get_autocast_dtype(device_type)
            query, key, value = (t if t.dtype == torch.float64 else t.to(autocast_dtype) for t in (query, key, value))

        biases = None
        if self.log_point_weights is not None:
            # every group rank's block of the mask, in the dtype of the query as SDPA casts it
            biases = self.log_point_weights.to(query.dtype).split(self.kv_point_shapes, dim=-1)

        # the kernel, chosen as SDPA would choose it, cuDNN first with a mask, for this
        # rank's queries and its own block of keys
        rank = spatial_group_rank()
        dispatch = contextlib.nullcontext() if biases is None else _masked_sdpa_dispatch(query)
        with dispatch:
            step = SdpaStep(query, key, value, None if biases is None else biases[rank], scale)

        batch, heads = key.shape[:2]
        shapes = [((batch, heads, n, key.shape[-1]), (batch, heads, n, value.shape[-1])) for n in self.kv_point_shapes]
        out, _ = _RingAttentionFn.apply(query, key, value, biases, step, spatial_group(), shapes, {})
        return out

    def _exchange_kv(self, key: torch.Tensor, value: torch.Tensor):
        """All-gather the keys and values over the spatial group, stacked into one collective; see the class docstring."""
        if not is_distributed_spatial():
            return key, value
        # (batch, heads, npoints_local, C_k + C_v): one gather instead of two
        k_channels = key.shape[-1]
        kv = gather_from_copy_to_spatial_region(torch.cat((key, value), dim=-1), 2, self.kv_point_shapes)
        return kv[..., :k_channels], kv[..., k_channels:]
