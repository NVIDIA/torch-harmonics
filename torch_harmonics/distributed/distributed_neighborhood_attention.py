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
Spatially distributed neighborhood attention on the 2-sphere,
:class:`DistributedNeighborhoodAttentionS2`, and the backends it chooses from: a ring or
all-gather K/V exchange along longitude on regular grids, and halo-padded serial ragged
kernels on HEALPix.
"""

from itertools import accumulate
from typing import Dict, Optional, Union

import torch
from attention_helpers import optimized_kernels_is_available

from torch_harmonics._backend import _create_graph_requested, _kernel_device_types
from torch_harmonics.attention import attention_kernels
from torch_harmonics.attention._attention_utils import _reciprocal_or_zero
from torch_harmonics.attention.backends import AttentionBackendS2, RaggedOptimizedBackend, RaggedReferenceBackend, _ring_weights
from torch_harmonics.attention.neighborhood_attention import NeighborhoodAttentionS2
from torch_harmonics.distributed._amp_utils import _cast_to_autocast_dtype, _custom_fwd, _custom_setup_context
from torch_harmonics.grid import GridS2, RegularGridS2, _rejects_legacy_signature
from torch_harmonics.neighborhood import NeighborhoodArcsS2
from torch_harmonics.quadrature import effective_theta_cutoff
from torch_harmonics.radial import split_radial
from torch_harmonics.utils import check

from .primitives import PolarHaloPlan, _plan_ring_band_halo, compute_polar_halo_radius, gather_from_copy_to_azimuth_region, polar_halo_exchange, ring_chunks, ring_shift
from .utils import _point_shapes, _shard_grid_pair, azimuth_group

# ---------------------------------------------------------------------------
# autograd.Function for the ring-step attention kernel calls
# ---------------------------------------------------------------------------


def _ring_chunks(kw, vw, az_group, lon_chunk_starts: list, nlon_kx_list: list):
    """
    Walk the K/V chunks of the azimuth ring, yielding ``(step, lon_lo, kw_chunk, vw_chunk)``.

    :func:`~torch_harmonics.distributed.ring_chunks` over the azimuth group: at step ``s``
    this rank holds the chunk of azimuth rank ``(az_rank + s) % az_size``, whose first
    global longitude is ``lon_lo``, and the exchange of the next one overlaps whatever the
    caller does with it. Chunks are physical NHWC ``[B, H, W, C]``, the layout the kernels
    consume, so a received chunk is usable directly; only their width differs by rank.
    """
    B, H, _, C_k = kw.shape
    C_v = vw.shape[-1]
    shapes = [((B, H, nlon, C_k), (B, H, nlon, C_v)) for nlon in nlon_kx_list]
    for step, source, (kw_chunk, vw_chunk) in ring_chunks((kw, vw), az_group, shapes):
        yield step, lon_chunk_starts[source], kw_chunk, vw_chunk


def _ring_grad(dkw_acc, dvw_acc, az_group, next_nlon):
    """
    Rotate the dkw/dvw accumulators one hop along the same ring as :func:`_ring_chunks`, and return them.

    Each accumulator travels *with* the lon chunk it belongs to. At step ``s`` rank ``r``
    holds chunk ``(r + s) % P`` and adds its contribution to the accumulator it currently
    carries; the next hop goes to ``r - 1``, which holds that same chunk at step ``s + 1``.
    So after the ``P - 1`` in-loop hops plus one final hop, every accumulator is back at the
    rank owning its chunk, fully reduced.

    This is a ring reduce-scatter, and it replaces accumulating into a buffer spanning the
    *whole global longitude axis* and all-reducing that. The buffer was the one allocation
    here that did not shrink as azimuth ranks were added -- ``B x H_halo x nlon_global x C``
    in fp32, twice -- so per-rank cost went up with the group size while the slice actually
    kept went down. It also moves less: ``P`` chunk-sized hops against the all_reduce's
    ``2 (P - 1)`` chunk-equivalents.

    A ``None`` accumulator (that branch needs no gradient) is skipped, so the rotation costs
    nothing for branches that were pruned by the autograd contract. ``next_nlon`` is the
    width of the chunk the received accumulator belongs to. :func:`~torch_harmonics.distributed.ring_shift`
    returns the received accumulators cloned, since the next step's kernel or ``add_`` writes into them.
    """
    shapes = [None if acc is None else (*acc.shape[:2], next_nlon, acc.shape[3]) for acc in (dkw_acc, dvw_acc)]
    return ring_shift((dkw_acc, dvw_acc), az_group, shapes)


def _per_head(packed: torch.Tensor, num_heads: int) -> torch.Tensor:
    """``[B, H, W, nh * C]`` -> ``[B, H, W, nh, C]``: split the packed channel axis. A view."""
    return packed.unflatten(-1, (num_heads, -1))


def _stat_per_head(stat: torch.Tensor) -> torch.Tensor:
    """``[B, nh, H, W]`` softmax statistic -> ``[B, H, W, nh, 1]``, broadcastable against :func:`_per_head`."""
    return stat.permute(0, 2, 3, 1).unsqueeze(-1)


def _refuse_double_backward():
    """Raise under ``create_graph=True``: the backward of the ring kernels is itself kernels that autograd cannot differentiate."""
    if _create_graph_requested():
        raise RuntimeError(
            "The longitude-split backends of DistributedNeighborhoodAttentionS2 (ring, all-gather) do not support double backward (create_graph=True): "
            "their backward runs the ring attention kernels, "
            "whose own gradients autograd cannot compute."
        )


class _RingNeighborhoodAttentionFn(torch.autograd.Function):
    """
    Forward ring attention and its backward ring, in either direction.

    K/V live on the input grid, sharded and lat-halo-padded, and rotate around the azimuth
    ring; Q and the output live on the output grid and stay local. ``upsample`` picks the
    kernels: the gather kernels for self-attention and downsampling, whose psi rows are
    this rank's output latitudes, and the scatter kernels for upsampling, whose psi rows are
    its halo-padded input latitudes (see :class:`_AzimuthSplitBackend`). Everything else, the ring,
    the state and the finalization, is the same in both.

    Channels-last with the heads packed along the channel dim, as in the serial
    kernels; the ring carries these tensors as they are, so no step converts:

    kw, vw : [B, H_halo, W_in_local, nh * C_k / nh * C_v]  lat-halo-padded
    qw     : [B, H_out_local, W_out_local, nh * C_k]

    State buffers follow the kernels' ABI:
      y_acc        : [B, H_out, W_out, nh * C_v]
      alpha_k/kvw  : [B, H_out, W_out, nh * C_k]
      alpha_sum/qdotk_max/integral : [B, nh, H_out, W_out]
    """

    @staticmethod
    @_custom_fwd(device_type="cuda")
    def forward(
        kw,
        vw,
        qw,
        psi_seg,
        psi_seg_off,
        ring_weights,
        upsample: bool,
        num_heads: int,
        nlon_in: int,
        nlon_out_global: int,
        lon_chunk_starts: list,
        nlon_kx_list: list,
        lat_halo_start: int,
        nlat_out_local: int,
        nlon_out_local: int,
        az_group,
        az_rank: int,
        az_size: int,
    ):
        B = kw.shape[0]
        C_v = vw.shape[-1]
        device = kw.device

        # Capture input dtype so we can cast the user-visible output (y_out)
        # back at the end of forward. The internal accumulators (y_acc,
        # alpha_sum, qdotk_max) stay fp32 — softmax stability requires that,
        # and the saved alpha_sum/qdotk_max feed fp32 math in backward.
        inp_dtype = kw.dtype

        # State buffers in the kernels' ABI: y_acc packed like the activations,
        # one softmax statistic per (batch, head, point).
        y_acc = torch.zeros(B, nlat_out_local, nlon_out_local, C_v, device=device, dtype=torch.float32)
        alpha_sum = torch.zeros(B, num_heads, nlat_out_local, nlon_out_local, device=device, dtype=torch.float32)
        qdotk_max = torch.full((B, num_heads, nlat_out_local, nlon_out_local), float("-inf"), device=device, dtype=torch.float32)

        # already in the kernels' layout: the ring sends and receives these directly
        kw = kw.contiguous()
        vw = vw.contiguous()
        qw = qw.contiguous()

        step_kernel = attention_kernels.forward_ring_step_upsample if upsample else attention_kernels.forward_ring_step
        psi = (ring_weights, psi_seg, psi_seg_off, num_heads, nlon_in, nlon_out_global)
        local = (lat_halo_start, nlat_out_local, nlon_out_local)

        for _, lon_lo, kw_chunk, vw_chunk in _ring_chunks(kw, vw, az_group, lon_chunk_starts, nlon_kx_list):
            step_kernel.default(kw_chunk, vw_chunk, qw, y_acc, alpha_sum, qdotk_max, *psi, lon_lo, *local)

        # Finalize: y = y_acc / alpha_sum, per head. Cast back to the input dtype
        # to keep the op faithful to its input dtype.
        y_out = (_per_head(y_acc, num_heads) * _stat_per_head(_reciprocal_or_zero(alpha_sum))).flatten(-2)  # [B, H, W, nh * C_v]
        y_out = y_out.to(dtype=inp_dtype)

        # alpha_sum and qdotk_max are returned so setup_context can save them;
        # they are marked non-differentiable there, so backward still only
        # receives one gradient argument (dy for y_out).
        return y_out, alpha_sum, qdotk_max

    @staticmethod
    @_custom_setup_context(device_type="cuda")
    def setup_context(ctx, inputs, output):
        kw, vw, qw, psi_seg, psi_seg_off, ring_weights = inputs[:6]
        y_out, alpha_sum, qdotk_max = output
        # alpha_sum and qdotk_max are internal accumulators, not true outputs;
        # marking them non-differentiable keeps backward's signature as (ctx, dy).
        ctx.mark_non_differentiable(alpha_sum, qdotk_max)
        ctx.save_for_backward(kw, vw, qw, psi_seg, psi_seg_off, ring_weights, alpha_sum, qdotk_max)
        # the non-tensor arguments, in the order of forward
        ctx.args = inputs[6:]

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, dy, _dalpha_sum, _dqdotk_max):
        _refuse_double_backward()
        # _dalpha_sum and _dqdotk_max are always None (non-differentiable outputs)
        kw, vw, qw, psi_seg, psi_seg_off, ring_weights, fwd_alpha_sum, fwd_qdotk_max = ctx.saved_tensors
        (upsample, num_heads, nlon_in, nlon_out_global, lon_chunk_starts, nlon_kx_list, lat_halo_start, nlat_out_local, nlon_out_local, az_group, az_rank, az_size) = ctx.args
        nargs = 6 + len(ctx.args)

        # Autograd contract: skip per-branch work (kernel calls, ring exchanges) for any
        # of {kw, vw, qw} that doesn't need a gradient, and return None in those slots.
        # This is what lets torch.compile / AOTAutograd prune dead subgraphs (including
        # the NCCL exchanges) from the compiled backward.
        kw_needs_grad = ctx.needs_input_grad[0]
        vw_needs_grad = ctx.needs_input_grad[1]
        qw_needs_grad = ctx.needs_input_grad[2]

        # Defensive: if somehow none of (kw, vw, qw) need grad (e.g., user wired
        # requires_grad onto one of the index buffers), there's nothing to compute.
        if not (kw_needs_grad or vw_needs_grad or qw_needs_grad):
            return (None,) * nargs

        B, H_halo, _, C_k = kw.shape
        C_v = vw.shape[-1]
        device = kw.device

        # Capture input dtypes so the returned grads can be cast back. The
        # backward ring kernels consume kw/vw/qw/dy in their native dtype (Tier B:
        # widen fp16/bf16 at load, fp32 compute/accumulation). Keeping them native
        # — instead of upcasting to fp32 here — also keeps the backward ring
        # exchange at 16-bit under AMP (halved K/V comm volume), matching the
        # forward ring. The fp32 accumulators (integral_buf, alpha_k/kvw_buf,
        # dkw/dvw_acc) are unaffected; the returned grads are cast back to the
        # captured input dtypes at the end.
        kw_dtype = kw.dtype
        vw_dtype = vw.dtype
        qw_dtype = qw.dtype
        dy = dy.contiguous()  # [B, H, W, nh * C_v], native dtype
        qw = qw.contiguous()
        kw = kw.contiguous()
        vw = vw.contiguous()

        psi = (ring_weights, psi_seg, psi_seg_off, num_heads, nlon_in, nlon_out_global)
        local = (lat_halo_start, nlat_out_local, nlon_out_local)
        ring = (az_group, lon_chunk_starts, nlon_kx_list)

        # ----------------------------------------------------------------
        # Backward pass 1: re-accumulate {integral, alpha_k, alpha_kvw} via ring.
        # Required whenever any of (kw, vw, qw) needs grad: integral feeds
        # pass-2's integral_norm and dqy reads alpha_k/alpha_kvw. The kernel
        # writes all three buffers in one call, so pass-1 cannot be pruned
        # per-branch.
        # The gather kernel recomputes the softmax statistics into scratch buffers
        # alongside; the scatter kernel reads the saved forward maximum instead. Either
        # way the finalization below uses the SAVED forward statistics, which are
        # authoritative.
        # ----------------------------------------------------------------
        integral_buf = torch.zeros(B, num_heads, nlat_out_local, nlon_out_local, device=device, dtype=torch.float32)
        alpha_k_buf = torch.zeros(B, nlat_out_local, nlon_out_local, C_k, device=device, dtype=torch.float32)
        alpha_kvw_buf = torch.zeros_like(alpha_k_buf)
        if upsample:
            pass1_kernel = attention_kernels.backward_ring_step_upsample_pass1
            stats = (fwd_qdotk_max,)
        else:
            pass1_kernel = attention_kernels.backward_ring_step_pass1
            stats = (torch.zeros_like(integral_buf), torch.full_like(integral_buf, float("-inf")))

        for _, lon_lo, kw_chunk, vw_chunk in _ring_chunks(kw, vw, *ring):
            pass1_kernel.default(kw_chunk, vw_chunk, qw, dy, *stats, integral_buf, alpha_k_buf, alpha_kvw_buf, *psi, lon_lo, *local)

        # ----------------------------------------------------------------
        # Finalize pass-1 outputs.
        # ----------------------------------------------------------------
        alpha_sum_inv = _reciprocal_or_zero(fwd_alpha_sum)  # [B, nh, H, W]

        # integral_norm only feeds pass-2; skip if neither kw nor vw needs grad.
        if kw_needs_grad or vw_needs_grad:
            integral_norm = integral_buf * alpha_sum_inv  # [B, nh, H, W]

        # dqy[b,h,w,c] = inv_sq*(alpha_sum*alpha_kvw - integral*alpha_k), per head
        if qw_needs_grad:
            alpha_sum_inv_sq = alpha_sum_inv**2
            dqy = _stat_per_head(alpha_sum_inv_sq) * (
                _stat_per_head(fwd_alpha_sum) * _per_head(alpha_kvw_buf, num_heads) - _stat_per_head(integral_buf) * _per_head(alpha_k_buf, num_heads)
            )
            dqy = dqy.flatten(-2).to(dtype=qw_dtype)  # [B, H, W, nh * C_k]
        else:
            dqy = None

        # ----------------------------------------------------------------
        # Backward pass 2: scatter dkw/dvw contributions.
        # Each GPU computes its contribution to every lon chunk it visits, and a ring
        # reduce-scatter carries each chunk's accumulator back to the rank owning it
        # (see _ring_grad). The accumulator is chunk-sized, so this is the whole local
        # gradient at the end -- no allreduce and no slice.
        # Skip entirely if neither kw nor vw needs grad; a branch that does not
        # need one still gets a scratch output, since the fused kernel writes
        # both in a single call.
        # ----------------------------------------------------------------
        if kw_needs_grad or vw_needs_grad:
            pass2_kernel = attention_kernels.backward_ring_step_upsample_pass2 if upsample else attention_kernels.backward_ring_step_pass2
            # The gather kernel accumulates into its gradient outputs with atomicAdd and
            # never clears them, so the accumulator goes in directly. The scatter kernel
            # *assigns* them (`dkx[chan] = sh_dk[chan]` in attention_cuda_bwd_ring_upsample.cu):
            # each input cell is written by exactly one row, so it stores instead of
            # reducing, and the accumulator has to take a zeroed per-step temp and add it.
            accumulates = not upsample

            # the accumulator starts on this rank's own chunk, which is the one it holds
            # at step 0, and is re-sized by each hop to match the chunk it then carries
            my_nlon = nlon_kx_list[az_rank]
            dkw_acc = torch.zeros(B, H_halo, my_nlon, C_k, device=device, dtype=torch.float32) if kw_needs_grad else None
            dvw_acc = torch.zeros(B, H_halo, my_nlon, C_v, device=device, dtype=torch.float32) if vw_needs_grad else None

            for step, lon_lo, kw_chunk, vw_chunk in _ring_chunks(kw, vw, *ring):
                nlon_kx = kw_chunk.shape[2]
                dkw_out = dkw_acc if kw_needs_grad and accumulates else torch.zeros(B, H_halo, nlon_kx, C_k, device=device, dtype=torch.float32)
                dvw_out = dvw_acc if vw_needs_grad and accumulates else torch.zeros(B, H_halo, nlon_kx, C_v, device=device, dtype=torch.float32)

                pass2_kernel.default(kw_chunk, vw_chunk, qw, dy, fwd_alpha_sum, fwd_qdotk_max, integral_norm, dkw_out, dvw_out, *psi, lon_lo, *local)

                if not accumulates:
                    if kw_needs_grad:
                        dkw_acc.add_(dkw_out)
                    if vw_needs_grad:
                        dvw_acc.add_(dvw_out)

                # the accumulators follow the chunks they belong to, in the same direction
                # and to the same per-chunk width
                if step < az_size - 1:
                    dkw_acc, dvw_acc = _ring_grad(dkw_acc, dvw_acc, az_group, nlon_kx_list[(az_rank + step + 1) % az_size])

            # One final hop returns each accumulator to the rank owning its chunk: after the
            # loop a rank carries the accumulator for chunk az_rank - 1, which is send_to.
            if az_size > 1:
                dkw_acc, dvw_acc = _ring_grad(dkw_acc, dvw_acc, az_group, my_nlon)

            # The accumulator IS the local chunk now, already in the layout of kw/vw.
            # No halo stripping: dkw/dvw must match kw/vw shape (= key_halo/value_halo);
            # the halo exchange's backward returns the halo rows to their owners.
            dkw = dkw_acc.to(dtype=kw_dtype) if kw_needs_grad else None  # [B, H_halo, W_local, nh * C_k]
            dvw = dvw_acc.to(dtype=vw_dtype) if vw_needs_grad else None  # [B, H_halo, W_local, nh * C_v]
        else:
            dkw = None
            dvw = None

        # gradients for (kw, vw, qw), and None for psi_seg, psi_seg_off, ring_weights and
        # every non-tensor argument
        return (dkw, dvw, dqy) + (None,) * (nargs - 3)


# ---------------------------------------------------------------------------
# Ring backends
# ---------------------------------------------------------------------------


def _cast_and_halo(layer: "DistributedNeighborhoodAttentionS2", key: torch.Tensor, value: torch.Tensor, query_scaled: torch.Tensor):
    """
    What every backend here does first: the autocast cast, then the latitude halo.

    Under autocast, k/v/q are cast to the autocast dtype before ``.apply()`` -- mirrors
    PyTorch's autocast-eligible-op dataflow. Upstream projections under autocast already
    produce the autocast dtype, so this is usually a no-op; it covers an fp32-producing
    upstream. Casting first means the halo rows travel in that dtype too, not in fp32.

    key/value arrive as ``[B, H_in_local, W_in_local, C]``, latitude on dim 1, or on a
    ragged layer as ``[B, P_in_local, C]``, the flat points of whole rings on dim 1. The
    halo exchange is differentiable and dtype-agnostic, and only runs when there is an
    actual polar split; otherwise it is the identity.
    """
    key, value, query_scaled = _cast_to_autocast_dtype(key, value, query_scaled)

    if layer.comm_size_polar > 1:
        key = polar_halo_exchange(key, layer.halo, lat_dim=1)
        value = polar_halo_exchange(value, layer.halo, lat_dim=1)

    return key, value, query_scaled


def _require_halo_covers(layer: "DistributedNeighborhoodAttentionS2", hi_global: torch.Tensor) -> None:
    """
    Every input latitude a local output row reaches must be in the halo-padded chunk.

    The ring kernels skip an arc whose latitude falls outside the chunk, as they must for
    pole padding, so a halo sized too small would not fail -- it would drop neighbours and
    return a plausible, wrong result. The halo is derived from the geometry by
    compute_polar_halo_radius; this holds that derivation to the pattern it has to serve.
    Construction time only, so none of it is traced.
    """
    lo = layer.lat_halo_start
    hi = lo + layer.nlat_in_local + 2 * layer.r_lat
    outside = (hi_global < lo) | (hi_global >= hi)
    if bool(outside.any()):
        missing = sorted(set(hi_global[outside].tolist()))
        raise RuntimeError(
            f"DistributedNeighborhoodAttentionS2: the latitude halo (r_lat={layer.r_lat}) does not cover the input "
            f"latitudes {missing[:8]}{'...' if len(missing) > 8 else ''} that this rank's output rows reach; the chunk "
            f"spans [{lo}, {hi}). This is a bug in the halo derivation, not in the arguments."
        )


# the device types the ring kernels exist for: CUDA, in a CUDA build, and nothing else.
# Both directions are built together, so this is the same set for either.
_RING_DEVICES = _kernel_device_types("attention_kernels::forward_ring_step") & _kernel_device_types("attention_kernels::forward_ring_step_upsample")


def _check_ring_inputs(key: torch.Tensor) -> None:
    """
    Refuse, with a message that says why, what the ring kernels cannot do, instead of
    leaving the op dispatcher to report a missing kernel or the kernels to round float64
    to float32. The serial layer hands both cases to its torch reference; this layer has
    none, so it refuses.

    The dtype is checked first, so that it is reported on any device. Both tests read
    tensor metadata that is static under dynamo, so on a supported input they fold to a
    constant and cost no graph break. The messages close over plain strings only, never a
    tensor (see torch_harmonics.utils.check).
    """
    check(
        key.dtype != torch.float64,
        lambda: (
            "DistributedNeighborhoodAttentionS2 does not support float64: the ring kernels compute in float32, and there is no "
            "reference implementation to fall back to. Use float32, or float16/bfloat16 through autocast."
        ),
    )
    device_type = key.device.type
    check(
        device_type in _RING_DEVICES,
        lambda: (
            f"DistributedNeighborhoodAttentionS2 has no {device_type} implementation: the ring kernels run on CUDA only, "
            f"and this build has them for {', '.join(sorted(_RING_DEVICES)) or 'no device'}. Move the layer and its inputs to a CUDA device."
        ),
    )


def _gather_arcs(layer: "DistributedNeighborhoodAttentionS2"):
    """
    This rank's arcs in the gather direction: its output latitudes' rows of the serial arcs.

    The arcs are folded -- one row per output latitude, the other longitudes of the ring
    reached by the p-shift -- so those rows are a contiguous slice, and nothing global is
    ever expanded. The arc starts are canonical at global wo = 0 and the kernels shift them
    by pscale * wo with the LOCAL wo, so the missing pscale * lon_lo_out is added here, once:

        (lo + pscale * (lon_lo_out + wo_local)) % nlon_in
            == ((lo + pscale * lon_lo_out) % nlon_in + pscale * wo_local) % nlon_in

    pscale = 1 when nlon_in == nlon_out (same-shape case).
    """
    lat_lo = layer.lat_lo_out
    lat_hi = lat_lo + layer.nlat_out_local

    arcs = layer._neighborhood_arcs()
    start = int(arcs.offsets[lat_lo])
    end = int(arcs.offsets[lat_hi])

    seg = arcs.segments[start:end].clone()
    seg_off = arcs.offsets[lat_lo : lat_hi + 1] - arcs.offsets[lat_lo]

    # the arcs' input latitudes are global; each must be inside the chunk
    _require_halo_covers(layer, seg[:, 0].to(torch.int64))

    pscale = layer.nlon_in // layer.nlon_out
    seg[:, 1] = (seg[:, 1] + pscale * layer.lon_lo_out) % layer.nlon_in

    return seg, seg_off


def _scatter_arcs(layer: "DistributedNeighborhoodAttentionS2"):
    """
    This rank's arcs in the scatter direction (upsampling).

    The serial arcs have rows keyed by the input lat hi in [0, nlat_in) and arcs
    (ho, lo, len) on the fine output grid, with lo canonical at wi = 0. This rank's
    arcs

      * re-key the rows to the halo-padded LOCAL input lat range
        [lat_halo_start, lat_halo_start + nlat_halo); pole-padding rows
        (hi outside the global grid) are empty,
      * keep only arcs whose output row ho falls into the local output shard
        and re-key ho to ho_local = ho - lat_lo_out,
      * pre-shift lo by -lon_lo_out (mod nlon_out), so the kernel's serial shift
        (lo + pscale_out * wi_global) mod nlon_out lands relative to this rank's
        first output longitude, and clipping to [0, nlon_out_local) keeps the
        part it owns.
    """
    nlon_out = layer.nlon_out
    lat_lo_out = layer.lat_lo_out
    lat_hi_out = lat_lo_out + layer.nlat_out_local
    lon_lo_out = layer.lon_lo_out

    nlat_halo = layer.nlat_in_local + 2 * layer.r_lat

    arcs = layer._neighborhood_arcs()
    segments = arcs.segments
    offsets = arcs.offsets.to(torch.int64)

    # input-lat row index of every arc
    hi_of_seg = torch.repeat_interleave(torch.arange(layer.nlat_in, dtype=torch.int64), offsets.diff())
    ho = segments[:, 0].to(torch.int64)

    # every arc feeding a local output row must come from an input row in the chunk;
    # the in-range test below then only discards arcs of other ranks' output rows
    local_out = (ho >= lat_lo_out) & (ho < lat_hi_out)
    _require_halo_covers(layer, hi_of_seg[local_out])

    # keep arcs whose input row lies in the halo-padded local range and whose
    # output row is owned by this polar rank
    hi_local = hi_of_seg - layer.lat_halo_start
    mask = local_out & (hi_local >= 0) & (hi_local < nlat_halo)

    seg = segments[mask].clone()
    seg[:, 0] -= lat_lo_out
    seg[:, 1] = (seg[:, 1] - lon_lo_out) % nlon_out

    # rebuild the row offsets over the halo-padded local rows; masked selection
    # preserves the row-major order, so seg is already consistent with seg_off
    counts = torch.bincount(hi_local[mask], minlength=nlat_halo)
    seg_off = torch.zeros(nlat_halo + 1, dtype=arcs.offsets.dtype)
    seg_off[1:] = torch.cumsum(counts, dim=0)

    return seg, seg_off


class _AzimuthSplitBackend(AttentionBackendS2):
    """
    The ring kernels on a pair of regular grids split along longitude, in either direction.

    What every backend of a longitude-split regular pair shares: this rank's arcs, cut from
    the serial ones by output latitude when gathering (self-attention and downsampling, see
    :func:`_gather_arcs`) or by halo-padded input latitude when scattering (upsampling, see
    :func:`_scatter_arcs`), the ring quadrature weights, and the attention itself, run by
    :class:`_RingNeighborhoodAttentionFn` over a walk of K/V chunks that each cover a range
    of longitudes. Q and the softmax state stay local. How the other ranks' longitudes reach
    this rank is what the subclasses differ in: :class:`RingExchangeBackend` rotates the
    chunks around the azimuth ring, :class:`AllGatherBackend` gathers them into one.
    """

    # No device test: the ring ops exist only for CUDA, but a layer built on CPU is
    # normally moved there before it runs, so construction must not refuse. There is no
    # reference to fall back to either; __call__ refuses a device without the kernels.
    @classmethod
    def available(cls, layer: "DistributedNeighborhoodAttentionS2", device: torch.device) -> bool:
        return not layer.ragged

    def prepare(self, layer: "DistributedNeighborhoodAttentionS2", device: torch.device) -> Dict[str, torch.Tensor]:
        seg, seg_off = _scatter_arcs(layer) if layer.upsample else _gather_arcs(layer)
        return {"ring_weights": _ring_weights(layer, device), "psi_seg": seg.contiguous().to(device), "psi_seg_off": seg_off.contiguous().to(device)}

    @staticmethod
    def _attend(layer, key, value, query_scaled, lon_chunk_starts: list, lon_chunk_shapes: list, group, rank: int, size: int):
        """
        Attention over the K/V chunks of the ring of ``group``, chunk ``g`` covering
        ``lon_chunk_shapes[g]`` longitudes from ``lon_chunk_starts[g]``; with ``group=None``
        a ring of one, whose only chunk is ``key``/``value`` itself.

        Returns ``[B, H_out_local, W_out_local, nh * C_v]``.
        """
        out, _, _ = _RingNeighborhoodAttentionFn.apply(
            key,
            value,
            query_scaled,
            layer.psi_seg,
            layer.psi_seg_off,
            layer.ring_weights,
            layer.upsample,
            layer.num_heads,
            layer.nlon_in,
            layer.nlon_out,
            lon_chunk_starts,
            lon_chunk_shapes,
            layer.lat_halo_start,
            layer.nlat_out_local,
            layer.nlon_out_local,
            group,
            rank,
            size,
        )
        return out


class RingExchangeBackend(_AzimuthSplitBackend):
    """
    K/V rotate around the azimuth ring, one rank's longitudes at a time.

    Each rank holds only its own K/V chunk and the one in flight, and every hop overlaps
    the attention on the chunk before it; the backward carries the dK/dV accumulators back
    around the same ring to the ranks owning them (a ring reduce-scatter, see :func:`_ring_grad`).
    """

    name = "ring"

    @classmethod
    def available(cls, layer: "DistributedNeighborhoodAttentionS2", device: torch.device) -> bool:
        return super().available(layer, device) and layer.kv_exchange == "ring"

    def __call__(self, layer, key, value, query_scaled):
        _check_ring_inputs(key)
        key, value, query_scaled = _cast_and_halo(layer, key, value, query_scaled)
        return self._attend(layer, key, value, query_scaled, layer.lon_in_starts, layer.lon_in_shapes, azimuth_group(), layer.comm_rank_azimuth, layer.comm_size_azimuth)


class AllGatherBackend(_AzimuthSplitBackend):
    """
    K/V gathered over the azimuth group, then attended to in one step.

    After the latitude halo every rank all-gathers the K/V band along longitude, and runs the
    ring kernels once, as a ring of one whose only chunk covers all longitudes from 0: the
    arcs are in global longitudes and the kernels place a chunk by its first one, so that
    chunk is the union of the ring's. The gather's backward reduce-scatters the full-width
    dK/dV back to the ranks owning them (:func:`~torch_harmonics.distributed.gather_from_copy_to_azimuth_region`).

    Against :class:`RingExchangeBackend` it trades memory for latency: two all-gathers in the
    forward (K and V) and two reduce-scatters in the backward (dK and dV), with one kernel
    launch per pass, instead of chains of hops, each overlapped with one chunk. But every
    rank holds the full-width K/V band, and in the backward the full-width float32 dK/dV,
    which the ring's reduce-scatter keeps chunk-sized.
    """

    name = "all-gather"

    @classmethod
    def available(cls, layer: "DistributedNeighborhoodAttentionS2", device: torch.device) -> bool:
        return super().available(layer, device) and layer.kv_exchange == "all-gather"

    def __call__(self, layer, key, value, query_scaled):
        _check_ring_inputs(key)
        key, value, query_scaled = _cast_and_halo(layer, key, value, query_scaled)
        if layer.comm_size_azimuth > 1:
            # [B, H_halo, W_in_local, C] -> [B, H_halo, nlon_in, C], in global longitude order
            key = gather_from_copy_to_azimuth_region(key, 2, layer.lon_in_shapes)
            value = gather_from_copy_to_azimuth_region(value, 2, layer.lon_in_shapes)
        return self._attend(layer, key, value, query_scaled, [0], [layer.nlon_in], None, 0, 1)


# ---------------------------------------------------------------------------
# Ragged backends: HEALPix, or a regular grid paired with one
# ---------------------------------------------------------------------------


class _HaloMixin:
    """
    Run a serial ragged backend on this rank's band: borrow the halo, then hand over.

    The serial backends read the layer's block of the problem -- its arcs, the input rings
    and points they index, its output points -- and the distributed layer narrows that
    block to its band, so they need nothing else. A ragged grid decomposes along latitude
    only, so there is no azimuth ring: every neighbour of a local output point lies in this
    rank's band of input rings or in the whole rings its polar neighbours lend it. The
    ragged kernels only ever gather, in either direction, so the halo is on K/V alone, and
    its backward, which returns the borrowed gradients to their owners, is the exchange's
    own.
    """

    def __call__(self, layer, key, value, query_scaled):
        return super().__call__(layer, *_cast_and_halo(layer, key, value, query_scaled))


class RaggedHaloOptimizedBackend(_HaloMixin, RaggedOptimizedBackend):
    """The serial compiled ragged kernels, CPU or CUDA, on this rank's halo-padded band; see :class:`_HaloMixin`."""

    name = "ragged-halo-optimized"


class RaggedHaloReferenceBackend(_HaloMixin, RaggedReferenceBackend):
    """The serial ragged torch reference on this rank's halo-padded band; see :class:`_HaloMixin`."""

    name = "ragged-halo-reference"


# ---------------------------------------------------------------------------
# Distributed Neighborhood Attention on the 2-sphere
# ---------------------------------------------------------------------------


class DistributedNeighborhoodAttentionS2(NeighborhoodAttentionS2):
    """
    Distributed neighborhood attention on the 2-sphere, with the keys and values of other
    ranks exchanged along longitude and a halo exchange along latitude.

    On a pair of regular grids the data is split along both latitude (polar group) and
    longitude (azimuth group). Self-attention (``grid_in == grid_out``), downsampling
    (``nlon_in % nlon_out == 0``) and upsampling (``nlon_out % nlon_in == 0``)
    cross-attention are supported. Queries and the softmax state stay local; the other
    azimuth ranks' keys and values reach a rank as chosen by ``kv_exchange``.

    On a pair of regular grids this requires the compiled kernels, which run on CUDA only:
    ``optimized_kernel`` must be ``True`` and the inputs must live on a CUDA device, in
    float32 (or float16/bfloat16 under autocast). ``kv_exchange`` chooses the exchange:
    ``"ring"`` (the default) rotates the keys and values around the azimuth ring, one
    rank's longitudes at a time, so that each rank holds only its own chunk and the one in
    flight and every hop overlaps the attention on a chunk. ``"all-gather"`` gathers them
    over the azimuth group and attends to all of them in one step: an all-gather each for K
    and V in the forward, a reduce-scatter each for dK and dV in the backward, and one
    kernel launch per pass, but every rank holds the full-width K/V band, and in the
    backward the full-width float32 gradients of both. The two agree up to the order of
    summation. With a single azimuth rank they compute the same thing.

    A :class:`~torch_harmonics.healpix.HealpixGrid` on either side makes the layer ragged,
    as in the serial layer. A ragged grid is split along latitude only, into bands of whole
    rings, so the layer then requires an azimuth group of size one. Each rank borrows the
    whole input rings its output points reach from its polar neighbours, through a
    :class:`~torch_harmonics.distributed.PolarHaloPlan` built from those ranges, and runs
    the serial ragged backends on its band: the compiled kernels, on CPU or CUDA, or the
    torch reference with ``optimized_kernel=False`` or a float64 layer. ``kv_exchange`` does
    not apply there; ``"all-gather"`` is refused.

    The grid arguments describe the global grids. The inputs and the output are this rank's
    local shards: ``(batch, channels, nlat_local, nlon_local)`` on a regular grid and
    ``(batch, channels, npoints_local)`` on a ragged one, with ``in_channels`` for query, key
    and value and ``out_channels`` for the output.

    .. seealso::
        :class:`torch_harmonics.NeighborhoodAttentionS2`
            Serial counterpart with full parameter documentation.

    Parameters
    ----------
    kv_exchange : str, optional
        ``"ring"`` (default) or ``"all-gather"``, on a pair of regular grids; see above.
        Every other parameter is the serial layer's.

    Notes
    -----
    On a pair of regular grids neither backend supports double backward: a backward with
    ``create_graph=True`` raises a ``RuntimeError``. The ragged (HEALPix) path supports it
    as the serial layer does.
    """

    _backends = (RaggedHaloOptimizedBackend, RaggedHaloReferenceBackend, RingExchangeBackend, AllGatherBackend)

    @_rejects_legacy_signature(
        'in_channels, in_shape, out_shape, grid_in="equiangular", grid_out="equiangular", num_heads=1, scale=None, '
        "use_qknorm=False, bias=True, theta_cutoff=None, k_channels=None, out_channels=None, optimized_kernel=True",
        grid_in="in_shape",
        grid_out="out_shape",
    )
    def __init__(
        self,
        grid_in: GridS2,
        grid_out: GridS2,
        in_channels: int,
        num_heads: Optional[int] = 1,
        scale: Optional[Union[float, torch.Tensor]] = None,
        use_qknorm: Optional[bool] = False,
        bias: Optional[bool] = True,
        theta_cutoff: Optional[float] = None,
        k_channels: Optional[int] = None,
        out_channels: Optional[int] = None,
        optimized_kernel: Optional[bool] = True,
        kv_exchange: str = "ring",
    ):
        # On a pair of regular grids the longitude-split backends re-shift arc starts by pscale * lon_lo,
        # and the ring kernels shift them by pscale * wo, which is the p-shift of a regular
        # grid. A ragged grid on either side takes the serial ragged path instead, as the
        # serial layer does, and that has a reference, so only the regular pair needs the
        # compiled kernels. Decided on the angular grids, on a product.
        ragged = not all(isinstance(split_radial(grid)[0], RegularGridS2) for grid in (grid_in, grid_out))
        if kv_exchange not in ("ring", "all-gather"):
            raise ValueError(f"DistributedNeighborhoodAttentionS2: kv_exchange must be 'ring' or 'all-gather', got {kv_exchange!r}")
        if ragged and kv_exchange == "all-gather":
            raise ValueError(
                "DistributedNeighborhoodAttentionS2: kv_exchange='all-gather' applies to a pair of regular grids only. A ragged pair "
                "is split along latitude alone, into whole rings that the halo backends read without any exchange along longitude."
            )
        # read by the backends' available(), during the selection at the end of super().__init__
        self.kv_exchange = kv_exchange
        if not ragged:
            # the ring exchange is implemented only in the compiled kernels; refuse a request for
            # the reference path rather than silently running the optimized one instead
            if not optimized_kernel:
                raise ValueError("DistributedNeighborhoodAttentionS2 has no reference implementation on a pair of regular grids; optimized_kernel=False is not supported.")
            if not optimized_kernels_is_available():
                raise RuntimeError("Optimized kernels are required to run DistributedNeighborhoodAttentionS2 on a pair of regular grids.")

        # the decomposition is settled in _setup, which the base class calls just before
        # it selects a backend
        super().__init__(
            grid_in,
            grid_out,
            in_channels,
            num_heads=num_heads,
            scale=scale,
            use_qknorm=use_qknorm,
            bias=bias,
            theta_cutoff=theta_cutoff,
            k_channels=k_channels,
            out_channels=out_channels,
            optimized_kernel=optimized_kernel if ragged else True,
        )

    def extra_repr(self):
        return f"{super().extra_repr()}, kv_exchange={self.kv_exchange!r}"

    def _shard_key(self):
        # this rank's block: its place in the process grid and the halo it borrows
        return (self.comm_rank_polar, self.comm_size_polar, self.comm_rank_azimuth, self.comm_size_azimuth, self.halo)

    def _setup(self) -> None:
        """Split the grids across the polar group, and the azimuth group on a pair of regular grids, and plan the halo."""

        # the fields are checked and shaped against the shards. The ring and the halo
        # exchange need every rank's extent, not just this one's, which is what the shards'
        # shape lists carry.
        _shard_grid_pair(self)
        self._field_in, self._field_out = self.shard_in, self.shard_out

        if self.ragged:
            self._setup_ragged()
        else:
            self._setup_regular()

    def _setup_regular(self) -> None:
        """The ring path's extents on a pair of regular grids, its uniform-pscale check, and the latitude halo."""

        self.lat_in_shapes = list(self.shard_in.lat_shapes)
        self.lon_in_shapes = list(self.shard_in.lon_shapes)
        self.lat_out_shapes = list(self.shard_out.lat_shapes)
        self.lon_out_shapes = list(self.shard_out.lon_shapes)

        # local sizes for this rank
        self.nlat_in_local = self.shard_in.nlat
        self.nlon_in_local = self.shard_in.nlon
        self.nlat_out_local = self.shard_out.nlat
        self.nlon_out_local = self.shard_out.nlon

        # Uniform-pscale invariant: every azimuth rank must carry the same lon pscale.
        # The global divisibility check is inherited from the serial
        # NeighborhoodAttentionS2.__init__, but that is not sufficient in distributed:
        # if the grid hands different ranks different local pscales
        # (e.g. nlon_in=12, nlon_out=4, comm_size_azimuth=3 -> [4,4,4] vs [2,1,1]),
        # the p-shift mapping in the ring exchange is ill-defined.
        if self.upsample:
            pscale_lon = self.nlon_out // self.nlon_in
            for r, (lon_in_r, lon_out_r) in enumerate(zip(self.lon_in_shapes, self.lon_out_shapes)):
                if lon_out_r != pscale_lon * lon_in_r:
                    raise ValueError(
                        f"DistributedNeighborhoodAttentionS2: inconsistent azimuth split at rank {r}: "
                        f"nlon_in_local={lon_in_r}, nlon_out_local={lon_out_r}. "
                        f"Every azimuth rank must satisfy nlon_out_local == (nlon_out // nlon_in) * nlon_in_local "
                        f"= {pscale_lon} * nlon_in_local. "
                        f"Choose (nlon_in, nlon_out, comm_size_azimuth) so that the azimuth split "
                        f"produces uniform local pscale."
                    )
        else:
            pscale_lon = self.nlon_in // self.nlon_out
            for r, (lon_in_r, lon_out_r) in enumerate(zip(self.lon_in_shapes, self.lon_out_shapes)):
                if lon_in_r != pscale_lon * lon_out_r:
                    raise ValueError(
                        f"DistributedNeighborhoodAttentionS2: inconsistent azimuth split at rank {r}: "
                        f"nlon_in_local={lon_in_r}, nlon_out_local={lon_out_r}. "
                        f"Every azimuth rank must satisfy nlon_in_local == (nlon_in // nlon_out) * nlon_out_local "
                        f"= {pscale_lon} * nlon_out_local. "
                        f"Choose (nlon_in, nlon_out, comm_size_azimuth) so that the azimuth split "
                        f"produces uniform local pscale."
                    )

        # global lon offset of every rank's kv chunk, which the ring walks through
        self.lon_in_starts = list(accumulate([0] + self.lon_in_shapes[:-1]))

        self.lon_lo_out = self.shard_out.lon_offset
        self.lat_lo_out = self.shard_out.lat_offset

        # ---- lat halo size ----
        # Derived from the grid geometry rather than measured off the psi: an output latitude
        # can only reach input latitudes within theta_cutoff of it, and the halo is how far
        # that band runs past a rank's own input range. The criterion is symmetric in the two
        # grids, so the same call covers the gather and scatter directions -- the upsample path
        # builds its psi with the shapes swapped, but the latitudes it needs are the same ones.
        # It also raises if the halo outgrows a local chunk, which the immediate-neighbour
        # exchange could not serve.
        colats_in, colats_out = self.grid_in.colats, self.grid_out.colats
        self.r_lat = compute_polar_halo_radius(
            colats_in,
            colats_out,
            effective_theta_cutoff(self.theta_cutoff),
            self.lat_in_shapes,
            self.lat_out_shapes,
        )

        # what this rank exchanges with its polar neighbours: r_lat rows from each, zero-padded
        # at the poles, so every rank's K/V chunk is 2 * r_lat rows longer than its own
        self.halo = PolarHaloPlan.symmetric(self.r_lat, self.comm_rank_polar, self.comm_size_polar)

        # global lat index of the first halo row, which is where the K/V chunks start
        self.lat_halo_start = self.shard_in.lat_offset - self.halo.before

    def _setup_ragged(self) -> None:
        """
        Plan the halo of a ragged pair from the input rings each polar band reads.

        No radius is derived here, unlike on the regular path: the arcs already say which
        input rings every output point reaches, and _plan_ring_band_halo widens each rank's
        own rings to those. The band in flat points is the halo-padded K/V block.
        """
        out_shapes = _point_shapes(self.shard_out)
        out_starts = list(accumulate([0] + out_shapes))

        arcs = self._neighborhood_arcs()
        offsets = arcs.offsets.to(torch.int64)
        seg_ring = arcs.segments[:, 0].to(torch.int64)

        # the input rings every rank's output points reach
        reach = []
        for r in range(self.comm_size_polar):
            s0, s1 = int(offsets[out_starts[r]]), int(offsets[out_starts[r + 1]])
            rings = seg_ring[s0:s1]
            reach.append((int(rings.min()), int(rings.max()) + 1) if s1 > s0 else None)

        try:
            self.halo, self.ring_range_in, self.point_range_in = _plan_ring_band_halo(self.shard_in, reach, self.comm_rank_polar)
        except ValueError as err:
            raise ValueError(f"DistributedNeighborhoodAttentionS2: theta_cutoff={self.theta_cutoff} is too wide for this polar decomposition. {err}") from err

        # the block of the input the serial backends index, see NeighborhoodAttentionS2: the
        # halo-padded K/V block, which is exactly this rank's band
        rank = self.comm_rank_polar
        self.npoints_in_local = _point_shapes(self.shard_in)[rank]
        self.npoints_out_local = out_shapes[rank]
        self.point_lo_out = out_starts[rank]

    def _local_arcs(self) -> NeighborhoodArcsS2:
        """
        This rank's rows of the serial arcs, over the halo-padded input band.

        Rows are cut to the local output points, which are contiguous in flat order, and
        the ring tables to the band's rings, rebased so that the band's first point is 0.
        That is all the serial ragged backends need to treat the band as their whole input.
        Only the ragged backends ask for it; the longitude-split backends cut the global arcs themselves.
        """
        arcs = self._neighborhood_arcs()
        p0, p1 = self.point_lo_out, self.point_lo_out + self.npoints_out_local
        s0, s1 = int(arcs.offsets[p0]), int(arcs.offsets[p1])
        ring_lo, ring_hi = self.ring_range_in

        segments = arcs.segments[s0:s1].clone()
        segments[:, 0] -= ring_lo
        if segments.numel() and (int(segments[:, 0].min()) < 0 or int(segments[:, 0].max()) >= ring_hi - ring_lo):
            raise RuntimeError("DistributedNeighborhoodAttentionS2: an arc of this rank reaches outside its halo band; this is a bug in the halo plan.")

        return arcs._replace(
            segments=segments,
            offsets=arcs.offsets[p0 : p1 + 1] - arcs.offsets[p0],
            ring_base=arcs.ring_base[ring_lo:ring_hi] - arcs.ring_base[ring_lo],
            ring_size=arcs.ring_size[ring_lo:ring_hi],
        )

    def _local_csr(self):
        """This rank's block of the neighbourhood as a column list over the band; see :meth:`_local_arcs`."""
        return self._local_arcs().to_csr()
