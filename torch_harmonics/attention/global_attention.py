# coding=utf-8

# SPDX-FileCopyrightText: Copyright (c) 2025 The torch-harmonics Authors. All rights reserved.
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
Global attention on the 2-sphere: :class:`AttentionS2`, multi-head attention whose softmax
integrates over the whole input grid against its quadrature weights.
"""

import contextlib
import inspect
import math
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from torch_harmonics._field_contract import check_field
from torch_harmonics.attention._attention_utils import _check_batches_match, _check_dtypes_match, _drop_inert_key_bias, _fold_radius_qkv, _resolve_scale
from torch_harmonics.attention._layout import to_nchw, to_nhwc
from torch_harmonics.cache import SharedBufferMixin, shared_table
from torch_harmonics.grid import GridS2, RegularGridS2, RegularGridShardS2, _rejects_legacy_signature, require_grid
from torch_harmonics.radial import split_radial_pair, unfold_radius


@shared_table
def _log_point_weights(grid: GridS2) -> torch.Tensor:
    """
    The log of the input grid's quadrature weights, shifted so that the largest is 0,
    ``(1, 1, 1, npoints)`` float32, shared between layers on that grid.

    The shift is exact, since a constant added to every logit of a row cancels in the
    softmax, and it is what keeps the mask accurate under autocast, which casts it to the
    autocast dtype with the query. Unshifted, the log weights sit around ``log(4 pi / npoints)``,
    -8 to -9 on a 1-degree grid, where bf16 rounds them in steps of up to 1/16, an error of
    up to 3% on each quadrature weight. Shifted, the bulk of the sphere sits near 0 and only
    the near-pole weights, which are small anyway, keep a sizeable absolute rounding.
    """
    log_weights = torch.log(grid.point_weights(torch.float32))
    # 4-d, (1, 1, 1, npoints): cuDNN's fused attention takes a mask only with the batch,
    # head and query axes present, broadcast or not; the other backends take either
    return (log_weights - log_weights.max()).reshape(1, 1, 1, -1)


# The order in which SDPA should try its CUDA backends when there is a mask. Its own default
# tries FlashAttention, then the memory-efficient kernel, then the math fallback, and cuDNN
# only after those, so with a mask, which FlashAttention does not accept, it ends up in the
# memory-efficient kernel. cuDNN's fused attention takes an additive mask, and on GB10 the
# layer's forward plus backward under bf16 autocast is 1.5-1.6x faster with it. Where it
# cannot run (float32, dropout in training, on GB10 head dims above 128) SDPA moves on down
# this list to the memory-efficient kernel, as before.
_MASKED_SDPA_PRIORITY = (
    (SDPBackend.CUDNN_ATTENTION, torch.backends.cuda.cudnn_sdp_enabled),
    (SDPBackend.FLASH_ATTENTION, torch.backends.cuda.flash_sdp_enabled),
    (SDPBackend.EFFICIENT_ATTENTION, torch.backends.cuda.mem_efficient_sdp_enabled),
    (SDPBackend.MATH, torch.backends.cuda.math_sdp_enabled),
)

# sdpa_kernel(..., set_priority=True) reorders the backends; where it is missing, the layer
# leaves SDPA's dispatch alone, since without it the only way to prefer cuDNN would be to
# allow nothing else
_SDPA_HAS_SET_PRIORITY = "set_priority" in inspect.signature(sdpa_kernel).parameters


@torch.compiler.assume_constant_result
def _enabled_sdpa_backends() -> tuple:
    """
    The CUDA SDPA backends currently enabled, in :data:`_MASKED_SDPA_PRIORITY` order.

    Read from the global flags so that a caller's own ``sdpa_kernel`` restriction holds: the
    layer reorders the backends it is allowed, never enables one it is not. Under
    ``torch.compile`` the flags are not traceable; they are read once at trace time, which
    is also when the compiled graph settles on its SDPA kernel, just as it does for an
    SDPA call without this.
    """
    return tuple(backend for backend, enabled in _MASKED_SDPA_PRIORITY if enabled())


def _masked_sdpa_dispatch(query: torch.Tensor):
    """Context for a masked SDPA call: cuDNN first on CUDA where it can be asked for, a no-op otherwise."""
    if not _SDPA_HAS_SET_PRIORITY or query.device.type != "cuda":
        return contextlib.nullcontext()
    return sdpa_kernel(list(_enabled_sdpa_backends()), set_priority=True)


class AttentionS2(SharedBufferMixin, nn.Module):
    r"""
    (Global) attention on the 2-sphere.

    This is ordinary (global) scaled dot-product attention, made geometrically
    faithful on the sphere by folding the numerical quadrature weights of the
    grid into the attention. Following :cite:`Bonev2025`, the softmax over keys becomes a
    quadrature approximation of a continuous attention integral over the sphere:
    the *logarithms* of the spherical quadrature weights are added to the
    pre-softmax attention scores as an additive mask, so that after the softmax
    exponential they act as multiplicative quadrature weights in the
    normalization. Using log-weights lets them be passed directly as the
    ``attn_mask`` of :func:`torch.nn.functional.scaled_dot_product_attention`.

    Incorporating the quadrature weights this way makes the layer a
    resolution-agnostic neural operator (evaluable on arbitrary grids, though the
    learned features remain resolution dependent) and approximately
    :math:`SO(3)`-equivariant, since the underlying integral is invariant under
    rotations (the Haar measure). For the local variant that confines attention
    to a geodesic neighborhood, see
    :class:`~torch_harmonics.NeighborhoodAttentionS2`.

    Either side may be any :class:`~torch_harmonics.grid.GridS2`, including ragged
    grids such as HEALPix, and the two sides need not be of the same kind. A field on a regular grid is
    ``(batch, channels, nlat, nlon)``, on a ragged one ``(batch, channels, npoints)``;
    in general its trailing shape is ``grid.shape``. On an equal-area input grid
    (:attr:`~torch_harmonics.grid.PointSetS2.is_equal_area`, e.g. HEALPix) the weights
    cancel in the softmax and no mask is applied.

    Parameters
    ----------
    grid_in : GridS2
        Descriptor of the input grid; it carries the resolution as well as the
        quadrature rule.
    grid_out : GridS2
        Descriptor of the output grid.
    in_channels : int
        number of channels of the input signal (corresponds to embed_dim in MHA in PyTorch)
    num_heads : int
        number of attention heads
    scale : float or torch.Tensor, optional
        Scaling applied to the attention logits: a positive number, or a 0-dimensional
        tensor, which is trained if it is an ``nn.Parameter``. If None (default), the usual
        :math:`1/\sqrt{d}` scaling is used, with :math:`d` the head dimension.
    use_qknorm : bool, optional
        if specified, applies a learnable per-head RMS normalization to the
        queries and keys before scaling, by default ``False``
    bias : bool, optional
        if specified, adds bias to input / output projection layers. The key
        projection gets one only with ``use_qknorm``, since without it a key bias
        shifts all scores of a query equally and cannot change the output
    k_channels : int, optional
        number of channels of the queries and keys, i.e. of the inner product in the attention
        matrix (corresponds to kdim in MHA in PyTorch). Defaults to ``in_channels``.
    out_channels : int, optional
        number of channels of the values and of the output (corresponds to vdim in MHA in
        PyTorch). Defaults to ``in_channels``.
    drop_rate : float, optional
        Dropout probability applied to the attention weights during training,
        by default ``0.0``

    References
    ----------
    :cite:`Bonev2025`
    """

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
    ):
        super().__init__()

        # Any ring grid, ragged ones included: global attention reads only the points
        # and their weights. It does not go down to a bare PointSetS2 because the mask
        # below is GridS2.point_weights, computed in float32 as it always has been; the
        # point set's float64 quad_weights would round differently. (Shifting the log
        # weights to a maximum of 0 already moved float32 outputs by rounding, see
        # _log_point_weights; there is no need to move them further.)
        #
        # There is no longitude constraint either, unlike the neighbourhood layer:
        # every output point attends to every input point, so there is no p-shift that
        # would need to be exact.
        # on a pair of product grids every shell attends within itself, with the radius
        # folded into the batch, see _fold_radius_qkv
        grid_in, grid_out, self.radial = split_radial_pair(grid_in, grid_out)
        self.grid_in = require_grid(grid_in, "grid_in")
        self.grid_out = require_grid(grid_out, "grid_out")

        self.npoints_in = self.grid_in.npoints
        self.npoints_out = self.grid_out.npoints

        # nlat/nlon exist only on a regular grid; keep them where they are defined, as
        # the neighbourhood layer does, so that a ragged side has none to misuse
        if isinstance(self.grid_in, RegularGridS2):
            self.nlat_in, self.nlon_in = self.grid_in.shape
        if isinstance(self.grid_out, RegularGridS2):
            self.nlat_out, self.nlon_out = self.grid_out.shape

        self.in_channels = in_channels
        self.num_heads = num_heads
        self.k_channels = in_channels if k_channels is None else k_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.drop_rate = drop_rate
        self.scale = _resolve_scale(scale, self.k_channels // self.num_heads)

        # integration weights
        # global attention has no neighbourhood to index by ring, so only the expanded
        # per-point form is ever needed here
        #
        # On an equal-area input grid there is no mask at all. The weights enter only
        # through the softmax, as the additive log w below, and a constant added to every
        # logit of a row cancels in it -- so dropping the mask is exact, not an
        # approximation. It is also what lets SDPA take its fused FlashAttention kernel,
        # which accepts no mask; with one it falls back to a slower path. None rather
        # than an absent attribute, so forward passes it straight through.
        if self.grid_in.is_equal_area:
            log_point_weights = None
        else:
            # compute log because they are applied as an addition prior to the softmax ('attn_mask'), which includes an exponential.
            # see https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
            # for info on how 'attn_mask' is applied to the attention weights
            log_point_weights = _log_point_weights(self.grid_in)
        self.register_shared_buffer("log_point_weights", log_point_weights)

        # learnable parameters — Xavier uniform init matching PyTorch MHA convention:
        # bound = sqrt(6 / (fan_in + fan_out)) for each projection
        if self.k_channels % self.num_heads != 0:
            raise ValueError(f"Please make sure that number of heads {self.num_heads} divides k_channels {self.k_channels} evenly.")
        if self.out_channels % self.num_heads != 0:
            raise ValueError(f"Please make sure that number of heads {self.num_heads} divides out_channels {self.out_channels} evenly.")
        scale_qk = math.sqrt(6.0 / (self.in_channels + self.k_channels))
        scale_v = math.sqrt(6.0 / (self.in_channels + self.out_channels))
        scale_proj = math.sqrt(3.0 / self.out_channels)
        self.q_weights = nn.Parameter(scale_qk * (2 * torch.rand(self.k_channels, self.in_channels, 1, 1) - 1))
        self.k_weights = nn.Parameter(scale_qk * (2 * torch.rand(self.k_channels, self.in_channels, 1, 1) - 1))
        self.v_weights = nn.Parameter(scale_v * (2 * torch.rand(self.out_channels, self.in_channels, 1, 1) - 1))
        self.proj_weights = nn.Parameter(scale_proj * (2 * torch.rand(self.out_channels, self.out_channels, 1, 1) - 1))

        if bias:
            self.q_bias = nn.Parameter(torch.zeros(self.k_channels))
            # Without qk-norm a key bias adds q_i . b to every score of query i, a shift the
            # softmax removes, so it would be a parameter with an identically zero gradient.
            # Under qk-norm it sits inside the normalization and does change the scores.
            self.k_bias = nn.Parameter(torch.zeros(self.k_channels)) if use_qknorm else None
            self.v_bias = nn.Parameter(torch.zeros(self.out_channels))
            self.proj_bias = nn.Parameter(torch.zeros(self.out_channels))
        else:
            self.q_bias = None
            self.k_bias = None
            self.v_bias = None
            self.proj_bias = None

        if use_qknorm:
            self.q_norm_weights = nn.Parameter(torch.zeros(self.k_channels // self.num_heads))
            self.k_norm_weights = nn.Parameter(torch.zeros(self.k_channels // self.num_heads))
        else:
            self.q_norm_weights = None
            self.k_norm_weights = None

        self.register_load_state_dict_pre_hook(_drop_inert_key_bias)

        # what the fields are checked and laid out against: the grids here, this rank's
        # shards of them in the distributed layer
        self._field_in, self._field_out = self.grid_in, self.grid_out

    def extra_repr(self):
        radial = "" if self.radial is None else f",\nradial={self.radial!r}"
        return f"grid_in={self.grid_in!r},\ngrid_out={self.grid_out!r}{radial},\nin_channels={self.in_channels}, out_channels={self.out_channels}, k_channels={self.k_channels}"

    def _check_inputs(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor):
        """
        Shape and dtype contract of the three inputs: ``(batch, in_channels, *grid.shape)``,
        query on the output grid and key/value on the input grid, each checked against
        its own grid since a mixed pair gives the two sides different ranks.
        """
        check_field(query, self._field_out, leading=(None, self.in_channels), name="query", radial=self.radial)
        check_field(key, self._field_in, leading=(None, self.in_channels), name="key", radial=self.radial)
        check_field(value, self._field_in, leading=(None, self.in_channels), name="value", radial=self.radial)
        _check_batches_match(query, key, value)
        _check_dtypes_match((query, key, value))

    def _exchange_kv(self, key: torch.Tensor, value: torch.Tensor):
        """
        Bring together the keys and values of every input point, ``(batch, heads, npoints, C)``.

        The identity here, where they are all local. The distributed layer gathers them from
        the other spatial ranks, in an order that ``log_point_weights`` follows.
        """
        return key, value

    def _scaled_query(self, query: torch.Tensor):
        """
        The query and the float scale to hand SDPA: a tensor scale (trainable) is multiplied
        into the query, since SDPA takes only a float, and the float is then 1.
        """
        if isinstance(self.scale, torch.Tensor):
            return query * self.scale, 1.0
        return query, self.scale

    def _attend(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """
        Attention of the (projected, normalized) queries to the keys and values,
        ``(batch, heads, npoints, C)`` each, the keys and values of this rank's points only
        in the distributed layer, which overrides this to bring in the others.
        """
        # the keys and values of every point the queries attend to; all of them already here
        key, value = self._exchange_kv(key, value)

        dropout_p = self.drop_rate if self.training else 0.0
        query, scale = self._scaled_query(query)
        # with a mask, steer SDPA to cuDNN rather than the memory-efficient kernel (see
        # _MASKED_SDPA_PRIORITY); without one, as on an equal-area grid, its default
        # dispatch already takes FlashAttention, which beats cuDNN there
        dispatch = contextlib.nullcontext() if self.log_point_weights is None else _masked_sdpa_dispatch(query)
        with dispatch:
            return F.scaled_dot_product_attention(query, key, value, attn_mask=self.log_point_weights, dropout_p=dropout_p, scale=scale)

    @staticmethod
    def _to_points_last(tensor: torch.Tensor, grid: GridS2) -> torch.Tensor:
        """``(batch, channels, *grid.shape)`` to ``(batch, npoints, channels)``, contiguous."""
        # the type, not is_regular: only a RegularGridS2 lays a field out as (nlat, nlon), and
        # a shard of one its block of it; a GridS2 whose rings happen to be equal is still
        # stored flat
        if isinstance(grid, (RegularGridS2, RegularGridShardS2)):
            # the tiled NHWC kernel, then merging (nlat, nlon), which is a free view
            return to_nhwc(tensor).flatten(1, 2)
        # a ragged field has a single spatial axis, for which a transpose is the whole of it
        return tensor.transpose(1, 2).contiguous()

    @staticmethod
    def _to_channels_first(tensor: torch.Tensor, grid: GridS2) -> torch.Tensor:
        """Inverse of :meth:`_to_points_last`."""
        if isinstance(grid, (RegularGridS2, RegularGridShardS2)):
            return to_nchw(tensor.unflatten(1, grid.shape))
        return tensor.transpose(1, 2).contiguous()

    def forward(self, query: torch.Tensor, key: Optional[torch.Tensor] = None, value: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply global attention on the sphere.

        Parameters
        ----------
        query : torch.Tensor
            Query signal sampled on the output grid: ``(batch, in_channels, nlat_out, nlon_out)``
            on a :class:`~torch_harmonics.grid.RegularGridS2`, ``(batch, in_channels, npoints_out)``
            on any other :class:`~torch_harmonics.grid.GridS2` such as HEALPix -- in general
            ``(batch, in_channels, *grid_out.shape)``.
        key : torch.Tensor, optional
            Key signal sampled on the input grid: ``(batch, in_channels, nlat_in, nlon_in)``
            on a :class:`~torch_harmonics.grid.RegularGridS2`, ``(batch, in_channels, npoints_in)``
            on any other :class:`~torch_harmonics.grid.GridS2` -- in general
            ``(batch, in_channels, *grid_in.shape)``.
            Defaults to ``query`` (self-attention).
        value : torch.Tensor, optional
            Value signal sampled on the input grid: ``(batch, in_channels, nlat_in, nlon_in)``
            on a :class:`~torch_harmonics.grid.RegularGridS2`, ``(batch, in_channels, npoints_in)``
            on any other :class:`~torch_harmonics.grid.GridS2` -- in general
            ``(batch, in_channels, *grid_in.shape)``.
            Defaults to ``query`` (self-attention).

        Returns
        -------
        torch.Tensor
            Attention output on the output grid: ``(batch, out_channels, nlat_out, nlon_out)`` on a
            :class:`~torch_harmonics.grid.RegularGridS2`, ``(batch, out_channels, npoints_out)`` on any
            other :class:`~torch_harmonics.grid.GridS2` -- in general
            ``(batch, out_channels, *grid_out.shape)``.
        """

        # self attention simplification
        if key is None:
            key = query

        if value is None:
            value = query

        self._check_inputs(query, key, value)

        if self.radial is not None:
            query, key, value = _fold_radius_qkv(query, key, value)

        # Channels-last, as in NeighborhoodAttentionS2: converted once on the way in and
        # once on the way out, and in between every projection is a plain GEMM over a
        # contiguous channel axis. Self-attention binds all three names to one tensor,
        # which needs one conversion rather than three; aliasing is sampled before any
        # rebinding, or converting the first would make every later identity test false.
        key_is_query = key is query
        value_is_query = value is query
        value_is_key = value is key

        query = self._to_points_last(query, self._field_out)
        key = query if key_is_query else self._to_points_last(key, self._field_in)
        if value_is_query:
            value = query
        elif value_is_key:
            value = key
        else:
            value = self._to_points_last(value, self._field_in)

        # QKV projections. The stored weights keep their (C_out, C_in, 1, 1) convolution
        # shape so checkpoints stay loadable; the view to (C_out, C_in) is free.
        query = F.linear(query, self.q_weights.reshape(self.q_weights.shape[0], -1), self.q_bias)
        key = F.linear(key, self.k_weights.reshape(self.k_weights.shape[0], -1), self.k_bias)
        value = F.linear(value, self.v_weights.reshape(self.v_weights.shape[0], -1), self.v_bias)

        # (batch, npoints, heads * C) -> (batch, heads, npoints, C), which is what SDPA
        # takes. A view: the channel axis stays innermost and contiguous, which is all
        # the fused SDPA kernels ask of the other strides.
        query = query.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        key = key.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
        value = value.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

        if self.q_norm_weights is not None:
            query = F.rms_norm(query, normalized_shape=self.q_norm_weights.shape, weight=1 + self.q_norm_weights)
        if self.k_norm_weights is not None:
            key = F.rms_norm(key, normalized_shape=self.k_norm_weights.shape, weight=1 + self.k_norm_weights)

        out = self._attend(query, key, value)

        # (batch, heads, npoints, C) -> (batch, npoints, heads * C), heads outermost in the
        # channel axis as they were split
        out = out.transpose(1, 2).flatten(2)

        # output projection stays channels-last for the same reason as the input ones;
        # only then back to channels-first
        out = F.linear(out, self.proj_weights.reshape(self.proj_weights.shape[0], -1), self.proj_bias)

        out = self._to_channels_first(out, self._field_out)

        if self.radial is not None:
            out = unfold_radius(out, self.radial.nr)

        return out
