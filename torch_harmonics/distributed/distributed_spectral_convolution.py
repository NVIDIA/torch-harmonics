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

from typing import Optional

import torch
import torch.nn as nn

from torch_harmonics._field_contract import check_field
from torch_harmonics.grid import GridS2, _rejects_legacy_signature
from torch_harmonics.radial import split_radial_pair
from torch_harmonics.sht import _require_sht_grid
from torch_harmonics.spectral_convolution import _contract_spectral, _init_spectral_weight, _reject_complex_spectral_weights
from torch_harmonics.truncation import _truncate_spectral_conv

from .distributed_quadrature import DistributedQuadratureS2
from .distributed_sht import DistributedInverseRealSHT, DistributedRealSHT
from .primitives import copy_to_spatial_region
from .utils import azimuth_group_rank, azimuth_group_size, polar_group_rank, polar_group_size, spatial_group_size


class DistributedSpectralConvS2(nn.Module):
    r"""
    Distributed spectral convolution layer on :math:`S^2` implemented with
    distributed real SHT.
    Computation is split across polar and azimuth communicator groups.
    Both SHTs compute in at least float32 precision. Spectral bias and channel
    mixing follow the ambient autocast settings. With real weights, autocast
    can run the contraction in float16 or bfloat16. The layer returns the input dtype.

    **Distribution scheme.**
    The forward and inverse SHTs are performed by
    :class:`DistributedRealSHT` and :class:`DistributedInverseRealSHT`
    respectively — see their docstrings for the all-to-all transpose
    sequence.  After the forward SHT, the spectral coefficients are split so
    that degrees ``l`` are distributed across polar ranks and orders ``m``
    across azimuth ranks. The weight is sharded along ``l`` across polar
    ranks. In diagonal mode it is also sharded along ``m`` across azimuth
    ranks. Azimuth rank zero owns the real order-zero component of each
    polar shard. The spectral contraction is local to each rank.

    **HEALPix.** Either grid may be a :class:`~torch_harmonics.healpix.HealpixGrid`, whose
    local field is this rank's band of rings of the flat ``(..., npix)`` axis (see
    :class:`~torch_harmonics.healpix.HealpixGridShardS2`). A HEALPix grid decomposes along
    latitude only, so the layer then requires an azimuth group of one rank and raises
    ``NotImplementedError`` otherwise. With one azimuth rank every grid shares the same
    spectral layout, ``l`` split across the polar ranks and all ``m`` local, so HEALPix and
    regular grids mix freely on the two sides.

    .. note::
        When saving a checkpoint to a single file, the weight tensor must be
        gathered along ``l`` across polar ranks and, in diagonal mode, along
        ``m`` across azimuth ranks. When loading a serial checkpoint, split the
        same dimensions according to
        :func:`~torch_harmonics.distributed.compute_split_shapes`.

    .. note::
        For ``"complex-degree"`` and ``"driscoll-healy"``, each azimuth rank
        computes a partial weight gradient over its local orders, which has to be
        summed across the azimuth ranks; in diagonal mode each rank owns distinct
        weights for its local orders. :func:`reduce_parameter_gradients` does
        this, with the gradients of the rest of the model.

    .. seealso::
        :class:`torch_harmonics.SpectralConvS2`
            Serial counterpart with full mathematical description and parameter
            documentation.

    Parameters
    ----------
    grid_in : RegularGridS2 or HealpixGrid
        Descriptor of the *global* input grid. It carries the resolution as well as the
        quadrature rule, so no separate shape argument is needed.
    grid_out : RegularGridS2 or HealpixGrid
        Descriptor of the *global* output grid.
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    num_groups : int, optional
        Number of channel groups for grouped spectral weights, by default 1.
    bias : bool, optional
        If ``True``, adds a learnable spectral bias computed from the spatial
        integral (replicated across process groups as needed), by default
        ``False``.
    lmax : int, optional
        Maximum spherical harmonic degree (non-inclusive) of the spectral support.
    mmax : int, optional
        Maximum azimuthal order (non-inclusive) of the spectral support.
    lmmax : int, optional
        Maximum degree-minus-order bandwidth (non-inclusive): only modes with
        ``l - m < lmmax`` are retained. ``None`` leaves it unrestricted.
    operator_type : str, optional
        ``"complex-degree"`` (default), ``"driscoll-healy"`` or ``"diagonal"``,
        as in :class:`~torch_harmonics.SpectralConvS2`.
    polar_exchange : str, optional
        How the Legendre contraction of both SHTs is completed over the polar group,
        ``"reduce-scatter"`` (the default) or ``"transpose"``, see
        :class:`DistributedRealSHT`. Results agree up to rounding.

    Raises
    ------
    TypeError
        If a grid is neither a regular grid nor a HEALPix grid.
    ValueError
        If ``in_channels`` or ``out_channels`` is not divisible by
        ``num_groups``, or ``operator_type`` or ``polar_exchange`` is unknown.
    NotImplementedError
        If a grid is a HEALPix grid and the azimuth group has more than one rank.

    Returns
    -------
    torch.Tensor
        Local output of shape ``(batch, out_channels, nlat_out_local, nlon_out_local)``, or
        ``(batch, out_channels, npix_out_local)`` on a HEALPix output grid.

    Notes
    -----
    ``lmax``, ``mmax`` and ``lmmax`` resolve exactly as in
    :class:`~torch_harmonics.SpectralConvS2`, so a serial and a distributed layer
    built with the same arguments share their spectral support. Only
    ``"driscoll-healy"`` guarantees full :math:`SO(3)` equivariance for arbitrary
    learned weights with complete degrees and spectral bias disabled. Partial
    degrees and a learned spectral bias with nonzero degrees can break it.
    """

    @_rejects_legacy_signature(
        'in_shape, out_shape, in_channels, out_channels, num_groups=1, grid_in="equiangular", grid_out="equiangular", bias=False',
        grid_in="in_shape",
        grid_out="out_shape",
    )
    def __init__(
        self,
        grid_in: GridS2,
        grid_out: GridS2,
        in_channels: int,
        out_channels: int,
        num_groups: Optional[int] = 1,
        bias: Optional[bool] = False,
        lmax: Optional[int] = None,
        mmax: Optional[int] = None,
        lmmax: Optional[int] = None,
        operator_type: str = "complex-degree",
        polar_exchange: str = "reduce-scatter",
    ):
        super().__init__()

        if in_channels % num_groups != 0:
            raise ValueError(f"in_channels ({in_channels}) must be divisible by num_groups ({num_groups})")
        if out_channels % num_groups != 0:
            raise ValueError(f"out_channels ({out_channels}) must be divisible by num_groups ({num_groups})")

        # copy inputs
        # on a pair of product grids every shell is convolved alike, see SpectralConvS2.forward
        grid_in, grid_out, self.radial = split_radial_pair(grid_in, grid_out)
        self.grid_in = _require_sht_grid(grid_in)
        self.grid_out = _require_sht_grid(grid_out)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_groups = num_groups
        self.operator_type = operator_type

        # get the comms grid:
        self.comm_size_polar = polar_group_size()
        self.comm_rank_polar = polar_group_rank()
        self.comm_size_azimuth = azimuth_group_size()
        self.comm_rank_azimuth = azimuth_group_rank()
        self.comm_size_spatial = spatial_group_size()

        # resolve the spectral support shared by the forward and inverse SHT
        trunc = _truncate_spectral_conv(self.grid_in, self.grid_out, lmax, mmax, lmmax)
        self.lmax, self.mmax, self.lmmax = trunc.lmax, trunc.mmax, trunc.lmmax

        # set up sht layers
        self.sht = DistributedRealSHT(self.grid_in, lmax=self.lmax, mmax=self.mmax, lmmax=self.lmmax, polar_exchange=polar_exchange)
        self.isht = DistributedInverseRealSHT(self.grid_out, lmax=self.lmax, mmax=self.mmax, lmmax=self.lmmax, polar_exchange=polar_exchange)
        self.polar_exchange = polar_exchange

        # extract sht parameters
        self.l_shapes = self.isht.l_shapes
        self.m_shapes = self.isht.m_shapes
        self.lmax_local = self.l_shapes[self.comm_rank_polar]
        self.mmax_local = self.m_shapes[self.comm_rank_azimuth]

        # weight shape
        weight_shape = [num_groups, in_channels // num_groups, out_channels // num_groups, self.lmax_local]

        weight = _init_spectral_weight(weight_shape, self.mmax_local, self.operator_type, owns_degree_zero=self.comm_rank_polar == 0, owns_order_zero=self.comm_rank_azimuth == 0)
        self.weight = nn.Parameter(weight)
        if self.operator_type == "driscoll-healy":
            self.register_load_state_dict_pre_hook(_reject_complex_spectral_weights)

        # the gradient groups of the parameters, see reduce_parameter_gradients: the weights
        # are split along l across the polar ranks, and the azimuth ranks each contribute the
        # part of a weight's gradient from their orders, except in diagonal mode, where the
        # weights, like the spectral bias, are split along m too
        self._gradient_reduction = {"weight": None if self.operator_type == "diagonal" else "azimuth", "spectral_bias": None}

        if bias:
            self.spectral_bias = nn.Parameter(torch.zeros(1, self.in_channels, self.lmax_local, self.mmax_local, dtype=torch.complex64))
            self.quadrature = DistributedQuadratureS2(self.grid_in, normalize=False)

    def extra_repr(self):
        radial = "" if self.radial is None else f",\nradial={self.radial!r}"
        return f"grid_in={self.grid_in!r},\ngrid_out={self.grid_out!r}{radial},\nin_channels={self.in_channels}, out_channels={self.out_channels}, lmax={self.lmax}, mmax={self.mmax}, lmmax={self.lmmax}, num_groups={self.num_groups}, bias={hasattr(self, 'spectral_bias')}, operator_type={self.operator_type!r}, polar_exchange={self.polar_exchange!r}"

    def forward(self, x):
        """
        Apply the spectral convolution to this rank's shard of a field.

        Parameters
        ----------
        x : torch.Tensor
            Local input, ``(batch, in_channels, nlat_in_local, nlon_in_local)`` on a regular
            grid or ``(batch, in_channels, npix_in_local)`` on HEALPix; on a product grid with
            the radial axis after the channel one.

        Returns
        -------
        torch.Tensor
            Local output, ``(batch, out_channels, nlat_out_local, nlon_out_local)`` or
            ``(batch, out_channels, npix_out_local)``, in the dtype of ``x``.
        """
        check_field(x, self.sht.shard, leading=(None, self.in_channels), radial=self.radial)

        dtype = x.dtype

        # compute integral in case if bias is used
        if hasattr(self, "spectral_bias"):
            integral = self.quadrature(x)
            # replicated from here on: its gradient is summed back over the whole block in
            # one all-reduce, rather than one per axis
            if self.comm_size_spatial > 1:
                integral = copy_to_spatial_region(integral)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = x.to(torch.promote_types(dtype, torch.float32))
            x = torch.view_as_real(self.sht(x))

        # The radial axis on a product grid rides along with the spectral axes.
        B, C = x.shape[:2]
        rest = x.shape[2:]

        if hasattr(self, "spectral_bias"):
            bias = torch.view_as_real(self.spectral_bias)
            if self.radial is not None:
                bias = bias.unsqueeze(2)
            x = x + integral.reshape(*integral.shape, 1, 1, 1) * bias

        x = x.reshape(B, self.num_groups, C // self.num_groups, *rest)
        x = _contract_spectral(x, self.weight, self.operator_type, owns_order_zero=self.comm_rank_azimuth == 0)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = x.to(torch.promote_types(x.dtype, torch.float32))
            x = torch.view_as_complex(x.reshape(B, self.out_channels, *rest).contiguous())
            x = self.isht(x)

        # convert datatype
        x = x.to(dtype=dtype)

        return x
