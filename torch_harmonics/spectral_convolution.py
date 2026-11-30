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

import math
from typing import Optional

import torch
import torch.nn as nn

from torch_harmonics import InverseRealSHT, RealSHT
from torch_harmonics._field_contract import check_field
from torch_harmonics.grid import GridS2, _rejects_legacy_signature
from torch_harmonics.integration import QuadratureS2
from torch_harmonics.radial import split_radial_pair
from torch_harmonics.sht import _require_sht_grid
from torch_harmonics.truncation import _truncate_spectral_conv
from torch_harmonics.utils import compile_if_supported


class SpectralConvS2(nn.Module):
    r"""
    Spectral convolution layer on :math:`S^2` implemented via real SHT
    (Driscoll--Healy formulation, see https://api.semanticscholar.org/CorpusID:122817218).

    Given a multi-channel input signal :math:`u^{c_i}(\theta, \lambda)` on the
    sphere, the layer computes the output channels :math:`v^{c_o}(\theta, \lambda)`
    in three steps:

    1. **Forward SHT** (cf. :class:`~torch_harmonics.RealSHT`) -- transform
       each input channel to spectral space:

    .. math::

        \hat{u}_l^{m,\,c_i} = \text{SHT}\!\left[\, u^{c_i}(\theta, \lambda) \,\right]

    2. **Spectral contraction** -- mix channels with learnable weights
       :math:`K_l^{c_o,\,c_i}` that are diagonal in :math:`(l, m)` (i.e.\ the
       same weight is applied to every order :math:`m` at a given degree
       :math:`l`):

    .. math::

        \hat{v}_l^{m,\,c_o}
            = \sum_{c_i} K_l^{c_o,\,c_i}\; \hat{u}_l^{m,\,c_i}

    3. **Inverse SHT** (cf. :class:`~torch_harmonics.InverseRealSHT`) --
       transform back to the spatial domain:

    .. math::

        v^{c_o}(\theta, \lambda)
            = \text{ISHT}\!\left[\, \hat{v}_l^{m,\,c_o} \,\right]

    Because the spectral weights depend only on degree :math:`l` and not on order
    :math:`m`, this corresponds to an **isotropic** (azimuthally symmetric)
    convolution kernel on the sphere.  When ``num_groups > 1``, the channel
    contraction is performed independently within each group (grouped
    convolution).

    **Spectral bias.**
    When ``bias=True``, a learnable spectral bias :math:`b_l^{m,\,c_i}` is
    added to the SHT coefficients before the channel contraction.  The bias is
    modulated by the spatial integral (zeroth moment) of each input channel:

    .. math::

        I^{c_i} = \int_0^{2\pi}\!\int_0^{\pi}
            u^{c_i}(\theta,\lambda)\,\sin\theta\;d\theta\;d\lambda

    .. math::

        \hat{u}_l^{m,\,c_i} \;\leftarrow\;
            \hat{u}_l^{m,\,c_i} + I^{c_i}\, b_l^{m,\,c_i}

    This allows the layer to learn a spectral response that depends on the
    global mean of each input channel, effectively coupling the zero-frequency
    content into all spectral modes.

    Parameters
    ----------
    grid_in : RegularGridS2 or HealpixGrid
        Descriptor of the input grid. It carries the resolution as well as the
        quadrature rule, so no separate shape argument is needed. On a
        :class:`~torch_harmonics.healpix.HealpixGrid` the field is flat,
        ``(batch, in_channels, npix)``.
    grid_out : RegularGridS2 or HealpixGrid
        Descriptor of the output grid. Either side may be a regular grid or a HEALPix grid.
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    num_groups : int, optional
        Number of channel groups for grouped spectral weights, by default 1.
    bias : bool, optional
        If ``True``, adds a learnable spectral bias computed from the spatial
        integral, by default ``False``.
    lmax : int, optional
        Maximum spherical harmonic degree (non-inclusive) of the spectral support.
    mmax : int, optional
        Maximum azimuthal order (non-inclusive) of the spectral support.
    lmmax : int, optional
        Maximum degree-minus-order bandwidth (non-inclusive): only modes with
        ``l - m < lmmax`` are retained. ``None`` leaves it unrestricted.

    Examples
    --------
    >>> import torch
    >>> import torch_harmonics as th
    >>> grid = th.as_grid("equiangular", nlat=128, nlon=256)
    >>> conv = th.SpectralConvS2(grid, grid, in_channels=16, out_channels=32)
    >>> x = torch.randn(4, 16, 128, 256)
    >>> y = conv(x)
    >>> y.shape
    torch.Size([4, 32, 128, 256])

    Either side may be a HEALPix grid, whose fields are flat; here HEALPix is decoded
    onto a latitude-longitude grid:

    >>> healpix = th.HealpixGrid(nside=16)
    >>> conv = th.SpectralConvS2(healpix, grid, in_channels=16, out_channels=32)
    >>> conv(torch.randn(4, 16, healpix.npoints)).shape
    torch.Size([4, 32, 128, 256])

    Raises
    ------
    TypeError
        If a grid is neither a regular grid nor a HEALPix grid.
    AssertionError
        If ``in_channels`` or ``out_channels`` is not divisible by
        ``num_groups``.

    Notes
    -----
    With neither ``lmax`` nor ``mmax`` given, the spectral support is triangular,
    :math:`l_{\max} = m_{\max}`, the smallest default degree and order bound of the
    input and output grids. Otherwise ``lmax``, ``mmax`` and ``lmmax`` resolve as in
    :func:`~torch_harmonics.truncate_sht`, which also covers rectangular
    (``mmax < lmax``) and rhomboidal (``lmmax``) supports. A mode :math:`(l, m)` is
    retained when :math:`m < m_{\max}`, :math:`m \le l < l_{\max}` and
    :math:`l - m < lm_{\max}`; every other mode is zero in the output. The weight
    holds one entry per degree, ``lmax`` in all, and ``spectral_bias`` entries outside
    the support have no effect. HEALPix has no exact quadrature, so on a HEALPix
    input the analysis is approximate (about 1e-2 relative error at the default
    band, see :class:`~torch_harmonics.RealSHT`).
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
    ):
        super().__init__()

        if in_channels % num_groups != 0:
            raise ValueError(f"in_channels ({in_channels}) must be divisible by num_groups ({num_groups})")
        if out_channels % num_groups != 0:
            raise ValueError(f"out_channels ({out_channels}) must be divisible by num_groups ({num_groups})")

        # copy inputs
        # on a pair of product grids every shell is convolved alike, see forward
        grid_in, grid_out, self.radial = split_radial_pair(grid_in, grid_out)
        self.grid_in = _require_sht_grid(grid_in)
        self.grid_out = _require_sht_grid(grid_out)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_groups = num_groups

        # resolve the spectral support shared by the forward and inverse SHT
        trunc = _truncate_spectral_conv(self.grid_in, self.grid_out, lmax, mmax, lmmax)
        self.lmax, self.mmax, self.lmmax = trunc.lmax, trunc.mmax, trunc.lmmax

        # set up sht layers
        self.sht = RealSHT(self.grid_in, lmax=self.lmax, mmax=self.mmax, lmmax=self.lmmax)
        self.isht = InverseRealSHT(self.grid_out, lmax=self.lmax, mmax=self.mmax, lmmax=self.lmmax)

        # weight shape
        weight_shape = [num_groups, in_channels // num_groups, out_channels // num_groups, self.lmax]

        # Compute scaling factor for correct initialization
        scale = math.sqrt(1.0 / (in_channels // num_groups)) * torch.ones(self.lmax, dtype=torch.complex64)
        # seemingly the first weight is not really complex, so we need to account for that
        scale[0] *= math.sqrt(2.0)
        self.weight = nn.Parameter(scale * torch.randn(*weight_shape, dtype=torch.complex64))

        if bias:
            self.spectral_bias = nn.Parameter(torch.zeros(1, self.in_channels, self.lmax, self.mmax, dtype=torch.complex64))
            self.quadrature = QuadratureS2(self.grid_in, normalize=False)

    def extra_repr(self):
        radial = "" if self.radial is None else f",\nradial={self.radial!r}"
        return f"grid_in={self.grid_in!r},\ngrid_out={self.grid_out!r}{radial},\nin_channels={self.in_channels}, out_channels={self.out_channels}, lmax={self.lmax}, mmax={self.mmax}, lmmax={self.lmmax}, num_groups={self.num_groups}"

    @compile_if_supported
    def _contract_lwise(self, ac: torch.Tensor, bc: torch.Tensor) -> torch.Tensor:
        # any axes between the channels and (l, m), i.e. the radial one, ride along
        resc = torch.einsum("bgi...xy,giox->bgo...xy", ac, bc)
        return resc

    def forward(self, x):
        """
        Apply the spectral convolution.

        The layer computes in at least float32 precision and returns the input dtype.

        Parameters
        ----------
        x : torch.Tensor
            Input signal of shape ``(batch, in_channels, *grid_in.shape)``, i.e.
            ``(batch, in_channels, nlat_in, nlon_in)`` on a regular grid and
            ``(batch, in_channels, npix_in)`` on a HEALPix grid, or with the radial axis in
            front of the angular ones on a product grid.

        Returns
        -------
        torch.Tensor
            Convolved signal of shape ``(batch, out_channels, *grid_out.shape)``, with the
            radial axis in front of the angular ones on a product grid.
        """
        check_field(x, self.grid_in, leading=(None, self.in_channels), radial=self.radial)

        dtype = x.dtype

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = x.to(torch.promote_types(dtype, torch.float32))

            # compute integral in case if bias is used
            if hasattr(self, "spectral_bias"):
                integral = self.quadrature(x)

            # perform SHT. The result is contiguous by construction, so no .contiguous() here:
            # a copy over a complex buffer cannot be codegen'd by inductor, as triton has no
            # complex type and the kernel signature then fails with KeyError: 'complex64'.
            x = self.sht(x)

        # store the shapes. On a product grid the radial axis sits between the channels and
        # (l, m); the SHTs, the bias and the contraction all carry it as a spectator, so a
        # product field needs no fold into the batch here
        B, C = x.shape[:2]
        rest = x.shape[2:]

        # deal with bias. `integral` is computed from the real-valued input above, so it is a
        # real tensor and broadcasts over the re/im axis: applying the bias on the real view is
        # exact and keeps this pointwise op off the complex dtype (see above).
        if hasattr(self, "spectral_bias"):
            bias = torch.view_as_real(self.spectral_bias)
            if self.radial is not None:
                bias = bias.unsqueeze(2)
            bias = integral.reshape(*integral.shape, 1, 1, 1) * bias
            x = torch.view_as_complex(torch.view_as_real(x) + bias)

        # perform contraction
        x = x.reshape(B, self.num_groups, C // self.num_groups, *rest)
        xp = self._contract_lwise(x, self.weight.to(x.dtype))
        # merge the group axes on the real view: the einsum output can be non-contiguous, in
        # which case this reshape copies, and that copy must not be over a complex buffer
        x = torch.view_as_complex(torch.view_as_real(xp).reshape(B, self.out_channels, *rest, 2).contiguous())

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = self.isht(x)

        # convert datatype
        x = x.to(dtype=dtype)

        return x
