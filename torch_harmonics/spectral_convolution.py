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

"""Spectral convolution on the sphere.

Provides :class:`SpectralConvS2`, channel mixing of the spherical harmonic coefficients
between a forward and an inverse SHT.
"""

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


def _reject_complex_spectral_weights(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
    """Reject complex weights before PyTorch can cast or assign them to a real operator."""
    weight = state_dict.get(prefix + "weight")
    if isinstance(weight, torch.Tensor) and weight.is_complex():
        raise RuntimeError(f"Cannot load {prefix}weight with complex spectral weights into a driscoll-healy operator. Load it using the matching operator_type.")


def _init_spectral_weight(weight_shape, mmax, operator_type, *, owns_degree_zero=True, owns_order_zero=True):
    scale = math.sqrt(1.0 / weight_shape[1])
    if operator_type == "driscoll-healy":
        return scale * torch.randn(*weight_shape, dtype=torch.float32)
    elif operator_type == "complex-degree":
        # Match the legacy initialization, including the gain of the constant mode.
        scale = scale * torch.ones(weight_shape[-1], dtype=torch.complex64)
        if owns_degree_zero:
            scale[0] *= math.sqrt(2.0)
        return scale * torch.randn(*weight_shape, dtype=torch.complex64)
    elif operator_type == "diagonal":
        weight = scale * torch.randn(*weight_shape, mmax, dtype=torch.complex64)
        if owns_order_zero:
            weight[..., 0].real.mul_(math.sqrt(2.0))
            weight[..., 0].imag.zero_()
        return weight
    else:
        raise ValueError(f"Expected operator_type to be one of 'driscoll-healy', 'complex-degree', or 'diagonal', got {operator_type!r}.")


@compile_if_supported
def _contract_spectral(x, weight, operator_type, *, owns_order_zero=True):
    # These views keep casts and reshapes on real buffers for Inductor.
    # A radial axis, when present, is carried by the ellipsis.
    if operator_type == "driscoll-healy":
        return torch.einsum("bgi...lmr,giol->bgo...lmr", x, weight.to(x.dtype))

    weight = torch.view_as_real(weight).to(x.dtype)
    if operator_type == "diagonal" and owns_order_zero:
        # Zonal coefficients represent a real degree of freedom.
        nonzonal = torch.arange(weight.shape[-2], device=weight.device) != 0
        weight = torch.stack((weight[..., 0], weight[..., 1] * nonzonal), dim=-1)
    weight = torch.view_as_complex(weight)
    x = torch.view_as_complex(x)
    if operator_type == "diagonal":
        x = torch.einsum("bgi...lm,giolm->bgo...lm", x, weight)
    else:
        x = torch.einsum("bgi...lm,giol->bgo...lm", x, weight)
    return torch.view_as_real(x)


class SpectralConvS2(nn.Module):
    r"""
    Spectral convolution layer on :math:`S^2` implemented via real SHT.

    Given a multi-channel input signal :math:`u^{c_i}(\theta, \lambda)` on the
    sphere, the layer computes the output channels :math:`v^{c_o}(\theta, \lambda)`
    in three steps:

    1. **Forward SHT** (cf. :class:`~torch_harmonics.RealSHT`) -- transform
       each input channel to spectral space:

    .. math::

        \hat{u}_l^{m,\,c_i} = \text{SHT}\!\left[\, u^{c_i}(\theta, \lambda) \,\right]

    2. **Spectral contraction** -- mix channels independently at each mode
       :math:`(l, m)` with learnable weights:

    .. math::

        \hat{v}_l^{m,\,c_o}
            = \sum_{c_i} K_{l}^{c_o,\,c_i}\; \hat{u}_l^{m,\,c_i}

    For ``"complex-degree"`` and ``"driscoll-healy"`` the weights :math:`K_l` depend on the
    degree only and are shared by all orders of a degree; ``"diagonal"`` replaces them by
    per-mode weights :math:`K_{lm}`.

    3. **Inverse SHT** (cf. :class:`~torch_harmonics.InverseRealSHT`) --
       transform back to the spatial domain:

    .. math::

        v^{c_o}(\theta, \lambda)
            = \text{ISHT}\!\left[\, \hat{v}_l^{m,\,c_o} \,\right]

    Only ``"driscoll-healy"`` guarantees full :math:`SO(3)` equivariance for
    arbitrary learned weights when the truncation retains complete degrees and
    spectral bias is disabled. With bias disabled, the complex modes commute
    with rotations about the polar axis in harmonic space and generally break
    equivariance under rotations that tilt the axis. When ``num_groups > 1``,
    the channel contraction is performed independently within each group.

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
    content into all spectral modes. A learned bias with nonzero degrees can
    break rotation equivariance.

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
    operator_type : str, optional
        ``"complex-degree"`` (default) uses a complex channel-mixing matrix per
        degree and accepts existing complex checkpoints. ``"driscoll-healy"`` uses
        a real matrix per degree. ``"diagonal"`` uses a complex matrix per mode,
        with only its real part contributing at order zero. The ``weight`` parameter
        has shape ``(num_groups, in_channels // num_groups, out_channels // num_groups,
        lmax)``, complex for ``"complex-degree"`` and real for ``"driscoll-healy"``, and
        ``(..., lmax, mmax)`` complex for ``"diagonal"``.

    Examples
    --------
    >>> import torch
    >>> import torch_harmonics as th
    >>> grid = th.as_grid("equiangular", nlat=128, nlon=256)
    >>> conv = th.SpectralConvS2(grid, grid, in_channels=16, out_channels=32, operator_type="driscoll-healy")
    >>> x = torch.randn(4, 16, 128, 256)
    >>> y = conv(x)
    >>> y.shape
    torch.Size([4, 32, 128, 256])

    Either side may be a HEALPix grid, whose fields are flat; here HEALPix is decoded
    onto a latitude-longitude grid:

    >>> healpix = th.HealpixGrid(nside=16)
    >>> conv = th.SpectralConvS2(healpix, grid, in_channels=16, out_channels=32, operator_type="driscoll-healy")
    >>> conv(torch.randn(4, 16, healpix.npoints)).shape
    torch.Size([4, 32, 128, 256])

    Raises
    ------
    TypeError
        If a grid is neither a regular grid nor a HEALPix grid.
    ValueError
        If ``in_channels`` or ``out_channels`` is not divisible by
        ``num_groups``, or ``operator_type`` is unknown.

    Notes
    -----
    With neither ``lmax`` nor ``mmax`` given, the spectral support is triangular,
    :math:`l_{\max} = m_{\max}`, the smallest default degree and order bound of the
    input and output grids. Otherwise ``lmax``, ``mmax`` and ``lmmax`` resolve as in
    :func:`~torch_harmonics.truncate_sht`, which also covers rectangular
    (``mmax < lmax``) and rhomboidal (``lmmax``) supports. A mode :math:`(l, m)` is
    retained when :math:`m < m_{\max}`, :math:`m \le l < l_{\max}` and
    :math:`l - m < lm_{\max}`; every other mode is zero in the output. The diagonal
    weight stores ``(lmax, mmax)`` entries per channel pair. Weight and
    ``spectral_bias`` entries outside the support have no effect. HEALPix has no
    exact quadrature, so on a HEALPix input the analysis is approximate (about
    1e-2 relative error at the default band, see :class:`~torch_harmonics.RealSHT`).

    General rotations mix orders within each degree. The default triangular
    support retains complete degrees. Explicit ``mmax`` or ``lmmax`` values can
    retain only some orders of a degree and break full rotation equivariance.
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
        self.operator_type = operator_type

        # resolve the spectral support shared by the forward and inverse SHT
        trunc = _truncate_spectral_conv(self.grid_in, self.grid_out, lmax, mmax, lmmax)
        self.lmax, self.mmax, self.lmmax = trunc.lmax, trunc.mmax, trunc.lmmax

        # set up sht layers
        self.sht = RealSHT(self.grid_in, lmax=self.lmax, mmax=self.mmax, lmmax=self.lmmax)
        self.isht = InverseRealSHT(self.grid_out, lmax=self.lmax, mmax=self.mmax, lmmax=self.lmmax)

        # weight shape
        weight_shape = [num_groups, in_channels // num_groups, out_channels // num_groups, self.lmax]

        self.weight = nn.Parameter(_init_spectral_weight(weight_shape, self.mmax, self.operator_type))
        if self.operator_type == "driscoll-healy":
            self.register_load_state_dict_pre_hook(_reject_complex_spectral_weights)

        if bias:
            self.spectral_bias = nn.Parameter(torch.zeros(1, self.in_channels, self.lmax, self.mmax, dtype=torch.complex64))
            self.quadrature = QuadratureS2(self.grid_in, normalize=False)

    def extra_repr(self):
        radial = "" if self.radial is None else f",\nradial={self.radial!r}"
        return f"grid_in={self.grid_in!r},\ngrid_out={self.grid_out!r}{radial},\nin_channels={self.in_channels}, out_channels={self.out_channels}, lmax={self.lmax}, mmax={self.mmax}, lmmax={self.lmmax}, num_groups={self.num_groups}, bias={hasattr(self, 'spectral_bias')}, operator_type={self.operator_type!r}"

    def forward(self, x):
        """
        Apply the spectral convolution.

        The SHT and inverse SHT compute in at least float32 precision. Spectral
        bias and channel mixing follow the ambient autocast settings. With real
        weights, autocast can run the contraction in float16 or bfloat16.
        The layer returns the input dtype.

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
        x = x.to(torch.promote_types(dtype, torch.float32))

        # compute integral in case if bias is used
        if hasattr(self, "spectral_bias"):
            integral = self.quadrature(x)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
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
        x = _contract_spectral(x, self.weight, self.operator_type)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = x.to(torch.promote_types(x.dtype, torch.float32))
            x = torch.view_as_complex(x.reshape(B, self.out_channels, *rest).contiguous())
            x = self.isht(x)

        # convert datatype
        x = x.to(dtype=dtype)

        return x
