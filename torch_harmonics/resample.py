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
#

"""Resampling of fields between grids on the sphere.

Provides :class:`ResampleS2`, bilinear (or angle-aware) interpolation between any two
ring-structured grids, regular or HEALPix.
"""

import math
from typing import Optional

# import numpy as np
import torch
import torch.nn as nn

from torch_harmonics._field_contract import check_field
from torch_harmonics.grid import GridS2, RegularGridS2, _rejects_legacy_signature, require_grid
from torch_harmonics.radial import split_radial_pair
from torch_harmonics.utils import recast_buffers_for


def _slerp_shortest_arc(start: torch.Tensor, end: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    r"""Interpolate angle-valued samples along the shorter arc of the circle.

    Spherical linear interpolation of two unit vectors
    :math:`\mathbf{u}_i = (\cos f_i, \sin f_i)` separated by
    :math:`\Omega = \arccos(\mathbf{u}_0 \cdot \mathbf{u}_1)` is

    .. math::

        \mathrm{slerp}(t) = \frac{\sin((1-t)\Omega)}{\sin\Omega}\,\mathbf{u}_0
                          + \frac{\sin(t\Omega)}{\sin\Omega}\,\mathbf{u}_1

    In two dimensions the angle of that interpolant collapses to a much simpler
    closed form -- walking a fraction :math:`t` along the shorter arc:

    .. math::

        f(t) = f_0 + t \cdot \mathrm{wrap}_\pi(f_1 - f_0),
        \qquad \mathrm{wrap}_\pi(\delta) \in [-\pi, \pi)

    so no trigonometry, no division, and no singularity are needed. Note the
    weights of the vector form are deliberately *not* a partition of unity --
    that is what re-normalises the interpolant back onto the sphere -- so they
    must never be applied to scalar samples directly.

    Because :math:`\mathrm{wrap}_\pi` is the identity whenever
    :math:`|f_1 - f_0| < \pi`, the interpolation agrees with the linear
    formula within this range. It is shift-equivariant, reproduces both
    endpoints modulo :math:`2\pi`, and stays within the shorter arc.

    Parameters
    ----------
    start, end : torch.Tensor
        Angle-valued samples at the two ends of the arc, in radians.
    weight : torch.Tensor
        Interpolation weight :math:`t \in [0, 1]`.

    Returns
    -------
    torch.Tensor
        Interpolated angles, expressed as a continuous lift from ``start``
        (i.e. not re-wrapped), so the result stays adjacent to ``start``.
    """
    # Reduce whole turns without shifting small signed differences by pi.
    # At an antipodal tie, choose the arc of length -pi.
    delta = torch.fmod(end - start, 2.0 * math.pi)
    delta = torch.where(delta >= math.pi, delta - 2.0 * math.pi, delta)
    delta = torch.where(delta < -math.pi, delta + 2.0 * math.pi, delta)
    return start + weight * delta


def _circular_mean(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    r"""Mean *direction* of angle-valued samples, in radians.

    .. math::

        \bar{f} = \mathrm{atan2}\bigl(\overline{\sin f},\; \overline{\cos f}\bigr)

    The arithmetic mean is meaningless for angles: averaging :math:`+\pi` and
    :math:`-\pi`, which denote the same direction, gives :math:`0` -- the
    opposite one. Averaging the unit vectors instead and recovering the angle is
    invariant to where the branch cut is placed.

    If the samples are spread uniformly around the circle the resultant vector
    vanishes and the mean direction is genuinely undefined (a phase defect);
    ``atan2(0, 0)`` returns ``0`` in that case.
    """
    return torch.atan2(torch.sin(x).mean(dim=dim, keepdim=keepdim), torch.cos(x).mean(dim=dim, keepdim=keepdim))


def _ring_taps(grid_in: GridS2, grid_out: GridS2, expand_poles: bool):
    r"""
    The four taps of the bilinear interpolation onto every point of ``grid_out``.

    The same interpolation as the separable one of :class:`ResampleS2`, written per output point so
    that it needs no dense ``(nlat, nlon)`` layout: a point at :math:`(\theta, \lambda)` takes the two
    input rings that bracket :math:`\theta`, and on each of them the two points that bracket
    :math:`\lambda` at that ring's own length and phase. When the output reaches beyond the outermost
    input rings, each pole joins the input as one extra point, the mean of its adjacent ring, at flat
    indices ``npoints_in`` (north) and ``npoints_in + 1`` (south); it is a ring of length 1.

    Returns
    -------
    tuple
        ``(taps, lon_weights, lat_weights)``: the flat input indices ``(lo_left, lo_right, hi_left,
        hi_right)`` as an int64 tensor of shape ``(4, npoints_out)``, the longitude weights of the
        lower and of the upper ring, shape ``(2, npoints_out)``, and the latitude weights, shape
        ``(npoints_out,)``. The weights are float64.
    """
    colats = grid_in.colats
    counts = grid_in.nlon_per_lat
    offsets = grid_in.lon_offsets[:-1]
    shifts = grid_in.lon_shifts.to(torch.float64)
    if expand_poles:
        npoints = int(grid_in.lon_offsets[-1])
        colats = torch.cat([colats.new_zeros(1), colats, colats.new_full((1,), math.pi)])
        counts = torch.cat([counts.new_ones(1), counts, counts.new_ones(1)])
        offsets = torch.cat([offsets.new_full((1,), npoints), offsets, offsets.new_full((1,), npoints + 1)])
        shifts = torch.cat([shifts.new_zeros(1), shifts, shifts.new_zeros(1)])

    # the rings of the output: the ring of each output point, and its longitude
    ring_out = torch.repeat_interleave(torch.arange(grid_out.nrings), grid_out.nlon_per_lat)
    lons_out = grid_out.coords[:, 1].to(torch.float64)

    # latitude: the ring below and the weight, per output ring
    lat_idx = torch.searchsorted(colats, grid_out.colats, side="right") - 1
    lat_idx = torch.where(grid_out.colats == colats[-1], lat_idx - 1, lat_idx)
    lat_weights = (grid_out.colats - colats[lat_idx]) / torch.diff(colats)[lat_idx]
    ring_lo = lat_idx[ring_out]
    lat_weights = lat_weights[ring_out]

    # longitude on one input ring, in units of that ring's pixels: j + w with j the pixel to the left
    def along(ring):
        n = counts[ring]
        t = lons_out * (n.to(torch.float64) / (2.0 * math.pi)) - shifts[ring]
        j = torch.floor(t)
        w = t - j
        j = j.to(torch.int64)
        return offsets[ring] + j % n, offsets[ring] + (j + 1) % n, w

    lo_left, lo_right, w_lo = along(ring_lo)
    hi_left, hi_right, w_hi = along(ring_lo + 1)

    return torch.stack([lo_left, lo_right, hi_left, hi_right]), torch.stack([w_lo, w_hi]), lat_weights


def _interpolate_on_taps(x: torch.Tensor, grid_in: GridS2, taps: torch.Tensor, lon_weights: torch.Tensor, lat_weights: torch.Tensor, mode: str, expand_poles: bool) -> torch.Tensor:
    """
    Interpolate a whole flat field ``(..., npoints_in)`` onto the points the taps address.

    The taps and weights are those of :func:`_ring_taps`; the result is flat, ``(..., npoints_out)``.
    Shared by :class:`ResampleS2` and its distributed counterpart, which calls it once the input
    field is local.
    """
    if expand_poles:
        # each pole is one extra point, the mean of its adjacent ring (see _ring_taps)
        offsets = grid_in.lon_offsets
        north, south = x[..., offsets[0] : offsets[1]], x[..., offsets[-2] : offsets[-1]]
        if mode == "bilinear":
            poles = [north.mean(dim=-1, keepdim=True), south.mean(dim=-1, keepdim=True)]
        else:
            poles = [_circular_mean(north, keepdim=True), _circular_mean(south, keepdim=True)]
        x = torch.cat([x, *poles], dim=-1)

    # interpolate in the precision of x, along the two rings and then between them
    lon, lat = lon_weights.to(x.dtype), lat_weights.to(x.dtype)
    lo_left, lo_right, hi_left, hi_right = taps
    if mode == "bilinear":
        lerp = torch.lerp
    else:
        lerp = _slerp_shortest_arc
    lower = lerp(x[..., lo_left], x[..., lo_right], lon[0])
    upper = lerp(x[..., hi_left], x[..., hi_right], lon[1])
    return lerp(lower, upper, lat)


class ResampleS2(nn.Module):
    r"""
    Resampling module for signals on the 2-sphere :math:`S^2`.

    This module resamples a spherical signal from one grid resolution (and type)
    to another.  Interpolation is performed independently along latitudes and
    longitudes, with proper handling of periodicity in :math:`\lambda` and pole
    expansion when the output grid extends beyond the input latitude range.

    Two interpolation modes are available:

    * ``"bilinear"`` -- Standard bilinear (linear-linear) interpolation.  For
      two neighbouring grid values :math:`f_0` and :math:`f_1` with interpolation
      weight :math:`t \in [0, 1]`, the interpolated value is

      .. math::

          f(t) = (1 - t)\, f_0 + t\, f_1

      This is applied first along the latitudinal (:math:`\theta`) and then
      along the longitudinal (:math:`\lambda`) direction.

    * ``"bilinear-spherical"`` -- Spherical linear interpolation (slerp) for
      fields whose *values* are angles (e.g.\ directions or phases, in
      radians).  Neighbouring samples are interpolated along the shorter arc of
      the circle rather than along a straight line in value space:

      .. math::

          f(t) = f_0 + t \cdot \mathrm{wrap}_\pi(f_1 - f_0),
          \qquad \mathrm{wrap}_\pi(\delta) \in [-\pi, \pi)

      This is the two-dimensional closed form of slerp.  Since
      :math:`\mathrm{wrap}_\pi` is the identity whenever
      :math:`|f_1 - f_0| \le \pi`, this mode is **identical to** ``"bilinear"``
      except across a :math:`2\pi` phase wrap -- precisely the discontinuity it
      exists to handle.  Interpolating :math:`f_0 = 3` and :math:`f_1 = -3`
      (nearly the same direction, either side of the branch cut) gives
      :math:`\pi` here, whereas ``"bilinear"`` gives :math:`0`, the opposite
      direction.

      The result is expressed as a continuous lift from :math:`f_0` and is not
      re-wrapped, so it stays adjacent to :math:`f_0` and may leave
      :math:`(-\pi, \pi]`.  Apply :func:`torch.remainder` afterwards if a
      canonical range is required.

    Parameters
    ----------
    grid_in : GridS2
        Descriptor of the input grid, any ring-structured :class:`~torch_harmonics.grid.GridS2`
        (a regular or a HEALPix grid); it carries the resolution as well as the quadrature
        rule. A field on a :class:`~torch_harmonics.healpix.HealpixGrid` is flat,
        ``(..., npix)``. A :class:`~torch_harmonics.radial.SphericalProductGrid` resamples
        every shell alike; ``grid_out`` must then be a product grid on the same radial grid.
    grid_out : GridS2
        Descriptor of the output grid, any :class:`~torch_harmonics.grid.GridS2`. Either side
        may be a regular grid or a HEALPix grid.
    mode : str, optional
        Interpolation mode (``"bilinear"``, ``"bilinear-spherical"``), by default
        ``"bilinear"``.  See above for a description of each mode.

    Notes
    -----
    If either grid is a HEALPix grid, whose rings differ in length and are staggered, each output
    point is interpolated from four input points: on the two input rings that bracket its
    colatitude, the two points that bracket its longitude at that ring's own length and phase. This
    is the same bilinear interpolation, so the error on a smooth field falls at second order with
    the resolution. In the spherical mode the longitude step comes first there, and the latitude step
    first on a pair of regular grids; the two agree except where an arc wraps.

    Examples
    --------
    >>> import torch
    >>> import torch_harmonics as th
    >>> resample = th.ResampleS2(th.as_grid("equiangular", nlat=64, nlon=128), th.as_grid("equiangular", nlat=128, nlon=256))
    >>> x = torch.randn(1, 64, 128)
    >>> y = resample(x)
    >>> y.shape
    torch.Size([1, 128, 256])

    A HEALPix field is flat, and either side may be one:

    >>> healpix = th.HealpixGrid(nside=16)
    >>> th.ResampleS2(healpix, th.as_grid("equiangular", nlat=64, nlon=128))(torch.randn(1, healpix.npoints)).shape
    torch.Size([1, 64, 128])
    """

    @_rejects_legacy_signature(
        'nlat_in, nlon_in, nlat_out, nlon_out, grid_in="equiangular", grid_out="equiangular", mode="bilinear"',
        grid_in=("nlat_in", "nlon_in"),
        grid_out=("nlat_out", "nlon_out"),
    )
    def __init__(
        self,
        grid_in: GridS2,
        grid_out: GridS2,
        mode: Optional[str] = "bilinear",
    ):

        super().__init__()

        # currently only bilinear is supported
        if mode in ["bilinear", "bilinear-spherical"]:
            self.mode = mode
        else:
            raise NotImplementedError(f"unknown interpolation mode {mode}")

        # on a pair of product grids every shell is resampled alike
        grid_in, grid_out, self.radial = split_radial_pair(grid_in, grid_out)
        self.grid_in = require_grid(grid_in, "grid_in")
        self.grid_out = require_grid(grid_out, "grid_out")
        # a dense (nlat, nlon) layout allows the separable interpolation below, which shares the
        # longitude step between rows; any other pair is interpolated point by point, see _ring_taps
        self.separable = isinstance(self.grid_in, RegularGridS2) and isinstance(self.grid_out, RegularGridS2)

        # the expansion to the poles is a property of the latitudes alone
        colats_in, colats_out = self.grid_in.colats, self.grid_out.colats
        self.expand_poles = bool((colats_out > colats_in[-1]).any() or (colats_out < colats_in[0]).any())

        if self.separable:
            self._init_separable()
        else:
            taps, lon_weights, lat_weights = _ring_taps(self.grid_in, self.grid_out, self.expand_poles)
            self.register_buffer("taps", taps, persistent=False)
            self.register_buffer("tap_lon_weights", lon_weights, persistent=False)
            self.register_buffer("tap_lat_weights", lat_weights, persistent=False)

        # descriptor equality covers the grid type and both extents
        self.skip_resampling = self.grid_in == self.grid_out

    def _init_separable(self):
        self.nlat_in, self.nlon_in = self.grid_in.shape
        self.nlat_out, self.nlon_out = self.grid_out.shape

        # for upscaling the latitudes we will use interpolation
        self.colats_in = self.grid_in.colats
        self.lons_in = self.grid_in.lons()
        self.colats_out = self.grid_out.colats
        self.lons_out = self.grid_out.lons()

        # in the case where some points lie outside of the range spanned by colats_in,
        # we need to expand the solution to the poles before interpolating
        # (expand_poles is a bool, not a 0-dim tensor: it is branched on in forward, and a tensor
        # there is data-dependent control flow that breaks torch.compile(fullgraph=True))
        if self.expand_poles:
            self.colats_in = torch.cat(
                [
                    torch.as_tensor([0.0], dtype=torch.float64, device=self.colats_in.device),
                    self.colats_in,
                    torch.as_tensor([math.pi], dtype=torch.float64, device=self.colats_in.device),
                ]
            ).contiguous()

        # prepare the interpolation by computing indices to the left and right of each output latitude
        lat_idx = torch.searchsorted(self.colats_in, self.colats_out, side="right") - 1
        # make sure that we properly treat the last point if they coincide with the pole
        lat_idx = torch.where(self.colats_out == self.colats_in[-1], lat_idx - 1, lat_idx)

        # lat_idx = np.where(self.colats_out > self.colats_in[-1], lat_idx - 1, lat_idx)
        # lat_idx = np.where(self.colats_out < self.colats_in[0], 0, lat_idx)

        # compute the interpolation weights along the latitude
        # the weights stay float64, like the SHT and quadrature weights, and are cast to the precision of
        # the data at use; rounding them to float32 here would cap float64 data at ~1e-9
        lat_weights = (self.colats_out - self.colats_in[lat_idx]) / torch.diff(self.colats_in)[lat_idx]
        lat_weights = lat_weights.unsqueeze(-1)

        # register buffers
        self.register_buffer("lat_idx", lat_idx, persistent=False)
        self.register_buffer("lat_weights", lat_weights, persistent=False)

        # get left and right indices but this time make sure periodicity in the longitude is handled
        lon_idx_left = torch.searchsorted(self.lons_in, self.lons_out, side="right") - 1
        lon_idx_right = torch.where(self.lons_out >= self.lons_in[-1], torch.zeros_like(lon_idx_left), lon_idx_left + 1)

        # get the difference
        diff = self.lons_in[lon_idx_right] - self.lons_in[lon_idx_left]
        # Coincident endpoints span a full period when there is one longitude.
        diff = torch.where(diff <= 0.0, diff + 2 * math.pi, diff)
        lon_weights = (self.lons_out - self.lons_in[lon_idx_left]) / diff

        # register buffers
        self.register_buffer("lon_idx_left", lon_idx_left, persistent=False)
        self.register_buffer("lon_idx_right", lon_idx_right, persistent=False)
        self.register_buffer("lon_weights", lon_weights, persistent=False)

    def _apply(self, fn, recurse=True):
        # float64 buffers cannot move to MPS; see recast_buffers_for
        recast_buffers_for(self, fn)
        return super()._apply(fn, recurse)

    def extra_repr(self):
        radial = "" if self.radial is None else f",\nradial={self.radial!r}"
        return f"grid_in={self.grid_in!r},\ngrid_out={self.grid_out!r}{radial},\nmode={self.mode}"

    def _upscale_longitudes(self, x: torch.Tensor):
        # do the interpolation in precision of x
        lwgt = self.lon_weights.to(x.dtype)
        if self.mode == "bilinear":
            x = torch.lerp(x[..., self.lon_idx_left], x[..., self.lon_idx_right], lwgt)
        else:
            x = _slerp_shortest_arc(x[..., self.lon_idx_left], x[..., self.lon_idx_right], lwgt)

        return x

    def _expand_poles(self, x: torch.Tensor):
        # A pole is a single point, so its value cannot depend on longitude: reduce the
        # adjacent ring over phi. That reduction annihilates every m != 0 mode exactly,
        # which is the right answer there, since every m != 0 mode vanishes at the pole.
        #
        # Do NOT replace this with an f(theta, phi) -> f(-theta, phi + pi) continuation.
        # That is the correct way to reach *through* a pole (as a neighbourhood stencil
        # does), but here it would leave a phi-dependent -- i.e. multivalued -- value
        # *at* the pole: odd m cancels, but even m reinforces.
        if self.mode == "bilinear":
            x_north = x[..., 0, :].mean(dim=-1, keepdims=True)
            x_south = x[..., -1, :].mean(dim=-1, keepdims=True)
        else:
            # angle-valued field: must reduce as directions, not as numbers
            x_north = _circular_mean(x[..., 0, :], dim=-1, keepdim=True)
            x_south = _circular_mean(x[..., -1, :], dim=-1, keepdim=True)
        x = nn.functional.pad(x, pad=[0, 0, 1, 1], mode="constant")
        x[..., 0, :] = x_north[...]
        x[..., -1, :] = x_south[...]

        return x

    def _upscale_latitudes(self, x: torch.Tensor):
        # do the interpolation in precision of x
        lwgt = self.lat_weights.to(x.dtype)
        if self.mode == "bilinear":
            x = torch.lerp(x[..., self.lat_idx, :], x[..., self.lat_idx + 1, :], lwgt)
        else:
            x = _slerp_shortest_arc(x[..., self.lat_idx, :], x[..., self.lat_idx + 1, :], lwgt)

        return x

    def _interpolate_taps(self, x: torch.Tensor):
        # a field on a dense grid is flattened to the ring-major layout the taps address
        lead = x.shape[: x.dim() - len(self.grid_in.shape)]
        x = x.reshape(*lead, self.grid_in.npoints)
        x = _interpolate_on_taps(x, self.grid_in, self.taps, self.tap_lon_weights, self.tap_lat_weights, self.mode, self.expand_poles)
        return x.reshape(*lead, *self.grid_out.shape)

    def forward(self, x: torch.Tensor):
        """
        Resample a spherical signal onto the output grid.

        Parameters
        ----------
        x : torch.Tensor
            Input signal of shape ``(..., *grid_in.shape)``: ``(..., nlat_in, nlon_in)`` on a
            regular grid, ``(..., npix)`` on HEALPix, with the radial axis ``nr`` in front of
            them on a product grid. Any leading batch/channel dimensions are preserved.

        Returns
        -------
        torch.Tensor
            Resampled signal of shape ``(..., *grid_out.shape)``, laid out alike.
        """
        check_field(x, self.grid_in, radial=self.radial)

        if self.skip_resampling:
            return x

        if not self.separable:
            return self._interpolate_taps(x)

        if self.expand_poles:
            x = self._expand_poles(x)

        x = self._upscale_latitudes(x)

        x = self._upscale_longitudes(x)

        return x
