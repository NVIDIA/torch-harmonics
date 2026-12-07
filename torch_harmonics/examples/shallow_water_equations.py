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


import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

import torch_harmonics as th
from torch_harmonics.fft import rfft
from torch_harmonics.grid import _rejects_legacy_signature, require_regular_grid
from torch_harmonics.sht import _analysis_contraction, _blocks, _real_and_imaginary, _scale_nyquist
from torch_harmonics.utils import recast_buffers_for


class ShallowWaterSolver(nn.Module):
    """
    Shallow Water Equations (SWE) solver class for spherical geometry.

    Interface inspired by pyspharm and SHTns. Solves the shallow water equations
    on a rotating sphere using spectral methods, in vorticity-divergence form with a
    third-order Adams-Bashforth time step and implicit hyperdiffusion on the vorticity
    and divergence.

    The state is a complex tensor of shape ``(3, lmax, mmax)`` holding the spectral
    coefficients of the geopotential (``gravity`` times the height, in m²/s²), the
    relative vorticity (1/s) and the divergence (1/s), in this order. It has no batch
    dimension.

    Parameters
    ----------
    grid : RegularGridS2
        Grid the fields are sampled on, e.g. ``as_grid("equiangular", nlat=256, nlon=512)``.
        Its quadrature must support an SHT, so ``"equiangular"``, ``"fejer1"``,
        ``"legendre-gauss"`` or ``"lobatto"``.
    dt : float
        Time step in seconds.
    lmax : int, optional
        Number of spherical harmonic degrees, by default None, which uses the default of
        :class:`~torch_harmonics.RealSHT` for the grid.
    mmax : int, optional
        Number of spherical harmonic orders, by default None, which uses the default of
        :class:`~torch_harmonics.RealSHT` for the grid.
    radius : float, optional
        Radius of the sphere in meters, by default 6.37122e6 (Earth radius).
    omega : float, optional
        Angular velocity of rotation in rad/s, by default 7.292e-5 (Earth).
    gravity : float, optional
        Gravitational acceleration in m/s², by default 9.80616.
    havg : float, optional
        Mean fluid height in meters, by default 10.0e3.
    hamp : float, optional
        Amplitude of the height perturbation of the initial conditions in meters, by default 120.0.

    Notes
    -----
    The solver keeps its buffers in float64 and casts them at use, so a time step runs in
    the precision of the state it is given, and the initial conditions are generated in the
    dtype they are asked for. Moved to a device without float64, such as MPS, the buffers
    are downcast to float32.

    Casting the solver itself, e.g. with ``.float()``, still works and saves the casts at
    use: with the buffers and the state in the same precision they are no-ops, and a time
    step gives the same result. The initial conditions are then generated in the solver's
    precision, though, so a float32 initial condition is no longer the float64 draw
    rounded, and a float64 one asked of a float32 solver is only float32-accurate. Keep an
    uncast solver for a float64 reference.
    """

    @_rejects_legacy_signature(
        'nlat, nlon, dt, lmax=None, mmax=None, grid="equiangular", radius=6371220.0, omega=7.292e-05, gravity=9.80616, havg=10000.0, hamp=120.0',
        grid=("nlat", "nlon"),
    )
    def __init__(self, grid, dt, lmax=None, mmax=None, radius=6.37122e6, omega=7.292e-5, gravity=9.80616, havg=10.0e3, hamp=120.0):
        super().__init__()

        # time stepping param
        self.dt = dt

        # grid parameters
        self.grid = require_regular_grid(grid)
        self.nlat, self.nlon = self.grid.shape

        # physical sonstants
        self.register_buffer("radius", torch.as_tensor(radius, dtype=torch.float64))
        self.register_buffer("omega", torch.as_tensor(omega, dtype=torch.float64))
        self.register_buffer("gravity", torch.as_tensor(gravity, dtype=torch.float64))
        self.register_buffer("havg", torch.as_tensor(havg, dtype=torch.float64))
        self.register_buffer("hamp", torch.as_tensor(hamp, dtype=torch.float64))

        # SHT
        self.sht = th.RealSHT(self.grid, lmax=lmax, mmax=mmax, csphase=False)
        self.isht = th.InverseRealSHT(self.grid, lmax=lmax, mmax=mmax, csphase=False)
        self.vsht = th.RealVectorSHT(self.grid, lmax=lmax, mmax=mmax, csphase=False)
        self.ivsht = th.InverseRealVectorSHT(self.grid, lmax=lmax, mmax=mmax, csphase=False)

        # grid points and weights, both from the descriptor, so they are ordered alike --
        # north to south. The weights are per-point solid angles, so integrate_grid does
        # not have to reconstruct the longitudinal factor; kept in (nlat, nlon) so the
        # polar_opt slicing indexes rings on axis -2.
        quad_weights = self.grid.quad_weights.reshape(self.nlat, self.nlon)
        lats = self.grid.lats
        lons = self.grid.lons()

        self.lmax = self.sht.lmax
        self.mmax = self.sht.mmax

        # compute the laplace and inverse laplace operators
        l = torch.arange(0, self.lmax).reshape(self.lmax, 1).double()
        l = l.expand(self.lmax, self.mmax)
        # the laplace operator acting on the coefficients is given by - l (l + 1)
        lap = -l * (l + 1) / self.radius**2
        invlap = -self.radius**2 / l / (l + 1)
        invlap[0] = 0.0

        # compute coriolis force
        coriolis = 2 * self.omega * torch.sin(lats).reshape(self.nlat, 1)

        # hyperdiffusion
        hyperdiff = torch.exp(torch.asarray((-self.dt / 2 / 3600.0) * (lap / lap[-1, 0]) ** 4))

        # register all
        self.register_buffer("lats", lats)
        self.register_buffer("lons", lons)
        self.register_buffer("l", l)
        self.register_buffer("lap", lap)
        self.register_buffer("invlap", invlap)
        self.register_buffer("coriolis", coriolis)
        self.register_buffer("hyperdiff", hyperdiff)
        # non-persistent: derived from the grid descriptor, so there is nothing to restore, and
        # its layout changed with the descriptor (per-point, summing to 4*pi)
        self.register_buffer("quad_weights", quad_weights, persistent=False)

    def _apply(self, fn, recurse=True):
        # float64 buffers cannot move to MPS; see recast_buffers_for
        recast_buffers_for(self, fn)
        return super()._apply(fn, recurse)

    @staticmethod
    def _cast(buf, like):
        """A float64 buffer cast to the precision of ``like``, real or complex, which the computation runs in."""
        return buf.to(torch.promote_types(like.real.dtype, torch.float32))

    @staticmethod
    def _complex_dtype(dtype):
        """The complex dtype of spectral coefficients whose fields are ``dtype``."""
        return torch.complex128 if dtype == torch.float64 else torch.complex64

    def grid2spec(self, ugrid):
        """
        Convert spatial data to spectral coefficients with the scalar SHT.

        Parameters
        ----------
        ugrid : torch.Tensor
            Real fields on the grid, shape ``(..., nlat, nlon)``.

        Returns
        -------
        torch.Tensor
            Complex spectral coefficients, shape ``(..., lmax, mmax)``.
        """
        return self.sht(ugrid)

    def spec2grid(self, uspec):
        """
        Convert spectral coefficients to spatial data with the inverse scalar SHT.

        Parameters
        ----------
        uspec : torch.Tensor
            Complex spectral coefficients, shape ``(..., lmax, mmax)``.

        Returns
        -------
        torch.Tensor
            Real fields on the grid, shape ``(..., nlat, nlon)``.
        """
        return self.isht(uspec)

    def vrtdivspec(self, ugrid):
        """
        Compute the spectral coefficients of vorticity and divergence of a wind field.

        Parameters
        ----------
        ugrid : torch.Tensor
            Wind on the grid in m/s, shape ``(..., 2, nlat, nlon)``, with the eastward
            component ``u`` first and the northward component ``v`` second.

        Returns
        -------
        torch.Tensor
            Complex coefficients of the vorticity and the divergence, in this order, in 1/s,
            shape ``(..., 2, lmax, mmax)``.
        """
        vrtdivspec = self._cast(self.lap, ugrid) * self.radius * self.vsht(ugrid)
        return vrtdivspec

    def divspec(self, ugrid):
        """
        Compute only the spectral coefficients of the divergence of a wind field.

        Equal to ``vrtdivspec(ugrid)[..., 1, :, :]``, without the contractions for the vorticity.

        Parameters
        ----------
        ugrid : torch.Tensor
            Wind on the grid in m/s, shape ``(..., 2, nlat, nlon)``, ``u`` (eastward) first.

        Returns
        -------
        torch.Tensor
            Complex coefficients of the divergence in 1/s, shape ``(..., lmax, mmax)``.
        """
        x = rfft(ugrid, nmodes=self.vsht.mmax, dim=-1, norm="forward")
        x = _real_and_imaginary(_scale_nyquist(x, self.nlon, 0.5).transpose(-1, -2))
        tables = [w.to(x.dtype) for w in _blocks(self.vsht)]
        # same contractions as the toroidal component in RealVectorSHT.forward: the second
        # tangential component with the first derivative table, the first with the second
        x1 = _analysis_contraction(x.select(-3, 1), [w[0] for w in tables], self.vsht._layout, self.vsht.lmax)
        z0 = _analysis_contraction(x.select(-3, 0), [w[1] for w in tables], self.vsht._layout, self.vsht.lmax)
        t_re = -z0[1] - x1[0]
        t_im = z0[0] - x1[1]
        return self._cast(self.lap, ugrid) * self.radius * torch.complex(t_re, t_im)

    def getuv(self, vrtdivspec):
        """
        Compute the wind on the grid from the spectral coefficients of vorticity and divergence.

        Inverse of :meth:`vrtdivspec`.

        Parameters
        ----------
        vrtdivspec : torch.Tensor
            Complex coefficients of the vorticity and the divergence, in this order, in 1/s,
            shape ``(..., 2, lmax, mmax)``.

        Returns
        -------
        torch.Tensor
            Wind in m/s, shape ``(..., 2, nlat, nlon)``, eastward ``u`` first and northward ``v`` second.
        """
        return self.ivsht(self._cast(self.invlap, vrtdivspec) * vrtdivspec / self.radius)

    def gethuv(self, uspec):
        """
        Compute the geopotential and the wind on the grid from the spectral state.

        Parameters
        ----------
        uspec : torch.Tensor
            Spectral state, shape ``(3, lmax, mmax)``: geopotential, vorticity, divergence.

        Returns
        -------
        torch.Tensor
            Real fields of shape ``(3, nlat, nlon)``: the geopotential in m²/s² (not the
            height; divide by ``gravity`` for it), and the eastward and northward wind in m/s.
        """
        hgrid = self.spec2grid(uspec[:1])
        uvgrid = self.getuv(uspec[1:])
        return torch.cat((hgrid, uvgrid), dim=-3)

    def potential_vorticity(self, uspec):
        """
        Compute the potential vorticity on the grid from the spectral state.

        The absolute vorticity divided by the geopotential, scaled by
        ``havg * gravity / (2 * omega)`` so that it is dimensionless.

        Parameters
        ----------
        uspec : torch.Tensor
            Spectral state, shape ``(3, lmax, mmax)``: geopotential, vorticity, divergence.

        Returns
        -------
        torch.Tensor
            Dimensionless potential vorticity, shape ``(nlat, nlon)``.
        """
        ugrid = self.spec2grid(uspec)
        pvrt = (0.5 * self.havg * self.gravity / self.omega) * (ugrid[1] + self._cast(self.coriolis, ugrid)) / ugrid[0]
        return pvrt

    def dimensionless(self, uspec):
        """
        Scale the spectral state to dimensionless variables, in place.

        The mean geopotential ``havg * gravity`` is subtracted from the geopotential, which is then
        divided by ``hamp * gravity``; vorticity and divergence are multiplied by ``radius / sqrt(gravity * havg)``.

        Parameters
        ----------
        uspec : torch.Tensor
            Spectral state, shape ``(3, lmax, mmax)``: geopotential, vorticity, divergence.
            Modified in place.

        Returns
        -------
        torch.Tensor
            The scaled ``uspec``, the same tensor that was passed in.
        """
        # the mean geopotential is a constant field, which lives in the coefficients of degree 0 only
        mean = self._cast(self.havg * self.gravity, uspec).expand(self.nlat, self.nlon).clone()
        uspec[0] = (uspec[0] - self.grid2spec(mean)) / self._cast(self.hamp * self.gravity, uspec)
        # vorticity is measured in 1/s so we normalize using sqrt(g h) / r
        uspec[1:] = uspec[1:] * self.radius / torch.sqrt(self.gravity * self.havg)
        return uspec

    def dudtspec(self, uspec):
        """
        Compute the time derivative of the spectral state, without the hyperdiffusion.

        Parameters
        ----------
        uspec : torch.Tensor
            Spectral state, shape ``(3, lmax, mmax)``: geopotential, vorticity, divergence.

        Returns
        -------
        torch.Tensor
            Tendencies of the geopotential, vorticity and divergence, in this order, same
            shape and dtype as ``uspec``.
        """
        dudtspec = torch.zeros_like(uspec)

        # compute the derivatives - this should be incorporated into the solver.
        # only phi = ugrid[0] and vrt = ugrid[1] are needed on the grid, so the divergence is not transformed
        ugrid = self.spec2grid(uspec[:2])
        uvgrid = self.getuv(uspec[1:])

        tmp = uvgrid * (ugrid[1] + self._cast(self.coriolis, ugrid))
        tmpspec = self.vrtdivspec(tmp)
        dudtspec[2] = tmpspec[0]
        dudtspec[1] = -1 * tmpspec[1]

        # only the divergence of the geopotential flux is needed
        dudtspec[0] = -1 * self.divspec(uvgrid * ugrid[0])

        tmpspec = self.grid2spec(ugrid[0] + 0.5 * (uvgrid[0] ** 2 + uvgrid[1] ** 2))
        dudtspec[2] = dudtspec[2] - self._cast(self.lap, tmpspec) * tmpspec

        return dudtspec

    def galewsky_initial_condition(self, dtype=None):
        """
        Initial condition of the barotropically unstable jet test case of :cite:`Galewsky2004`.

        A balanced mid-latitude zonal jet with a peak speed of 80 m/s and an unbalanced
        Gaussian height bump of amplitude ``hamp`` added to the mean height ``havg``.

        Computed in the precision of the solver's buffers and returned as the spectral
        coefficients of fields in ``dtype``.

        Parameters
        ----------
        dtype : torch.dtype, optional
            Real dtype of the fields, by default None, which uses ``torch.get_default_dtype()``.

        Returns
        -------
        torch.Tensor
            Spectral state of shape ``(3, lmax, mmax)``: geopotential, vorticity, divergence.
            Complex128 if ``dtype`` is float64, complex64 otherwise.
        """
        dtype = torch.get_default_dtype() if dtype is None else dtype
        device = self.lap.device
        work_dtype = self.lats.dtype

        umax = 80.0
        phi0 = torch.asarray(torch.pi / 7.0, dtype=work_dtype, device=device)
        phi1 = torch.asarray(0.5 * torch.pi - phi0, dtype=work_dtype, device=device)
        phi2 = 0.25 * torch.pi
        en = torch.exp(torch.asarray(-4.0 / (phi1 - phi0) ** 2, dtype=work_dtype, device=device))
        alpha = 1.0 / 3.0
        beta = 1.0 / 15.0

        lats, lons = torch.meshgrid(self.lats, self.lons, indexing="ij")

        mask = torch.logical_and(lats > phi0, lats < phi1)
        # use safe values outside the band to prevent exp from overflowing
        product = torch.where(mask, (lats - phi0) * (lats - phi1), -torch.ones_like(lats))
        u1 = (umax / en) * torch.exp(1.0 / product)
        ugrid = torch.where(mask, u1, torch.zeros(self.nlat, self.nlon, dtype=work_dtype, device=device))
        vgrid = torch.zeros((self.nlat, self.nlon), dtype=work_dtype, device=device)
        hbump = self.hamp * torch.cos(lats) * torch.exp(-(((lons - torch.pi) / alpha) ** 2)) * torch.exp(-((phi2 - lats) ** 2) / beta)

        # intial velocity field
        ugrid = torch.stack((ugrid, vgrid))
        # intial vorticity/divergence field
        vrtdivspec = self.vrtdivspec(ugrid)
        vrtdivgrid = self.spec2grid(vrtdivspec)

        # solve balance eqn to get initial zonal geopotential with a localized bump (not balanced).
        tmp = ugrid * (vrtdivgrid + self.coriolis)
        tmpspec = self.vrtdivspec(tmp)
        tmpspec[1] = self.grid2spec(0.5 * torch.sum(ugrid**2, dim=0))
        phispec = self.invlap * tmpspec[0] - tmpspec[1] + self.grid2spec(self.gravity * (self.havg + hbump))

        # assemble solution
        uspec = torch.zeros(3, self.lmax, self.mmax, dtype=vrtdivspec.dtype, device=device)
        uspec[0] = phispec
        uspec[1:] = vrtdivspec

        return torch.tril(uspec).to(self._complex_dtype(dtype))

    def random_initial_condition(self, mach=0.1, dtype=None, lmax_ic=120) -> torch.Tensor:
        """
        Generate a random initial condition on the sphere.

        The coefficients of degrees and orders below ``lmax_ic`` are drawn from a standard complex
        normal distribution, scaled by ``sqrt(4 pi / (lmax_ic * (lmax_ic + 1)))``. The spectrum does not
        depend on the solver's resolution: a solver with ``lmax`` or ``mmax`` below ``lmax_ic`` keeps
        the degrees and orders it has, and one above leaves the higher ones zero. The geopotential is then
        scaled by ``gravity * hamp`` and offset by the mean geopotential ``gravity * havg``,
        vorticity and divergence by ``mach * sqrt(gravity * havg) / radius``.

        Drawn in the precision of the solver's buffers and returned as the spectral
        coefficients of fields in ``dtype``, so the same draw gives the same initial
        condition in any precision, rounded.

        Parameters
        ----------
        mach : float, optional
            Amplitude of vorticity and divergence relative to the gravity wave speed
            ``sqrt(gravity * havg)``, by default 0.1.
        dtype : torch.dtype, optional
            Real dtype of the fields, by default None, which uses ``torch.get_default_dtype()``.
        lmax_ic : int, optional
            Number of degrees and orders the random spectrum extends over, by default 120.

        Returns
        -------
        torch.Tensor
            Spectral state of shape ``(3, lmax, mmax)``: geopotential, vorticity, divergence.
            Complex128 if ``dtype`` is float64, complex64 otherwise.

        Raises
        ------
        ValueError
            If ``lmax_ic`` is not positive.
        """
        dtype = torch.get_default_dtype() if dtype is None else dtype
        device = self.lap.device
        ctype = self._complex_dtype(self.lap.dtype)

        if lmax_ic < 1:
            raise ValueError(f"lmax_ic must be positive, got {lmax_ic}")
        llimit = mlimit = lmax_ic

        # initial geopotential
        uspec = torch.zeros(3, self.lmax, self.mmax, dtype=ctype, device=self.lap.device)
        uspec[:, :llimit, :mlimit] = torch.sqrt(torch.tensor(4 * torch.pi / llimit / (llimit + 1), device=device, dtype=ctype)) * torch.randn_like(uspec[:, :llimit, :mlimit])

        uspec[0] = self.gravity * self.hamp * uspec[0]
        uspec[0, 0, 0] += torch.sqrt(torch.tensor(4 * torch.pi, device=device, dtype=ctype)) * self.havg * self.gravity
        uspec[1:] = mach * uspec[1:] * torch.sqrt(self.gravity * self.havg) / self.radius
        # uspec[1:] = self.vrtdivspec(self.spec2grid(uspec[1:]) * torch.cos(self.lats.reshape(-1, 1)))

        # # intial velocity field
        # ugrid = uamp * self.spec2grid(uspec[1])
        # vgrid = vamp * self.spec2grid(uspec[2])
        # ugrid = torch.stack((ugrid, vgrid))

        # # intial vorticity/divergence field
        # vrtdivspec = self.vrtdivspec(ugrid)
        # vrtdivgrid = self.spec2grid(vrtdivspec)

        # # solve balance eqn to get initial zonal geopotential with a localized bump (not balanced).
        # tmp = ugrid * (vrtdivgrid + self.coriolis)
        # tmpspec = self.vrtdivspec(tmp)
        # tmpspec[1] = self.grid2spec(0.5 * torch.sum(ugrid**2, dim=0))
        # phispec = self.invlap*tmpspec[0] - tmpspec[1] + self.grid2spec(self.gravity * hgrid)

        # # assemble solution
        # uspec = torch.zeros(3, self.lmax, self.mmax, dtype=phispec.dtype, device=device)
        # uspec[0] = phispec
        # uspec[1:] = vrtdivspec

        return torch.tril(uspec).to(self._complex_dtype(dtype))

    def forward(self, uspec: torch.Tensor, dnow: Optional[torch.Tensor] = None, dold: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Advance the solution by a single third-order Adams-Bashforth step.

        This is the unit to compile: ``solver.compile()`` compiles it for this instance, and
        ``timestep`` then runs the compiled step. With ``mode="reduce-overhead"`` (CUDA graphs)
        each call overwrites the outputs of the previous one, so the caller has to clone the
        returned tensors before feeding them back in.

        Parameters
        ----------
        uspec : torch.Tensor
            Current spectral state, shape ``(3, lmax, mmax)``: geopotential, vorticity, divergence.
        dnow : torch.Tensor, optional
            Tendency from the previous step. None at the first step, which reduces the scheme to forward Euler.
        dold : torch.Tensor, optional
            Tendency from two steps back. None within the first two steps, where it is replaced by the
            current tendency: forward Euler at the first step, ``7/3 * dnew - 4/3 * dnow`` at the second.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            Updated solution and the tendency computed in this step, which becomes dnow of the next step
        """
        dnew = self.dudtspec(uspec)

        # to start, a missing tendency is replaced by the current one: forward Euler at the first step
        dnow = dnew if dnow is None else dnow
        dold = dnew if dold is None else dold

        # update vort,div,phiv with third-order adams-bashforth.
        uspec = uspec + self.dt * ((23.0 / 12.0) * dnew - (16.0 / 12.0) * dnow + (5.0 / 12.0) * dold)

        # implicit hyperdiffusion for vort and div. Out of place, as inductor cannot generate the
        # complex slice assignment uspec[1:] = ... in triton.
        uspec = torch.cat((uspec[:1], self._cast(self.hyperdiff, uspec) * uspec[1:]))

        return uspec, dnew

    def timestep(self, uspec: torch.Tensor, nsteps: int) -> torch.Tensor:
        """
        Advance the solution by ``nsteps`` time steps of :meth:`forward`.

        Starts with forward Euler; the second step takes ``7/3`` times the current tendency minus
        ``4/3`` times the previous one (the third-order Adams-Bashforth weights with the missing
        tendency replaced by the current one), and the following steps are third-order
        Adams-Bashforth. No tendencies are carried over between calls.

        Parameters
        ----------
        uspec : torch.Tensor
            Initial spectral state, shape ``(3, lmax, mmax)``: geopotential, vorticity, divergence.
        nsteps : int
            Number of time steps of length ``dt``.

        Returns
        -------
        torch.Tensor
            Spectral state after ``nsteps`` steps, same shape and dtype as ``uspec``.
        """
        dnow = dold = None
        for _ in range(nsteps):
            uspec, dnew = self(uspec, dnow, dold)
            dnow, dold = dnew, dnow

        return uspec

    def integrate_grid(self, ugrid, dimensionless=False, polar_opt=0):
        """
        Integrate fields over the sphere with the quadrature weights of the grid.

        Parameters
        ----------
        ugrid : torch.Tensor
            Real fields on the grid, shape ``(..., nlat, nlon)``.
        dimensionless : bool, optional
            Integrate over the unit sphere instead of the sphere of radius ``radius``, by default False.
        polar_opt : int, optional
            Number of latitude rings to leave out at each pole, by default 0.

        Returns
        -------
        torch.Tensor
            Integrals, shape ``(...)``; in units of the field times m² unless ``dimensionless``.
        """
        # no dlon here: self.quad_weights is the per-point solid angle and already
        # carries the longitudinal factor, per ring
        radius = 1 if dimensionless else self.radius
        quad_weights = self._cast(self.quad_weights, ugrid)
        if polar_opt > 0:
            out = torch.sum(ugrid[..., polar_opt:-polar_opt, :] * quad_weights[polar_opt:-polar_opt] * radius**2, dim=(-2, -1))
        else:
            out = torch.sum(ugrid * quad_weights * radius**2, dim=(-2, -1))
        return out

    def plot_griddata(self, data, fig, cmap="twilight_shifted", vmax=None, vmin=None, projection="3d", title=None, antialiased=False):
        """
        Plot data on the grid. Requires matplotlib, and cartopy for the "3d" and "robinson" projections.

        Parameters
        ----------
        data : torch.Tensor
            Real data on the grid, shape ``(nlat, nlon)``.
        fig : matplotlib.figure.Figure
            Figure to add the plot to as a new subplot.
        cmap : str, optional
            Colormap name, by default "twilight_shifted".
        vmax : float, optional
            Maximum value for color scaling, by default None.
        vmin : float, optional
            Minimum value for color scaling, by default None.
        projection : str, optional
            Map projection, one of "mollweide", "3d" (orthographic) or "robinson", by default "3d".
        title : str, optional
            Plot title, by default None.
        antialiased : bool, optional
            Whether to antialias the mesh, by default False. Ignored by the "mollweide" projection.

        Returns
        -------
        matplotlib.collections.QuadMesh
            The plotted mesh.

        Raises
        ------
        NotImplementedError
            If the projection is not supported.
        """
        import matplotlib.pyplot as plt

        lons = self.lons.squeeze() - torch.pi
        lats = self.lats.squeeze()

        # matplotlib needs host memory, whatever device the solver runs on (CUDA, MPS, ...)
        data = data.detach().cpu()
        lons = lons.cpu()
        lats = lats.cpu()

        Lons, Lats = np.meshgrid(lons, lats)

        if projection == "mollweide":

            # ax = plt.gca(projection=projection)
            ax = fig.add_subplot(projection=projection)
            im = ax.pcolormesh(Lons, Lats, data, cmap=cmap, vmax=vmax, vmin=vmin)
            # ax.set_title("Elevation map of mars")
            ax.grid(True)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            plt.colorbar(im, orientation="horizontal")
            plt.title(title)

        elif projection == "3d":

            import cartopy.crs as ccrs

            proj = ccrs.Orthographic(central_longitude=0.0, central_latitude=25.0)

            # ax = plt.gca(projection=proj, frameon=True)
            ax = fig.add_subplot(projection=proj)
            Lons = Lons * 180 / math.pi
            Lats = Lats * 180 / math.pi

            # contour data over the map.
            im = ax.pcolormesh(Lons, Lats, data, cmap=cmap, transform=ccrs.PlateCarree(), antialiased=antialiased, vmax=vmax, vmin=vmin)
            plt.title(title, y=1.05)

        elif projection == "robinson":

            import cartopy.crs as ccrs

            proj = ccrs.Robinson(central_longitude=0.0)

            # ax = plt.gca(projection=proj, frameon=True)
            ax = fig.add_subplot(projection=proj)
            Lons = Lons * 180 / math.pi
            Lats = Lats * 180 / math.pi

            # contour data over the map.
            im = ax.pcolormesh(Lons, Lats, data, cmap=cmap, transform=ccrs.PlateCarree(), antialiased=antialiased, vmax=vmax, vmin=vmin)
            plt.title(title, y=1.05)

        else:
            raise NotImplementedError

        return im

    def plot_specdata(self, data, fig, **kwargs):
        """
        Plot a field given by its spectral coefficients; see :meth:`plot_griddata`.

        Parameters
        ----------
        data : torch.Tensor
            Complex spectral coefficients, shape ``(lmax, mmax)``.
        fig : matplotlib.figure.Figure
            Figure to add the plot to as a new subplot.
        **kwargs
            Passed on to :meth:`plot_griddata`.

        Returns
        -------
        matplotlib.collections.QuadMesh
            The plotted mesh.
        """
        return self.plot_griddata(self.isht(data), fig, **kwargs)
