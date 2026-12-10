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

import numpy as np
import torch
import torch.nn as nn

import torch_harmonics as th
from torch_harmonics.grid import _rejects_legacy_signature, require_regular_grid
from torch_harmonics.utils import recast_buffers_for


class SphereSolver(nn.Module):
    """
    Spectral solver for reaction-diffusion equations on the sphere.

    :meth:`dudtspec` gives the right-hand side of one of the following PDEs, in spectral space:

    - Allen-Cahn equation, ``du/dt = coeff * lap(u) + u - u**3``, for a real field ``u``
    - Complex Ginzburg-Landau equation, ``du/dt = u + (1 + 2i) * (coeff * lap(u) - |u|**2 u)``,
      for a complex field ``u``

    The complex Ginzburg-Landau state stores separate one-sided SHT spectra for
    the real and imaginary components in a length-two axis before the spectral
    axes. Use :meth:`grid2spec` on a complex field or :meth:`randspec` with
    ``complex_field=True`` to initialize it.

    The solver provides no time stepping; ``dt`` is stored as the attribute ``dt`` for the caller.

    Parameters
    ----------
    grid : RegularGridS2
        Grid the fields are sampled on, e.g. ``as_grid("equiangular", nlat=256, nlon=512)``.
        Its quadrature must support an SHT, so ``"equiangular"``, ``"fejer1"``,
        ``"legendre-gauss"`` or ``"lobatto"``.
    dt : float
        Time step size, stored for the caller.
    lmax : int, optional
        Number of spherical harmonic degrees, by default None, which uses the default of
        :class:`~torch_harmonics.RealSHT` for the grid.
    mmax : int, optional
        Number of spherical harmonic orders, by default None, which uses the default of
        :class:`~torch_harmonics.RealSHT` for the grid.
    radius : float, optional
        Radius of the sphere, which scales the Laplacian, by default 1.0.
    coeff : float, optional
        Diffusion coefficient multiplying the Laplacian, by default 0.001.
    """

    @_rejects_legacy_signature(
        'nlat, nlon, dt, lmax=None, mmax=None, grid="equiangular", radius=1.0, coeff=0.001',
        grid=("nlat", "nlon"),
    )
    def __init__(self, grid, dt, lmax=None, mmax=None, radius=1.0, coeff=0.001):
        super().__init__()

        # time stepping param
        self.dt = dt

        # grid parameters
        self.grid = require_regular_grid(grid)
        self.nlat, self.nlon = self.grid.shape

        # physical constants
        self.register_buffer("radius", torch.as_tensor(radius, dtype=torch.float64))
        self.register_buffer("coeff", torch.as_tensor(coeff, dtype=torch.float64))

        # SHT
        self.sht = th.RealSHT(self.grid, lmax=lmax, mmax=mmax, csphase=False)
        self.isht = th.InverseRealSHT(self.grid, lmax=lmax, mmax=mmax, csphase=False)

        # grid points, ordered north to south like the layout the transforms use
        lats = self.grid.lats
        lons = self.grid.lons()

        self.lmax = self.sht.lmax
        self.mmax = self.sht.mmax

        l = torch.arange(0, self.lmax, dtype=torch.float64).reshape(self.lmax, 1)
        l = l.expand(self.lmax, self.mmax)
        # the laplace operator acting on the coefficients is given by l (l + 1)
        lap = -l * (l + 1) / self.radius**2
        invlap = -self.radius**2 / l / (l + 1)
        invlap[0] = 0.0

        # register all
        self.register_buffer("lats", lats)
        self.register_buffer("lons", lons)
        self.register_buffer("l", l)
        self.register_buffer("lap", lap)
        self.register_buffer("invlap", invlap)

    def _apply(self, fn, recurse=True):
        # float64 buffers cannot move to MPS; see recast_buffers_for
        recast_buffers_for(self, fn)
        return super()._apply(fn, recurse)

    @staticmethod
    def _cast(buf, like):
        """A float64 buffer cast to the precision of ``like``, real or complex, which the computation runs in."""
        return buf.to(torch.promote_types(like.real.dtype, torch.float32))

    def grid2spec(self, u):
        """
        Convert spatial data to spectral coefficients.

        A complex field is split into its real and imaginary parts, which are transformed separately.

        Parameters
        ----------
        u : torch.Tensor
            Field on the grid, shape ``(..., nlat, nlon)``, real or complex.

        Returns
        -------
        torch.Tensor
            Complex spectral coefficients, shape ``(..., lmax, mmax)`` for a real field and
            ``(..., 2, lmax, mmax)`` (real part, imaginary part) for a complex one.
        """
        if u.is_complex():
            u = torch.stack((u.real, u.imag), dim=-3)
        return self.sht(u)

    def spec2grid(self, uspec, *, complex_field=False):
        """
        Convert spectral coefficients to spatial data.

        Parameters
        ----------
        uspec : torch.Tensor
            Complex spectral coefficients, shape ``(..., lmax, mmax)``, or ``(..., 2, lmax, mmax)``
            if ``complex_field``.
        complex_field : bool, optional
            Whether ``uspec`` holds the spectra of the real and imaginary parts of a complex
            field along dim -3, which are combined into one complex field, by default False.

        Returns
        -------
        torch.Tensor
            Field on the grid, shape ``(..., nlat, nlon)``; complex if ``complex_field``, real otherwise.

        Raises
        ------
        ValueError
            If ``complex_field`` and dim -3 of ``uspec`` is not of size 2.
        """
        if complex_field:
            if uspec.ndim < 3 or uspec.shape[-3] != 2:
                raise ValueError("A complex field requires separate real and imaginary spectra along the axis before the spectral axes.")
            real, imag = self.isht(uspec).unbind(dim=-3)
            return torch.complex(real, imag)
        return self.isht(uspec)

    def dudtspec(self, uspec, pde="allen-cahn"):
        """
        Compute the time derivative of the spectral coefficients for one of the supported PDEs.

        Parameters
        ----------
        uspec : torch.Tensor
            Complex spectral coefficients of the state, shape ``(..., lmax, mmax)`` for
            ``"allen-cahn"``, ``(..., 2, lmax, mmax)`` (real part, imaginary part) for ``"ginzburg-landau"``.
        pde : str, optional
            The PDE, ``"allen-cahn"`` or ``"ginzburg-landau"``, by default ``"allen-cahn"``.

        Returns
        -------
        torch.Tensor
            Time derivative of the spectral coefficients, same shape as ``uspec``.

        Raises
        ------
        NotImplementedError
            If ``pde`` is not supported.
        """

        if pde == "allen-cahn":
            ugrid = self.spec2grid(uspec)
            u3spec = self.grid2spec(ugrid**3)
            dudtspec = self.coeff * self._cast(self.lap, uspec) * uspec + uspec - u3spec
        elif pde == "ginzburg-landau":
            ugrid = self.spec2grid(uspec, complex_field=True)
            nonlinear = self.grid2spec(ugrid.abs().square() * ugrid)
            laplacian = self._cast(self.lap, uspec) * uspec
            real, imag = (self.coeff * laplacian - nonlinear).unbind(dim=-3)
            # Apply 1 + 2i to the physical field by mixing its component spectra.
            dudtspec = uspec + torch.stack((real - 2.0 * imag, imag + 2.0 * real), dim=-3)
        else:
            raise NotImplementedError(f"PDE type {pde} not implemented")

        return dudtspec

    def randspec(self, *, complex_field=False):
        """
        Generate random spectral coefficients for a real or complex field on the sphere.

        Every coefficient is drawn from a standard complex normal distribution and divided
        by ``4 pi``, including those with order above degree, which the inverse SHT ignores.

        Parameters
        ----------
        complex_field : bool, optional
            Whether to generate the spectra of the real and imaginary parts of a complex field, by default False.

        Returns
        -------
        torch.Tensor
            Spectral coefficients of shape ``(lmax, mmax)``, or ``(2, lmax, mmax)`` if
            ``complex_field``; complex128 unless the solver's buffers are float32, then complex64.
        """
        ctype = torch.complex128 if self.lap.dtype == torch.float64 else torch.complex64
        shape = (2, *self.lap.shape) if complex_field else self.lap.shape
        return torch.randn(shape, device=self.lap.device, dtype=ctype) / 4 / torch.pi

    def plot_griddata(self, data, fig, cmap="twilight_shifted", vmax=None, vmin=None, projection="3d", title=None, antialiased=False):
        """
        Plot data on the sphere grid. Requires cartopy for 3d plots.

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
            Map projection, "mollweide" or "3d" (orthographic), by default "3d".
        title : str, optional
            Plot title, by default None.
        antialiased : bool, optional
            Whether to antialias the mesh, by default False. Ignored by the "mollweide" projection.

        Returns
        -------
        matplotlib.collections.QuadMesh
            The plotted image object

        Raises
        ------
        NotImplementedError
            If projection type is not supported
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

        else:
            raise NotImplementedError(f"Projection {projection} not implemented")

        return im

    def plot_specdata(self, data, fig, *, complex_field=False, **kwargs):
        """
        Plot the real part of a field given by its spectral coefficients; see :meth:`plot_griddata`.

        Parameters
        ----------
        data : torch.Tensor
            Complex spectral coefficients, shape ``(lmax, mmax)``, or ``(2, lmax, mmax)`` if ``complex_field``.
        fig : matplotlib.figure.Figure
            Figure to add the plot to as a new subplot.
        complex_field : bool, optional
            Whether ``data`` holds the spectra of the real and imaginary parts of a complex field, by default False.
        **kwargs
            Passed on to :meth:`plot_griddata`.

        Returns
        -------
        matplotlib.collections.QuadMesh
            The plotted mesh.
        """
        ugrid = self.spec2grid(data, complex_field=complex_field)
        return self.plot_griddata(ugrid.real, fig, **kwargs)
