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

import torch
import torch.nn as nn

import torch_harmonics as th
from torch_harmonics.grid import require_regular_grid
from torch_harmonics.radial import RadialGrid, SphericalProductGrid
from torch_harmonics.utils import recast_buffers_for


class GreensOperator(nn.Module):
    """
    Exact per-degree Green's operator for the radial Poisson equation.

    Solves the radial ODE that ``lap u = f`` reduces to under a spherical harmonic transform,
    with ``u -> 0`` at infinity and, on the exterior domain, ``u = 0`` at ``r = R``, by
    applying the Green's kernel integrated with the radial volume weights.

    Parameters
    ----------
    radial : RadialGrid
        Radial grid on the half-line (0, inf) or on the exterior domain [R, inf), whose
        nodes and volume weights r^2 dr discretize the radial integral.
    lmax : int
        Number of spherical harmonic degrees.

    Raises
    ------
    NotImplementedError
        If the radial grid is on neither the half-line nor the exterior domain.

    References
    ----------
    .. [1] J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley, 1999, Sec. 3.9
    .. [2] R. Fitzpatrick, *Classical Electromagnetism*, lecture notes,
       https://farside.ph.utexas.edu/teaching/jk1/Electromagnetism/node31.html
    """

    def __init__(self, radial: RadialGrid, lmax: int):
        super().__init__()

        if radial.domain not in ("half-line", "exterior"):
            raise NotImplementedError(f"the Green's operator is implemented on the half-line and the exterior domain, got a {radial.domain} ({radial!r})")

        self.lmax = lmax
        self.domain = radial.domain
        self.inner_radius = radial.r_inner if self.domain == "exterior" else None

        green = self._assemble(torch.log(radial.r), radial.volume_weights)

        self.register_buffer("green", green)

    def _apply(self, fn, recurse=True):
        # float64 buffers cannot move to MPS; see recast_buffers_for
        recast_buffers_for(self, fn)
        return super()._apply(fn, recurse)

    def _assemble(self, logr: torch.Tensor, quad: torch.Tensor) -> torch.Tensor:
        """Green's kernel of shape (lmax, nr, nr), assembled in log space."""

        # radial nodes broadcast against each other, shapes (nr, 1) and (1, nr)
        logrk = logr.unsqueeze(-1)
        logrj = logr.unsqueeze(0)
        loglo = torch.minimum(logrk, logrj)
        loghi = torch.maximum(logrk, logrj)

        # degrees, shape (lmax, 1, 1)
        l = torch.arange(0, self.lmax, dtype=logr.dtype, device=logr.device).reshape(-1, 1, 1)

        core = torch.exp(l * loglo - (l + 1) * loghi)
        if self.domain == "exterior":
            core = core - torch.exp((2 * l + 1) * math.log(self.inner_radius) - (l + 1) * (loglo + loghi))

        return -core * quad.reshape(1, 1, -1) / (2 * l + 1)

    def forward(self, fspec: torch.Tensor) -> torch.Tensor:
        """
        Solve ``lap u = f`` in spectral space.

        Parameters
        ----------
        fspec : torch.Tensor
            Complex spectral coefficients of the source, shape ``(..., nr, lmax, mmax)``.

        Returns
        -------
        torch.Tensor
            Complex spectral coefficients of the solution, shape ``(..., nr, lmax, mmax)``,
            computed in the precision of ``fspec``.
        """

        # apply the operator in the precision of the input. the kernel is assembled and kept
        # in float64 because it is built from exponentials over several decades in r, and
        # cast at use, so the caller decides what the solve runs in -- RadialPoissonDataset
        # solves float32 sources. einsum also rejects mixed dtypes outright
        green = self.green.to(fspec.real.dtype)

        return torch.complex(
            torch.einsum("lkj,...jlm->...klm", green, fspec.real),
            torch.einsum("lkj,...jlm->...klm", green, fspec.imag),
        )


class RadialPoissonSolver(nn.Module):
    """
    Poisson solver on (0, inf) x S2 or [R, inf) x S2.

    Solves lap u = f subject to u -> 0 at infinity, using an exact per-degree Green's
    operator in the radial direction and a spherical harmonic transform in the angular
    directions.

    Parameters
    ----------
    grid : SphericalProductGrid
        Grid the fields live on, of shape (nr, nlat, nlon): a regular angular grid times a
        radial grid on the half-line (0, inf) or on the exterior domain [R, inf), e.g.
        ``SphericalProductGrid(as_grid("legendre-gauss", nlat=64, nlon=128), GeometricRadialGrid(256, 1e-1, 1e3))``.
        On the exterior domain R is the radial grid's ``r_inner``, and the solution also
        vanishes at r = R.
    lmax : int, optional
        Number of spherical harmonic degrees, by default None, which uses the default of
        :class:`~torch_harmonics.RealSHT` for the angular grid.
    mmax : int, optional
        Number of spherical harmonic orders, by default None, which uses the default of
        :class:`~torch_harmonics.RealSHT` for the angular grid.

    Raises
    ------
    TypeError
        If ``grid`` is not a :class:`~torch_harmonics.radial.SphericalProductGrid`.

    Notes
    -----
    The solver keeps its buffers in float64, since the Green's kernel spans several decades
    in r, and casts them at use: ``solve`` runs in the precision of its input, and the
    sources are generated in the dtype they are asked for. Moved to a device without
    float64, such as MPS, the buffers are downcast to float32.

    Casting the solver itself, e.g. with ``.float()``, still works and saves the casts at
    use: with the buffers and the source in the same precision they are no-ops, and the
    solve gives the same result. The sources are then generated in the solver's precision,
    though, so a float32 source is no longer the float64 draw rounded, and a float64 source
    asked of a float32 solver is only float32-accurate. Keep an uncast solver for a float64
    reference.
    """

    # new in v1.0.0rc1, so there is no signature before the grid descriptors to reject
    _legacy_signature_exempt = "new in v1.0.0rc1"

    def __init__(self, grid, lmax=None, mmax=None):
        super().__init__()

        if not isinstance(grid, SphericalProductGrid):
            raise TypeError(f"grid must be a SphericalProductGrid of an angular and a radial grid, got {grid!r}")
        require_regular_grid(grid.angular, "grid.angular")

        # grid parameters
        self.grid = grid
        self.nr, self.nlat, self.nlon = grid.shape
        self.domain = grid.radial.domain
        self.inner_radius = grid.radial.r_inner if self.domain == "exterior" else None

        # SHT, acting on every radial node alike
        self.sht = th.RealSHT(grid, lmax=lmax, mmax=mmax, csphase=False)
        self.isht = th.InverseRealSHT(grid, lmax=lmax, mmax=mmax, csphase=False)

        self.lmax = self.sht.lmax
        self.mmax = self.sht.mmax

        # exact radial Green's operator
        self.operator = GreensOperator(grid.radial, self.lmax)

        # compute gridpoints. x is the coordinate the radial nodes are uniform in for a
        # geometric grid, log(r) on the half-line and log(r - R) on the exterior domain
        lats = grid.angular.lats
        lons = grid.angular.lons()
        r = grid.radial.r
        w = grid.radial.quad_weights
        x = torch.log(r - grid.radial.r_inner)

        # register all
        self.register_buffer("lats", lats)
        self.register_buffer("lons", lons)
        self.register_buffer("x", x)
        self.register_buffer("r", r)
        self.register_buffer("w", w)

    def _apply(self, fn, recurse=True):
        # float64 buffers cannot move to MPS; see recast_buffers_for
        recast_buffers_for(self, fn)
        return super()._apply(fn, recurse)

    def grid2spec(self, ugrid):
        """
        Convert spatial data to spectral coefficients, on every radial node alike.

        Parameters
        ----------
        ugrid : torch.Tensor
            Real field on the grid, shape ``(..., nr, nlat, nlon)``.

        Returns
        -------
        torch.Tensor
            Complex spectral coefficients, shape ``(..., nr, lmax, mmax)``.
        """
        return self.sht(ugrid)

    def spec2grid(self, uspec):
        """
        Convert spectral coefficients to spatial data, on every radial node alike.

        Parameters
        ----------
        uspec : torch.Tensor
            Complex spectral coefficients, shape ``(..., nr, lmax, mmax)``.

        Returns
        -------
        torch.Tensor
            Real field on the grid, shape ``(..., nr, nlat, nlon)``.
        """
        return self.isht(uspec)

    def solve(self, f: torch.Tensor) -> torch.Tensor:
        """
        Solve the Poisson equation ``lap u = f`` on the grid.

        Parameters
        ----------
        f : torch.Tensor
            Real source on the grid, shape ``(..., nr, nlat, nlon)``.

        Returns
        -------
        torch.Tensor
            Real solution ``u`` on the grid, same shape as ``f``, computed in the precision of ``f``.
        """
        return self.spec2grid(self.operator(self.grid2spec(f)))

    def _random_angular_spec(self, shape, l_src=8) -> torch.Tensor:
        """Random band-limited complex coefficients of a real field on the sphere."""

        lsrc = min(l_src + 1, self.lmax)
        msrc = min(lsrc, self.mmax)

        ctype = torch.complex128 if self.r.dtype == torch.float64 else torch.complex64
        aspec = torch.zeros(*shape, self.lmax, self.mmax, dtype=ctype, device=self.r.device)
        scale = math.sqrt(4.0 * math.pi / lsrc / (lsrc + 1))
        aspec[..., :lsrc, :msrc] = scale * torch.randn_like(aspec[..., :lsrc, :msrc])

        aspec = torch.tril(aspec)
        aspec[..., 0].imag.zero_()

        return aspec

    def ball_source(self, radius=1.0, value=1.0, dtype=None) -> torch.Tensor:
        """
        Source that is constant on the radial nodes ``r <= radius`` and zero elsewhere.

        On the half-line this is a ball centered at the origin, on the exterior domain a shell
        between R and ``radius``.

        Parameters
        ----------
        radius : float, optional
            Outer radius of the support, in the units of the radial grid, by default 1.0.
        value : float, optional
            Value of the source on its support, by default 1.0.
        dtype : torch.dtype, optional
            Dtype of the source, by default None, which uses ``torch.get_default_dtype()``.

        Returns
        -------
        torch.Tensor
            Source on the grid, shape ``(nr, nlat, nlon)``.
        """
        dtype = torch.get_default_dtype() if dtype is None else dtype
        f = torch.zeros(self.nr, self.nlat, self.nlon, dtype=dtype, device=self.r.device)
        f[self.r <= radius] = value
        return f

    def random_bump_source(self, nblobs=4, l_src=8, margin=0.05, width=(0.03, 0.10), dtype=None) -> torch.Tensor:
        """
        Random multi-scale source.

        A sum of ``nblobs`` terms, each a smooth compactly supported radial bump in
        ``x = log(r)`` on the half-line, or ``x = log(r - R)`` on the exterior domain, times a
        random angular field band-limited to degrees up to ``l_src``. Bump centers and half
        widths are drawn uniformly at random.

        The source is generated in the precision of the solver's buffers and returned in
        ``dtype``, so the same draw gives the same source in any precision, rounded.

        Parameters
        ----------
        nblobs : int, optional
            Number of bumps, by default 4.
        l_src : int, optional
            Maximum degree of the angular fields, by default 8; capped at ``lmax - 1``.
        margin : float, optional
            Fraction of the range of ``x`` at either end that the bumps stay clear of, by default 0.05.
        width : tuple of float, optional
            Minimum and maximum half width of the bumps as fractions of the range of ``x``, by default (0.03, 0.10).
        dtype : torch.dtype, optional
            Dtype of the source, by default None, which uses ``torch.get_default_dtype()``.

        Returns
        -------
        torch.Tensor
            Real source on the grid, shape ``(nr, nlat, nlon)``.

        Raises
        ------
        ValueError
            If the radial grid has a gap in ``x`` wide enough to hold a bump of the minimum width without a node.
        """

        dtype = torch.get_default_dtype() if dtype is None else dtype
        device = self.r.device
        work_dtype = self.r.dtype

        # range of source support
        x = self.x
        span = (x[-1] - x[0]).item()
        xlo = x[0].item() + margin * span
        xhi = x[-1].item() - margin * span

        # every blob must contain a node, or a sample can vanish on the grid and normalizing
        # it divides by zero. A blob is an open interval in x at least 2 * min_half wide, so
        # that holds exactly when no gap between neighbouring nodes is as wide
        min_half = min(width[0] * span, 0.5 * (xhi - xlo))
        gap = (x[1:] - x[:-1]).max().item()
        if gap >= 2 * min_half:
            raise ValueError(
                f"the radial grid is too coarse for bumps of half width {width[0]} of the log-radial range: its widest gap, "
                f"{gap / span:.3g} of the range, can hold a bump without a node. Use more radial nodes or a larger width[0]."
            )

        # random half width of blobs
        half = width[0] * span + (width[1] - width[0]) * span * torch.rand(nblobs, dtype=work_dtype, device=device)
        half = torch.clamp(half, max=0.5 * (xhi - xlo))
        # random centers of blobs
        centers = xlo + half + (xhi - xlo - 2 * half) * torch.rand(nblobs, dtype=work_dtype, device=device)

        # dim random angular center towards blob boundary, shape (nblobs, nr)
        t = (x.unsqueeze(0) - centers.unsqueeze(-1)) / half.unsqueeze(-1)
        inside = t.abs() < 1.0
        radial = torch.zeros_like(t)
        radial[inside] = torch.exp(1.0 - 1.0 / (1.0 - t[inside] ** 2))

        # one angular field per blob, combined with its radial profile before the inverse
        # transform, which is linear, so the transform runs once over the radial nodes
        aspec = self._random_angular_spec((nblobs,), l_src=l_src)
        fspec = torch.einsum("blm,bk->klm", aspec, radial.to(aspec.dtype))

        return self.spec2grid(fspec).to(dtype)

    def plot_sphere(self, data, ax, title="", cmap=None, vmin=None, vmax=None, projection="mollweide", colorbar=True):
        """
        Plot one radial level of a grid field on the sphere. Requires matplotlib.

        Parameters
        ----------
        data : torch.Tensor
            Real data on the angular grid, shape ``(nlat, nlon)``.
        ax : matplotlib.axes.Axes
            Axes to plot into, created with the matching projection, e.g. ``projection="mollweide"``.
        title : str, optional
            Axes title, by default "".
        cmap : str, optional
            Colormap name, by default None (the matplotlib default).
        vmin : float, optional
            Minimum value for color scaling, by default None.
        vmax : float, optional
            Maximum value for color scaling, by default None.
        projection : str, optional
            Map projection; only "mollweide" is supported, by default "mollweide".
        colorbar : bool, optional
            Whether to add a horizontal colorbar, by default True.

        Returns
        -------
        matplotlib.collections.QuadMesh
            The plotted mesh.

        Raises
        ------
        ValueError
            If ``data`` is not 2D.
        NotImplementedError
            If the projection is not supported.
        """

        import matplotlib.pyplot as plt
        import numpy as np

        if data.ndim != 2:
            raise ValueError(f"data must be 2D (nlat, nlon), got {tuple(data.shape)}")

        data = data.detach().cpu()
        lons = self.lons.cpu() - torch.pi
        lats = self.lats.cpu()

        if projection == "mollweide":
            Lons, Lats = np.meshgrid(lons, lats, indexing="ij")
            im = ax.pcolormesh(Lons, Lats, data.T, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.grid(True, alpha=0.3)
        else:
            raise NotImplementedError(f"projection {projection!r} not implemented")

        if colorbar:
            plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.05, shrink=0.8)
        ax.set_title(title)
        return im

    def plot_meridional(self, data, ax, ilon=0, title="", cmap=None, vmin=None, vmax=None, projection="log", colorbar=True, rmax=None):
        """
        Plot a meridional slice of a grid field. Requires matplotlib.

        Parameters
        ----------
        data : torch.Tensor
            Real data on the grid, shape ``(nr, nlat, nlon)``.
        ax : matplotlib.axes.Axes
            Axes to plot into.
        ilon : int, optional
            Longitude index of the meridian, by default 0. The "polar" projection adds the
            antipodal meridian at ``(ilon + nlon // 2) % nlon``.
        title : str, optional
            Axes title, by default "".
        cmap : str, optional
            Colormap name, by default None (the matplotlib default).
        vmin : float, optional
            Minimum value for color scaling, by default None.
        vmax : float, optional
            Maximum value for color scaling, by default None.
        projection : str, optional
            ``"log"`` for latitude against radius on a logarithmic axis (``(r - R) / R`` on the
            exterior domain), or ``"polar"`` for the full meridional plane in Cartesian
            coordinates with the north pole at the top, by default "log".
        colorbar : bool, optional
            Whether to add a colorbar, by default True.
        rmax : float, optional
            Largest radius to plot, by default None (all radial nodes).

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
        import numpy as np

        data = data.detach().cpu()
        r = self.r.cpu()
        if rmax is not None:
            r, data = r[r <= rmax], data[r <= rmax]

        lats = self.lats.cpu()

        if projection == "polar":
            # the far side of the plane is the antipodal meridian, at angle 2 pi - colat
            colat = 0.5 * torch.pi - lats
            iopp = (ilon + self.nlon // 2) % self.nlon
            ang = torch.cat([colat, 2 * torch.pi - colat])
            slab = torch.cat([data[:, :, ilon], data[:, :, iopp]], dim=1)

            order = torch.argsort(ang)
            ang, slab = ang[order], slab[:, order]

            # repeat the first column one turn later, so the seam over the pole closes
            ang = torch.cat([ang, ang[:1] + 2 * torch.pi])
            slab = torch.cat([slab, slab[:, :1]], dim=1)

            # angle measured from the vertical, so the pole ends up at the top
            rr, aa = np.meshgrid(r, ang, indexing="ij")
            im = ax.pcolormesh(rr * np.sin(aa), rr * np.cos(aa), slab, cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud")

            # stroke the walls; the inner one is R itself, which is never a grid node
            t = np.linspace(0.0, 2 * np.pi, 361)
            for radius in [self.inner_radius, r[-1]] if self.domain == "exterior" else [r[-1]]:
                ax.plot(radius * np.sin(t), radius * np.cos(t), c="k", lw=0.8)

            ax.set_aspect("equal")
            ax.set_axis_off()
        elif projection == "log":
            if self.domain == "exterior":
                x, label = (r - self.inner_radius) / self.inner_radius, r"$\rho/R$"
            else:
                x, label = r, "$r$"

            im = ax.pcolormesh(x, lats, data[:, :, ilon].T, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xscale("log")
            ax.set_xlabel(label)
            ax.set_ylabel("latitude")
        else:
            raise NotImplementedError(f"projection {projection!r} not implemented")

        if colorbar:
            plt.colorbar(im, ax=ax)
        ax.set_title(title)
        return im
