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

"""Gaussian random fields on the sphere: :class:`GaussianRandomFieldS2`, isotropic Whittle--Matérn fields sampled through an inverse SHT."""

import torch

from torch_harmonics.grid import GridS2, _rejects_legacy_signature

from .sht import InverseRealSHT, _require_sht_grid


class GaussianRandomFieldS2(torch.nn.Module):
    r"""
    Gaussian random field on the sphere via Karhunen--Loève expansion.

    Samples realisations of a centred, isotropic Gaussian random field on a sphere of radius
    :math:`R` whose covariance operator is :math:`\sigma^2 (\tau^2 - \Delta)^{-\alpha}`, a
    Whittle--Matérn field. Its eigenfunctions are the spherical harmonics, and since the
    Laplacian has the eigenvalues :math:`-l(l+1)/R^2`, the power spectrum is

    .. math::

        C_l = \sigma^2 \left(\frac{l(l+1)}{R^2} + \tau^2\right)^{-\alpha}.

    A sample draws i.i.d. standard-normal complex coefficients, scales those of degree
    :math:`l` by :math:`\sqrt{C_l}` and synthesizes them with an inverse SHT. Its pointwise
    variance, the same everywhere on the sphere, is
    :math:`\sum_l (2l + 1)\, C_l / (4\pi)^2`.

    What the parameters do:

    - ``tau`` sets the **correlation length**, about :math:`1/\tau` (an angle of
      :math:`1/(\tau R)`). Degrees up to about :math:`\tau R` share a flat spectrum, the
      plateau; above it the spectrum decays.
    - ``alpha`` sets the **smoothness**: above the plateau :math:`C_l \propto l^{-2\alpha}`,
      so a larger ``alpha`` leaves less power at small scales. In the continuum the field has
      finite variance only for :math:`\alpha > 1`, and lies in the Sobolev space
      :math:`H^s` for :math:`s < \alpha - 1`.
    - ``sigma`` sets the **amplitude**: the field scales linearly with it. Its default,
      :math:`\tau^{\alpha - 1}`, puts the plateau at :math:`C_l \approx \tau^{-2}` and makes
      the variance independent of ``tau``: about :math:`R^2 / (16\pi^2 (\alpha - 1))` when
      the truncation resolves the plateau, e.g. 0.006 for the defaults on the unit sphere.
    - ``radius`` is the radius :math:`R` of the sphere, in the units of :math:`1/\tau`. It
      only enters through :math:`l(l+1)/R^2`: at a fixed ``tau`` a larger sphere holds more
      correlation lengths, so its samples vary on smaller angular scales.

    Parameters
    ----------
    grid : RegularGridS2 or HealpixGrid
        Descriptor of the grid the field is sampled on. It carries the extents, so
        the longitudinal resolution is whatever the grid says rather than being
        assumed to be twice the latitudinal one. On a
        :class:`~torch_harmonics.healpix.HealpixGrid` the samples are flat,
        ``(N, npix)``. A :class:`~torch_harmonics.radial.SphericalProductGrid` is not
        accepted.
    alpha : float, optional
        Smoothness exponent :math:`\alpha`, see above. Must be > 1 when ``sigma`` is not
        given. Default ``2.0``.
    tau : float, optional
        Inverse correlation length :math:`\tau`, see above. Default ``3.0``.
    sigma : float, optional
        Amplitude :math:`\sigma`. If ``None`` (default), :math:`\tau^{\alpha - 1}`, which
        makes the variance independent of ``tau``, see above.
    radius : float, optional
        Radius :math:`R` of the sphere. Default ``1.0``.
    dtype : torch.dtype, optional
        Floating-point dtype for the spectral amplitudes and internally sampled
        fields. With supplied ``xi``, the output dtype follows type promotion
        between ``xi`` and the field's dtype. Default ``torch.float32``.

    Notes
    -----
    The spectral truncation is the default of the inverse SHT on ``grid`` (see
    :func:`~torch_harmonics.truncate_sht`); there is no ``lmax`` argument, so the sum above
    runs over the degrees the grid resolves. The constant mode :math:`l = 0` is left out, so
    every sample has zero mean over the sphere. Orders :math:`m > 0` are scaled by
    :math:`1/\sqrt{2}`, since each also stands for its conjugate at :math:`-m`, so that the
    field is isotropic.

    Examples
    --------
    >>> import torch
    >>> from torch_harmonics.random_fields import GaussianRandomFieldS2
    >>> import torch_harmonics as th
    >>> grf = GaussianRandomFieldS2(th.as_grid("equiangular", nlat=128, nlon=256), alpha=2.5, tau=5.0)
    >>> samples = grf(4)          # 4 independent realisations
    >>> samples.shape
    torch.Size([4, 128, 256])

    On a HEALPix grid the samples are flat:

    >>> grf = GaussianRandomFieldS2(th.HealpixGrid(nside=16), alpha=2.5, tau=5.0)
    >>> grf(4).shape
    torch.Size([4, 3072])
    """

    @_rejects_legacy_signature(
        'nlat, alpha=2.0, tau=3.0, sigma=None, radius=1.0, grid="equiangular", dtype=torch.float32',
        grid=("nlat", None),
    )
    def __init__(self, grid: GridS2, alpha=2.0, tau=3.0, sigma=None, radius=1.0, dtype=torch.float32):
        super().__init__()

        # the inverse SHT takes a regular grid or a HEALPix grid, and so does this
        self.grid = _require_sht_grid(grid)

        # Default value of sigma if None is given.
        if sigma is None:
            if alpha <= 1.0:
                raise ValueError(f"Alpha must be greater than one, got {alpha}.")
            sigma = tau ** (0.5 * (2 * alpha - 2.0))

        # Inverse SHT
        self.isht = self._inverse_sht(self.grid).to(dtype=dtype)

        lmax = self.isht.lmax
        mmax = self.isht.mmax

        # Square root of the eigenvalues of C. Compute in float64 before
        # casting so float32 intermediates cannot overflow when the final
        # spectral amplitude is still representable.
        sqrt_eig = torch.as_tensor([j * (j + 1) for j in range(lmax)], dtype=torch.float64).view(lmax, 1).repeat(1, mmax)
        sqrt_eig = torch.tril(sigma * (((sqrt_eig / radius**2) + tau**2) ** (-alpha / 2.0)))
        sqrt_eig[0, 0] = 0.0
        # The real inverse SHT drops the imaginary part at m = 0, while a coefficient of order
        # m > 0 also stands for its conjugate at -m. Unit-variance real and imaginary parts would
        # give E|a_lm|^2 = C_l at m = 0 but 2 C_l at m > 0, so the field would not be isotropic.
        sqrt_eig[:, 1:] /= 2.0**0.5
        sqrt_eig = self._local_spectrum(sqrt_eig.to(dtype=dtype).unsqueeze(0)).contiguous()
        self.register_buffer("sqrt_eig", sqrt_eig)

        # Save mean and var of the standard Gaussian.
        # The sampler resolves these buffers after dtype or device conversions.
        mean = torch.as_tensor([0.0]).to(dtype=dtype)
        var = torch.as_tensor([1.0]).to(dtype=dtype)
        self.register_buffer("mean", mean)
        self.register_buffer("var", var)

    def _inverse_sht(self, grid: GridS2) -> torch.nn.Module:
        """The inverse SHT the samples are synthesized with, in the 4π normalization."""
        return InverseRealSHT(grid, norm="unnorm")

    def _local_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        """The part of the spectrum ``(..., lmax, mmax)`` the inverse SHT takes: all of it."""
        return x

    def _draw(self, N: int) -> torch.Tensor:
        """``N`` sets of standard complex Gaussian coefficients ``(N, lmax, mmax)``."""
        xi = self.gaussian_noise.sample(torch.Size((N, self.isht.lmax, self.isht.mmax, 2))).squeeze(-1)
        return torch.view_as_complex(xi)

    @property
    def gaussian_noise(self):
        # Module conversions, including those on a parent, can replace buffers.
        # Resolve the distribution from the current tensors instead of caching it.
        return torch.distributions.normal.Normal(self.mean, self.var)

    def forward(self, N, xi=None):
        """
        Draw samples of the random field.

        Parameters
        ----------
        N : int
            Number of samples to draw. Ignored when ``xi`` is given.
        xi : torch.Tensor, optional
            Complex spectral noise of shape ``(N, lmax, mmax)``, ``lmax`` and ``mmax`` those of
            ``self.isht``, with independent standard-normal real and imaginary parts, to make
            the sampling reproducible. If ``None`` (default), it is drawn here in the module's
            dtype.

        Returns
        -------
        torch.Tensor
            Real samples of shape ``(N, *grid.shape)``: ``(N, nlat, nlon)`` on a regular grid,
            ``(N, npix)`` on HEALPix.
        """

        # Sample Gaussian noise.
        if xi is None:
            xi = self._draw(N)

        # Karhunen-Loeve expansion.
        u = self.isht(self._local_spectrum(xi) * self.sqrt_eig)

        return u
