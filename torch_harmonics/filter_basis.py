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

"""Filter bases for DISCO convolutions.

The :class:`FilterBasis` interface and the piecewise-linear, harmonic, Zernike and
Fourier--Bessel bases on the disk, created by :func:`get_filter_basis`.
"""

import abc
import math
from typing import Optional, Tuple, Union

# numpy is always available as a transitive dependency of torch
import numpy as np
import torch

from torch_harmonics.cache import lru_cache

# scipy is only required for FourierBesselFilterBasis, which needs Bessel functions.
# Import lazily at module load so plain users who don't need that basis aren't forced
# to install scipy; availability is checked in FourierBesselFilterBasis.__init__.
try:
    from scipy.special import jn as _scipy_jn
    from scipy.special import jn_zeros as _scipy_jn_zeros

    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False


def _circle_dist(x1: torch.Tensor, x2: torch.Tensor):
    return torch.minimum(torch.abs(x1 - x2), torch.abs(2 * math.pi - torch.abs(x1 - x2)))


class FilterBasis(metaclass=abc.ABCMeta):
    """Abstract base class for a filter basis"""

    def __init__(
        self,
        kernel_shape: Union[int, Tuple[int], Tuple[int, int]],
    ):

        self.kernel_shape = kernel_shape
        # subclasses that L2-normalize their basis (e.g. HarmonicFilterBasis) populate this in __init__
        # after super().__init__(). While None, compute_support_vals should skip the L2 division — this
        # is what allows compute_l2_norms() to call compute_support_vals() during initial norm computation.
        self._l2_norms = None

    def __repr__(self):
        class_name = self.__class__.__name__
        if hasattr(self, "extra_repr"):
            extra = self.extra_repr()
            return f"{class_name}({extra})"
        else:
            return f"{class_name}()"

    def extra_repr(self):
        return f"kernel_shape={self.kernel_shape}"

    def _identity(self) -> tuple:
        """
        Everything that determines the basis functions, as a hashable tuple.

        Equality and hashing go by it, so two bases built alike are interchangeable -- in
        particular as part of the key under which DISCO layers share psi. A subclass whose
        constructor takes more than the kernel shape extends it.
        """
        shape = self.kernel_shape
        return (type(self), tuple(shape) if isinstance(shape, (list, tuple)) else shape)

    def __eq__(self, other):
        if not isinstance(other, FilterBasis):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self):
        return hash(self._identity())

    @property
    @abc.abstractmethod
    def kernel_size(self):
        """Number of basis functions, the length of the kernel axis of :meth:`compute_support_vals`."""

        raise NotImplementedError

    @property
    @abc.abstractmethod
    def isotropic_mask(self):
        """Return a list of bools of length kernel_size.
        True for isotropic (axisymmetric / m=0) basis functions,
        False for anisotropic (directional / m!=0) ones."""

        raise NotImplementedError

    @abc.abstractmethod
    def compute_support_vals(self, r: torch.Tensor, phi: torch.Tensor, r_cutoff: float):
        """
        Return the nonzero basis values at the given polar coordinates on the disk.

        Parameters
        ----------
        r : torch.Tensor
            Radial distances from the disk center, a 2D tensor of positions.
        phi : torch.Tensor
            Azimuthal angles in radians, same shape as ``r``.
        r_cutoff : float
            Radius of the disk; positions with ``r > r_cutoff`` are outside the support.

        Returns
        -------
        iidx : torch.Tensor
            ``int64``, shape ``(nnz, 3)``, columns ``(kernel_idx, row, col)``, with
            ``kernel_idx < kernel_size`` and ``(row, col)`` indexing ``r``.
        vals : torch.Tensor
            Basis values, shape ``(nnz,)``, in the dtype of ``r``.
        """

        raise NotImplementedError

    def compute_l2_norms(self, r_cutoff: float = 1.0, nr: int = 50, nphi: int = 200) -> torch.Tensor:
        """Numerically compute the L2 norm of each basis function on the disk of radius r_cutoff.

        Evaluated in fp64 so the returned norms are precision-faithful for fp64 callers.
        """
        # open interval in phi to avoid double-counting the periodic endpoint
        dphi = 2 * math.pi / nphi
        phi = torch.arange(nphi, dtype=torch.float64) * dphi
        # midpoint rule in r: matches the open-interval phi convention,
        # avoids the closed-grid area bias, and gives O(h^2) convergence
        dr = r_cutoff / nr
        r = (torch.arange(nr, dtype=torch.float64) + 0.5) * dr
        r, phi = torch.meshgrid(r, phi, indexing="ij")

        iidx, vals = self.compute_support_vals(r, phi, r_cutoff=r_cutoff)
        # Indices come from compute_support_vals and are valid by construction.
        # Skip the sparse-invariant pass and silence the implicit-default
        # UserWarning PyTorch emits when neither enable=True nor enable=False
        # is chosen explicitly.
        with torch.sparse.check_sparse_tensor_invariants(enable=False):
            psi = torch.sparse_coo_tensor(iidx.t(), vals, size=(self.kernel_size, nr, nphi)).to_dense()

        norms_sq = (psi**2 * r.unsqueeze(0) * dr * dphi).sum(dim=(-2, -1))
        return norms_sq.sqrt()

    def get_init_factors(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Return per-basis scaling factors for initializing DISCO convolution weights.

        Multiplies the random initialization element-wise along the basis dimension, so a
        subclass can adapt the initialization to its basis (e.g. compensate for its L2
        norms). Returns a tensor of shape ``(kernel_size,)``; the default is
        ``1 / sqrt(kernel_size)`` for every basis function.
        """
        return torch.ones(self.kernel_size, device=device, dtype=torch.float32) / math.sqrt(self.kernel_size)


@lru_cache(typed=True, copy=False)
def get_filter_basis(kernel_shape: Union[int, Tuple[int], Tuple[int, int]], basis_type: str) -> FilterBasis:
    r"""
    Create a filter basis for DISCO convolutions.

    Returns the appropriate :class:`FilterBasis` subclass for the given
    ``basis_type``.  The result is cached so that repeated calls with the
    same arguments return the same object.

    See the :ref:`disco-filter-basis` section of the user guide for
    visualisations of each basis type.

    Parameters
    ----------
    kernel_shape : int or tuple of int
        Shape parameter controlling the number of basis functions.
        For ``"piecewise linear"``, ``"harmonic"``, and ``"fourier-bessel"``
        this is ``(n_radial, n_angular)``; for ``"zernike"`` it is a single
        integer ``n_max``.
    basis_type : str
        One of ``"piecewise linear"``, ``"harmonic"``, ``"zernike"``, or
        ``"fourier-bessel"``.

    Returns
    -------
    FilterBasis
        The instantiated filter basis.

    Examples
    --------
    >>> from torch_harmonics.filter_basis import get_filter_basis
    >>> fb = get_filter_basis((5, 4), "piecewise linear")
    >>> fb.kernel_size  # (n_radial // 2) * n_angular + n_radial % 2
    9
    """

    if basis_type == "piecewise linear":
        return PiecewiseLinearFilterBasis(kernel_shape=kernel_shape)
    elif basis_type == "harmonic":
        return HarmonicFilterBasis(kernel_shape=kernel_shape)
    elif basis_type == "zernike":
        return ZernikeFilterBasis(kernel_shape=kernel_shape)
    elif basis_type == "fourier-bessel":
        return FourierBesselFilterBasis(kernel_shape=kernel_shape)
    elif basis_type == "morlet":
        raise ValueError(
            "basis_type='morlet' was removed in v1.0.0; use 'harmonic', its L2-normalized form. The unnormalized basis "
            "'morlet' gave is HarmonicFilterBasis(kernel_shape, normalize=False), which the layers do not take."
        )
    else:
        raise ValueError(f"Unknown basis_type {basis_type}")


class PiecewiseLinearFilterBasis(FilterBasis):
    """
    Tensor-product basis on a disk constructed from piecewise linear basis functions.

    Hat functions in radius, times hat functions in azimuth when ``n_angular > 1``.

    Parameters
    ----------
    kernel_shape : int or tuple of int
        ``(n_radial, n_angular)``; an int or a 1-tuple sets ``n_radial`` with
        ``n_angular = 1``, an isotropic basis of radial hats. An odd ``n_radial`` places a
        single isotropic function at the center. The basis has
        ``(n_radial // 2) * n_angular + n_radial % 2`` functions.

    Raises
    ------
    ValueError
        If ``kernel_shape`` is not an int or a sequence of length 1 or 2.
    """

    #: A value at or below this is a point on the edge of its hat, not inside it. Edge
    #: points get values of 1e-20..1e-16 from rounding; an interior value this small
    #: needs a point within 1e-12 * dr of an edge.
    _EDGE_TOL = 1e-12

    def __init__(
        self,
        kernel_shape: Union[int, Tuple[int], Tuple[int, int]],
    ):

        if isinstance(kernel_shape, int):
            kernel_shape = [kernel_shape]
        if len(kernel_shape) == 1:
            kernel_shape = [kernel_shape[0], 1]
        elif len(kernel_shape) != 2:
            raise ValueError(f"expected kernel_shape to be a list or tuple of length 1 or 2 but got {kernel_shape} instead.")

        super().__init__(kernel_shape=kernel_shape)

    @property
    def kernel_size(self):
        """Compute the number of basis functions in the kernel."""
        return (self.kernel_shape[0] // 2) * self.kernel_shape[1] + self.kernel_shape[0] % 2

    @property
    def isotropic_mask(self):
        nr, nphi = self.kernel_shape
        if nphi == 1:
            return [True] * self.kernel_size
        mask = [False] * self.kernel_size
        if nr % 2 == 1:
            mask[0] = True
        return mask

    def _compute_support_vals_isotropic(self, r: torch.Tensor, phi: torch.Tensor, r_cutoff: float):

        # enumerator for basis function
        ikernel = torch.arange(self.kernel_size, device=r.device).reshape(-1, 1, 1)

        # collocation points
        nr = self.kernel_shape[0]
        dr = 2 * r_cutoff / (nr + 1)

        # compute the support (cast to r.dtype so fp64 callers stay in fp64)
        ikernel = ikernel.to(r.dtype)
        if nr % 2 == 1:
            ir = ikernel * dr
        else:
            ir = (ikernel + 0.5) * dr

        # find the indices where the rotated position falls into the support of the kernel
        iidx = torch.argwhere(((r - ir).abs() <= dr) & (r <= r_cutoff))
        vals = 1 - (r[iidx[:, 1], iidx[:, 2]] - ir[iidx[:, 0], 0, 0]).abs() / dr

        return iidx, vals

    def _compute_support_vals_anisotropic(self, r: torch.Tensor, phi: torch.Tensor, r_cutoff: float):

        # enumerator for basis function
        ikernel = torch.arange(self.kernel_size, device=r.device).reshape(-1, 1, 1)

        # collocation points
        nr = self.kernel_shape[0]
        nphi = self.kernel_shape[1]
        dr = 2 * r_cutoff / (nr + 1)
        dphi = 2.0 * math.pi / nphi

        # disambiguate even and uneven cases and compute the support
        # (do the integer arithmetic on Long, then cast to r.dtype before scaling by dr/dphi)
        if nr % 2 == 1:
            ir = ((ikernel - 1) // nphi + 1).to(r.dtype) * dr
            iphi = ((ikernel - 1) % nphi).to(r.dtype) * dphi - math.pi
        else:
            ir = ((ikernel // nphi).to(r.dtype) + 0.5) * dr
            iphi = (ikernel % nphi).to(r.dtype) * dphi - math.pi

        # find the indices where the rotated position falls into the support of the kernel
        if nr % 2 == 1:
            # find the support
            cond_r = ((r - ir).abs() <= dr) & (r <= r_cutoff)
            cond_phi = (ikernel == 0) | (_circle_dist(phi, iphi).abs() <= dphi)
            # find indices where conditions are met
            iidx = torch.argwhere(cond_r & cond_phi)
            # compute the distance to the collocation points
            dist_r = (r[iidx[:, 1], iidx[:, 2]] - ir[iidx[:, 0], 0, 0]).abs()
            dist_phi = _circle_dist(phi[iidx[:, 1], iidx[:, 2]], iphi[iidx[:, 0], 0, 0])
            # compute the value of the basis functions
            vals = 1 - dist_r / dr
            vals *= torch.where((iidx[:, 0] > 0), (1 - dist_phi / dphi), 1.0)

        else:
            # in the even case, the inner basis functions overlap into areas with a negative areas
            rn = -r
            phin = torch.where(phi + math.pi >= math.pi, phi - math.pi, phi + math.pi)
            # find the support
            cond_r = ((r - ir).abs() <= dr) & (r <= r_cutoff)
            cond_phi = _circle_dist(phi, iphi).abs() <= dphi
            cond_rn = ((rn - ir).abs() <= dr) & (rn <= r_cutoff)
            cond_phin = _circle_dist(phin, iphi) <= dphi
            # find indices where conditions are met
            iidx = torch.argwhere((cond_r & cond_phi) | (cond_rn & cond_phin))

            dist_r = (r[iidx[:, 1], iidx[:, 2]] - ir[iidx[:, 0], 0, 0]).abs()
            dist_phi = _circle_dist(phi[iidx[:, 1], iidx[:, 2]], iphi[iidx[:, 0], 0, 0])
            dist_rn = (rn[iidx[:, 1], iidx[:, 2]] - ir[iidx[:, 0], 0, 0]).abs()
            dist_phin = _circle_dist(phin[iidx[:, 1], iidx[:, 2]], iphi[iidx[:, 0], 0, 0])
            # compute the value of the basis functions
            vals = cond_r[iidx[:, 0], iidx[:, 1], iidx[:, 2]] * (1 - dist_r / dr)
            vals *= cond_phi[iidx[:, 0], iidx[:, 1], iidx[:, 2]] * (1 - dist_phi / dphi)
            valsn = cond_rn[iidx[:, 0], iidx[:, 1], iidx[:, 2]] * (1 - dist_rn / dr)
            valsn *= cond_phin[iidx[:, 0], iidx[:, 1], iidx[:, 2]] * (1 - dist_phin / dphi)
            vals += valsn

        return iidx, vals

    def compute_support_vals(self, r: torch.Tensor, phi: torch.Tensor, r_cutoff: float):
        """Computes the index set that falls into the kernel's support and returns both indices and values."""

        if self.kernel_shape[1] > 1:
            iidx, vals = self._compute_support_vals_anisotropic(r, phi, r_cutoff=r_cutoff)
        else:
            iidx, vals = self._compute_support_vals_isotropic(r, phi, r_cutoff=r_cutoff)

        # The support of a piecewise-linear function is where it is strictly positive: it
        # is non-negative, and zero only on the edges of its hats. The inclusive <= above
        # also admits points exactly on those edges, which carry no value but would count
        # towards the support and modal normalizations -- and whether such a point lands
        # on or just off an edge is decided by rounding.
        keep = vals > self._EDGE_TOL
        return iidx[keep], vals[keep]


class HarmonicFilterBasis(FilterBasis):
    """
    Hann-windowed Fourier basis on the disk: a Hann window in radius multiplied with a tensor-product
    sine/cosine basis in the Cartesian (x, y) coordinates on the disk.

    Parameters
    ----------
    kernel_shape : int or tuple of int
        ``(n_y, n_x)``, the number of cosine/sine functions along the Cartesian :math:`y` and
        :math:`x` axes, of frequencies ``ceil(i / 2)``; an int sets both. The basis has
        ``n_y * n_x`` functions.
    normalize : bool, optional
        Whether to divide each basis function by its L2 norm on the disk, by default ``True``.
        The ``"morlet"`` basis type, removed in v1.0.0, was this basis with ``normalize=False``.

    Raises
    ------
    ValueError
        If ``kernel_shape`` is not an int or a sequence of length 2.
    """

    def __init__(
        self,
        kernel_shape: Union[int, Tuple[int], Tuple[int, int]],
        normalize: bool = True,
    ):

        if isinstance(kernel_shape, int):
            kernel_shape = [kernel_shape, kernel_shape]
        if len(kernel_shape) != 2:
            raise ValueError(f"expected kernel_shape to be a list or tuple of 2 but got {kernel_shape} instead.")

        super().__init__(kernel_shape=kernel_shape)

        self.normalize = normalize
        if normalize:
            self._l2_norms = self.compute_l2_norms()

    def _identity(self) -> tuple:
        return super()._identity() + (self.normalize,)

    @property
    def kernel_size(self):

        return self.kernel_shape[0] * self.kernel_shape[1]

    @property
    def isotropic_mask(self):
        mask = [False] * self.kernel_size
        mask[0] = True
        return mask

    def gaussian_window(self, r: torch.Tensor, width: float = 1.0):

        return 1 / (2 * math.pi * width**2) * torch.exp(-0.5 * r**2 / (width**2))

    def hann_window(self, r: torch.Tensor, width: float = 1.0):

        return torch.cos(0.5 * torch.pi * r / width) ** 2

    def compute_support_vals(self, r: torch.Tensor, phi: torch.Tensor, r_cutoff: float, width: float = 1.0):

        # enumerator for basis function
        ikernel = torch.arange(self.kernel_size, device=r.device).reshape(-1, 1, 1)
        nkernel = ikernel % self.kernel_shape[1]
        mkernel = ikernel // self.kernel_shape[1]

        # get relevant indices
        iidx = torch.argwhere((r <= r_cutoff) & torch.full_like(ikernel, True, dtype=torch.bool, device=r.device))

        # get corresponding r, phi, x and y coordinates
        r = r[iidx[:, 1], iidx[:, 2]] / r_cutoff
        phi = phi[iidx[:, 1], iidx[:, 2]]
        x = r * torch.sin(phi)
        y = r * torch.cos(phi)
        n = nkernel[iidx[:, 0], 0, 0]
        m = mkernel[iidx[:, 0], 0, 0]

        # harmonic frequencies along x and y, one per basis function
        # (cast to r.dtype so fp64 callers get fp64 arithmetic — Long / int would promote to default float)
        freq_x = torch.ceil(n.to(r.dtype) / 2)
        freq_y = torch.ceil(m.to(r.dtype) / 2)

        harmonic = torch.where(n % 2 == 1, torch.sin(freq_x * math.pi * x / width), torch.cos(freq_x * math.pi * x / width))
        harmonic *= torch.where(m % 2 == 1, torch.sin(freq_y * math.pi * y / width), torch.cos(freq_y * math.pi * y / width))

        # computes the envelope
        vals = self.hann_window(r, width=width) * harmonic

        # L2 normalization on the unit disk (skip during initial norm computation when _l2_norms is None)
        if self._l2_norms is not None:
            norms = self._l2_norms.to(device=vals.device, dtype=vals.dtype)
            vals = vals / norms[iidx[:, 0]].clamp(min=1e-12)

        return iidx, vals


class ZernikeFilterBasis(FilterBasis):
    """
    Zernike polynomials which are defined on the disk. See https://en.wikipedia.org/wiki/Zernike_polynomials

    The basis functions are L2-normalized on the disk.

    Parameters
    ----------
    kernel_shape : int or tuple of int
        ``n_max``, the number of radial degrees :math:`n = 0, \\dots, n_{max} - 1`; a tuple or
        list contributes only its first entry. The basis has ``n_max * (n_max + 1) // 2``
        functions.

    Raises
    ------
    ValueError
        If ``kernel_shape`` (or its first entry) is not an int.
    """

    def __init__(
        self,
        kernel_shape: Union[int, Tuple[int]],
    ):

        if isinstance(kernel_shape, tuple) or isinstance(kernel_shape, list):
            kernel_shape = kernel_shape[0]
        if not isinstance(kernel_shape, int):
            raise ValueError(f"expected kernel_shape to be an integer but got {kernel_shape} instead.")

        super().__init__(kernel_shape=kernel_shape)

    @property
    def kernel_size(self):

        return (self.kernel_shape * (self.kernel_shape + 1)) // 2

    @property
    def isotropic_mask(self):
        mask = []
        for n in range(self.kernel_shape):
            for l in range(n + 1):
                m = 2 * l - n
                mask.append(m == 0)
        return mask

    def zernikeradial(self, r: torch.Tensor, n: torch.Tensor, m: torch.Tensor):
        """Evaluate the radial polynomials for nonnegative orders on the unit disk."""
        if r.numel() == 0:
            return torch.zeros_like(r)

        dtype = r.dtype
        r = r.to(torch.promote_types(dtype, torch.float32))
        m = m.expand(r.shape)
        offsets = n.expand(r.shape) - m
        steps = offsets // 2

        # R_{m+2k}^m(r) = r^m P_k^(0,m)(2r^2 - 1). Carry the factor r^m through
        # the recurrence so the intermediate values stay in the radial polynomial's scale.
        one_minus_r2 = (1.0 - r) * (1.0 + r)
        previous = r**m
        current = previous * (1.0 - (m + 2) * one_minus_r2)
        out = torch.where(steps == 0, previous, current)

        # The Jacobi coefficients depend on k and m only, so compute them once
        # per order. See https://dlmf.nist.gov/18.9.E2 with alpha=0 and beta=m.
        orders, inverse = torch.unique(m, return_inverse=True)
        orders = orders.to(r.dtype)
        for k in range(1, int(steps.max().item())):
            t = 2 * k + orders
            denom = (k + 1) * (k + orders + 1)
            twice_a = (t + 1) * (t + 2) / denom
            c = k * (k + orders) * (t + 2) / (denom * t)

            # At r=1 the recurrence preserves R=1 exactly since A+B=1+C.
            next_radial = current + c[inverse] * (current - previous) - twice_a[inverse] * one_minus_r2 * current
            out = torch.where(steps == k + 1, next_radial, out)
            previous, current = current, next_radial

        return torch.where((offsets >= 0) & (offsets % 2 == 0), out, 0.0).to(dtype)

    def zernikepoly(self, r: torch.Tensor, phi: torch.Tensor, n: torch.Tensor, l: torch.Tensor):

        m = 2 * l - n
        # the radial part depends on |m| only, so a single evaluation serves both branches
        radial = self.zernikeradial(r, n, m.abs())
        return torch.where(m < 0, radial * torch.sin(m * phi), radial * torch.cos(m * phi))

    def compute_support_vals(self, r: torch.Tensor, phi: torch.Tensor, r_cutoff: float, width: float = 0.25):

        # enumerator for basis function
        ikernel = torch.arange(self.kernel_size, device=r.device).reshape(-1, 1, 1)

        # get relevant indices
        iidx = torch.argwhere((r <= r_cutoff) & torch.full_like(ikernel, True, dtype=torch.bool, device=r.device))

        # indexing logic for zernike polynomials
        # the total index is given by (n * (n + 2) + l ) // 2 which needs to be reversed
        # precompute shifts in the level of the "pyramid"
        nshifts = torch.arange(self.kernel_shape, device=r.device)
        nshifts = (nshifts + 1) * nshifts // 2
        # find the level and position within the pyramid
        nkernel = torch.searchsorted(nshifts, ikernel, right=True) - 1
        lkernel = ikernel - nshifts[nkernel]
        # mkernel = 2 * ikernel - nkernel * (nkernel + 2)

        # get corresponding coordinates and n and l indices
        r = r[iidx[:, 1], iidx[:, 2]] / r_cutoff
        phi = phi[iidx[:, 1], iidx[:, 2]]
        n = nkernel[iidx[:, 0], 0, 0]
        l = lkernel[iidx[:, 0], 0, 0]

        # L2 normalization on the unit disk (measure u du dphi, u = r/r_cutoff).
        # Radial: int_0^1 R_n^|m|(u)^2 u du = 1/(2(n+1));
        # Angular: int_0^{2pi} cos^2(m phi) dphi = 2pi (m=0) or pi (m!=0).
        m = 2 * l - n
        epsilon_m = torch.where(m == 0, 2.0, 1.0).to(r.dtype)
        norm = torch.sqrt(math.pi * epsilon_m / (2.0 * (n.to(r.dtype) + 1))).clamp(min=1e-12)

        vals = self.zernikepoly(r, phi, n, l) / norm

        return iidx, vals


class FourierBesselFilterBasis(FilterBasis):
    r"""
    Fourier-Bessel (Disk Harmonic) filter basis on the unit disk.

    Basis functions are the Dirichlet Laplacian eigenfunctions on the disk:

     .. math::

        \psi_{m,n,c}(r, \phi) = J_m(\alpha_{m,n} \cdot r/r_cutoff) \cdot \{cos(m\phi), sin(m\phi)\}

    where :math:`\alpha_{m,n}` is the n-th positive zero of :math:`J_m`, so :math:`\psi = 0` on the boundary :math:`r = r_{cutoff}`.

    The basis is ordered by eigenvalue :math:`\lambda = \alpha_{m,n}^2 / r_{cutoff}^2`, from lowest to highest.
    For m > 0 each (m, n) pair yields two basis functions (cosine and sine),
    while m = 0 yields one (cosine only, i.e., purely radial).

    Parameters
    ----------
    kernel_shape : int or tuple of int
        ``(n_radial, n_angular)``; an int sets both. ``n_radial`` is the number of zeros
        of :math:`J_0` used to set :math:`\alpha_{max}`, and ``n_angular`` is the maximum
        azimuthal order :math:`m`.
    """

    def __init__(self, kernel_shape: Union[int, Tuple[int], Tuple[int, int]]):

        if not _SCIPY_AVAILABLE:
            raise ImportError("FourierBesselFilterBasis requires scipy. " "Install with: pip install torch-harmonics[filter_basis]")

        if isinstance(kernel_shape, int):
            kernel_shape = (kernel_shape, kernel_shape)
        if isinstance(kernel_shape, (tuple, list)):
            if len(kernel_shape) == 1:
                n = int(kernel_shape[0])
                kernel_shape = (n, n)
            elif len(kernel_shape) != 2:
                raise ValueError(f"kernel_shape must be an int or tuple of length 1 or 2, got {kernel_shape}")
            kernel_shape = tuple(int(x) for x in kernel_shape)
        else:
            raise ValueError(f"kernel_shape must be an int or tuple, got {type(kernel_shape)}")

        super().__init__(kernel_shape=kernel_shape)

        self._build_index()

    def _build_index(self):
        """Build the ordered list of (m, n, cosine) triples."""

        nmax = self.kernel_shape[0]  # max radial order
        mmax = self.kernel_shape[1]  # max azimuthal order
        alpha_max = float(_scipy_jn_zeros(0, nmax)[-1])

        entries = []  # (alpha, m, n, is_cosine)
        for m in range(mmax + 1):
            zeros = _scipy_jn_zeros(m, nmax)
            for n, alpha in enumerate(zeros, start=1):
                if alpha > alpha_max:
                    break
                entries.append((alpha, m, n, True))
                if m > 0:
                    entries.append((alpha, m, n, False))

        # sort by eigenvalue (= alpha^2)
        entries.sort(key=lambda e: e[0])

        self._ms = torch.tensor([e[1] for e in entries], dtype=torch.float64)
        self._ns = torch.tensor([e[2] for e in entries], dtype=torch.long)
        self._cosines = torch.tensor([e[3] for e in entries], dtype=torch.bool)
        self._alphas = torch.tensor([e[0] for e in entries], dtype=torch.float64)

    @property
    def kernel_size(self) -> int:
        return len(self._ms)

    @property
    def isotropic_mask(self):
        return [bool(m == 0) for m in self._ms.tolist()]

    def compute_l2_norms(self, r_cutoff: float = 1.0, nr: int = 50, nphi: int = 200) -> torch.Tensor:
        r"""Analytic L2 norms of the Fourier-Bessel basis on a disk of radius ``r_cutoff``.

        Uses :math:`\int_0^R J_m(\alpha r/R)^2 r\,dr = R^2 J_{m+1}(\alpha)^2 / 2` and an angular
        factor of :math:`2\pi` for :math:`m = 0`, :math:`\pi` otherwise. ``nr`` and ``nphi``
        are accepted for compatibility with the base class and ignored.
        """
        ms = self._ms
        alphas = self._alphas

        j_next = torch.tensor([float(_scipy_jn(int(mi) + 1, float(a))) for mi, a in zip(ms, alphas)], dtype=torch.float64)
        radial_norm = (j_next.abs() / math.sqrt(2)).clamp(min=1e-12)
        sqrt_2pi = math.sqrt(2 * math.pi)
        sqrt_pi = math.sqrt(math.pi)
        angular_sqrt = torch.where(ms == 0, torch.full_like(ms, sqrt_2pi), torch.full_like(ms, sqrt_pi))
        return (r_cutoff * radial_norm * angular_sqrt).clamp(min=1e-12)

    def compute_support_vals(
        self,
        r: torch.Tensor,
        phi: torch.Tensor,
        r_cutoff: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the nonzero basis values on the given grid, in the same layout as the other bases.

        Returns
        -------
        iidx : torch.Tensor
            ``int64``, shape ``(nnz, 3)``, columns ``(kernel_idx, row, col)``.
        vals : torch.Tensor
            Basis values, shape ``(nnz,)``.
        """
        K = self.kernel_size

        # honor the caller's dtype: basis constants are stored in fp64, cast to r.dtype at use
        ms = self._ms.to(device=r.device, dtype=r.dtype)
        cosines = self._cosines.to(r.device)
        alphas = self._alphas.to(device=r.device, dtype=r.dtype)

        # r shape can be [ntheta, nr] or [1, ntheta, nr] — normalise to 3D
        if r.dim() == 2:
            r = r.unsqueeze(0)
            phi = phi.unsqueeze(0)

        support = r <= r_cutoff

        # Broadcast kernel dim: [K,1,1]
        ms_b = ms.reshape(K, 1, 1)
        cosines_b = cosines.reshape(K, 1, 1)

        # r normalised to [0,1]
        rn = r / r_cutoff

        # Evaluate J_m(alpha * r_normalised)
        # torch has no Bessel, so use scipy via numpy detour — evaluate in fp64 regardless of caller
        rn_np = rn.squeeze(0).to(dtype=torch.float64).cpu().numpy()

        # build [K, ntheta, nr] radial values
        radial_parts = []
        for k in range(K):
            m_k = int(ms[k].item())
            a_k = float(alphas[k].item())
            radial_parts.append(_scipy_jn(m_k, a_k * rn_np))

        radial_np = np.stack(radial_parts, axis=0)
        radial = torch.tensor(radial_np, dtype=r.dtype, device=r.device)

        # Angular part
        phi_b = phi
        angular = torch.where(
            cosines_b,
            torch.cos(ms_b * phi_b),
            torch.sin(ms_b * phi_b),
        )

        # L2 normalisation on the unit disk
        norms = self.compute_l2_norms(r_cutoff=1.0).to(device=r.device, dtype=r.dtype).reshape(K, 1, 1)
        vals_full = radial * angular / norms

        # Apply support mask (broadcast)
        support = support.expand(K, -1, -1)
        iidx = torch.argwhere(support)
        vals = vals_full[iidx[:, 0], iidx[:, 1], iidx[:, 2]]

        return iidx, vals

    def extra_repr(self):
        return f"kernel_shape={self.kernel_shape}, " f"kernel_size={self.kernel_size}"
