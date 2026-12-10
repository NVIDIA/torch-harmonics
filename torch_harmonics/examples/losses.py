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

from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.amp as amp
import torch.nn as nn
import torch.nn.functional as F

from torch_harmonics.grid import PointSetS2, RegularGridS2, _rejects_legacy_signature, require_point_set, require_regular_grid
from torch_harmonics.utils import recast_buffers_for


def get_quadrature_weights(grid: PointSetS2, tile: bool = False, normalized: bool = True) -> torch.Tensor:
    """
    Return the per-point quadrature (solid-angle) weights of a grid.

    Parameters
    ----------
    grid : PointSetS2
        Grid descriptor carrying the quadrature weights. Any point set is accepted with ``tile=True``; ``tile=False`` requires a regular grid.
    tile : bool, optional
        If True, return the weights in the full ``grid.shape`` layout, i.e. ``(nlat, nlon)`` on a regular grid. If False, return only the first longitude column with shape
        ``(nlat, 1)``, which broadcasts over longitude. By default False
    normalized : bool, optional
        If True, divide by :math:`4 \\pi`, so that the weights of all grid points sum to 1. Otherwise they sum to :math:`4 \\pi`. By default True

    Returns
    -------
    torch.Tensor
        Contiguous float32 tensor of shape ``grid.shape`` (``tile=True``) or ``(nlat, 1)`` (``tile=False``). With ``tile=False`` each entry is the weight of a single point,
        not the sum over its ring.
    """
    # the descriptor already carries the per-point solid-angle weights. Taking them from
    # the grid keeps the longitudinal factor per ring, so this stays correct on a grid
    # whose rings differ in length.
    grid = require_point_set(grid)
    q = grid.quad_weights.reshape(*grid.shape)

    # quad_weights sums to 4*pi; normalizing to 1 is a division by that, exactly
    if normalized:
        q = q / (4.0 * torch.pi)

    if not tile:
        # one column: every point on a ring carries the same weight on a regular grid, and callers
        # that broadcast over longitude want the (nlat, 1) form. A ragged grid has no such form.
        require_regular_grid(grid, "grid (with tile=False)")
        q = q[:, :1]

    return q.contiguous().to(torch.float32)


class DiceLossS2(nn.Module):
    """
    Dice loss for spherical segmentation tasks.

    Intersection and union are integrated over the sphere with the quadrature weights of ``grid``, so every point counts with its area.

    Parameters
    ----------
    grid : RegularGridS2
        Descriptor of the grid the fields are sampled on. It carries the resolution and the quadrature rule. Build one with :func:`torch_harmonics.as_grid`.
    weight : torch.Tensor, optional
        Class weights of shape ``(num_classes,)``, by default None. With weights, classes are combined by a weighted sum instead of a mean; in ``"macro"`` mode the
        weights should therefore sum to 1.
    smooth : float, optional
        Smoothing term added to numerator and denominator of the Dice score, by default 0
    ignore_index : int, optional
        Target value to ignore, by default -100. Ignored points are removed from prediction and target. Samples without any valid point are skipped when averaging
        over the batch, and a fully ignored batch gives a zero loss. None disables masking.
    mode : str, optional
        Aggregation over classes, ``"micro"`` or ``"macro"``, by default ``"micro"``. ``"micro"`` combines intersection and union over classes before forming the score,
        ``"macro"`` forms the score per class and then averages it.

    Raises
    ------
    ValueError
        If ``mode`` is neither ``"micro"`` nor ``"macro"``.
    """

    @_rejects_legacy_signature(
        'nlat, nlon, grid="equiangular", weight=None, smooth=0, ignore_index=-100, mode="micro"',
        grid=("nlat", "nlon"),
    )
    def __init__(self, grid: RegularGridS2, weight: torch.Tensor = None, smooth: float = 0, ignore_index: int = -100, mode: str = "micro"):

        super().__init__()

        self.smooth = smooth
        self.ignore_index = ignore_index
        if mode not in ("micro", "macro"):
            raise ValueError(f"mode must be 'micro' or 'macro', got {mode!r}")
        self.mode = mode

        # area weights
        # these reduce over (-2, -1) and one-hot/permute a (B, C, H, W) layout, so they
        # need a grid that really is a dense nlat x nlon array
        self.grid = require_regular_grid(grid)
        q = get_quadrature_weights(self.grid)
        self.register_buffer("quad_weights", q)

        if weight is None:
            self.weight = None
        else:
            self.register_buffer("weight", weight.unsqueeze(0))

    def forward(self, prd: torch.Tensor, tar: torch.Tensor) -> torch.Tensor:
        """
        Compute the Dice loss.

        Parameters
        ----------
        prd : torch.Tensor
            Unnormalized logits of shape ``(batch, num_classes, nlat, nlon)``. A softmax over the class dimension is applied internally.
        tar : torch.Tensor
            Integer class targets of shape ``(batch, nlat, nlon)``, with values in ``[0, num_classes)`` or ``ignore_index``.

        Returns
        -------
        torch.Tensor
            Scalar loss, ``1 - dice`` averaged over the samples (over the samples with at least one valid point if ``ignore_index`` is set).
        """
        prd = nn.functional.softmax(prd, dim=1)

        # mask values
        if self.ignore_index is not None:
            mask = tar != self.ignore_index
            prd = prd * mask.unsqueeze(1)
            tar = tar * mask

        # one hot encode
        taroh = nn.functional.one_hot(tar, num_classes=prd.shape[1]).permute(0, 3, 1, 2)
        if self.ignore_index is not None:
            taroh = taroh * mask.unsqueeze(1)

        # compute numerator and denominator
        intersection = torch.sum((prd * taroh) * self.quad_weights, dim=(-2, -1))
        union = torch.sum((prd + taroh) * self.quad_weights, dim=(-2, -1))

        if self.mode == "micro":
            if self.weight is not None:
                intersection = torch.sum(intersection * self.weight, dim=1)
                union = torch.sum(union * self.weight, dim=1)
            else:
                intersection = torch.mean(intersection, dim=1)
                union = torch.mean(union, dim=1)

        # compute score
        denominator = union + self.smooth
        nonzero = denominator != 0
        safe_denominator = torch.where(nonzero, denominator, 1.0)
        dice = torch.where(nonzero, (2 * intersection + self.smooth) / safe_denominator, 1.0)

        # compute average over classes
        if self.mode == "macro":
            if self.weight is not None:
                dice = torch.sum(dice * self.weight, dim=1)
            else:
                dice = torch.mean(dice, dim=1)

        # average over samples with at least one valid pixel
        loss = 1 - dice
        if self.ignore_index is not None:
            valid = mask.any(dim=(-2, -1))
            return torch.sum(loss * valid) / valid.sum().clamp_min(1)
        return torch.mean(loss)


class CrossEntropyLossS2(nn.Module):
    """
    Cross-entropy loss for spherical classification tasks.

    The pointwise cross entropy is integrated over the sphere with the normalized quadrature weights of ``grid`` and then averaged over the batch.

    Parameters
    ----------
    grid : RegularGridS2
        Descriptor of the grid the fields are sampled on. It carries the resolution and the quadrature rule. Build one with :func:`torch_harmonics.as_grid`.
    weight : torch.Tensor, optional
        Class weights of shape ``(num_classes,)``, passed to :func:`torch.nn.functional.cross_entropy`, by default None
    smooth : float, optional
        Label smoothing factor, by default 0
    ignore_index : int, optional
        Target value to ignore, by default -100. Ignored points contribute zero; the integral is not renormalized by the remaining area.
    """

    @_rejects_legacy_signature(
        'nlat, nlon, grid="equiangular", weight=None, smooth=0, ignore_index=-100',
        grid=("nlat", "nlon"),
    )
    def __init__(self, grid: RegularGridS2, weight: torch.Tensor = None, smooth: float = 0, ignore_index: int = -100):

        super().__init__()

        self.smooth = smooth
        self.ignore_index = ignore_index

        if weight is None:
            self.weight = None
        else:
            self.register_buffer("weight", weight)

        # these reduce over (-2, -1) and one-hot/permute a (B, C, H, W) layout, so they
        # need a grid that really is a dense nlat x nlon array
        self.grid = require_regular_grid(grid)
        q = get_quadrature_weights(self.grid)
        self.register_buffer("quad_weights", q)

    def forward(self, prd: torch.Tensor, tar: torch.Tensor) -> torch.Tensor:
        """
        Compute the cross-entropy loss.

        Parameters
        ----------
        prd : torch.Tensor
            Unnormalized logits of shape ``(batch, num_classes, nlat, nlon)``.
        tar : torch.Tensor
            Integer class targets of shape ``(batch, nlat, nlon)``.

        Returns
        -------
        torch.Tensor
            Scalar loss, the quadrature-weighted sum over ``(nlat, nlon)`` averaged over the batch.
        """

        # cross_entropy takes unnormalized logits and applies the log softmax itself
        ce = nn.functional.cross_entropy(prd, tar, weight=self.weight, reduction="none", ignore_index=self.ignore_index, label_smoothing=self.smooth)
        ce = (ce * self.quad_weights).sum(dim=(-1, -2))
        ce = torch.mean(ce)

        return ce


class FocalLossS2(nn.Module):
    """
    Focal loss for spherical classification tasks.

    The pointwise focal term ``alpha * (1 - p_t)**gamma * ce``, with ``p_t`` the predicted probability of the true class and ``ce`` the cross
    entropy, is integrated over the sphere with the normalized quadrature weights of ``grid`` and averaged over the batch. Class weights and
    label smoothing enter ``ce`` only.

    Parameters
    ----------
    grid : RegularGridS2
        Descriptor of the grid the fields are sampled on. It carries the resolution and the quadrature rule. Build one with :func:`torch_harmonics.as_grid`.
    weight : torch.Tensor, optional
        Class weights of shape ``(num_classes,)``, passed to :func:`torch.nn.functional.cross_entropy`, by default None. They enter ``ce``, not the
        focusing factor.
    smooth : float, optional
        Label smoothing factor, by default 0
    ignore_index : int, optional
        Target value to ignore, by default -100. Ignored points contribute zero; the integral is not renormalized by the remaining area.
    """

    @_rejects_legacy_signature(
        'nlat, nlon, grid="equiangular", weight=None, smooth=0, ignore_index=-100',
        grid=("nlat", "nlon"),
    )
    def __init__(self, grid: RegularGridS2, weight: torch.Tensor = None, smooth: float = 0, ignore_index: int = -100):

        super().__init__()

        self.smooth = smooth
        self.ignore_index = ignore_index

        if weight is None:
            self.weight = None
        else:
            self.register_buffer("weight", weight)

        # these reduce over (-2, -1) and one-hot/permute a (B, C, H, W) layout, so they
        # need a grid that really is a dense nlat x nlon array
        self.grid = require_regular_grid(grid)
        q = get_quadrature_weights(self.grid)
        self.register_buffer("quad_weights", q)

    def forward(self, prd: torch.Tensor, tar: torch.Tensor, alpha: float = 0.25, gamma: float = 2):
        """
        Compute the focal loss.

        Parameters
        ----------
        prd : torch.Tensor
            Unnormalized logits of shape ``(batch, num_classes, nlat, nlon)``.
        tar : torch.Tensor
            Integer class targets of shape ``(batch, nlat, nlon)``.
        alpha : float, optional
            Scaling factor, by default 0.25
        gamma : float, optional
            Focusing exponent, by default 2

        Returns
        -------
        torch.Tensor
            Scalar loss, the quadrature-weighted sum over ``(nlat, nlon)`` averaged over the batch.
        """

        # cross_entropy takes unnormalized logits and applies the log softmax itself
        ce = nn.functional.cross_entropy(prd, tar, weight=self.weight, reduction="none", ignore_index=self.ignore_index, label_smoothing=self.smooth)
        # the probability of the true class, from the softmax itself: exp(-ce) is it only without class
        # weights and label smoothing. Ignored points have ce = 0, whatever p_t they get
        valid = tar != self.ignore_index
        log_pt = nn.functional.log_softmax(prd, dim=-3).gather(-3, torch.where(valid, tar, 0).unsqueeze(-3)).squeeze(-3)
        fl = alpha * (1 - torch.exp(log_pt)) ** gamma * ce
        fl = (fl * self.quad_weights).sum(dim=(-1, -2))
        fl = fl.mean()

        return fl


class SphericalLossBase(nn.Module, ABC):
    """
    Abstract base class for pointwise losses integrated over the sphere.

    Subclasses define a pointwise loss term, which is integrated over the grid with its quadrature weights, optionally transformed (e.g. a square root),
    and averaged over all remaining dimensions.

    Parameters
    ----------
    grid : PointSetS2
        Descriptor of the points the fields are sampled on, together with their quadrature weights. Any point set is accepted, including ragged grids, whose
        fields have a single trailing point dimension. Build one with :func:`torch_harmonics.as_grid`.
    normalized : bool, optional
        If True, the quadrature weights sum to 1, so the integral is an area average. Otherwise they sum to :math:`4 \\pi`. By default True. Has no effect when a
        mask is passed to :meth:`forward`, which normalizes by the masked area.
    """

    @_rejects_legacy_signature(
        'nlat, nlon, grid="equiangular", normalized=True',
        grid=("nlat", "nlon"),
    )
    def __init__(self, grid: PointSetS2, normalized: bool = True):
        super().__init__()

        # integrating a pointwise loss term needs points and weights and nothing else, so
        # this takes the weakest of the three guards -- the same one QuadratureS2 takes
        self.grid = require_point_set(grid)

        # get quadrature weights - these sum to 1 if normalized, else to 4*pi
        q = get_quadrature_weights(self.grid, tile=True, normalized=normalized)
        self.register_buffer("quad_weights", q)

        # how many trailing axes to reduce over: 2 on a regular grid, 1 on a ragged one.
        # Derived from the same grid.shape the weights were laid out with, so the two
        # cannot disagree.
        self.spatial_dims = tuple(range(-len(self.grid.shape), 0))

    def _integrate_sphere(self, ugrid, mask=None):
        if mask is None:
            out = torch.sum(ugrid * self.quad_weights, dim=self.spatial_dims)
        else:
            if ugrid.ndim == len(self.spatial_dims) + 2 and mask.ndim == ugrid.ndim - 1 and mask.shape[0] == ugrid.shape[0]:
                mask = mask.unsqueeze(1)
            weighted_mask = mask * self.quad_weights
            out = torch.sum(ugrid * weighted_mask, dim=self.spatial_dims) / torch.sum(weighted_mask, dim=self.spatial_dims)
        return out

    @abstractmethod
    def _compute_loss_term(self, prd: torch.Tensor, tar: torch.Tensor) -> torch.Tensor:
        """Abstract method that must be implemented by child classes to compute loss terms.

        Parameters
        ----------
        prd : torch.Tensor
            Prediction tensor
        tar : torch.Tensor
            Target tensor

        Returns
        -------
        torch.Tensor
            Computed loss term before integration
        """
        pass

    def _post_integration_hook(self, loss: torch.Tensor) -> torch.Tensor:
        """Post-integration hook. Commonly used for the roots in Lp norms"""
        return loss

    def forward(self, prd: torch.Tensor, tar: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute the loss.

        Parameters
        ----------
        prd : torch.Tensor
            Prediction of shape ``(..., *grid.shape)``, typically ``(batch, channels, nlat, nlon)``.
        tar : torch.Tensor
            Target, broadcastable to the shape of ``prd``.
        mask : torch.Tensor, optional
            Weights of the points to include, by default None. A mask of shape ``(batch, *grid.shape)`` applies to every channel of the corresponding sample;
            other shapes must broadcast against the loss term. With a mask, the integral is divided by the quadrature-weighted mask area.

        Returns
        -------
        torch.Tensor
            Scalar loss: the per-sample, per-channel integrals over the grid (after the subclass transform, e.g. a square root) averaged over all leading dimensions.
        """
        loss_term = self._compute_loss_term(prd, tar)
        # Integrate over the sphere for each item in the batch
        loss = self._integrate_sphere(loss_term, mask)
        # potentially call root
        loss = self._post_integration_hook(loss)
        # Average the loss over all remaining (batch and channel) dimensions
        return torch.mean(loss)


class SquaredL2LossS2(SphericalLossBase):
    """
    Squared L2 loss on the sphere: the quadrature integral of ``(prd - tar)**2``, averaged over batch and channels.

    Parameters
    ----------
    grid : PointSetS2
        Descriptor of the points the fields are sampled on, together with their quadrature weights. Build one with :func:`torch_harmonics.as_grid`.
    normalized : bool, optional
        If True, the quadrature weights sum to 1, so the integral is an area average, by default True
    """

    def _compute_loss_term(self, prd: torch.Tensor, tar: torch.Tensor) -> torch.Tensor:
        return torch.square(prd - tar)


class L1LossS2(SphericalLossBase):
    """
    L1 loss on the sphere: the quadrature integral of ``abs(prd - tar)``, averaged over batch and channels.

    Parameters
    ----------
    grid : PointSetS2
        Descriptor of the points the fields are sampled on, together with their quadrature weights. Build one with :func:`torch_harmonics.as_grid`.
    normalized : bool, optional
        If True, the quadrature weights sum to 1, so the integral is an area average, by default True
    """

    def _compute_loss_term(self, prd: torch.Tensor, tar: torch.Tensor) -> torch.Tensor:
        return torch.abs(prd - tar)


class L2LossS2(SquaredL2LossS2):
    """
    L2 loss on the sphere: the square root of the quadrature integral of ``(prd - tar)**2`` per sample and channel, averaged over batch and channels.

    The gradient at an exact fit is taken as zero.

    Parameters
    ----------
    grid : PointSetS2
        Descriptor of the points the fields are sampled on, together with their quadrature weights. Build one with :func:`torch_harmonics.as_grid`.
    normalized : bool, optional
        If True, the quadrature weights sum to 1, so the integral is an area average, by default True
    """

    def _post_integration_hook(self, loss: torch.Tensor) -> torch.Tensor:
        nonzero = loss != 0
        # Use a zero subgradient at an exact fit without perturbing nonzero norms.
        safe_loss = torch.where(nonzero, loss, 1.0)
        return torch.where(nonzero, torch.sqrt(safe_loss), 0.0)


class _AngularDerivativeLoss(SphericalLossBase):
    @_rejects_legacy_signature(
        'nlat, nlon, grid="equiangular"',
        grid=("nlat", "nlon"),
    )
    def __init__(self, grid: RegularGridS2):
        grid = require_regular_grid(grid)
        super().__init__(grid)
        self.register_buffer("colats", grid.colats, persistent=False)
        self.register_buffer("longitude_modes", torch.arange(grid.nlon // 2 + 1), persistent=False)

    def _apply(self, fn, recurse=True):
        recast_buffers_for(self, fn)
        return super()._apply(fn, recurse)

    def _angular_derivatives(self, x):
        with amp.autocast(device_type=x.device.type, enabled=False):
            x = x.to(torch.promote_types(x.dtype, torch.float32))
            # Colatitude is bounded and its nodes need not be equally spaced.
            edge_order = 2 if self.grid.nlat > 2 else 1
            (grad_lat,) = torch.gradient(x, spacing=(self.colats.to(x.dtype),), dim=(-2,), edge_order=edge_order)

            # Longitude is periodic with period 2*pi.
            spectrum = torch.fft.rfft(x.contiguous(), dim=-1)
            grad_lon = torch.fft.irfft(1j * spectrum * self.longitude_modes, n=self.grid.nlon, dim=-1)

        return grad_lat, grad_lon


class W11LossS2(_AngularDerivativeLoss):
    """
    Area-weighted L1 difference of the coordinate derivatives.

    The pointwise term is ``abs(d(prd - tar)/dtheta) + abs(d(prd - tar)/dphi)`` with colatitude ``theta`` and longitude ``phi`` (plain coordinate derivatives,
    without the ``1/sin(theta)`` metric factor). Colatitude derivatives are computed on the grid nodes by finite differences, and longitude derivatives by a
    periodic FFT. The term is integrated with the normalized quadrature weights and averaged over batch and channels.

    Parameters
    ----------
    grid : RegularGridS2
        Descriptor of the grid the fields are sampled on. It carries the resolution and the quadrature rule. Build one with :func:`torch_harmonics.as_grid`.
    """

    def _compute_loss_term(self, prd: torch.Tensor, tar: torch.Tensor) -> torch.Tensor:
        dtype = torch.promote_types(torch.promote_types(prd.dtype, tar.dtype), torch.float32)
        grad_lat, grad_lon = self._angular_derivatives(prd.to(dtype) - tar.to(dtype))
        return grad_lat.abs() + grad_lon.abs()


class NormalLossS2(_AngularDerivativeLoss):
    """
    Combined L1 and surface-normal consistency loss for spherical data.

    The pointwise term is ``abs(prd - tar) + (1 - cos)``, where ``cos`` is the cosine similarity between the unit normals of the graphs of ``prd`` and ``tar``
    over the angular coordinates (see :meth:`compute_normals`). The term is integrated with the normalized quadrature weights and averaged over the remaining
    dimensions. Inputs of shape ``(nlat, nlon)``, ``(batch, nlat, nlon)`` or ``(batch, channels, nlat, nlon)`` are accepted; a target without channel dimension is
    matched to a prediction with one, and vice versa.

    Parameters
    ----------
    grid : RegularGridS2
        Descriptor of the grid the fields are sampled on. It carries the resolution and the quadrature rule. Build one with :func:`torch_harmonics.as_grid`.
    """

    def compute_gradients(self, x):
        """
        Compute the coordinate derivatives of a field.

        The colatitude derivative uses finite differences on the grid nodes, the longitude derivative a periodic FFT. Both are computed in at least float32,
        with autocast disabled.

        Parameters
        ----------
        x : torch.Tensor
            Field of shape ``(..., nlat, nlon)``. A 2D input is given a leading batch dimension.

        Returns
        -------
        tuple of torch.Tensor
            ``(grad_lat, grad_lon)``, the derivatives with respect to colatitude and longitude, each of the shape of ``x`` (after the batch dimension is added).
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)
        return self._angular_derivatives(x)

    def compute_normals(self, x):
        """
        Compute the unit normals of the graph of a field over the angular coordinates.

        The normal is ``(-d x/dphi, -d x/dtheta, 1)`` normalized to unit length, with ``theta`` the colatitude and ``phi`` the longitude.

        Parameters
        ----------
        x : torch.Tensor
            Field of shape ``(batch, nlat, nlon)``, ``(batch, channels, nlat, nlon)`` or ``(nlat, nlon)``.

        Returns
        -------
        torch.Tensor
            Unit normals with the three components stacked in dimension 1, e.g. ``(batch, 3, nlat, nlon)`` for an input of shape ``(batch, nlat, nlon)``.
        """
        grad_lat, grad_lon = self.compute_gradients(x)
        normals = torch.stack([-grad_lon, -grad_lat, torch.ones_like(grad_lat)], dim=1)
        return F.normalize(normals, p=2, dim=1)

    def _compute_loss_term(self, prd: torch.Tensor, tar: torch.Tensor) -> torch.Tensor:
        if prd.dim() == 2:
            prd = prd.unsqueeze(0)
        if tar.dim() == 2:
            tar = tar.unsqueeze(0)

        # Align sample and channel axes for inputs with a missing channel dimension.
        if prd.dim() == 4 and tar.dim() == 3:
            tar = tar.unsqueeze(1)
        elif prd.dim() == 3 and tar.dim() == 4:
            prd = prd.unsqueeze(1)

        pred_normals = self.compute_normals(prd)
        tar_normals = self.compute_normals(tar)
        cosine = torch.sum(pred_normals * tar_normals, dim=1).clamp(-1.0, 1.0)
        return (prd - tar).abs() + (1.0 - cosine)
