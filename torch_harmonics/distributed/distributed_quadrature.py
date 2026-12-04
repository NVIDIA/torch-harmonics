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

"""
Spatially distributed quadrature: integrals over the sphere, and over spherical shells on a
product grid, from fields split across the polar x azimuth process grid.
"""

from typing import Optional

import torch

from torch_harmonics._field_contract import check_field
from torch_harmonics.grid import GridS2, RegularGridShardS2, _rejects_legacy_signature, require_grid
from torch_harmonics.radial import SphericalProductGrid, split_radial
from torch_harmonics.utils import recast_buffers_for

from .primitives import reduce_from_spatial_region
from .utils import azimuth_group_rank, azimuth_group_size, polar_group_rank, polar_group_size, spatial_group_size


class DistributedQuadratureS2(torch.nn.Module):
    r"""
    Distributed scalar quadrature on :math:`S^2` for integrating spherical fields on a
    latitude/longitude grid, with data and weights split across polar and
    azimuth communicator groups. On a :class:`~torch_harmonics.healpix.HealpixGrid` the flat
    pixel axis is split into bands of rings along the polar group, and the azimuth group must
    have size 1.

    .. seealso::
        :class:`torch_harmonics.QuadratureS2`
            Serial counterpart with full mathematical description and parameter
            documentation.

    Parameters
    ----------
    grid : GridS2
        Descriptor of the *global* grid to integrate on, a
        :class:`~torch_harmonics.grid.RegularGridS2` or a
        :class:`~torch_harmonics.healpix.HealpixGrid`. It carries both the
        resolution and the quadrature rule; the local shard is derived from it. A
        :class:`~torch_harmonics.radial.SphericalProductGrid` over one integrates every
        shell alike and keeps the radial axis.
    normalize : bool, optional
        If ``True``, divides weights by ``4π`` to return an average instead of
        an integral, by default ``False``.

    Returns
    -------
    torch.Tensor
        The global integral over the spatial axes -- the last two on a regular grid, the
        one flat pixel axis on HEALPix -- of shape ``(...)``, or ``(..., nr)`` on a product
        grid. It is reduced across the communicator groups, so every rank holds all of it.
    """

    @_rejects_legacy_signature(
        'img_shape, grid="equiangular", normalize=False',
        grid="img_shape",
    )
    def __init__(self, grid: GridS2, normalize: Optional[bool] = False):
        super().__init__()

        # copy input; on a product grid each shell is integrated alike, the radial axis kept
        grid, self.radial = split_radial(grid)
        self.grid = require_grid(grid)
        self.normalize = normalize

        # get the comms grid:
        self.comm_size_polar = polar_group_size()
        self.comm_rank_polar = polar_group_rank()
        self.comm_size_azimuth = azimuth_group_size()
        self.comm_rank_azimuth = azimuth_group_rank()
        self.comm_size_spatial = spatial_group_size()

        # the grid decomposes itself; the shard carries this rank's extent and its
        # slice of the latitudes, and knows the shapes every other rank holds
        self.shard = self.grid.shard(
            polar=(self.comm_rank_polar, self.comm_size_polar),
            azimuth=(self.comm_rank_azimuth, self.comm_size_azimuth),
        )
        if isinstance(self.shard, RegularGridShardS2):
            self.lat_shapes = list(self.shard.lat_shapes)
            self.lon_shapes = list(self.shard.lon_shapes)
        else:
            # a ragged grid splits its flat pixel axis, in bands of whole rings
            self.pixel_shapes = list(self.shard.pixel_shapes)

        # the shard builds its own weights, so the per-ring longitudinal factor is written
        # once, in the grid module, and this class cannot drift from its serial
        # counterpart. Deriving `2 * pi / nlon` here instead would be wrong on a grid
        # whose rings differ in length.
        quad_weight = self.shard.quad_weights

        # apply normalization
        if normalize:
            quad_weight = quad_weight / (4.0 * torch.pi)

        # lay the weights out like the local block they multiply, with no leading singleton
        # axes, which broadcasting would add to inputs with fewer leading dims
        # kept in float64 and cast at use, as the SHTs keep their Legendre weights: a float64
        # field integrates in float64, and every other dtype exactly as with float32 weights
        quad_weight = quad_weight.reshape(*self.shard.shape).to(torch.float64).contiguous()

        # how many trailing axes `forward` reduces over, derived from the same shape as
        # the buffer so the two cannot disagree
        self.spatial_dims = tuple(range(-len(self.shard.shape), 0))

        # register buffer
        self.register_buffer("quad_weight", quad_weight, persistent=False)

    def extra_repr(self):
        radial = "" if self.radial is None else f",\nradial={self.radial!r}"
        return f"grid={self.grid!r}{radial},\nnormalize={self.normalize}"

    def _apply(self, fn, recurse=True):
        # float64 buffers cannot move to MPS; see recast_buffers_for
        recast_buffers_for(self, fn)
        return super()._apply(fn, recurse)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Integrate a field from this rank's shards.

        Parameters
        ----------
        x : torch.Tensor
            Local shard, ``(..., nlat_local, nlon_local)`` on a regular grid or
            ``(..., npix_local)`` on HEALPix; on a product grid with the radial axis
            before the spatial ones.

        Returns
        -------
        torch.Tensor
            The global integral, ``(...)``, or ``(..., nr)`` on a product grid, the same on every rank.
        """
        check_field(x, self.shard, radial=self.radial)

        return self._integrate(x)

    def _integrate(self, x: torch.Tensor) -> torch.Tensor:
        """The sum over the local angular block and across the ranks, unchecked; shared with :class:`DistributedQuadratureVolume`."""
        # integrate over the spatial axes only, however many the grid has
        quad = torch.sum(x * self.quad_weight.to(torch.promote_types(x.dtype, torch.float32)), dim=self.spatial_dims)
        # one all-reduce over the whole polar x azimuth block rather than one per axis
        if self.comm_size_spatial > 1:
            quad = reduce_from_spatial_region(quad)

        return quad


class DistributedQuadratureVolume(DistributedQuadratureS2):
    r"""
    Distributed volume integral on a :class:`~torch_harmonics.radial.SphericalProductGrid`.

    The radial axis is not sharded, so every rank sums its shells first, locally, and only
    then integrates its angular block and joins the reductions across the ranks. Those
    then carry one value per leading index rather than one per shell: nr times less than
    summing the radius after them.

    .. seealso::
        :class:`torch_harmonics.QuadratureVolume`
            Serial counterpart with full mathematical description and parameter
            documentation.

    Parameters
    ----------
    grid : SphericalProductGrid
        The product of the *global* angular grid and the radial grid.
    normalize : bool, optional
        If ``True``, returns the volume average instead of the integral, by default ``False``.
    """

    #: no pre-v1.0.0 signature to reject; see test_every_grid_taking_constructor_rejects_the_old_signature
    _legacy_signature_exempt = "new in v1.0.0rc1"

    def __init__(self, grid: SphericalProductGrid, normalize: Optional[bool] = False):
        if not isinstance(grid, SphericalProductGrid):
            raise TypeError(f"grid must be a SphericalProductGrid; for the integral over the sphere alone use DistributedQuadratureS2. Got {grid!r}.")

        super().__init__(grid, normalize=normalize)

        radial_weight = self.radial.volume_weights
        if normalize:
            radial_weight = radial_weight / radial_weight.sum()
        # kept in float64: r^2 w spans the cube of the radial range, which leaves float32's
        # range on astrophysical radii in SI units, and in the other direction on tiny ones.
        # Cast at use, so a float64 field integrates in float64
        self.register_buffer("radial_weight", radial_weight.contiguous(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Integrate a field over the volume from this rank's shards.

        Parameters
        ----------
        x : torch.Tensor
            Local shard, ``(..., nr, nlat_local, nlon_local)`` on a regular angular grid or
            ``(..., nr, npix_local)`` on HEALPix.

        Returns
        -------
        torch.Tensor
            The global volume integral, ``(...)``, the same on every rank.
        """
        check_field(x, self.shard, radial=self.radial)

        # the radial sum first and locally, so the collectives below reduce (...) rather than (..., nr)
        weight = self.radial_weight.to(torch.promote_types(x.dtype, torch.float32))
        x = torch.sum(x * weight.reshape(-1, *([1] * len(self.shard.shape))), dim=-1 - len(self.shard.shape))
        return self._integrate(x)
