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


"""Distributed Gaussian random fields on the sphere: the serial sampler, synthesized and returned per rank."""

import torch
import torch.distributed as dist

from torch_harmonics.grid import GridS2
from torch_harmonics.random_fields import GaussianRandomFieldS2

from .distributed_sht import DistributedInverseRealSHT
from .utils import spatial_group


class DistributedGaussianRandomFieldS2(GaussianRandomFieldS2):
    r"""
    Distributed version of :class:`~torch_harmonics.GaussianRandomFieldS2`.

    Samples the fields the serial layer samples and returns this rank's piece of them,
    ``(N, nlat_local, nlon_local)`` on a regular grid split along latitude and longitude, and
    ``(N, npix_local)`` on a :class:`~torch_harmonics.healpix.HealpixGrid`, split along latitude
    only. ``grid`` is the global grid.

    The spectral coefficients are global, ``(N, lmax, mmax)``: each rank scales its block of
    them and synthesizes its piece with :class:`DistributedInverseRealSHT`. Coefficients passed
    as ``xi`` have to be the same on every rank of the spatial group. Coefficients the layer
    draws itself are drawn on the first rank of the spatial group, :func:`spatial_group`, and
    broadcast to the others, so that the ranks agree however they are seeded; with that rank's
    random state the sample is the one the serial layer draws. Ranks of different spatial
    groups, such as data-parallel replicas, draw independently.

    .. seealso::
        :class:`torch_harmonics.GaussianRandomFieldS2`
            Serial counterpart with the full parameter documentation.

    Parameters
    ----------
    grid : RegularGridS2 or HealpixGrid
        The global grid the field is sampled on.
    alpha, tau, sigma, radius, dtype
        As for the serial layer.

    Examples
    --------
    After :func:`init`, every rank of the spatial group calls the layer alike::

        grf = thd.DistributedGaussianRandomFieldS2(th.as_grid("equiangular", nlat=128, nlon=256), alpha=2.5, tau=5.0).cuda()
        u_local = grf(4)  # (4, nlat_local, nlon_local)
    """

    def _inverse_sht(self, grid: GridS2) -> torch.nn.Module:
        return DistributedInverseRealSHT(grid, norm="unnorm")

    def _local_spectrum(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's block ``(..., lmax_local, mmax_local)`` of the global spectrum ``(..., lmax, mmax)``."""
        isht = self.isht
        return x[..., isht.lmax_offset : isht.lmax_offset + isht.lmax_local, isht.mmax_offset : isht.mmax_offset + isht.mmax_local]

    @torch.compiler.disable()
    def _draw(self, N: int) -> torch.Tensor:
        """The serial draw on the first rank of the spatial group, broadcast to the others."""
        xi = super()._draw(N)
        group = spatial_group()
        if group is not None and dist.get_world_size(group) > 1:
            # the real view shares xi's storage, so the broadcast writes into xi
            dist.broadcast(torch.view_as_real(xi), src=dist.get_global_rank(group, 0), group=group)
        return xi


__all__ = ["DistributedGaussianRandomFieldS2"]
