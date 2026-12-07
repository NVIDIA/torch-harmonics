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


"""DistributedGaussianRandomFieldS2 against GaussianRandomFieldS2."""

import unittest

import torch
from parameterized import parameterized
from testutils import compare_tensors, gather_tensor_spatial, reduce_success, set_seed, setup_class_from_context, setup_module, teardown_module

import torch_harmonics as th
import torch_harmonics.distributed as thd

# shared state
_DIST_CTX = {}

#: ULP budget, of max|ref|, of a distributed sample against the serial one: the distributed
#: inverse SHT sums each point's synthesis over the polar ranks in another order
_FIELD_ULPS = 8

_GRIDS = [("equiangular", (33, 64)), ("legendre-gauss", (32, 64)), ("healpix", (8,))]


def setUpModule():
    setup_module(_DIST_CTX)


def tearDownModule():
    teardown_module(_DIST_CTX)


def _grid(grid_type, shape):
    return th.HealpixGrid(nside=shape[0]) if grid_type == "healpix" else th.as_grid(grid_type, nlat=shape[0], nlon=shape[1])


class TestDistributedGaussianRandomField(unittest.TestCase):
    """Distributed samples are the serial ones, cut into this rank's piece (CPU/CUDA if available)."""

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    def _gather(self, tensor, isht):
        """The whole field from every rank's piece: ``(nlat, nlon)`` blocks, or bands of the pixel axis on HEALPix."""
        if isinstance(isht.grid, th.HealpixGrid):
            return gather_tensor_spatial(
                tensor,
                lat_dim=-1,
                lon_dim=-1,
                polar_shapes=isht.pixel_shapes,
                azimuth_shapes=[],
                polar_size=self.grid_size_polar,
                azimuth_size=1,
                polar_rank=self.polar_rank,
                azimuth_rank=self.azimuth_rank,
                polar_group=self.polar_group,
                azimuth_group=self.azimuth_group,
            )
        return gather_tensor_spatial(
            tensor,
            lat_dim=-2,
            lon_dim=-1,
            polar_shapes=isht.lat_shapes,
            azimuth_shapes=isht.lon_shapes,
            polar_size=self.grid_size_polar,
            azimuth_size=self.grid_size_azimuth,
            polar_rank=self.polar_rank,
            azimuth_rank=self.azimuth_rank,
            polar_group=self.polar_group,
            azimuth_group=self.azimuth_group,
        )

    def _layers(self, grid_type, shape):
        if grid_type == "healpix" and self.grid_size_azimuth > 1:
            self.skipTest("HEALPix decomposes along latitude only")
        grid = _grid(grid_type, shape)
        return th.GaussianRandomFieldS2(grid, alpha=2.5, tau=5.0).to(self.device), thd.DistributedGaussianRandomFieldS2(grid, alpha=2.5, tau=5.0).to(self.device)

    def _assert_matches(self, distributed, local, reference, name):
        ok = compare_tensors(name, self._gather(local, distributed.isht), reference, atol=0.0, rtol=0.0, ulps=_FIELD_ULPS, verbose=self.world_rank == 0)
        self.assertTrue(reduce_success(ok, self.device), f"the distributed sample does not match the serial one: {name}")

    @parameterized.expand(_GRIDS)
    def test_given_coefficients(self, grid_type, shape):
        """With the same global coefficients, the pieces make up the serial sample."""
        serial, distributed = self._layers(grid_type, shape)
        set_seed(333)
        xi = torch.randn(3, serial.isht.lmax, serial.isht.mmax, dtype=torch.complex64, device=self.device)
        self._assert_matches(distributed, distributed(3, xi=xi), serial(3, xi=xi), "given coefficients")

    @parameterized.expand(_GRIDS)
    def test_drawn_coefficients_come_from_the_first_rank(self, grid_type, shape):
        """Ranks seeded differently still sample one field: the first rank's draw, the one the serial layer makes with its seed."""
        serial, distributed = self._layers(grid_type, shape)
        set_seed(333 + self.world_rank)
        local = distributed(3)
        set_seed(333)
        self._assert_matches(distributed, local, serial(3), "drawn coefficients")

    def test_local_shapes(self):
        """A rank's piece has its shard's shape."""
        _, distributed = self._layers("equiangular", (33, 64))
        isht = distributed.isht
        self.assertEqual(tuple(distributed(2).shape), (2, isht.lat_shapes[self.polar_rank], isht.lon_shapes[self.azimuth_rank]))
