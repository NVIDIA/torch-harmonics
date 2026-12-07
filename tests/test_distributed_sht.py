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

import unittest

import torch
from parameterized import parameterized
from testutils import (
    compare_tensors,
    gather_tensor_spatial,
    reduce_success,
    set_seed,
    setup_class_from_context,
    setup_module,
    split_tensor_spatial,
    teardown_module,
)

import torch_harmonics as th
import torch_harmonics.distributed as thd

#: ULP budget, of max|ref| in bfloat16, of a distributed SHT under bfloat16 autocast against the
#: serial one, see test_bfloat16_autocast. Measured on 1x1 to 4x2 gloo grids: up to 0.6.
_BFLOAT16_ULPS = 2.0

# shared state
_DIST_CTX = {}


def setUpModule():
    setup_module(_DIST_CTX)


def tearDownModule():
    teardown_module(_DIST_CTX)


class TestDistributedSphericalHarmonicTransform(unittest.TestCase):
    """Test the distributed spherical harmonic transform module (CPU/CUDA if available)."""

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    def _split_helper(self, tensor):
        return split_tensor_spatial(
            tensor, lat_dim=-2, lon_dim=-1, polar_size=self.grid_size_polar, azimuth_size=self.grid_size_azimuth, polar_rank=self.polar_rank, azimuth_rank=self.azimuth_rank
        )

    def _gather_helper_fwd(self, tensor, transform_dist):
        tensor_gather = gather_tensor_spatial(
            tensor,
            lat_dim=-2,
            lon_dim=-1,
            polar_shapes=transform_dist.l_shapes,
            azimuth_shapes=transform_dist.m_shapes,
            polar_size=self.grid_size_polar,
            azimuth_size=self.grid_size_azimuth,
            polar_rank=self.polar_rank,
            azimuth_rank=self.azimuth_rank,
            polar_group=self.polar_group,
            azimuth_group=self.azimuth_group,
        )

        return tensor_gather

    def _gather_helper_bwd(self, tensor, transform_dist):
        """Gather a spatial field: ``(nlat, nlon)`` blocks on a regular grid, bands of the pixel axis on HEALPix."""
        if isinstance(transform_dist.grid, th.HealpixGrid):
            return gather_tensor_spatial(
                tensor,
                lat_dim=-1,
                lon_dim=-1,
                polar_shapes=transform_dist.pixel_shapes,
                azimuth_shapes=[],
                polar_size=self.grid_size_polar,
                azimuth_size=1,
                polar_rank=self.polar_rank,
                azimuth_rank=self.azimuth_rank,
                polar_group=self.polar_group,
                azimuth_group=self.azimuth_group,
            )

        tensor_gather = gather_tensor_spatial(
            tensor,
            lat_dim=-2,
            lon_dim=-1,
            polar_shapes=transform_dist.lat_shapes,
            azimuth_shapes=transform_dist.lon_shapes,
            polar_size=self.grid_size_polar,
            azimuth_size=self.grid_size_azimuth,
            polar_rank=self.polar_rank,
            azimuth_rank=self.azimuth_rank,
            polar_group=self.polar_group,
            azimuth_group=self.azimuth_group,
        )

        return tensor_gather

    def _split_spatial(self, tensor, transform_dist):
        """This rank's piece of a spatial field: its ``(nlat, nlon)`` block, or on HEALPix its band of rings, a slice of the pixel axis."""
        if isinstance(transform_dist.grid, th.HealpixGrid):
            return torch.split(tensor, transform_dist.pixel_shapes, dim=-1)[self.polar_rank].contiguous()
        return self._split_helper(tensor)

    @parameterized.expand(
        [
            (geometry, vector, dtype, lmax, mmax, lmmax, polar_exchange)
            for polar_exchange in ("reduce-scatter", "transpose")
            for geometry, cases in [
                ("equiangular", [(16, 16, None), (15, 7, None), (15, 9, None), (15, 7, 8), (15, 15, 5), (16, 1, None), (16, 0, None)]),
                ("fejer1", [(17, 17, None), (17, 17, 5), (16, 9, None)]),
            ]
            for vector in (False, True)
            for dtype in (torch.float32, torch.float64)
            for lmax, mmax, lmmax in cases
        ],
        skip_on_empty=True,
    )
    def test_extended_folded(self, geometry, vector, dtype, lmax, mmax, lmmax, polar_exchange):
        """Uneven shards, padded channels and masked high-bandlimit analysis, with either polar exchange."""
        grid = th.as_grid(geometry, nlat=17, nlon=33)
        serial = (th.RealVectorSHT if vector else th.RealSHT)(grid, lmax=lmax, mmax=mmax, lmmax=lmmax).to(self.device, dtype)
        if mmax < self.grid_size_azimuth:
            # Existing distributed partitions require a nonempty order shard.
            with self.assertRaises(RuntimeError):
                (thd.DistributedRealVectorSHT if vector else thd.DistributedRealSHT)(grid, lmax=lmax, mmax=mmax, lmmax=lmmax, polar_exchange=polar_exchange)
            return
        distributed = (thd.DistributedRealVectorSHT if vector else thd.DistributedRealSHT)(grid, lmax=lmax, mmax=mmax, lmmax=lmmax, polar_exchange=polar_exchange).to(
            self.device, dtype
        )
        self.assertTrue(distributed._extended_folded)
        # the folded projection of this rank's orders, on its own latitudes, or on all of them
        # when they are transposed in
        transposed = polar_exchange == "transpose" and self.grid_size_polar > 1
        kmin, kmax = (0, grid.nlat) if transposed else (distributed.lat_offset, distributed.lat_offset + distributed.nlat_local)
        block = serial.weights[..., distributed.mmax_offset : distributed.mmax_offset + distributed.mmax_local, :, kmin:kmax]
        # a rank's blocks cover fewer orders than the serial ones, which changes the roundoff of
        # the folded projection at the level of float64; in float32 that can flip the rounding of
        # an entry, by one ulp, or by about 1e-17 at entries that are themselves roundoff
        torch.testing.assert_close(distributed.weights, block, atol=1e-13, rtol=1e-13 if dtype == torch.float64 else 1.2e-7)
        # Independent analytic top-degree zonal scalar harmonic and its vector derivative.
        # SciPy's recurrence supplies the spatial field; no shared synthesis is used.
        import numpy as np
        from scipy.special import eval_legendre, lpmv

        l = lmax - 1
        theta = grid.colats.numpy()
        normalization = np.sqrt((2 * l + 1) / (4 * np.pi))
        if vector:
            field = normalization * lpmv(1, l, np.cos(theta))
            spatial = torch.zeros(1, 1, 2, *grid.shape, device=self.device, dtype=dtype)
            spatial[..., 0, :, :] = torch.tensor(field, device=self.device, dtype=dtype)[:, None]
        else:
            field = normalization * eval_legendre(l, np.cos(theta))
            spatial = torch.tensor(field, device=self.device, dtype=dtype)[None, None, :, None].expand(1, 1, *grid.shape).contiguous()
        from unittest.mock import patch

        import torch_harmonics.distributed.distributed_sht as implementation

        # Instrument the complete forward: exactly the existing two azimuth redistributions,
        # and either one polar reduction or two polar transposes, with no latitude gather.
        with (
            patch.object(implementation, "distributed_transpose_azimuth", wraps=implementation.distributed_transpose_azimuth) as transpose,
            patch.object(implementation, "distributed_transpose_polar", wraps=implementation.distributed_transpose_polar) as polar_transpose,
            patch.object(implementation, "reduce_from_scatter_to_polar_region", wraps=implementation.reduce_from_scatter_to_polar_region) as reduction,
        ):
            local = distributed(self._split_helper(spatial))
            self.assertEqual(transpose.call_count, 2 if self.grid_size_azimuth > 1 else 0)
            self.assertEqual(polar_transpose.call_count, 2 if transposed else 0)
            self.assertEqual(reduction.call_count, 1 if self.grid_size_polar > 1 and not transposed else 0)
        actual = self._gather_helper_fwd(local, distributed)
        expected = torch.zeros_like(actual)
        if mmax and (lmmax is None or l < lmmax):
            if vector:
                expected[..., 0, l, 0] = 1
            else:
                expected[..., l, 0] = 1
        ok = compare_tensors("analytic CC", actual, expected, atol=2e-6 if dtype == torch.float32 else 2e-13, rtol=0)
        self.assertTrue(reduce_success(ok, self.device))
        # A high global order exercises ranks whose interval starts away from zero,
        # both continuation parities, and both spheroidal/toroidal conventions.
        if mmax > 2:
            from scipy.special import gammaln

            m = mmax - 1
            theta = theta[:, None]
            phi = grid.lons().numpy()[None, :]
            normalization *= np.exp(0.5 * (gammaln(l - m + 1) - gammaln(l + m + 1)))
            p = normalization * lpmv(m, l, np.cos(theta))
            harmonic = p * np.exp(1j * m * phi)
            derivative = np.zeros_like(harmonic)
            ring_slice = slice(None) if geometry == "fejer1" else slice(1, -1)
            derivative[ring_slice] = (
                (l * np.cos(theta[ring_slice]) * p[ring_slice] - (l + m) * normalization * lpmv(m, l - 1, np.cos(theta[ring_slice])))
                / np.sin(theta[ring_slice])
                * np.exp(1j * m * phi)
            )
            longitude = np.zeros_like(harmonic)
            longitude[ring_slice] = 1j * m * harmonic[ring_slice] / np.sin(theta[ring_slice])
            coefficient = 0.7 + 0.3j
            for component in range(2) if vector else range(1):
                basis = np.stack((derivative, longitude) if component == 0 else (longitude, -derivative)) if vector else harmonic
                spatial = torch.tensor(2 * (coefficient * basis).real, device=self.device, dtype=dtype)[None, None]
                actual = self._gather_helper_fwd(distributed(self._split_helper(spatial)), distributed)
                expected = torch.zeros_like(actual)
                if lmmax is None or l - m < lmmax:
                    if vector:
                        expected[..., component, l, m] = coefficient
                    else:
                        expected[..., l, m] = coefficient
                ok = compare_tensors("high-order analytic CC", actual, expected, atol=2e-6 if dtype == torch.float32 else 2e-13, rtol=0)
                self.assertTrue(reduce_success(ok, self.device))

    # Tolerances are atol=1e-5, rtol=1e-6, loosened from the near-exact agreement these rows
    # used to demand. The Legendre contraction is a distributed matmul: each polar rank
    # contracts the latitudes (forward) or degrees (inverse) it owns, and the partial sums are
    # combined by a reduce-scatter. Reassociating a float32 sum across ranks perturbs the result
    # by a couple of ULP of the *summands*.
    #
    # atol is what carries this, not rtol, and the reason matters: the worst offenders are
    # near-cancellation outputs -- elements of magnitude ~0.015 in a tensor whose scale is ~2,
    # produced by summing terms two orders larger. Their error is inherited from those terms,
    # so relative to the element itself it is ~1e-4 no matter how the sum is arranged. No rtol
    # can cover that without also asserting something false about small outputs. The criterion
    # that does match the numerics is absolute and scaled to the tensor's dynamic range,
    # eps_fp32 * max|x|, which is ~1e-6 for the O(1) outputs; atol=1e-5 is the floor, raised to
    # 8 eps*max|x| by compare_tensors(ulps=8) for tensors of larger scale, like the ISHT input gradients.
    #
    # This is a ULP-level allowance, not a general loosening: a genuine defect in the splitting
    # or the collective shows up as O(1e-3) or worse, far outside this band. Worth re-measuring
    # at large polar counts, since the spread grows slowly with the number of partial sums.
    @parameterized.expand(
        [
            # lmax automatically determined
            # Scalar SHT
            [32, 64, None, 32, 8, "equiangular", False, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "legendre-gauss", False, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "equiangular", False, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "legendre-gauss", False, 1e-5, 1e-6],
            [8, 16, None, 1, 10, "equiangular", False, 1e-5, 1e-6],
            # fewer channels than the polar group size (gh #207): B*C must be padded
            # up to the group size before the channel-axis transposes. Looser tolerance
            # here: padding pushes the (inert) channel GEMM from the batch-1 algorithm the
            # serial reference uses into the batch>=2 regime, a ~1e-6 fp32 rounding shift.
            # Divisible-channel cases never cross that boundary, so they keep the default rtol.
            [32, 64, None, 1, 1, "equiangular", False, 1e-5, 1e-5],
            [32, 64, None, 1, 1, "legendre-gauss", False, 1e-5, 1e-5],
            [32, 64, None, 1, 2, "equiangular", False, 1e-5, 1e-5],
            [32, 64, None, 1, 1, "equiangular", True, 1e-5, 1e-5],
            [32, 64, None, 1, 2, "equiangular", True, 1e-5, 1e-5],
            # Vector SHT
            [32, 64, None, 32, 8, "equiangular", True, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "legendre-gauss", True, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "equiangular", True, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "legendre-gauss", True, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "equiangular", True, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "legendre-gauss", True, 1e-5, 1e-6],
            [32, 64, None, 1, 10, "equiangular", True, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "legendre-gauss", True, 1e-5, 1e-6],
            # downsampling:
            # Scalar SHT
            [32, 64, 8, 32, 8, "equiangular", False, 1e-5, 1e-6],
            [32, 64, 8, 32, 8, "legendre-gauss", False, 1e-5, 1e-6],
            [33, 64, 9, 1, 10, "equiangular", False, 1e-5, 1e-6],
            [33, 64, 8, 1, 10, "legendre-gauss", False, 1e-5, 1e-6],
            # Vector SHT
            [32, 64, 8, 32, 8, "equiangular", True, 1e-5, 1e-6],
            [32, 64, 8, 32, 8, "legendre-gauss", True, 1e-5, 1e-6],
            [33, 64, 9, 1, 10, "equiangular", True, 1e-5, 1e-6],
            [33, 64, 8, 1, 10, "legendre-gauss", True, 1e-5, 1e-6],
            # Equiangular analysis permits these high degrees and warns; the Gauss
            # counterparts are now rejected and remain covered by inverse tests below.
            [32, 64, 64, 32, 8, "equiangular", False, 1e-5, 1e-6],
            [33, 64, 65, 1, 10, "equiangular", False, 1e-5, 1e-6],
            [32, 64, 64, 32, 8, "equiangular", True, 1e-5, 1e-6],
            [33, 64, 65, 1, 10, "equiangular", True, 1e-5, 1e-6],
            # Asymmetric truncation, including uneven order partitions.
            [32, 64, 24, 1, 10, "legendre-gauss", False, 1e-5, 1e-6, 9, None],
            [32, 64, 24, 1, 10, "legendre-gauss", False, 1e-5, 1e-6, 9, 6],
            [32, 64, 24, 1, 10, "legendre-gauss", True, 1e-5, 1e-6, 9, 6],
            # Explicitly retain the longitude Nyquist order on an even grid.
            [16, 16, 9, 1, 2, "legendre-gauss", False, 1e-12, 1e-12, 9, None, torch.float64],
            [16, 16, 9, 1, 2, "legendre-gauss", True, 1e-12, 1e-12, 9, None, torch.float64],
            [96, 192, 85, 1, 2, "legendre-gauss", False, 1e-5, 1e-6, 43, 43],
            [96, 192, 85, 1, 2, "legendre-gauss", True, 1e-5, 1e-6, 43, 43],
            [96, 192, 64, 1, 2, "legendre-gauss", False, 1e-5, 1e-6, 43, 43],
            [96, 192, 64, 1, 2, "legendre-gauss", True, 1e-5, 1e-6, 43, 43],
            [96, 192, 85, 1, 2, "legendre-gauss", False, 1e-10, 1e-10, 43, 43, torch.float64],
            [96, 192, 64, 1, 2, "legendre-gauss", True, 1e-10, 1e-10, 43, 43, torch.float64],
            # Fejer-1 at its default truncation
            [32, 64, None, 32, 8, "fejer1", False, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "fejer1", True, 1e-5, 1e-6],
            # extended (folded) analysis beyond the native band, 17x33 for uneven shards
            [17, 33, 16, 1, 1, "equiangular", False, 1e-5, 1e-6, 16, None, torch.float32],
            [17, 33, 15, 1, 1, "equiangular", False, 1e-5, 1e-6, 7, None, torch.float32],
            [17, 33, 15, 1, 1, "equiangular", False, 1e-5, 1e-6, 9, None, torch.float32],
            [17, 33, 15, 1, 1, "equiangular", False, 1e-5, 1e-6, 7, 8, torch.float32],
            [17, 33, 15, 1, 1, "equiangular", False, 1e-5, 1e-6, 15, 5, torch.float32],
            [17, 33, 17, 1, 1, "fejer1", False, 1e-5, 1e-6, 17, None, torch.float32],
            [17, 33, 17, 1, 1, "fejer1", False, 1e-5, 1e-6, 17, 5, torch.float32],
            [17, 33, 16, 1, 1, "fejer1", False, 1e-5, 1e-6, 9, None, torch.float32],
            [17, 33, 16, 1, 1, "equiangular", True, 1e-5, 1e-6, 16, None, torch.float32],
            [17, 33, 15, 1, 1, "equiangular", True, 1e-5, 1e-6, 7, None, torch.float32],
            [17, 33, 15, 1, 1, "equiangular", True, 1e-5, 1e-6, 9, None, torch.float32],
            [17, 33, 15, 1, 1, "equiangular", True, 1e-5, 1e-6, 7, 8, torch.float32],
            [17, 33, 15, 1, 1, "equiangular", True, 1e-5, 1e-6, 15, 5, torch.float32],
            [17, 33, 17, 1, 1, "fejer1", True, 1e-5, 1e-6, 17, None, torch.float32],
            [17, 33, 17, 1, 1, "fejer1", True, 1e-5, 1e-6, 17, 5, torch.float32],
            [17, 33, 16, 1, 1, "fejer1", True, 1e-5, 1e-6, 9, None, torch.float32],
            [17, 33, 16, 1, 1, "equiangular", False, 1e-12, 1e-12, 16, None, torch.float64],
            [17, 33, 15, 1, 1, "equiangular", False, 1e-12, 1e-12, 7, None, torch.float64],
            [17, 33, 15, 1, 1, "equiangular", False, 1e-12, 1e-12, 9, None, torch.float64],
            [17, 33, 15, 1, 1, "equiangular", False, 1e-12, 1e-12, 7, 8, torch.float64],
            [17, 33, 15, 1, 1, "equiangular", False, 1e-12, 1e-12, 15, 5, torch.float64],
            [17, 33, 17, 1, 1, "fejer1", False, 1e-12, 1e-12, 17, None, torch.float64],
            [17, 33, 17, 1, 1, "fejer1", False, 1e-12, 1e-12, 17, 5, torch.float64],
            [17, 33, 16, 1, 1, "fejer1", False, 1e-12, 1e-12, 9, None, torch.float64],
            [17, 33, 16, 1, 1, "equiangular", True, 1e-12, 1e-12, 16, None, torch.float64],
            [17, 33, 15, 1, 1, "equiangular", True, 1e-12, 1e-12, 7, None, torch.float64],
            [17, 33, 15, 1, 1, "equiangular", True, 1e-12, 1e-12, 9, None, torch.float64],
            [17, 33, 15, 1, 1, "equiangular", True, 1e-12, 1e-12, 7, 8, torch.float64],
            [17, 33, 15, 1, 1, "equiangular", True, 1e-12, 1e-12, 15, 5, torch.float64],
            [17, 33, 17, 1, 1, "fejer1", True, 1e-12, 1e-12, 17, None, torch.float64],
            [17, 33, 17, 1, 1, "fejer1", True, 1e-12, 1e-12, 17, 5, torch.float64],
            [17, 33, 16, 1, 1, "fejer1", True, 1e-12, 1e-12, 9, None, torch.float64],
        ],
        skip_on_empty=True,
    )
    def test_distributed_sht(self, nlat, nlon, lmax, batch_size, num_chan, grid, vector, atol, rtol, mmax=None, lmmax=None, dtype=torch.float32, verbose=True):
        self._check_distributed_sht(th.as_grid(grid, nlat=nlat, nlon=nlon), lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype, verbose)

    def _check_distributed_sht(
        self, grid, lmax, batch_size, num_chan, vector, atol, rtol, mmax=None, lmmax=None, dtype=torch.float32, verbose=True, iter=0, polar_exchange="reduce-scatter"
    ):
        """The distributed forward SHT on ``grid``, a grid descriptor, against the serial one: output and input gradient."""

        set_seed(333)
        mmax = lmax if mmax is None else mmax

        B, C = batch_size, num_chan

        # set up handles
        local_cls, dist_cls = (th.RealVectorSHT, thd.DistributedRealVectorSHT) if vector else (th.RealSHT, thd.DistributedRealSHT)
        forward_transform_local = local_cls(grid, lmax=lmax, mmax=mmax, lmmax=lmmax, iter=iter).to(device=self.device, dtype=dtype)
        forward_transform_dist = dist_cls(grid, lmax=lmax, mmax=mmax, lmmax=lmmax, iter=iter, polar_exchange=polar_exchange).to(device=self.device, dtype=dtype)

        # create tensors: (B, C, *grid.shape), (B, C, 2, *grid.shape) for a vector field
        inp_full = torch.randn((B, C, *((2,) if vector else ()), *grid.shape), dtype=dtype, device=self.device)

        # local transform
        # FWD pass
        inp_full.requires_grad = True
        out_full = forward_transform_local(inp_full)

        # create grad for backward
        with torch.no_grad():
            # create full grad
            ograd_full = torch.randn_like(out_full)

        # BWD pass
        out_full.backward(ograd_full)
        igrad_full = inp_full.grad.clone()

        # distributed transform
        # FWD pass
        inp_local = self._split_spatial(inp_full.detach().clone(), forward_transform_dist)
        inp_local.requires_grad = True
        out_local = forward_transform_dist(inp_local)

        # BWD pass
        ograd_local = self._split_helper(ograd_full)
        out_local = forward_transform_dist(inp_local)
        out_local.backward(ograd_local)
        igrad_local = inp_local.grad.clone()
        if getattr(forward_transform_dist, "_extended_folded", False):
            inp_local.grad = None
            repeated = forward_transform_dist(inp_local)
            repeated.backward(ograd_local, retain_graph=True)
            torch.testing.assert_close(inp_local.grad, igrad_local, atol=0, rtol=0)
            inp_local.grad = None
            repeated.backward(ograd_local)
            torch.testing.assert_close(inp_local.grad, igrad_local, atol=0, rtol=0)

        # Print diagnostics from rank 0 only; assert the all-reduced verdict on every
        # rank so a failure on any rank fails the test consistently (see reduce_success).
        verbose = verbose and self.world_rank == 0

        # evaluate FWD pass
        out_gather_full = self._gather_helper_fwd(out_local, forward_transform_dist)
        ok = compare_tensors("output", out_gather_full, out_full, atol=atol, rtol=rtol, verbose=verbose, ulps=8, report=verbose)
        self.assertTrue(reduce_success(ok, self.device), "output")

        # evaluate BWD pass
        igrad_gather_full = self._gather_helper_bwd(igrad_local, forward_transform_dist)
        ok = compare_tensors("gradients", igrad_gather_full, igrad_full, atol=atol, rtol=rtol, verbose=verbose, ulps=8, report=verbose)
        self.assertTrue(reduce_success(ok, self.device), "gradients")

    # Tolerances: see the note on test_distributed_sht, the same reasoning applies to the inverse.
    @parameterized.expand(
        [
            # lmax automatically determined
            # Scalar SHT
            [32, 64, None, 32, 8, "equiangular", False, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "legendre-gauss", False, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "equiangular", False, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "legendre-gauss", False, 1e-5, 1e-6],
            # fewer channels than the polar group size (gh #207): B*C must be padded
            # up to the group size before the channel-axis transposes. Looser tolerance
            # here: padding pushes the (inert) channel GEMM from the batch-1 algorithm the
            # serial reference uses into the batch>=2 regime, a ~1e-6 fp32 rounding shift.
            # Divisible-channel cases never cross that boundary, so they keep the default rtol.
            [32, 64, None, 1, 1, "equiangular", False, 1e-5, 1e-5],
            [32, 64, None, 1, 1, "legendre-gauss", False, 1e-5, 1e-5],
            [32, 64, None, 1, 2, "equiangular", False, 1e-5, 1e-5],
            [32, 64, None, 1, 1, "equiangular", True, 1e-5, 1e-5],
            [32, 64, None, 1, 2, "equiangular", True, 1e-5, 1e-5],
            # Vector SHT
            [32, 64, None, 32, 8, "equiangular", True, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "legendre-gauss", True, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "equiangular", True, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "legendre-gauss", True, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "equiangular", True, 1e-5, 1e-6],
            [32, 64, None, 32, 8, "legendre-gauss", True, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "equiangular", True, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "legendre-gauss", True, 1e-5, 1e-6],
            # downsampling (SHT is upsampling)
            # Scalar SHT
            [32, 64, 64, 32, 8, "equiangular", False, 1e-5, 1e-6],
            [32, 64, 64, 32, 8, "legendre-gauss", False, 1e-5, 1e-6],
            [33, 64, 65, 1, 10, "equiangular", False, 1e-5, 1e-6],
            [33, 64, 64, 1, 10, "legendre-gauss", False, 1e-5, 1e-6],
            # Vector SHT
            [32, 64, 64, 32, 8, "equiangular", True, 1e-5, 1e-6],
            [32, 64, 64, 32, 8, "legendre-gauss", True, 1e-5, 1e-6],
            [33, 64, 65, 1, 10, "equiangular", True, 1e-5, 1e-6],
            [33, 64, 64, 1, 10, "legendre-gauss", True, 1e-5, 1e-6],
            # upsampling (SHT is downsampling)
            # Scalar SHT
            [32, 64, 8, 32, 8, "equiangular", False, 1e-5, 1e-6],
            [32, 64, 8, 32, 8, "legendre-gauss", False, 1e-5, 1e-6],
            [33, 64, 9, 1, 10, "equiangular", False, 1e-5, 1e-6],
            [33, 64, 8, 1, 10, "legendre-gauss", False, 1e-5, 1e-6],
            # Vector SHT
            [32, 64, 8, 32, 8, "equiangular", True, 1e-5, 1e-6],
            [32, 64, 8, 32, 8, "legendre-gauss", True, 1e-5, 1e-6],
            [33, 64, 9, 1, 10, "equiangular", True, 1e-5, 1e-6],
            [33, 64, 8, 1, 10, "legendre-gauss", True, 1e-5, 1e-6],
            [32, 64, 24, 1, 10, "legendre-gauss", False, 1e-5, 1e-6, 9, None],
            [32, 64, 24, 1, 10, "legendre-gauss", False, 1e-5, 1e-6, 9, 6],
            [32, 64, 24, 1, 10, "legendre-gauss", True, 1e-5, 1e-6, 9, 6],
            [96, 192, 85, 1, 2, "legendre-gauss", False, 1e-5, 1e-6, 43, 43],
            [96, 192, 85, 1, 2, "legendre-gauss", True, 1e-5, 1e-6, 43, 43],
            [96, 192, 64, 1, 2, "legendre-gauss", False, 1e-5, 1e-6, 43, 43],
            [96, 192, 64, 1, 2, "legendre-gauss", True, 1e-5, 1e-6, 43, 43],
            [96, 192, 85, 1, 2, "legendre-gauss", False, 1e-10, 1e-10, 43, 43, torch.float64],
            [96, 192, 64, 1, 2, "legendre-gauss", True, 1e-10, 1e-10, 43, 43, torch.float64],
            # Explicitly retain the longitude Nyquist order on an even grid.
            [16, 16, 9, 1, 2, "legendre-gauss", False, 1e-12, 1e-12, 9, None, torch.float64],
            [16, 16, 9, 1, 2, "legendre-gauss", True, 1e-12, 1e-12, 9, None, torch.float64],
            [32, 64, None, 32, 8, "fejer1", False, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "fejer1", True, 1e-5, 1e-6],
        ],
        skip_on_empty=True,
    )
    def test_distributed_isht(self, nlat, nlon, lmax, batch_size, num_chan, grid, vector, atol, rtol, mmax=None, lmmax=None, dtype=torch.float32, verbose=True):
        self._check_distributed_isht(th.as_grid(grid, nlat=nlat, nlon=nlon), lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype, verbose)

    def _check_distributed_isht(
        self, grid, lmax, batch_size, num_chan, vector, atol, rtol, mmax=None, lmmax=None, dtype=torch.float32, verbose=True, polar_exchange="reduce-scatter"
    ):
        """The distributed inverse SHT on ``grid``, a grid descriptor, against the serial one: output and input gradient."""

        set_seed(333)
        mmax = lmax if mmax is None else mmax

        B, C = batch_size, num_chan

        grid_desc = grid
        oversized = lmax is not None and lmax > grid_desc.max_recoverable_degree

        if vector:
            forward_transform_local = None if oversized else th.RealVectorSHT(grid_desc, lmax=lmax, mmax=mmax, lmmax=lmmax).to(device=self.device, dtype=dtype)
            backward_transform_local = th.InverseRealVectorSHT(grid_desc, lmax=lmax, mmax=mmax, lmmax=lmmax).to(device=self.device, dtype=dtype)
            backward_transform_dist = thd.DistributedInverseRealVectorSHT(grid_desc, lmax=lmax, mmax=mmax, lmmax=lmmax, polar_exchange=polar_exchange).to(
                device=self.device, dtype=dtype
            )
        else:
            forward_transform_local = None if oversized else th.RealSHT(grid_desc, lmax=lmax, mmax=mmax, lmmax=lmmax).to(device=self.device, dtype=dtype)
            backward_transform_local = th.InverseRealSHT(grid_desc, lmax=lmax, mmax=mmax, lmmax=lmmax).to(device=self.device, dtype=dtype)
            backward_transform_dist = thd.DistributedInverseRealSHT(grid_desc, lmax=lmax, mmax=mmax, lmmax=lmmax, polar_exchange=polar_exchange).to(device=self.device, dtype=dtype)

        # create tensors
        if forward_transform_local is not None:
            dummy_full = torch.randn((B, C, *((2,) if vector else ()), *grid_desc.shape), dtype=dtype, device=self.device)
            inp_full = forward_transform_local(dummy_full)
        else:
            # This is an inverse-only upsampling case; generate coefficients directly
            # so it does not invoke forward analysis beyond the latitude recovery limit.
            complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
            shape = (B, C, 2, lmax, mmax) if vector else (B, C, lmax, mmax)
            inp_full = torch.randn(shape, dtype=complex_dtype, device=self.device)
            inp_full[..., 0] = inp_full[..., 0].real
            if vector:
                inp_full[..., 0, :] = 0

        #############################################################
        # local transform
        #############################################################
        # FWD pass
        inp_full.requires_grad = True
        out_full = backward_transform_local(inp_full)

        # create grad for backward
        with torch.no_grad():
            # create full grad
            ograd_full = torch.randn_like(out_full)

        # BWD pass
        out_full.backward(ograd_full)

        # repeat once due to known irfft bug
        inp_full.grad = None
        out_full = backward_transform_local(inp_full)
        out_full.backward(ograd_full)
        igrad_full = inp_full.grad.clone()

        # distributed transform
        # FWD pass
        inp_local = self._split_helper(inp_full.detach().clone())
        inp_local.requires_grad = True
        out_local = backward_transform_dist(inp_local)

        # BWD pass
        ograd_local = self._split_spatial(ograd_full, backward_transform_dist)
        out_local = backward_transform_dist(inp_local)
        out_local.backward(ograd_local)
        igrad_local = inp_local.grad.clone()

        # Print diagnostics from rank 0 only; assert the all-reduced verdict on every
        # rank so a failure on any rank fails the test consistently (see reduce_success).
        verbose = verbose and self.world_rank == 0

        # evaluate FWD pass
        out_gather_full = self._gather_helper_bwd(out_local, backward_transform_dist)
        ok = compare_tensors("output", out_gather_full, out_full, atol=atol, rtol=rtol, verbose=verbose, ulps=8, report=verbose)
        self.assertTrue(reduce_success(ok, self.device), "output")

        # evaluate BWD pass
        igrad_gather_full = self._gather_helper_fwd(igrad_local, backward_transform_dist)
        ok = compare_tensors("gradients", igrad_gather_full, igrad_full, atol=atol, rtol=rtol, verbose=verbose, ulps=8, report=verbose)
        self.assertTrue(reduce_success(ok, self.device), "gradients")

    @parameterized.expand(
        [
            # nlat, nlon, lmax, grid, vector
            [32, 64, None, "equiangular", False],
            [32, 64, None, "legendre-gauss", False],
            [33, 64, None, "equiangular", False],
            [32, 64, 8, "equiangular", False],
            [32, 64, None, "equiangular", True],
            [33, 64, None, "legendre-gauss", True],
            [32, 64, 8, "equiangular", True],
            [32, 64, 24, "legendre-gauss", False, 9, 6],
            [32, 64, 24, "legendre-gauss", True, 9, 6],
            [33, 64, None, "fejer1", False],
            [32, 64, None, "fejer1", True],
        ],
        skip_on_empty=True,
    )
    def test_legendre_blocks(self, nlat, nlon, lmax, grid, vector, mmax=None, lmmax=None, verbose=False):
        """Each rank's precomputed Legendre buffer equals its slice of the serial one.

        The distributed transforms build only the block they keep rather than the whole
        table and discarding most of it, which means the recurrences are entered at an
        offset: the sectoral seed is walked up to the rank's first order and the three-term
        recurrence up to its first degree, storing nothing until then. This test isolates
        that from the transform itself, so an off-by-one in the offsets shows up here rather
        than as a diffuse accuracy failure in the round trip.

        Each rank checks only its own block against the corresponding cut-out of the serial
        construction, so there is no collective involved and a failure identifies the rank.

        Agreement is expected to be exact -- the restricted build performs the same
        elementwise operations on the same values -- so the tolerance is only insurance
        against a last-bit difference, far tighter than anything an indexing error survives.
        """

        set_seed(333)
        mmax = lmax if mmax is None else mmax

        if vector:
            fwd_dist = thd.DistributedRealVectorSHT(th.as_grid(grid, nlat=nlat, nlon=nlon), lmax=lmax, mmax=mmax, lmmax=lmmax).to(self.device)
            fwd_local = th.RealVectorSHT(th.as_grid(grid, nlat=nlat, nlon=nlon), lmax=lmax, mmax=mmax, lmmax=lmmax).to(self.device)
            inv_dist = thd.DistributedInverseRealVectorSHT(th.as_grid(grid, nlat=nlat, nlon=nlon), lmax=lmax, mmax=mmax, lmmax=lmmax).to(self.device)
            inv_local = th.InverseRealVectorSHT(th.as_grid(grid, nlat=nlat, nlon=nlon), lmax=lmax, mmax=mmax, lmmax=lmmax).to(self.device)
            fwd_buf, inv_buf = "weights", "dpct"
        else:
            fwd_dist = thd.DistributedRealSHT(th.as_grid(grid, nlat=nlat, nlon=nlon), lmax=lmax, mmax=mmax, lmmax=lmmax).to(self.device)
            fwd_local = th.RealSHT(th.as_grid(grid, nlat=nlat, nlon=nlon), lmax=lmax, mmax=mmax, lmmax=lmmax).to(self.device)
            inv_dist = thd.DistributedInverseRealSHT(th.as_grid(grid, nlat=nlat, nlon=nlon), lmax=lmax, mmax=mmax, lmmax=lmmax).to(self.device)
            inv_local = th.InverseRealSHT(th.as_grid(grid, nlat=nlat, nlon=nlon), lmax=lmax, mmax=mmax, lmmax=lmmax).to(self.device)
            fwd_buf, inv_buf = "weights", "pct"

        spectral_grid = th.truncate_sht(fwd_dist.grid, lmax, mmax, lmmax)
        self.assertIs(fwd_dist.grid_in, fwd_dist.grid)
        self.assertEqual(fwd_dist.grid_out, spectral_grid)
        self.assertEqual(inv_dist.grid_in, spectral_grid)
        self.assertIs(inv_dist.grid_out, inv_dist.grid)

        # offsets are recomputed here from the per-rank shape lists rather than read off the
        # transform, so a wrong offset in the construction is not masked by reusing it
        lat_off = sum(fwd_dist.lat_shapes[: self.polar_rank])
        lat_loc = fwd_dist.lat_shapes[self.polar_rank]
        l_off = sum(inv_dist.l_shapes[: self.polar_rank])
        l_loc = inv_dist.l_shapes[self.polar_rank]
        m_off = sum(fwd_dist.m_shapes[: self.azimuth_rank])
        m_loc = fwd_dist.m_shapes[self.azimuth_rank]

        # forward: local orders, all degrees, local latitudes -- (..., m, l, k)
        got = getattr(fwd_dist, fwd_buf)
        ref = getattr(fwd_local, fwd_buf)[..., m_off : m_off + m_loc, :, lat_off : lat_off + lat_loc]

        if verbose:
            print(f"forward block on rank ({self.polar_rank},{self.azimuth_rank}): {tuple(got.shape)} vs {tuple(ref.shape)}")

        self.assertEqual(tuple(got.shape), tuple(ref.shape), "forward block shape")
        ok = compare_tensors("forward legendre block", got, ref.contiguous(), atol=1e-14, rtol=1e-14, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "forward legendre block")

        # inverse: local orders, all latitudes, local degrees -- (..., m, k, l)
        got = getattr(inv_dist, inv_buf)
        ref = getattr(inv_local, inv_buf)[..., m_off : m_off + m_loc, :, l_off : l_off + l_loc]

        self.assertEqual(tuple(got.shape), tuple(ref.shape), "inverse block shape")
        ok = compare_tensors("inverse legendre block", got, ref.contiguous(), atol=1e-14, rtol=1e-14, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "inverse legendre block")

    @parameterized.expand([["DistributedRealSHT"], ["DistributedRealVectorSHT"]])
    def test_distributed_forward_rejects_oversized_gauss_degree(self, cls_name):
        """The distributed constructors validate on their own, so they are guarded separately."""
        grid = th.as_grid("legendre-gauss", nlat=8, nlon=16)
        lmax = grid.max_recoverable_degree + 1
        mmax = min(lmax, grid.max_azimuthal_order)
        with self.assertRaisesRegex(ValueError, "max_recoverable_degree"):
            getattr(thd, cls_name)(grid, lmax=lmax, mmax=mmax)

    @parameterized.expand(
        [
            [cls_name, buffer, polar_exchange]
            for polar_exchange in ("reduce-scatter", "transpose")
            for cls_name, buffer in [
                ("DistributedRealSHT", "weights"),
                ("DistributedInverseRealSHT", "pct"),
                ("DistributedRealVectorSHT", "weights"),
                ("DistributedInverseRealVectorSHT", "dpct"),
            ]
        ]
    )
    def test_identical_transforms_share_their_block(self, cls_name, buffer, polar_exchange):
        """
        Two identical distributed transforms hold one copy of this rank's block, and it is
        the block a transform of different bounds does not get; see torch_harmonics.cache.
        A transform with the other polar exchange shares it only where the two blocks are the
        same, on a single polar rank: otherwise one spans the polar axis and the other does not.
        """
        grid = th.as_grid("legendre-gauss", nlat=16, nlon=32)
        cls = getattr(thd, cls_name)
        a = cls(grid, block_size=3, polar_exchange=polar_exchange).to(self.device)
        b = cls(grid, block_size=3, polar_exchange=polar_exchange).to(self.device)
        other = cls(grid, lmax=10, mmax=10, block_size=3, polar_exchange=polar_exchange).to(self.device)
        tables = [getattr(a, name) for name in a._block_names]
        self.assertEqual([name.rsplit("_", 1)[0] for name in a._block_names], [buffer] * len(tables))
        self.assertGreater(len(tables), 1)
        for name, table in zip(a._block_names, tables):
            self.assertIs(getattr(b, name), table)
        self.assertFalse(any(getattr(other, name) is table for name in other._block_names for table in tables))

        crossed = cls(grid, block_size=3, polar_exchange="transpose" if polar_exchange == "reduce-scatter" else "reduce-scatter").to(self.device)
        shared = [getattr(crossed, name) is table for name, table in zip(crossed._block_names, tables)]
        self.assertEqual(shared, [self.grid_size_polar == 1] * len(tables))

    @parameterized.expand(
        [
            # nlat, nlon, grid, vector, inverse
            [33, 64, "equiangular", False, False],
            [33, 64, "legendre-gauss", False, False],
            [33, 64, "equiangular", True, False],
            [33, 64, "equiangular", False, True],
            [33, 64, "legendre-gauss", False, True],
            [33, 64, "equiangular", True, True],
        ],
        skip_on_empty=True,
    )
    def test_distributed_sht_double_backward(self, nlat, nlon, grid, vector, inverse, verbose=False):
        """Gradient of the penalty |dL/dx|^2 through the distributed (inverse) SHT, against the serial one.

        L is a cubic of the output, so its Hessian couples output points through the transform
        and the penalty gradient crosses both all-to-all transposes. float64, on uneven splits.

        No fp16/bf16 autocast cases: low precision is covered by test_bfloat16_autocast.
        """
        self._check_distributed_sht_double_backward(th.as_grid(grid, nlat=nlat, nlon=nlon), vector, inverse, verbose)

    def _check_distributed_sht_double_backward(self, grid, vector, inverse, verbose=False, polar_exchange="reduce-scatter"):
        """The penalty gradient through the distributed (inverse) SHT on ``grid``, a grid descriptor, against the serial one."""
        set_seed(333)
        B, C = 2, 3
        sht_cls = th.RealVectorSHT if vector else th.RealSHT
        dist_cls = thd.DistributedRealVectorSHT if vector else thd.DistributedRealSHT
        isht_cls = th.InverseRealVectorSHT if vector else th.InverseRealSHT
        idist_cls = thd.DistributedInverseRealVectorSHT if vector else thd.DistributedInverseRealSHT
        sht_local = sht_cls(grid).to(device=self.device, dtype=torch.float64)

        inp_full = torch.randn((B, C, *((2,) if vector else ()), *grid.shape), dtype=torch.float64, device=self.device)
        if inverse:
            inp_full = sht_local(inp_full).detach()
            transform_local = isht_cls(grid).to(device=self.device, dtype=torch.float64)
            transform_dist = idist_cls(grid, polar_exchange=polar_exchange).to(device=self.device, dtype=torch.float64)
            inp_local, gather_inp = self._split_helper(inp_full), self._gather_helper_fwd
        else:
            transform_local = sht_local
            transform_dist = dist_cls(grid, polar_exchange=polar_exchange).to(device=self.device, dtype=torch.float64)
            inp_local, gather_inp = self._split_spatial(inp_full, transform_dist), self._gather_helper_bwd

        def sq_norm(t):
            return torch.sum(torch.view_as_real(t) ** 2) if t.is_complex() else torch.sum(t * t)

        def cube(t):
            return torch.sum(torch.view_as_real(t) ** 3) if t.is_complex() else torch.sum(t**3)

        def penalty_grads(transform, x, reduce_fn):
            (g,) = torch.autograd.grad(reduce_fn(cube(transform(x))), x, create_graph=True)
            (h,) = torch.autograd.grad(reduce_fn(sq_norm(g)), x)
            return g.detach(), h

        def reduce_hw(t):
            return thd.reduce_from_azimuth_region(thd.reduce_from_polar_region(t))

        g_full, h_full = penalty_grads(transform_local, inp_full.clone().requires_grad_(True), lambda t: t)
        g_local, h_local = penalty_grads(transform_dist, inp_local.clone().requires_grad_(True), reduce_hw)

        verbose = verbose and self.world_rank == 0
        ok = compare_tensors("gradients", gather_inp(g_local, transform_dist), g_full, atol=0.0, rtol=0.0, ulps=8, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "gradients")
        ok = compare_tensors("penalty grad", gather_inp(h_local, transform_dist), h_full, atol=0.0, rtol=0.0, ulps=8, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "penalty grad")

    # -- polar_exchange="transpose" ------------------------------------------------------
    # The same checks with the polar contraction completed by transposes instead of a
    # reduce-scatter, on a selection of the rows above: both kinds of grid, even and uneven
    # splits, fewer channels than ranks, asymmetric truncation, float64 and Jacobi iterations.

    @parameterized.expand(
        [
            # nlat, nlon, lmax, batch_size, num_chan, grid, vector, atol, rtol, mmax, lmmax, dtype, iter
            [32, 64, None, 32, 8, "legendre-gauss", False, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "equiangular", False, 1e-5, 1e-6],
            [32, 64, None, 1, 1, "equiangular", False, 1e-5, 1e-5],
            [32, 64, None, 1, 1, "equiangular", True, 1e-5, 1e-5],
            [33, 64, None, 1, 10, "legendre-gauss", True, 1e-5, 1e-6],
            [32, 64, 24, 1, 10, "legendre-gauss", False, 1e-5, 1e-6, 9, 6],
            [32, 64, 24, 1, 10, "legendre-gauss", True, 1e-5, 1e-6, 9, 6],
            [33, 64, None, 2, 3, "equiangular", False, 1e-12, 1e-12, None, None, torch.float64],
            [33, 64, None, 2, 3, "fejer1", True, 1e-12, 1e-12, None, None, torch.float64],
            [32, 64, None, 2, 3, "legendre-gauss", False, 1e-12, 1e-12, None, None, torch.float64, 2],
            [32, 64, None, 2, 3, "legendre-gauss", True, 1e-12, 1e-12, None, None, torch.float64, 2],
        ],
        skip_on_empty=True,
    )
    def test_distributed_sht_transpose(self, nlat, nlon, lmax, batch_size, num_chan, grid, vector, atol, rtol, mmax=None, lmmax=None, dtype=torch.float32, iter=0, verbose=True):
        grid = th.as_grid(grid, nlat=nlat, nlon=nlon)
        self._check_distributed_sht(grid, lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype, verbose, iter=iter, polar_exchange="transpose")

    @parameterized.expand(
        [
            # nlat, nlon, lmax, batch_size, num_chan, grid, vector, atol, rtol, mmax, lmmax, dtype
            [32, 64, None, 32, 8, "legendre-gauss", False, 1e-5, 1e-6],
            [33, 64, None, 1, 10, "equiangular", False, 1e-5, 1e-6],
            [32, 64, None, 1, 1, "equiangular", False, 1e-5, 1e-5],
            [32, 64, None, 1, 1, "equiangular", True, 1e-5, 1e-5],
            [33, 64, None, 1, 10, "legendre-gauss", True, 1e-5, 1e-6],
            [33, 64, 65, 1, 10, "equiangular", False, 1e-5, 1e-6],
            [32, 64, 24, 1, 10, "legendre-gauss", True, 1e-5, 1e-6, 9, 6],
            [96, 192, 85, 1, 2, "legendre-gauss", False, 1e-10, 1e-10, 43, 43, torch.float64],
            [96, 192, 64, 1, 2, "legendre-gauss", True, 1e-10, 1e-10, 43, 43, torch.float64],
        ],
        skip_on_empty=True,
    )
    def test_distributed_isht_transpose(self, nlat, nlon, lmax, batch_size, num_chan, grid, vector, atol, rtol, mmax=None, lmmax=None, dtype=torch.float32, verbose=True):
        grid = th.as_grid(grid, nlat=nlat, nlon=nlon)
        self._check_distributed_isht(grid, lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype, verbose, polar_exchange="transpose")

    @parameterized.expand(
        [
            # nlat, nlon, grid, vector, inverse
            [33, 64, "legendre-gauss", False, False],
            [33, 64, "equiangular", True, False],
            [33, 64, "legendre-gauss", False, True],
            [33, 64, "equiangular", True, True],
        ],
        skip_on_empty=True,
    )
    def test_distributed_sht_transpose_double_backward(self, nlat, nlon, grid, vector, inverse, verbose=False):
        """The penalty gradient through the transposes, whose adjoints are transposes, see test_distributed_sht_double_backward."""
        self._check_distributed_sht_double_backward(th.as_grid(grid, nlat=nlat, nlon=nlon), vector, inverse, verbose, polar_exchange="transpose")

    @parameterized.expand(
        [["DistributedRealSHT", "weights"], ["DistributedInverseRealSHT", "pct"], ["DistributedRealVectorSHT", "weights"], ["DistributedInverseRealVectorSHT", "dpct"]]
    )
    def test_transpose_tables_span_the_polar_axis(self, cls_name, buffer):
        """
        Under "transpose" a rank's tables hold every latitude (analysis) or degree (synthesis)
        of its orders, the same on every polar rank, and the serial tables' rows of those orders.
        """
        grid = th.as_grid("legendre-gauss", nlat=17, nlon=32)
        cls = getattr(thd, cls_name)
        local_cls = getattr(th, cls_name.removeprefix("Distributed"))
        dist = cls(grid, block_size=3, polar_exchange="transpose").to(self.device)
        local = local_cls(grid, block_size=3).to(self.device)
        m_off, m_loc = dist.mmax_offset, dist.mmax_local
        got = getattr(dist, buffer)
        ref = getattr(local, buffer)[..., m_off : m_off + m_loc, :, :]
        self.assertEqual(tuple(got.shape), tuple(ref.shape))
        ok = compare_tensors(buffer, got, ref.contiguous(), atol=1e-14, rtol=1e-14, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), buffer)

    @parameterized.expand([[name] for name in ("DistributedRealSHT", "DistributedInverseRealSHT", "DistributedRealVectorSHT", "DistributedInverseRealVectorSHT")])
    def test_rejects_unknown_polar_exchange(self, cls_name):
        with self.assertRaisesRegex(ValueError, "polar_exchange"):
            getattr(thd, cls_name)(th.as_grid("legendre-gauss", nlat=8, nlon=16), polar_exchange="all-gather")

    # -- HEALPix -------------------------------------------------------------------------
    # The same checks as above on a HealpixGrid, row for row in the same order with nside in
    # place of nlat, nlon and the grid name. The rings are split into bands of about equal pixel
    # counts, so the synthesis reduce-scatter runs on ring counts that are not the natural
    # split. HEALPix has no azimuth split, so these skip on an azimuth group of more than one
    # rank. The float32 tolerances are those of the regular rows, see the note above them.

    @parameterized.expand(
        [
            # nside, lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype, iter
            # lmax automatically determined, 2 * nside
            [4, None, 2, 3, False, 1e-5, 1e-6],
            [8, None, 2, 3, False, 1e-5, 1e-6],
            [8, None, 2, 3, True, 1e-5, 1e-6],
            # fewer channels than the polar group size, see the regular rows
            [8, None, 1, 1, False, 1e-5, 1e-5],
            [8, None, 1, 1, True, 1e-5, 1e-5],
            # downsampling, and the largest degree HEALPix accepts, 3 * nside
            [8, 8, 2, 3, False, 1e-5, 1e-6],
            [8, 24, 2, 3, False, 1e-5, 1e-6],
            [8, 24, 2, 3, True, 1e-5, 1e-6],
            # asymmetric truncation
            [8, 16, 1, 4, False, 1e-5, 1e-6, 9, None],
            [8, 16, 1, 4, False, 1e-5, 1e-6, None, 5],
            [8, 16, 1, 4, True, 1e-5, 1e-6, 9, 5],
            # float64
            [8, None, 2, 3, False, 1e-12, 1e-12, None, None, torch.float64],
            [8, 24, 2, 3, True, 1e-12, 1e-12, None, None, torch.float64],
            # Jacobi iterations, each a distributed synthesis and analysis more
            [8, None, 2, 3, False, 1e-12, 1e-12, None, None, torch.float64, 2],
            [8, None, 2, 3, True, 1e-12, 1e-12, None, None, torch.float64, 2],
        ],
        skip_on_empty=True,
    )
    def test_distributed_sht_healpix(self, nside, lmax, batch_size, num_chan, vector, atol, rtol, mmax=None, lmmax=None, dtype=torch.float32, iter=0, verbose=True):
        if self.grid_size_azimuth > 1:
            self.skipTest("HEALPix decomposes along latitude only")
        self._check_distributed_sht(th.HealpixGrid(nside=nside), lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype, verbose, iter=iter)

    @parameterized.expand(
        [
            # nside, lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype
            [4, None, 2, 3, False, 1e-5, 1e-6],
            [8, None, 2, 3, False, 1e-5, 1e-6],
            [8, None, 2, 3, True, 1e-5, 1e-6],
            [8, None, 1, 1, False, 1e-5, 1e-5],
            [8, None, 1, 1, True, 1e-5, 1e-5],
            [8, 8, 2, 3, False, 1e-5, 1e-6],
            [8, 24, 2, 3, False, 1e-5, 1e-6],
            [8, 24, 2, 3, True, 1e-5, 1e-6],
            [8, 16, 1, 4, False, 1e-5, 1e-6, 9, None],
            [8, 16, 1, 4, False, 1e-5, 1e-6, None, 5],
            [8, 16, 1, 4, True, 1e-5, 1e-6, 9, 5],
            [8, None, 2, 3, False, 1e-12, 1e-12, None, None, torch.float64],
            [8, 24, 2, 3, True, 1e-12, 1e-12, None, None, torch.float64],
        ],
        skip_on_empty=True,
    )
    def test_distributed_isht_healpix(self, nside, lmax, batch_size, num_chan, vector, atol, rtol, mmax=None, lmmax=None, dtype=torch.float32, verbose=True):
        if self.grid_size_azimuth > 1:
            self.skipTest("HEALPix decomposes along latitude only")
        self._check_distributed_isht(th.HealpixGrid(nside=nside), lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype, verbose)

    @parameterized.expand(
        [
            # nside, vector, inverse
            [8, False, False],
            [8, True, False],
            [8, False, True],
            [8, True, True],
        ],
        skip_on_empty=True,
    )
    def test_distributed_sht_healpix_double_backward(self, nside, vector, inverse, verbose=False):
        """
        The penalty gradient through the distributed (inverse) SHT on HEALPix, see test_distributed_sht_double_backward.

        The synthesis reduce-scatter splits the rings by pixel count, not evenly, and its adjoint
        is an all-gather whose own adjoint must scatter back by the same shapes.
        """
        if self.grid_size_azimuth > 1:
            self.skipTest("HEALPix decomposes along latitude only")
        self._check_distributed_sht_double_backward(th.HealpixGrid(nside=nside), vector, inverse, verbose)

    @parameterized.expand(
        [
            # nside, lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype, iter
            [8, None, 2, 3, False, 1e-5, 1e-6],
            [8, None, 1, 1, True, 1e-5, 1e-5],
            [8, 16, 1, 4, True, 1e-5, 1e-6, 9, 5],
            [8, 24, 2, 3, True, 1e-12, 1e-12, None, None, torch.float64],
            [8, None, 2, 3, False, 1e-12, 1e-12, None, None, torch.float64, 2],
        ],
        skip_on_empty=True,
    )
    def test_distributed_sht_healpix_transpose(self, nside, lmax, batch_size, num_chan, vector, atol, rtol, mmax=None, lmmax=None, dtype=torch.float32, iter=0, verbose=True):
        """The transposes on bands of rings split by pixel count rather than evenly."""
        if self.grid_size_azimuth > 1:
            self.skipTest("HEALPix decomposes along latitude only")
        grid = th.HealpixGrid(nside=nside)
        self._check_distributed_sht(grid, lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype, verbose, iter=iter, polar_exchange="transpose")
        if iter == 0:
            self._check_distributed_isht(grid, lmax, batch_size, num_chan, vector, atol, rtol, mmax, lmmax, dtype, verbose, polar_exchange="transpose")

    @parameterized.expand(
        [
            # grid, shape, vector, inverse, polar_exchange
            [grid, shape, vector, inverse, polar_exchange]
            for grid, shape in (("equiangular", (17, 32)), ("legendre-gauss", (16, 32)), ("healpix", (4,)))
            for vector in (False, True)
            for inverse in (False, True)
            for polar_exchange in ("reduce-scatter", "transpose")
        ],
        skip_on_empty=True,
    )
    def test_bfloat16_autocast(self, grid_type, shape, vector, inverse, polar_exchange, verbose=False):
        """
        Under bfloat16 autocast the distributed (inverse) SHT runs and matches the serial one.

        The Legendre contraction runs in bfloat16 and the complex coefficients and FFTs in float32
        (there is no complex bfloat16), so the distributed transform assembles the coefficients
        from bfloat16 parts after exchanging them. Output and input gradient each to a few ULPs
        of bfloat16: both sides round the contraction's operands and output to bfloat16, and the
        distributed one sums bfloat16 partial contractions of its ranks.

        Only meaningful on CUDA: CPU autocast runs torch.view_as_complex in float32, so on gloo
        the distributed transform assembled bfloat16 parts even before it handled them itself.
        """
        if grid_type == "healpix" and self.grid_size_azimuth > 1:
            self.skipTest("HEALPix decomposes along latitude only")
        set_seed(333)
        grid = th.HealpixGrid(nside=shape[0]) if grid_type == "healpix" else th.as_grid(grid_type, nlat=shape[0], nlon=shape[1])
        names = ("InverseReal" if inverse else "Real") + ("VectorSHT" if vector else "SHT")
        serial = getattr(th, names)(grid).to(self.device)
        distributed = getattr(thd, "Distributed" + names)(grid, polar_exchange=polar_exchange).to(self.device)
        analysis = (th.RealVectorSHT if vector else th.RealSHT)(grid).to(self.device)

        field = torch.randn(2, 3, *((2,) if vector else ()), *grid.shape, device=self.device)
        inp_full = analysis(field).detach() if inverse else field
        split, gather_out, gather_in = (
            (self._split_helper, self._gather_helper_bwd, self._gather_helper_fwd)
            if inverse
            else (lambda t: self._split_spatial(t, distributed), self._gather_helper_fwd, self._gather_helper_bwd)
        )

        inp_full = inp_full.clone().requires_grad_()
        inp_local = split(inp_full.detach()).clone().requires_grad_()
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            out_full = serial(inp_full)
            out_local = distributed(inp_local)
        ograd_full = torch.randn_like(out_full)
        out_full.backward(ograd_full)
        out_local.backward(self._split_spatial(ograd_full, distributed) if inverse else self._split_helper(ograd_full))

        verbose = verbose and self.world_rank == 0
        checks = (
            ("output", gather_out(out_local, distributed), out_full),
            ("input gradient", gather_in(inp_local.grad, distributed), inp_full.grad),
        )
        failed = []
        for name, actual, reference in checks:
            if actual.is_complex():
                actual, reference = torch.view_as_real(actual), torch.view_as_real(reference)
            ok = compare_tensors(name, actual, reference, atol=0.0, rtol=0.0, ulps=_BFLOAT16_ULPS, eps_dtype=torch.bfloat16, verbose=verbose, report=verbose)
            if not reduce_success(ok, self.device):
                failed.append(name)
        self.assertEqual(failed, [], f"the distributed transform under bfloat16 autocast does not match the serial one in: {', '.join(failed)}")

    @parameterized.expand([[name] for name in ("DistributedRealSHT", "DistributedInverseRealSHT", "DistributedRealVectorSHT", "DistributedInverseRealVectorSHT")])
    def test_unknown_norm_is_rejected(self, cls_name):
        """An unknown normalization raises at construction, as in the serial transforms."""
        with self.assertRaisesRegex(ValueError, "'bogus'"):
            getattr(thd, cls_name)(th.as_grid("equiangular", nlat=16, nlon=32), norm="bogus")

    @parameterized.expand([[name] for name in ("DistributedRealSHT", "DistributedInverseRealSHT", "DistributedRealVectorSHT", "DistributedInverseRealVectorSHT")])
    def test_healpix_refuses_an_azimuthal_decomposition(self, cls_name):
        """Rings differ in length, so there is no longitude axis to split: the transform says so at construction."""
        if self.grid_size_azimuth == 1:
            self.skipTest("needs an azimuth group of more than one rank")
        with self.assertRaises(NotImplementedError):
            getattr(thd, cls_name)(th.HealpixGrid(nside=8))
