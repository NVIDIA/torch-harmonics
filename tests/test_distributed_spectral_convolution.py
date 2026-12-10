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

import math
import unittest
from unittest import mock

import torch
from parameterized import parameterized
from testutils import (
    ShardedFieldMixin,
    amp_ulps,
    compare_tensors,
    make_grid,
    maybe_autocast,
    reduce_success,
    set_seed,
    setup_class_from_context,
    setup_module,
    split_tensor_dim,
    split_tensor_spatial,
    teardown_module,
)

import torch_harmonics as th
import torch_harmonics.distributed as thd

# shared state
_DIST_CTX = {}


def setUpModule():
    setup_module(_DIST_CTX)


def tearDownModule():
    teardown_module(_DIST_CTX)


class TestDistributedSpectralConvolution(ShardedFieldMixin, unittest.TestCase):
    """Compare SpectralConvS2 with DistributedSpectralConvS2 (CPU/CUDA if available)."""

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    @parameterized.expand([[False], [True]], skip_on_empty=True)
    def test_float64_precision(self, bias, verbose=False):
        """Preserve float64 precision with two input channels and optional spectral bias."""
        grid = th.as_grid("legendre-gauss", nlat=8, nlon=16)
        conv = thd.DistributedSpectralConvS2(grid, grid, in_channels=2, out_channels=2, bias=bias).to(self.device)

        owns_constant_mode = self.polar_rank == 0 and self.azimuth_rank == 0
        with torch.no_grad():
            identity = torch.eye(2, device=self.device, dtype=conv.weight.dtype).reshape(1, 2, 2, 1)
            conv.weight.copy_(identity.expand_as(conv.weight))
            if bias and owns_constant_mode:
                conv.spectral_bias[..., 0, 0] = 0.125

        value = 1.0 + 1e-9
        x = torch.full((1, 2, *conv.sht.shard.shape), value, device=self.device, dtype=torch.float64, requires_grad=True)
        quad = grid.point_weights(torch.float64).reshape(grid.shape).to(self.device) / (4.0 * math.pi)
        quad = self.split_field(quad, conv.isht.shard)
        y = conv(x)
        (y * quad).sum().backward()

        # Only the rank that holds Y_00 contributes to the parameter gradients.
        scale = 1.0
        if bias:
            scale += 0.125 * math.sqrt(4.0 * math.pi)
        expected = torch.full_like(y, value * scale)
        expected_input_grad = scale * quad.expand_as(x)
        expected_weight_grad = torch.zeros_like(conv.weight)
        if owns_constant_mode:
            expected_weight_grad[..., 0] = value * scale

        verbose = verbose and self.world_rank == 0
        ok = compare_tensors("float64 input gradient", x.grad, expected_input_grad, atol=1e-13, rtol=0.0, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "float64 input gradient")
        ok = compare_tensors("float64 output", y, expected, atol=1e-13, rtol=0.0, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "float64 output")
        ok = compare_tensors("weight gradient", conv.weight.grad, expected_weight_grad, atol=1e-13, rtol=0.0, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "weight gradient")
        if bias:
            expected_bias_grad = torch.zeros_like(conv.spectral_bias)
            if owns_constant_mode:
                expected_bias_grad[..., 0, 0] = value * math.sqrt(4.0 * math.pi)
            ok = compare_tensors("spectral bias gradient", conv.spectral_bias.grad, expected_bias_grad, atol=1e-13, rtol=0.0, verbose=verbose)
            self.assertTrue(reduce_success(ok, self.device), "spectral bias gradient")

    @parameterized.expand([["complex-degree"], ["driscoll-healy"], ["diagonal"]], skip_on_empty=True)
    def test_weight_initialization_matches_serial(self, operator_type, verbose=False):
        """Each rank applies the initialization scale for its own spectral slice."""
        grid = th.as_grid("legendre-gauss", nlat=32, nlon=64)
        channels = 16
        kwargs = {} if operator_type == "complex-degree" else {"operator_type": operator_type}
        # with ones for the random numbers the weights are the scale factors themselves
        with mock.patch("torch.randn", side_effect=lambda *args, **kwargs: torch.ones(*args, **kwargs)):
            conv_local = th.SpectralConvS2(grid, grid, in_channels=channels, out_channels=channels, **kwargs)
            conv_dist = thd.DistributedSpectralConvS2(grid, grid, in_channels=channels, out_channels=channels, **kwargs)
        expected_scale = torch.full_like(conv_dist.weight, math.sqrt(1.0 / channels))
        if operator_type == "diagonal":
            expected = split_tensor_spatial(
                conv_local.weight, polar_size=self.grid_size_polar, azimuth_size=self.grid_size_azimuth, polar_rank=self.polar_rank, azimuth_rank=self.azimuth_rank
            )
            if self.azimuth_rank == 0:
                expected_scale[..., 0] *= math.sqrt(2.0)
        else:
            expected = split_tensor_dim(conv_local.weight, dim=-1, dimsize=self.grid_size_polar, dimrank=self.polar_rank)
            if operator_type == "complex-degree" and self.polar_rank == 0:
                expected_scale[..., 0] *= math.sqrt(2.0)
        expected_dtype = torch.float32 if operator_type == "driscoll-healy" else torch.complex64
        self.assertTrue(reduce_success(conv_dist.weight.dtype == expected_dtype, self.device), "weight dtype")
        verbose = verbose and self.world_rank == 0
        for name, reference in (("serial weight slice", expected), ("spectral weight initialization", expected_scale)):
            ok = compare_tensors(name, conv_dist.weight, reference, atol=0.0, rtol=0.0, verbose=verbose)
            self.assertTrue(reduce_success(ok, self.device), name)

    @parameterized.expand(
        [
            ["driscoll-healy", torch.float64, "reduce-scatter"],
            ["complex-degree", torch.float64, "reduce-scatter"],
            ["diagonal", torch.float64, "reduce-scatter"],
            ["driscoll-healy", torch.float16, "reduce-scatter"],
            ["driscoll-healy", torch.bfloat16, "reduce-scatter"],
            ["driscoll-healy", torch.float64, "transpose"],
            ["complex-degree", torch.float64, "transpose"],
            ["diagonal", torch.float64, "transpose"],
        ],
        skip_on_empty=True,
    )
    def test_operator_type_matches_serial(self, operator_type, dtype, polar_exchange, verbose=False):
        set_seed(333)
        grid = th.as_grid("legendre-gauss", nlat=12, nlon=24)
        kwargs = dict(in_channels=4, out_channels=6, num_groups=2, lmax=9, mmax=7, lmmax=6, bias=True, operator_type=operator_type)
        serial = th.SpectralConvS2(grid, grid, **kwargs).to(self.device)
        parallel = thd.DistributedSpectralConvS2(grid, grid, polar_exchange=polar_exchange, **kwargs).to(self.device)
        sharding = dict(polar_size=self.grid_size_polar, azimuth_size=self.grid_size_azimuth, polar_rank=self.polar_rank, azimuth_rank=self.azimuth_rank)
        with torch.no_grad():
            set_seed(333)
            serial.spectral_bias.normal_(std=0.01)
            if operator_type == "diagonal":
                local_weight = split_tensor_spatial(serial.weight, **sharding)
            else:
                local_weight = split_tensor_dim(serial.weight, dim=-1, dimsize=self.grid_size_polar, dimrank=self.polar_rank)
            parallel.weight.copy_(local_weight)
            parallel.spectral_bias.copy_(split_tensor_spatial(serial.spectral_bias, **sharding))

        compute_dtype = torch.promote_types(dtype, torch.float32)
        field = torch.randn(1, 4, *grid.shape, dtype=compute_dtype, device=self.device, requires_grad=True)
        gradient = torch.randn(1, 6, *grid.shape, dtype=compute_dtype, device=self.device)
        local_field = self.split_field(field.detach(), parallel.sht.shard).requires_grad_()
        with maybe_autocast(self.device.type, dtype):
            expected = serial(field)
        expected.backward(gradient)
        with maybe_autocast(self.device.type, dtype):
            actual = parallel(local_field)
        actual.backward(self.split_field(gradient, parallel.isht.shard))

        thd.reduce_parameter_gradients(parallel)
        weight_grad = parallel.weight.grad
        if operator_type == "diagonal":
            expected_weight_grad = split_tensor_spatial(serial.weight.grad, **sharding)
        else:
            expected_weight_grad = split_tensor_dim(serial.weight.grad, dim=-1, dimsize=self.grid_size_polar, dimrank=self.polar_rank)
        verbose = verbose and self.world_rank == 0
        amp_budget = amp_ulps(dtype)
        for name, value, reference in (
            ("output", self.gather_field(actual, parallel.isht.shard), expected),
            ("input gradient", self.gather_field(local_field.grad, parallel.sht.shard), field.grad),
            ("weight gradient", weight_grad, expected_weight_grad),
            ("bias gradient", parallel.spectral_bias.grad, split_tensor_spatial(serial.spectral_bias.grad, **sharding)),
        ):
            ok = compare_tensors(name, value, reference, atol=0.0, rtol=0.0, ulps=amp_budget or 8, eps_dtype=dtype if amp_budget else None, verbose=verbose)
            self.assertTrue(reduce_success(ok, self.device), name)

    @parameterized.expand(
        [
            # no bias
            [(64, 128), (64, 128), 4, 8, 1, "equiangular", "equiangular", False, 1e-6, 1e-6],
            [(65, 128), (65, 128), 4, 8, 1, "equiangular", "equiangular", False, 1e-6, 1e-6],
            [(64, 128), (32, 64), 4, 8, 1, "equiangular", "equiangular", False, 1e-6, 1e-6],
            [(65, 128), (33, 64), 4, 8, 1, "equiangular", "equiangular", False, 1e-6, 1e-6],
            [(33, 64), (65, 128), 4, 8, 1, "equiangular", "equiangular", False, 1e-6, 1e-6],
            [(64, 128), (64, 128), 4, 8, 1, "equiangular", "legendre-gauss", False, 1e-6, 1e-6],
            [(65, 128), (65, 128), 4, 8, 1, "equiangular", "legendre-gauss", False, 1e-6, 1e-6],
            # fewer channels than the polar group size (gh #207): B*C is padded inside the
            # internal (i)SHT. batch_size=1 so B*C is just num_chan. Looser tolerance because
            # padding pushes the channel GEMM into the batch>=2 regime the serial path does
            # not use (see test_distributed_sht), a benign ~1e-6 fp32 rounding shift.
            [(64, 128), (64, 128), 1, 1, 1, "equiangular", "equiangular", False, 1e-5, 1e-5],
            [(64, 128), (64, 128), 1, 2, 1, "equiangular", "equiangular", False, 1e-5, 1e-5],
            [(64, 128), (64, 128), 1, 1, 1, "equiangular", "legendre-gauss", False, 1e-5, 1e-5],
            # with bias
            [(64, 128), (64, 128), 4, 8, 1, "equiangular", "equiangular", True, 1e-6, 1e-6],
            [(65, 128), (65, 128), 4, 8, 1, "equiangular", "equiangular", True, 1e-6, 1e-6],
            [(64, 128), (32, 64), 4, 8, 1, "equiangular", "equiangular", True, 1e-6, 1e-6],
            [(65, 128), (33, 64), 4, 8, 1, "equiangular", "equiangular", True, 1e-6, 1e-6],
            [(33, 64), (65, 128), 4, 8, 1, "equiangular", "equiangular", True, 1e-6, 1e-6],
            [(64, 128), (64, 128), 4, 8, 1, "equiangular", "legendre-gauss", True, 1e-6, 1e-6],
            [(65, 128), (65, 128), 4, 8, 1, "equiangular", "legendre-gauss", True, 1e-6, 1e-6],
            # fewer channels than the polar group size (gh #207), with bias
            [(64, 128), (64, 128), 1, 1, 1, "equiangular", "equiangular", True, 1e-5, 1e-5],
            [(64, 128), (64, 128), 1, 2, 1, "equiangular", "equiangular", True, 1e-5, 1e-5],
            # HEALPix, on one side or both; shapes are (nside,)
            [(16,), (16,), 4, 8, 1, "healpix", "healpix", False, 1e-6, 1e-6],
            [(16,), (8,), 4, 8, 2, "healpix", "healpix", True, 1e-6, 1e-6],
            [(16,), (33, 64), 4, 8, 1, "healpix", "equiangular", True, 1e-6, 1e-6],
            [(32, 64), (16,), 4, 8, 1, "legendre-gauss", "healpix", False, 1e-6, 1e-6],
            [(16,), (16,), 1, 1, 1, "healpix", "healpix", True, 1e-5, 1e-5],
        ],
        skip_on_empty=True,
    )
    def test_distributed_spectral_conv(self, in_shape, out_shape, batch_size, num_chan, num_groups, grid_in, grid_out, bias, atol, rtol, verbose=True):

        set_seed(333)

        B, C = batch_size, num_chan
        gin, gout = make_grid(grid_in, in_shape), make_grid(grid_out, out_shape)
        self.skip_unless_decomposable(gin, gout)

        conv_local = th.SpectralConvS2(gin, gout, in_channels=C, out_channels=C, num_groups=num_groups, bias=bias).to(self.device)
        conv_dist = thd.DistributedSpectralConvS2(gin, gout, in_channels=C, out_channels=C, num_groups=num_groups, bias=bias).to(self.device)

        # copy weights: split local weight along l dimension
        with torch.no_grad():
            weight_split = split_tensor_dim(conv_local.weight.clone(), dim=-1, dimsize=self.grid_size_polar, dimrank=self.polar_rank)
            conv_dist.weight.copy_(weight_split)
            if bias:
                bias_split = split_tensor_spatial(
                    conv_local.spectral_bias.clone(),
                    lat_dim=-2,
                    lon_dim=-1,
                    polar_size=self.grid_size_polar,
                    azimuth_size=self.grid_size_azimuth,
                    polar_rank=self.polar_rank,
                    azimuth_rank=self.azimuth_rank,
                )
                conv_dist.spectral_bias.copy_(bias_split)

        # generate input tensor. Reseed first: the distributed weight holds only the local l
        # slice, so with an uneven l split every rank drew a different number of random
        # numbers above, and the ranks would otherwise each generate a different input
        set_seed(333)
        inp_full = torch.randn((B, C, *gin.shape), dtype=torch.float32, device=self.device)

        # local forward/backward
        inp_full.requires_grad = True
        out_full = conv_local(inp_full)
        ograd_full = torch.randn_like(out_full)
        out_full.backward(ograd_full)
        igrad_full = inp_full.grad.clone()

        # distributed forward/backward
        inp_local = self.split_field(inp_full.detach().clone(), conv_dist.sht.shard)
        inp_local.requires_grad = True
        out_local = conv_dist(inp_local)
        ograd_local = self.split_field(ograd_full, conv_dist.isht.shard)
        out_local.backward(ograd_local)
        igrad_local = inp_local.grad.clone()

        # Print diagnostics from rank 0 only; assert the all-reduced verdict on every
        # rank so a failure on any rank fails the test consistently (see reduce_success).
        verbose = verbose and self.world_rank == 0

        out_gather_full = self.gather_field(out_local, conv_dist.isht.shard)
        ok = compare_tensors("output", out_gather_full, out_full, atol=atol, rtol=rtol, verbose=verbose, ulps=8)
        self.assertTrue(reduce_success(ok, self.device), "output")

        igrad_gather_full = self.gather_field(igrad_local, conv_dist.sht.shard)
        ok = compare_tensors("gradients", igrad_gather_full, igrad_full, atol=atol, rtol=rtol, verbose=verbose, ulps=8)
        self.assertTrue(reduce_success(ok, self.device), "gradients")

    @parameterized.expand(
        [
            # in_shape, out_shape, grid_in, grid_out, lmax, mmax, lmmax, bias
            [(64, 128), (64, 128), "legendre-gauss", "legendre-gauss", 40, None, None, False],  # triangular, only lmax
            [(64, 128), (64, 128), "legendre-gauss", "legendre-gauss", 48, 20, None, True],  # rectangular
            [(64, 128), (64, 128), "legendre-gauss", "legendre-gauss", 48, 20, 20, True],  # rhomboidal
            [(65, 128), (33, 64), "equiangular", "equiangular", 17, 9, 5, True],  # downsampling, odd bounds
            [(33, 64), (64, 128), "equiangular", "legendre-gauss", None, None, 7, False],  # default bounds + lmmax
            [(16,), (16,), "healpix", "healpix", 40, 20, None, True],  # HEALPix, rectangular up to 3 * nside
            [(16,), (32, 64), "healpix", "legendre-gauss", None, None, 9, True],  # HEALPix to regular, default bounds + lmmax
        ],
        skip_on_empty=True,
    )
    def test_distributed_spectral_conv_truncation(self, in_shape, out_shape, grid_in, grid_out, lmax, mmax, lmmax, bias, verbose=True):
        """Serial and distributed layers built with the same (lmax, mmax, lmmax) agree."""

        set_seed(333)

        B, C, num_groups = 2, 4, 2
        gin, gout = make_grid(grid_in, in_shape), make_grid(grid_out, out_shape)
        self.skip_unless_decomposable(gin, gout)
        trunc = dict(lmax=lmax, mmax=mmax, lmmax=lmmax)

        conv_local = th.SpectralConvS2(gin, gout, in_channels=C, out_channels=C, num_groups=num_groups, bias=bias, **trunc).to(self.device)
        # a nonzero bias so its support is exercised too. Drawn before the distributed layer is
        # built: that draws only the local l slice of its weight, so with an uneven l split the
        # ranks leave the generator in different states, and a bias drawn afterwards would differ
        if bias:
            with torch.no_grad():
                conv_local.spectral_bias.copy_(torch.randn_like(conv_local.spectral_bias))
        conv_dist = thd.DistributedSpectralConvS2(gin, gout, in_channels=C, out_channels=C, num_groups=num_groups, bias=bias, **trunc).to(self.device)

        self.assertEqual((conv_dist.lmax, conv_dist.mmax, conv_dist.lmmax), (conv_local.lmax, conv_local.mmax, conv_local.lmmax))
        self.assertEqual(conv_dist.sht.grid_out, conv_local.sht.grid_out)

        # copy weights: split along l
        with torch.no_grad():
            weight_split = split_tensor_dim(conv_local.weight.clone(), dim=-1, dimsize=self.grid_size_polar, dimrank=self.polar_rank)
            conv_dist.weight.copy_(weight_split)
            if bias:
                bias_split = split_tensor_spatial(
                    conv_local.spectral_bias.clone(),
                    lat_dim=-2,
                    lon_dim=-1,
                    polar_size=self.grid_size_polar,
                    azimuth_size=self.grid_size_azimuth,
                    polar_rank=self.polar_rank,
                    azimuth_rank=self.azimuth_rank,
                )
                conv_dist.spectral_bias.copy_(bias_split)

        # reseed: the ranks drew different amounts of random numbers above, see test_distributed_spectral_conv
        set_seed(333)
        inp_full = torch.randn((B, C, *gin.shape), dtype=torch.float32, device=self.device)

        inp_full.requires_grad = True
        out_full = conv_local(inp_full)
        ograd_full = torch.randn_like(out_full)
        out_full.backward(ograd_full)
        igrad_full = inp_full.grad.clone()

        inp_local = self.split_field(inp_full.detach().clone(), conv_dist.sht.shard)
        inp_local.requires_grad = True
        out_local = conv_dist(inp_local)
        out_local.backward(self.split_field(ograd_full, conv_dist.isht.shard))
        igrad_local = inp_local.grad.clone()

        verbose = verbose and self.world_rank == 0

        out_gather_full = self.gather_field(out_local, conv_dist.isht.shard)
        ok = compare_tensors("output", out_gather_full, out_full, atol=1e-6, rtol=1e-6, verbose=verbose, ulps=8)
        self.assertTrue(reduce_success(ok, self.device), "output")

        igrad_gather_full = self.gather_field(igrad_local, conv_dist.sht.shard)
        ok = compare_tensors("input gradients", igrad_gather_full, igrad_full, atol=1e-6, rtol=1e-6, verbose=verbose, ulps=8)
        self.assertTrue(reduce_success(ok, self.device), "input gradients")

    @parameterized.expand(
        [
            ["healpix", "healpix"],
            ["healpix", "equiangular"],
            ["equiangular", "healpix"],
        ]
    )
    def test_healpix_refuses_an_azimuthal_decomposition(self, grid_in, grid_out):
        """A HEALPix grid on either side cannot be cut along the azimuth; the layer says so at construction."""
        if self.grid_size_azimuth == 1:
            self.skipTest("needs an azimuth group of more than one rank")
        gin = make_grid(grid_in, (8,) if grid_in == "healpix" else (17, 32))
        gout = make_grid(grid_out, (8,) if grid_out == "healpix" else (17, 32))
        with self.assertRaises(NotImplementedError):
            thd.DistributedSpectralConvS2(gin, gout, in_channels=4, out_channels=4)
