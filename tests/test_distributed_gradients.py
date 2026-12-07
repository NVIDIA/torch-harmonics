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
reduce_parameter_gradients: after it, every parameter gradient of a spatially distributed
model is the serial model's, cut into this rank's piece where the parameter is split.
"""

import copy
import unittest

import torch
import torch.distributed as dist
import torch.nn as nn
from parameterized import parameterized
from testutils import (
    ShardedFieldMixin,
    compare_tensors,
    param_grad_ulps,
    range_atol,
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


class _Model(nn.Module):
    """A small model of distributed (or serial) layers and one layer of the user's own, ending in an integral; four channels, at least one per azimuth rank, as the distributed DISCO convolutions need."""

    def __init__(self, grid, ns, operator_type, attention):
        super().__init__()
        self.conv = ns["conv"](grid, grid, 4, 4, kernel_shape=3)
        self.pointwise = nn.Conv1d(4, 4, 1) if isinstance(grid, th.HealpixGrid) else nn.Conv2d(4, 4, 1)
        self.spectral = ns["spectral"](grid, grid, 4, 4, operator_type=operator_type, bias=True)
        self.attention = ns["attention"](grid_in=grid, grid_out=grid, in_channels=4, num_heads=2) if attention else None
        self.transpose = ns["transpose"](grid, grid, 4, 4, kernel_shape=3)
        self.integral = ns["quadrature"](grid, normalize=True)

    def forward(self, x):
        x = self.pointwise(torch.tanh(self.conv(x)))
        x = self.spectral(x)
        if self.attention is not None:
            x = self.attention(x)
        return self.integral(self.transpose(x) ** 2).sum()


_SERIAL = dict(conv=th.DiscreteContinuousConvS2, transpose=th.DiscreteContinuousConvTransposeS2, spectral=th.SpectralConvS2, quadrature=th.QuadratureS2)
_DISTRIBUTED = dict(
    conv=thd.DistributedDiscreteContinuousConvS2,
    transpose=thd.DistributedDiscreteContinuousConvTransposeS2,
    spectral=thd.DistributedSpectralConvS2,
    quadrature=thd.DistributedQuadratureS2,
)


class TestReduceParameterGradients(ShardedFieldMixin, unittest.TestCase):
    """The distributed model's gradients, reduced, against the serial model's (CPU/CUDA if available)."""

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    def _piece(self, name, serial, distributed):
        """This rank's piece of a serial parameter (or its gradient): the spectral convolution splits its weights along l, and m in diagonal mode, and its bias along l and m."""
        if name.startswith("spectral."):
            sharding = dict(polar_size=self.grid_size_polar, azimuth_size=self.grid_size_azimuth, polar_rank=self.polar_rank, azimuth_rank=self.azimuth_rank)
            if name == "spectral.spectral_bias" or distributed.spectral.operator_type == "diagonal":
                return split_tensor_spatial(serial, **sharding)
            return split_tensor_dim(serial, dim=-1, dimsize=self.grid_size_polar, dimrank=self.polar_rank)
        return serial

    @parameterized.expand(
        [
            [grid, shape, operator_type, attention]
            for grid, shape in (("equiangular", (17, 32)), ("healpix", (4,)))
            for operator_type in ("complex-degree", "driscoll-healy", "diagonal")
            for attention in (False, True)
        ],
        skip_on_empty=True,
    )
    def test_gradients_match_serial(self, grid_type, shape, operator_type, attention, verbose=False):
        """Each parameter's gradient, reduced, is the serial one; reported individually."""
        grid = th.HealpixGrid(nside=shape[0]) if grid_type == "healpix" else th.as_grid(grid_type, nlat=shape[0], nlon=shape[1])
        self.skip_unless_decomposable(grid)
        set_seed(333)
        serial = _Model(grid, dict(_SERIAL, attention=th.AttentionS2), operator_type, attention).to(self.device)
        distributed = _Model(grid, dict(_DISTRIBUTED, attention=thd.DistributedAttentionS2), operator_type, attention).to(self.device)
        with torch.no_grad():
            for name, param in distributed.named_parameters():
                param.copy_(self._piece(name, dict(serial.named_parameters())[name], distributed))

        # the same input on every rank: building the distributed model draws a different
        # number of random values on each, the local weights differing in shape
        set_seed(334)
        x = torch.randn(2, 4, *grid.shape, device=self.device)
        serial(x).backward()
        distributed(self.split_field(x, distributed.conv.shard_in)).backward()
        thd.reduce_parameter_gradients(distributed)

        failed = []
        serial_params = dict(serial.named_parameters())
        for name, param in distributed.named_parameters():
            full = serial_params[name].grad
            reference = self._piece(name, full, distributed)
            actual, reference = (torch.view_as_real(param.grad), torch.view_as_real(reference)) if param.grad.is_complex() else (param.grad, reference)
            # in ULPs of the whole gradient: a rank's piece of a split one can be far smaller
            atol = range_atol(torch.view_as_real(full) if full.is_complex() else full, 0.0, param_grad_ulps(2 * grid.npoints, torch.float32))
            ok = compare_tensors(name, actual, reference, atol=atol, rtol=0.0, verbose=verbose and self.world_rank == 0)
            if not reduce_success(ok, self.device):
                failed.append(name)
        self.assertEqual(failed, [], f"the reduced gradients do not match the serial ones in: {', '.join(failed)}")

    @parameterized.expand([["complex-degree"], ["diagonal"]])
    def test_broadcast_parameters(self, operator_type):
        """Built from a different seed on every rank, shared parameters end up alike where they are shared, and split ones keep their own."""
        grid = th.as_grid("equiangular", nlat=17, nlon=32)
        set_seed(333 + self.world_rank)
        model = _Model(grid, dict(_DISTRIBUTED, attention=thd.DistributedAttentionS2), operator_type, attention=True).to(self.device)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        thd.broadcast_parameters(model)

        def alike(tensor, group):
            t = torch.view_as_real(tensor) if tensor.is_complex() else tensor
            lo, hi = t.clone(), t.clone()
            if group is not None:
                dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
                dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
            return torch.equal(lo, hi)

        failed = []
        for name, p in model.named_parameters():
            mod_name, _, attr = name.rpartition(".")
            rule = thd.gradient_reduction(model.get_submodule(mod_name), attr)
            if rule is None:
                ok = torch.equal(p, before[name])
            else:
                ok = alike(p.detach(), {"spatial": thd.spatial_group(), "azimuth": thd.azimuth_group(), "polar": thd.polar_group()}[rule])
            if not reduce_success(ok, self.device):
                failed.append(name)
        self.assertEqual(failed, [], f"not alike where shared, or changed where split: {', '.join(failed)}")

    def test_parameters_used_on_some_ranks_only(self):
        """A parameter with a gradient on some spatial ranks only is summed, the others contributing zeros; one without a gradient anywhere stays without one."""
        if not thd.is_distributed_spatial():
            self.skipTest("needs more than one spatial rank")
        rank, size = thd.spatial_group_rank(), thd.spatial_group_size()
        model = nn.ModuleDict(dict(even=nn.Linear(3, 2), odd=nn.Linear(3, 2), unused=nn.Linear(3, 2))).to(self.device)
        # a head on the even ranks, another on the odd ones, as a model choosing its head from its tile might
        head = model["even"] if rank % 2 == 0 else model["odd"]
        for p in head.parameters():
            p.grad = torch.full_like(p, float(rank + 1))
        thd.reduce_parameter_gradients(model)

        expected = {"even": float(sum(r + 1 for r in range(0, size, 2))), "odd": float(sum(r + 1 for r in range(1, size, 2)))}
        failed = []
        for name in ("even", "odd"):
            for pname, p in model[name].named_parameters():
                ok = p.grad is not None and torch.equal(p.grad, torch.full_like(p, expected[name]))
                if not reduce_success(ok, self.device):
                    failed.append(f"{name}.{pname}")
        if not reduce_success(all(p.grad is None for p in model["unused"].parameters()), self.device):
            failed.append("unused")
        self.assertEqual(failed, [], f"wrong reduction for: {', '.join(failed)}")

    def test_the_rules_survive_copies(self):
        """The spectral convolution's reduction rules live on the module, so a deep copy and a move keep them."""
        layer = thd.DistributedSpectralConvS2(th.as_grid("equiangular", nlat=17, nlon=32), th.as_grid("equiangular", nlat=17, nlon=32), 2, 2, bias=True)
        for copied in (copy.deepcopy(layer), layer.to(self.device)):
            self.assertEqual(thd.gradient_reduction(copied, "weight"), "azimuth")
            self.assertIsNone(thd.gradient_reduction(copied, "spectral_bias"))
        self.assertEqual(thd.gradient_reduction(nn.Linear(2, 2), "weight"), "spatial")

    def test_gradient_reduction_refuses_what_it_cannot_answer(self):
        """A parameter the module does not hold itself, or a rule naming no process group, is refused rather than defaulted."""
        model = nn.Sequential(nn.Linear(2, 2))
        with self.assertRaisesRegex(ValueError, "no parameter"):
            thd.gradient_reduction(model, "0.weight")
        with self.assertRaisesRegex(ValueError, "no parameter"):
            thd.gradient_reduction(model[0], "wieght")
        layer = nn.Linear(2, 2)
        layer._gradient_reduction = {"weight": "azimut"}
        with self.assertRaisesRegex(ValueError, "azimut"):
            thd.gradient_reduction(layer, "weight")
        with self.assertRaisesRegex(ValueError, "azimut"):
            thd.reduce_parameter_gradients(layer)
        with self.assertRaisesRegex(ValueError, "azimut"):
            thd.broadcast_parameters(layer)
