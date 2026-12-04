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


import unittest

import torch
import torch.distributed as dist
from parameterized import param, parameterized
from testutils import (
    ShardedFieldMixin,
    amp_ulps,
    compare_tensors,
    make_grid,
    maybe_autocast,
    param_grad_ulps,
    reduce_success,
    set_seed,
    setup_class_from_context,
    setup_module,
    teardown_module,
)

import torch_harmonics as th
import torch_harmonics.distributed as thd

_DIST_CTX = {}


def _ulps(dtype, kv_exchange="all-gather"):
    """
    ULP budget, of max|ref| in ``dtype``, for the output and input gradients against the serial
    layer. fp16/bf16: see amp_ulps; fp32: see _FP32_ULPS. The ring's are larger and grow with
    the number of blocks it merges, see _RING_FP32_ULPS and _ring_blocks_factor.
    """
    if kv_exchange != "ring":
        return amp_ulps(dtype) or _FP32_ULPS
    return (amp_ulps(dtype) or _RING_FP32_ULPS) * _ring_blocks_factor()


#: the number of ring blocks the ring budgets are measured for
_RING_BLOCKS = 4


def _ring_blocks_factor():
    """
    How much more than over _RING_BLOCKS blocks the ring may be off over the spatial group's.
    Every block's partial output and partial dQ are rounded to the dtype of the kernels
    before they are merged, so the error grows with the number of blocks; in fp16/bf16 that
    is the rounding of every partial to the half dtype, where the serial kernel rounds dQ once.
    Measured on gloo at 4x2: bf16 dQ 2.6 ULPs, against up to 0.8 on four ranks.
    """
    return max(1.0, thd.spatial_group_size() / _RING_BLOCKS)


#: fp32 budget for the output and input gradients. The distributed layer sums the same terms
#: as the serial one, but over the keys in the order they are gathered rather than in grid
#: order, so the attention's sums over every key are reassociated; on a single rank the
#: order is the grid's and the result is exact. dQ is the worst: a sum over all keys that
#: cancels much of itself. Measured on gloo over 1x1 to 4x1, 1x4 and 3x2, with 128-512 input
#: points: up to 14.7 ULPs (dQ, 1x4), outputs and dK/dV under 5.
_FP32_ULPS = 32.0

#: fp32 budget of the ring over up to _RING_BLOCKS blocks. It splits those sums further: every
#: block of keys gives a partial output and a partial dQ, each rounded to fp32 before they are
#: merged, so a sum that cancels as dQ's does loses more of itself. Measured on gloo over 1x4,
#: 4x1, 2x2 and 3x2: up to 31.5 ULPs (dQ, 4x1), outputs up to 11, dK/dV up to 22.
_RING_FP32_ULPS = 64.0


def _with_every_exchange(cases):
    """Every case once for every K/V exchange."""
    return [param(*case.args, **case.kwargs, kv_exchange=exchange) for exchange in ("all-gather", "ring") for case in cases]


def setUpModule():
    setup_module(_DIST_CTX)


def tearDownModule():
    teardown_module(_DIST_CTX)


class TestDistributedAttentionS2(ShardedFieldMixin, unittest.TestCase):
    """DistributedAttentionS2 against the serial AttentionS2, on every process grid; plain PyTorch, so on CPU too."""

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    def _assert_all_match(self, checks, dtype, verbose=False):
        """
        Compare every ``(name, result, reference, ulps)`` of ``checks``, and fail naming each
        that does not match on some rank, with its margin printed (pytest shows it with the
        failure).
        """
        failing = []
        for name, result, reference, ulps in checks:
            ok = compare_tensors(name, result, reference, atol=0.0, rtol=0.0, ulps=ulps, eps_dtype=dtype, verbose=verbose)
            # one collective per check on every rank, so that all agree on which failed
            if not reduce_success(ok, self.device):
                compare_tensors(name, result, reference, atol=0.0, rtol=0.0, ulps=ulps, eps_dtype=dtype, report=True)
                failing.append(name)
        self.assertFalse(failing, f"the distributed layer does not match the serial one in: {', '.join(failing)}")

    def _allreduce_param_grad(self, tensor):
        """The global parameter gradient: every rank's holds its own points' share, summed over the spatial group."""
        out = tensor.contiguous().clone()
        if thd.is_distributed_spatial():
            dist.all_reduce(out, group=thd.spatial_group())
        return out

    @parameterized.expand(
        _with_every_exchange(
            [
                # grid_in, in_shape, grid_out, out_shape, batch, channels, heads[, extra layer kwargs, dtype, self-attention]
                param("equiangular", (16, 32), "equiangular", (16, 32), 2, 8, 2, self_attention=True),
                param("equiangular", (16, 32), "equiangular", (16, 32), 2, 8, 2),
                param("legendre-gauss", (16, 32), "legendre-gauss", (8, 16), 2, 8, 2),  # downsampling
                param("equiangular", (8, 16), "lobatto", (16, 32), 2, 8, 2),  # upsampling, another quadrature
                param("equiangular", (16, 32), "equiangular", (16, 32), 2, 8, 2, kwargs=dict(k_channels=4, out_channels=12)),
                param("equiangular", (16, 32), "equiangular", (16, 32), 2, 8, 2, kwargs=dict(use_qknorm=True)),
                param("equiangular", (16, 32), "equiangular", (8, 16), 2, 8, 2, kwargs=dict(scale="trainable")),
                param("healpix", (4,), "healpix", (4,), 2, 8, 2, self_attention=True),  # equal-area: no mask
                param("healpix", (4,), "equiangular", (9, 16), 2, 8, 2),  # decode onto a regular grid: no mask
                param("equiangular", (9, 16), "healpix", (4,), 2, 8, 2, kwargs=dict(use_qknorm=True)),  # encode: masked
                param("healpix+radial", (4,), "healpix+radial", (4,), 2, 8, 2),  # a product grid, shells folded into the batch
                param("equiangular+radial", (8, 16), "equiangular+radial", (8, 16), 2, 8, 2),
                param("equiangular", (16, 32), "equiangular", (16, 32), 2, 8, 2, dtype=torch.bfloat16),
                param("equiangular", (16, 32), "equiangular", (8, 16), 2, 8, 2, dtype=torch.float16),
                param("healpix", (4,), "healpix", (4,), 2, 8, 2, dtype=torch.bfloat16),
            ]
        ),
        skip_on_empty=True,
    )
    def test_matches_serial(
        self, grid_in, in_shape, grid_out, out_shape, batch, channels, heads, kwargs=None, dtype=torch.float32, self_attention=False, kv_exchange="all-gather", verbose=False
    ):
        """Output, input gradients and parameter gradients against the serial layer on the global fields."""
        gin, gout = make_grid(grid_in, in_shape), make_grid(grid_out, out_shape)
        self.skip_unless_decomposable(gin, gout)
        if dtype == torch.float16 and self.device.type == "cpu":
            self.skipTest("fp16 autocast is a CUDA case")
        set_seed(333)

        kwargs = dict(kwargs or {})
        trainable = kwargs.pop("scale", None) == "trainable"

        def build(cls, **extra):
            scale = {"scale": torch.nn.Parameter(torch.tensor(0.4))} if trainable else {}
            return cls(gin, gout, in_channels=channels, num_heads=heads, **kwargs, **scale, **extra).to(self.device)

        serial, layer = build(th.AttentionS2), build(thd.DistributedAttentionS2, kv_exchange=kv_exchange)
        layer.load_state_dict(serial.state_dict())

        q = torch.randn(batch, channels, *gout.shape, device=self.device)
        k = q if self_attention else torch.randn(batch, channels, *gin.shape, device=self.device)
        v = q if self_attention else torch.randn(batch, channels, *gin.shape, device=self.device)

        # serial, on the global fields
        inputs = [q.clone().requires_grad_()] if self_attention else [t.clone().requires_grad_() for t in (q, k, v)]
        with maybe_autocast(self.device.type, dtype):
            out = serial(*inputs)
        ograd = torch.randn_like(out)
        out.backward(ograd)

        # distributed, on this rank's pieces
        shard_q, shard_kv = layer.shard_out, layer.shard_in
        local = (
            [self.split_field(q, shard_q).requires_grad_()]
            if self_attention
            else [self.split_field(t, s).requires_grad_() for t, s in ((q, shard_q), (k, shard_kv), (v, shard_kv))]
        )
        with maybe_autocast(self.device.type, dtype):
            out_local = layer(*local)
        out_local.backward(self.split_field(ograd, shard_q).to(out_local.dtype))

        ulps = _ulps(dtype, kv_exchange)
        checks = [("output", self.gather_field(out_local.detach(), shard_q), out.detach(), ulps)]
        shards = [shard_q] if self_attention else [shard_q, shard_kv, shard_kv]
        for name, x_local, x, shard in zip("qkv", local, inputs, shards):
            checks.append((f"input grad {name}", self.gather_field(x_local.grad, shard), x.grad, ulps))
        n_reduce = batch * max(gin.npoints, gout.npoints)
        thd.reduce_parameter_gradients(layer)
        for (name, p_serial), (_, p) in zip(serial.named_parameters(), layer.named_parameters()):
            checks.append((f"parameter grad {name}", p.grad, p_serial.grad, param_grad_ulps(n_reduce, dtype)))
        self._assert_all_match(checks, dtype, verbose=verbose and self.world_rank == 0)

    @parameterized.expand(
        [
            ["equiangular", (16, 32), True],
            ["legendre-gauss", (16, 32), True],
            ["healpix", (4,), False],
        ],
        skip_on_empty=True,
    )
    def test_mask_follows_the_gathered_keys(self, grid, shape, masked):
        """
        The mask holds the serial layer's log weights in the order the gathered keys arrive:
        the spatial ranks in turn, each with its block's points. None on an equal-area grid.
        """
        g = make_grid(grid, shape)
        self.skip_unless_decomposable(g)
        layer = thd.DistributedAttentionS2(g, g, in_channels=4, num_heads=1)
        serial = th.AttentionS2(g, g, in_channels=4, num_heads=1)
        self.assertEqual(layer.log_point_weights is not None, masked)
        self.assertEqual(sum(layer.kv_point_shapes), g.npoints)
        self.assertEqual(layer.kv_point_shapes[thd.spatial_group_rank()], layer.shard_in.npoints)
        if not masked:
            return
        # this rank's own stretch of the gathered mask is its own points' weights, in its layout
        start = sum(layer.kv_point_shapes[: thd.spatial_group_rank()])
        own = layer.log_point_weights[..., start : start + layer.shard_in.npoints].reshape(*layer.shard_in.shape)
        expected = self.split_field(serial.log_point_weights.reshape(*g.shape), layer.shard_in)
        self.assertTrue(torch.equal(own, expected))

    def test_eval_ignores_dropout(self):
        """In eval mode a layer with dropout matches the serial one, which drops nothing either."""
        g = make_grid("equiangular", (8, 16))
        set_seed(333)
        serial = th.AttentionS2(g, g, in_channels=4, num_heads=1, drop_rate=0.5).to(self.device).eval()
        layer = thd.DistributedAttentionS2(g, g, in_channels=4, num_heads=1, drop_rate=0.5).to(self.device).eval()
        layer.load_state_dict(serial.state_dict())
        x = torch.randn(2, 4, *g.shape, device=self.device)
        with torch.no_grad():
            self._assert_all_match([("eval output", self.gather_field(layer(self.split_field(x, layer.shard_in)), layer.shard_in), serial(x), _FP32_ULPS)], torch.float32)

    @parameterized.expand([["all-gather"], ["ring"]], skip_on_empty=True)
    def test_float64_survives_autocast(self, kv_exchange):
        """
        A float64 layer under autocast stays float64, as the serial one does: autocast leaves
        float64 alone, and so do the exchanges.
        """
        g = make_grid("equiangular", (8, 16))
        set_seed(333)
        serial = th.AttentionS2(g, g, in_channels=4, num_heads=2).to(self.device, torch.float64)
        layer = thd.DistributedAttentionS2(g, g, in_channels=4, num_heads=2, kv_exchange=kv_exchange).to(self.device, torch.float64)
        layer.load_state_dict(serial.state_dict())
        x = torch.randn(2, 4, *g.shape, device=self.device, dtype=torch.float64, requires_grad=True)
        x_local = self.split_field(x.detach(), layer.shard_in).requires_grad_()
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            out = serial(x)
            out_local = layer(x_local)
        self.assertEqual(out.dtype, torch.float64)
        self.assertEqual(out_local.dtype, torch.float64)
        ograd = torch.randn_like(out)
        out.backward(ograd)
        out_local.backward(self.split_field(ograd, layer.shard_in))

        ulps = _ulps(torch.float64, kv_exchange)
        checks = [
            ("output", self.gather_field(out_local.detach(), layer.shard_in), out.detach(), ulps),
            ("input grad", self.gather_field(x_local.grad, layer.shard_in), x.grad, ulps),
        ]
        n_reduce = 2 * g.npoints
        thd.reduce_parameter_gradients(layer)
        for (name, p_serial), (_, p) in zip(serial.named_parameters(), layer.named_parameters()):
            self.assertEqual(p.grad.dtype, torch.float64)
            checks.append((f"parameter grad {name}", p.grad, p_serial.grad, param_grad_ulps(n_reduce, torch.float64)))
        self._assert_all_match(checks, torch.float64)

    def test_kv_exchange_is_validated(self):
        """An unknown exchange is refused, and the choice shows in the repr."""
        g = make_grid("equiangular", (8, 16))
        with self.assertRaisesRegex(ValueError, "kv_exchange must be one of"):
            thd.DistributedAttentionS2(g, g, in_channels=4, num_heads=1, kv_exchange="allgather")
        self.assertIn("kv_exchange='all-gather'", repr(thd.DistributedAttentionS2(g, g, in_channels=4, num_heads=1)))
        self.assertIn("kv_exchange='ring'", repr(thd.DistributedAttentionS2(g, g, in_channels=4, num_heads=1, kv_exchange="ring")))

    def test_ring_refuses_dropout(self):
        """The ring keeps no per-block random-number state, so attention dropout is refused up front."""
        g = make_grid("equiangular", (8, 16))
        with self.assertRaisesRegex(ValueError, "does not support attention dropout"):
            thd.DistributedAttentionS2(g, g, in_channels=4, num_heads=1, drop_rate=0.1, kv_exchange="ring")

    def test_ring_refuses_double_backward(self):
        """The ring's backward runs the kernels' backward ops, which have no gradient: create_graph is refused, not silently wrong."""
        if not thd.is_distributed_spatial():
            self.skipTest("on a single rank the ring is not used")
        g = make_grid("equiangular", (8, 16))
        layer = thd.DistributedAttentionS2(g, g, in_channels=4, num_heads=1, kv_exchange="ring").to(self.device)
        x = self.split_field(torch.randn(2, 4, *g.shape, device=self.device), layer.shard_in).requires_grad_()
        out = layer(x)
        with self.assertRaisesRegex(RuntimeError, "does not support double backward"):
            torch.autograd.grad(out.square().sum(), x, create_graph=True)

    def test_healpix_refuses_an_azimuthal_decomposition(self):
        """HEALPix decomposes along latitude only, as for every distributed layer."""
        if self.grid_size_w == 1:
            self.skipTest("needs an azimuth group of more than one rank")
        hp = make_grid("healpix", (4,))
        with self.assertRaises(NotImplementedError):
            thd.DistributedAttentionS2(hp, hp, in_channels=4, num_heads=1)


if __name__ == "__main__":
    unittest.main()
