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

import contextlib
import gc
import unittest
import weakref
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn.functional as F
from parameterized import parameterized
from testutils import (
    all_gather_tensors,
    compare_tensors,
    maybe_autocast,
    reduce_success,
    set_seed,
    setup_class_from_context,
    setup_module,
    split_tensor_dim,
    teardown_module,
)

import torch_harmonics.distributed as thd
import torch_harmonics.distributed.primitives as _primitives
from torch_harmonics.distributed import (
    PolarHaloPlan,
    compute_split_shapes,
    copy_to_azimuth_region,
    copy_to_polar_region,
    copy_to_spatial_region,
    distributed_transpose_azimuth,
    distributed_transpose_polar,
    gather_from_copy_to_azimuth_region,
    gather_from_copy_to_polar_region,
    gather_from_copy_to_spatial_region,
    gather_from_polar_region,
    polar_halo_exchange,
    polar_halo_reduce,
    reduce_from_azimuth_region,
    reduce_from_polar_region,
    reduce_from_scatter_to_azimuth_region,
    reduce_from_scatter_to_polar_region,
    reduce_from_scatter_to_spatial_region,
    reduce_from_spatial_region,
    ring_chunks,
    ring_shift,
    scatter_to_polar_region,
    split_tensor_along_dim,
)

_DIST_CTX = {}

# Error budget in ULPs of the largest reference entry (see testutils.range_atol): a reduce
# sums one contribution per rank, at most 8, reassociated against the gather-and-sum
# reference (measured: 0.6).
_REDUCE_ULPS = 8


def setUpModule():
    setup_module(_DIST_CTX)


def tearDownModule():
    teardown_module(_DIST_CTX)


class TestComputeSplitShapes(unittest.TestCase):

    def test_single_chunk(self):
        self.assertEqual(compute_split_shapes(1, 1), [1])
        self.assertEqual(compute_split_shapes(7, 1), [7])
        self.assertEqual(compute_split_shapes(100, 1), [100])

    def test_even_split(self):
        self.assertEqual(compute_split_shapes(10, 2), [5, 5])
        self.assertEqual(compute_split_shapes(12, 3), [4, 4, 4])
        self.assertEqual(compute_split_shapes(8, 4), [2, 2, 2, 2])

    def test_uneven_split_is_balanced(self):
        shapes = compute_split_shapes(10, 3)
        self.assertEqual(sum(shapes), 10)
        self.assertEqual(len(shapes), 3)
        self.assertLessEqual(max(shapes) - min(shapes), 1)

        shapes = compute_split_shapes(7, 3)
        self.assertEqual(sum(shapes), 7)
        self.assertEqual(len(shapes), 3)
        self.assertLessEqual(max(shapes) - min(shapes), 1)

    def test_all_chunks_nonempty(self):
        for size in range(1, 33):
            for num_chunks in range(1, size + 1):
                shapes = compute_split_shapes(size, num_chunks)
                self.assertEqual(sum(shapes), size)
                self.assertEqual(len(shapes), num_chunks)
                self.assertTrue(all(s > 0 for s in shapes))
                self.assertLessEqual(max(shapes) - min(shapes), 1)

    def test_size_equals_num_chunks(self):
        shapes = compute_split_shapes(4, 4)
        self.assertEqual(shapes, [1, 1, 1, 1])

    def test_fails_when_size_less_than_num_chunks(self):
        with self.assertRaises(RuntimeError):
            compute_split_shapes(2, 5)

        with self.assertRaises(RuntimeError):
            compute_split_shapes(1, 2)

        with self.assertRaises(RuntimeError):
            compute_split_shapes(0, 1)


class TestDistributedScatterGather(unittest.TestCase):
    """Test scatter and gather primitives across the polar group."""

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    @parameterized.expand(
        [
            # B,  C,  H,  W, split_dim
            [4, 8, 32, 64, -2],
            [4, 8, 33, 64, -2],
            [4, 8, 32, 64, -1],
            [4, 8, 32, 65, -1],
            [1, 1, 7, 13, -2],
        ],
        skip_on_empty=True,
    )
    def test_scatter(self, B, C, H, W, split_dim):
        set_seed(333)
        x_full = torch.randn(B, C, H, W, device=self.device)

        comm_size = thd.polar_group_size()
        x_expected = split_tensor_dim(
            x_full,
            dim=split_dim,
            dimsize=comm_size,
            dimrank=self.polar_rank,
        )

        x_local = scatter_to_polar_region(x_full, split_dim)

        self.assertEqual(x_local.shape, x_expected.shape)
        self.assertTrue(torch.equal(x_local, x_expected))

    @parameterized.expand(
        [
            # B,  C,  H,  W, split_dim
            [4, 8, 32, 64, -2],
            [4, 8, 33, 64, -2],
            [4, 8, 32, 64, -1],
            [4, 8, 32, 65, -1],
            [1, 1, 7, 13, -2],
        ],
        skip_on_empty=True,
    )
    def test_gather(self, B, C, H, W, split_dim):
        set_seed(333)
        x_full = torch.randn(B, C, H, W, device=self.device)

        comm_size = thd.polar_group_size()
        dim = split_dim if split_dim >= 0 else x_full.dim() + split_dim
        shapes = compute_split_shapes(x_full.shape[dim], comm_size)

        x_local = scatter_to_polar_region(x_full, split_dim)
        x_gathered = gather_from_polar_region(x_local, split_dim, shapes)

        self.assertEqual(x_gathered.shape, x_full.shape)
        self.assertTrue(torch.equal(x_gathered, x_full))


class TestDistributedTranspose(unittest.TestCase):
    """Test distributed transpose across the polar group."""

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    @parameterized.expand(
        [
            # B,  C,  H,  W, dim0, dim1
            [4, 8, 32, 64, 2, 3],
            [4, 8, 33, 64, 2, 3],
            [4, 8, 32, 65, 2, 3],
            [4, 8, 33, 65, 2, 3],
            [1, 1, 7, 13, 2, 3],
            [4, 9, 33, 65, 2, 3],
            [1, 4, 361, 361, 2, 3],
        ],
        skip_on_empty=True,
    )
    def test_transpose_polar(self, B, C, H, W, dim0, dim1):
        """Transpose from split-on-dim1 to split-on-dim0, then gather dim0 to verify."""
        set_seed(333)
        x_full = torch.randn(B, C, H, W, device=self.device)

        comm_size = thd.polar_group_size()
        dim1_shapes = compute_split_shapes(x_full.shape[dim1], comm_size)

        x_local = split_tensor_dim(
            x_full,
            dim=dim1,
            dimsize=comm_size,
            dimrank=self.polar_rank,
        )

        x_transposed = distributed_transpose_polar(x_local, (dim0, dim1), dim1_shapes)

        dim0_shapes = compute_split_shapes(x_full.shape[dim0], comm_size)
        x_gathered = gather_from_polar_region(x_transposed, dim0, dim0_shapes)

        self.assertEqual(x_gathered.shape, x_full.shape)
        self.assertTrue(torch.equal(x_gathered, x_full))

    @parameterized.expand(
        [
            # B,  C,  H,  W, dim0, dim1
            [4, 8, 32, 64, 2, 3],
            [4, 8, 33, 65, 3, 2],
            [2, 13, 5, 97, 1, 3],
        ],
        skip_on_empty=True,
    )
    def test_transpose_polar_with_given_shapes(self, B, C, H, W, dim0, dim1):
        """Both dimensions in uneven chunks, as HEALPix bands are: the forward and its backward."""
        set_seed(333)
        comm_size = thd.polar_group_size()

        def skewed(n):
            # the first rank holds the rest, far from the natural split
            k = max(1, n // (2 * comm_size))
            return [n - (comm_size - 1) * k] + [k] * (comm_size - 1)

        x_full = torch.randn(B, C, H, W, device=self.device)
        g_full = torch.randn(B, C, H, W, device=self.device)
        dim0_shapes, dim1_shapes = skewed(x_full.shape[dim0]), skewed(x_full.shape[dim1])

        x_local = torch.split(x_full, dim1_shapes, dim=dim1)[self.polar_rank].clone().requires_grad_(True)
        x_transposed = distributed_transpose_polar(x_local, (dim0, dim1), dim1_shapes, dim0_shapes)

        # forward: this rank holds its given chunk of dim0 and the whole of dim1
        self.assertTrue(torch.equal(x_transposed, torch.split(x_full, dim0_shapes, dim=dim0)[self.polar_rank]))

        # backward: the gradient goes back to the chunks of dim1 the input came in
        (x_transposed * torch.split(g_full, dim0_shapes, dim=dim0)[self.polar_rank]).sum().backward()
        self.assertTrue(torch.equal(x_local.grad, torch.split(g_full, dim1_shapes, dim=dim1)[self.polar_rank]))


class TestDistributedReduce(unittest.TestCase):
    """
    Test reduce_from_polar_region, reduce_from_azimuth_region and reduce_from_spatial_region.

    Forward: each rank holds a different local tensor.  The reduce primitive
    must produce the same result as manually gathering all local tensors and
    summing them (the "local sum + global sum" path).

    Backward: the adjoint of a broadcast-sum (all_reduce) is the identity –
    the upstream gradient flows through each rank unchanged.  We verify this
    by comparing the computed input gradient against the upstream gradient dy.
    """

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    # ------------------------------------------------------------------
    # Reference helpers – plain torch.distributed (testutils.all_gather_tensors), so we
    # never call the op under test as part of the reference computation.
    # ------------------------------------------------------------------

    def _polar_gather_sum(self, x_local):
        """Global sum over the polar group via all_gather + Python sum."""
        polar_size = thd.polar_group_size()
        if polar_size > 1:
            return torch.stack(all_gather_tensors(x_local, thd.polar_group()), dim=0).sum(dim=0)
        else:
            return x_local.detach().clone()

    def _azimuth_gather_sum(self, x_local):
        """Global sum over the azimuth group via all_gather + Python sum."""
        az_size = thd.azimuth_group_size()
        if az_size > 1:
            return torch.stack(all_gather_tensors(x_local, thd.azimuth_group()), dim=0).sum(dim=0)
        else:
            return x_local.detach().clone()

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    @parameterized.expand(
        [
            # B,  C,   H,  W
            [2, 8, 16, 32],
            [1, 4, 7, 13],
            [3, 16, 8, 16],
        ],
        skip_on_empty=True,
    )
    def test_reduce_from_polar_region_fwd_bwd(self, B, C, H, W):
        set_seed(333)

        # Give each rank a distinct contribution so that a missing reduce is
        # immediately visible: x_local = randn + polar_rank.
        x_local = torch.randn(B, C, H, W, device=self.device) + float(self.polar_rank)

        # --- Forward reference: gather-and-sum without using the primitive ---
        ref = self._polar_gather_sum(x_local)

        # --- Distributed forward ---
        x = x_local.clone().requires_grad_(True)
        out = reduce_from_polar_region(x)

        # Print diagnostics from rank 0 only; assert the all-reduced verdict on every
        # rank so a failure on any rank fails the test consistently (see reduce_success).
        verbose = self.world_rank == 0
        ok = compare_tensors("reduce_from_polar_region fwd", out, ref, atol=0.0, rtol=0.0, ulps=_REDUCE_ULPS, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "forward output does not match the reference global sum")

        # --- Backward: the gradient must pass through unchanged ---
        dy = torch.randn_like(out)
        out.backward(dy)

        ok = compare_tensors("reduce_from_polar_region bwd", x.grad, dy, atol=0.0, rtol=0.0, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "input gradient does not match the upstream gradient (expected pass-through)")

    @parameterized.expand(
        [
            # B,  C,   H,  W
            [2, 8, 16, 32],
            [1, 4, 7, 13],
            [3, 16, 8, 16],
        ],
        skip_on_empty=True,
    )
    def test_reduce_from_azimuth_region_fwd_bwd(self, B, C, H, W):
        set_seed(333)

        x_local = torch.randn(B, C, H, W, device=self.device) + float(self.azimuth_rank)

        # --- Forward reference ---
        ref = self._azimuth_gather_sum(x_local)

        # --- Distributed forward ---
        x = x_local.clone().requires_grad_(True)
        out = reduce_from_azimuth_region(x)

        # Print diagnostics from rank 0 only; assert the all-reduced verdict on every
        # rank so a failure on any rank fails the test consistently (see reduce_success).
        verbose = self.world_rank == 0
        ok = compare_tensors("reduce_from_azimuth_region fwd", out, ref, atol=0.0, rtol=0.0, ulps=_REDUCE_ULPS, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "forward output does not match the reference global sum")

        # --- Backward: pass-through ---
        dy = torch.randn_like(out)
        out.backward(dy)

        ok = compare_tensors("reduce_from_azimuth_region bwd", x.grad, dy, atol=0.0, rtol=0.0, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "input gradient does not match the upstream gradient (expected pass-through)")

    @parameterized.expand(
        [
            # B,  C,   H,  W
            [2, 8, 16, 32],
            [1, 4, 7, 13],
            [3, 16, 8, 16],
        ],
        skip_on_empty=True,
    )
    def test_reduce_from_spatial_region_fwd_bwd(self, B, C, H, W):
        """One all-reduce over the whole block: the gathered sum, and the polar-then-azimuth pair it replaces."""
        set_seed(333)

        x_local = torch.randn(B, C, H, W, device=self.device) + float(self.world_rank)

        # --- Forward references: gather-and-sum over the spatial group, and the two per-axis reduces ---
        if thd.spatial_group_size() > 1:
            ref = torch.stack(all_gather_tensors(x_local, thd.spatial_group()), dim=0).sum(dim=0)
        else:
            ref = x_local.detach().clone()
        chained = reduce_from_azimuth_region(reduce_from_polar_region(x_local))

        # --- Distributed forward ---
        x = x_local.clone().requires_grad_(True)
        out = reduce_from_spatial_region(x)

        verbose = self.world_rank == 0
        ok = compare_tensors("reduce_from_spatial_region fwd", out, ref, atol=0.0, rtol=0.0, ulps=_REDUCE_ULPS, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "forward output does not match the reference global sum")
        ok = compare_tensors("reduce_from_spatial_region vs chained", out, chained, atol=0.0, rtol=0.0, ulps=_REDUCE_ULPS, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "forward output does not match the polar-then-azimuth reduce")

        # --- Backward: pass-through ---
        dy = torch.randn_like(out)
        out.backward(dy)

        ok = compare_tensors("reduce_from_spatial_region bwd", x.grad, dy, atol=0.0, rtol=0.0, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "input gradient does not match the upstream gradient (expected pass-through)")


class TestReduceScatter(unittest.TestCase):
    """
    Test reduce_from_scatter_to_polar_region and
    reduce_from_scatter_to_azimuth_region (fused all_reduce + scatter via
    NCCL reduce_scatter) for both even and uneven splits along the scattered
    dim.

    Forward semantics: each rank holds a different x_local with the same
    shape; the op sums them across the polar (resp. azimuth) group and
    returns each rank's slice along ``dim_``.

    Backward semantics: the adjoint of reduce-scatter is all-gather, so the
    full input gradient on each rank must be the concatenation of all ranks'
    upstream gradients along ``dim_``.
    """

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    def _polar_all_gather(self, x_local, dim, shapes):
        """All-gather x_local (per-rank tensor) along ``dim`` using
        per-rank ``shapes``. Used to build the forward reference and to
        verify the backward gradient."""
        polar_size = thd.polar_group_size()
        if polar_size <= 1:
            return x_local.detach().clone()

        return torch.cat(all_gather_tensors(x_local, thd.polar_group(), dim=dim, shapes=shapes), dim=dim)

    def _azimuth_all_gather(self, x_local, dim, shapes):
        """All-gather across the azimuth group; mirrors _polar_all_gather."""
        az_size = thd.azimuth_group_size()
        if az_size <= 1:
            return x_local.detach().clone()

        return torch.cat(all_gather_tensors(x_local, thd.azimuth_group(), dim=dim, shapes=shapes), dim=dim)

    @parameterized.expand(
        [
            # B, C,  H,  W, split_dim   ── H and W chosen to cover both
            #                              even and uneven splits for polar
            #                              group sizes typical at launch (2 or 4).
            [2, 4, 16, 32, -2],  # H=16  → even for P∈{1,2,4,8}
            [2, 4, 17, 32, -2],  # H=17  → uneven for P>1
            [2, 4, 33, 32, -2],  # H=33  → uneven for P∈{2,4}
            [2, 4, 16, 32, -1],  # W=32  → even
            [2, 4, 16, 33, -1],  # W=33  → uneven
            [1, 1, 7, 13, -2],  # tiny + uneven for P∈{2,3,4}
            [1, 1, 7, 13, -1],
            [2, 4, 11, 9, -2],  # both dims uneven across most P
        ],
        skip_on_empty=True,
    )
    def test_reduce_from_scatter_to_polar(self, B, C, H, W, split_dim):
        set_seed(333)
        polar_size = thd.polar_group_size()

        # x_local shape is identical on all ranks; the +polar_rank offset makes
        # the per-rank contribution distinguishable so a missing reduce
        # can't hide.
        x_local = torch.randn(B, C, H, W, device=self.device) + float(self.polar_rank)

        ndim = x_local.dim()
        dim = split_dim if split_dim >= 0 else ndim + split_dim

        expected_shapes = compute_split_shapes(x_local.shape[dim], polar_size)
        my_expected = expected_shapes[self.polar_rank]

        # Forward reference: gather-and-sum, then slice my own chunk.
        if polar_size > 1:
            x_full = torch.stack(all_gather_tensors(x_local, thd.polar_group()), dim=0).sum(dim=0)
        else:
            x_full = x_local.detach().clone()

        offsets = [0]
        for s in expected_shapes:
            offsets.append(offsets[-1] + s)
        slicer = [slice(None)] * ndim
        slicer[dim] = slice(offsets[self.polar_rank], offsets[self.polar_rank + 1])
        ref = x_full[tuple(slicer)].contiguous()

        x = x_local.clone().requires_grad_(True)
        out = reduce_from_scatter_to_polar_region(x, split_dim)

        # Shape contract: my_expected along scattered dim, others unchanged.
        self.assertEqual(
            out.shape[dim],
            my_expected,
            f"reduce_scatter output dim {dim} = {out.shape[dim]}, " f"expected {my_expected} from compute_split_shapes",
        )
        ref_shape = list(x_local.shape)
        ref_shape[dim] = my_expected
        self.assertEqual(tuple(out.shape), tuple(ref_shape))

        # Print diagnostics from rank 0 only; assert the all-reduced verdict on every
        # rank so a failure on any rank fails the test consistently (see reduce_success).
        verbose = self.world_rank == 0
        ok = compare_tensors("reduce_from_scatter_to_polar fwd", out, ref, atol=0.0, rtol=0.0, ulps=_REDUCE_ULPS, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "forward output does not match the gather-then-slice reference")

        # Backward: adjoint = all_gather along ``dim``.
        dy = torch.randn_like(out)
        out.backward(dy)

        if polar_size > 1:
            grad_ref = self._polar_all_gather(dy, dim, expected_shapes)
        else:
            grad_ref = dy.clone()

        self.assertEqual(
            tuple(x.grad.shape),
            tuple(x_local.shape),
            "backward gradient shape must equal the forward input shape",
        )
        ok = compare_tensors("reduce_from_scatter_to_polar bwd", x.grad, grad_ref, atol=0.0, rtol=0.0, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "input gradient does not match the all-gathered upstream gradient")

    @parameterized.expand(
        [
            # B, C,  H,  W, split_dim   ── azimuth-natural cases scatter
            #                              along W; we also exercise H to
            #                              confirm the primitive is dim-agnostic.
            [2, 4, 16, 32, -1],  # W=32  → even for P∈{1,2,4,8}
            [2, 4, 16, 33, -1],  # W=33  → uneven for P>1
            [2, 4, 16, 65, -1],  # W=65  → uneven for P∈{2,4}
            [2, 4, 16, 32, -2],  # H=16  → even
            [2, 4, 17, 32, -2],  # H=17  → uneven for P>1
            [1, 1, 7, 13, -1],  # tiny + uneven for P∈{2,3,4}
            [1, 1, 7, 13, -2],
            [2, 4, 11, 9, -1],
        ],
        skip_on_empty=True,
    )
    def test_reduce_from_scatter_to_azimuth(self, B, C, H, W, split_dim):
        set_seed(333)
        az_size = thd.azimuth_group_size()

        x_local = torch.randn(B, C, H, W, device=self.device) + float(self.azimuth_rank)

        ndim = x_local.dim()
        dim = split_dim if split_dim >= 0 else ndim + split_dim

        expected_shapes = compute_split_shapes(x_local.shape[dim], az_size)
        my_expected = expected_shapes[self.azimuth_rank]

        if az_size > 1:
            x_full = torch.stack(all_gather_tensors(x_local, thd.azimuth_group()), dim=0).sum(dim=0)
        else:
            x_full = x_local.detach().clone()

        offsets = [0]
        for s in expected_shapes:
            offsets.append(offsets[-1] + s)
        slicer = [slice(None)] * ndim
        slicer[dim] = slice(offsets[self.azimuth_rank], offsets[self.azimuth_rank + 1])
        ref = x_full[tuple(slicer)].contiguous()

        x = x_local.clone().requires_grad_(True)
        out = reduce_from_scatter_to_azimuth_region(x, split_dim)

        self.assertEqual(
            out.shape[dim],
            my_expected,
            f"reduce_scatter output dim {dim} = {out.shape[dim]}, " f"expected {my_expected} from compute_split_shapes",
        )
        ref_shape = list(x_local.shape)
        ref_shape[dim] = my_expected
        self.assertEqual(tuple(out.shape), tuple(ref_shape))

        # Print diagnostics from rank 0 only; assert the all-reduced verdict on every
        # rank so a failure on any rank fails the test consistently (see reduce_success).
        verbose = self.world_rank == 0
        ok = compare_tensors("reduce_from_scatter_to_azimuth fwd", out, ref, atol=0.0, rtol=0.0, ulps=_REDUCE_ULPS, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "forward output does not match the gather-then-slice reference")

        dy = torch.randn_like(out)
        out.backward(dy)

        if az_size > 1:
            grad_ref = self._azimuth_all_gather(dy, dim, expected_shapes)
        else:
            grad_ref = dy.clone()

        self.assertEqual(
            tuple(x.grad.shape),
            tuple(x_local.shape),
            "backward gradient shape must equal the forward input shape",
        )
        ok = compare_tensors("reduce_from_scatter_to_azimuth bwd", x.grad, grad_ref, atol=0.0, rtol=0.0, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), "input gradient does not match the all-gathered upstream gradient")


def _block_shapes(B, H, W, C, polar_size, azimuth_size):
    """The (lat, lon) block shapes of a ``[B, H, W, C]`` field on a polar x azimuth decomposition, ``[p][a]``."""
    lats, lons = compute_split_shapes(H, polar_size), compute_split_shapes(W, azimuth_size)
    return [[(B, nlat, nlon, C) for nlon in lons] for nlat in lats]


class TestRingExchange(unittest.TestCase):
    """
    ring_chunks and ring_shift, over the azimuth group as DistributedNeighborhoodAttentionS2
    uses them and over the spatial group, whose chunks differ along two axes.

    Every rank finishes all its communication before checking anything, so that a
    mismatch on one rank fails every rank instead of leaving the others waiting on a
    send or receive.
    """

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    @parameterized.expand(
        [
            # B,  C,  H, nlon_global
            [2, 16, 8, 64],
            [2, 16, 8, 65],  # uneven split: shapes differ across ranks
            [1, 4, 3, 16],
            [4, 8, 16, 128],
        ],
        skip_on_empty=True,
    )
    def test_ring_chunks_full_cycle_azimuth(self, B, C, H, nlon_global):
        """At step s every rank holds the chunks of azimuth rank (rank + s) % size, its own at step 0."""
        group, size, rank = thd.azimuth_group(), thd.azimuth_group_size(), thd.azimuth_group_rank()

        # Same seed everywhere: every rank builds the same global tensors. Different channel
        # counts for the two catch any cross-tensor bleed. The chunks are NHWC [B, H, W, C],
        # split along W (dim 2), as the attention ring carries them.
        set_seed(333)
        kw_full = torch.randn(B, H, nlon_global, C, device=self.device)
        vw_full = torch.randn(B, H, nlon_global, C + 1, device=self.device)
        kw_ref = split_tensor_along_dim(kw_full, dim=2, num_chunks=size)
        vw_ref = split_tensor_along_dim(vw_full, dim=2, num_chunks=size)
        shapes = [(tuple(k.shape), tuple(v.shape)) for k, v in zip(kw_ref, vw_ref)]

        # a single rank is not skipped: the ring then runs one step and exchanges nothing
        seen = [(step, source, kw.clone(), vw.clone()) for step, source, (kw, vw) in ring_chunks((kw_ref[rank].contiguous(), vw_ref[rank].contiguous()), group, shapes)]

        self.assertEqual([(step, source) for step, source, _, _ in seen], [(step, (rank + step) % size) for step in range(size)])
        ok = all(torch.equal(kw, kw_ref[source]) and torch.equal(vw, vw_ref[source]) for _, source, kw, vw in seen)
        self.assertTrue(reduce_success(ok, self.device), "a chunk does not match the one its source rank started with")

    @parameterized.expand(
        [
            # B, C, H, W
            [2, 4, 8, 16],
            [1, 3, 7, 13],  # uneven along both axes
        ],
        skip_on_empty=True,
    )
    def test_ring_chunks_full_cycle_spatial(self, B, C, H, W):
        """
        Over the spatial group the chunks are (lat, lon) blocks of different shapes along two
        axes; spatial_rank_grid says which block each rank holds, and so which arrives.
        """
        group, size, rank = thd.spatial_group(), thd.spatial_group_size(), thd.spatial_group_rank()
        grid = thd.spatial_rank_grid()
        block_of = {r: (p, a) for p, row in enumerate(grid) for a, r in enumerate(row)}

        set_seed(333)
        full = torch.randn(B, H, W, C, device=self.device)
        lats = split_tensor_along_dim(full, dim=1, num_chunks=len(grid))
        blocks = [split_tensor_along_dim(lat, dim=2, num_chunks=len(grid[0])) for lat in lats]
        shapes = [(tuple(blocks[block_of[r][0]][block_of[r][1]].shape),) for r in range(size)]
        p, a = block_of[rank]

        seen = [(source, chunk.clone()) for _, source, (chunk,) in ring_chunks((blocks[p][a].contiguous(),), group, shapes)]

        self.assertEqual([source for source, _ in seen], [(rank + step) % size for step in range(size)])
        ok = all(torch.equal(chunk, blocks[block_of[source][0]][block_of[source][1]]) for source, chunk in seen)
        self.assertTrue(reduce_success(ok, self.device), "a block does not match the one its source rank started with")
        self.assertEqual(sorted(block_of[source] for source, _ in seen), sorted(block_of.values()))

    def test_ring_shift_reduce_scatter(self):
        """
        Accumulators that travel with their chunk, as the attention backward's dK/dV do:
        at step s every rank adds its share for the chunk it holds and shifts the
        accumulator on; one final shift returns each to its owner with every rank's share
        summed. A ``None`` slot is carried along and stays ``None``.
        """
        group, size, rank = thd.spatial_group(), thd.spatial_group_size(), thd.spatial_group_rank()
        grid = thd.spatial_rank_grid()
        block_of = {r: (p, a) for p, row in enumerate(grid) for a, r in enumerate(row)}
        full_shapes = _block_shapes(2, 7, 13, 3, len(grid), len(grid[0]))
        shape_of = [full_shapes[block_of[r][0]][block_of[r][1]] for r in range(size)]

        def share(contributor, chunk):
            # what rank `contributor` adds to chunk `chunk`; the same function on every rank
            gen = torch.Generator().manual_seed(1000 * contributor + chunk)
            return torch.randn(shape_of[chunk], generator=gen, dtype=torch.float64).to(self.device)

        acc, empty = torch.zeros(shape_of[rank], device=self.device, dtype=torch.float64), None
        for step in range(size):
            held = (rank + step) % size
            acc = acc + share(rank, held)
            if step < size - 1:
                acc, empty = ring_shift((acc, empty), group, (shape_of[(rank + step + 1) % size], None))
        if size > 1:
            acc, empty = ring_shift((acc, empty), group, (shape_of[rank], None))

        expected = sum(share(r, rank) for r in range(size))
        self.assertIsNone(empty)
        ok = compare_tensors("reduce-scattered accumulator", acc, expected, atol=0.0, rtol=0.0, ulps=_REDUCE_ULPS)
        self.assertTrue(reduce_success(ok, self.device), "an accumulator did not come back with every rank's share")

    def test_handle_releases_its_buffers(self):
        """
        Once waited for, a handle holds nothing: the raw receive buffers are freed as soon as
        the caller drops its own references, rather than living on as a second copy of every
        received chunk for as long as the handle does. It cannot be waited for twice.
        """
        group, size = thd.spatial_group(), thd.spatial_group_size()
        x = torch.randn(4, 5, device=self.device)
        handle = ring_shift((x, None), group, ((4, 5), None), async_op=True)
        raw = [weakref.ref(buf) for buf in handle._received if buf is not None]
        received, empty = handle.wait()
        gc.collect()

        self.assertIsNone(empty)
        self.assertEqual(received.shape, x.shape)
        if size > 1:
            self.assertEqual(len(raw), 1)
            self.assertIsNone(raw[0](), "the handle kept its raw receive buffer alive after wait()")
        else:
            # a ring of one hands the tensors back as they are, so there is no buffer of its own
            self.assertIs(received, x)
        with self.assertRaisesRegex(RuntimeError, "already waited for"):
            handle.wait()

    def test_a_ring_of_one_exchanges_nothing(self):
        """With no group there is no one to exchange with: the tensors come back as they are, and the walk is one step."""
        x = torch.randn(2, 3, device=self.device)
        self.assertIs(ring_shift((x, None), None, ((2, 3), None))[0], x)
        self.assertIs(ring_shift((x,), None, ((2, 3),), async_op=True).wait()[0], x)
        self.assertEqual([(step, source) for step, source, _ in ring_chunks((x,), None, [((2, 3),)])], [(0, 0)])

    def test_tensors_that_require_grad_are_refused(self):
        """
        The ring helpers have no backward. A tensor that requires grad while grad mode is on
        is refused, before anything is sent, rather than having its remote gradients dropped;
        under no_grad, as inside a custom autograd.Function, it travels.
        """
        group, size = thd.spatial_group(), thd.spatial_group_size()
        x = torch.randn(2, 3, device=self.device, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "transport only"):
            ring_shift((x,), group, ((2, 3),))
        with self.assertRaisesRegex(RuntimeError, "transport only"):
            next(ring_chunks((x,), group, [((2, 3),)] * size))
        with torch.no_grad():
            (received,) = ring_shift((x,), group, ((2, 3),))
        self.assertFalse(received.requires_grad and size > 1)

    def test_inconsistent_shapes_are_refused(self):
        """Shapes that do not match the chunks, or the ring, raise before anything is sent, where a mismatch would hang."""
        size = thd.spatial_group_size()
        x = torch.randn(2, 3, device=self.device)
        wrong = [((2, 4),)] * size
        with self.assertRaisesRegex(ValueError, "have shapes"):
            next(ring_chunks((x,), thd.spatial_group(), wrong))
        with self.assertRaisesRegex(ValueError, "ranks for a ring of"):
            next(ring_chunks((x,), thd.spatial_group(), [((2, 3),)] * (size + 1)))
        with self.assertRaisesRegex(ValueError, "receive shapes"):
            ring_shift((x, x), thd.spatial_group(), [(2, 3)])


def _symmetric_halo(r_lat):
    """This rank's symmetric halo of radius ``r_lat``, as the regular grids' layers build it."""
    return PolarHaloPlan.symmetric(r_lat, thd.polar_group_rank(), thd.polar_group_size())


class TestPolarHalo(unittest.TestCase):
    """Test the latitude halo exchange and its adjoint across the polar group."""

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    @parameterized.expand(
        [
            # B, C,  H,  W, r_lat
            [2, 4, 32, 64, 1],
            [2, 4, 32, 64, 2],
            [2, 4, 33, 64, 1],
            [1, 1, 16, 8, 3],
        ],
        skip_on_empty=True,
    )
    def test_halo_gather_reduce_are_adjoint(self, B, C, H, W, r_lat):
        """``<gather(x), y> == <x, reduce(y)>`` for random x, y.

        The halo exchange and its adjoint are used as each other's forward and backward, so
        this identity is what makes both the attention layer's gradients and the scatter-shaped
        DISCO path correct. It is also the check that pins the boundary convention: rank 0 and
        the last rank zero-pad one side in the gather, and must correspondingly *drop* that
        side in the reduce. Getting that wrong leaves the two nearly adjoint -- everything
        matches except the poles -- which is exactly the kind of error a round-trip test on the
        interior would miss.

        The inner products are global sums, so they are reduced across the polar group before
        being compared.
        """

        set_seed(333)
        comm_size = thd.polar_group_size()
        if comm_size == 1:
            self.skipTest("halo exchange is an identity on a single polar rank")
        if r_lat > H:
            self.skipTest(f"halo {r_lat} exceeds the local latitude count {H}")

        x = torch.randn(B, C, H, W, device=self.device, dtype=torch.float64)
        y = torch.randn(B, C, H + 2 * r_lat, W, device=self.device, dtype=torch.float64)

        lhs = torch.sum(polar_halo_exchange(x, _symmetric_halo(r_lat)) * y)
        rhs = torch.sum(x * polar_halo_reduce(y, _symmetric_halo(r_lat)))

        dist.all_reduce(lhs, group=thd.polar_group())
        dist.all_reduce(rhs, group=thd.polar_group())

        ok = compare_tensors("halo adjointness", lhs, rhs, atol=1e-12, rtol=1e-12, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "halo adjointness")

    @parameterized.expand(
        [
            [2, 4, 32, 64, 1],
            [2, 4, 33, 64, 2],
        ],
        skip_on_empty=True,
    )
    def test_halo_gather_returns_neighbour_rows(self, B, C, H, W, r_lat):
        """The gathered halo holds the neighbours' edge rows, and zeros at the poles.

        Checked against the global tensor rather than against the primitive itself, so a
        convention that is self-consistent but off by a rank would still fail.
        """

        set_seed(333)
        comm_size = thd.polar_group_size()
        rank = thd.polar_group_rank()
        if comm_size == 1:
            self.skipTest("halo exchange is an identity on a single polar rank")

        shapes = compute_split_shapes(H * comm_size, comm_size)
        x_full = torch.randn(B, C, H * comm_size, W, device=self.device, dtype=torch.float64)
        offset = sum(shapes[:rank])
        x_local = x_full[:, :, offset : offset + shapes[rank], :].contiguous()

        got = polar_halo_exchange(x_local, _symmetric_halo(r_lat))

        top = got[:, :, :r_lat, :]
        if rank == 0:
            expected_top = torch.zeros_like(top)
        else:
            expected_top = x_full[:, :, offset - r_lat : offset, :]
        ok = compare_tensors("halo top", top, expected_top, atol=0.0, rtol=0.0, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "halo top rows")

        end = offset + shapes[rank]
        bot = got[:, :, -r_lat:, :]
        if rank == comm_size - 1:
            expected_bot = torch.zeros_like(bot)
        else:
            expected_bot = x_full[:, :, end : end + r_lat, :]
        ok = compare_tensors("halo bottom", bot, expected_bot, atol=0.0, rtol=0.0, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "halo bottom rows")

    @parameterized.expand(
        [
            # B, C,  H,  W, r_lat of the exchange that follows
            [8, 3, 18, 72, 2],
            [2, 4, 33, 64, 1],
        ],
        skip_on_empty=True,
    )
    def test_zero_radius_is_identity_and_leaves_no_message_behind(self, B, C, H, W, r_lat_next):
        """A zero-width halo is an identity and posts no P2P, so a later exchange is unaffected.

        A layer whose support stays within the local rows gets r_lat == 0 (makani's SNO encoder,
        36 x 72 -> 4 x 9, on two polar ranks). Up to v0.9.3 the exchange sliced ``x[..., -0:, :]``
        -- the whole tensor -- and sent it against the neighbour's 0-row receive. The surplus of
        that unmatched send could be delivered to the next halo receive on the polar
        communicator, so the zero-radius layer itself came out right and a *later* one was
        corrupted. Hence the second exchange here, checked against the global tensor.
        """

        set_seed(333)
        comm_size = thd.polar_group_size()
        rank = thd.polar_group_rank()
        if comm_size == 1:
            self.skipTest("halo exchange is an identity on a single polar rank")

        x0 = torch.randn(B, C, H, W, device=self.device, dtype=torch.float64)
        ok = compare_tensors("zero halo gather", polar_halo_exchange(x0, _symmetric_halo(0)), x0, atol=0.0, rtol=0.0, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "zero-width halo gather is not the identity")
        ok = compare_tensors("zero halo reduce", polar_halo_reduce(x0, _symmetric_halo(0)), x0, atol=0.0, rtol=0.0, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "zero-width halo reduce is not the identity")

        # the exchange that follows on the same communicator must see only its own data
        shapes = compute_split_shapes(H * comm_size, comm_size)
        x_full = torch.randn(B, C, H * comm_size, W, device=self.device, dtype=torch.float64)
        offset = sum(shapes[:rank])
        end = offset + shapes[rank]
        got = polar_halo_exchange(x_full[:, :, offset:end, :].contiguous(), _symmetric_halo(r_lat_next))

        expected_top = torch.zeros_like(got[:, :, :r_lat_next, :]) if rank == 0 else x_full[:, :, offset - r_lat_next : offset, :]
        expected_bot = torch.zeros_like(got[:, :, -r_lat_next:, :]) if rank == comm_size - 1 else x_full[:, :, end : end + r_lat_next, :]
        ok = compare_tensors("halo top after zero halo", got[:, :, :r_lat_next, :], expected_top, atol=0.0, rtol=0.0, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "halo top rows after a zero-width exchange")
        ok = compare_tensors("halo bottom after zero halo", got[:, :, -r_lat_next:, :], expected_bot, atol=0.0, rtol=0.0, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "halo bottom rows after a zero-width exchange")


def _uneven_halo_case(comm_size):
    """
    Extents of a flat axis split unevenly, and a read range per rank that differs per side.

    The ranges reach 0, 1 or 2 entries into a neighbour, so some sides move nothing at all,
    and the two sides of a boundary move different amounts, as the bands of a HEALPix grid do.
    """
    shapes = [3 + 2 * (r % 3) for r in range(comm_size)]
    starts = [sum(shapes[:r]) for r in range(comm_size + 1)]
    needs = []
    for r in range(comm_size):
        before = min(shapes[r - 1], r % 2 + 1) if r > 0 else 0
        after = min(shapes[r + 1], (r + 1) % 3) if r < comm_size - 1 else 0
        needs.append((starts[r] - before, starts[r + 1] + after))
    return shapes, starts, needs


class TestPolarHaloPlan(unittest.TestCase):
    """A halo plan with different counts per side and per rank, on a flat axis."""

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    def test_symmetric_plan_pads_where_there_is_no_neighbour(self):
        """The symmetric plan: received on the inside, zero-padded at the poles, and the identity on a single rank."""
        self.assertTrue(PolarHaloPlan.symmetric(2, 0, 1).is_identity)
        self.assertEqual(PolarHaloPlan.symmetric(2, 0, 3), PolarHaloPlan(recv_next=2, send_next=2, pad_prev=2))
        self.assertEqual(PolarHaloPlan.symmetric(2, 1, 3), PolarHaloPlan(recv_prev=2, recv_next=2, send_prev=2, send_next=2))
        self.assertTrue(PolarHaloPlan.symmetric(0, 1, 3).is_identity)

    def test_plans_of_neighbours_match(self):
        """What a rank sends to a neighbour is what that neighbour receives from it."""
        for comm_size in (1, 2, 3, 5):
            shapes, starts, needs = _uneven_halo_case(comm_size)
            plans = [PolarHaloPlan.from_needs(shapes, needs, r) for r in range(comm_size)]
            for r, plan in enumerate(plans):
                lo, hi = needs[r]
                self.assertEqual((plan.before, plan.after), (starts[r] - lo, hi - starts[r + 1]))
                self.assertEqual((plan.pad_prev, plan.pad_next), (0, 0))
                if r > 0:
                    self.assertEqual(plan.send_prev, plans[r - 1].recv_next)
                if r < comm_size - 1:
                    self.assertEqual(plan.send_next, plans[r + 1].recv_prev)
            self.assertEqual((plans[0].send_prev, plans[0].recv_prev, plans[-1].send_next, plans[-1].recv_next), (0, 0, 0, 0))

    def test_a_range_past_a_neighbour_is_refused(self):
        """The exchange reaches immediate neighbours only; a wider range, or one past the axis, raises."""
        shapes = [4, 2, 4]
        with self.assertRaisesRegex(ValueError, "immediate neighbours"):
            PolarHaloPlan.from_needs(shapes, [(0, 4), (4, 6), (1, 10)], 0)  # rank 2 needs 3 of rank 1's 2
        with self.assertRaisesRegex(ValueError, "immediate neighbours"):
            PolarHaloPlan.from_needs(shapes, [(0, 7), (4, 6), (6, 10)], 1)  # rank 0 needs past rank 1
        with self.assertRaisesRegex(ValueError, "immediate neighbours"):
            PolarHaloPlan.from_needs(shapes, [(-1, 4), (4, 6), (6, 10)], 0)  # before the start of the axis
        with self.assertRaisesRegex(ValueError, "non-negative"):
            PolarHaloPlan(recv_prev=-1)

    def test_exchange_gathers_exactly_the_needed_range(self):
        """The halo-padded block is the global range the rank asked for, and a later exchange is unaffected."""
        set_seed(333)
        comm_size, rank = thd.polar_group_size(), thd.polar_group_rank()
        shapes, starts, needs = _uneven_halo_case(comm_size)
        plan = PolarHaloPlan.from_needs(shapes, needs, rank)

        x_full = torch.randn(2, 3, starts[-1], device=self.device, dtype=torch.float64)
        x_local = x_full[..., starts[rank] : starts[rank + 1]].contiguous()
        lo, hi = needs[rank]
        ok = compare_tensors("planned halo", polar_halo_exchange(x_local, plan, lat_dim=-1), x_full[..., lo:hi], atol=0.0, rtol=0.0, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "planned halo")

        # sides with a zero count posted nothing, so the next exchange sees only its own data
        if min(shapes) >= 1 and comm_size > 1:
            got = polar_halo_exchange(x_local, _symmetric_halo(1), lat_dim=-1)
            expected = torch.cat(
                [
                    torch.zeros_like(x_local[..., :1]) if rank == 0 else x_full[..., starts[rank] - 1 : starts[rank]],
                    x_local,
                    torch.zeros_like(x_local[..., :1]) if rank == comm_size - 1 else x_full[..., starts[rank + 1] : starts[rank + 1] + 1],
                ],
                dim=-1,
            )
            ok = compare_tensors("symmetric halo after a planned one", got, expected, atol=0.0, rtol=0.0, verbose=False)
            self.assertTrue(reduce_success(ok, self.device), "symmetric halo after a planned one")

    def test_a_rank_with_nothing_to_move_is_left_out_correctly(self):
        """
        A plan in which the last rank moves nothing at all, the case NCCL refuses as a group's first P2P call.

        Every rank starts the polar group with a collective before its first exchange, so the
        group is started afterwards, and the ranks that do exchange get their ranges.
        """
        comm_size, rank = thd.polar_group_size(), thd.polar_group_rank()
        shapes = [4] * comm_size
        starts = [4 * r for r in range(comm_size + 1)]
        # only rank 0 reads one entry of rank 1; everyone else reads its own block
        needs = [(starts[r], starts[r + 1] + (1 if r == 0 and comm_size > 1 else 0)) for r in range(comm_size)]
        plan = PolarHaloPlan.from_needs(shapes, needs, rank)
        if comm_size > 2 and rank == comm_size - 1:
            self.assertTrue(plan.is_identity)

        x_full = torch.arange(starts[-1], dtype=torch.float64, device=self.device).expand(2, -1)
        got = polar_halo_exchange(x_full[..., starts[rank] : starts[rank + 1]].contiguous(), plan, lat_dim=-1)
        lo, hi = needs[rank]
        ok = compare_tensors("sparse halo", got, x_full[..., lo:hi], atol=0.0, rtol=0.0, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "sparse halo")
        if comm_size > 1:
            self.assertTrue(thd.utils._POLAR_GROUP_STARTED)

    def test_a_radius_is_refused_with_the_replacement_named(self):
        """The halo functions take a plan only; a radius, by position or as r_lat, names PolarHaloPlan.symmetric."""
        x = torch.randn(2, 3, 6, 4, device=self.device, dtype=torch.float64)
        for fn in (polar_halo_exchange, polar_halo_reduce):
            with self.subTest(fn=fn.__name__):
                with self.assertRaisesRegex(TypeError, r"PolarHaloPlan\.symmetric"):
                    fn(x, 1)
                with self.assertRaisesRegex(TypeError, r"PolarHaloPlan\.symmetric\(1,"):
                    fn(x, r_lat=1)
        # the old reduce signature (y, r_lat, nlat_local) is caught at the radius, not taken as lat_dim
        with self.assertRaisesRegex(TypeError, "PolarHaloPlan"):
            polar_halo_reduce(x, 1, x.shape[-2])
        # by keyword, the plan is halo
        got = polar_halo_exchange(x, halo=_symmetric_halo(1))
        self.assertEqual(polar_halo_reduce(got, halo=_symmetric_halo(1)).shape, x.shape)

    def test_exchange_backward_returns_every_contribution_home(self):
        """
        The gradient of the exchange sums every rank's contribution to an entry onto its owner.

        The upstream gradients are small integers, drawn alike on every rank for every rank, so
        each rank can form the exact global sum itself and the comparison is exact.
        """
        comm_size, rank = thd.polar_group_size(), thd.polar_group_rank()
        shapes, starts, needs = _uneven_halo_case(comm_size)
        plan = PolarHaloPlan.from_needs(shapes, needs, rank)

        generator = torch.Generator().manual_seed(333)
        upstream = [torch.randint(-8, 9, (2, 3, hi - lo), generator=generator).to(torch.float64) for lo, hi in needs]
        expected = torch.zeros(2, 3, starts[-1], dtype=torch.float64)
        for (lo, hi), g in zip(needs, upstream):
            expected[..., lo:hi] += g

        x_local = torch.randn(2, 3, shapes[rank], device=self.device, dtype=torch.float64, requires_grad=True)
        (polar_halo_exchange(x_local, plan, lat_dim=-1) * upstream[rank].to(self.device)).sum().backward()
        ok = compare_tensors("halo gradient", x_local.grad, expected[..., starts[rank] : starts[rank + 1]].to(self.device), atol=0.0, rtol=0.0, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "halo gradient")

        # the reduce is the same map
        reduced = polar_halo_reduce(upstream[rank].to(self.device), plan, lat_dim=-1)
        ok = compare_tensors("halo reduce", reduced, expected[..., starts[rank] : starts[rank + 1]].to(self.device), atol=0.0, rtol=0.0, verbose=False)
        self.assertTrue(reduce_success(ok, self.device), "halo reduce")


# Error budget in ULPs of the largest reference entry, in the dtype of the case, for the
# double-backward tests: small matmuls, stencils and cross-rank sums, reassociated against the
# serial reference and carried through two derivatives (measured: 5.2 in float64 and 4.6 under
# fp16/bf16 autocast, on grids up to 4x2, where no group has more than 4 ranks).
_DOUBLE_BACKWARD_ULPS = 16

# ... for a primitive whose sums span at most this many ranks. The rounding of a reassociated
# sum grows with its number of terms, so the budget grows in proportion beyond it: the spatial
# primitives sum over every rank of the process grid, 8 on the 2x4 and 4x2 CI grids, where
# the float64 second-order gradient of reduce_from_scatter_to_spatial_region measured 7.4 ULPs
# on aarch64 and exceeded 16 on the x86 CI runners, whose BLAS sums the matmuls in another order.
_DOUBLE_BACKWARD_RANKS = 4


def _double_backward_ulps(group_size: int) -> float:
    """The double-backward budget for a primitive that reduces over ``group_size`` ranks, see _DOUBLE_BACKWARD_RANKS."""
    return _DOUBLE_BACKWARD_ULPS * max(1.0, group_size / _DOUBLE_BACKWARD_RANKS)


_DOUBLE_BACKWARD_SHAPES = [
    # B, C, H,  W   ── H=9 and W=13 split unevenly over 2 and 4 ranks, W=10 over 4
    [2, 3, 9, 10],
    [1, 2, 8, 13],
]

_DOUBLE_BACKWARD_DTYPES = [torch.float64, torch.float16, torch.bfloat16]

_DOUBLE_BACKWARD_CASES = [shape + [dtype] for shape in _DOUBLE_BACKWARD_SHAPES for dtype in _DOUBLE_BACKWARD_DTYPES]

_DOUBLE_BACKWARD_HALO_CASES = [shape + [r_lat, dtype] for shape in _DOUBLE_BACKWARD_SHAPES for r_lat in (1, 2) for dtype in _DOUBLE_BACKWARD_DTYPES]


# every autograd Function of the primitives: each backward applies its adjoint, so wrapping their
# forwards sees the communication of the forward and of both backward passes
_PRIMITIVE_FUNCTIONS = sorted(
    (obj for obj in vars(_primitives).values() if isinstance(obj, type) and issubclass(obj, torch.autograd.Function) and obj is not torch.autograd.Function),
    key=lambda f: f.__name__,
)


@contextlib.contextmanager
def _record_primitive_dtypes():
    """
    Record ``(phase, input dtype, output dtype)`` for every call of a primitive's autograd Function.

    Yields the list of calls and a dict whose ``"phase"`` the caller sets before each pass.
    """
    calls, state = [], {"phase": None}

    def wrap(forward):
        def recorded(x, *args):
            out = forward(x, *args)
            calls.append((state["phase"], x.dtype, out.dtype))
            return out

        return staticmethod(recorded)

    with contextlib.ExitStack() as stack:
        for fn in _PRIMITIVE_FUNCTIONS:
            stack.enter_context(mock.patch.object(fn, "forward", wrap(fn.forward)))
        yield calls, state


def _grad_and_penalty_grad(x, loss_fn, reduce_fn, device_type, dtype, state=None):
    """First-order gradient g = dL/dx and the gradient of the penalty |g|^2, which is 2 H g.

    The loss is evaluated under ``maybe_autocast``, and both gradients outside it. ``state``,
    from :func:`_record_primitive_dtypes`, labels the primitive calls of each pass.
    """
    state = {} if state is None else state
    state["phase"] = "forward"
    with maybe_autocast(device_type, dtype):
        loss = loss_fn(x)
    state["phase"] = "first backward"
    (g,) = torch.autograd.grad(loss, x, create_graph=True)
    state["phase"] = "second backward"
    (h,) = torch.autograd.grad(reduce_fn(torch.sum(g * g)), x)
    return g.detach(), h


def _mix_lat(m, x):
    """Multiply the latitude axis (dim -2) of ``x`` by the matrix ``m``."""
    return torch.einsum("ij,...jw->...iw", m, x)


def _stencil(xh, w, nlat_out):
    """Latitude stencil out[i] = sum_k w[k] * xh[i + k] over a halo-padded ``xh``."""
    return sum(w[k] * xh.narrow(-2, k, nlat_out) for k in range(len(w)))


def _stencil_transpose(x, w, r_lat):
    """Adjoint of :func:`_stencil`: scatter w[k] * x[i] into row i + k of a tensor 2 * r_lat rows longer."""
    return sum(F.pad(w[k] * x, (0, 0, k, 2 * r_lat - k)) for k in range(len(w)))


class TestDoubleBackward(unittest.TestCase):
    """Second-order gradients through the communication primitives.

    Each test differentiates a loss built on one primitive twice: the gradient penalty
    d/dx |dL/dx|^2 (a Hessian-vector product) is compared with the same computation on the
    full tensor without communication. A backward that runs a raw collective hands back a
    gradient with no graph, so the penalty then either raises or silently drops the cross-rank
    terms, while the first-order gradient stays exact. Every loss mixes entries with a matrix
    before a tanh: an elementwise loss has a diagonal Hessian and hides the dropped terms, and
    the bounded tanh keeps the second-order gradients within fp16 range.

    Each test runs in float64, and in fp32 under autocast to fp16 and bf16: inputs and weights
    stay fp32, and only ``maybe_autocast`` lowers the precision. A local matmul precedes every
    primitive, so under autocast the collectives move fp16/bf16 tensors in the forward and in
    both backward passes, as they do inside the layers. ``_check`` asserts this, that no
    primitive changes the dtype, and that both gradients come back in the input's dtype.
    """

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)

    def _shard_lat(self, t):
        return split_tensor_dim(t, dim=-2, dimsize=thd.polar_group_size(), dimrank=self.polar_rank)

    def _shard_lon(self, t, group_size, rank):
        return split_tensor_dim(t, dim=-1, dimsize=group_size, dimrank=rank)

    def _randn(self, *shape, case_dtype):
        """
        Inputs and weights of a case: float64 for the float64 case, and float32 for the fp16 and
        bf16 cases, which run under autocast. No tensor is created in fp16 or bf16.
        """
        return torch.randn(*shape, device=self.device, dtype=torch.float64 if case_dtype == torch.float64 else torch.float32)

    def _check(self, name, x_full, local, loss_serial, loss_dist, reduce_fn, dtype, group_size, verbose):
        """
        Compare dL/dx and d/dx |dL/dx|^2 of ``loss_dist`` on ``local(x_full)`` with ``local`` of the serial ones,
        and check the dtypes through both backward passes.

        ``group_size`` is the size of the group the primitive communicates over; on a single rank
        the backwards skip communication, so there are no backward calls to check.
        """
        g_ref, h_ref = _grad_and_penalty_grad(x_full.clone().requires_grad_(True), loss_serial, lambda t: t, self.device.type, dtype)
        x = local(x_full).clone().requires_grad_(True)
        with _record_primitive_dtypes() as (calls, state):
            g, h = _grad_and_penalty_grad(x, loss_dist, reduce_fn, self.device.type, dtype, state)

        # the gradients come back in the dtype of the input, whatever ran under autocast
        self.assertEqual(g.dtype, x.dtype, f"{name}: first-order gradient dtype")
        self.assertEqual(h.dtype, x.dtype, f"{name}: second-order gradient dtype")
        # no primitive changes the dtype, in the forward or in either backward
        for phase, dt_in, dt_out in calls:
            self.assertEqual(dt_out, dt_in, f"{name}: a primitive call in the {phase} pass returned {dt_out} for a {dt_in} input")
        # under autocast the matmul before the primitive hands it the low-precision dtype, so the
        # collectives move fp16/bf16 in the forward and, through the adjoints, in both backwards;
        # only the reductions of the scalar losses, which autocast keeps in fp32, move fp32
        allowed = {torch.float64} if dtype == torch.float64 else {dtype, torch.float32}
        phases = ("forward", "first backward", "second backward") if group_size > 1 else ("forward",)
        for phase in phases:
            seen = {dt_in for p, dt_in, _ in calls if p == phase}
            self.assertTrue(seen <= allowed, f"{name}: the {phase} pass moved {seen}, expected only {allowed}")
            self.assertIn(dtype, seen, f"{name}: no primitive call in the {phase} pass ran in {dtype}")

        verbose = verbose and self.world_rank == 0
        ulps = _double_backward_ulps(group_size)
        ok = compare_tensors(f"{name} grad", g, local(g_ref), atol=0.0, rtol=0.0, ulps=ulps, eps_dtype=dtype, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), f"{name}: first-order gradient does not match the serial one")
        ok = compare_tensors(f"{name} penalty grad", h, local(h_ref), atol=0.0, rtol=0.0, ulps=ulps, eps_dtype=dtype, verbose=verbose)
        self.assertTrue(reduce_success(ok, self.device), f"{name}: second-order gradient does not match the serial one")

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_copy_to_polar_region(self, B, C, H, W, dtype, verbose=False):
        """Replicated input, a different latitude mix on every polar rank, summed by the reduce."""
        set_seed(333)
        size = thd.polar_group_size()
        x = self._randn(B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        a = self._randn(size, H, H, case_dtype=dtype) / H**0.5

        def loss_serial(x):
            return sum(torch.sum(torch.tanh(_mix_lat(a[r], x @ p))) for r in range(size))

        def loss_dist(x):
            return reduce_from_polar_region(torch.sum(torch.tanh(_mix_lat(a[self.polar_rank], copy_to_polar_region(x @ p)))))

        self._check("copy_to_polar_region", x, lambda t: t, loss_serial, loss_dist, lambda t: t, dtype, thd.polar_group_size(), verbose)

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_copy_to_azimuth_region(self, B, C, H, W, dtype, verbose=False):
        """Replicated input, a different longitude mix on every azimuth rank, summed by the reduce."""
        set_seed(333)
        size = thd.azimuth_group_size()
        x = self._randn(B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        a = self._randn(size, W, W, case_dtype=dtype) / W**0.5

        def loss_serial(x):
            return sum(torch.sum(torch.tanh(((x @ p) @ a[r]))) for r in range(size))

        def loss_dist(x):
            return reduce_from_azimuth_region(torch.sum(torch.tanh((copy_to_azimuth_region(x @ p) @ a[self.azimuth_rank]))))

        self._check("copy_to_azimuth_region", x, lambda t: t, loss_serial, loss_dist, lambda t: t, dtype, thd.azimuth_group_size(), verbose)

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_copy_to_spatial_region(self, B, C, H, W, dtype, verbose=False):
        """Replicated input, a different latitude mix on every spatial rank, summed by the reduce."""
        set_seed(333)
        size, rank = thd.spatial_group_size(), thd.spatial_group_rank()
        x = self._randn(B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        a = self._randn(size, H, H, case_dtype=dtype) / H**0.5

        def loss_serial(x):
            return sum(torch.sum(torch.tanh(_mix_lat(a[r], x @ p))) for r in range(size))

        def loss_dist(x):
            return reduce_from_spatial_region(torch.sum(torch.tanh(_mix_lat(a[rank], copy_to_spatial_region(x @ p)))))

        self._check("copy_to_spatial_region", x, lambda t: t, loss_serial, loss_dist, lambda t: t, dtype, size, verbose)

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_reduce_from_spatial_region(self, B, C, H, W, dtype, verbose=False):
        """Every spatial rank holds one term of a sum, which is mixed after the reduce."""
        set_seed(333)
        size, rank = thd.spatial_group_size(), thd.spatial_group_rank()
        x = self._randn(size, B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        m = self._randn(H, H, case_dtype=dtype) / H**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh(_mix_lat(m, (x @ p).sum(dim=0))))

        def loss_dist(x):
            return torch.sum(torch.tanh(_mix_lat(m, reduce_from_spatial_region(x @ p))))

        self._check("reduce_from_spatial_region", x, lambda t: t[rank], loss_serial, loss_dist, reduce_from_spatial_region, dtype, size, verbose)

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_reduce_from_polar_region(self, B, C, H, W, dtype, verbose=False):
        """Every polar rank holds one term of a sum, which is mixed after the reduce."""
        set_seed(333)
        size = thd.polar_group_size()
        x = self._randn(size, B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        m = self._randn(H, H, case_dtype=dtype) / H**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh(_mix_lat(m, (x @ p).sum(dim=0))))

        def loss_dist(x):
            return torch.sum(torch.tanh(_mix_lat(m, reduce_from_polar_region(x @ p))))

        self._check("reduce_from_polar_region", x, lambda t: t[self.polar_rank], loss_serial, loss_dist, reduce_from_polar_region, dtype, thd.polar_group_size(), verbose)

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_reduce_from_azimuth_region(self, B, C, H, W, dtype, verbose=False):
        """Every azimuth rank holds one term of a sum, which is mixed after the reduce."""
        set_seed(333)
        size = thd.azimuth_group_size()
        x = self._randn(size, B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        n = self._randn(W, W, case_dtype=dtype) / W**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh(((x @ p).sum(dim=0) @ n)))

        def loss_dist(x):
            return torch.sum(torch.tanh((reduce_from_azimuth_region(x @ p) @ n)))

        self._check("reduce_from_azimuth_region", x, lambda t: t[self.azimuth_rank], loss_serial, loss_dist, reduce_from_azimuth_region, dtype, thd.azimuth_group_size(), verbose)

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_scatter_to_polar_region(self, B, C, H, W, dtype, verbose=False):
        """Replicated input mixed in latitude, scattered along latitude and mixed in longitude."""
        set_seed(333)
        x = self._randn(B, C, H, W, case_dtype=dtype)
        m = self._randn(H, H, case_dtype=dtype) / H**0.5
        n = self._randn(W, W, case_dtype=dtype) / W**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh((_mix_lat(m, x) @ n)))

        def loss_dist(x):
            return reduce_from_polar_region(torch.sum(torch.tanh((scatter_to_polar_region(_mix_lat(m, x), -2) @ n))))

        self._check("scatter_to_polar_region", x, lambda t: t, loss_serial, loss_dist, lambda t: t, dtype, thd.polar_group_size(), verbose)

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_gather_from_polar_region(self, B, C, H, W, dtype, verbose=False):
        """Latitude-sharded input, gathered and mixed in latitude."""
        set_seed(333)
        shapes = compute_split_shapes(H, thd.polar_group_size())
        x = self._randn(B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        m = self._randn(H, H, case_dtype=dtype) / H**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh(_mix_lat(m, x @ p)))

        def loss_dist(x):
            return torch.sum(torch.tanh(_mix_lat(m, gather_from_polar_region(x @ p, -2, shapes))))

        self._check("gather_from_polar_region", x, self._shard_lat, loss_serial, loss_dist, reduce_from_polar_region, dtype, thd.polar_group_size(), verbose)

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_gather_from_copy_to_polar_region(self, B, C, H, W, dtype, verbose=False):
        """Latitude-sharded input, gathered, and a differently weighted partial loss on every polar rank."""
        set_seed(333)
        size = thd.polar_group_size()
        shapes = compute_split_shapes(H, size)
        x = self._randn(B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        m = self._randn(H, H, case_dtype=dtype) / H**0.5
        c = torch.rand(size, device=self.device, dtype=x.dtype) + 0.5

        def loss_serial(x):
            return c.sum() * torch.sum(torch.tanh(_mix_lat(m, x @ p)))

        def loss_dist(x):
            return reduce_from_polar_region(c[self.polar_rank] * torch.sum(torch.tanh(_mix_lat(m, gather_from_copy_to_polar_region(x @ p, -2, shapes)))))

        self._check("gather_from_copy_to_polar_region", x, self._shard_lat, loss_serial, loss_dist, reduce_from_polar_region, dtype, thd.polar_group_size(), verbose)

    @parameterized.expand([case + [split] for case in _DOUBLE_BACKWARD_CASES for split in ("natural", "skewed")], skip_on_empty=True)
    def test_gather_from_copy_to_azimuth_region(self, B, C, H, W, dtype, split, verbose=False):
        """
        Longitude-sharded input, gathered, and a differently weighted partial loss on every
        azimuth rank. "skewed" gathers chunks of other sizes than the natural split, which
        the backward's reduce-scatter has to return as they came.
        """
        set_seed(333)
        size, rank = thd.azimuth_group_size(), self.azimuth_rank
        shapes = compute_split_shapes(W, size) if split == "natural" else [1] * (size - 1) + [W - (size - 1)]
        start = sum(shapes[:rank])
        x = self._randn(B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        m = self._randn(H, H, case_dtype=dtype) / H**0.5
        c = torch.rand(size, device=self.device, dtype=x.dtype) + 0.5

        def loss_serial(x):
            return c.sum() * torch.sum(torch.tanh(_mix_lat(m, x) @ p))

        def loss_dist(x):
            return reduce_from_azimuth_region(c[rank] * torch.sum(torch.tanh(gather_from_copy_to_azimuth_region(_mix_lat(m, x), -1, shapes) @ p)))

        local = lambda t: t[..., start : start + shapes[rank]]
        self._check(f"gather_from_copy_to_azimuth_region ({split})", x, local, loss_serial, loss_dist, reduce_from_azimuth_region, dtype, size, verbose)

    def _spatial_chunks(self, W, split):
        """Chunk sizes along W for every spatial rank, the natural split or a skewed one, and this rank's start."""
        size, rank = thd.spatial_group_size(), thd.spatial_group_rank()
        shapes = compute_split_shapes(W, size) if split == "natural" else [1] * (size - 1) + [W - (size - 1)]
        return size, rank, shapes, sum(shapes[:rank])

    @parameterized.expand([case + [split] for case in _DOUBLE_BACKWARD_CASES for split in ("natural", "skewed")], skip_on_empty=True)
    def test_gather_from_copy_to_spatial_region(self, B, C, H, W, dtype, split, verbose=False):
        """
        Every spatial rank holds a chunk of W, gathered in the order of the spatial group's
        ranks, and a differently weighted partial loss on every rank; uneven chunks too.
        """
        set_seed(333)
        size, rank, shapes, start = self._spatial_chunks(W, split)
        x = self._randn(B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        m = self._randn(H, H, case_dtype=dtype) / H**0.5
        c = torch.rand(size, device=self.device, dtype=x.dtype) + 0.5

        def loss_serial(x):
            return c.sum() * torch.sum(torch.tanh(_mix_lat(m, x) @ p))

        def loss_dist(x):
            return reduce_from_spatial_region(c[rank] * torch.sum(torch.tanh(gather_from_copy_to_spatial_region(_mix_lat(m, x), -1, shapes) @ p)))

        local = lambda t: t[..., start : start + shapes[rank]]
        self._check(f"gather_from_copy_to_spatial_region ({split})", x, local, loss_serial, loss_dist, reduce_from_spatial_region, dtype, size, verbose)

    @parameterized.expand([case + [split] for case in _DOUBLE_BACKWARD_CASES for split in ("natural", "skewed")], skip_on_empty=True)
    def test_reduce_from_scatter_to_spatial_region(self, B, C, H, W, dtype, split, verbose=False):
        """Every spatial rank holds one term of a sum, reduce-scattered into uneven chunks of W and mixed in latitude."""
        set_seed(333)
        size, rank, shapes, _ = self._spatial_chunks(W, split)
        x = self._randn(size, B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        m = self._randn(H, H, case_dtype=dtype) / H**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh(_mix_lat(m, (x @ p).sum(dim=0))))

        def loss_dist(x):
            return reduce_from_spatial_region(torch.sum(torch.tanh(_mix_lat(m, reduce_from_scatter_to_spatial_region(x @ p, -1, shapes)))))

        self._check(f"reduce_from_scatter_to_spatial_region ({split})", x, lambda t: t[rank], loss_serial, loss_dist, reduce_from_spatial_region, dtype, size, verbose)

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_reduce_from_scatter_to_polar_region(self, B, C, H, W, dtype, verbose=False):
        """Every polar rank holds one term of a sum, reduce-scattered along latitude and mixed in longitude."""
        set_seed(333)
        size = thd.polar_group_size()
        x = self._randn(size, B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        n = self._randn(W, W, case_dtype=dtype) / W**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh(((x @ p).sum(dim=0) @ n)))

        def loss_dist(x):
            return reduce_from_polar_region(torch.sum(torch.tanh((reduce_from_scatter_to_polar_region(x @ p, -2) @ n))))

        self._check(
            "reduce_from_scatter_to_polar_region", x, lambda t: t[self.polar_rank], loss_serial, loss_dist, reduce_from_polar_region, dtype, thd.polar_group_size(), verbose
        )

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_reduce_from_scatter_to_azimuth_region(self, B, C, H, W, dtype, verbose=False):
        """Every azimuth rank holds one term of a sum, reduce-scattered along longitude and mixed in latitude."""
        set_seed(333)
        size = thd.azimuth_group_size()
        x = self._randn(size, B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        m = self._randn(H, H, case_dtype=dtype) / H**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh(_mix_lat(m, (x @ p).sum(dim=0))))

        def loss_dist(x):
            return reduce_from_azimuth_region(torch.sum(torch.tanh(_mix_lat(m, reduce_from_scatter_to_azimuth_region(x @ p, -1)))))

        self._check(
            "reduce_from_scatter_to_azimuth_region", x, lambda t: t[self.azimuth_rank], loss_serial, loss_dist, reduce_from_azimuth_region, dtype, thd.azimuth_group_size(), verbose
        )

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_distributed_transpose_polar(self, B, C, H, W, dtype, verbose=False):
        """Longitude-sharded input mixed in latitude, transposed to latitude-sharded and mixed in longitude."""
        set_seed(333)
        size, rank = thd.polar_group_size(), self.polar_rank
        x = self._randn(B, C, H, W, case_dtype=dtype)
        m = self._randn(H, H, case_dtype=dtype) / H**0.5
        n = self._randn(W, W, case_dtype=dtype) / W**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh((_mix_lat(m, x) @ n)))

        def loss_dist(x):
            return reduce_from_polar_region(torch.sum(torch.tanh((distributed_transpose_polar(_mix_lat(m, x), (2, 3), compute_split_shapes(W, size)) @ n))))

        self._check(
            "distributed_transpose_polar", x, lambda t: self._shard_lon(t, size, rank), loss_serial, loss_dist, reduce_from_polar_region, dtype, thd.polar_group_size(), verbose
        )

    @parameterized.expand(_DOUBLE_BACKWARD_CASES, skip_on_empty=True)
    def test_distributed_transpose_azimuth(self, B, C, H, W, dtype, verbose=False):
        """Longitude-sharded input mixed in latitude, transposed to latitude-sharded and mixed in longitude."""
        set_seed(333)
        size, rank = thd.azimuth_group_size(), self.azimuth_rank
        x = self._randn(B, C, H, W, case_dtype=dtype)
        m = self._randn(H, H, case_dtype=dtype) / H**0.5
        n = self._randn(W, W, case_dtype=dtype) / W**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh((_mix_lat(m, x) @ n)))

        def loss_dist(x):
            return reduce_from_azimuth_region(torch.sum(torch.tanh((distributed_transpose_azimuth(_mix_lat(m, x), (2, 3), compute_split_shapes(W, size)) @ n))))

        self._check(
            "distributed_transpose_azimuth",
            x,
            lambda t: self._shard_lon(t, size, rank),
            loss_serial,
            loss_dist,
            reduce_from_azimuth_region,
            dtype,
            thd.azimuth_group_size(),
            verbose,
        )

    @parameterized.expand(_DOUBLE_BACKWARD_HALO_CASES, skip_on_empty=True)
    def test_polar_halo_exchange(self, B, C, H, W, r_lat, dtype, verbose=False):
        """Latitude-sharded input, a latitude stencil over the borrowed halo rows, mixed in longitude."""
        set_seed(333)
        shapes = compute_split_shapes(H, thd.polar_group_size())
        if len(shapes) == 1:
            self.skipTest("halo exchange is an identity on a single polar rank")
        if r_lat > min(shapes):
            self.skipTest(f"halo {r_lat} exceeds the smallest local latitude count {min(shapes)}")
        x = self._randn(B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        w = self._randn(2 * r_lat + 1, case_dtype=dtype)
        n = self._randn(W, W, case_dtype=dtype) / W**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh((_stencil(F.pad(x @ p, (0, 0, r_lat, r_lat)), w, H) @ n)))

        def loss_dist(x):
            return reduce_from_polar_region(torch.sum(torch.tanh((_stencil(polar_halo_exchange(x @ p, _symmetric_halo(r_lat)), w, x.shape[-2]) @ n))))

        self._check("polar_halo_exchange", x, self._shard_lat, loss_serial, loss_dist, reduce_from_polar_region, dtype, thd.polar_group_size(), verbose)

    @parameterized.expand(_DOUBLE_BACKWARD_HALO_CASES, skip_on_empty=True)
    def test_polar_halo_reduce(self, B, C, H, W, r_lat, dtype, verbose=False):
        """Latitude-sharded input, a transposed latitude stencil writing into the halo rows, mixed in longitude."""
        set_seed(333)
        shapes = compute_split_shapes(H, thd.polar_group_size())
        if len(shapes) == 1:
            self.skipTest("halo reduce is an identity on a single polar rank")
        if r_lat > min(shapes):
            self.skipTest(f"halo {r_lat} exceeds the smallest local latitude count {min(shapes)}")
        x = self._randn(B, C, H, W, case_dtype=dtype)
        p = self._randn(W, W, case_dtype=dtype) / W**0.5
        w = self._randn(2 * r_lat + 1, case_dtype=dtype)
        n = self._randn(W, W, case_dtype=dtype) / W**0.5

        def loss_serial(x):
            return torch.sum(torch.tanh((_stencil_transpose(x @ p, w, r_lat).narrow(-2, r_lat, H) @ n)))

        def loss_dist(x):
            y = polar_halo_reduce(_stencil_transpose(x @ p, w, r_lat), _symmetric_halo(r_lat))
            return reduce_from_polar_region(torch.sum(torch.tanh((y @ n))))

        self._check("polar_halo_reduce", x, self._shard_lat, loss_serial, loss_dist, reduce_from_polar_region, dtype, thd.polar_group_size(), verbose)
