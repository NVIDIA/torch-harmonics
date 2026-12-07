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
import unittest
from unittest import mock

import torch
import torch.distributed as dist
from testutils import setup_class_from_context, setup_module, teardown_module

import torch_harmonics.distributed as thd
import torch_harmonics.distributed.utils as _utils

_DIST_CTX = {}

_STATE = (
    "_POLAR_PARALLEL_GROUP",
    "_AZIMUTH_PARALLEL_GROUP",
    "_SPATIAL_PARALLEL_GROUP",
    "_SPATIAL_GROUP_OWNED",
    "_SPATIAL_RANK_GRID",
    "_IS_INITIALIZED",
    "_POLAR_GROUP_STARTED",
)


@contextlib.contextmanager
def _restored_setup():
    """
    Put the harness' distributed setup back afterwards exactly as it was, rather than by
    another init, which would create another communicator, or by finalize, which would
    destroy the harness' groups.
    """
    saved = {name: getattr(_utils, name) for name in _STATE}
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(_utils, name, value)


def setUpModule():
    setup_module(_DIST_CTX)


def tearDownModule():
    teardown_module(_DIST_CTX)


class TestSpatialGroup(unittest.TestCase):
    """The spatial group thd.init sets up over the polar x azimuth block, and its rank grid."""

    @classmethod
    def setUpClass(cls):
        setup_class_from_context(cls, _DIST_CTX)
        cls.block_size = cls.grid_size_polar * cls.grid_size_azimuth

    def _all_gather(self, values, group):
        return _utils._all_gather_ints(values, group)

    def test_spans_the_block(self):
        self.assertEqual(thd.is_distributed_spatial(), self.block_size > 1)
        self.assertEqual(thd.spatial_group_size(), self.block_size)
        if self.block_size > 1:
            self.assertEqual(sorted(dist.get_process_group_ranks(thd.spatial_group())), list(range(self.block_size)))
        else:
            self.assertIsNone(thd.spatial_group())
            self.assertEqual(thd.spatial_group_rank(), 0)

    def test_one_split_axis_is_its_own_group(self):
        """With one axis split there is nothing to create: the spatial group is that axis' group."""
        group = thd.spatial_group()
        if self.grid_size_polar > 1 and self.grid_size_azimuth == 1:
            self.assertIs(group, self.polar_group)
        elif self.grid_size_azimuth > 1 and self.grid_size_polar == 1:
            self.assertIs(group, self.azimuth_group)
        elif self.block_size > 1:
            self.assertIsNot(group, self.polar_group)
            self.assertIsNot(group, self.azimuth_group)
            self.assertTrue(_utils._SPATIAL_GROUP_OWNED)

    def test_rank_grid_names_the_chunk_holders(self):
        """Entry [p][a] is the spatial rank of the rank holding polar chunk p and azimuth chunk a, on every rank."""
        grid = thd.spatial_rank_grid()
        # all communication first and every check after it, so that a failure on one rank
        # fails there instead of leaving the others waiting in a collective it skipped
        chunks, flat_grids = [[thd.polar_group_rank(), thd.azimuth_group_rank()]], [[r for row in grid for r in row]]
        if self.block_size > 1:
            chunks = self._all_gather(chunks[0], thd.spatial_group())
            flat_grids = self._all_gather(flat_grids[0], thd.spatial_group())

        self.assertEqual((len(grid), len(grid[0])), (self.grid_size_polar, self.grid_size_azimuth))
        self.assertEqual(grid[thd.polar_group_rank()][thd.azimuth_group_rank()], thd.spatial_group_rank())
        for spatial_rank, (p, a) in enumerate(chunks):
            self.assertEqual(grid[p][a], spatial_rank)
        self.assertTrue(all(g == flat_grids[0] for g in flat_grids), "ranks disagree on the rank grid")

    def test_all_reduce_matches_polar_then_azimuth(self):
        """One all-reduce over the spatial group is the two chained ones over the axes."""
        x = torch.full((3,), float(self.world_rank + 1), device=self.device, dtype=torch.float64)
        two_step = x.clone()
        if self.polar_group is not None:
            dist.all_reduce(two_step, group=self.polar_group)
        if self.azimuth_group is not None:
            dist.all_reduce(two_step, group=self.azimuth_group)
        one_step = x.clone()
        if thd.is_distributed_spatial():
            dist.all_reduce(one_step, group=thd.spatial_group())
        self.assertTrue(torch.equal(one_step, two_step))

    def test_ring_visits_every_chunk(self):
        """
        A ring through the spatial group, the pattern a ring key/value exchange needs: every
        rank passes what it holds to the next spatial rank and receives from the previous
        one, and after a full turn has seen every chunk once, which the grid identifies.
        """
        if not thd.is_distributed_spatial():
            raise unittest.SkipTest("a single rank has no ring")
        size, rank, group = thd.spatial_group_size(), thd.spatial_group_rank(), thd.spatial_group()
        chunk_of = {r: (p, a) for p, row in enumerate(thd.spatial_rank_grid()) for a, r in enumerate(row)}

        held = torch.tensor([thd.polar_group_rank(), thd.azimuth_group_rank()], device=self.device, dtype=torch.int64)
        # the whole turn first and the checks after it, so that a mismatch on one rank cannot
        # stop it halfway and leave its neighbours waiting on a send or receive
        seen = [tuple(held.tolist())]
        for _ in range(1, size):
            received = torch.empty_like(held)
            ops = [
                dist.P2POp(dist.isend, held, group=group, group_peer=(rank + 1) % size),
                dist.P2POp(dist.irecv, received, group=group, group_peer=(rank - 1) % size),
            ]
            for req in dist.batch_isend_irecv(ops):
                req.wait()
            held = received
            seen.append(tuple(held.tolist()))

        # what arrives at step k left rank - k; the grid says which chunk that rank holds
        self.assertEqual(seen, [chunk_of[(rank - step) % size] for step in range(size)])
        self.assertEqual(sorted(seen), sorted(chunk_of.values()))

    def test_passed_group_is_used(self):
        """A spatial group passed to init is used as it is, and keeps the rank grid."""
        given = dist.new_group(ranks=list(range(self.block_size)))
        with _restored_setup():
            thd.init(self.polar_group, self.azimuth_group, spatial_process_group=given)
            self.assertIs(thd.spatial_group(), given)
            self.assertEqual(thd.spatial_group_size(), self.block_size)
            grid = thd.spatial_rank_grid()
            self.assertEqual(grid[thd.polar_group_rank()][thd.azimuth_group_rank()], dist.get_rank(given))
            # passed in, so finalize destroys it as it does the polar and azimuth groups
            self.assertTrue(_utils._SPATIAL_GROUP_OWNED)

    def _finalize_destroys(self):
        """The groups finalize would destroy, recorded rather than destroyed, and the state it leaves."""
        with mock.patch.object(_utils.dist, "destroy_process_group") as destroy:
            thd.finalize()
        state = {name: getattr(_utils, name) for name in _STATE}
        return [call.args[0] for call in destroy.call_args_list], state

    def test_default_group_is_never_destroyed(self):
        """
        The default group passed as the spatial group, which is valid where one block is the
        whole world, is not the spatial group's to destroy: destroying it would take every
        other group with it. finalize leaves it alone, destroys the rest and resets the state.
        """
        world = dist.group.WORLD
        with _restored_setup():
            thd.init(self.polar_group, self.azimuth_group, spatial_process_group=world)
            self.assertIs(thd.spatial_group(), world)
            self.assertFalse(_utils._SPATIAL_GROUP_OWNED)
            destroyed, state = self._finalize_destroys()

        self.assertFalse(any(group is world for group in destroyed), "finalize destroyed the default group")
        expected = [group for group in (self.polar_group, self.azimuth_group) if group is not None]
        self.assertEqual(len(destroyed), len(expected))
        self.assertTrue(all(any(group is e for e in expected) for group in destroyed))
        self.assertEqual(
            state, {**dict.fromkeys(_STATE[:3]), "_SPATIAL_GROUP_OWNED": False, "_SPATIAL_RANK_GRID": ((0,),), "_IS_INITIALIZED": False, "_POLAR_GROUP_STARTED": False}
        )

    def test_default_group_as_an_axis_is_never_destroyed(self):
        """The same for the default group passed as the polar group, the only split axis: it is then the spatial group too."""
        if self.grid_size_polar == 1 or self.grid_size_azimuth > 1:
            raise unittest.SkipTest("needs the polar axis alone split, so that its group can be the whole world")
        world = dist.group.WORLD
        with _restored_setup():
            thd.init(world, None)
            self.assertIs(thd.spatial_group(), world)
            destroyed, _ = self._finalize_destroys()
        self.assertEqual(destroyed, [])

    def test_mismatched_group_is_refused_everywhere(self):
        """A passed group that is not the block raises on every rank, and leaves the setup as it was."""
        if self.block_size == 1:
            raise unittest.SkipTest("a single rank's own group is its block")
        # dist.new_group is collective: every rank creates every singleton group
        singletons = [dist.new_group(ranks=[r]) for r in range(self.block_size)]
        before = (thd.spatial_group(), thd.spatial_rank_grid())
        with self.assertRaisesRegex(ValueError, "does not hold exactly the ranks"):
            thd.init(self.polar_group, self.azimuth_group, spatial_process_group=singletons[self.world_rank])
        self.assertEqual((thd.spatial_group(), thd.spatial_rank_grid()), before)

    def test_without_torch_distributed(self):
        """Without an initialized default group there is nothing to set up, and nothing to pass."""
        with mock.patch.object(_utils.dist, "is_initialized", return_value=False):
            self.assertEqual(_utils._setup_spatial_group(None, None, None), (None, False, ((0,),)))
            with self.assertRaises(ValueError):
                _utils._setup_spatial_group(None, None, object())


if __name__ == "__main__":
    unittest.main()
