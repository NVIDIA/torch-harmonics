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

# we need this in order to enable distributed
import os
from typing import List, Tuple

import torch
import torch.distributed as dist

from torch_harmonics.grid import RegularGridS2

# those need to be global
_POLAR_PARALLEL_GROUP = None
_AZIMUTH_PARALLEL_GROUP = None
_IS_INITIALIZED = False

# the spatial group spans the polar x azimuth block, see init
_SPATIAL_PARALLEL_GROUP = None
# whether finalize destroys it: not when it is the polar or azimuth group itself
_SPATIAL_GROUP_OWNED = False
# spatial-group rank of the rank holding each (polar, azimuth) chunk
_SPATIAL_RANK_GRID: Tuple[Tuple[int, ...], ...] = ((0,),)

# whether the polar group has run a collective that every member joined, see _start_polar_group
_POLAR_GROUP_STARTED = False


class _DistributedConfig:
    """
    Module-level configuration of torch_harmonics.distributed, exported as ``config``.

    Attributes
    ----------
    debug : bool
        If ``True``, the distributed transposes and gathers check the split sizes they
        are given against the actual shard shapes on every rank, at the cost of an extra
        all-gather per call. Defaults to the environment variable
        ``TORCH_HARMONICS_DISTRIBUTED_DEBUG`` (``"1"`` enables it) until set
        programmatically.

    Examples
    --------
    ::

        from torch_harmonics.distributed import config
        config.debug = True
    """

    def __init__(self):
        self._debug = None

    @property
    def debug(self):
        if self._debug is None:
            return os.getenv("TORCH_HARMONICS_DISTRIBUTED_DEBUG", "0") == "1"
        return self._debug

    @debug.setter
    def debug(self, value):
        self._debug = bool(value)

    def __repr__(self):
        return f"_DistributedConfig(debug={self.debug})"


# set up debug configuration
config = _DistributedConfig()


def polar_group():
    """Return the polar (latitudinal) process group registered by :func:`init`, or ``None``."""
    return _POLAR_PARALLEL_GROUP


def azimuth_group():
    """Return the azimuth (longitudinal) process group registered by :func:`init`, or ``None``."""
    return _AZIMUTH_PARALLEL_GROUP


def spatial_group():
    """
    Return the spatial process group set up by :func:`init`, or ``None``.

    It spans the whole polar x azimuth block of ranks that together hold one field, for
    communication that crosses both axes at once, such as a single collective over every
    spatial rank or a ring through all of them. Where one of the two axes is not split it
    is the other axis' group itself, and ``None`` where neither is.

    Its rank order is the communicator's own, by global rank, which need not be the order
    of the chunks; :func:`spatial_rank_grid` maps between the two.
    """
    return _SPATIAL_PARALLEL_GROUP


def _group_size(group) -> int:
    """Size of ``group``, 1 for ``None``."""
    return 1 if group is None else dist.get_world_size(group=group)


def _collective_device(group) -> torch.device:
    """Where a tensor for a collective on ``group`` lives: this rank's GPU for NCCL, else the CPU."""
    if dist.get_backend(group) == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _all_gather_ints(values: List[int], group) -> List[List[int]]:
    """
    Every member's ``values``, all of the same length, in the order of the members' ranks in
    ``group``; ``None`` is the default group, as for the collectives themselves.
    """
    local = torch.tensor(values, dtype=torch.int64, device=_collective_device(group))
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size(group=group))]
    dist.all_gather(gathered, local, group=group)
    return [t.tolist() for t in gathered]


def _gather_block(polar_process_group, azimuth_process_group) -> List[List[int]]:
    """
    The global ranks of this rank's spatial block, ``[polar chunk][azimuth chunk]``.

    Built from the two groups alone: an all-gather over the azimuth group gives the row of
    the block this rank sits in, and one over the polar group stacks the rows. Each is a
    collective of its own group only.
    """
    row = [dist.get_rank()]
    if _group_size(azimuth_process_group) > 1:
        row = [r for (r,) in _all_gather_ints(row, azimuth_process_group)]
    if _group_size(polar_process_group) > 1:
        return _all_gather_ints(row, polar_process_group)
    return [row]


# what each rank reports about its block in init, see _setup_spatial_group
_BLOCK_DERIVED = 0  # no communicator of its own: one axis or none is split
_BLOCK_CREATE = 1  # both axes are split and no group was passed: init creates one
_BLOCK_GIVEN = 2  # a group was passed and holds exactly the block
_BLOCK_GIVEN_MISMATCH = 3  # a group was passed that does not hold the block


def _setup_spatial_group(polar_process_group, azimuth_process_group, spatial_process_group):
    """
    The spatial group, whether :func:`finalize` should destroy it, and the rank grid, see :func:`init`.

    Collective over the default group. ``dist.new_group`` is one -- with NCCL bound to a
    device it splits the new communicator off the default one, which every rank of that
    has to join, members or not -- so every rank has to create every block's group, in
    the same order. Each rank reports its block's lowest global rank, its shape and how it
    is to get its group, four integers, and from those every rank goes through the same
    list of blocks. Every decision, an error included, is taken from that one list, so all
    ranks take it alike and none is left waiting in a collective the others skipped.
    """
    if not dist.is_initialized():
        if spatial_process_group is not None:
            raise ValueError("a spatial process group was passed, but torch.distributed is not initialized")
        return None, False, ((0,),)

    block = _gather_block(polar_process_group, azimuth_process_group)
    num_polar, num_azimuth = len(block), len(block[0])
    members = sorted(r for row in block for r in row)

    if spatial_process_group is not None:
        given = sorted(dist.get_process_group_ranks(spatial_process_group))
        mode = _BLOCK_GIVEN if given == members else _BLOCK_GIVEN_MISMATCH
    elif num_polar > 1 and num_azimuth > 1:
        mode = _BLOCK_CREATE
    else:
        mode = _BLOCK_DERIVED

    reports = _all_gather_ints([members[0], num_polar, num_azimuth, mode], None)

    mismatched = [rank for rank, report in enumerate(reports) if report[3] == _BLOCK_GIVEN_MISMATCH]
    if mismatched:
        raise ValueError(f"the spatial process group passed to init on ranks {mismatched} does not hold exactly the ranks of their polar x azimuth block")
    blocks = {}
    for rank, (leader, *shape_and_mode) in enumerate(reports):
        blocks.setdefault(leader, []).append((rank, tuple(shape_and_mode)))
    for leader, block_reports in blocks.items():
        kinds = {kind for _, kind in block_reports}
        (num_polar_l, num_azimuth_l, _), *_ = kinds
        if len(kinds) > 1 or len(block_reports) != num_polar_l * num_azimuth_l:
            raise ValueError(
                f"the ranks of the spatial block led by rank {leader} disagree on its shape or its spatial group: "
                f"{sorted(block_reports)}; every member must pass groups of the same block and pass a spatial group or not alike"
            )

    group, owned = None, False
    for leader in sorted(blocks):
        (_, (_, _, block_mode)), *_ = blocks[leader]
        if block_mode == _BLOCK_CREATE:
            new = dist.new_group(ranks=[rank for rank, _ in blocks[leader]])
            if leader == members[0]:
                group, owned = new, True

    if mode == _BLOCK_GIVEN:
        group = spatial_process_group
        # not when it is one of the other two, which finalize destroys as such, nor the
        # default group, which finalize never destroys
        owned = not any(spatial_process_group is other for other in (polar_process_group, azimuth_process_group, dist.group.WORLD))
    elif mode == _BLOCK_DERIVED:
        if num_polar > 1:
            group = polar_process_group
        elif num_azimuth > 1:
            group = azimuth_process_group

    if group is None:
        return None, False, ((0,),)
    grid = tuple(tuple(dist.get_group_rank(group, r) for r in row) for row in block)
    return group, owned, grid


def init(polar_process_group, azimuth_process_group, spatial_process_group=None):
    """
    Initialize the torch-harmonics distributed backend.

    This must be called before any distributed SHT, convolution, or other
    distributed module is used.  It registers two orthogonal process groups that
    define a 2-D process grid over the sphere: one group for the **polar**
    (latitudinal) dimension and one for the **azimuthal** (longitudinal)
    dimension.

    The two groups are typically created from a single
    :func:`torch.distributed.new_subgroups_by_enumeration` (or equivalent) call
    so that every global rank belongs to exactly one polar group and one azimuth
    group.  See the :doc:`distributed guide </guide/distributed>` for a
    complete example of how to build the orthogonal communicator grid.

    It also sets up the **spatial** group, :func:`spatial_group`, spanning the whole polar
    x azimuth block. Where both axes are split and no ``spatial_process_group`` is passed,
    it is created here; where only one is, it is that axis' group. Creating it is a
    collective over the default group, so ``init`` has to be called on **every** rank of
    the default group, as ``dist.new_group`` has to, including ranks of other replicas
    of the same decomposition, and with NCCL after this rank's GPU is set.

    Parameters
    ----------
    polar_process_group : torch.distributed.ProcessGroup or None
        Process group whose members share the same azimuthal index and
        collectively own all latitude chunks. ``None`` if the polar axis is not split.
    azimuth_process_group : torch.distributed.ProcessGroup or None
        Process group whose members share the same polar index and
        collectively own all longitude chunks. ``None`` if the azimuth axis is not split.
    spatial_process_group : torch.distributed.ProcessGroup, optional
        A process group holding exactly the ranks of this rank's polar x azimuth block,
        such as one a framework already has, to use instead of creating one. The members
        of a block pass one or none alike.

    Examples
    --------
    Setting up a 2 x 4 process grid on 8 GPUs (2 polar ranks, 4 azimuth
    ranks)::

        import os
        import torch
        import torch.distributed as dist
        import torch_harmonics.distributed as thd

        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group(backend="nccl")
        world_rank = dist.get_rank()
        world_size = dist.get_world_size()   # 8

        num_polar, num_azimuth = 2, 4

        # every rank creates every group, in the same order, and keeps its own
        # ranks in the same row share a polar index -> azimuth group
        for p in range(num_polar):
            ranks = list(range(p * num_azimuth, (p + 1) * num_azimuth))
            group = dist.new_group(ranks=ranks)
            if world_rank in ranks:
                azimuth_group = group
        # ranks in the same column share an azimuth index -> polar group
        for a in range(num_azimuth):
            ranks = list(range(a, world_size, num_azimuth))
            group = dist.new_group(ranks=ranks)
            if world_rank in ranks:
                polar_group = group

        thd.init(polar_group, azimuth_group)
    """
    global _POLAR_PARALLEL_GROUP
    global _AZIMUTH_PARALLEL_GROUP
    global _IS_INITIALIZED
    global _POLAR_GROUP_STARTED
    global _SPATIAL_PARALLEL_GROUP
    global _SPATIAL_GROUP_OWNED
    global _SPATIAL_RANK_GRID
    spatial, owned, grid = _setup_spatial_group(polar_process_group, azimuth_process_group, spatial_process_group)
    _POLAR_PARALLEL_GROUP = polar_process_group
    _AZIMUTH_PARALLEL_GROUP = azimuth_process_group
    _SPATIAL_PARALLEL_GROUP = spatial
    _SPATIAL_GROUP_OWNED = owned
    _SPATIAL_RANK_GRID = grid
    _IS_INITIALIZED = True
    _POLAR_GROUP_STARTED = False


def _is_default_group(group) -> bool:
    """Whether ``group`` is the default process group, which torch-harmonics never destroys."""
    return dist.is_initialized() and group is dist.group.WORLD


def finalize():
    """
    Tear down the torch-harmonics distributed backend.

    Destroys the polar, azimuth and spatial process groups that were registered or
    created by :func:`init` and resets the internal state.  After calling this function,
    :func:`is_initialized` returns ``False`` and distributed modules can no
    longer be used until :func:`init` is called again.

    A group that is the default process group, ``dist.group.WORLD``, is left alone:
    destroying it would destroy every other group with it, and it belongs to whoever
    called ``dist.init_process_group``.
    """
    global _POLAR_PARALLEL_GROUP
    global _AZIMUTH_PARALLEL_GROUP
    global _IS_INITIALIZED
    global _POLAR_GROUP_STARTED
    global _SPATIAL_PARALLEL_GROUP
    global _SPATIAL_GROUP_OWNED
    global _SPATIAL_RANK_GRID
    destroy = []
    if is_initialized():
        # the spatial group first, and only if it is not one of the other two, which it may alias
        if _SPATIAL_GROUP_OWNED:
            destroy.append(_SPATIAL_PARALLEL_GROUP)
        if is_distributed_polar():
            destroy.append(_POLAR_PARALLEL_GROUP)
        if is_distributed_azimuth():
            destroy.append(_AZIMUTH_PARALLEL_GROUP)
    destroy = [group for group in destroy if not _is_default_group(group)]

    # the state is reset whatever happens below, so a failure to destroy a group does not
    # leave torch-harmonics pointing at groups that may already be gone
    _POLAR_PARALLEL_GROUP = None
    _AZIMUTH_PARALLEL_GROUP = None
    _SPATIAL_PARALLEL_GROUP = None
    _SPATIAL_GROUP_OWNED = False
    _SPATIAL_RANK_GRID = ((0,),)
    _POLAR_GROUP_STARTED = False
    _IS_INITIALIZED = False

    for group in destroy:
        dist.destroy_process_group(group)


def _start_polar_group(device: torch.device) -> None:
    """
    Run one collective on the polar group that every member joins, once per :func:`init`.

    With NCCL, the first ``batch_isend_irecv`` on a group has to involve every member of
    it; only later calls may involve a subset. A halo exchange whose plan leaves a rank
    nothing to move posts nothing on that rank, so it must not be the group's first call.
    Every member calls this at the start of every halo exchange, which the layers do in
    lockstep, and the first call is a one-element all-reduce they all join. Later calls
    return at once.

    Parameters
    ----------
    device : torch.device
        Where the exchanged tensors live, which for NCCL is this rank's GPU.
    """
    global _POLAR_GROUP_STARTED
    if _POLAR_GROUP_STARTED or not is_distributed_polar():
        return
    dist.all_reduce(torch.zeros(1, device=device), group=_POLAR_PARALLEL_GROUP)
    _POLAR_GROUP_STARTED = True


def is_initialized() -> bool:
    """Return ``True`` if :func:`init` has been called and :func:`finalize` has not."""
    return _IS_INITIALIZED


def is_distributed_polar() -> bool:
    """Return ``True`` if a polar process group has been registered."""
    return _POLAR_PARALLEL_GROUP is not None


def is_distributed_spatial() -> bool:
    """Return ``True`` if a spatial process group is set, i.e. the polar or the azimuth axis is split, see :func:`spatial_group`."""
    return _SPATIAL_PARALLEL_GROUP is not None


def is_distributed_azimuth() -> bool:
    """Return ``True`` if an azimuth process group has been registered."""
    return _AZIMUTH_PARALLEL_GROUP is not None


def polar_group_size() -> int:
    """Return the number of ranks in the polar group (1 if not distributed)."""
    if not is_distributed_polar():
        return 1
    else:
        return dist.get_world_size(group=_POLAR_PARALLEL_GROUP)


def azimuth_group_size() -> int:
    """Return the number of ranks in the azimuth group (1 if not distributed)."""
    if not is_distributed_azimuth():
        return 1
    else:
        return dist.get_world_size(group=_AZIMUTH_PARALLEL_GROUP)


def polar_group_rank() -> int:
    """Return this rank's index within the polar group (0 if not distributed)."""
    if not is_distributed_polar():
        return 0
    else:
        return dist.get_rank(group=_POLAR_PARALLEL_GROUP)


def azimuth_group_rank() -> int:
    """Return this rank's index within the azimuth group (0 if not distributed)."""
    if not is_distributed_azimuth():
        return 0
    else:
        return dist.get_rank(group=_AZIMUTH_PARALLEL_GROUP)


def spatial_group_size() -> int:
    """Return the number of ranks in the spatial group, the polar times the azimuth group size (1 if not distributed)."""
    if not is_distributed_spatial():
        return 1
    return dist.get_world_size(group=_SPATIAL_PARALLEL_GROUP)


def spatial_group_rank() -> int:
    """
    Return this rank's index within the spatial group (0 if not distributed).

    That is the communicator's rank, by global rank; :func:`spatial_rank_grid` says which
    chunk each rank holds.
    """
    if not is_distributed_spatial():
        return 0
    return dist.get_rank(group=_SPATIAL_PARALLEL_GROUP)


def spatial_rank_grid() -> Tuple[Tuple[int, ...], ...]:
    """
    Return the spatial-group rank of every chunk of this rank's block.

    A ``(polar group size, azimuth group size)`` nested tuple: entry ``[p][a]`` is the
    :func:`spatial_group_rank` of the rank holding polar chunk ``p`` and azimuth chunk
    ``a``, i.e. with :func:`polar_group_rank` ``p`` and :func:`azimuth_group_rank` ``a``.
    ``((0,),)`` if not distributed. The same on every rank of the block.
    """
    return _SPATIAL_RANK_GRID


def _point_shapes(shard) -> List[int]:
    """
    The flat point count every polar rank holds: whole rows of a regular band, whole rings of a HEALPix one.

    Meaningful without an azimuth split only, which a field that is flat across the
    polar group, as on HEALPix, has anyway.
    """
    if isinstance(shard.grid, RegularGridS2):
        shapes = [nlat * shard.grid.nlon for nlat in shard.lat_shapes]
    else:
        shapes = list(shard.pixel_shapes)
    return shapes


def _ring_shapes(shard) -> List[int]:
    """The rings every polar rank holds: the latitudes of a regular band, the rings of a HEALPix one."""
    if isinstance(shard.grid, RegularGridS2):
        shapes = list(shard.lat_shapes)
    else:
        shapes = list(shard.ring_shapes)
    return shapes


def _shard_grid_pair(layer) -> None:
    """
    Set the process grid of a layer mapping ``layer.grid_in`` to ``layer.grid_out``, and this rank's shards of both.

    The communicator ranks and sizes, then ``shard_in`` and ``shard_out``: each global grid
    decomposes itself over the process grid, and the shards carry this rank's extent along
    with the shapes every other rank holds. A HEALPix shard refuses an azimuth split, which
    is how a layer with a HEALPix side refuses one.
    """
    layer.comm_size_polar = polar_group_size()
    layer.comm_rank_polar = polar_group_rank()
    layer.comm_size_azimuth = azimuth_group_size()
    layer.comm_rank_azimuth = azimuth_group_rank()

    layer.shard_in = layer.grid_in.shard(
        polar=(layer.comm_rank_polar, layer.comm_size_polar),
        azimuth=(layer.comm_rank_azimuth, layer.comm_size_azimuth),
    )
    layer.shard_out = layer.grid_out.shard(
        polar=(layer.comm_rank_polar, layer.comm_size_polar),
        azimuth=(layer.comm_rank_azimuth, layer.comm_size_azimuth),
    )
