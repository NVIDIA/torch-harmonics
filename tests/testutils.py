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
import math
import os
import unittest
from dataclasses import dataclass
from typing import ClassVar
from unittest import mock

import torch
import torch.distributed as dist

import torch_harmonics.distributed as thd
from torch_harmonics import GridS2, HealpixGrid, SphericalProductGrid, as_grid, as_radial_grid
from torch_harmonics.grid import _GRID_REGISTRY
from torch_harmonics.radial import split_radial
from torch_harmonics.utils import torch_compile_supported

# For tests that call torch.compile themselves: torch refuses it outright on some
# PyTorch/Python combinations (torch 2.9 on Python 3.14), which is not a failure of the code
# under test. Goes directly on the test function, below @parameterized.expand.
requires_torch_compile = unittest.skipUnless(torch_compile_supported(), "torch.compile is unavailable with this PyTorch and Python")


def torch_release():
    """(major, minor) of the installed PyTorch; a pre-release such as 2.12.0a0+nv counts as its release."""
    return tuple(int(part) for part in torch.__version__.split("+")[0].split(".")[:2])


def _is_sm90():
    """Return True when the default CUDA device is Hopper (SM 9.0)."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 9


def _is_sm100():
    """Return True when the default CUDA device is Blackwell (SM 10.0)."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 10


def regular_grid_types():
    """
    Registered grid families whose descriptors are :class:`RegularGridS2`.

    Most of the library addresses a field as a dense ``(nlat, nlon)`` array and is
    guarded by ``require_regular_grid``, so a test that sweeps "every grid" means every
    grid those routines accept -- and constructs them with ``nlat``/``nlon``, which a
    ragged family does not take.

    Derived from the registry by subclass rather than by listing names, so a grid family
    added later lands on the correct side of this without anyone remembering to come
    back. HEALPix is excluded here and exercised where it is actually supported, which
    today is attention; as other backends gain ragged support their tests should sweep
    the full registry instead of this.
    """
    from torch_harmonics.grid import _GRID_REGISTRY, RegularGridS2

    return tuple(name for name, cls in _GRID_REGISTRY.items() if issubclass(cls, RegularGridS2))


def set_seed(seed=333):
    """Set the torch + CUDA random seed.

    The ``seed`` argument can be overridden by the ``TORCH_HARMONICS_TEST_SEED_OVERRIDE``
    environment variable. Useful for distinguishing statistical (precision)
    failures from systematic (bug) failures: if a test fails with seed=333 but
    passes with seed=666 (and vice versa across rows), the failure is
    statistical — the per-row data distribution happens to land just over the
    AMP noise floor. A systematic bug fails consistently across seeds.

    Usage:
        TORCH_HARMONICS_TEST_SEED_OVERRIDE=666 pytest tests/test_convolution.py ...
    """
    env_seed = os.environ.get("TORCH_HARMONICS_TEST_SEED_OVERRIDE")
    if env_seed is not None:
        seed = int(env_seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    return


def float64_buffers(module):
    """Names of the module's float64 buffers."""
    return [name for name, b in module.named_buffers() if b.dtype == torch.float64]


def move_as_to_mps(module):
    """Move ``module`` to the CPU as if the CPU were a device without float64, such as MPS.

    A module that keeps float64 weights downcasts them to float32 on such a move; any other
    move leaves them alone.
    """
    with mock.patch("torch_harmonics.utils._NO_FLOAT64_DEVICE_TYPES", frozenset({"cpu"})):
        return module.to("cpu")


def disable_tf32():
    """
    Compute float32 matmuls and convolutions in IEEE float32 rather than TF32.

    conftest.py calls this once per session, before any test runs, so every test runs
    without TF32 whatever its order or the container's default. Individual tests do not
    need to call it. The suite is run with pytest; a test file run directly would not
    load conftest.py.
    """
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cudnn.rnn.fp32_precision = "ieee"
    return


@contextlib.contextmanager
def maybe_autocast(device_type, dtype):
    """Unified precision context for tests that parameterize over multiple dtypes.

    - fp16 / bf16 → torch.autocast(device_type, dtype).
    - fp32 / fp64 → no-op. The caller is expected to have already cast module + inputs
      to the target dtype; PyTorch's autocast only supports fp16/bf16 as target dtypes,
      and entering it with fp32/fp64 triggers a "target dtype is not supported" warning.
    """
    if dtype in (torch.float16, torch.bfloat16):
        with torch.autocast(device_type=device_type, dtype=dtype):
            yield
    else:
        yield


def world_rank() -> int:
    """Rank of this test process.

    Read from WORLD_RANK, which CI and tests/run_tests.sh set, or else from RANK, which
    torchrun sets; 0 when neither is set, as in a serial run. The distributed setup below
    and the output silencing in conftest.py both use this, so they always agree.
    """
    rank = os.getenv("WORLD_RANK")
    if rank is None:
        rank = os.getenv("RANK", 0)
    return int(rank)


def process_grid():
    """
    The polar x azimuth decomposition the distributed tests run on, from ``GRID_POLAR`` and ``GRID_AZIMUTH``.

    The earlier names ``GRID_H`` and ``GRID_W`` are read where the new ones are not set; both
    forms set to different values is refused. Each defaults to 1, as in a serial run.
    """
    sizes = []
    for name, legacy in (("GRID_POLAR", "GRID_H"), ("GRID_AZIMUTH", "GRID_W")):
        value, old = os.getenv(name), os.getenv(legacy)
        if value is not None and old is not None and int(value) != int(old):
            raise RuntimeError(f"{name}={value} and its earlier name {legacy}={old} disagree; set {name} only")
        sizes.append(int(value if value is not None else old if old is not None else 1))
    return tuple(sizes)


def setup_distributed_context(ctx):
    ctx.world_rank = world_rank()
    ctx.grid_size_polar, ctx.grid_size_azimuth = process_grid()
    port = int(os.getenv("MASTER_PORT", "29501"))
    master_address = os.getenv("MASTER_ADDR", "localhost")
    ctx.world_size = ctx.grid_size_polar * ctx.grid_size_azimuth

    # A launcher that sets WORLD_SIZE (torchrun, run_tests.sh) must start exactly one
    # process per grid cell; otherwise the process group can never form.
    launched = os.getenv("WORLD_SIZE")
    if launched is not None and int(launched) != ctx.world_size:
        raise RuntimeError(f"WORLD_SIZE={launched} processes were launched, but GRID_POLAR * GRID_AZIMUTH = {ctx.world_size}")

    if torch.cuda.is_available():
        if ctx.world_rank == 0:
            print("Running test on GPU")
        local_rank = ctx.world_rank % torch.cuda.device_count()
        ctx.device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(local_rank)
        proc_backend = "nccl"
    else:
        if ctx.world_rank == 0:
            print("Running test on CPU")
        ctx.device = torch.device("cpu")
        proc_backend = "gloo"

    init_kwargs = dict(
        backend=proc_backend,
        init_method=f"tcp://{master_address}:{port}",
        rank=ctx.world_rank,
        world_size=ctx.world_size,
    )
    if torch.cuda.is_available():
        init_kwargs["device_id"] = ctx.device
    dist.init_process_group(**init_kwargs)

    ctx.azimuth_rank = ctx.world_rank % ctx.grid_size_azimuth
    ctx.polar_rank = ctx.world_rank // ctx.grid_size_azimuth

    ctx.azimuth_group = None
    ctx.polar_group = None

    azimuth_groups = []
    for start in range(0, ctx.world_size, ctx.grid_size_azimuth):
        azimuth_groups.append(list(range(start, start + ctx.grid_size_azimuth)))

    if ctx.world_rank == 0:
        print("azimuth groups:", azimuth_groups)
    for grp in azimuth_groups:
        if len(grp) == 1:
            continue
        tmp_group = dist.new_group(ranks=grp)
        if ctx.world_rank in grp:
            ctx.azimuth_group = tmp_group

    polar_groups = [sorted(list(i)) for i in zip(*azimuth_groups)]

    if ctx.world_rank == 0:
        print("polar groups:", polar_groups)
    for grp in polar_groups:
        if len(grp) == 1:
            continue
        tmp_group = dist.new_group(ranks=grp)
        if ctx.world_rank in grp:
            ctx.polar_group = tmp_group

    if ctx.world_rank == 0:
        print(f"Running distributed tests on a polar x azimuth grid of {ctx.grid_size_polar} x {ctx.grid_size_azimuth}")

    thd.init(ctx.polar_group, ctx.azimuth_group)

    # gloo on a CPU-only host gives every rank a plain "cpu" device, whose index is
    # None -- set_device would reject it and take the whole module down at setup.
    if ctx.device.type == "cuda":
        torch.cuda.set_device(ctx.device.index)

    return


def teardown_distributed_context(ctx):
    device_ids = [ctx.device.index] if ctx.device.type == "cuda" else None
    dist.barrier(device_ids=device_ids)
    thd.finalize()
    dist.destroy_process_group()

    return


def setup_class_from_context(cls, ctx_dict):

    ctx = ctx_dict.get("ctx", None)

    if ctx is None:
        raise ValueError("Context not found")

    cls.device = ctx.device
    cls.world_rank = ctx.world_rank
    cls.grid_size_polar = ctx.grid_size_polar
    cls.grid_size_azimuth = ctx.grid_size_azimuth
    cls.polar_group = ctx.polar_group
    cls.azimuth_group = ctx.azimuth_group
    cls.polar_rank = ctx.polar_rank
    cls.azimuth_rank = ctx.azimuth_rank


def setup_module(ctx_dict={}):
    # set up once per module
    class _Dummy:
        pass

    ctx = _Dummy()
    setup_distributed_context(ctx)
    ctx_dict["ctx"] = ctx


def teardown_module(ctx_dict):
    ctx = ctx_dict.get("ctx")
    if ctx:
        teardown_distributed_context(ctx)
    ctx_dict.clear()


def split_tensor_dim(tensor, dim=-2, dimsize=1, dimrank=0):
    """Split tensor along dim according to process grid ranks in that dim."""
    with torch.no_grad():
        if dimsize > 1:
            tensor_list_local = thd.split_tensor_along_dim(tensor, dim=dim, num_chunks=dimsize)
            tensor_local = tensor_list_local[dimrank]
        else:
            tensor_local = tensor
    return tensor_local


def split_tensor_spatial(tensor, lat_dim=-2, lon_dim=-1, polar_size=1, azimuth_size=1, polar_rank=0, azimuth_rank=0):
    """Split ``tensor`` along its latitude and longitude dimensions into this rank's piece of the polar x azimuth grid."""
    with torch.no_grad():
        tensor_local = split_tensor_dim(tensor, dim=lon_dim, dimsize=azimuth_size, dimrank=azimuth_rank)
        tensor_local = split_tensor_dim(tensor_local, dim=lat_dim, dimsize=polar_size, dimrank=polar_rank)

    return tensor_local


def all_gather_tensors(tensor, group, dim=0, shapes=None):
    """
    All-gather ``tensor`` from every rank of ``group``; returns the pieces in rank order.

    ``shapes`` gives each rank's extent along ``dim`` (default: all equal to ``tensor``'s).
    gloo requires every rank's piece to have the same shape, so under gloo uneven pieces are
    zero-padded to the largest along ``dim``, gathered, and trimmed back; other backends
    gather them as they are.

    Deliberately plain ``torch.distributed``: the tests use this to build the reference for
    the distributed primitives, so it must not go through ``torch_harmonics.distributed``.
    """
    tensor = tensor.detach().contiguous()
    comm_size = dist.get_world_size(group=group)
    if shapes is None:
        shapes = [tensor.shape[dim]] * comm_size

    def shaped(size):
        shape = list(tensor.shape)
        shape[dim] = size
        return shape

    if len(set(shapes)) > 1 and dist.get_backend(group) == dist.Backend.GLOO:
        max_size = max(shapes)
        padded = tensor
        if tensor.shape[dim] < max_size:
            padded = torch.cat([tensor, tensor.new_zeros(shaped(max_size - tensor.shape[dim]))], dim=dim)
        gathered = [tensor.new_empty(shaped(max_size)) for _ in range(comm_size)]
        dist.all_gather(gathered, padded.contiguous(), group=group)
        return [g.narrow(dim, 0, size) for g, size in zip(gathered, shapes)]

    gathered = [tensor.new_empty(shaped(size)) for size in shapes]
    dist.all_gather(gathered, tensor, group=group)
    return gathered


def gather_tensor_spatial(
    tensor, lat_dim=-2, lon_dim=-1, polar_shapes=[], azimuth_shapes=[], polar_size=1, azimuth_size=1, polar_rank=0, azimuth_rank=0, polar_group=None, azimuth_group=None
):
    """Gather the pieces of ``tensor`` along its latitude and longitude dimensions from the polar x azimuth grid, the inverse of :func:`split_tensor_spatial`."""
    with torch.no_grad():
        tensor = tensor.contiguous()
        if azimuth_size > 1:
            tensor = torch.cat(all_gather_tensors(tensor, azimuth_group, dim=lon_dim, shapes=azimuth_shapes), dim=lon_dim)

        if polar_size > 1:
            tensor = torch.cat(all_gather_tensors(tensor, polar_group, dim=lat_dim, shapes=polar_shapes), dim=lat_dim)

    return tensor


# the radial factor of a product-grid row, see make_grid
TEST_RADIAL = as_radial_grid("legendre-gauss", nr=2, r_inner=1.0, r_outer=2.0)


def make_grid(name, shape):
    """
    A grid descriptor from a test row's grid name and shape: ``(nside,)`` for HEALPix, ``(nlat, nlon)`` otherwise.

    A ``"+radial"`` suffix on the name makes it the product with ``TEST_RADIAL``.
    """
    angular, _, radial = name.partition("+")
    grid = HealpixGrid(nside=shape[0]) if angular == "healpix" else as_grid(angular, nlat=shape[0], nlon=shape[1])
    if radial:
        grid = SphericalProductGrid(grid, TEST_RADIAL)
    return grid


class ShardedFieldMixin:
    """
    Split a global field into this rank's piece and gather it back, as a grid shard describes them.

    For the distributed tests whose layers take HEALPix as well as regular grids: a HEALPix
    shard is a band of pixels of the flat axis, a regular one a block of latitudes and
    longitudes. A product grid's field has its radial axis in front of the angular ones, and
    the shard is of the angular grid. Expects the attributes setup_class_from_context sets.
    """

    def skip_unless_decomposable(self, *grids):
        """HEALPix decomposes along latitude only; a layer on it refuses an azimuth group, which the refusal tests cover."""
        if self.grid_size_azimuth > 1 and any(isinstance(split_radial(g)[0], HealpixGrid) for g in grids):
            self.skipTest("HEALPix decomposes along latitude only")

    def split_field(self, tensor, shard):
        """This rank's piece of a global field, as ``shard`` describes it."""
        if isinstance(shard.grid, HealpixGrid):
            tensor_local = torch.split(tensor, list(shard.pixel_shapes), dim=-1)[self.polar_rank].contiguous()
        else:
            tensor_local = split_tensor_spatial(
                tensor, lat_dim=-2, lon_dim=-1, polar_size=self.grid_size_polar, azimuth_size=self.grid_size_azimuth, polar_rank=self.polar_rank, azimuth_rank=self.azimuth_rank
            )
        return tensor_local

    def gather_field(self, tensor, shard):
        """The global field from every rank's piece, as ``shard`` describes them."""
        if isinstance(shard.grid, HealpixGrid):
            lat_dim, polar_shapes, azimuth_shapes, azimuth_size = -1, list(shard.pixel_shapes), [], 1
        else:
            lat_dim, polar_shapes, azimuth_shapes, azimuth_size = -2, list(shard.lat_shapes), list(shard.lon_shapes), self.grid_size_azimuth
        return gather_tensor_spatial(
            tensor,
            lat_dim=lat_dim,
            lon_dim=-1,
            polar_shapes=polar_shapes,
            azimuth_shapes=azimuth_shapes,
            polar_size=self.grid_size_polar,
            azimuth_size=azimuth_size,
            polar_rank=self.polar_rank,
            azimuth_rank=self.azimuth_rank,
            polar_group=self.polar_group,
            azimuth_group=self.azimuth_group,
        )


def reduce_success(success, device, group=None):
    """All-reduce a per-rank boolean check result with logical AND.

    Returns the *global* verdict on every rank so that all ranks assert
    consistently: a failure on any single rank fails the test on all ranks.
    This avoids one rank raising (and bailing out of the test) while the
    others are still waiting on a subsequent collective -- which would
    otherwise hang the job at the next all-gather / teardown barrier.

    Only the reporting (e.g. ``compare_tensors(verbose=...)``) should be
    rank-0-gated; the assert itself must run on every rank using the value
    returned here.
    """
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return bool(success)
    flag = torch.tensor([1 if success else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def tests_verbosity():
    """
    The level set by TORCH_HARMONICS_TESTS_VERBOSE, which overrides the tests' own ``verbose``:

    - 0 (default): each test decides.
    - 1: every compare_tensors check prints its diagnostics when it fails.
    - 2: every floating-point check also prints its margin when it passes, in ULPs of
      max|ref|, so the tolerances can be calibrated from a run on a given machine.

    Read on each call, so it can be set per test. Under torch.distributed only rank 0 prints,
    as the tests' own diagnostics do; the verdict is all-reduced separately (reduce_success).
    """
    level = int(os.getenv("TORCH_HARMONICS_TESTS_VERBOSE", "0"))
    if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
        return 0
    return level


def _eps(tensor, eps_dtype=None):
    if eps_dtype is None:
        eps_dtype = tensor.real.dtype if tensor.is_complex() else tensor.dtype
    return torch.finfo(eps_dtype).eps


def range_atol(ref, atol, ulps, eps_dtype=None):
    """
    ``atol``, raised to ``ulps`` ULPs of the largest entry of ``ref``.

    The rounding error of a reduction (a parameter gradient summed over batch and grid, a
    distributed sum reassociated across ranks) scales with the size of the terms it sums, not
    with the value it lands on: an entry that cancels to ~0 carries the same absolute error as
    its largest neighbours. A fixed atol cannot express that without being either too tight for
    large-valued tensors or meaninglessly loose for O(1) ones, and an rtol does not help at all
    near the cancelled entries. ``max|ref|`` is the cheap proxy for the size of those terms.

    ``eps_dtype`` is the precision the reduction ran in, which under autocast is not the dtype
    of the tensor being compared (fp32 parameter gradients accumulated from bf16 products).
    """
    if ref.numel() == 0:
        return atol
    return max(atol, ulps * _eps(ref, eps_dtype) * ref.abs().max().item())


def amp_ulps(dtype):
    """
    ULP budget (for ``compare_tensors(atol=0, rtol=0, ulps=..., eps_dtype=dtype)``) of a result
    computed under autocast in ``dtype``, 0 for any other dtype.

    Autocast rounds the operands, and usually the result, to fp16/bf16 and accumulates in
    fp32, so two implementations of the same contraction (serial and distributed, or two
    kernels) differ by about one rounding in the autocast dtype, at most ~1 ULP of the
    largest entry, independent of the size of the reduction. Measured on GB200 and CPU across
    distributed DISCO and attention, outputs and input and parameter gradients: up to 0.83.
    """
    return 2.0 if dtype in (torch.float16, torch.bfloat16) else 0.0


def param_grad_ulps(n_reduce, dtype):
    """
    ULP budget (for ``compare_tensors(ulps=..., eps_dtype=dtype)``) of a parameter gradient
    that sums ``n_reduce`` terms, e.g. batch x grid points.

    - fp32/fp64: the error is accumulation order, and the rounding of an N-term sum grows like
      sqrt(N) eps. Measured across the distributed DISCO grids: up to ~0.3 sqrt(N). Floored at
      64 ULPs for the small reductions, where comparisons against a different algorithm (a
      dense oracle, a torch reference) are dominated by the per-term rounding instead.
    - fp16/bf16 under autocast: the error is the rounding of the low-precision operands, which
      are accumulated in fp32, so it does not grow with N. Measured: up to ~0.6 ULPs of the
      autocast dtype.
    """
    if dtype in (torch.float16, torch.bfloat16):
        return amp_ulps(dtype)
    return max(64.0, math.sqrt(n_reduce))


def compare_tensors(msg, tensor1, tensor2, atol=1e-8, rtol=1e-5, verbose=False, ulps=0, eps_dtype=None, report=False):
    """
    ``torch.allclose(tensor1, tensor2, atol, rtol)`` with diagnostics. ``tensor2`` is the reference.

    ``ulps > 0`` floors atol at ``ulps`` ULPs (of ``eps_dtype``, default the reference's) of
    ``max|tensor2|``, see range_atol. ``report`` prints the error in those units even when the
    check passes, to calibrate a budget against. TORCH_HARMONICS_TESTS_VERBOSE=1 forces
    ``verbose`` and =2 also ``report``, see tests_verbosity.
    """

    level = tests_verbosity()
    verbose = verbose or level >= 1
    report = report or level >= 2

    # some None checks
    if tensor1 is None and tensor2 is None:
        allclose = True
    elif tensor1 is None and tensor2 is not None:
        allclose = False
        if verbose:
            print("tensor1 is None and tensor2 is not None")
    elif tensor1 is not None and tensor2 is None:
        allclose = False
        if verbose:
            print("tensor1 is not None and tensor2 is None")
    elif not (tensor1.is_floating_point() or tensor1.is_complex()) and not (tensor2.is_floating_point() or tensor2.is_complex()):
        # integers of any width (or bools): exact, and no mean/relative error, which
        # integer tensors do not support
        allclose = torch.all(tensor1 == tensor2)
        if not allclose and verbose:
            # the first mismatch rather than the largest: bools cannot be subtracted, and
            # unsigned differences wrap around
            mismatch = (tensor1 != tensor2).flatten()
            first = int(mismatch.nonzero()[0])
            print(f"{int(mismatch.sum())} mismatching elements on {msg}, first at flat index {first}: {tensor1.flatten()[first]} and {tensor2.flatten()[first]}")
    else:
        # ulps > 0 floors atol at a multiple of the reference's range, see range_atol
        if ulps > 0:
            atol = range_atol(tensor2, atol, ulps, eps_dtype=eps_dtype)
        diff = torch.abs(tensor1 - tensor2)
        abs_diff = torch.mean(diff, dim=0)
        rel_diff = torch.mean(diff / torch.clamp(torch.abs(tensor2), min=1e-6), dim=0)
        allclose = torch.allclose(tensor1, tensor2, atol=atol, rtol=rtol)
        if not allclose and verbose:
            print(f"Absolute difference on {msg}: min = {abs_diff.min()}, mean = {abs_diff.mean()}, max = {abs_diff.max()}")
            print(f"Relative difference on {msg}: min = {rel_diff.min()}, mean = {rel_diff.mean()}, max = {rel_diff.max()}")
            print(f"Element values with max difference on {msg}: {tensor1.flatten()[diff.argmax()]} and {tensor2.flatten()[diff.argmax()]}")
            # find violating entry
            worst_diff = torch.argmax(diff - (atol + rtol * torch.abs(tensor2)))
            diff_bad = diff.flatten()[worst_diff].item()
            tensor2_abs_bad = torch.abs(tensor2).flatten()[worst_diff].item()
            print(f"Worst allclose condition violation: {diff_bad} <= {atol} + {rtol} * {tensor2_abs_bad} = {atol + rtol * tensor2_abs_bad}")
        if (not allclose and verbose) or report:
            # in the units range_atol calibrates in, so a ulps budget can be set from the output
            scale = torch.abs(tensor2).max().item() if tensor2.numel() > 0 else 0.0
            max_diff = diff.max().item() if diff.numel() > 0 else 0.0
            ulps_seen = max_diff / max(_eps(tensor2, eps_dtype) * scale, 1e-30)
            print(f"Margin on {msg}: max|diff| = {max_diff:.3e}, max|ref| = {scale:.3e}, {ulps_seen:.1f} ULPs of max|ref| (atol {atol:.1e}, rtol {rtol:.1e}, ulps {ulps:g})")

    return allclose


def build_psi_segments(col_idx: torch.Tensor, roff_idx: torch.Tensor, nlon: int):
    """
    Re-express a column list as contiguous longitude arcs, by brute force.

    A test oracle. The library computes the arcs natively in
    :func:`torch_harmonics.neighborhood.precompute_neighborhood_arcs_s2`; this recovers
    them from a column list instead, sharing none of that code, so the two can be held
    against each other.

    psi's sparsity is a union of arcs: for a given output row and input latitude, the
    neighbor longitudes are contiguous on the circle (possibly wrapping). This is
    geometric -- a geodesic ball meets a latitude circle in one arc -- and is pinned by
    TestPsiArcStructure.

    That lets a kernel iterate (hi, lo, len) segments and derive each neighbor's column
    by counting, instead of loading it from col_idx and recovering hi with a 64-bit
    integer division. The GPU has no integer divide instruction, so that division costs
    ~70-100 emulated instructions per neighbor against roughly four instructions of
    useful math, which leaves the forward kernel instruction-bound on address
    arithmetic rather than on math.

    Returns
    -------
    seg : int32 tensor of shape (nsegs, 3), columns (hi, lo, len)
    seg_off : int32 tensor of shape (nrows + 1,), row -> segment range

    Notes
    -----
    Relies on col_idx being sorted ascending within each row, which is how both
    _precompute_convolution_tensor_s2 and NeighborhoodArcsS2.to_csr emit it. A wrapping arc therefore appears as
    two runs at the ends of the sorted list, which is handled explicitly.
    """

    col = col_idx.cpu().to(torch.int64)
    roff = roff_idx.cpu().to(torch.int64)
    nrows = roff.numel() - 1

    seg_rows = []
    segs = []
    for row in range(nrows):
        beg, end = int(roff[row]), int(roff[row + 1])
        n_before = len(segs)
        if end > beg:
            cols = col[beg:end]
            hi = torch.div(cols, nlon, rounding_mode="floor")
            wi = cols - hi * nlon
            for h in torch.unique(hi):
                w = torch.unique(wi[hi == h]).sort().values
                count = int(w.numel())
                lo, hi_w = int(w[0]), int(w[-1])
                if hi_w - lo + 1 == count:
                    # plain arc
                    start, length = lo, count
                else:
                    # wraps the seam: sorted as [0..a] u [b..nlon-1]; the arc starts at
                    # b, which is one past the single interior gap
                    gaps = torch.diff(w)
                    split = int(torch.argmax(gaps))
                    start = int(w[split + 1])
                    length = count
                segs.append((int(h), start, length))
        seg_rows.append(len(segs) - n_before)

    seg = torch.tensor(segs, dtype=torch.int32).reshape(-1, 3)
    seg_off = torch.zeros(nrows + 1, dtype=torch.int32)
    seg_off[1:] = torch.tensor(seg_rows, dtype=torch.int32).cumsum(0)
    return seg, seg_off


def expand_psi_segments(seg: torch.Tensor, seg_off: torch.Tensor, nlon: int):
    """Expand segments back to a per-row column list. Inverse of build_psi_segments,
    used to verify the two representations describe the same sparsity."""

    out = []
    for row in range(seg_off.numel() - 1):
        cols = []
        for s in range(int(seg_off[row]), int(seg_off[row + 1])):
            hi, lo, length = (int(x) for x in seg[s])
            for j in range(length):
                cols.append(hi * nlon + (lo + j) % nlon)
        out.append(sorted(cols))
    return out


@dataclass(frozen=True, eq=False)
class _ProductGridAsRagged(GridS2):
    """
    An equiangular grid presented through the ragged interface.

    Every ring carries the same number of longitudes, so this *is* a product grid --
    it simply declines to say so, which routes it down the ragged path. That makes the
    two implementations comparable on identical geometry: any difference between them
    is the implementation, since the points, the weights and the neighbourhood are the
    same tensors either way.

    It is a test fixture rather than a library grid because nothing in the library
    would want it: a real product grid should be a RegularGridS2 and take the faster
    path. Its whole purpose is to be the control in that comparison. Shared by the
    attention and DISCO tests, whose ragged paths it controls alike.
    """

    nlat: int
    nlon: int
    grid_type: ClassVar[str] = "test-product-as-ragged"

    @property
    def is_regular(self):
        # Deliberately false. GridS2 computes this from the geometry -- every ring the
        # same length means regular -- so a uniform grid cannot be ragged by accident,
        # and saying so here is the only way to route identical geometry down the other
        # path. That is the whole point of the fixture: the lie is the experiment.
        return False

    @property
    def nrings(self):
        return self.nlat

    @property
    def nlon_per_lat(self):
        return torch.full((self.nlat,), self.nlon, dtype=torch.int64)

    @property
    def colats(self):
        return as_grid("equiangular", nlat=self.nlat, nlon=self.nlon).colats

    @property
    def colat_weights(self):
        return as_grid("equiangular", nlat=self.nlat, nlon=self.nlon).colat_weights

    def lons(self, ilat=None):
        return torch.arange(self.nlon, dtype=torch.float64) * (2.0 * math.pi / self.nlon)


# Defining a GridS2 subclass with a grid_type registers it, and the registry is global:
# left in place this fixture would be swept up by every test elsewhere that parameterizes
# over grid_types() and constructs with nlat/nlon. It is only ever built directly, by name
# it has no business being discoverable, so it is withdrawn immediately -- the class object
# keeps working, only as_grid("test-product-as-ragged") stops resolving.
_GRID_REGISTRY.pop(_ProductGridAsRagged.grid_type, None)


# Shape contracts of the layers, see torch_harmonics._field_contract. A contract is a
# tuple of exact extents (int) and free ones (None), optionally led by `...`. Both the
# serial and the distributed contract tests derive the shapes they feed from it.


def accepted_leadings(spec, free=1):
    """
    Leading shapes the contract admits: the minimum first, then expansions of it.

    The minimum fills every free extent with ``free`` and adds no optional axes. A ``...``
    contract then grows by one, two and three leading axes, one of them of size 1; an
    exact-rank contract instead grows its free extents.
    """
    variadic = spec[0] is Ellipsis
    fixed = spec[1:] if variadic else spec
    minimum = tuple(free if d is None else d for d in fixed)
    if variadic:
        return [minimum, (3, *minimum), (2, 3, *minimum), (2, 1, 3, *minimum)]
    grown = tuple(max(free, 3) if d is None else d for d in fixed)
    return [minimum] if grown == minimum else [minimum, grown]


def rejected_shapes(spec, leading, trailing):
    """Shapes around an accepted one that break the contract, each with how it breaks it."""
    variadic = spec[0] is Ellipsis
    fixed = spec[1:] if variadic else spec
    offset = len(leading) - len(fixed)
    bad = []
    for i, extent in enumerate(trailing):
        wrong = list(trailing)
        wrong[i] = extent + 1
        bad.append((f"trailing axis {i} too long", (*leading, *wrong)))
        # the broadcast trap: a size-1 axis that a weight buffer would silently expand
        if extent != 1:
            wrong[i] = 1
            bad.append((f"trailing axis {i} of size 1", (*leading, *wrong)))
    for i, extent in enumerate(fixed):
        if extent is not None:
            wrong = list(leading)
            wrong[offset + i] = extent + 1
            bad.append((f"leading axis {offset + i} wrong", (*wrong, *trailing)))
    # fewer axes than any reading of the contract admits
    bad.append(("too few axes", tuple(trailing[1:])))
    if not variadic:
        bad.append(("extra axis", (1, *leading, *trailing)))
    return bad


def shape_name(shape):
    """A shape as a test-name suffix, e.g. ``2x3``."""
    return "x".join(str(d) for d in shape) or "none"
