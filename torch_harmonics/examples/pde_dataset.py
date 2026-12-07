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

from math import ceil

import torch

from torch_harmonics.grid import _rejects_legacy_signature, require_regular_grid

from .shallow_water_equations import ShallowWaterSolver


class ShallowWaterDataset(torch.utils.data.Dataset):
    """
    Dataset of shallow water input-target pairs, generated on the fly with :class:`ShallowWaterSolver`.

    Each item generates an initial condition, a new random draw or the deterministic Galewsky
    jet, and integrates it over ``dt`` with ``nsteps`` solver steps of ``dt / nsteps``. The solver uses ``lmax = mmax = ceil(nlat / 3)`` and
    otherwise its default (Earth) parameters. Samples are float32.

    Parameters
    ----------
    dt : float
        Time in seconds between input and target.
    nsteps : int
        Number of solver steps between input and target.
    grid : RegularGridS2
        Grid the samples are generated on, e.g. ``as_grid("equiangular", nlat=384, nlon=768)``.
    initial_condition : str, optional
        Initial condition, ``"random"`` (:meth:`ShallowWaterSolver.random_initial_condition`
        with ``mach=0.2``) or ``"galewsky"`` (:meth:`ShallowWaterSolver.galewsky_initial_condition`),
        by default "random".
    num_examples : int, optional
        Length of the dataset for random initial conditions, by default 32. A Galewsky
        dataset has length 1.
    device : torch.device, optional
        Device the solver runs on and the samples are generated on, by default torch.device("cpu").
    normalize : bool, optional
        Whether to normalize input and target per channel by the mean and variance over the
        grid of one input drawn at construction, by default True.
    stream : torch.cuda.Stream, optional
        Stored as the attribute ``stream`` but not used, by default None.
    compile : bool, optional
        Whether to compile the solver time step with ``torch.compile``, by default False.

    Notes
    -----
    Indexing returns a pair ``(inp, tar)`` of float32 tensors of shape ``(3, nlat, nlon)``:
    the geopotential, vorticity and divergence on the grid at the initial time and after
    ``dt``. The index is ignored; every access generates the sample anew.
    """

    @_rejects_legacy_signature(
        'dt, nsteps, dims=(384, 768), grid="equiangular", pde="shallow water equations", initial_condition="random", '
        'num_examples=32, device=torch.device("cpu"), normalize=True, stream=None',
        grid="dims",
    )
    def __init__(
        self,
        dt,
        nsteps,
        grid,
        initial_condition="random",
        num_examples=32,
        device=torch.device("cpu"),
        normalize=True,
        stream=None,
        compile=False,
    ):
        self.num_examples = num_examples
        self.device = device
        self.stream = stream

        self.grid = require_regular_grid(grid)
        self.nlat, self.nlon = self.grid.shape

        # number of solver steps used to compute the target
        self.nsteps = nsteps
        self.normalize = normalize

        lmax = ceil(self.nlat / 3)
        mmax = lmax
        dt_solver = dt / float(self.nsteps)
        # the solver keeps its buffers in float64 and steps in the precision of the state;
        # the samples are float32, so their initial conditions are generated in float32
        self.solver = ShallowWaterSolver(self.grid, dt_solver, lmax=lmax, mmax=mmax).to(self.device)
        if compile:
            self.solver.compile()

        self.set_initial_condition(ictype=initial_condition)

        if self.normalize:
            inp0, _ = self._get_sample()
            self.inp_mean = torch.mean(inp0, dim=(-1, -2)).reshape(-1, 1, 1)
            self.inp_var = torch.var(inp0, dim=(-1, -2)).reshape(-1, 1, 1)

    def __len__(self):
        length = self.num_examples if self.ictype == "random" else 1
        return length

    def set_initial_condition(self, ictype="random"):
        """
        Set the initial condition the samples are drawn from.

        Does not update the normalization statistics computed at construction.

        Parameters
        ----------
        ictype : str, optional
            ``"random"`` or ``"galewsky"``, by default "random". The value is not validated here.
        """
        self.ictype = ictype

    def set_num_examples(self, num_examples=32):
        """
        Set the length of the dataset for random initial conditions.

        Parameters
        ----------
        num_examples : int, optional
            Number of examples, by default 32.
        """
        self.num_examples = num_examples

    def _get_sample(self):
        if self.ictype == "random":
            inp = self.solver.random_initial_condition(mach=0.2, dtype=torch.float32)
        elif self.ictype == "galewsky":
            inp = self.solver.galewsky_initial_condition(dtype=torch.float32)

        # solve pde for n steps to return the target
        tar = self.solver.timestep(inp, self.nsteps)
        inp = self.solver.spec2grid(inp)
        tar = self.solver.spec2grid(tar)

        return inp, tar

    def __getitem__(self, index):

        # if self.stream is None:
        #     self.stream = torch.cuda.Stream()

        # with torch.cuda.stream(self.stream):
        #     with torch.inference_mode():
        #         with torch.no_grad():
        #             inp, tar = self._get_sample()

        #             if self.normalize:
        #                 inp = (inp - self.inp_mean) / torch.sqrt(self.inp_var)
        #                 tar = (tar - self.inp_mean) / torch.sqrt(self.inp_var)

        # self.stream.synchronize()

        with torch.inference_mode():
            with torch.no_grad():
                inp, tar = self._get_sample()

                if self.normalize:
                    inp = (inp - self.inp_mean) / torch.sqrt(self.inp_var)
                    tar = (tar - self.inp_mean) / torch.sqrt(self.inp_var)

        return inp.clone(), tar.clone()
