# coding=utf-8
#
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

"""
Pytest hooks shared across the test suite.

Surfaces the GRID_POLAR x GRID_AZIMUTH decomposition used by the distributed tests
when the suite is launched in distributed mode (GRID_POLAR or GRID_AZIMUTH > 1; the
earlier names GRID_H and GRID_W are read where the new ones are not set):
  * `pytest_report_header`: one line at the top of the pytest session output.
  * `pytest_report_teststatus`: appends `[polar=P,azimuth=A]` to the status of each
    distributed test, so the grid is visible alongside every test name in `-v` output
    (e.g. `test_distributed_sht_00 PASSED [polar=2,azimuth=4]`). Through the public report
    hook rather than the node id, which pytest 9 no longer prints from `item._nodeid`.

It also keeps rank 0 the single source of console output:
  * `pytest_configure`: on any non-zero rank (see testutils.world_rank), unregisters pytest's terminal
    reporter so only rank 0 prints the session header, progress, per-test results
    and summary. This is safe because distributed comparisons all-reduce their
    verdict (see testutils.reduce_success), so rank 0 fails whenever any rank does
    -- the silenced ranks can never hide a failure. Each rank still returns its own
    process exit code to the launcher.

The grid hooks no-op on a 1 x 1 grid, and the reporter is only silenced
on non-zero ranks, so plain non-distributed pytest invocations see zero change in
output. The per-test suffix additionally filters on filenames starting with
`test_distributed_`.

It runs the whole session in IEEE float32:
  * `pytest_configure`: switches TF32 off for matmuls and cuDNN before any test runs.
    NVIDIA's PyTorch containers enable it by default (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1),
    and the float32 references of many tests are matmuls or einsums, which TF32 rounds to
    about 1e-4. Per-class calls left it to whichever class happened to run first in a
    worker, so a test without one passed or failed depending on test order.

Finally, it isolates each test's torch.compile state:
  * `reset_dynamo`: an autouse fixture clearing dynamo's compilation cache before
    every test, so compiled artifacts never leak between test cases.
"""


import os

import pytest
import torch
from testutils import disable_tf32, process_grid, world_rank

from torch_harmonics.utils import torch_compile_supported


@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    # IEEE float32 for the whole session, on every rank and in every xdist worker, before
    # any test runs; see the module docstring
    disable_tf32()

    # Silence pytest's own console output on every rank except rank 0.
    #
    # trylast=True is required: conftest hooks run before the builtin terminal
    # plugin's pytest_configure (LIFO order), so without it the "terminalreporter"
    # plugin is not registered yet and get_plugin() returns None -- letting every
    # rank keep reporting (the duplicate-output bug). Running last ensures the
    # reporter exists by the time we unregister it.
    if world_rank() == 0:
        return
    reporter = config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        config.pluginmanager.unregister(reporter)


def pytest_report_header(config):
    polar, azimuth = process_grid()
    if polar == 1 and azimuth == 1:
        return None
    return f"distributed grid: GRID_POLAR x GRID_AZIMUTH = {polar} x {azimuth}"


@pytest.fixture(autouse=True)
def reset_dynamo():
    """Start every test with an empty torch.compile cache.

    Dynamo keys its compilation cache on the *code object*, so a helper defined
    inside a parameterized test body is one cache key shared by every run of that
    test. Each run then adds an entry -- a different shape, dtype or device is a
    legitimate recompile -- and once the entries exceed
    ``torch._dynamo.config.recompile_limit`` (8 by default) compilation fails.
    Under ``fullgraph=True`` that is a hard error, so a test can fail purely
    because of how many tests ran before it.

    Resetting per test makes each case independent of collection order and of how
    many parameterizations precede it. It is a no-op for tests that never invoke
    torch.compile, beyond clearing caches that should not outlive a test anyway, and
    is skipped where torch.compile is unavailable altogether (torch 2.9 on Python 3.14).

    autouse fixtures apply to unittest.TestCase methods as well as plain test
    functions, so this covers the whole suite.
    """

    if torch_compile_supported():
        torch._dynamo.reset()
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_report_teststatus(report, config):
    outcome = yield
    polar, azimuth = process_grid()
    if polar == 1 and azimuth == 1:
        return
    if not os.path.basename(report.fspath).startswith("test_distributed_"):
        return
    category, letter, word = outcome.get_result()
    # an empty word is a passing setup or teardown, which prints nothing
    if not word:
        return
    suffix = f" [polar={polar},azimuth={azimuth}]"
    if isinstance(word, tuple):
        word = (word[0] + suffix, word[1])
    else:
        word = word + suffix
    outcome.force_result((category, letter, word))
