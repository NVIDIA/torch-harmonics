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
Saving benchmark results with ``benchmarks/run.py --save-csv``: an existing file is updated
row by row (the checked-in reference holds several architectures), unless overwritten, and a
file whose columns or rows cannot be updated fails loudly.
"""

import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks"))

import run  # noqa: E402
from bench import BenchmarkResult  # noqa: E402


def _result(name, arch, fwd_ms):
    return BenchmarkResult(name=name, device="cuda:0", arch=arch, dtype="torch.float32", fwd_ms=fwd_ms, bwd_ms=None, ref_error=None)


def _rows(path):
    with open(path, newline="") as f:
        return [(row["name"], row["architecture"], float(row["fwd_ms"])) for row in csv.DictReader(f)]


class TestSaveCsv(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = os.path.join(directory.name, "results.csv")
        run.save_csv([_result("sht", "H100", 1.0), _result("disco", "H100", 2.0), _result("sht", "GB200", 3.0)], self.path)

    def test_update_replaces_this_runs_rows_and_keeps_the_rest(self):
        """A GB200 rerun of sht updates its row in place, adds the new benchmark, and keeps the H100 rows."""
        run.save_csv([_result("sht", "GB200", 4.0), _result("attention", "GB200", 5.0)], self.path)
        self.assertEqual(_rows(self.path), [("sht", "H100", 1.0), ("disco", "H100", 2.0), ("sht", "GB200", 4.0), ("attention", "GB200", 5.0)])

    def test_overwrite_keeps_only_this_run(self):
        run.save_csv([_result("sht", "GB200", 4.0)], self.path, overwrite=True)
        self.assertEqual(_rows(self.path), [("sht", "GB200", 4.0)])

    def test_other_columns_fail_loudly(self):
        """Rows with other columns cannot be merged: an error naming --overwrite-csv, and the file is left alone."""
        with open(self.path, "w", newline="") as f:
            f.write("name,architecture,fwd_ms\nsht,H100,1.0\n")
        with self.assertRaisesRegex(ValueError, "--overwrite-csv"):
            run.save_csv([_result("sht", "H100", 2.0)], self.path)
        with open(self.path) as f:
            self.assertEqual(f.read(), "name,architecture,fwd_ms\nsht,H100,1.0\n")

    def test_duplicate_rows_fail_loudly(self):
        with open(self.path, "a", newline="") as f:
            f.write("sht,H100,cuda:0,torch.float32,9.0,,\n")
        with self.assertRaisesRegex(ValueError, "more than one row for sht"):
            run.save_csv([_result("sht", "H100", 2.0)], self.path)

    def test_the_reference_file_can_be_updated(self):
        """The checked-in reference has this version's columns and one row per benchmark and architecture."""
        reference = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "reference_results.csv")
        self.assertGreater(len(run._read_csv_for_update(reference)), 0)
