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
Saving benchmark results with ``benchmarks/run.py --save-csv``: a new file by default, an
existing one replaced with ``--overwrite`` or updated row by row with ``--update`` (the
checked-in reference holds several architectures), each refused loudly before the run when
the file cannot be written as asked.
"""

import csv
import os
import stat
import sys
import tempfile
import unittest
from unittest import mock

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
        self.directory = directory.name
        self.path = os.path.join(directory.name, "results.csv")
        run._check_outputs(None, self.path, overwrite=False, update=False)
        run.save_csv([_result("sht", "H100", 1.0), _result("disco", "H100", 2.0), _result("sht", "GB200", 3.0)], self.path)

    def test_a_new_file_must_not_exist(self):
        with self.assertRaisesRegex(ValueError, "exists; pass --overwrite to replace it, or --update"):
            run._check_outputs(None, self.path, overwrite=False, update=False)
        json_path = os.path.join(self.directory, "results.json")
        open(json_path, "w").close()
        with self.assertRaisesRegex(ValueError, "results.json exists; pass --overwrite"):
            run._check_outputs(json_path, None, overwrite=False, update=False)

    def test_overwrite_keeps_only_this_run(self):
        run._check_outputs(None, self.path, overwrite=True, update=False)
        run.save_csv([_result("sht", "GB200", 4.0)], self.path)
        self.assertEqual(_rows(self.path), [("sht", "GB200", 4.0)])

    def test_update_replaces_this_runs_rows_and_keeps_the_rest(self):
        """A GB200 rerun of sht updates its row in place, adds the new benchmark, and keeps the H100 rows."""
        run._check_outputs(None, self.path, overwrite=False, update=True)
        run.save_csv([_result("sht", "GB200", 4.0), _result("attention", "GB200", 5.0)], self.path, update=True)
        self.assertEqual(_rows(self.path), [("sht", "H100", 1.0), ("disco", "H100", 2.0), ("sht", "GB200", 4.0), ("attention", "GB200", 5.0)])

    def test_update_needs_an_existing_file(self):
        with self.assertRaisesRegex(ValueError, "does not exist; drop --update"):
            run._check_outputs(None, os.path.join(self.directory, "missing.csv"), overwrite=False, update=True)

    def test_update_refuses_other_columns(self):
        """Rows with other columns cannot be merged: an error naming --overwrite, and the file is left alone."""
        with open(self.path, "w", newline="") as f:
            f.write("name,architecture,fwd_ms\nsht,H100,1.0\n")
        with self.assertRaisesRegex(ValueError, "--overwrite instead of --update"):
            run._check_outputs(None, self.path, overwrite=False, update=True)
        with open(self.path) as f:
            self.assertEqual(f.read(), "name,architecture,fwd_ms\nsht,H100,1.0\n")

    def test_update_refuses_duplicate_rows(self):
        with open(self.path, "a", newline="") as f:
            f.write("sht,H100,cuda:0,torch.float32,9.0,,\n")
        with self.assertRaisesRegex(ValueError, "more than one row for sht"):
            run._check_outputs(None, self.path, overwrite=False, update=True)

    def test_update_refuses_rows_with_extra_or_missing_cells(self):
        """Such rows could not be written back: refused before the run, naming the line, not after it."""
        for line, expected in (("sht,H100,cuda:0,torch.float32,9.0,,,\n", "line 5, has more cells"), ("disco,GB200,cuda:0\n", "line 5, has fewer cells")):
            with open(self.path, newline="") as f:
                header_and_rows = f.read()
            with open(self.path, "a", newline="") as f:
                f.write(line)
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, expected):
                run._check_outputs(None, self.path, overwrite=False, update=True)
            with open(self.path, "w", newline="") as f:
                f.write(header_and_rows)

    def test_a_failed_write_leaves_no_temporary_file(self):
        """The temporary file is this run's own and is removed when the write fails."""
        with open(self.path) as f:
            before = f.read()
        with mock.patch.object(run.csv.DictWriter, "writerows", side_effect=OSError("disk full")), self.assertRaises(OSError):
            run.save_csv([_result("sht", "H100", 2.0)], self.path, update=True)
        self.assertEqual(sorted(os.listdir(self.directory)), ["results.csv"])
        with open(self.path) as f:
            self.assertEqual(f.read(), before)

    @unittest.skipIf(os.name != "posix", "POSIX permissions")
    def test_permissions_are_kept(self):
        """An update keeps the mode of a shared file; a new file gets the mode open() would give it, not mkstemp's owner-only one."""
        os.chmod(self.path, 0o664)
        run.save_csv([_result("sht", "H100", 2.0)], self.path, update=True)
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o664)
        new = os.path.join(self.directory, "new.csv")
        run.save_csv([_result("sht", "H100", 2.0)], new)
        self.assertEqual(stat.S_IMODE(os.stat(new).st_mode), 0o666 & ~run._umask())

    def test_conflicting_flags(self):
        with self.assertRaisesRegex(ValueError, "exclude each other"):
            run._check_outputs(None, self.path, overwrite=True, update=True)
        with self.assertRaisesRegex(ValueError, "--update applies to --save-csv"):
            run._check_outputs(None, None, overwrite=False, update=True)

    def test_the_reference_file_can_be_updated(self):
        """The checked-in reference has this version's columns and one row per benchmark and architecture."""
        reference = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks", "reference_results.csv")
        run._check_outputs(None, reference, overwrite=False, update=True)
