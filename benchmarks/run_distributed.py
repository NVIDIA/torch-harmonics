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

"""
Run the distributed benchmarks on one polar x azimuth process grid.

Launch on every rank, e.g. 8 GPUs split 4 x 2::

    torchrun --nproc_per_node=8 benchmarks/run_distributed.py --grid_size_polar 4 --grid_size_azimuth 2 --save-csv dist.csv

or with srun, which sets ``SLURM_PROCID``, ``SLURM_NTASKS`` and ``SLURM_LOCALID`` in place of
torchrun's variables; without ``MASTER_ADDR``, the first host of ``SLURM_JOB_NODELIST`` is
the rendezvous, so that the ranks of every node meet there. The options name the process
grid as the distributed tests do (``-lat`` and ``-lon`` work as well), and default, like
them, to ``GRID_POLAR`` and ``GRID_AZIMUTH`` from the environment, or the earlier
``GRID_H`` and ``GRID_W``. Without
GPUs the ranks run on the CPU over gloo. One launch measures
one decomposition, every entry in each of its modes; ``--update`` merges a launch's rows
into an existing CSV, so a sweep over decompositions fills one file. Rows are keyed by
name, architecture, backend, decomposition and mode.
"""

import os
import sys

# the sibling modules (bench, dist_bench and the entries); the installed torch_harmonics takes priority over a source tree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import csv
import subprocess
import tempfile

import dist_attention  # noqa: F401  registers the entries
import dist_disco  # noqa: F401
import dist_sht  # noqa: F401
import torch
import torch.distributed as dist
from dist_bench import DistributedBenchmarkResult, get_entries, run_entry

import torch_harmonics.distributed as thd

CSV_FIELDS = ("name", "architecture", "backend", "world_size", "polar", "azimuth", "mode", "dtype", "fwd_ms", "bwd_ms", "buffers_mib", "peak_mib")
_KEY = ("name", "architecture", "backend", "polar", "azimuth", "mode")


def _env(name: str, fallback: str) -> str:
    return os.environ.get(name, os.environ.get(fallback, ""))


def _grid_env(name: str, legacy: str):
    """A process-grid size from the environment as the distributed tests read it: ``name``, else its earlier name ``legacy``; both set to different values is refused."""
    value, old = os.environ.get(name), os.environ.get(legacy)
    if value and old and int(value) != int(old):
        raise SystemExit(f"{name}={value} and its earlier name {legacy}={old} disagree; set {name} only")
    value = value or old
    return int(value) if value else None


def _slurm_master_addr():
    """The first host of the Slurm job, where rank 0 runs, or None outside Slurm or where it cannot be resolved."""
    nodelist = os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        return None
    try:
        hosts = subprocess.check_output(["scontrol", "show", "hostnames", nodelist], text=True, stderr=subprocess.DEVNULL).split()
    except (OSError, subprocess.CalledProcessError):
        # a single host needs no expansion
        hosts = [nodelist] if not any(c in nodelist for c in "[],") else []
    return hosts[0] if hosts else None


def setup(polar: int, azimuth: int, force_cpu: bool) -> torch.device:
    """Initialize torch.distributed and torch_harmonics.distributed on a polar x azimuth grid, rank = polar index * azimuth + azimuth index."""
    # torchrun's variables, or srun's
    for name, fallback in (("RANK", "SLURM_PROCID"), ("WORLD_SIZE", "SLURM_NTASKS"), ("LOCAL_RANK", "SLURM_LOCALID")):
        if name not in os.environ and fallback in os.environ:
            os.environ[name] = os.environ[fallback]
    if "MASTER_ADDR" not in os.environ:
        master = _slurm_master_addr()
        if master is None and int(os.environ.get("SLURM_NNODES", "1")) > 1:
            raise SystemExit("a multi-node Slurm job needs MASTER_ADDR, the host of rank 0: export it, or make scontrol available to resolve SLURM_JOB_NODELIST")
        os.environ["MASTER_ADDR"] = master or "localhost"
    os.environ.setdefault("MASTER_PORT", "29500")

    cuda = torch.cuda.is_available() and not force_cpu
    if cuda:
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")) % torch.cuda.device_count())
        torch.cuda.set_device(device)
        # bound to its device, the process group needs no guess at barriers (nor warns that it makes one)
        dist.init_process_group(backend="nccl", device_id=device)
    else:
        dist.init_process_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if polar * azimuth != world:
        raise SystemExit(f"--grid_size_polar {polar} x --grid_size_azimuth {azimuth} = {polar * azimuth} ranks, but the world has {world}")

    polar_group = azimuth_group = None
    for p in range(polar):
        ranks = [p * azimuth + a for a in range(azimuth)]
        group = dist.new_group(ranks)
        azimuth_group = group if rank in ranks else azimuth_group
    for a in range(azimuth):
        ranks = [p * azimuth + a for p in range(polar)]
        group = dist.new_group(ranks)
        polar_group = group if rank in ranks else polar_group
    thd.init(polar_group, azimuth_group)
    return torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")


def _row(r: DistributedBenchmarkResult) -> dict:
    def fmt(v):
        return "" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)

    return {
        "name": r.name,
        "architecture": r.arch,
        "backend": r.backend,
        "world_size": r.world_size,
        "polar": r.polar,
        "azimuth": r.azimuth,
        "mode": r.mode,
        "dtype": r.dtype,
        "fwd_ms": fmt(r.fwd_ms),
        "bwd_ms": fmt(r.bwd_ms),
        "buffers_mib": fmt(r.buffers_mib),
        "peak_mib": fmt(r.peak_mib),
    }


def _read_rows(path: str) -> list[dict]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(f"{path} has the columns {', '.join(reader.fieldnames or ())}, not {', '.join(CSV_FIELDS)}, so it cannot be updated")
        return list(reader)


def check_output(path, overwrite: bool, update: bool) -> None:
    """Refuse output that cannot be written as asked, before the run spends its time."""
    if overwrite and update:
        raise ValueError("--overwrite and --update exclude each other")
    if path is None:
        if update or overwrite:
            raise ValueError("--overwrite and --update apply to --save-csv, which is not given")
        return
    if update:
        if not os.path.exists(path):
            raise ValueError(f"--update needs an existing file, but {path} does not exist")
        _read_rows(path)
    elif os.path.exists(path) and not overwrite:
        raise ValueError(f"{path} exists; pass --overwrite to replace it, or --update to merge this run's rows into it")


def save_csv(results: list[DistributedBenchmarkResult], path: str, update: bool) -> None:
    """Write the rows, merged into the existing file with ``update``: a row of the same key is replaced, others are kept. Replaces the file atomically."""
    rows = _read_rows(path) if update else []
    index = {tuple(row[k] for k in _KEY): i for i, row in enumerate(rows)}
    for r in results:
        row = {k: str(v) for k, v in _row(r).items()}
        key = tuple(row[k] for k in _KEY)
        if key in index:
            rows[index[key]] = row
        else:
            index[key] = len(rows)
            rows.append(row)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), prefix=f".{os.path.basename(path)}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    print(f"results saved to {path}")


def print_table(results: list[DistributedBenchmarkResult]) -> None:
    headers = ["name", "grid", "mode", "dtype", "fwd ms", "bwd ms", "buffers MiB", "peak MiB"]
    rows = [
        [
            r.name,
            f"{r.polar}x{r.azimuth}",
            r.mode,
            r.dtype.replace("torch.", ""),
            f"{r.fwd_ms:.3f}",
            "-" if r.bwd_ms is None else f"{r.bwd_ms:.3f}",
            "-" if r.buffers_mib is None else f"{r.buffers_mib:.1f}",
            "-" if r.peak_mib is None else f"{r.peak_mib:.1f}",
        ]
        for r in results
    ]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "-p",
        "--grid_size_polar",
        "-lat",
        "--grid_size_lat",
        dest="grid_size_polar",
        type=int,
        default=_grid_env("GRID_POLAR", "GRID_H"),
        help="ranks of the polar group (default: GRID_POLAR, else world size / azimuth ranks)",
    )
    parser.add_argument(
        "-a",
        "--grid_size_azimuth",
        "-lon",
        "--grid_size_lon",
        dest="grid_size_azimuth",
        type=int,
        default=_grid_env("GRID_AZIMUTH", "GRID_W"),
        help="ranks of the azimuth group (default: GRID_AZIMUTH, else 1)",
    )
    parser.add_argument("--name", default=None, help="substring filter on benchmark name")
    parser.add_argument("--tags", nargs="*", default=None, help="keep only entries whose tags contain any of these")
    parser.add_argument("--cpu", action="store_true", help="run on the CPU over gloo even where GPUs are visible")
    parser.add_argument("--warmup", type=int, default=3, help="untimed iterations")
    parser.add_argument("--iters", type=int, default=20, help="timed iterations per entry and mode")
    parser.add_argument("--save-csv", default=None, metavar="PATH", help="write the results to a new CSV file (on the first rank)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing --save-csv file")
    parser.add_argument("--update", action="store_true", help="merge this run's rows into an existing --save-csv file")
    args = parser.parse_args()

    try:
        check_output(args.save_csv, args.overwrite, args.update)
    except ValueError as e:
        parser.error(str(e))

    world = int(_env("WORLD_SIZE", "SLURM_NTASKS") or "1")
    azimuth = args.grid_size_azimuth if args.grid_size_azimuth is not None else 1
    polar = args.grid_size_polar if args.grid_size_polar is not None else world // azimuth
    device = setup(polar, azimuth, args.cpu)
    rank0 = dist.get_rank() == 0

    entries = [e for e in get_entries(args.name, args.tags) if e.device == device.type]
    if rank0:
        print(f"backend : {dist.get_backend()}, {dist.get_world_size()} ranks, {thd.polar_group_size()} polar x {thd.azimuth_group_size()} azimuth")
        print(f"device  : {torch.cuda.get_device_properties(device).name if device.type == 'cuda' else 'CPU'}")
        print(f"PyTorch : {torch.__version__}\n")
        if not entries:
            print(f"no matching {device.type} entries")

    results = []
    for entry in entries:
        for mode in entry.mode_combinations():
            result = run_entry(entry, mode, device, warmup=args.warmup, iters=args.iters)
            results.append(result)
            if rank0:
                bwd = "" if result.bwd_ms is None else f"  bwd={result.bwd_ms:.3f}ms"
                print(f"  {entry.name} [{result.mode}]  fwd={result.fwd_ms:.3f}ms{bwd}", flush=True)

    if rank0 and results:
        print()
        print_table(results)
        if args.save_csv:
            save_csv(results, args.save_csv, args.update)

    dist.barrier()
    thd.finalize()
    dist.destroy_process_group()
    return 0 if entries else 1


if __name__ == "__main__":
    sys.exit(main())
