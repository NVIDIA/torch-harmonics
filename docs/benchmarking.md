# Benchmarking

torch-harmonics ships a benchmark suite in the `benchmarks/` directory that
measures forward and backward pass latency for SHT, DISCO convolutions, and
spherical attention layers across devices and dtypes.

## Running benchmarks

From the repository root:

```bash
python benchmarks/run.py
```

This runs every registered benchmark entry with default settings (3 warm-up
iterations, 20 timed iterations) and prints a summary table.

### Useful options

| Flag                       | Description                                                                                                                       |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `--name <substring>`       | Run only benchmarks whose name contains the substring (e.g. `--name disco`).                                                      |
| `--tags <tag> [<tag> ...]` | Filter by tags (e.g. `--tags sht`, `--tags attention`).                                                                           |
| `--device <spec>`          | Restrict to a device (`cuda`, `cpu`).                                                                                             |
| `--warmup <N>`             | Number of untimed warm-up iterations (default 3).                                                                                 |
| `--iters <N>`              | Number of timed iterations (default 20).                                                                                          |
| `--check-outputs`          | Also run a float64/CPU reference and report the $L_\infty$ error.                                                                 |
| `--compile`                | Wrap each entry's forward in `torch.compile(dynamic=False)`; compilation is untimed, and the results are named `<name>_compiled`. |

### Example: run only DISCO benchmarks on GPU

```bash
python benchmarks/run.py --name disco --device cuda
```

### DISCO kernels that are off by default

The frequency-space input gradient (`regular-fft`) and the Hankel/Toeplitz
forward are switched off unless `TORCH_HARMONICS_DISCO_ENABLE_FFT_KERNEL` or
`TORCH_HARMONICS_DISCO_ENABLE_HANKEL_KERNEL` allows them (see
[Installation](install.md)), so the plain DISCO rows never time them. A few of
the fp16 rows, the production shapes among them, have variants pinned to each:
`<name>_fft` and `<name>_hankel`, each with its `_fused` variant, tagged `fft` and
`hankel`. Each variant sets its variable while its layer is built and checks that
the layer took the kernel. Where it did not, without an H100, B200 / GB200 or
B300 / GB300 or the `9.0a`, `10.0a` or `10.3a` build, the runner lists the row as
skipped.

```bash
python benchmarks/run.py --tags fft hankel
```

## Saving results

Results can be saved to CSV or JSON for later comparison:

```bash
python benchmarks/run.py --save-csv results.csv
python benchmarks/run.py --save-json results.json
```

The CSV contains one row per benchmark entry with columns: `name`,
`architecture`, `device`, `dtype`, `fwd_ms`, `bwd_ms`, and (if
`--check-outputs` was used) `ref_error`.

## Comparing against reference numbers

To detect performance regressions, compare a new run against a previously
saved CSV:

```bash
python benchmarks/run.py --reference-csv benchmarks/reference_results.csv
```

This adds `fwd_spd` and `bwd_spd` columns to the output table showing the
speedup relative to the reference ($>1$ means the current run is faster).
Regressions beyond the tolerance threshold (default 5%) are flagged with `!`.

By default, reference rows are matched by the GPU architecture of the current
machine. To compare against a different architecture (e.g. run on GB200 but
compare against H100 numbers), use `--reference-arch`:

```bash
python benchmarks/run.py --reference-csv benchmarks/reference_results.csv \
    --reference-arch "H100 80GB HBM3"
```

The tolerance can be adjusted:

```bash
python benchmarks/run.py --reference-csv benchmarks/reference_results.csv --regression-tol 0.10
```

The script exits with a non-zero status when regressions are detected, making
it suitable for CI gates.

## Reference results

The file `benchmarks/reference_results.csv` contains reference timings on
several architectures, one row per benchmark and architecture. To update it after
a verified improvement, run on the GPU whose numbers changed:

```bash
python benchmarks/run.py --save-csv benchmarks/reference_results.csv --update
```

`--save-csv` and `--save-json` write new files and refuse a path that exists.
`--overwrite` replaces an existing file with this run's results alone. `--update`
updates an existing CSV: the rows of the benchmarks this run measured, on this
architecture, are replaced in place, new benchmarks are appended, and every other
row, such as another architecture's, is kept, so a filtered run (`--name`,
`--tags`) updates only its own rows. It refuses a file that does not exist, whose
columns differ from the ones this version writes, or that holds two rows for one
benchmark on one architecture. Every refusal happens before anything runs.
Concurrent runs updating one file do not merge: the last to finish replaces it.

## Distributed benchmarks

`benchmarks/run_distributed.py` times the distributed layers on one polar x
azimuth process grid. It is launched on every rank with `torchrun` or `srun`. One
launch measures one decomposition:

```bash
torchrun --nproc_per_node=8 benchmarks/run_distributed.py --grid_size_polar 4 --grid_size_azimuth 2 \
    --save-csv dist.csv
```

Each entry is timed once for every combination of its layer's communication
options:

- `polar_exchange` of the SHT, inverse SHT and spectral convolution:
  `reduce-scatter` or `transpose`;
- `polar_mode` of the DISCO convolution: `halo-exchange` or `reduce-scatter`,
  each with `fused` false or true;
- `kv_exchange` of global and neighborhood attention: `all-gather` or `ring`.

A row records the slowest rank's forward and backward time and the module's
buffers. On GPUs it also records the peak memory of the rank with the most.
`--update` merges a launch's rows into an existing file, so the first launch of a
sweep writes the file without it and every later launch adds it. Rows are keyed by
name, architecture, backend, decomposition and mode, so a sweep over decompositions
fills one file:

```bash
torchrun --nproc_per_node=8 benchmarks/run_distributed.py -p 8 -a 1 --save-csv dist.csv
for pa in "4 2" "2 4" "1 8"; do
  set -- $pa
  torchrun --nproc_per_node=8 benchmarks/run_distributed.py -p $1 -a $2 --save-csv dist.csv --update
done
```

Without GPUs the ranks run on the CPU over gloo (`--cpu` forces this).

`benchmarks/reference_results_distributed.csv` holds reference results on GB200, GB300 and H100
(NCCL): every decomposition of 2, 4 and 8 ranks, from 1 x 2 to 8 x 1.
