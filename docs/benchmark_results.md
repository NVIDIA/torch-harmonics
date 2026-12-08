---
html_theme.sidebar_secondary.remove: true
---

# Benchmark results

These tables show the reference timings in `benchmarks/reference_results.csv`,
which [the benchmark suite](benchmarking.md) compares new runs against. They are
read from that file when the documentation is built, so they match the version of
the library these pages describe.

How to read them:

- Times are in milliseconds, averaged over 20 iterations after 3 warm-up
  iterations. GPU rows run on a single GPU and are timed with CUDA events; CPU
  rows are timed with `time.perf_counter()`.
- `fwd` is the forward pass. `bwd` is the backward pass alone: the graph is rebuilt
  before each timed backward without being timed.
- fp16 and bf16 rows run under `torch.autocast` with float32 parameters and inputs,
  as in mixed-precision training. The SHT rows run entirely in the dtype shown.
- Variants:
  - `eager` is the default configuration.
  - `fused` recomputes the DISCO intermediate in backward instead of storing it.
  - `FFT` and `Hankel` pin the DISCO kernels that are off by default; see
    [Benchmarking](benchmarking.md).
  - `compiled` wraps the forward in `torch.compile`.
  - A dash means the row was not measured on that architecture.
- Each architecture's rows are refreshed separately, so the columns of different
  GPUs may come from different versions of the library.
- TF32 is not set by the benchmarks. fp32 rows use whatever the container allows,
  and NVIDIA's PyTorch containers enable it for matmuls.

## Spherical harmonic transforms

Real SHT of a scalar field, with the default `block_size`. On HEALPix, "3
iterations" adds the three Jacobi iterations recommended for precision, each a
synthesis and an analysis.

### Forward

```{benchmark-results}
---
operations: sht
---
```

### Inverse

```{benchmark-results}
---
operations: isht
---
```

## DISCO convolutions

Self-convolutions and a downsampling convolution with a `(3, 3)` harmonic basis.

### 1° grid

```{benchmark-results}
---
operations: disco
grids: 1deg
---
```

### 0.5° grid

```{benchmark-results}
---
operations: disco
grids: hdeg
---
```

### Downsampling from 0.5° to 1°

```{benchmark-results}
---
operations: disco
grids: h1deg
---
```

### HEALPix

```{benchmark-results}
---
operations: disco
grids: hpx128
---
```

### Production layer shapes

The layer shapes of a production model, benchmarked as serial layers.

```{benchmark-results}
---
operations: disco_prod
---
```

## Attention

### Global

```{benchmark-results}
---
operations: attn
---
```

### Neighborhood

```{benchmark-results}
---
operations: nattn
---
```

## CPU

```{benchmark-results}
---
operations: sht, isht, nattn
device: cpu
---
```
