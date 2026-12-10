# Installation

## Prebuilt wheels (GPU and CPU)

Prebuilt Linux wheels with compiled CUDA extensions are published on
[pypi.nvidia.com](https://pypi.nvidia.com), one per CUDA toolkit version. The
packages are named `torch-harmonics-cu<CUDA>` — for example
`torch-harmonics-cu129` for CUDA 12.9. Check
[pypi.nvidia.com](https://pypi.nvidia.com) for the packages currently available
and the PyTorch release each one targets, then install the one matching your
CUDA toolkit:

```bash
pip install torch-harmonics-cu<CUDA> --extra-index-url https://pypi.nvidia.com
```

If you don't need a specific CUDA version, use the rolling alias, which always
tracks the newest CUDA build:

```bash
pip install torch-harmonics-cuda-latest --extra-index-url https://pypi.nvidia.com
```

For a CPU-only build, install the `torch-harmonics` package; see "PyPI (CPU
only)" below.

```{tip}
Run `nvidia-smi` to check the CUDA version supported by your driver.
```

```{note}
**Older PyTorch or CUDA** (PyTorch before 2.9, CUDA before 12.6) have no
prebuilt wheels. Use the [Docker container](#docker), which brings a matching
PyTorch and CUDA, or [build from source](#building-from-source) against your
installed PyTorch, adding `--no-deps` so that pip does not replace it with a
newer one: `pip install --no-build-isolation --no-deps .`. These combinations
are not tested.
```

## PyPI (CPU only)

The vanilla [`torch-harmonics`](https://pypi.org/project/torch_harmonics/)
package on PyPI ships a CPU-only prebuilt wheel, built for the newest PyTorch
release. For GPU support, use the NVIDIA packages above.

```bash
pip install torch-harmonics
```

(building-from-source)=

## Building from source

If your OS, PyTorch, or CUDA toolkit version is not covered by the available
wheels, we recommend building from the GitHub repository. Use
`--no-build-isolation` so that the custom CPU and CUDA kernels compile against
your existing PyTorch installation:

```bash
git clone https://github.com/NVIDIA/torch-harmonics.git
cd torch-harmonics
pip install --no-build-isolation -e .
```

The custom CUDA kernels are built automatically when a CUDA toolkit is detected;
otherwise the pure-PyTorch fallbacks are used. If CUDA devices are not detected
automatically (e.g. inside a container), set `TORCH_HARMONICS_BUILD_CUDA_EXTENSION`. Set
`TORCH_CUDA_ARCH_LIST` to only the architectures you need to reduce compilation
time:

```bash
export TORCH_HARMONICS_BUILD_CUDA_EXTENSION=1
export TORCH_CUDA_ARCH_LIST="8.0 8.6 9.0a 10.0a 10.3a 12.0+PTX"
pip install --no-build-isolation -e .
```

```{tip}
Use the ``a`` suffix (e.g. ``9.0a``, ``10.0a``) instead of plain ``9.0`` or
``10.0`` to enable architecture-specific tensor core instructions (e.g.
``wgmma`` on Hopper).  Some layers such as DISCO benefit significantly from
this.  The trade-off is that the resulting binary is only compatible with the
exact GPU it was compiled for, and this includes ``+PTX`` on an ``a`` target:
``10.0a`` runs on B200 / GB200 (10.0) but not on GB300 (10.3), which needs
``10.3a``. The example above needs CUDA 12.9 or newer; with CUDA 12.8 drop
``10.3a``, and before 12.8 also ``10.0a`` and ``12.0+PTX``.
```

```{note}
`torch.compile` of the float32 vector SHTs (`RealVectorSHT`, `InverseRealVectorSHT`)
can give wrong results with PyTorch before 2.13 (seen on H100 with PyTorch 2.12);
eager mode is not affected. If you compile models that contain them, use PyTorch
2.13 or newer.
```

```{warning}
The custom CUDA extensions require compute capability >= 7.0.
```

```{warning}
The custom C++/CUDA extensions are compiled against the PyTorch C++ ABI at
build time.  If you upgrade PyTorch after installing torch-harmonics, the
compiled extensions may become incompatible and cause crashes or undefined
behaviour at runtime.  **After upgrading PyTorch, always rebuild
torch-harmonics** (``pip install --no-build-isolation -e .`` for source
installs, or reinstall the matching prebuilt wheel).
```

### Build environment variables

The following environment variables can be set before building to control
compilation:

| Variable                               | Default | Description                                                                                                                                                                                                                                                                                                                                                                               |
| -------------------------------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TORCH_HARMONICS_BUILD_CUDA_EXTENSION` | `0`     | Force-enable CUDA extension build even when CUDA devices are not auto-detected.                                                                                                                                                                                                                                                                                                           |
| `TORCH_HARMONICS_NATIVE_CPU_ARCH`      | `0`     | Compile C++ extensions with `-march=native -mtune=native`, enabling AVX2/AVX-512 on the build host. Produces faster CPU kernels but the resulting binary is **not portable** to other CPU architectures. Do not use for wheel builds.                                                                                                                                                     |
| `TORCH_HARMONICS_ENABLE_OPENMP`        | `0`     | Link the C++ extensions against OpenMP (`-fopenmp`). Enables multi-threaded CPU kernels.                                                                                                                                                                                                                                                                                                  |
| `TORCH_HARMONICS_DEBUG`                | `0`     | Build with debug flags (`-g -O0`) instead of release optimizations. Useful for debugging the C++/CUDA extensions.                                                                                                                                                                                                                                                                         |
| `TORCH_HARMONICS_PROFILE`              | `0`     | Add CUDA profiling flags (`-lineinfo`) to aid tools like Nsight Compute.                                                                                                                                                                                                                                                                                                                  |
| `TORCH_CUDA_ARCH_LIST`                 | auto    | *(PyTorch setting, not torch-harmonics specific.)* Space-separated list of CUDA architectures to target (e.g. `"8.0 9.0a 10.0a+PTX"`). Use the `a` suffix to enable tensor core instructions (see tip above). When building torch-harmonics, this can be set to a subset of the architectures your PyTorch was built for, reducing compile time by skipping architectures you don't need. |

For example, to build with host-optimized CPU kernels and OpenMP support:

```bash
TORCH_HARMONICS_NATIVE_CPU_ARCH=1 TORCH_HARMONICS_ENABLE_OPENMP=1 \
    pip install --no-build-isolation -e .
```

### Runtime environment variables

The following environment variables change the behaviour of the installed
package. Each applies to one kind of layer, and some only on certain grids. On a
product grid (a volumetric field) what counts is its angular grid.

**SHTs**, on every grid: the scalar and vector SHTs, serial and distributed, and
the spectral convolutions that use them.

| Variable                         | Default | Description                                                                                                                                                      |
| -------------------------------- | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TORCH_HARMONICS_SHT_BLOCK_SIZE` | `32`    | Default `block_size` of the SHTs, the number of orders per block of their Legendre tables: an integer, or `none` for one dense table. Read when an SHT is built. |

**DISCO convolutions** with a latitude-longitude grid on both sides, on CUDA in
fp16 and bf16. With a HEALPix grid on either side a layer takes the ragged
backends, which these do not touch. They select which kernels a layer may use and
are read whenever a layer selects its backend, so they must be set before the
layers are built or moved to the GPU. See {ref}`disco-backends` for how the
backends are chosen.

| Variable                                      | Default | Description                                                                                                                                                                                                                                                         |
| --------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TORCH_HARMONICS_DISCO_ENABLE_FFT_KERNEL`     | `0`     | Allow the frequency-space input gradient (backend `regular-fft`; H100 and B200 / GB200 / GB300, needs `9.0a` / `10.0a` / `10.3a` builds). Faster, but uses more memory.                                                                                             |
| `TORCH_HARMONICS_DISCO_ENABLE_KPACKED_KERNEL` | `1`     | Allow the tensor-core forward (backend `regular-kpacked`; H100 and B200 / GB200 / GB300, needs `9.0a` / `10.0a` / `10.3a` builds), which `regular-fft` builds on.                                                                                                   |
| `TORCH_HARMONICS_DISCO_ENABLE_HANKEL_KERNEL`  | `0`     | Allow the Hankel/Toeplitz tensor-core forward in `regular-kpacked` and `regular-fft` (H100 and B200 / GB200 / GB300, needs `9.0a` / `10.0a` / `10.3a` builds), which take it where it serves the call. Faster, but takes scratch of about twice the input per call. |

**Neighborhood attention** on CUDA with a HEALPix grid on at least one side, which
runs the ragged kernels; between two latitude-longitude grids it runs the regular
kernels, which these do not touch. They are debugging switches, not tuning knobs,
and are read once per process.

| Variable                              | Default | Description                                                                                                                                                                                                                |
| ------------------------------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TORCH_HARMONICS_RAGGED_GENERIC`      | `0`     | With `1`, the forward uses its generic kernel instead of the register-blocked one.                                                                                                                                         |
| `TORCH_HARMONICS_RAGGED_BWD_GENERIC`  | `0`     | The same for the backward, independently of the forward, so that a wrong gradient can be traced to one of them without a rebuild.                                                                                          |
| `TORCH_HARMONICS_RAGGED_BWD_TWO_PASS` | unset   | `1` forces the two-pass formulation of the backward, `0` the single pass; unset, the kernel chooses. The two are equal in exact arithmetic but group the float32 sums differently, so gradients differ in their last bits. |

**Distributed layers**, on every grid.

| Variable                            | Default | Description                                                                                                                                                                                                                           |
| ----------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TORCH_HARMONICS_DISTRIBUTED_DEBUG` | `0`     | With `1`, the distributed transposes and gathers check the shapes of the shards they receive against the split they expect, at the cost of an extra collective per call. Also settable as `torch_harmonics.distributed.config.debug`. |

(docker)=

## Docker

Alternatively, build and run a Docker container:

```bash
git clone https://github.com/NVIDIA/torch-harmonics.git
cd torch-harmonics
docker build . -t torch_harmonics
docker run --gpus all -it --rm --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 torch_harmonics
```

## Requirements

`torch-harmonics` requires a recent Python and PyTorch; see the `requires-python`
and `dependencies` fields in
[`pyproject.toml`](https://github.com/NVIDIA/torch-harmonics/blob/main/pyproject.toml)
for the exact minimum versions.

## Building the documentation

```bash
pip install -e ".[docs]"
cd docs
make html
```

The rendered site is written to `docs/_build/html/index.html`.
