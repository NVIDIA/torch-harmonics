<!--
SPDX-FileCopyrightText: Copyright (c) 2022 The torch-harmonics Authors. All rights reserved.

SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
-->

# torch-harmonics

[**Overview**](#overview) | [**Installation**](#installation) | [**Getting started**](#getting-started) | [**Grids**](#grids) | [**Distributed**](#distributed) | [**Background**](#background) | [**Examples**](#examples-and-reproducibility) | [**Cite us**](#cite-us) | [**References**](#references)

[![tests](https://github.com/NVIDIA/torch-harmonics/actions/workflows/tests.yml/badge.svg)](https://github.com/NVIDIA/torch-harmonics/actions/workflows/tests.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/NVIDIA/torch-harmonics/coverage-data/badge.json&cacheSeconds=3600)](https://github.com/NVIDIA/torch-harmonics/tree/coverage-data)
[![pypi](https://img.shields.io/pypi/v/torch_harmonics)](https://pypi.org/project/torch_harmonics/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/torch-harmonics)](https://anaconda.org/conda-forge/torch-harmonics)
[![downloads](https://static.pepy.tech/badge/torch-harmonics/month)](https://pepy.tech/projects/torch-harmonics)
[![docs](https://img.shields.io/badge/docs-latest-blue)](https://nvidia.github.io/torch-harmonics/)
[![license](https://img.shields.io/github/license/NVIDIA/torch-harmonics)](LICENSE.txt)
[![arXiv](https://img.shields.io/badge/arXiv-2609.39737-b31b1b.svg)](https://arxiv.org/abs/2609.39737)

## Overview

torch-harmonics implements differentiable signal processing and machine learning on the sphere in PyTorch. The package was originally implemented to enable Spherical Fourier Neural Operators (SFNO) [1]; a description of the library as a whole is given in [7]. Full documentation, with guides, tutorials and the API reference, is at [nvidia.github.io/torch-harmonics](https://nvidia.github.io/torch-harmonics/).

> **Upgrading from 0.9?** Version 1.0 changes how most layers are built, and some defaults. The [migration guide](https://nvidia.github.io/torch-harmonics/migration.html) lists what to change in your code and what to check in results and checkpoints.

<div align="center">
<img src="https://raw.githubusercontent.com/NVIDIA/torch-harmonics/main/images/overview.png" width="760">
</div>

All of it is provided as `torch.nn.Module`s, differentiable, `torch.compile`-friendly, with custom CPU and CUDA kernels where they pay off:

- **Spherical harmonic transforms**: scalar and vector, forward and inverse (`RealSHT`, `InverseRealSHT`, `RealVectorSHT`, `InverseRealVectorSHT`), with independent `lmax`, `mmax` and `lmmax` truncation described by a `SpectralGrid`.
- **Spectral convolutions**: `SpectralConvS2`, the building block of SFNO.
- **Discrete-continuous (DISCO) convolutions** [5]: `DiscreteContinuousConvS2` and `DiscreteContinuousConvTransposeS2`, localized convolutions with a choice of filter bases [2].
- **Attention on the sphere** [6]: global `AttentionS2` and geodesic `NeighborhoodAttentionS2`.
- **Resampling, integration and random fields**: `ResampleS2`, `QuadratureS2`, `QuadratureVolume` and `GaussianRandomFieldS2`.
- **Grids**: equiangular, Fejér-1, Legendre-Gauss, Lobatto, trapezoidal and HEALPix, and their products with radial grids for volumetric data. Every layer accepts every angular grid, and all but `GaussianRandomFieldS2` a product grid.
- **Distributed counterparts** of every layer in `torch_harmonics.distributed`, for model parallelism over a 2D process grid.

torch-harmonics has been used to implement a variety of differentiable PDE solvers, which generated the animations below, and spherical neural operators [1, 2, 6].

<div align="center">
<table border="0" cellspacing="0" cellpadding="0">
    <tr>
        <td><img src="https://media.githubusercontent.com/media/NVIDIA/torch-harmonics/main/images/sfno.gif"  width="240"></td>
        <td><img src="https://media.githubusercontent.com/media/NVIDIA/torch-harmonics/main/images/zonal_jet.gif"  width="240"></td>
        <td><img src="https://media.githubusercontent.com/media/NVIDIA/torch-harmonics/main/images/allen-cahn.gif"  width="240"></td>
    </tr>
</table>
</div>

## Installation

torch-harmonics requires Python 3.11 or newer and PyTorch 2.9 or newer.

### Prebuilt wheels

Prebuilt Linux wheels with compiled CUDA extensions are available on [pypi.nvidia.com](https://pypi.nvidia.com). Pick the package matching your CUDA toolkit version:

| CUDA | Package | Supported PyTorch | Install command |
|------|---------|-------------------|-----------------|
| 12.6 | `torch-harmonics-cu126` | 2.9.1 | `pip install torch-harmonics-cu126 --extra-index-url https://pypi.nvidia.com` |
| 12.8 | `torch-harmonics-cu128` | 2.9.1 | `pip install torch-harmonics-cu128 --extra-index-url https://pypi.nvidia.com` |
| 12.9 | `torch-harmonics-cu129` | 2.9.1 | `pip install torch-harmonics-cu129 --extra-index-url https://pypi.nvidia.com` |
| 13.0 | `torch-harmonics-cu130` | 2.9.1 | `pip install torch-harmonics-cu130 --extra-index-url https://pypi.nvidia.com` |
| 13.2 | `torch-harmonics-cu132` | 2.12.0 | `pip install torch-harmonics-cu132 --extra-index-url https://pypi.nvidia.com` |

If you don't need a specific CUDA version, use the rolling alias for the latest CUDA build:

```bash
pip install torch-harmonics-cuda-latest --extra-index-url https://pypi.nvidia.com
```

For a CPU-only build, install the `torch-harmonics` package from [PyPI](#pypi).

> **Tip:** Run `nvidia-smi` to check your driver's CUDA version.

> **Note:** `torch.compile` of the float32 vector SHTs can give wrong results with PyTorch before 2.13 (seen on H100 with 2.12); if you compile models that contain them, use PyTorch 2.13 or newer.

**Older PyTorch or CUDA** (PyTorch before 2.9, CUDA before 12.6) have no prebuilt wheels. Use the [Docker container](#docker), which brings a matching PyTorch and CUDA, or build torch-harmonics from source against your installed PyTorch, adding `--no-deps` so that pip does not replace it with a newer one (`pip install --no-build-isolation --no-deps .`). These combinations are not tested.

### PyPI

The vanilla `torch-harmonics` package on [PyPI](https://pypi.org/project/torch_harmonics/) ships a CPU-only prebuilt wheel. This version is built for the newest PyTorch release. For GPU support, use the NVIDIA PyPI packages above.

```bash
pip install torch-harmonics
```

### Building from source

If your OS, PyTorch or CUDA toolkit version is not covered by the available wheels, we recommend building torch-harmonics from the GitHub repository. Use `--no-build-isolation` so that custom CPU and CUDA kernels compile against your existing torch installation:

```bash
git clone https://github.com/NVIDIA/torch-harmonics.git
cd torch-harmonics
pip install --no-build-isolation -e .
```

If CUDA devices are not detected automatically (e.g. inside a container), set the `TORCH_HARMONICS_BUILD_CUDA_EXTENSION` flag. Set `TORCH_CUDA_ARCH_LIST` to only the architectures you need to reduce compilation time. The example below needs CUDA 12.9 or newer; with CUDA 12.8 drop `10.3a`, and before 12.8 also drop `10.0a` and `12.0+PTX`, which those compilers do not support:

```bash
export TORCH_HARMONICS_BUILD_CUDA_EXTENSION=1
export TORCH_CUDA_ARCH_LIST="8.0 8.6 9.0a 10.0a 10.3a 12.0+PTX"
pip install --no-build-isolation -e .
```

> **Tip:** Use the `a` suffix (e.g. `9.0a`, `10.0a`) instead of plain `9.0` or `10.0` to enable architecture-specific tensor core instructions (e.g. `wgmma` on Hopper). Some layers such as DISCO benefit significantly from this. The trade-off is that the resulting binary is only compatible with the exact GPU it was compiled for, and this includes `+PTX` on an `a` target: `10.0a` runs on GB200/B200 (10.0) but not on GB300/B300 (10.3), which needs `10.3a`.

:warning: Custom CUDA extensions require architectures >= 7.0.

### Docker

Alternatively, build a Docker container:

```bash
git clone https://github.com/NVIDIA/torch-harmonics.git
cd torch-harmonics
docker build . -t torch_harmonics
docker run --gpus all -it --rm --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 torch_harmonics
```

## Getting started

The functionality of `torch_harmonics` is provided as `torch.nn.Module`s. A transform round trip on a Gaussian grid, which runs as is on CPU or GPU:

```python
import torch
import torch_harmonics as th

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

grid = th.LegendreGaussGrid(nlat=64, nlon=128)
sht = th.RealSHT(grid).to(device)                  # default truncation: lmax = mmax = 64
isht = th.InverseRealSHT(grid).to(device)

# a band-limited field: synthesize it from random coefficients
coeffs = torch.randn(4, sht.lmax, sht.mmax, dtype=torch.complex64, device=device)
coeffs[..., 0].imag = 0                            # order 0 is real for a real field
coeffs = torch.tril(coeffs)                        # only l >= m exists
field = isht(coeffs)                               # (4, 64, 128)

# analysis recovers the coefficients: to about 1e-6 in float32, or 1e-3 on GPUs that run
# float32 matmuls in TF32, as NVIDIA's PyTorch containers do by default
print((sht(field) - coeffs).abs().max())

# a learnable DISCO convolution on the same grid
conv = th.DiscreteContinuousConvS2(grid_in=grid, grid_out=grid, in_channels=1, out_channels=8, kernel_shape=3).to(device)
features = conv(field.unsqueeze(1))                # (4, 8, 64, 128)
```

The [getting started notebook](./notebooks/getting_started.ipynb) and the [guides](https://nvidia.github.io/torch-harmonics/) go further.

## Grids

Every layer takes a grid descriptor rather than a resolution and a grid name.
The descriptor holds both, along with everything that follows from where the
nodes sit: the quadrature weights, the node spacing localized operators take
their default cutoff from, and the degree an SHT can be truncated to without
losing orthogonality. Each grid type has its own class, e.g.
`th.EquiangularGrid(nlat=..., nlon=...)` or `th.HealpixGrid(nside=...)`.
Alternatively, `th.as_grid` builds a grid from its name, e.g.
`th.as_grid("equiangular", nlat=..., nlon=...)`, which is convenient when the
grid type comes from a configuration file.

The supported grids differ in where they place their nodes, which the figure
below shows at coarse resolution, both on the sphere and in longitude-latitude
coordinates:

<div align="center">
<img src="https://raw.githubusercontent.com/NVIDIA/torch-harmonics/main/images/grids.png" width="100%">
</div>

- **Equiangular**: rings equally spaced in latitude, including both poles, with Clenshaw-Curtis quadrature. This is the familiar latitude-longitude grid used for most reanalysis and climate data.
- **Fejér-1**: pole-excluding rings with Fejér quadrature. Its direct-analysis default is `(nlat + 1) // 2`; folded analysis supports higher bandlimits within its recovery bounds.
- **Legendre-Gauss**: rings at the roots of the Legendre polynomial in $\cos\theta$, excluding the poles. Gaussian quadrature is exact up to the highest polynomial degree for a given number of rings, so this grid supports the highest SHT bandlimit per ring.
- **Lobatto**: Gauss-Lobatto nodes, i.e. Legendre-Gauss-like rings that include both poles.
- **Trapezoidal**: rings equally spaced in $\cos\theta$ with the trapezoidal rule, which places them densely near the equator and sparsely near the poles. Its quadrature converges only algebraically, so it is suited for quadrature and localized operators but not for an SHT at a high bandlimit.
- **HEALPix** [8]: `12 * nside**2` pixels of equal area on `4 * nside - 1` rings of constant latitude. The rings have different lengths, so a field is stored as a flat tensor of shape `(..., npoints)`, with `npoints = 12 * nside**2`, in RING order. Every layer accepts HEALPix. Its SHT synthesis is exact, while its analysis is approximate: about 1e-2 relative error at the default `lmax = 2 * nside`, or about 1e-6 with `RealSHT(grid, iter=3)`. The distributed layers accept it too, decomposed along latitude only (see below).

| grid type          | class                                      | field shape    | accepted by                                              |
| ------------------ | ------------------------------------------ | -------------- | -------------------------------------------------------- |
| `"equiangular"`    | `th.EquiangularGrid(nlat=..., nlon=...)`   | `(nlat, nlon)` | every layer                                              |
| `"fejer1"`         | `th.Fejer1Grid(nlat=..., nlon=...)`        | `(nlat, nlon)` | every layer                                              |
| `"legendre-gauss"` | `th.LegendreGaussGrid(nlat=..., nlon=...)` | `(nlat, nlon)` | every layer                                              |
| `"lobatto"`        | `th.LobattoGrid(nlat=..., nlon=...)`       | `(nlat, nlon)` | every layer                                              |
| `"trapezoidal"`    | `th.TrapezoidalGrid(nlat=..., nlon=...)`   | `(nlat, nlon)` | every layer                                              |
| `"healpix"`        | `th.HealpixGrid(nside=...)`                | `(npoints,)`   | every layer; distributed: polar splits only              |

Equiangular and Fejér-1 grids use native quadrature at the default SHT
truncation. Explicitly higher `lmax` bounds can use folded scalar and vector
analysis, provided the latitude bound fits the grid and `mmax` excludes the
even-longitude Nyquist order. See the [grid guide](docs/guide/grids.md) for
the precise limits and memory costs.

Layers that map between two grids take `grid_in` and `grid_out`, which need not
be of the same type -- attention can decode from HEALPix onto a latitude-longitude
grid, for instance:

```python
hp = th.HealpixGrid(nside=16)                          # 3072 equal-area pixels
ll = th.EquiangularGrid(nlat=33, nlon=64)

attn = th.NeighborhoodAttentionS2(grid_in=hp, grid_out=hp, in_channels=32, num_heads=4)
decode = th.AttentionS2(grid_in=hp, grid_out=ll, in_channels=32, num_heads=4)

x = torch.randn(2, 32, hp.npoints)                     # a HEALPix field is flat: (..., npoints)
h = attn(x)                                            # self-attention: (2, 32, 3072)

q = torch.randn(2, 32, 33, 64)                         # queries live on the output grid,
y = decode(q, key=h, value=h)                          # keys and values on the input grid
```

Volumetric fields on balls, shells or the space outside a sphere use a radial grid
together with any of the grids above. `th.SphericalProductGrid(angular, radial)` samples
the same angular grid at every radius, and a field on it is laid out
`(..., nr, *angular.shape)`. Every layer except `GaussianRandomFieldS2` accepts a product grid and acts on each shell
alike, treating the radius as a batch axis. `th.QuadratureVolume` integrates over the
volume:

```python
shells = th.LegendreGaussRadialGrid(nr=8, r_inner=1.0, r_outer=2.0)
grid = th.SphericalProductGrid(th.EquiangularGrid(nlat=33, nlon=64), shells)   # grid.shape == (8, 33, 64)

conv = th.DiscreteContinuousConvS2(grid_in=grid, grid_out=grid, in_channels=4, out_channels=8, kernel_shape=3)
x = torch.randn(2, 4, *grid.shape)                     # (batch, channels, nr, nlat, nlon)
y = conv(x)                                            # every shell convolved alike: (2, 8, 8, 33, 64)

volume = th.QuadratureVolume(grid)(torch.ones(grid.shape))   # 4/3 pi (2^3 - 1^3)
```

See [Grids](https://nvidia.github.io/torch-harmonics/api/utilities.html#grids) for the full descriptor API, and the [grid descriptors notebook](./notebooks/grid_descriptors.ipynb) for a walkthrough.

## Distributed

`torch_harmonics.distributed` has a distributed counterpart of every layer, for model parallelism over a 2D process grid that splits fields along latitude (polar ranks) and longitude (azimuth ranks). Each rank holds its piece of the field; the layers take the *global* grid and derive each rank's shard from it. Register the process groups once, built on every rank:

```python
import os

import torch
import torch.distributed as dist
import torch_harmonics as th
import torch_harmonics.distributed as thd

torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))  # bind this rank to its GPU first
dist.init_process_group(backend="nccl")
num_polar, num_azimuth = 2, 4                      # world size 8
rank, size = dist.get_rank(), dist.get_world_size()

polar_group = azimuth_group = None
for p in range(num_polar):                         # every rank creates every group, in the same order
    ranks = list(range(p * num_azimuth, (p + 1) * num_azimuth))
    group = dist.new_group(ranks)
    azimuth_group = group if rank in ranks else azimuth_group
for a in range(num_azimuth):
    ranks = list(range(a, size, num_azimuth))
    group = dist.new_group(ranks)
    polar_group = group if rank in ranks else polar_group

thd.init(polar_group, azimuth_group)

grid = th.EquiangularGrid(nlat=721, nlon=1440)
sht = thd.DistributedRealSHT(grid).cuda()          # takes and returns this rank's shard
```

HEALPix grids are split along latitude only. The [distributed guide](https://nvidia.github.io/torch-harmonics/guide/distributed.html) covers the process grid, how fields and coefficients are split, the communication options (`polar_exchange`, `polar_mode`, `kv_exchange`) and which layer supports what.

### Training

Training a model on a process grid takes three steps beyond a serial run, none of which an error message points out when it is missing:

```python
model = MyModel(grid).cuda()                       # distributed layers, and pointwise layers of your own
thd.broadcast_parameters(model)                    # shared parameters start alike on the ranks that share them
integrate = thd.DistributedQuadratureS2(grid, normalize=True).cuda()

for x, y in loader:                                # this rank's tile of each field
    loss = integrate((model(x) - y) ** 2).mean()   # the integral over the whole sphere, on every rank
    optimizer.zero_grad()
    loss.backward()
    thd.reduce_parameter_gradients(model)          # complete the gradients across the spatial ranks
    optimizer.step()
```

A backward pass leaves in each parameter's gradient only the contribution of this rank's points. `reduce_parameter_gradients` sums each gradient over the ranks that share its parameter, which depends on the layer: the weights of `DistributedSpectralConvS2`, for example, are split along the degrees across the polar ranks and summed over the azimuth ranks only, and with `operator_type="diagonal"` split along the orders as well and not summed at all. Frameworks that reduce the gradients themselves, in a communication hook for example, can read each parameter's rule from `thd.gradient_reduction`. Data parallelism over replicas of the process grid works as usual, with `DistributedDataParallel` over the ranks that hold the same tile.

The [distributed training guide](https://nvidia.github.io/torch-harmonics/guide/distributed_training.html) walks through a complete run, from the process groups to a checkpoint the serial model loads, with data parallelism on top; its script is [`examples/distributed/train_distributed.py`](./examples/distributed/train_distributed.py).

## Tutorials

A series of notebooks shows torch-harmonics in use; they are also rendered in the [documentation](https://nvidia.github.io/torch-harmonics/tutorials/index.html):

1. [Getting started](./notebooks/getting_started.ipynb)
2. [Grid descriptors](./notebooks/grid_descriptors.ipynb)
3. [Quadrature](./notebooks/quadrature.ipynb)
4. [Visualizing the spherical harmonics](./notebooks/plot_spherical_harmonics.ipynb)
5. [Computing partial derivatives with the SHT](./notebooks/partial_derivatives.ipynb)
6. [Spectral fitting vs. SHT](./notebooks/gradient_analysis.ipynb)
7. [Conditioning of the Gramian](./notebooks/conditioning_sht.ipynb)
8. [Resampling signals on the sphere](./notebooks/resample_sphere.ipynb)
9. [Filter basis functions](./notebooks/filter_basis_functions.ipynb)
10. [Testing equivariance](./notebooks/equivariance_test.ipynb)
11. [Solving the Helmholtz equation](./notebooks/helmholtz.ipynb)
12. [Solving the Poisson equation in a ball and outside a sphere](./notebooks/poisson_equation.ipynb)
13. [Solving the shallow water equations](./notebooks/shallow_water_equations.ipynb)
14. [Training Spherical Fourier Neural Operators (SFNO)](./notebooks/train_spherical_neural_operator.ipynb)
15. [The Stanford 2D-3D-S dataset](./notebooks/stanford_2d3ds_dataset.ipynb)

## Background

### Spherical harmonics

The [spherical harmonics](https://en.wikipedia.org/wiki/Spherical_harmonics) are special functions defined on the two-dimensional sphere $S^2$ (embedded in three dimensions). They form an orthonormal basis of the space of square-integrable functions defined on the sphere $L^2(S^2)$ and are comparable to the harmonic functions defined on a circle/torus. The spherical harmonics are defined as

$$
Y_l^m(\theta, \lambda) = \sqrt{\frac{(2l + 1)}{4 \pi} \frac{(l - m)!}{(l + m)!}} P_l^m(\cos \theta)  \exp(im\lambda),
$$

where $\theta$ and $\lambda$ are colatitude and longitude respectively, and $P_l^m$ the [associated Legendre polynomials](https://en.wikipedia.org/wiki/Associated_Legendre_polynomials).

<div align="center">
<img src="https://media.githubusercontent.com/media/NVIDIA/torch-harmonics/main/images/spherical_harmonics.gif" width="432">
<br>
Spherical harmonics up to degree 5
</div>

### Spherical harmonic transform

The spherical harmonic transform (SHT)

$$
f_l^m = \int_{S^2}  \overline{Y_{l}^{m}}(\theta, \lambda) f(\theta, \lambda) \mathrm{d} \mu(\theta, \lambda)
$$

realizes the projection of a signal $f(\theta, \lambda)$ on $S^2$ onto the spherical harmonics basis. The SHT generalizes the Fourier transform on the sphere. Conversely, a truncated series expansion of a function $f$ can be written in terms of spherical harmonics as

$$
f (\theta, \lambda) = \sum_{m=-M}^{M} \exp(im\lambda) \sum_{l=|m|}^{M} \hat f_l^m  P_l^m (\cos \theta),
$$

where $\hat{f}_l^m$ are the expansion coefficients of degree $l$ and order $m$, and $P_l^m$ here includes the normalization factor of $Y_l^m$.

The implementation of the SHT follows the algorithm presented in [3], which tends to outperform algorithms with better asymptotic scaling for most practical purposes; the vector SHT follows [4]. A direct spherical harmonic transform can be accomplished by a Fourier transform

$$
\hat f^m(\theta) = \frac{1}{2 \pi} \int_{0}^{2\pi} f(\theta, \lambda) \exp(-im\lambda) \mathrm{d} \lambda
$$

in longitude and a Legendre transform

$$
\hat f_l^m = \frac{1}{2} \int^{\pi}_0 \hat f^{m} (\theta) P_l^m (\cos \theta) \sin \theta \mathrm{d} \theta
$$

in latitude.

### Discrete Legendre transform

The second integral, which computes the projection onto the Legendre polynomials is realized with quadrature. On the Gaussian grid, we use Gaussian quadrature in the $\cos \theta$ domain. The integral

$$
\hat f_l^m = \frac{1}{2} \int_{-1}^1 \hat{f}^m(\arccos x) P_l^m (x) \mathrm{d} x
$$

is obtained with the substitution $x = \cos \theta$ and then approximated by the sum

$$
\hat f_l^m = \sum_{j=1}^{N_\theta}  \hat{f}^m(\arccos x_j) P_l^m(x_j) w_j.
$$

Here, $x_j \in [-1,1]$ are the quadrature nodes with the respective quadrature weights $w_j$.

### Discrete-continuous convolutions on the sphere

torch-harmonics provides the discrete-continuous (DISCO) convolutions of [5] on the sphere. They are used in localized neural operators [2] to generalize convolutions to structured and unstructured meshes on the sphere.

### Spherical (neighborhood) attention

torch-harmonics implements attention on the sphere [6]. The use of quadrature rules makes the resulting operations approximately equivariant and equivariant in the continuous limit. Moreover, neighborhood attention is correctly generalized onto the sphere by using the geodesic distance to determine the size of the neighborhood.

## Benchmarks

The `benchmarks/` directory contains a performance benchmark suite covering SHT, DISCO
convolution, and spherical attention across resolutions, dtypes, and channel counts.

```bash
# run full suite on current GPU
python benchmarks/run.py

# filter by name or tag
python benchmarks/run.py --name disco
python benchmarks/run.py --tags attention neighborhood

# save a baseline, then compare after a change
python benchmarks/run.py --save-csv before.csv
python benchmarks/run.py --reference-csv before.csv
```

The distributed layers have their own runner, launched on every rank. One launch measures
one polar x azimuth decomposition, each entry in every communication mode it has (for the
SHTs and the spectral convolution, `polar_exchange="reduce-scatter"` and `"transpose"`), and
reports the slowest rank's time and the memory per rank; `--update` merges the rows of
further decompositions into the same CSV:

```bash
torchrun --nproc_per_node=8 benchmarks/run_distributed.py --grid_size_polar 8 --save-csv dist.csv
torchrun --nproc_per_node=8 benchmarks/run_distributed.py --grid_size_polar 4 --grid_size_azimuth 2 --save-csv dist.csv --update
```

Under Slurm, `srun` launches the ranks directly, on one node or several; the first node of
the job is the rendezvous unless `MASTER_ADDR` is set:

```bash
srun -N 2 --ntasks-per-node=4 --gpus-per-node=4 python benchmarks/run_distributed.py --grid_size_polar 8 --save-csv dist.csv
```

See [CONTRIBUTING.md](CONTRIBUTING.md#running-benchmarks) for the full workflow expected
in performance-related PRs.

## Examples and reproducibility

The `examples` folder contains training scripts for three distinct tasks:

* [solution of the shallow water equations on the rotating sphere](./examples/shallow_water_equations/train.py)
* [depth estimation on the sphere](./examples/depth/train.py)
* [semantic segmentation on the sphere](./examples/segmentation/train.py)

Each script runs with `python train.py`; `--help` lists its options.

[`examples/distributed/train_distributed.py`](./examples/distributed/train_distributed.py) trains a small model on 8 ranks, a 2 x 2 process grid with data parallelism over two replicas; launch it with `torchrun --nproc_per_node=8`. The [distributed training guide](https://nvidia.github.io/torch-harmonics/guide/distributed_training.html) explains it step by step.

## Remarks on automatic mixed precision (AMP) support

The layers run under `torch.autocast` in `float16` and `bfloat16`. The SHTs keep their Legendre contraction in the low precision, and run the FFT in `float32` where they have to: for `bfloat16`, which has no complex type, and for `float16` on HEALPix. On a regular grid, `float16` FFTs run in `float16`, where cuFFT takes only lengths that are powers of two: an SHT on a grid whose `nlon` is not one fails under `float16` autocast. Run it in `float32` with autocast disabled:

```python
import torch
import torch_harmonics as th

grid = th.EquiangularGrid(nlat=361, nlon=720)      # nlon is not a power of two
sht = th.RealSHT(grid).cuda()
proj = torch.nn.Linear(720, 720).cuda()
x = torch.randn(4, 361, 720, device="cuda")

with torch.autocast(device_type="cuda", dtype=torch.float16):
    y = proj(x)                                    # float16 under autocast
    with torch.autocast(device_type="cuda", enabled=False):
        coeffs = sht(y.float())                    # the transform in float32
```

The [SHT guide](https://nvidia.github.io/torch-harmonics/guide/spherical_harmonic_transforms.html#sht-precision) lists the precision of each step for every case. `SpectralConvS2` and `DistributedSpectralConvS2` always run their SHTs in at least `float32`, and only the spectral bias and channel mixing follow autocast.

The layers also run in `float64`, which keeps their precomputed tables in double precision, except `DistributedNeighborhoodAttentionS2` on regular grids, whose CUDA kernels compute in `float32`.

## Contributors

[Boris Bonev](https://bonevbs.github.io) (bbonev@nvidia.com), [Thorsten Kurth](https://github.com/azrael417) (tkurth@nvidia.com), [Max Rietmann](https://github.com/rietmann-nv), [Mauro Bisson](https://scholar.google.com/citations?hl=en&user=f0JE-0gAAAAJ), [Andrea Paris](https://github.com/apaaris), [Alberto Carpentieri](https://github.com/albertocarpentieri), [Massimiliano Fatica](https://scholar.google.com/citations?user=Deaq4uUAAAAJ&hl=en), [Nikola Kovachki](https://kovachki.github.io), [Jean Kossaifi](http://jeankossaifi.com), [Christian Hundt](https://github.com/gravitino)

## Cite us

If you use `torch-harmonics` in your work, please cite the paper describing the library [7]:

```bibtex
@misc{kurth2026library,
      title={A library for differentiable signal processing and machine learning on the sphere},
      author={Thorsten Kurth and Max Rietmann and Mauro Bisson and Andrea Paris and Alberto Carpentieri and Jean Kossaifi and Anima Anandkumar and Christian Hundt and Boris Bonev},
      year={2026},
      eprint={2609.39737},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.39737}
}
```

If you use the spherical neural operators or spherical attention, please also cite the papers introducing them: Spherical Fourier Neural Operators [1], localized neural operators with discrete-continuous convolutions [2], and attention on the sphere [6]:

```bibtex
@misc{bonev2023spherical,
      title={Spherical Fourier Neural Operators: Learning Stable Dynamics on the Sphere},
      author={Boris Bonev and Thorsten Kurth and Christian Hundt and Jaideep Pathak and Maximilian Baust and Karthik Kashinath and Anima Anandkumar},
      year={2023},
      eprint={2306.03838},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}

@misc{liuschiaffini2024neural,
      title={Neural Operators with Localized Integral and Differential Kernels},
      author={Miguel Liu-Schiaffini and Julius Berner and Boris Bonev and Thorsten Kurth and Kamyar Azizzadenesheli and Anima Anandkumar},
      year={2024},
      eprint={2402.16845},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}

@misc{bonev2025attention,
      title={Attention on the Sphere},
      author={Boris Bonev and Max Rietmann and Andrea Paris and Alberto Carpentieri and Thorsten Kurth},
      year={2025},
      eprint={2505.11157},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}
```

## References

<a id="1">[1]</a>
Bonev B., Kurth T., Hundt C., Pathak, J., Baust M., Kashinath K., Anandkumar A.;
Spherical Fourier Neural Operators: Learning Stable Dynamics on the Sphere;
International Conference on Machine Learning, 2023. [arxiv link](https://arxiv.org/abs/2306.03838)

<a id="2">[2]</a>
Liu-Schiaffini M., Berner J., Bonev B., Kurth T., Azizzadenesheli K., Anandkumar A.;
Neural Operators with Localized Integral and Differential Kernels;
International Conference on Machine Learning, 2024. [arxiv link](https://arxiv.org/abs/2402.16845)

<a id="3">[3]</a>
Schaeffer N.;
Efficient spherical harmonic transforms aimed at pseudospectral numerical simulations;
G3: Geochemistry, Geophysics, Geosystems, 2013.

<a id="4">[4]</a>
Wang B., Wang L., Xie Z.;
Accurate calculation of spherical and vector spherical harmonic expansions via spectral element grids;
Adv Comput Math, 2018.

<a id="5">[5]</a>
Ocampo, Price, McEwen, Scalable and equivariant spherical CNNs by discrete-continuous (DISCO) convolutions, ICLR (2023), arXiv:2209.13603

<a id="6">[6]</a>
Bonev B., Rietmann M., Paris A., Carpentieri A., Kurth T.; Attention on the Sphere; [arxiv link](https://arxiv.org/abs/2505.11157)

<a id="7">[7]</a>
Kurth T., Rietmann M., Bisson M., Paris A., Carpentieri A., Kossaifi J., Anandkumar A., Hundt C., Bonev B.;
A library for differentiable signal processing and machine learning on the sphere;
arXiv preprint, 2026. [arxiv link](https://arxiv.org/abs/2609.39737)

<a id="8">[8]</a>
Gorski K. M., Hivon E., Banday A. J., Wandelt B. D., Hansen F. K., Reinecke M., Bartelmann M.;
HEALPix: A Framework for High-Resolution Discretization and Fast Analysis of Data Distributed on the Sphere;
The Astrophysical Journal, 622:759-771, 2005.
