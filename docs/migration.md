<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The torch-harmonics Authors. All rights reserved.

SPDX-License-Identifier: BSD-3-Clause
-->

(migration)=

# Migrating from 0.9 to 1.0

Version 1.0 changes how almost every layer is constructed, and changes the results of
some layers whose code calls them exactly as before. This page lists what you have to
change in code that ran on torch-harmonics 0.9.x, and what to check in results and
checkpoints. The [Changelog](https://github.com/NVIDIA/torch-harmonics/blob/main/Changelog.md)
has every change in detail.

Two kinds of changes need attention:

- **Errors at construction.** Calls in the 0.9 style raise, mostly a `TypeError` that
  names the replacement. These are the easy ones: the code tells you what to write.
- **Silently different results.** Some defaults changed, so a model built with the same
  arguments computes something slightly different, and a checkpoint may load but no
  longer reproduce its results. These are listed in
  [Results that change](#results-that-change), and are the ones to read carefully.

## Grids instead of resolutions

Every layer takes a grid descriptor instead of a resolution and a grid name. A
descriptor carries the resolution, the node positions and the quadrature weights, and
layers that map between grids take `grid_in` and `grid_out`, which come first:

| 0.9                                                                                                   | 1.0                                                                      |
| ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `RealSHT(nlat, nlon, grid="legendre-gauss")`                                                          | `RealSHT(th.as_grid("legendre-gauss", nlat=nlat, nlon=nlon))`            |
| `QuadratureS2((nlat, nlon), grid="equiangular")`                                                      | `QuadratureS2(th.as_grid("equiangular", nlat=nlat, nlon=nlon))`          |
| `ResampleS2(nlat_in, nlon_in, nlat_out, nlon_out, grid_in=..., grid_out=...)`                         | `ResampleS2(grid_in, grid_out)`                                          |
| `SpectralConvS2(in_shape, out_shape, c_in, c_out, grid_in=..., grid_out=...)`                         | `SpectralConvS2(grid_in, grid_out, c_in, c_out)`                         |
| `DiscreteContinuousConvS2(c_in, c_out, in_shape, out_shape, kernel_shape, grid_in=..., grid_out=...)` | `DiscreteContinuousConvS2(grid_in, grid_out, c_in, c_out, kernel_shape)` |
| `AttentionS2(c_in, num_heads, in_shape, out_shape, grid_in=..., grid_out=...)`                        | `AttentionS2(grid_in, grid_out, c_in, num_heads)`                        |
| `NeighborhoodAttentionS2(c_in, in_shape, out_shape, grid_in=..., grid_out=...)`                       | `NeighborhoodAttentionS2(grid_in, grid_out, c_in)`                       |
| `GaussianRandomFieldS2(nlat, grid=...)` (with `nlon = 2 * nlat`)                                      | `GaussianRandomFieldS2(th.as_grid(..., nlat=nlat, nlon=2 * nlat))`       |

The distributed layers change the same way, and take the *global* grid. A grid can be
built by name, as above, which is convenient when the name comes from a configuration,
or from its class:

```python
import torch_harmonics as th

grid = th.as_grid("equiangular", nlat=181, nlon=360)
grid = th.EquiangularGrid(nlat=181, nlon=360)   # the same grid
sht = th.RealSHT(grid)
```

Also renamed:

- The grid name `"equiangular-trapezoidal"` is `"trapezoidal"` (`th.TrapezoidalGrid`).
- `lats_in` / `lats_out` are `colats_in` / `colats_out` (`ResampleS2`,
  `DistributedResampleS2`, `latitude_support_band`, `compute_polar_halo_radius`).
- `QuadratureS2` moved from `torch_harmonics.quadrature` to
  `torch_harmonics.integration`; `th.QuadratureS2` works as before.
- `AttentionS2.log_quad_weights` is `log_point_weights`, and
  `NeighborhoodAttentionS2.quad_weights` became the backend buffer `ring_weights`.
- `GaussianRandomFieldS2`, `SpectralConvS2` and the distributed spectral convolution no
  longer have `nlat`/`nlon` attributes: use `grid.shape`, or `grid_in.shape` and
  `grid_out.shape`.

The {doc}`grids guide <guide/grids>` describes the descriptors, the grid types, HEALPix
and volumetric grids, none of which 0.9 had.

## Spherical harmonic transforms

The SHTs take the grid and then the spectral bounds, and `norm` and `csphase` are
keyword-only:

```python
# 0.9
sht = RealSHT(nlat, nlon, lmax, mmax, "legendre-gauss", "ortho")

# 1.0
grid = th.as_grid("legendre-gauss", nlat=nlat, nlon=nlon)
sht = th.RealSHT(grid, lmax, mmax, norm="ortho")
```

- `lmax` and `mmax` are independent, non-inclusive bounds, and an optional third one,
  `lmmax`, keeps only `l - m < lmmax`, for trapezoidal, rhomboidal and pentagonal
  truncations. Given only `mmax`, `lmax = mmax`; given only `lmax`, `mmax = lmax`.
- `norm` must be `"ortho"`, `"schmidt"`, or `"unnorm"` (also called `"four-pi"`). Any other
  value, which in 0.9 silently acted as `"unnorm"`, raises a `ValueError`.
- `truncate_sht(grid, ...)` returns a `SpectralGrid` with `lmax`, `mmax` and `lmmax`
  instead of a tuple, and the transforms expose their domains as `grid_in` and
  `grid_out`.

## Results that change

These do not raise: code runs as before, and gives different results. Check each one
that applies to you.

**The default `theta_cutoff` of DISCO convolutions and neighborhood attention.** It is
one node spacing of the grid, `grid.max_node_spacing`: the larger of the spacing between
rings and the spacing along a ring. 0.9.3 and 0.9.4 took only the spacing between rings,
and earlier releases `pi / (nlat - 1)`. The 1.0 default is therefore larger where the
rings are sparser along longitude than across latitude: for example on Gauss grids with
`nlon = 2 * nlat` (by about 1%), and on equiangular grids with `nlon` below about
`2 * (nlat - 1)`.
Neighborhood attention also takes the default from the grid with fewer points, where 0.9
took it from the direction of the mapping, which changes, for example, a latitude-only
upsampling. To keep a 0.9.3 or 0.9.4 model's operator, pass the cutoff it used
explicitly:

```python
from torch_harmonics.quadrature import compute_theta_cutoff

# the 0.9.3/0.9.4 default: the latitude spacing of the output grid
# (of the input grid for the transpose convolution)
theta_cutoff = compute_theta_cutoff(grid_out.nlat, grid=grid_out.grid_type)
conv = th.DiscreteContinuousConvS2(grid_in, grid_out, c_in, c_out, kernel_shape, theta_cutoff=theta_cutoff)

print(th.truncate_support(grid_out))   # the 1.0 default, to compare
```

**The DISCO filter normalizations.** The piecewise-linear basis no longer counts points
on the edge of a hat, where it is zero, as support, which changes
`basis_norm_mode="support"` and `"modal"` with that basis. The `"geometric"` mode divides
by the area fraction of the spherical cap, which halves its term where the old
denominator was above the minimum scale. The other modes and bases are unchanged.

**The default SHT truncation on grids with an even `nlon`.** The highest order is
`(nlon + 1) // 2 - 1`: the Nyquist order `nlon / 2`, whose coefficient a real field on
the grid cannot determine, is no longer kept by default. Grids with `nlon = 2 * nlat` are
unaffected; a 64x64 Gauss grid truncates to `(32, 32)` instead of `(33, 33)`.
`SpectralConvS2` takes its `lmax` from this default, and its weights have an `lmax` axis, so
on such a grid a 0.9 checkpoint no longer loads; pass the old bounds, here
`lmax=33, mmax=33`, to keep them.

**SHT analysis with explicit bounds above the native ones.** On equiangular and Fejér-1
grids, an `lmax` above `grid.max_exact_degree` now uses folded projection weights when
`lmax <= grid.max_recoverable_degree` and `mmax <= grid.max_azimuthal_order`; otherwise the
transform keeps direct quadrature, as 0.9 did. Where folded analysis applies, 0.9 used
direct quadrature: the coefficients keep the same shape and are more accurate, but they
differ. For example, an equiangular 73x144 grid with `lmax = mmax = 72` is folded, its
native bound being 37, while a 129x64 grid with `lmax = 70, mmax = 33` is not, since
`mmax` includes the Nyquist order.

**`GaussianRandomFieldS2`.** Its samples are isotropic: in 0.9 the orders `m > 0` carried
twice the power of `m = 0`, so the variance depended on the latitude. And `sigma` is the
pointwise standard deviation, by default 1, whatever `alpha`, `tau`, `radius` and the
truncation; `sigma=None` is gone. Samples for a given seed change, in shape and in scale.
See the class documentation for what each parameter does.

**The example models** default to the `"harmonic"` filter basis, and their spectral
blocks use the library's `SpectralConvS2`; see [Examples](#examples).

**`QuadratureS2` in float64** integrates with float64 weights, where 0.9 rounded them to
float32. Results in float32 are unchanged.

## Removed

- The filter basis `"morlet"`: use `"harmonic"`, its L2-normalized form. The layers no
  longer offer the unnormalized basis.
- The `basis_norm_mode` names `"individual"` and `"area ratio"`: use `"nodal"` and
  `"geometric"`, which they were aliases of.
- `torch_harmonics.legendre.clm`, which nothing used.

The aliases raise a `ValueError` that names the replacement.

## Attention

- A key bias, `k_bias`, exists only with `use_qknorm=True`. Without qk-norm it shifted
  every score of a query alike, which the softmax removes, so it never changed the output.
  Checkpoints load with `strict=True` and give the same results, but an optimizer state
  saved with the old parameter list no longer matches.
- Key and value must have the query's batch size. A batch of one was broadcast by some
  code paths in 0.9 and not by others; expand shared keys and values instead.
- `scale` must be a positive, finite number or a 0-dimensional tensor, trained when it is
  an `nn.Parameter`.

## Distributed

- {func}`~torch_harmonics.distributed.init` sets up a spatial process group spanning the
  polar and azimuth groups, and is therefore a collective over the default group: call it
  on every rank, including the ranks of other replicas, and with NCCL after
  `torch.cuda.set_device`. A group passed as `None` means that axis is not split.
  `finalize` destroys only the groups it created or was given, never the default group.
- `DistributedDiscreteContinuousConvTransposeS2` takes a `polar_mode`, by default
  `"halo-exchange"`, which needs the support to stay within the neighbouring polar ranks
  and raises otherwise; `polar_mode="reduce-scatter"` serves any cutoff.
  `DistributedDiscreteContinuousConvS2.r_lat` is gone.
- `polar_halo_exchange` and `polar_halo_reduce` take a `PolarHaloPlan` instead of a
  radius: `PolarHaloPlan.symmetric(r_lat, rank, size)` is the 0.9 behaviour.
- `DistributedNeighborhoodAttentionS2` raises on `optimized_kernel=False` instead of
  ignoring it. On a pair of regular grids it runs on CUDA only and refuses float64, as its
  kernels compute in float32; on HEALPix it runs anywhere.

The {doc}`distributed guide <guide/distributed>` covers the new options, `polar_exchange`,
`polar_mode` and `kv_exchange`, and the distributed layers 0.9 did not have.

## Examples

The models, solvers, datasets, losses and metrics in `torch_harmonics.examples` follow
the library:

- They take grid descriptors: `grid` for the data, and `grid_internal` (or
  `grids_internal`, one per stage, for `SphericalUNet` and `SphericalSegformer`) instead of
  `img_size` and `scale_factor`.
- `PdeDataset` is `ShallowWaterDataset`, without its `pde` argument.
- `SphericalFourierNeuralOperator` and `LocalSphericalNeuralOperator` use the library's
  `SpectralConvS2`, whose weights are `(groups, in, out, lmax)` instead of
  `(out, in, lmax)`. Their checkpoints do not load; outputs agree with the old models when
  the weights are carried over by hand.
- The models default to the `"harmonic"` filter basis.
- The Ginzburg–Landau solver holds separate spectra for the real and imaginary fields;
  initialize it with `SphereSolver.grid2spec` on a complex field or
  `SphereSolver.randspec(complex_field=True)`.
- `ShallowWaterSolver` and `SphereSolver` run in the precision of their state, and
  `random_initial_condition` and `galewsky_initial_condition` return the default dtype
  unless given a `dtype`.

## Internals

These matter only to code that reached below the layers:

- Precomputed tables, such as the Legendre tables of the SHTs and the DISCO and attention
  sparsity patterns, are shared between identical layers and are read-only: writing into
  one in place changes it for every layer sharing it. The precompute routines return the
  shared table, and lose `cache_info` and `cache_clear`.
- The SHTs store their Legendre tables in blocks (`weights_0`, `weights_1`, ...);
  `weights`, `pct` and `dpct` are read-only properties that assemble the dense table.
- The compiled DISCO and attention operators take their sparsity patterns in arc form,
  and `disco_helpers.preprocess_psi`, `disco_helpers.pack_psi_dense` and
  `split_csr_rows` are removed.
- The attention modules are split into `attention.global_attention` and
  `attention.neighborhood_attention`, and their distributed counterparts likewise.
  Imports are unchanged, but a model saved whole with `torch.save(model)` does not load;
  a `state_dict` does.

## Checkpoints

| Checkpoint of                                                            | Loads?                                                                       | Same results?                                                                                                         |
| ------------------------------------------------------------------------ | ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `RealSHT`, `ResampleS2`, `QuadratureS2` and the other transforms         | yes                                                                          | yes, apart from the default truncation on even `nlon`, folded analysis above the native bound, and float64 quadrature |
| `SpectralConvS2` (`operator_type="complex-degree"`, the default)         | yes, unless the default truncation changed: then pass the old `lmax`, `mmax` | yes, with the old bounds                                                                                              |
| `DiscreteContinuousConvS2` / `...TransposeS2`                            | yes                                                                          | if `theta_cutoff` was explicit and the normalization is not affected, see above                                       |
| `AttentionS2`, `NeighborhoodAttentionS2`                                 | yes                                                                          | yes, with the default `theta_cutoff` caveat for neighborhood attention; optimizer states do not match                 |
| `GaussianRandomFieldS2`                                                  | yes                                                                          | no: rebuild the layer instead of loading its `sqrt_eig` buffer                                                        |
| example `SphericalFourierNeuralOperator`, `LocalSphericalNeuralOperator` | no                                                                           | retrain, or carry the weights over by hand                                                                            |
| any model saved whole with `torch.save(model)`                           | maybe                                                                        | save and load `state_dict`s instead                                                                                   |
