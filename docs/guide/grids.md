# Grids

Layers that operate on sampled fields take a *spatial grid descriptor*: a small,
immutable object that says where the sample points sit on the sphere and which
quadrature weights go with them. The SHTs also expose the spectral coefficient
domain at their input or output through a `SpectralGrid`.

The {doc}`grid descriptors tutorial <../tutorials/grid_descriptors>` walks
through building descriptors, what they know, and how layers use them.

## Building a grid

Build a grid by name with `as_grid`, passing the parameters that grid type takes
by keyword:

```python
import torch_harmonics as th

grid = th.as_grid("legendre-gauss", nlat=128, nlon=256)
sht = th.RealSHT(grid)

th.grid_types()                   # ('equiangular', 'fejer1', 'legendre-gauss', 'lobatto', 'trapezoidal', 'healpix')
th.grid_params("healpix")         # ('nside',)
```

The grid classes can also be instantiated directly, e.g.
`th.LegendreGaussGrid(nlat=128, nlon=256)` or `th.HealpixGrid(nside=64)`.
Parameters are checked against the grid type, so passing `nside` to an
equiangular grid raises instead of being ignored.

## Available grids

| grid type          | class               | parameters    | nodes                                                      | poles | spherical harmonic transform |
| ------------------ | ------------------- | ------------- | ---------------------------------------------------------- | ----- | ---------------------------- |
| `"equiangular"`    | `EquiangularGrid`   | `nlat`,`nlon` | equispaced in colatitude                                   | yes   | yes                          |
| `"fejer1"`         | `Fejer1Grid`        | `nlat`,`nlon` | equispaced half a ring from each pole                      | no    | yes                          |
| `"legendre-gauss"` | `LegendreGaussGrid` | `nlat`,`nlon` | Gauss-Legendre nodes                                       | no    | yes                          |
| `"lobatto"`        | `LobattoGrid`       | `nlat`,`nlon` | Gauss-Lobatto nodes                                        | yes   | yes                          |
| `"trapezoidal"`    | `TrapezoidalGrid`   | `nlat`,`nlon` | equispaced in `cos(colatitude)`                            | yes   | only at low truncation       |
| `"healpix"`        | `HealpixGrid`       | `nside`       | `12 * nside**2` equal-area pixels on `4 * nside - 1` rings | no    | yes; analysis approximate    |

The first five are latitude-longitude grids: `nlat` latitude rings with `nlon`
equispaced longitudes each. They differ only in where the rings sit and in the
quadrature rule that goes with them. All layers accept them.

**Equiangular.** Rings equally spaced in colatitude, including both poles, with
Clenshaw-Curtis quadrature. Regular latitude-longitude reanalysis fields, such
as ERA5 at 0.25 degrees (`nlat=721, nlon=1440`), use this layout. The native
SHT latitude bound is `grid.max_exact_degree = (nlat + 1) // 2`. Explicitly
higher bounds use folded analysis when the degree and order limits below are
satisfied.

**Fejér-1.** Rings are equally spaced in colatitude at
`theta[j] = pi * (j + 0.5) / nlat`, so neither pole is sampled. Fejér's first
quadrature rule integrates polynomials through degree `nlat - 1` for even
`nlat` and `nlat` for odd `nlat`. Ordinary direct SHT analysis therefore uses
the exclusive native bound `grid.max_exact_degree = (nlat + 1) // 2` (T89 on a
180-ring grid).

**Legendre-Gauss.** Rings at the Gauss-Legendre nodes, which exclude the poles.
The quadrature is exact up to degree `2 * nlat - 1`, the best achievable with
`nlat` rings, so it supports the highest truncation, `lmax = nlat`. This is the
regular Gaussian grid used by spectral weather models.

**Lobatto.** Rings at the Gauss-Lobatto nodes, which include both poles. Exact up
to degree `2 * nlat - 3`, with default `lmax = nlat - 1`. The rings cluster
toward the equator, so the polar spacing is coarser than on an equiangular grid
with the same `nlat`.

**Trapezoidal.** Rings equally spaced in `cos(colatitude)`, which cuts the
sphere into bands of equal area, with the trapezoidal rule. The rule converges
only algebraically, so an SHT on this grid is accurate only at a truncation far
below the default; pass a small `lmax` explicitly. It works well for quadrature
and the localized operators. This grid was called `"equiangular-trapezoidal"`
before v1.0.0.

**HEALPix.** The HEALPix pixelization in RING order: equal-area pixels on rings
whose length grows from 4 at the poles to `4 * nside` at the equator. Its
quadrature integrates only constants exactly, so no SHT on it is exact in
analysis. The scalar and vector SHTs accept it all the same: synthesis is exact,
and analysis is approximate, refined by Jacobi iteration (see "SHT on HEALPix"
below). Every other layer accepts it as well, and so does every distributed
layer, with the grid decomposed along latitude only: more than one azimuth rank is
rejected (see "HEALPix" in the distributed guide). `HealpixGrid.from_level(k)`
builds the grid with `nside = 2**k`.

## Spherical harmonic truncation

An SHT keeps the modes with degree `l < lmax` and order `m < mmax` (and
`l - m < lmmax` when given); all three bounds are exclusive. The grid determines
how far each bound can go:

| grid type          | `max_exact_degree` (default `lmax`) | `max_recoverable_degree` | `max_azimuthal_order` | forward SHT above `max_recoverable_degree` |
| ------------------ | ----------------------------------- | ------------------------ | --------------------- | ------------------------------------------ |
| `"equiangular"`    | `(nlat + 1) // 2`                   | `nlat - 1`               | `(nlon + 1) // 2`     | warns                                      |
| `"fejer1"`         | `(nlat + 1) // 2`                   | `nlat`                   | `(nlon + 1) // 2`     | warns                                      |
| `"legendre-gauss"` | `nlat`                              | `nlat`                   | `(nlon + 1) // 2`     | raises `ValueError`                        |
| `"lobatto"`        | `nlat - 1`                          | `nlat - 1`               | `(nlon + 1) // 2`     | raises `ValueError`                        |
| `"trapezoidal"`    | `(nlat + 1) // 2`                   | `(nlat + 1) // 2`        | `(nlon + 1) // 2`     | warns (any SHT on this grid warns)         |
| `"healpix"`        | none; default `lmax` is `2 * nside` | `3 * nside`              | `3 * nside`           | warns                                      |

- `max_exact_degree` is the degree up to which the latitude quadrature keeps
  the associated Legendre functions discretely orthogonal.
- `max_recoverable_degree` is the largest `lmax` a forward SHT accepts. It
  equals `max_exact_degree` except on equiangular and Fejér-1 grids, where
  folded analysis (below) recovers degrees beyond the direct quadrature.
- `max_azimuthal_order` depends only on the longitude sampling. For even
  `nlon` it excludes the Nyquist order `nlon / 2`: its sine component is zero at
  every longitude, so the complex coefficient cannot be recovered.
- HEALPix has no exact quadrature, so its default comes from `default_sht_degree`
  instead, `2 * nside`, where its approximate analysis is well conditioned (see
  "SHT on HEALPix" below). Its rings differ in length, so its order bound is
  not a ring's Nyquist limit: orders beyond a ring's limit are aliased on that
  ring and recovered from the rings jointly, up to the same `3 * nside` as the
  degree.

`th.truncate_sht(grid, lmax, mmax, lmmax)` resolves the bounds, and the SHTs use
it:

| arguments             | resolved bounds                                                                        |
| --------------------- | -------------------------------------------------------------------------------------- |
| none, or only `lmmax` | triangular: `lmax = mmax = min(default_sht_degree, max_azimuthal_order)`               |
| only `mmax`           | `lmax = mmax`                                                                          |
| only `lmax`           | `mmax = lmax`; raises if that exceeds `max_azimuthal_order`, so pass `mmax` explicitly |
| `lmax` and `mmax`     | kept as given, also beyond the grid limits; `mmax > lmax` raises                       |

Explicit bounds beyond the grid limits act differently on degrees and orders.
The inverse SHT synthesizes any degree, e.g. to upsample in latitude, while the
forward SHT stops at `max_recoverable_degree`. Orders are limited by the
longitude sampling in both directions: orders above `nlon // 2` come out of the
forward SHT as zeros and are ignored by the inverse SHT, and for even `nlon` the
order `nlon / 2` keeps only its real part.

The defaults for a few grids:

```python
th.truncate_sht(th.as_grid("legendre-gauss", nlat=128, nlon=256))   # SpectralGrid(lmax=128, mmax=128, lmmax=None, onesided=True)
th.truncate_sht(th.as_grid("equiangular", nlat=721, nlon=1440))    # SpectralGrid(lmax=361, mmax=361, lmmax=None, onesided=True)
th.truncate_sht(th.as_grid("legendre-gauss", nlat=64, nlon=64))     # SpectralGrid(lmax=32, mmax=32, lmmax=None, onesided=True): longitude binds
```

### Table storage

The SHTs store their Legendre tables in blocks of orders. A block of orders
`[ms, me)` holds only the degrees those orders have, `ms <= l < lmax`, or
`l < me - 1 + lmmax` with a band limit, so the triangle `l < m` that a dense
`(mmax, lmax, nlat)` table fills with zeros is never stored, and the forward
and inverse transforms contract one block at a time. For a triangular
truncation that roughly halves both the tables and the Legendre contraction:
on a 721 by 1440 equiangular grid with `lmax=mmax=720`, a float32 table
shrinks from 1.4 GiB to 0.73 GiB.

`block_size` sets the number of orders per block, and `None` keeps one dense
table. Smaller blocks store less but contract in more, smaller matrix products.
The default is the environment variable `TORCH_HARMONICS_SHT_BLOCK_SIZE`
(an integer, or `none`) if it is set, else 32; an explicit argument wins.

```python
sht_b64 = th.RealSHT(grid, block_size=64)      # blocks of 64 orders
sht_dense = th.RealSHT(grid, block_size=None)  # None: one dense table
```

Identical transforms share their tables only when their block sizes agree. A
block size of at least `mmax` is a single block, the dense table, and shares
it with `block_size=None`. The distributed transforms cut their blocks at the
same global multiples of `block_size`, so a rank holds the serial blocks of its
orders. `weights`, `pct` and `dpct` assemble the dense table on access, for
inspection. HEALPix transforms store their tables in the same blocks.

## SHT on HEALPix

`RealSHT`, `InverseRealSHT`, `RealVectorSHT` and `InverseRealVectorSHT` accept a
`HealpixGrid`. Fields are flat, `(..., npoints)` in RING order (`(..., 2, npoints)` for a
vector field), and coefficients have the usual `(..., lmax, mmax)` layout:

```python
grid = th.HealpixGrid(nside=64)
sht = th.RealSHT(grid, iter=3)    # lmax = mmax = 128
isht = th.InverseRealSHT(grid)
coeffs = sht(x)                   # x: (..., 49152)
```

Each ring is Fourier transformed at its own length and phase offset. Orders beyond a
ring's Nyquist limit are aliased, not dropped: the polar rings carry as few as 4
pixels, far fewer than the transform has orders.

Synthesis is exact. Analysis is approximate, because no quadrature on HEALPix makes the
spherical harmonics discretely orthogonal. It uses ring weights
(`th.healpix.healpix_ring_weights`): the smallest correction to the equal-area weights
that integrates every zonal harmonic below degree `3 * nside` exactly, computed at
construction rather than shipped as data. Most of the remaining error is in the orders
`m > 0`, which no choice of weights corrects. Jacobi iteration does: `iter=k` repeats
`a <- a + A(f - S a)`, at the cost of one more synthesis and analysis each. For a field
band-limited to the default `lmax = 2 * nside`, the relative error of the recovered
coefficients is:

| `iter` | relative error |
| ------ | -------------- |
| 0      | ~1e-2          |
| 1      | ~1e-3          |
| 3      | ~1e-6          |

These match healpy's `map2alm(..., iter=k, use_weights=True)`, and the vector SHT
behaves alike. `iter=3` is recommended when precision matters. Up to `lmax = 3 * nside`
the transform is accepted, but analysis degrades quickly above `2 * nside`.

The vector coefficients relate to healpy's spin-1 gradient and curl coefficients
(`map2alm_spin` / `alm2map_spin` with `spin=1`) by `a_E = sqrt(l (l + 1)) * s` and
`a_B = -sqrt(l (l + 1)) * t`, with the field components `(u_theta, u_phi)` as they are.

## Folded high-bandwidth SHT analysis

`RealSHT`, `RealVectorSHT`, `DistributedRealSHT` and
`DistributedRealVectorSHT` support folded high-bandwidth analysis on both
equiangular and Fejér-1 grids when explicit `lmax` exceeds
`grid.max_exact_degree`. The construction interleaves the input rings with
complementary Clenshaw-Curtis nodes from a fine grid with `2*nlat + 1` rings for
F1, then folds the quadrature and interpolation into real Legendre projection
weights, following the doubled-meridian method of {cite}`Reinecke2023`.
DUCC {cite}`DUCC` implements that method as a resampling at run time: its
`analysis_2d` for the `"CC"` and `"F1"` geometries extends each order across
the poles, resamples it onto a Clenshaw-Curtis grid and analyzes there. Here
the same resampling is folded into the projection weights once, at
construction, so every forward call is the usual Legendre contraction on the
native rings. The recovery limits below are DUCC's `maximum_safe_l` for
these geometries.
The exclusive latitude recovery limits are `lmax <= nlat - 1` for equiangular
and `lmax <= nlat` for Fejér-1. Both require `mmax <= (nlon + 1) // 2`.
The order limit excludes the even-longitude Nyquist mode, which cannot recover
a complex coefficient. For example, `lmax=mmax=180` on a 180 by 360 F1 grid
represents degrees and orders through 179. Larger requested dimensions,
including an `mmax` beyond the recovery limit, retain direct
quadrature without clamping `lmax`, `mmax` or `lmmax`; accepted dimensions do
not imply accurate recovery. Independent `lmax`, `mmax` and optional `lmmax`
domains are supported.

Writing the folded latitude operator as $U_m = Q_n + A_m^* Q_c A_m$, analysis
is $P_m^T U_m x_m = W_m^T x_m$ with $W_m = U_m^T P_m$. Here $Q_n$ and $Q_c$
are the fine Clenshaw-Curtis weights on native and complementary rings,
respectively; their roles reverse between CC and F1. Half-grid interpolation
suppresses the unpaired meridional Nyquist cosine in the complementary term.
This makes $U_m$ real and symmetric. Scalar continuation uses $(-1)^m$ and
tangential vector continuation uses $(-1)^{m+1}$. Both derivative components
use the same vector parity. Precomputation runs in float64 degree/order blocks;
modules retain only real, nonpersistent weights and cast them when requested.
Identical transforms share their projection tables rather than each holding a
copy.

This increases construction time while removing meridional FFTs from every
analysis call. Persistent storage remains one scalar projection table or two
vector projection tables, stored in order blocks like every SHT table (see
"Table storage" above). Distributed ranks generate their local global-order
range on the full meridian, then retain their latitude shard. Polar ranks repeat
that initialization work, but forward communication remains the existing two
azimuth redistributions and polar reduce-scatter. There is no latitude gather.

For even `nlon`, an `mmax` above `max_azimuthal_order` includes the Nyquist
order and disables extended analysis for the whole transform. Below, `lmax=70`
is within the latitude recovery limit, but `mmax=33` includes order 32, so the
transform uses direct quadrature; `mmax=32` excludes Nyquist and selects
extended analysis. A lone `lmax=70` raises, since it would imply `mmax=70`:

```python
grid = th.as_grid("equiangular", nlat=129, nlon=64)
direct = th.RealSHT(grid, lmax=70, mmax=33)  # mmax=33 includes the Nyquist order 32
extended = th.RealSHT(grid, lmax=70, mmax=32)
```

```python
grid = th.as_grid("equiangular", nlat=73, nlon=144)
sht = th.RealSHT(grid, lmax=72, mmax=72)
isht = th.InverseRealSHT(grid, lmax=72, mmax=72)
# Degrees and orders through 71; sht.grid_out == th.SpectralGrid(72, 72).
```

The default is `lmax=mmax=37` on the equiangular grid above. On the Fejér-1
grid below, the default is `lmax=mmax=36`:

```python
f1 = th.as_grid("fejer1", nlat=72, nlon=144)
f1_sht = th.RealSHT(f1, lmax=72, mmax=72)  # degrees and orders through 71
```

`max_exact_degree` describes the native direct quadrature limit on both grids.
Analysis within that limit uses the original direct path, and synthesis
continues to evaluate harmonics directly on the requested grid. The extended
analysis paths are intended for float32 and float64. Their constructor
precomputation uses a latitude FFT of length `2 * (nlat - 1)` for equiangular
and `2 * nlat` for F1.

For either grid, folded analysis uses more constructor work and projection
memory than native quadrature, while avoiding meridional resampling during each
forward call. On a 180 by 360 Fejér-1 grid with `lmax=mmax=180`, a float64
scalar projection is about 26 MiB in the default blocks of 32 orders (44.5 MiB as
one dense table) and a vector projection about 52 MiB (89 MiB); temporary
construction memory is block bounded.
Synthesis evaluates Legendre functions directly on the requested grid.

## Field shapes

On a latitude-longitude grid a field has shape `(..., nlat, nlon)`. A HEALPix
field cannot be a rectangle, so it is stored flat, ring after ring, with shape
`(..., npoints)`. `grid.shape` gives the trailing shape in both cases:

```python
ll = th.as_grid("equiangular", nlat=33, nlon=64)
hp = th.HealpixGrid(nside=16)

ll.shape                  # (33, 64)
hp.shape                  # (3072,)
hp.nlon_per_lat           # pixels per ring: 4, 8, 12, ..., 64, ..., 8, 4
hp.lon_offsets            # flat index of the first pixel of each ring
```

To write code that works on any grid, use `grid.shape` as a whole, e.g.
`x.reshape(*batch, *grid.shape)` or `len(grid.shape)`, rather than unpacking it
into `nlat, nlon`.

Rings are always ordered from the north pole southward. `grid.colats` gives the
ring colatitudes in radians and `grid.lats` the geographic latitudes. Two kinds
of quadrature weights are available, and they are not interchangeable:
`grid.quad_weights` has one entry per point and sums to `4*pi`, while
`grid.colat_weights` has one entry per ring and sums to 2.

(volumetric-fields)=

## Volumetric fields

A field in a volume, on a ball, a shell or the space outside a sphere, is sampled on the
same angular grid at every radius: the direct product of a radial grid and a sampling of
the sphere. `SphericalProductGrid(angular, radial)` describes it, with any angular grid,
HEALPix included, and a field on it has shape `(..., nr, *angular.shape)`, the radius
directly in front of the angular axes:

```python
import torch

shells = th.as_radial_grid("legendre-gauss", nr=8, r_inner=1.0, r_outer=2.0)
grid = th.SphericalProductGrid(th.as_grid("legendre-gauss", nlat=32, nlon=64), shells)

grid.shape                # (8, 32, 64)
shells.domain             # "shell"
```

**Radial grids.** The bounds `r_inner` and `r_outer` say which domain a radial grid covers:
a ball (`r_inner = 0`), a shell (both finite), the half-line (`r_inner = 0`,
`r_outer = inf`) or the exterior of a sphere (`r_inner > 0`, `r_outer = inf`). Two rules
are available, `radial_grid_types()` lists them:

- `"legendre-gauss"` (`LegendreGaussRadialGrid`): Gauss nodes on a bounded domain, exact
  for polynomials in `r` of degree `2 nr - 1`. Neither bound is a node.
- `"geometric"` (`GeometricRadialGrid`): nodes between `r_min` and `r_max` whose distances
  from the inner boundary, `r - r_inner`, are in geometric progression, so they crowd
  towards it; for unbounded domains: a few dozen nodes cover several decades. It integrates only over `[r_min, r_max]`, so these should span
  the radii the field lives on.

The radial rules have a registry of their own: `as_radial_grid("legendre-gauss", ...)` is
the radial rule, `as_grid("legendre-gauss", ...)` the angular grid.

**Layers.** Every layer on the sphere accepts a product grid in place of its angular grid
and acts on each shell alike, with the radius as one more batch axis: an SHT transforms
every shell, a DISCO convolution or an attention layer applies the same weights on every
shell. A layer with an input and an output grid needs both on the same radial grid, and
refuses otherwise, since it cannot change the radial sampling. The only layer that
rejects a product grid is `GaussianRandomFieldS2`.

```python
x = torch.randn(4, 3, *grid.shape)               # (batch, channels, nr, nlat, nlon)

th.RealSHT(grid)(x).shape                         # (4, 3, 8, 32, 32): every shell transformed
conv = th.DiscreteContinuousConvS2(grid, grid, in_channels=3, out_channels=5, kernel_shape=3)
conv(x).shape                                     # (4, 5, 8, 32, 64)
```

A vector field on a product grid has its component axis in front of the radius,
`(..., 2, nr, *angular.shape)`. Coupling the shells, a radial derivative or a radial
transform for instance, is up to the model: the layers on the sphere never mix radii. The
radial Poisson solver of the examples, `torch_harmonics.examples.RadialPoissonSolver`, and
its tutorial `poisson_equation.ipynb` show one way.

**Integrals.** `QuadratureS2` on a product grid integrates every shell over the sphere and
returns one value per radius, `(..., nr)`. `QuadratureVolume` integrates over the volume,
with the weights `grid.quad_weights`, which are the radial weights times `r**2` times the
angular weights:

```python
th.QuadratureS2(grid)(x).shape                    # (4, 3, 8): one integral per shell
th.QuadratureVolume(grid)(torch.ones(grid.shape, dtype=torch.float64))   # 4/3 pi (2^3 - 1^3)
```

**Distributed.** The distributed layers accept product grids as well. The process grid
splits the angular axes only: every rank holds all shells of its angular tile, and
`DistributedQuadratureVolume` sums the shells locally before the reduction across ranks.

A product grid round-trips through `to_dict()` and `SphericalProductGrid.from_dict()`, which
nest the two factors' own representations, so it can be stored in a config like any other
grid (see below).

## Spatial and spectral domains

A spatial grid describes physical sample locations and quadrature weights. A
`SpectralGrid` describes the spherical harmonic modes an SHT retains. It is
independent of the spatial grid hierarchy and stores only the exclusive bounds
`lmax`, `mmax`, and optional `lmmax`. The bounds must satisfy
`0 <= mmax <= lmax`; exceeding `lmax` raises `ValueError`.

`SpectralGrid.shape` is the dense coefficient shape `(lmax, mmax)`. When
`lmmax` is set, it masks modes inside that rectangle using the exclusive bound
`l - m < lmmax`; it does not change the storage shape. For example,
`SpectralGrid(lmax=85, mmax=43, lmmax=43)` is R42 and retains modes satisfying
`0 <= m < 43`, `m <= l < 85`, and `l - m < 43`.

`onesided=True`, the default and the only layout the SHTs support so far, stores
the orders `m >= 0` that a real-to-complex SHT produces: the negative orders of a
real field follow from `a(l, -m) = (-1)^m conj(a(l, m))`. A two-sided grid,
`onesided=False`, stores `-mmax < m < mmax` with shape `(lmax, 2 * mmax - 1)`, as
a future complex-to-complex SHT will need; `mmax` and `lmmax` then bound `|m|`.

Forward SHTs map from a spatial grid to a spectral grid. Inverse SHTs map back
to the spatial grid. The `.grid` attribute is the spatial descriptor in both
directions; `grid_in` and `grid_out` identify the
actual input and output domains:

```python
grid = th.as_grid("legendre-gauss", nlat=128, nlon=256)
sht = th.RealSHT(grid, lmax=85, mmax=43, lmmax=43)
isht = th.InverseRealSHT(grid, lmax=85, mmax=43, lmmax=43)

assert sht.grid_out == isht.grid_in
assert sht.grid_in == isht.grid_out
```

For a `SphericalProductGrid`, these descriptors describe the angular domains.
The radial shells remain a separate axis in the field and are available on the
layer through `.radial`.

## Mapping between grids

Layers that map one grid onto another take `grid_in` and `grid_out`, which do not
have to be of the same type. For example, attention can encode on HEALPix and
decode onto a latitude-longitude grid:

```python
hp = th.HealpixGrid(nside=16)
ll = th.as_grid("equiangular", nlat=33, nlon=64)

attn = th.NeighborhoodAttentionS2(grid_in=hp, grid_out=hp, in_channels=32, num_heads=4)
decode = th.AttentionS2(grid_in=hp, grid_out=ll, in_channels=32, num_heads=4)
```

The distributed layers take the *global* grid; each rank derives its own part
of it. A HEALPix grid is split into bands of rings along the polar group only;
an azimuth group of more than one rank is rejected.

## Migrating from earlier versions

Before v1.0.0, layers took a resolution and a grid name. They now take a
descriptor, usually as the first argument, and calling them the old way raises a
`TypeError` that shows the replacement. The {doc}`migration guide <../migration>`
lists the new calls, and the other changes to check when moving from 0.9.

## Storing a grid in a config

A grid converts to plain data and back, so it can be stored in a config file or
a checkpoint:

```python
from torch_harmonics.grid import PointSetS2

grid = th.as_grid("legendre-gauss", nlat=64, nlon=128)
grid.to_dict()                          # {'grid': 'legendre-gauss', 'nlat': 64, 'nlon': 128}
PointSetS2.from_dict(grid.to_dict())    # LegendreGaussGrid(nlat=64, nlon=128)

th.HealpixGrid(nside=8).to_dict()       # {'grid': 'healpix', 'nside': 8}
```

Grids can also be pickled. Two grids are equal, and hash equally, when they
have the same type and parameters.

See {ref}`grids` in the API reference for every property and method.
