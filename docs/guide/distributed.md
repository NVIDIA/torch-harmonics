# Distributed spherical transforms

This guide explains how to set up and use the distributed modules in
`torch_harmonics.distributed`; {doc}`distributed_training` puts them together into a
training run, with data parallelism on top. All distributed operators partition
the sphere across a **2-D process grid** with a *polar* axis (latitudes) and an
*azimuthal* axis (longitudes). Each rank, a GPU with NCCL or a CPU process with
gloo, owns a contiguous tile of the sphere
and the modules handle the necessary communication (all-to-all transposes, halo
exchanges, reductions) internally.

## 1. The process grid

The distributed backend organises ranks into two orthogonal
[process groups](https://pytorch.org/docs/stable/distributed.html#groups):

- **Polar group** — ranks that share the same azimuthal index. Together they
  hold all latitude chunks for a fixed set of longitudes.
- **Azimuth group** — ranks that share the same polar index. Together they
  hold all longitude chunks for a fixed set of latitudes.

For a grid with `num_polar` polar ranks and `num_azimuth` azimuth ranks the
total world size is `num_polar × num_azimuth`. The layout is row-major: global
rank `r` maps to polar index `r // num_azimuth` and azimuth index
`r % num_azimuth`.

```
              azimuth index
              0       1       2       3
           ┌───────┬───────┬───────┬───────┐
polar    0 │ GPU 0 │ GPU 1 │ GPU 2 │ GPU 3 │  ← azimuth group (row)
index      ├───────┼───────┼───────┼───────┤
         1 │ GPU 4 │ GPU 5 │ GPU 6 │ GPU 7 │
           └───────┴───────┴───────┴───────┘
               │
           polar group
           (column)
```

## 2. Creating the communicator grid

After initialising PyTorch distributed as usual, build the two groups and pass
them to {func}`~torch_harmonics.distributed.init`:

```python
import os

import torch
import torch.distributed as dist
import torch_harmonics.distributed as thd

# with NCCL, bind this rank to its GPU first: init communicates on it
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group(backend="nccl")
world_rank = dist.get_rank()
world_size = dist.get_world_size()

# choose the decomposition
num_polar = 2      # split latitudes across 2 ranks
num_azimuth = 4    # split longitudes across 4 ranks
assert num_polar * num_azimuth == world_size

# --- build orthogonal groups ---
# Ranks in the same row share a polar index → they form an azimuth group.
azimuth_group = None
for p in range(num_polar):
    ranks = list(range(p * num_azimuth, (p + 1) * num_azimuth))
    grp = dist.new_group(ranks=ranks)
    if world_rank in ranks:
        azimuth_group = grp

# Ranks in the same column share an azimuth index → they form a polar group.
polar_group = None
for a in range(num_azimuth):
    ranks = list(range(a, world_size, num_azimuth))
    grp = dist.new_group(ranks=ranks)
    if world_rank in ranks:
        polar_group = grp

# Register with torch-harmonics
thd.init(polar_group, azimuth_group)
```

From this point on every distributed module
(`DistributedRealSHT`, `DistributedSpectralConvS2`, etc.) will use these groups
for its internal communication.

```{note}
Both groups must be created on **all** ranks (even those that are not members),
because ``dist.new_group`` is a collective call.  Each rank only keeps the
handle it actually belongs to.
```

### The spatial group

`init` also sets up a third group, {func}`~torch_harmonics.distributed.spatial_group`,
which spans the whole polar x azimuth block of ranks that together hold one field. It is
for communication that crosses both axes at once: a single all-reduce over every spatial
rank instead of one per axis, or a ring through all of them. Where both axes are split,
`init` creates it; where only one is, as on HEALPix, which is split over the polar axis
only, it is that axis' group, and with neither split it is `None`.

Creating it is a collective over the default group, just like `dist.new_group` itself,
so `init` has to be called on **every** rank of the default group, including those of
other replicas of the same decomposition (e.g. under data parallelism), and with NCCL
after `torch.cuda.set_device`. A framework that already has such a group can pass it
instead, `thd.init(polar_group, azimuth_group, spatial_process_group=spatial_group)`;
it must hold exactly the ranks of the block.

The group's rank order is the communicator's own, by global rank, which need not be the
order of the chunks. {func}`~torch_harmonics.distributed.spatial_rank_grid` maps between
the two: entry `[p][a]` is the spatial rank of the rank holding polar chunk `p` and
azimuth chunk `a`.

```python
grid = thd.spatial_rank_grid()       # (num_polar, num_azimuth) nested tuple
me = thd.spatial_group_rank()
assert grid[thd.polar_group_rank()][thd.azimuth_group_rank()] == me
```

## 3. Splitting the data with `compute_split_shapes`

{func}`~torch_harmonics.distributed.compute_split_shapes` determines how a
dimension of length `N` is divided across `P` ranks. The split is balanced:
chunk sizes differ by at most one element.

```python
from torch_harmonics.distributed import compute_split_shapes

# 256 longitudes split across 4 azimuth ranks → perfectly even
compute_split_shapes(256, 4)
# [64, 64, 64, 64]

# 128 latitudes split across 3 polar ranks → one rank gets an extra row
compute_split_shapes(128, 3)
# [43, 43, 42]
```

The distributed modules no longer call this directly for their own geometry.
They ask the grid instead: {meth}`~torch_harmonics.grid.RegularGridS2.shard` returns a
{class}`~torch_harmonics.grid.GridShardS2` describing one rank's piece, and the
modules read their extents off that. How a grid decomposes is a property of the
grid, which matters once a grid has no single `nlon` to split, as a reduced
Gaussian grid does not.

```python
import torch_harmonics as th

grid = th.as_grid("equiangular", nlat=128, nlon=256)
shard = grid.shard(polar=(polar_rank, num_polar), azimuth=(azimuth_rank, num_azimuth))

shard.nlat, shard.nlon          # this rank's extent
shard.lat_offset                # where it starts in the global grid
shard.lat_shapes                # what every polar rank holds
shard.lats, shard.quad_weights  # this rank's slice of the geometry
```

`compute_split_shapes` remains the right tool for splitting your own tensors
along a dimension that is not grid geometry -- channels, for instance -- and
for preparing input data, since each rank must hold only its local tile.

### The `split_tensor_along_dim` helper

For convenience, {func}`~torch_harmonics.distributed.split_tensor_along_dim`
wraps the pattern of computing split shapes and calling `torch.split` in a
single call. It splits a tensor along the given dimension into `num_chunks`
pieces using exactly the same balanced partition as `compute_split_shapes`:

```python
from torch_harmonics.distributed import split_tensor_along_dim

# split a (batch, channels, nlat, nlon) tensor along the latitude axis
chunks = split_tensor_along_dim(x_global, dim=-2, num_chunks=num_polar)
x_local_lat = chunks[thd.polar_group_rank()]

# split along the longitude axis
chunks = split_tensor_along_dim(x_local_lat, dim=-1, num_chunks=num_azimuth)
x_local = chunks[thd.azimuth_group_rank()]
```

This is equivalent to manually calling `compute_split_shapes` and
`torch.split`, but is less error-prone. Internally, all distributed modules
in torch-harmonics use `split_tensor_along_dim` to partition data before
communication.

## 4. Preparing local input data

Given a global signal of shape `(batch, channels, nlat, nlon)`, each rank
needs the sub-tensor that corresponds to its polar and azimuth indices:

```python
nlat, nlon = 512, 1024

# the grid knows how it decomposes; ask it for this rank's piece
polar_rank = thd.polar_group_rank()
azimuth_rank = thd.azimuth_group_rank()

grid = th.as_grid("equiangular", nlat=nlat, nlon=nlon)
shard = grid.shard(polar=(polar_rank, num_polar), azimuth=(azimuth_rank, num_azimuth))

lat_shapes = list(shard.lat_shapes)     # e.g. [256, 256]
lon_shapes = list(shard.lon_shapes)     # e.g. [256, 256, 256, 256]
nlat_local, nlon_local = shard.shape

# slice the global tensor (only for illustration — in practice each rank
# typically loads or generates only its own tile)
lat_offsets = [0] + list(torch.cumsum(torch.tensor(lat_shapes), 0).tolist())
lon_offsets = [0] + list(torch.cumsum(torch.tensor(lon_shapes), 0).tolist())

x_local = x_global[
    ...,
    lat_offsets[polar_rank] : lat_offsets[polar_rank + 1],
    lon_offsets[azimuth_rank] : lon_offsets[azimuth_rank + 1],
]
```

### HEALPix

A {class}`~torch_harmonics.healpix.HealpixGrid` decomposes along **latitude
only**. Its rings differ in length and carry different phases, so there is no
global `nlon` to split, and `grid.shard` raises `NotImplementedError` for an
azimuth group of more than one rank. Every distributed layer accepts HEALPix
and inherits this, so it refuses such a process grid at construction; run it
on a `num_polar × 1` layout.

Each polar rank holds a contiguous band of whole rings. The bands are cut so
that every rank holds about the same number of **pixels** rather than rings, so
ranks near the poles hold more, shorter rings. In RING order a band is a
contiguous slice of the flat pixel axis, so the local field is
`(batch, channels, npoints_local)` and splitting is a single `torch.split`:

```python
grid = th.HealpixGrid(nside=256)
shard = grid.shard(polar=(polar_rank, num_polar))   # a HealpixGridShardS2

pixel_shapes = list(shard.pixel_shapes)  # pixels held by every polar rank
shard.ring_shapes                        # rings held by every polar rank
shard.ring_offset, shard.pixel_offset    # where this rank's band starts
npoints_local, = shard.shape

x_local = torch.split(x_global, pixel_shapes, dim=-1)[polar_rank]
```

The spectral layout of the SHTs is the same as on a latitude-longitude grid
with one azimuth rank: degrees `l` split across the polar ranks, all orders `m`
local. So `DistributedSpectralConvS2` can map between HEALPix and a
latitude-longitude grid as well as within either, and its weights are split
along `l` exactly as on a regular grid.

`DistributedResampleS2` interpolates a pair with a HEALPix side point by point,
as the serial layer does. One polar transpose makes the whole flat input field
local, with the channels split, the serial interpolation runs on it, and a
second transpose cuts the output into the bands of the polar ranks. The
transposes split the leading axis, so, as in the SHTs, all leading dimensions are
flattened into one and zero-padded when it is shorter than the process group:
any batch and channel count works, on HEALPix and regular grids alike.

`DistributedNeighborhoodAttentionS2` with a HEALPix side computes this rank's
output points from a halo-padded band of input rings, as the serial layer's
ragged path does on the whole grid. There is no azimuth ring: the layer reads
off the neighbourhood which input rings the output points of every rank reach,
and builds a {class}`~torch_harmonics.distributed.PolarHaloPlan` with
`PolarHaloPlan.from_needs`, so each rank borrows whole rings of keys and values
from its polar neighbours, unevenly where the bands differ. The serial ragged
backends then run on the band: the compiled kernels on CPU or CUDA, or the torch
reference with `optimized_kernel=False` or in float64, which the regular grids'
ring kernels do not offer. The reach of the neighbourhood has to stay within the
immediate neighbours' bands, which bounds the number of polar ranks for a given
`theta_cutoff`; too many raise a `ValueError` at construction.

`DistributedDiscreteContinuousConvS2` and
`DistributedDiscreteContinuousConvTransposeS2` with a HEALPix side work the same
way: each rank keeps the block of the serial psi it computes, and the serial
ragged backends run on it. With `polar_mode="halo-exchange"` (the default) the
convolution keeps the psi rows of its own output points and borrows the whole
input rings they reach, so the per-basis-function intermediate shrinks with the
polar group; with `polar_mode="reduce-scatter"` it keeps the columns of its own
input points over every output point, and a reduce-scatter completes the sums,
which serves any cutoff. The transpose convolution takes the same two modes:
under `"halo-exchange"` it keeps the columns of its own output points and
borrows the input rings that scatter onto them; under `"reduce-scatter"` it
scatters its own input points onto every output point and reduce-scatters the
result. On the regular grids it does the same per latitude. The halo is
exchanged before the weight contraction, so that it moves `in_channels` rather
than `out_channels * K` values per pixel. As for attention, a band reaching past
the neighbouring ranks raises a `ValueError` that names `"reduce-scatter"`.

## 5. Calling distributed modules

Once the communicator grid is set up and each rank holds its local tile, the
distributed modules are drop-in replacements for their serial counterparts.
Note that the input must have at least one leading dimension in front of the
spatial ones, `(N, nlat_local, nlon_local)` on a regular grid and `(N, npoints_local)`
on HEALPix, where `N = B * C` is the product of all leading (batch and channel)
dimensions:

```python
import torch_harmonics as th
import torch_harmonics.distributed as thd

batch, channels = 4, 16
x_local = torch.randn(batch, channels, nlat_local, nlon_local, device="cuda")

# the descriptor is the *global* grid; each rank derives its own shard from it
grid = th.as_grid("equiangular", nlat=nlat, nlon=nlon)

sht  = thd.DistributedRealSHT(grid).cuda()
isht = thd.DistributedInverseRealSHT(grid).cuda()

# each rank passes only its local tile
coeffs  = sht(x_local)           # (4, 16, lmax_local, mmax_local), complex
x_recon = isht(coeffs)           # (4, 16, nlat_local, nlon_local), real
```

### Choosing the K/V exchange of neighborhood attention

On a pair of regular grids, `DistributedNeighborhoodAttentionS2` borrows the
latitudes it needs from its polar neighbours with a halo, and gets the keys and
values of the other azimuth ranks in one of two ways, chosen by `kv_exchange`:

```python
attn = thd.DistributedNeighborhoodAttentionS2(grid_in, grid_out, in_channels, kv_exchange="all-gather")
```

|                               | `"ring"` (default)                                  | `"all-gather"`                      |
| ----------------------------- | --------------------------------------------------- | ----------------------------------- |
| K/V held per rank             | its own chunk and the one in flight                 | the full-width band                 |
| backward dK/dV buffers (fp32) | chunk-sized                                         | full-width                          |
| communication, forward        | `q - 1` hops, each overlapped with a chunk          | 2 all-gathers, one each for K and V |
| communication, backward       | `2 (q - 1)` K/V hops and `q` hops of the dK/dV sums | 2 reduce-scatters, dK and dV        |
| kernel launches, forward      | `q`                                                 | 1                                   |
| kernel launches, backward     | `2 q` (two passes)                                  | 2 (two passes)                      |

with `q` the number of azimuth ranks. Every ring hop moves K and V, or dK and
dV, together, in one batched point-to-point exchange. Both run the same kernels
and agree up to the order of summation. The ring keeps memory flat as the
azimuth group grows and hides its hops behind the attention on each chunk; the
all-gather replaces the chains of dependent hops by a few bulk collectives,
which pays off where the hops' latency dominates: small grids, few azimuth
ranks, or fast interconnects within a node. With a single azimuth rank the two
are the same, and neither communicates along longitude. On HEALPix there is no
exchange along longitude, and `"all-gather"` is refused.

Both exchanges run compiled CUDA kernels that compute in float32, with no torch
reference to fall back to, so on regular grids the layer needs CUDA devices and
refuses float64, `optimized_kernel=False` and double backward with an error that
says so; float16 and bfloat16 run through autocast. A HEALPix side runs the serial
backends, which take float64 and CPUs too (see above).

### Global attention

`DistributedAttentionS2` computes the query, key and value projections on every
rank's own points, then brings the keys and values of all ranks together over the
spatial group, {func}`~torch_harmonics.distributed.spatial_group`, and attends with
its own queries to all of them, so its output is split like its queries. How the
keys and values come together is chosen by `kv_exchange`:

| `kv_exchange`            | Forward                                                                 | Backward                                                                   | Holds per rank                  | Not supported            |
| ------------------------ | ----------------------------------------------------------------------- | -------------------------------------------------------------------------- | ------------------------------- | ------------------------ |
| `"all-gather"` (default) | one all-gather of K and V, one `scaled_dot_product_attention` call      | one reduce-scatter of dK and dV                                            | K and V of the whole input grid | —                        |
| `"ring"`                 | K and V travel around the spatial group, one block per step, overlapped | K and V travel again, with float32 dK and dV accumulators that return home | K and V of at most four blocks  | dropout, double backward |

With `"all-gather"` attention is one ordinary call of
`scaled_dot_product_attention`, with everything the serial layer offers: the fused
kernels, cuDNN for the log-weight mask, dropout, autocast. Every rank then holds
the keys and values of the whole input grid, though never the attention scores
beyond what the fused kernels hold.

With `"ring"` no rank holds the keys and values of the whole grid, only a few blocks:
its own, which the backward needs, the one it attends to, the one in flight, and,
for a moment as each hop completes, a copy of the received block, so at most four
blocks with three or more spatial ranks (the backward carries float32 dK and dV
accumulators along with them). Every step attends to one block, with the fused kernel SDPA would
pick (cuDNN first with the mask), and the partial outputs are merged by the
log-sum-exps of their blocks. Each hop is posted before the step's attention and so
overlaps it. The backward runs the kernels' backward per block, with the merged
output and log-sum-exp, and returns the key and value gradients to their owners
with the blocks. It takes the memory of the keys and values of the whole grid off
every rank, at the cost of as many hops as there are spatial ranks, each a
latency-bound exchange when the blocks are small, and of float32 gradient
accumulators on the wire in the backward. It does not support attention dropout
yet (a layer with `drop_rate > 0` is refused) nor double backward.

Either way the log-weight mask is assembled once, in the order of the spatial
group's ranks, and the result agrees with `AttentionS2` up to the order of
summation.

## 6. How the distributed SHT works internally

Along the azimuth the distributed SHT uses **all-to-all transposes** that trade
the longitudes for slices of the flattened leading axis `N = B * C`. This is why
`N` must be at least as large as the azimuth group (if it is smaller, the
module zero-pads it automatically and strips the padding on output). Along the
polar axis there is, by default, no transpose: the Legendre sum is a distributed
matrix product, which each rank evaluates partially over the latitudes it holds
and a single reduce-scatter completes. Transposes are available there as well,
see [Choosing the polar exchange](#choosing-the-polar-exchange).

For the **forward** SHT (`DistributedRealSHT`), the sequence is:

| Step | Operation                    | What becomes local                       | What gets split          |
| ---- | ---------------------------- | ---------------------------------------- | ------------------------ |
| 1    | Azimuth a2a                  | `nlon` (full)                            | `N` across azimuth ranks |
| 2    | Real FFT                     | —                                        | —                        |
| 3    | Azimuth a2a                  | `N` (full)                               | `m` across azimuth ranks |
| 4    | Partial Legendre contraction | all `l`, summed over the local latitudes | —                        |
| 5    | Polar reduce-scatter         | the full sum over latitudes              | `l` across polar ranks   |

The **inverse** SHT (`DistributedInverseRealSHT`) reverses this sequence:
each rank synthesizes all latitudes from the degrees `l` it holds, a polar
reduce-scatter completes the sum and splits the latitudes, then the orders `m`
are gathered via an azimuth transpose, the inverse FFT runs locally, and
longitudes are redistributed.

The **vector** variants (`DistributedRealVectorSHT`,
`DistributedInverseRealVectorSHT`) follow the same scheme; the additional
size-2 component dimension is preserved throughout.

On a **HEALPix** grid steps 1-3 collapse into one local step: every rank holds
whole rings, so it runs the per-ring FFT on its band without any azimuth
transpose. Steps 4 and 5 are unchanged. The inverse runs the same path backwards.

### Choosing the polar exchange

Steps 4 and 5 can also run as transposes, like the azimuth steps. Every
distributed SHT takes `polar_exchange`:

```python
sht  = thd.DistributedRealSHT(grid, polar_exchange="transpose")
isht = thd.DistributedInverseRealSHT(grid, polar_exchange="transpose")
```

With `"transpose"` the forward trades a slice of `N` for the remaining
latitudes in a polar all-to-all, contracts over all of them, and trades the
degrees `l` back for `N` in a second all-to-all. The inverse does the same with
the degrees and then the latitudes. The output layout and the orders each rank
holds are the same as with `"reduce-scatter"`, the default, so the two can be
mixed freely, and results agree up to rounding.

The two exchanges trade table memory against communication. Per rank, with `p`
polar ranks and `m` the local orders:

|                           | `"reduce-scatter"`          | `"transpose"`                     |
| ------------------------- | --------------------------- | --------------------------------- |
| Legendre tables           | split over the polar group  | replicated over the polar group   |
| table size                | about `nlat * lmax * m / p` | about `nlat * lmax * m`           |
| values exchanged, forward | about `lmax * m * N`        | about `(nlat + lmax) * m * N / p` |
| values exchanged, inverse | about `nlat * m * N`        | about `(nlat + lmax) * m * N / p` |
| collectives per call      | 1 reduce-scatter            | 2 all-to-alls                     |
| `N` padded to at least    | the azimuth group size      | the larger of the two group sizes |

With `"reduce-scatter"`, each rank holds partial sums of every output row
(every `l` in the forward, every latitude in the inverse), so the volume it
sends does not shrink as the polar group grows. With `"transpose"`, each rank
only sends its own rows, so the volume falls as `1/p`, but each rank keeps the
tables of its orders over the whole contraction axis. The transpose moves less
data in the forward once `p > 1 + nlat / lmax`, and in the inverse once
`p > 1 + lmax / nlat`. On a Gauss grid with `lmax = nlat` that is from 3 polar
ranks on in both directions; on an equiangular grid with `lmax = nlat / 2` it is
from 4 in the forward but already from 2 in the inverse. A forward and inverse
pair, as in a spectral convolution, moves less data with the transpose from 3
polar ranks on, whatever the grid; at 2 the two move the same. The gap grows with `p`.

As a rule of thumb:

- Use `"reduce-scatter"` when the tables are what limits you: high resolutions
  on GPUs, where the tables replicated over the polar group would not fit, and
  small polar groups, where it moves about as much data as the transpose.
- Use `"transpose"` when communication dominates and the tables fit: CPU runs
  over gloo, polar groups spanning several nodes, and polar groups of more than
  a few ranks. On 4 gloo ranks with one thread each, a T170 forward and inverse
  (`nlat = 256`, `lmax = mmax = 171`, 240 channels, float64) took 1.8 s with
  `"reduce-scatter"` and 0.55 s with `"transpose"`, while the tables of rank 0
  grew from 12 to 67 MiB.

The choice only affects the polar group. With a single polar rank both are the
same local contraction, and the azimuth transposes are the same either way.
`DistributedSpectralConvS2` takes `polar_exchange` as well and passes it to both
of its transforms.

## 7. Clean-up

When done, tear down the torch-harmonics state and the PyTorch process group:

```python
thd.finalize()
dist.destroy_process_group()
```

## Complete example

Putting it all together as a script that can be launched with
`torchrun --nproc_per_node=8 distributed_sht.py`:

```python
"""Distributed forward + inverse SHT on 8 GPUs (2 polar × 4 azimuth)."""

import os

import torch
import torch.distributed as dist
import torch_harmonics as th
import torch_harmonics.distributed as thd

def main():
    # bind this rank to its GPU before NCCL communicates on it
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl")

    world_rank = dist.get_rank()
    world_size = dist.get_world_size()

    # --- 1. Define the 2-D process grid ---
    num_polar, num_azimuth = 2, 4
    assert num_polar * num_azimuth == world_size

    azimuth_group = None
    for p in range(num_polar):
        ranks = list(range(p * num_azimuth, (p + 1) * num_azimuth))
        grp = dist.new_group(ranks=ranks)
        if world_rank in ranks:
            azimuth_group = grp

    polar_group = None
    for a in range(num_azimuth):
        ranks = list(range(a, world_size, num_azimuth))
        grp = dist.new_group(ranks=ranks)
        if world_rank in ranks:
            polar_group = grp

    thd.init(polar_group, azimuth_group)

    # --- 2. Prepare local data ---
    nlat, nlon = 512, 1024
    grid = th.as_grid("equiangular", nlat=nlat, nlon=nlon)
    sht = thd.DistributedRealSHT(grid).cuda()
    isht = thd.DistributedInverseRealSHT(grid).cuda()

    # a band-limited field, which the default truncation represents exactly:
    # synthesized from random coefficients, this rank's block of them
    batch, channels = 4, 16
    coeffs = torch.randn(batch, channels, isht.lmax_local, isht.mmax_local, dtype=torch.complex64, device="cuda")
    x_local = isht(coeffs)    # (4, 16, nlat_local, nlon_local)

    # --- 3. Distributed SHT round-trip ---
    coeffs = sht(x_local)     # (4, 16, lmax_local, mmax_local)
    x_recon = isht(coeffs)    # (4, 16, nlat_local, nlon_local)

    # --- 4. Check reconstruction error ---
    err = (x_local - x_recon).abs().max().item()
    if world_rank == 0:
        print(f"Max reconstruction error: {err:.2e}")

    # --- 5. Clean up ---
    thd.finalize()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```
