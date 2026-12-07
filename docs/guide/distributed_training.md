<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The torch-harmonics Authors. All rights reserved.

SPDX-License-Identifier: BSD-3-Clause
-->

(distributed-training)=

# Training a model across ranks

This guide trains a small model with its fields split across ranks, and with data
parallelism on top: 8 ranks, two replicas of a 2 x 2 process grid. It covers every step
from the process groups to a checkpoint, and the three things that make such a run
correct, which no error message points out when they are missing: the shared parameters
have to start alike, their gradients have to be completed across the ranks, and the loss
has to integrate over the whole sphere.

The {doc}`distributed guide <distributed>` explains the concepts: the process grid, how
fields and coefficients are split, and the communication options of each layer. The
complete script is `examples/distributed/train_distributed.py`; run it with

```bash
torchrun --nproc_per_node=8 examples/distributed/train_distributed.py
```

on GPUs, with NCCL, or on CPUs, with gloo, where no GPU is visible, which is convenient
for development. Trained for a few steps, it reaches the same weights as the serial model
trained on the whole grid with the batches of both replicas, to float32 rounding.

## Laying out the ranks

Each replica is a spatial process grid, here 2 polar x 2 azimuth ranks, which together
hold one sample's fields. Across replicas, the ranks that hold the same tile form a
data-parallel group, over which the gradients are averaged as in any data-parallel run.
With the global rank `replica * 4 + polar * 2 + azimuth`, every rank creates every group,
in the same order, as `torch.distributed.new_group` requires, and keeps its own:

```{literalinclude} ../../examples/distributed/train_distributed.py
---
pyobject: setup
---
```

{func}`~torch_harmonics.distributed.init` is a collective over all ranks: it builds the
spatial group of every replica, {func}`~torch_harmonics.distributed.spatial_group`. With
NCCL, every rank has to be bound to its GPU before.

## Building the model

A model on a process grid is built from the distributed counterparts of the layers,
which take the *global* grid, and layers of your own that act on each point alike, such
as pointwise convolutions and activations:

```{literalinclude} ../../examples/distributed/train_distributed.py
---
pyobject: Model
---
```

Layers of your own that reduce over the grid, such as a mean over all points or
`InstanceNorm2d`, would see only this rank's tile and need a distributed version: use
{class}`~torch_harmonics.distributed.DistributedQuadratureS2` for integrals over the
sphere.

Every parameter shared by several spatial ranks has to start alike on them. Seeding
every rank alike is not enough: `DistributedSpectralConvS2` initializes only this rank's
piece of its weights, which draws a different number of random values on each rank, and
every layer built after it starts differently on each rank. So, after building the model:

```python
model = Model(grid).to(device)
thd.broadcast_parameters(model)
model = DistributedDataParallel(model, process_group=data_group)
```

{func}`~torch_harmonics.distributed.broadcast_parameters` copies each shared parameter
from the first rank that holds it, and `DistributedDataParallel` over the data-parallel
group does the same across replicas, and averages their gradients in the backward pass.

## Feeding the data

Each rank holds the tile of every field that its shard describes:

```python
grid = th.as_grid("equiangular", nlat=33, nlon=64)
shard = grid.shard(polar=(thd.polar_group_rank(), NUM_POLAR), azimuth=(thd.azimuth_group_rank(), NUM_AZIMUTH))

def tile(field):
    return field[..., shard.lat_offset : shard.lat_offset + shard.nlat, shard.lon_offset : shard.lon_offset + shard.nlon]
```

The example generates each batch on the whole grid and cuts out the tile; a real data
loader reads only the tile from its files. The replicas read different batches. On a
{class}`~torch_harmonics.healpix.HealpixGrid`, which is split along latitude only, a tile
is the band of pixels `shard.pixel_offset` to `shard.pixel_offset + shard.npoints` of the
flat pixel axis.

## The loss

A loss is an integral over the sphere, which
{class}`~torch_harmonics.distributed.DistributedQuadratureS2` completes across the spatial
ranks, so that every rank of a replica gets the same value. Its backward pass hands each
rank the gradient of its own points:

```python
integrate = thd.DistributedQuadratureS2(grid, normalize=True).to(device)
loss = integrate((model(x) - y) ** 2).mean()
```

## The training step

A backward pass leaves in each parameter's gradient only the contribution of this rank's
points. {func}`~torch_harmonics.distributed.reduce_parameter_gradients` completes them,
between the backward pass and the optimizer step:

```python
optimizer.zero_grad()
loss.backward()                      # DDP averages the gradients across replicas
thd.reduce_parameter_gradients(model)  # ... and this sums them across the spatial ranks
optimizer.step()
```

The two reductions commute. How a gradient is completed depends on how the layer holds
the parameter, which the helper takes care of:

| Parameter                                                                  | Held                                   | Gradient summed over |
| -------------------------------------------------------------------------- | -------------------------------------- | -------------------- |
| your own layers, the DISCO convolutions, the attention layers              | alike on every spatial rank            | the spatial group    |
| `DistributedSpectralConvS2.weight`, `"complex-degree"`, `"driscoll-healy"` | split along `l` across the polar ranks | the azimuth group    |
| `DistributedSpectralConvS2.weight`, `"diagonal"`; its `spectral_bias`      | split along `l` and `m`                | nothing              |

The optimizer then updates the same parameters on every rank alike, so they stay
synchronized without further communication.

## Checkpoints and results

The model's state dict on a rank holds its own piece of the split parameters. For a
checkpoint that the serial model, or a run on another process grid, can load, gather them:

```{literalinclude} ../../examples/distributed/train_distributed.py
---
pyobject: full_state_dict
---
```

The serial model loads this checkpoint as it is. A distributed model, on the same process
grid or another one, has each rank keep its own piece of the split parameters:

```{literalinclude} ../../examples/distributed/train_distributed.py
---
pyobject: load_full_state_dict
---
```

The example resumes this way from the `checkpoint.pt` of an earlier run, before
`DistributedDataParallel` is built. The first rank, which wrote the checkpoint, reads it and
sends it to every rank, since on another node the file may not exist. It saves only the model; a run that resumes its
optimizer as well saves the optimizer's state the same way, with the state of the
spectral weights gathered and split like the weights themselves.

A field is assembled from the tiles the same way, for plotting or for saving a
prediction:

```{literalinclude} ../../examples/distributed/train_distributed.py
---
pyobject: gather_field
---
```

Both gather whole tensors on every rank, which is fine for checkpoints and inspection,
not for every step of a large run.

## Checking a run

A distributed model that trains, but wrongly, is hard to tell from one that trains
right. Compare it once, on a small grid, with the serial model: build the serial model
from the gathered initial weights, train both for a few steps with the same batches, and
compare the weights. They should agree to rounding. Setting
`TORCH_HARMONICS_DISTRIBUTED_DEBUG=1`, or `torch_harmonics.distributed.config.debug = True`,
makes the distributed transposes and gathers check the shapes they exchange.

## Limits

- A distributed DISCO convolution needs at least as many input channels as there are
  azimuth ranks, which is why the example lifts its single input channel pointwise first.
- HEALPix grids are split along latitude only: a process grid with more than one azimuth
  rank is refused.
- `DistributedNeighborhoodAttentionS2` on a pair of regular grids runs on CUDA only, in
  float32 or under autocast; on HEALPix it runs on CPUs too.
- Data parallelism across replicas, and checkpointing, are as in any PyTorch run; only the
  spatial decomposition is torch-harmonics'.

## The complete script

```{literalinclude} ../../examples/distributed/train_distributed.py
---
language: python
lines: 33-
---
```
