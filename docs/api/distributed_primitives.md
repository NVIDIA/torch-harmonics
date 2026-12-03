# Distributed primitives

Low-level communication primitives used internally by the distributed
layers. They are documented here so that advanced users can build custom
distributed operators on top of the same infrastructure.

The communication primitives under *Transpose*, *Copy / Reduce*, *Scatter /
Gather* and *Halo exchange* are autograd-compatible: each one defines both a
forward and a backward communication pattern, so that gradients flow correctly
through distributed computations. The *Ring exchange* helpers are not: see there.

## Transpose (all-to-all)

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   distributed_transpose_azimuth
   distributed_transpose_polar
```

## Copy / Reduce

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   copy_to_polar_region
   copy_to_azimuth_region
   copy_to_spatial_region
   reduce_from_polar_region
   reduce_from_azimuth_region
   reduce_from_spatial_region
```

## Scatter / Gather

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   scatter_to_polar_region
   gather_from_polar_region
   gather_from_copy_to_polar_region
   gather_from_copy_to_azimuth_region
   gather_from_copy_to_spatial_region
   reduce_from_scatter_to_polar_region
   reduce_from_scatter_to_azimuth_region
   reduce_from_scatter_to_spatial_region
```

## Halo exchange

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   PolarHaloPlan
   polar_halo_exchange
   polar_halo_reduce
   compute_polar_halo_radius
   get_group_neighbors
```

## Ring exchange

Transport only, with no backward: what a rank receives has no gradient connection
to what the other ranks sent. They are meant for use inside a custom
`torch.autograd.Function` that runs its own backward ring, as the ring backend of
`DistributedNeighborhoodAttentionS2` does, and refuse tensors that require grad while
grad mode is enabled rather than silently drop the remote gradients.

The tensors a rank sends are read by the exchange until it completes: they must not be
written to before `RingHandle.wait()` returns, and the chunks `ring_chunks` yields,
which are sent on before they are yielded, have to be treated as read-only.

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   ring_shift
   ring_chunks
   RingHandle
```

## Tensor reshaping

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   flatten_and_pad_leading_dims
   unpad_and_unflatten_leading_dims
```
