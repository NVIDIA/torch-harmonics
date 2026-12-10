# Distributed helpers

Distributed (multi-GPU) setup, process group accessors, and data
partitioning utilities. These are available in the
`torch_harmonics.distributed` subpackage.
See the {doc}`distributed guide </guide/distributed>` for a complete
walkthrough.

## Setup and teardown

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   init
   finalize
   is_initialized
   is_distributed_polar
   is_distributed_azimuth
   is_distributed_spatial
```

## Process group accessors

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   polar_group
   polar_group_rank
   polar_group_size
   azimuth_group
   azimuth_group_rank
   azimuth_group_size
   spatial_group
   spatial_group_rank
   spatial_group_size
   spatial_rank_grid
```

## Parameters

Parameters that several spatial ranks share have to start alike on them, which
`broadcast_parameters` ensures once after the model is built. Each rank's backward
pass leaves only its own points' contribution in a parameter's gradient, which
`reduce_parameter_gradients` completes before every optimizer step. Frameworks that
reduce the gradients themselves, in a communication hook for example, can read the rule
of each parameter from `gradient_reduction`.

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   broadcast_parameters
   gradient_reduction
   reduce_parameter_gradients
```

## Data partitioning

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   compute_split_shapes
   split_tensor_along_dim
```
