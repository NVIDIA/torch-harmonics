# Distributed layers

Distributed (multi-GPU) counterparts of the serial layers. These are
available in the `torch_harmonics.distributed` subpackage.

## Coverage

The table below shows which serial layers have a distributed counterpart and
which do not.

| Serial layer                        | Distributed counterpart                        | Notes                                                      |
| ----------------------------------- | ---------------------------------------------- | ---------------------------------------------------------- |
| `RealSHT`                           | `DistributedRealSHT`                           | HEALPix, polar ranks only                                  |
| `InverseRealSHT`                    | `DistributedInverseRealSHT`                    | HEALPix, polar ranks only                                  |
| `RealVectorSHT`                     | `DistributedRealVectorSHT`                     | HEALPix, polar ranks only                                  |
| `InverseRealVectorSHT`              | `DistributedInverseRealVectorSHT`              | HEALPix, polar ranks only                                  |
| `SpectralConvS2`                    | `DistributedSpectralConvS2`                    | HEALPix, polar ranks only                                  |
| `DiscreteContinuousConvS2`          | `DistributedDiscreteContinuousConvS2`          | HEALPix, polar ranks only                                  |
| `DiscreteContinuousConvTransposeS2` | `DistributedDiscreteContinuousConvTransposeS2` | HEALPix, polar ranks only                                  |
| `NeighborhoodAttentionS2`           | `DistributedNeighborhoodAttentionS2`           | HEALPix, polar ranks only; regular grids: CUDA, no float64 |
| `AttentionS2`                       | `DistributedAttentionS2`                       | HEALPix, polar ranks only                                  |
| `ResampleS2`                        | `DistributedResampleS2`                        | HEALPix, polar ranks only                                  |
| `QuadratureS2`                      | `DistributedQuadratureS2`                      | HEALPix, polar ranks only                                  |
| `QuadratureVolume`                  | `DistributedQuadratureVolume`                  | HEALPix, polar ranks only                                  |
| `GaussianRandomFieldS2`             | `DistributedGaussianRandomFieldS2`             | HEALPix, polar ranks only                                  |

HEALPix grids decompose along latitude only: each polar rank holds a band of
whole rings, and a layer built on a process grid with more than one azimuth rank
raises `NotImplementedError`.

On regular grids, `DistributedNeighborhoodAttentionS2` runs custom CUDA kernels
that have no CPU counterpart and compute in float32, so it needs CUDA devices and
refuses float64; on HEALPix grids it runs the serial kernels on each rank's band,
on CPU or CUDA and in float64 too. Every other layer runs on CPU and CUDA alike.

## Layer reference

Distributed SHT endpoint properties describe global domains; rank-local blocks
continue to follow the process-grid partitioning. `.grid` remains the global
spatial descriptor.

```{eval-rst}
.. currentmodule:: torch_harmonics.distributed

.. autosummary::
   :toctree: generated
   :nosignatures:

   DistributedRealSHT
   DistributedInverseRealSHT
   DistributedRealVectorSHT
   DistributedInverseRealVectorSHT
   DistributedSpectralConvS2
   DistributedDiscreteContinuousConvS2
   DistributedDiscreteContinuousConvTransposeS2
   DistributedNeighborhoodAttentionS2
   DistributedAttentionS2
   DistributedResampleS2
   DistributedQuadratureS2
   DistributedQuadratureVolume
   DistributedGaussianRandomFieldS2
```

```{note}
The custom C++/CUDA kernels are an implementation detail invoked from these
Python modules; they have no separately documented API.
```
