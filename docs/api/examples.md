<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The torch-harmonics Authors. All rights reserved.

SPDX-License-Identifier: BSD-3-Clause
-->

# Examples

`torch_harmonics.examples` holds the models, PDE solvers and datasets that the training
scripts in `examples/` and the notebooks build on.

```{note}
These are reference implementations, not part of the stable API: they may change
between minor releases without a deprecation period. Copy them into your project if
you depend on their exact behaviour.
```

## Models

Neural operators and networks built from the library's layers, in
`torch_harmonics.examples.models`. Each takes a grid descriptor for its data and one
or more internal grids for its stages.

```{eval-rst}
.. currentmodule:: torch_harmonics.examples.models

.. autosummary::
   :toctree: generated
   :nosignatures:

   SphericalFourierNeuralOperator
   LocalSphericalNeuralOperator
   SphericalTransformer
   SphericalUNet
   SphericalSegformer
```

## PDE solvers and datasets

Spectral solvers on the sphere for the shallow water equations, the Allen-Cahn and
Ginzburg-Landau reaction-diffusion equations, and the radial Poisson equation, and the
datasets that generate shallow water and Poisson training pairs from them.

```{eval-rst}
.. currentmodule:: torch_harmonics.examples

.. autosummary::
   :toctree: generated
   :nosignatures:

   ShallowWaterSolver
   SphereSolver
   RadialPoissonSolver
   ShallowWaterDataset
   RadialPoissonDataset
```

The Stanford 2D-3DS dataset classes, and the losses and metrics in
`torch_harmonics.examples.losses` and `torch_harmonics.examples.metrics`, serve the
segmentation and depth estimation examples; see their docstrings in the source.
