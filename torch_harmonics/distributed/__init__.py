# coding=utf-8

# SPDX-FileCopyrightText: Copyright (c) 2022 The torch-harmonics Authors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#

"""
Spatially distributed (model-parallel) versions of the torch-harmonics layers, which split
fields across a polar x azimuth process grid set up by :func:`init`, and the communication
primitives they are built from.
"""

# we need this in order to enable distributed
from .distributed_attention import DistributedAttentionS2, DistributedNeighborhoodAttentionS2
from .distributed_convolution import DistributedDiscreteContinuousConvS2, DistributedDiscreteContinuousConvTransposeS2
from .distributed_quadrature import DistributedQuadratureS2, DistributedQuadratureVolume
from .distributed_random_fields import DistributedGaussianRandomFieldS2
from .distributed_resample import DistributedResampleS2
from .distributed_sht import DistributedInverseRealSHT, DistributedInverseRealVectorSHT, DistributedRealSHT, DistributedRealVectorSHT
from .distributed_spectral_convolution import DistributedSpectralConvS2
from .gradients import broadcast_parameters, gradient_reduction, reduce_parameter_gradients
from .primitives import (
    PolarHaloPlan,
    RingHandle,
    compute_polar_halo_radius,
    compute_split_shapes,
    copy_to_azimuth_region,
    copy_to_polar_region,
    copy_to_spatial_region,
    distributed_transpose_azimuth,
    distributed_transpose_polar,
    flatten_and_pad_leading_dims,
    gather_from_copy_to_azimuth_region,
    gather_from_copy_to_polar_region,
    gather_from_copy_to_spatial_region,
    gather_from_polar_region,
    get_group_neighbors,
    polar_halo_exchange,
    polar_halo_reduce,
    reduce_from_azimuth_region,
    reduce_from_polar_region,
    reduce_from_scatter_to_azimuth_region,
    reduce_from_scatter_to_polar_region,
    reduce_from_scatter_to_spatial_region,
    reduce_from_spatial_region,
    ring_chunks,
    ring_shift,
    scatter_to_polar_region,
    split_tensor_along_dim,
    unpad_and_unflatten_leading_dims,
)
from .utils import (
    azimuth_group,
    azimuth_group_rank,
    azimuth_group_size,
    config,
    finalize,
    init,
    is_distributed_azimuth,
    is_distributed_polar,
    is_distributed_spatial,
    is_initialized,
    polar_group,
    polar_group_rank,
    polar_group_size,
    spatial_group,
    spatial_group_rank,
    spatial_group_size,
    spatial_rank_grid,
)
