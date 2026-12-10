# coding=utf-8

# SPDX-FileCopyrightText: Copyright (c) 2025 The torch-harmonics Authors. All rights reserved.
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


import math
import numbers
from typing import Optional, Union

import torch

from torch_harmonics.radial import fold_radius
from torch_harmonics.utils import check


def _reciprocal_or_zero(alpha_sum: torch.Tensor) -> torch.Tensor:
    """
    ``1 / alpha_sum``, or zero where ``alpha_sum`` is zero.

    An output point whose neighbourhood is empty -- possible across two grids when the
    cutoff is below the input spacing -- has an empty softmax sum. Every path, the
    references, the kernels and the distributed finalize, returns zero output and zero
    gradient for it instead of dividing by that zero.

    The zero sums are replaced before the division, not only masked after it: the reciprocal
    of a zero would give an infinite derivative, and the masked zero gradient times it a NaN
    in the backward, which anomaly detection rejects even though no input receives it.
    """
    populated = alpha_sum > 0
    safe = torch.where(populated, alpha_sum, torch.ones_like(alpha_sum))
    return torch.where(populated, safe.reciprocal(), torch.zeros_like(alpha_sum))


# Input validation. The shape contract is checked by torch_harmonics._field_contract,
# like every other layer's; only the batch and dtype checks are particular to attention.


def _check_batches_match(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
    """
    Check that key and value have the query's batch size.

    Attention does not broadcast the batch. Some paths happened to -- SDPA and the torch
    reference broadcast a key/value batch of one against the query's -- but the compiled
    kernels index one batch for all three, and on a product grid the radius is folded into
    the batch, after which a batch of one no longer broadcasts at all. A caller sharing
    keys and values across the batch expands them first, which makes the copy visible.
    """
    for name, tensor in (("key", key), ("value", value)):

        def message(name=name, tensor=tensor):
            return (
                f"Expected {name} with the query's batch size {query.shape[0]}, got {tensor.shape[0]}. Attention does not "
                f"broadcast the batch; expand {name} first, e.g. {name}.expand({query.shape[0]}, *{name}.shape[1:])"
            )

        check(tensor.shape[0] == query.shape[0], message)


def _check_dtypes_match(tensors) -> None:
    """
    Check that every tensor shares the first one's dtype.

    The kernels dispatch once, on q's scalar type, and then reinterpret_cast every
    activation pointer to that single element type. Mismatched inputs are therefore
    not merely rounded -- they are read as the wrong type, so a k/v tensor with a
    different dtype is silently misinterpreted rather than converted. This is the
    only place that turns it into an error.

    Like rank, dtype is static under dynamo (it is FakeTensor metadata, not data),
    so the comparison itself resolves at trace time into a guard rather than a graph
    break. Only the message needs care -- see below.
    """

    # The message is a plain literal: no f-string, no closure. Interpolating here
    # would put a dtype (and the loop's name variable) into the message, which is
    # what makes the enclosing forward untraceable. The identity of the offending
    # tensor is not lost -- the TORCH_CHECKs in the kernel entry points report it
    # with both actual dtypes, and this check only has to fire first.
    ref = tensors[0].dtype
    for tensor in tensors[1:]:
        check(tensor.dtype == ref, "all attention inputs must share a single dtype")


def _fold_radius_qkv(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor):
    """
    :func:`~torch_harmonics.radial.fold_radius` of the three attention inputs, keeping their aliasing.

    Self-attention binds all three names to one tensor, and the layers test that by
    identity to convert it once; folding each name separately would break the identity and
    copy the same tensor three times.
    """
    fquery = fold_radius(query)
    fkey = fquery if key is query else fold_radius(key)
    if value is query:
        fvalue = fquery
    elif value is key:
        fvalue = fkey
    else:
        fvalue = fold_radius(value)
    return fquery, fkey, fvalue


def _setup_context_attention_regular_optimized_backward(ctx, inputs, output):
    """
    Backward context for the compiled product-grid operator, which reads arcs.

    There were once one of these, shared with the torch reference, because both
    operators declared both forms of the neighbourhood and each ignored one. They now
    declare only what they read, so the input lists differ and so do these.
    """
    kw, vw, qw, ring_weights, seg, seg_off, nh, nlon_in, nlat_out, nlon_out = inputs
    ctx.save_for_backward(seg, seg_off, ring_weights, kw, vw, qw)
    ctx.nh = nh
    ctx.nlon_in = nlon_in
    ctx.nlat_out = nlat_out
    ctx.nlon_out = nlon_out


def _setup_context_attention_regular_reference_backward(ctx, inputs, output):
    """
    Backward context for the torch reference, which reads the column list.

    That it takes the columns and not the arcs is the whole of its value as a
    reference: the arcs are a derivation, and a reference that consumed them could not
    catch an error in deriving them. The signature now says so.
    """
    kw, vw, qw, ring_weights, col_idx, row_off, nh, nlon_in, nlat_out, nlon_out = inputs
    ctx.save_for_backward(col_idx, row_off, ring_weights, kw, vw, qw)
    ctx.nh = nh
    ctx.nlon_in = nlon_in
    ctx.nlat_out = nlat_out
    ctx.nlon_out = nlon_out


def _setup_context_attention_ragged_backward(ctx, inputs, output):
    """
    Backward context for the ragged optimized op.

    Two differences from the regular helper above. The neighbourhood is saved in arc
    form, with the ring tables -- both ragged backwards, CPU and CUDA, walk the arcs.

    The other is the three trailing outputs. The forward returns its softmax
    bookkeeping so the backward does not have to rebuild it, but that bookkeeping is
    not a function of the inputs in the differentiable sense: alpha_sum and qdotk_max
    are reduction statistics, and y_hi is the output over again, so a gradient routed
    through it would be counted twice. Marking them non-differentiable makes attempting
    any of that an error at the autograd level rather than a silently wrong number.
    """
    kw, vw, qw, ring_weights, psi_seg, psi_seg_off, ring_base, ring_size, nh, npoints_out = inputs
    y, y_hi, alpha_sum, qdotk_max = output

    ctx.save_for_backward(psi_seg, psi_seg_off, ring_base, ring_size, ring_weights, kw, vw, qw, y, y_hi, alpha_sum, qdotk_max)
    ctx.nh = nh
    ctx.npoints_out = npoints_out
    ctx.mark_non_differentiable(y_hi, alpha_sum, qdotk_max)


def _resolve_scale(scale: Optional[Union[float, torch.Tensor]], head_dim: int) -> Union[float, torch.Tensor]:
    """
    The attention logit scale, ``1/sqrt(head_dim)`` by default.

    A number is returned as a float. A tensor is returned as it is, so that an
    ``nn.Parameter`` is registered and trained by the layer that stores it; it must
    be 0-dimensional, since the two layers multiply it into queries of different
    layouts and anything larger would broadcast differently in each.

    Either way the value must be finite and positive. For a tensor this is checked
    once, here: what training does to a parameter afterwards is the optimizer's
    business. A meta tensor has no value to check.
    """
    if scale is None:
        return 1.0 / math.sqrt(head_dim)
    if isinstance(scale, torch.Tensor):
        if scale.dim() != 0:
            raise ValueError(f"a tensor scale must be 0-dimensional, got shape {tuple(scale.shape)}")
        if not scale.is_meta:
            value = float(scale.detach())
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"scale must be finite and positive, got a tensor holding {value}")
        return scale
    if isinstance(scale, bool) or not isinstance(scale, numbers.Real):
        raise TypeError(f"scale must be a real number or a 0-dimensional tensor, got {type(scale).__name__}")
    scale = float(scale)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale must be finite and positive, got {scale}")
    return scale


def _drop_inert_key_bias(module, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
    """
    Drop the key bias of checkpoints that predate its removal without qk-norm.

    Whatever its value, that bias never changed the output (see ``__init__``), so
    dropping it is exact and keeps such checkpoints loadable with ``strict=True``.
    """
    if module.k_bias is None:
        state_dict.pop(prefix + "k_bias", None)
