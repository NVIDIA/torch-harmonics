# coding=utf-8

# SPDX-FileCopyrightText: Copyright (c) 2026 The torch-harmonics Authors. All rights reserved.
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


"""Summing the parameter gradients of spatially distributed models over the ranks that share each parameter."""

from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from .utils import azimuth_group, polar_group, spatial_group

#: The process groups a parameter's gradient can be summed over, by the name a layer gives it
#: in its ``_gradient_reduction``; ``None`` there means the parameter is not shared.
_GROUPS = {"spatial": spatial_group, "polar": polar_group, "azimuth": azimuth_group}


def gradient_reduction(module: nn.Module, name: str) -> Optional[str]:
    r"""
    The process group the gradient of parameter ``name`` of ``module`` has to be summed over.

    This is the rule :func:`reduce_parameter_gradients` and :func:`broadcast_parameters` follow,
    for frameworks that reduce the gradients themselves, for example in a communication hook of
    :class:`~torch.nn.parallel.DistributedDataParallel`:

    - ``"spatial"``: every spatial rank holds the parameter alike, so its gradient is summed
      over :func:`spatial_group`. This is the default, for every parameter of a layer that
      states no rule, which includes every layer that is not a distributed one.
    - ``"polar"`` or ``"azimuth"``: the parameter is split across the ranks of the other
      axis, so its gradient is summed over :func:`polar_group` or :func:`azimuth_group` only.
    - ``None``: each rank holds its own piece, and the gradient is not summed.

    The rule does not depend on the process grid: on a single rank along an axis, summing over
    it does nothing. A distributed layer whose parameters are not all held alike states their
    rules in a dictionary ``_gradient_reduction`` from parameter name to group name.

    Parameters
    ----------
    module : torch.nn.Module
        The module that holds the parameter itself, not one of its parents.
    name : str
        The name of the parameter in ``module``, without a prefix, as
        ``module.named_parameters(recurse=False)`` gives it.

    Returns
    -------
    str or None
        ``"spatial"``, ``"polar"``, ``"azimuth"`` or ``None``.

    Raises
    ------
    ValueError
        If ``module`` has no parameter ``name`` of its own, or if the layer states a rule that
        is none of the above.

    Examples
    --------
    The rule of every parameter of a model::

        for mod_name, mod in model.named_modules():
            for name, param in mod.named_parameters(recurse=False):
                group = thd.gradient_reduction(mod, name)
    """
    if name not in dict(module.named_parameters(recurse=False)):
        raise ValueError(f"{type(module).__name__} has no parameter {name!r} of its own; pass the module that holds it, and the name without a prefix")
    group = getattr(module, "_gradient_reduction", {}).get(name, "spatial")
    if group is not None and group not in _GROUPS:
        raise ValueError(f"{type(module).__name__}.{name} asks for its gradient to be summed over {group!r}, which is none of {', '.join(_GROUPS)} or None")
    return group


@torch.compiler.disable()
def reduce_parameter_gradients(module: nn.Module) -> None:
    r"""
    Sum the parameter gradients of ``module`` over the spatial ranks that share each parameter.

    Each spatial rank holds a piece of every field, so the gradient a backward pass leaves in a
    parameter is only the contribution of this rank's points. Call this after the backward pass
    and before the optimizer step to complete them, in place:

    - A parameter every spatial rank holds alike, such as the weights of the DISCO
      convolutions, of the attention layers and of every layer of the model that is not a
      distributed layer, has its gradient summed over :func:`spatial_group`.
    - A parameter a distributed layer splits across ranks has its gradient summed over the
      ranks that share its piece, or not at all; :class:`DistributedSpectralConvS2` splits its
      weights along the degrees across the polar ranks, and its ``"diagonal"`` weights and
      spectral bias along the orders across the azimuth ranks as well.

    Data parallelism over replicas of the spatial decomposition is separate: average the
    gradients across replicas as usual, for example with
    :class:`~torch.nn.parallel.DistributedDataParallel` over a group of the ranks that hold
    the same piece of the field. The two commute.

    Gradients are summed in one all-reduce per process group and dtype, complex gradients as
    their real views, after a small one in which the ranks agree on which parameters have a
    gradient: a part of the model used on some ranks' tiles only has its gradient summed, the
    other ranks contributing zeros and receiving the sum, and a parameter without a gradient on
    every rank is left without one. The parameters, and which require a gradient, have to be
    the same on all ranks. Outside a spatial decomposition, or on a single spatial rank, this
    does nothing.

    Parameters
    ----------
    module : torch.nn.Module
        The model, or any part of it. Each parameter is reduced once, however many modules
        share it.

    Examples
    --------
    One training step on a spatially distributed model::

        loss = loss_fn(model(x_local), y_local)
        loss.backward()
        thd.reduce_parameter_gradients(model)
        optimizer.step()
    """
    # every trainable parameter, by the group its gradient is summed over, in the same order on
    # every rank: the model is the same on all of them, but which parameters have a gradient
    # need not be, for a part of the model used on some ranks' tiles only
    groups: Dict[str, List[nn.Parameter]] = {}
    seen = set()
    for mod in module.modules():
        for name, param in mod.named_parameters(recurse=False):
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            group = gradient_reduction(mod, name)
            if group is None:
                continue
            groups.setdefault(group, []).append(param)

    for group_name, params in groups.items():
        group = _GROUPS[group_name]()
        if group is None or dist.get_world_size(group) == 1:
            continue
        # agree on which parameters have a gradient on any rank: those are summed, a rank
        # without one contributing zeros; the others are left without a gradient everywhere
        device = params[0].device
        used = torch.tensor([p.grad is not None for p in params], dtype=torch.uint8, device=device)
        dist.all_reduce(used, op=dist.ReduceOp.MAX, group=group)
        by_dtype: Dict[torch.dtype, List[nn.Parameter]] = {}
        for param, any_rank in zip(params, used.tolist()):
            if any_rank:
                if param.grad is None:
                    param.grad = torch.zeros_like(param)
                by_dtype.setdefault(param.dtype, []).append(param)
        for members in by_dtype.values():
            grads = [torch.view_as_real(p.grad) if p.grad.is_complex() else p.grad for p in members]
            flat = _flatten_dense_tensors(grads)
            dist.all_reduce(flat, group=group)
            for grad, summed in zip(grads, _unflatten_dense_tensors(flat, grads)):
                grad.copy_(summed)


@torch.compiler.disable()
def broadcast_parameters(module: nn.Module) -> None:
    r"""
    Make every parameter of ``module`` start alike on the spatial ranks that share it.

    Call this once after building a spatially distributed model, before training. Seeding
    every rank alike is not enough: building a distributed layer can draw a different number
    of random values on each rank, :class:`DistributedSpectralConvS2` for instance initializes
    only this rank's piece of its weights, so every layer built after it would start
    differently on each rank. This copies each shared parameter from one rank to the others,
    in place, by the rules of :func:`reduce_parameter_gradients`:

    - a parameter every spatial rank holds alike is broadcast from the first rank of
      :func:`spatial_group`;
    - a parameter split across one axis is broadcast within the group of the other, from its
      first rank;
    - a parameter each rank holds alone is left as it is.

    Buffers are not touched: those of the distributed layers, such as their sparsity
    patterns, belong to their rank. Replicas of the decomposition, for data parallelism, are
    separate as well: synchronize them as usual, for example by building
    :class:`~torch.nn.parallel.DistributedDataParallel` over a data-parallel group, which
    broadcasts the parameters of the replica's first rank.

    Parameters
    ----------
    module : torch.nn.Module
        The model, or any part of it. Each parameter is broadcast once, however many modules
        share it.
    """
    seen = set()
    for mod in module.modules():
        for name, param in mod.named_parameters(recurse=False):
            if id(param) in seen:
                continue
            seen.add(id(param))
            group_name = gradient_reduction(mod, name)
            if group_name is None:
                continue
            group = _GROUPS[group_name]()
            if group is None or dist.get_world_size(group) == 1:
                continue
            with torch.no_grad():
                data = torch.view_as_real(param) if param.is_complex() else param
                dist.broadcast(data, src=dist.get_global_rank(group, 0), group=group)


__all__ = ["broadcast_parameters", "gradient_reduction", "reduce_parameter_gradients"]
