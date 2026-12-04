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

"""
Scaled dot-product attention over one block of keys, returning the log-sum-exp of its
logits, and its backward given the softmax statistics of all blocks.

This is what attention split over the keys needs, such as ring attention: every block
yields a partial output, normalized over its own keys, and the log-sum-exp of its
logits; :func:`merge_partial` folds them into the output over all keys. The backward
of one block, run with the final output and the final log-sum-exp, gives that block's
exact share of the gradients: the probabilities it recomputes are then normalized over
all keys, and the row sums of ``grad_out * out`` that the softmax backward subtracts are
those of the whole output.

PyTorch's public :func:`~torch.nn.functional.scaled_dot_product_attention` returns no
log-sum-exp, but the fused kernels behind it compute one and have it as an output of
their ATen ops, along with the backward ops that take it. :class:`SdpaStep` picks the
kernel the public function would, with :func:`torch._fused_sdp_choice` under whatever
:func:`~torch.nn.attention.sdpa_kernel` context the caller is in, and calls its ops;
a math implementation covers the rest.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend

# SDPBackend values as _fused_sdp_choice returns them, as ints
_MATH = int(SDPBackend.MATH)
_FLASH = int(SDPBackend.FLASH_ATTENTION)
_EFFICIENT = int(SDPBackend.EFFICIENT_ATTENTION)
_CUDNN = int(SDPBackend.CUDNN_ATTENTION)

# the fused kernels read a bias whose rows start at a multiple of this many elements, and
# the memory-efficient one a bias whose rows are padded to one too, as SDPA makes it for them
_BIAS_ALIGNMENT = 16


def _aligned_bias(bias: torch.Tensor) -> torch.Tensor:
    """
    A copy of the ``(1, 1, 1, nk)`` ``bias`` in a row padded to the fused kernels' alignment,
    as a view of its first ``nk`` entries. Always a copy: a block cut out of a longer row
    starts wherever it does, and both kernels fault on a misaligned start (cuDNN with a
    misaligned-address error that leaves the CUDA context unusable).
    """
    nk = bias.shape[-1]
    return F.pad(bias, (0, -nk % _BIAS_ALIGNMENT + _BIAS_ALIGNMENT))[..., :nk]


def _efficient_bias(bias: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """``bias`` as the memory-efficient kernel takes it: aligned, and expanded to ``(batch, heads, nq, nk)``, a view."""
    return _aligned_bias(bias).expand(query.shape[0], query.shape[1], query.shape[2], bias.shape[-1])


# the fused CUDA kernels take head sizes in multiples of this, as SDPA pads them for them
_HEAD_ALIGNMENT = 8


def _pad_head(x: torch.Tensor) -> torch.Tensor:
    """``x`` zero-padded along its last (head) dimension to a multiple of :data:`_HEAD_ALIGNMENT`; ``x`` itself if it is one."""
    pad = -x.shape[-1] % _HEAD_ALIGNMENT
    return x if pad == 0 else F.pad(x, (0, pad))


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    """What partial results are kept and merged in: float32, or float64 for float64 inputs."""
    return torch.promote_types(dtype, torch.float32)


class SdpaStep:
    """
    Attention of one fixed set of queries to blocks of keys, with log-sum-exp, and its backward.

    The kernel is chosen once, for the queries and the first block, as SDPA would choose
    it in the caller's :func:`~torch.nn.attention.sdpa_kernel` context, and used for every
    block: the blocks of one ring differ only in their number of keys, and forward and
    backward of a block have to use the same kernel. Without dropout, and without a causal
    mask, which a block of keys has no use for.

    Parameters
    ----------
    query, key, value : torch.Tensor
        ``(batch, heads, nq, c_k)``, a first block ``(batch, heads, nk, c_k / c_v)``; of
        one dtype.
    bias : torch.Tensor or None
        An additive mask over the keys of that block, ``(1, 1, 1, nk)`` in the dtype of
        the query, or ``None``.
    scale : float
        The softmax scale.
    """

    def __init__(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, bias: Optional[torch.Tensor], scale: float):
        self.scale = scale
        self.nq = query.shape[-2]
        choice = torch.ops.aten._fused_sdp_choice(query, key, value, bias, 0.0, False, scale=scale)
        if query.device.type == "cpu":
            # on CPU, the flash kernel takes a mask; anything else is the math path
            self.backend = _FLASH if choice == _FLASH else _MATH
        else:
            self.backend = choice if choice in (_FLASH, _EFFICIENT, _CUDNN) else _MATH

    def _padded(self, query: torch.Tensor) -> bool:
        """Whether the kernel needs the head sizes padded: the fused CUDA kernels take multiples of 8 only."""
        return query.device.type == "cuda" and self.backend in (_FLASH, _EFFICIENT, _CUDNN)

    def forward(self, query, key, value, bias) -> Tuple[torch.Tensor, torch.Tensor, tuple]:
        """
        Attention of ``query`` to one block.

        Returns
        -------
        out : torch.Tensor
            ``(batch, heads, nq, c_v)`` in the dtype of the query, normalized over the block.
        lse : torch.Tensor
            The kernel's log-sum-exp, in its own layout; :meth:`lse_view` reads it as
            ``(batch, heads, nq)``, float32 or, for float64 inputs, float64.
        state : tuple
            What :meth:`backward` needs of this block besides the inputs.
        """
        if self._padded(query):
            # zeros added to queries and keys leave the logits as they are, and zeros added to
            # the values give zero output channels, cut off again
            out, lse, state = self._forward(_pad_head(query), _pad_head(key), _pad_head(value), bias)
            return out[..., : value.shape[-1]], lse, state
        return self._forward(query, key, value, bias)

    def _forward(self, query, key, value, bias) -> Tuple[torch.Tensor, torch.Tensor, tuple]:
        scale = self.scale
        if self.backend == _CUDNN:
            cbias = None if bias is None else _aligned_bias(bias)
            out, lse, cum_q, cum_k, max_q, max_k, seed, offset, _ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                query, key, value, cbias, True, 0.0, False, False, scale=scale
            )
            return out, lse, (cbias, cum_q, cum_k, max_q, max_k, seed, offset)
        if self.backend == _EFFICIENT:
            ebias = None if bias is None else _efficient_bias(bias, query)
            out, lse, seed, offset = torch.ops.aten._scaled_dot_product_efficient_attention(query, key, value, ebias, True, 0.0, False, scale=scale)
            return out, lse, (ebias, seed, offset)
        if self.backend == _FLASH and query.device.type == "cpu":
            out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(query, key, value, 0.0, False, attn_mask=bias, scale=scale)
            return out, lse, ()
        if self.backend == _FLASH:
            out, lse, cum_q, cum_k, max_q, max_k, rng_state, unused, _ = torch.ops.aten._scaled_dot_product_flash_attention(query, key, value, 0.0, False, False, scale=scale)
            return out, lse, (cum_q, cum_k, max_q, max_k, rng_state, unused)
        # math, in float32 at least
        acc_dtype = _acc_dtype(query.dtype)
        logits = torch.matmul(query.to(acc_dtype), key.to(acc_dtype).transpose(-2, -1)) * scale
        if bias is not None:
            logits = logits + bias.to(acc_dtype)
        lse = torch.logsumexp(logits, dim=-1)
        out = torch.matmul(torch.exp(logits - lse.unsqueeze(-1)), value.to(acc_dtype))
        return out.to(query.dtype), lse, ()

    def lse_view(self, lse: torch.Tensor) -> torch.Tensor:
        """The kernel's log-sum-exp as ``(batch, heads, nq)``: a view, so that writing to it writes the kernel's layout."""
        if lse.dim() == 4:
            # cuDNN: (batch, heads, nq, 1)
            lse = lse.squeeze(-1)
        # the memory-efficient kernel pads the query axis
        return lse[..., : self.nq]

    def backward(self, grad_out, query, key, value, bias, out, lse, state) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The gradients of one block given ``out`` and ``lse`` of the attention over all
        blocks, ``lse`` in the layout of :meth:`forward`'s; ``state`` is the block's own.
        In the dtypes of the inputs.
        """
        if self._padded(query):
            # the output and its gradient padded with zeros as the values are: the row sums of
            # their product, which the softmax backward needs, are unchanged
            pq, pk, pv = _pad_head(query), _pad_head(key), _pad_head(value)
            dq, dk, dv = self._backward(_pad_head(grad_out), pq, pk, pv, bias, _pad_head(out), lse, state)
            return dq[..., : query.shape[-1]], dk[..., : key.shape[-1]], dv[..., : value.shape[-1]]
        return self._backward(grad_out, query, key, value, bias, out, lse, state)

    def _backward(self, grad_out, query, key, value, bias, out, lse, state) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scale = self.scale
        if self.backend == _CUDNN:
            cbias, cum_q, cum_k, max_q, max_k, seed, offset = state
            return torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
                grad_out, query, key, value, out, lse, seed, offset, cbias, cum_q, cum_k, max_q, max_k, 0.0, False, scale=scale
            )
        if self.backend == _EFFICIENT:
            ebias, seed, offset = state
            dq, dk, dv, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
                grad_out, query, key, value, ebias, out, lse, seed, offset, 0.0, [True, True, True, False], False, scale=scale
            )
            return dq, dk, dv
        if self.backend == _FLASH and query.device.type == "cpu":
            return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(grad_out, query, key, value, out, lse, 0.0, False, attn_mask=bias, scale=scale)
        if self.backend == _FLASH:
            cum_q, cum_k, max_q, max_k, rng_state, unused = state
            return torch.ops.aten._scaled_dot_product_flash_attention_backward(
                grad_out, query, key, value, out, lse, cum_q, cum_k, max_q, max_k, 0.0, False, rng_state, unused, scale=scale
            )
        # math, in float32 at least: p = exp(logits - lse) with the lse of all blocks,
        # dS = p * (dP - rowsum(dO * O)) with the output of all blocks
        acc_dtype = _acc_dtype(query.dtype)
        qf, kf, vf, go = query.to(acc_dtype), key.to(acc_dtype), value.to(acc_dtype), grad_out.to(acc_dtype)
        logits = torch.matmul(qf, kf.transpose(-2, -1)) * scale
        if bias is not None:
            logits = logits + bias.to(acc_dtype)
        p = torch.exp(logits - lse.to(acc_dtype).unsqueeze(-1))
        dv = torch.matmul(p.transpose(-2, -1), go)
        dp = torch.matmul(go, vf.transpose(-2, -1))
        ds = p * (dp - (go * out.to(acc_dtype)).sum(dim=-1, keepdim=True)) * scale
        dq = torch.matmul(ds, kf)
        dk = torch.matmul(ds.transpose(-2, -1), qf)
        return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype)


def merge_partial(out: Optional[torch.Tensor], lse: Optional[torch.Tensor], out_block: torch.Tensor, lse_block: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fold the attention over one more block into the running one.

    ``out`` ``(batch, heads, nq, c_v)`` and ``lse`` ``(batch, heads, nq)``, float32 or
    float64 for float64 blocks, are the attention over the blocks so far, ``None`` before the first; ``out_block`` and
    ``lse_block`` the attention over the next block. Returns the attention over all of
    them, the output a weighted mean of the two, each with its share of the softmax mass.
    """
    acc_dtype = _acc_dtype(out_block.dtype)
    out_block = out_block.to(acc_dtype)
    lse_block = lse_block.to(acc_dtype)
    if out is None:
        return out_block, lse_block.clone()
    lse_new = torch.logaddexp(lse, lse_block)
    # a row with no mass in either (every logit -inf) keeps a NaN-free zero
    w_old = torch.exp(lse - lse_new).nan_to_num_(0.0).unsqueeze(-1)
    w_new = torch.exp(lse_block - lse_new).nan_to_num_(0.0).unsqueeze(-1)
    return out * w_old + out_block * w_new, lse_new


__all__ = ["SdpaStep", "merge_partial"]
