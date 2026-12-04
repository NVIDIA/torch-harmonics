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
The block-wise attention behind the ring of DistributedAttentionS2, on one process: the
keys split into blocks of uneven sizes, attended to block by block and merged, and every
block's backward run with the merged output and log-sum-exp, against SDPA over all keys.

Every SDPA kernel is reached here, which the distributed tests cannot do on one GPU: the
ring needs a rank per device, and gloo, which the CPU runs use, moves no CUDA tensors.
"""

import contextlib
import unittest

import torch
import torch.nn.functional as F
from parameterized import parameterized
from testutils import amp_ulps, compare_tensors, set_seed
from torch.nn.attention import SDPBackend, sdpa_kernel

from torch_harmonics.distributed._sdpa_lse import SdpaStep, merge_partial

_CUDA = torch.cuda.is_available()

#: what each case allows SDPA, in order of priority: the dispatch the layer uses with a
#: mask (cuDNN first), and every fused kernel and the math path on its own
_BACKENDS = {
    "default": None,
    "cudnn-first": [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
    "flash": [SDPBackend.FLASH_ATTENTION],
    "efficient": [SDPBackend.EFFICIENT_ATTENTION],
    "cudnn": [SDPBackend.CUDNN_ATTENTION],
    "math": [SDPBackend.MATH],
}

#: the backends a case may end in, for the check that it got the one it asked for
_CHOSEN = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION, "math": SDPBackend.MATH}


def _cases():
    cases = []
    # head sizes the fused kernels take as they are, and one SDPA pads for them
    for channels in (64, 4):
        for masked in (False, True):
            for dtype in (torch.float32, torch.float64):
                cases.append(("cpu", dtype, masked, "default", channels))
            if _CUDA:
                for dtype in (torch.float32, torch.bfloat16, torch.float16):
                    # in half precision, neither cuDNN nor the memory-efficient kernel takes a
                    # head size below 8, in SDPA either; FlashAttention does, padded
                    unaligned_half = channels % 8 != 0 and dtype != torch.float32
                    for backends in ("cudnn-first", "math") if unaligned_half else ("cudnn-first", "efficient", "math"):
                        cases.append(("cuda", dtype, masked, backends, channels))
                    if dtype != torch.float32:
                        # FlashAttention takes no mask, cuDNN no float32
                        if not unaligned_half:
                            cases.append(("cuda", dtype, masked, "cudnn", channels))
                        if not masked:
                            cases.append(("cuda", dtype, masked, "flash", channels))
    return cases


def _skip_unless_available(backends, device):
    """
    Skip a case that allows only cuDNN attention or only FlashAttention where that kernel
    cannot run; the fallback and math cases run everywhere.
    """
    if backends == "flash" and torch.cuda.get_device_capability(device) < (8, 0):
        raise unittest.SkipTest("FlashAttention needs sm_80 or newer")
    if backends == "cudnn":
        # whether cuDNN attention runs here (it needs sm_80 and cuDNN 9) is SDPA's to decide;
        # ask it with a masked call rather than duplicating its checks
        q = torch.randn(1, 1, 8, 16, device=device, dtype=torch.bfloat16)
        try:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                F.scaled_dot_product_attention(q, q, q, attn_mask=torch.zeros(1, 1, 1, 8, device=device, dtype=torch.bfloat16))
        except RuntimeError:
            raise unittest.SkipTest("cuDNN attention is not available on this device")


def _ulps(dtype):
    """
    ULP budget, of max|ref| in ``dtype``, against float64 SDPA. The fused kernels accumulate
    in float32 whatever the inputs, so in float32 they alone are some ULPs off, and splitting
    the keys rounds every block's partial output once more before the blocks are merged.
    Measured on GB10 and CPU: up to 0.7 ULPs in fp16/bf16, up to 14 in float32 (the
    memory-efficient kernel with a mask), up to 8 in float64.
    """
    return amp_ulps(dtype) or 32.0


class TestSdpaLse(unittest.TestCase):
    @parameterized.expand(_cases(), skip_on_empty=True)
    def test_blocks_match_sdpa(self, device, dtype, masked, backends, channels, nq=200, blocks=(97, 150, 64), batch=2, heads=4):
        """Merged output and per-block gradients against float64 SDPA over all keys."""
        if device == "cuda":
            _skip_unless_available(backends, torch.device(device, torch.cuda.current_device()))
        set_seed(333)
        nk = sum(blocks)
        q = torch.randn(batch, heads, nq, channels, device=device, dtype=dtype)
        k = torch.randn(batch, heads, nk, channels, device=device, dtype=dtype)
        v = torch.randn(batch, heads, nk, channels, device=device, dtype=dtype)
        # a log-weight mask as the layer has one, at most 0
        bias = (-3 * torch.rand(1, 1, 1, nk, device=device)).to(dtype) if masked else None
        grad_out = torch.randn(batch, heads, nq, channels, device=device, dtype=dtype)
        scale = channels**-0.5

        refs = [t.detach().double().requires_grad_() for t in (q, k, v)]
        ref = F.scaled_dot_product_attention(*refs, attn_mask=None if bias is None else bias.double(), scale=scale)
        ref.backward(grad_out.double())

        k_blocks, v_blocks = k.split(blocks, dim=2), v.split(blocks, dim=2)
        b_blocks = (None,) * len(blocks) if bias is None else bias.split(blocks, dim=-1)
        allowed = _BACKENDS[backends]
        with sdpa_kernel(allowed, set_priority=True) if allowed else contextlib.nullcontext():
            step = SdpaStep(q, k_blocks[0], v_blocks[0], b_blocks[0], scale)
        if backends in _CHOSEN:
            self.assertEqual(step.backend, int(_CHOSEN[backends]))

        out = lse = None
        lse_raw, states = None, []
        for kb, vb, bb in zip(k_blocks, v_blocks, b_blocks):
            out_block, lse_block, state = step.forward(q, kb, vb, bb)
            lse_raw = lse_block if lse_raw is None else lse_raw
            states.append(state)
            out, lse = merge_partial(out, lse, out_block, step.lse_view(lse_block))
        out = out.to(dtype)
        step.lse_view(lse_raw).copy_(lse)

        dq = 0
        dks, dvs = [], []
        for kb, vb, bb, state in zip(k_blocks, v_blocks, b_blocks, states):
            dq_block, dk_block, dv_block = step.backward(grad_out, q, kb, vb, bb, out, lse_raw, state)
            # summed in float32 at least, as the ring sums it
            dq = dq + dq_block.to(torch.promote_types(dtype, torch.float32))
            dks.append(dk_block)
            dvs.append(dv_block)

        ulps = _ulps(dtype)
        self.assertTrue(compare_tensors("output", out.double(), ref.detach(), atol=0.0, rtol=0.0, ulps=ulps, eps_dtype=dtype), "output")
        for name, x, r in (("dq", dq, refs[0].grad), ("dk", torch.cat(dks, dim=2), refs[1].grad), ("dv", torch.cat(dvs, dim=2), refs[2].grad)):
            self.assertTrue(compare_tensors(name, x.double(), r, atol=0.0, rtol=0.0, ulps=ulps, eps_dtype=dtype), name)

    def test_merge_of_one_block_is_that_block(self):
        """The first block is taken as it is, in float32."""
        out = torch.randn(1, 2, 3, 4, dtype=torch.bfloat16)
        lse = torch.randn(1, 2, 3)
        merged, merged_lse = merge_partial(None, None, out, lse)
        self.assertEqual(merged.dtype, torch.float32)
        self.assertTrue(torch.equal(merged, out.float()))
        self.assertTrue(torch.equal(merged_lse, lse))


if __name__ == "__main__":
    unittest.main()
