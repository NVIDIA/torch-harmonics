# coding=utf-8

# SPDX-FileCopyrightText: Copyright (c) 2024 The torch-harmonics Authors. All rights reserved.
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

import torch
import torch.amp as amp
import torch.nn as nn

from torch_harmonics import DiscreteContinuousConvS2, InverseRealSHT, RealSHT, ResampleS2
from torch_harmonics.examples.models._layers import (
    MLP,
    DropPath,
    LearnablePositionEmbedding,
    SequencePositionEmbedding,
    SpectralPositionEmbedding,
    _compute_cutoff_radius,
    spectral_conv,
)
from torch_harmonics.grid import require_regular_grid


# heuristic for finding theta_cutoff
class DiscreteContinuousEncoder(nn.Module):
    """
    Discrete-continuous encoder for spherical neural operators.

    A single :class:`~torch_harmonics.DiscreteContinuousConvS2` from ``grid_in`` to ``grid_out``,
    usually a downsampling one. The cutoff radius of the filters is set by a heuristic from
    ``grid_in.nlat``, ``kernel_shape`` and ``basis_type``.

    Parameters
    ----------
    grid_in : RegularGridS2
        Grid of the input field.
    grid_out : RegularGridS2
        Grid of the output field, usually coarser.
    inp_chans : int, optional
        Number of input channels, by default 2
    out_chans : int, optional
        Number of output channels, by default 2
    kernel_shape : int or tuple of int, optional
        Kernel shape of the filter basis, by default (3, 3); an int for ``"zernike"``
    basis_type : str, optional
        Filter basis type: ``"piecewise linear"``, ``"harmonic"``, ``"fourier-bessel"`` or ``"zernike"``, by default "harmonic"
    groups : int, optional
        Number of groups for grouped convolution, by default 1
    bias : bool, optional
        Whether the convolution learns a bias, by default False
    """

    def __init__(
        self,
        grid_in,
        grid_out,
        inp_chans=2,
        out_chans=2,
        kernel_shape=(3, 3),
        basis_type="harmonic",
        groups=1,
        bias=False,
    ):
        super().__init__()

        # set up local convolution
        self.conv = DiscreteContinuousConvS2(
            grid_in,
            grid_out,
            inp_chans,
            out_chans,
            kernel_shape=kernel_shape,
            basis_type=basis_type,
            groups=groups,
            bias=bias,
            theta_cutoff=_compute_cutoff_radius(grid_in.nlat, kernel_shape, basis_type),
        )

    def forward(self, x):
        """
        Apply the encoder. The convolution runs in float32 with CUDA autocast disabled.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, inp_chans, *grid_in.shape)``

        Returns
        -------
        torch.Tensor
            Output of shape ``(batch, out_chans, *grid_out.shape)``, in the dtype of ``x``
        """

        dtype = x.dtype

        with amp.autocast(device_type="cuda", enabled=False):
            x = x.float()
            x = self.conv(x)
            x = x.to(dtype=dtype)

        return x


class DiscreteContinuousDecoder(nn.Module):
    """
    Discrete-continuous decoder for spherical neural operators.

    Upsamples from ``grid_in`` to ``grid_out``, by a spherical harmonic transform round trip or by
    :class:`~torch_harmonics.ResampleS2` interpolation, followed by a
    :class:`~torch_harmonics.DiscreteContinuousConvS2` on ``grid_out``. The cutoff radius of the filters
    is set by a heuristic from ``grid_in.nlat``, ``kernel_shape`` and ``basis_type``: sized on the coarse input
    grid, whose resolution is all the upsampled field carries, although the convolution runs on ``grid_out``.

    Parameters
    ----------
    grid_in : RegularGridS2
        Grid of the input field, usually the coarser one.
    grid_out : RegularGridS2
        Grid of the output field.
    inp_chans : int, optional
        Number of input channels, by default 2
    out_chans : int, optional
        Number of output channels, by default 2
    kernel_shape : int or tuple of int, optional
        Kernel shape of the filter basis, by default (3, 3); an int for ``"zernike"``
    basis_type : str, optional
        Filter basis type: ``"piecewise linear"``, ``"harmonic"``, ``"fourier-bessel"`` or ``"zernike"``, by default "harmonic"
    groups : int, optional
        Number of groups for grouped convolution, by default 1
    bias : bool, optional
        Whether the convolution learns a bias, by default False
    upsample_sht : bool, optional
        Whether to upsample with ``ISHT(SHT(x))`` at the full resolution of ``grid_in``; otherwise with
        bilinear interpolation by :class:`~torch_harmonics.ResampleS2`, by default False
    """

    def __init__(
        self,
        grid_in,
        grid_out,
        inp_chans=2,
        out_chans=2,
        kernel_shape=(3, 3),
        basis_type="harmonic",
        groups=1,
        bias=False,
        upsample_sht=False,
    ):
        super().__init__()

        # set up upsampling
        if upsample_sht:
            self.sht = RealSHT(grid_in).float()
            self.isht = InverseRealSHT(grid_out, lmax=self.sht.lmax, mmax=self.sht.mmax).float()
            self.upsample = nn.Sequential(self.sht, self.isht)
        else:
            self.upsample = ResampleS2(grid_in, grid_out)

        # set up DISCO convolution
        self.conv = DiscreteContinuousConvS2(
            grid_out,
            grid_out,
            inp_chans,
            out_chans,
            kernel_shape=kernel_shape,
            basis_type=basis_type,
            groups=groups,
            bias=bias,
            # the support is sized on the coarse input grid: the upsampled field carries only its resolution
            theta_cutoff=_compute_cutoff_radius(grid_in.nlat, kernel_shape, basis_type),
        )

    def forward(self, x):
        """
        Apply the decoder. The upsampling and convolution run in float32 with CUDA autocast disabled.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, inp_chans, *grid_in.shape)``

        Returns
        -------
        torch.Tensor
            Output of shape ``(batch, out_chans, *grid_out.shape)``, in the dtype of ``x``
        """

        dtype = x.dtype

        with amp.autocast(device_type="cuda", enabled=False):
            x = x.float()
            x = self.upsample(x)
            x = self.conv(x)
            x = x.to(dtype=dtype)

        return x


class SphericalNeuralOperatorBlock(nn.Module):
    """
    A single block of the local spherical neural operator, around a DISCO convolution or the
    library's :class:`~torch_harmonics.SpectralConvS2`.

    The block applies the convolution, a normalization, an optional inner skip, an optional MLP,
    drop path, and an optional outer skip. Unlike :class:`SphericalFourierNeuralOperatorBlock`, the
    skips take the input as it is, so ``grid_in`` and ``grid_out`` must be the same grid when a skip is used.

    Parameters
    ----------
    grid_in : RegularGridS2
        Grid of the block's input
    grid_out : RegularGridS2
        Grid of the block's output
    input_dim : int
        Number of input channels
    output_dim : int
        Number of output channels of the convolution. The MLP maps them back to ``input_dim``,
        so with ``use_mlp=True`` the block returns ``input_dim`` channels.
    lmax : int
        Maximum degree (non-inclusive) of the spectral convolution, used with ``conv_type="global"``
    mmax : int
        Maximum order (non-inclusive) of the spectral convolution, used with ``conv_type="global"``
    conv_type : str, optional
        ``"local"`` for a :class:`~torch_harmonics.DiscreteContinuousConvS2`, ``"global"`` for a
        spectral convolution, by default "local"
    mlp_ratio : float, optional
        Ratio of the MLP hidden channels to ``output_dim``, by default 2.0
    drop_rate : float, optional
        Dropout rate inside the MLP, by default 0.0
    drop_path : float, optional
        Drop path (stochastic depth) rate, by default 0.0
    act_layer : type, optional
        Activation layer class used in the MLP, by default ``nn.GELU``. ``nn.Identity`` also changes
        the gain of the weight initialization.
    norm_layer : str, optional
        Normalization after the convolution: ``"layer_norm"``, ``"instance_norm"`` or ``"none"``, by default "none"
    inner_skip : str, optional
        Skip connection around the convolution: ``"none"``, ``"identity"`` or ``"linear"`` (1x1 convolution), by default "none"
    outer_skip : str, optional
        Skip connection around the whole block: ``"none"``, ``"identity"`` or ``"linear"`` (1x1 convolution), by default "identity"
    use_mlp : bool, optional
        Whether to apply an MLP after the convolution, by default True
    disco_kernel_shape : int or tuple of int, optional
        Kernel shape of the DISCO filter basis, by default (3, 3); an int for ``"zernike"``
    disco_basis_type : str, optional
        Filter basis type of the DISCO convolution: ``"piecewise linear"``, ``"harmonic"``, ``"fourier-bessel"`` or ``"zernike"``, by default "harmonic"
    bias : bool, optional
        Whether the convolution learns a bias (a spectral bias for ``conv_type="global"``), by default False

    Raises
    ------
    ValueError
        If ``conv_type`` or a skip type is unknown, if an ``"identity"`` skip is requested with
        ``input_dim != output_dim``, or if ``outer_skip="linear"`` without an MLP has ``input_dim != output_dim``.
    NotImplementedError
        If ``norm_layer`` is unknown.
    """

    def __init__(
        self,
        grid_in,
        grid_out,
        input_dim,
        output_dim,
        lmax,
        mmax,
        conv_type="local",
        mlp_ratio=2.0,
        drop_rate=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer="none",
        inner_skip="none",
        outer_skip="identity",
        use_mlp=True,
        disco_kernel_shape=(3, 3),
        disco_basis_type="harmonic",
        bias=False,
    ):
        super().__init__()

        if act_layer == nn.Identity:
            gain_factor = 1.0
        else:
            gain_factor = 2.0

        if inner_skip == "linear" or inner_skip == "identity":
            gain_factor /= 2.0

        # convolution layer
        if conv_type == "local":
            theta_cutoff = 2.0 * _compute_cutoff_radius(grid_in.nlat, disco_kernel_shape, disco_basis_type)
            self.local_conv = DiscreteContinuousConvS2(
                grid_in,
                grid_out,
                input_dim,
                output_dim,
                kernel_shape=disco_kernel_shape,
                basis_type=disco_basis_type,
                bias=bias,
                theta_cutoff=theta_cutoff,
            )
        elif conv_type == "global":
            self.global_conv = spectral_conv(grid_in, grid_out, input_dim, output_dim, lmax, mmax, gain=gain_factor, bias=bias)
        else:
            raise ValueError(f"Unknown convolution type {conv_type}")

        if inner_skip == "linear":
            self.inner_skip = nn.Conv2d(input_dim, output_dim, 1, 1)
            nn.init.normal_(self.inner_skip.weight, std=math.sqrt(gain_factor / input_dim))
        elif inner_skip == "identity":
            if input_dim != output_dim:
                raise ValueError(f"inner_skip='identity' requires input_dim == output_dim, got input_dim={input_dim}, output_dim={output_dim}")
            self.inner_skip = nn.Identity()
        elif inner_skip == "none":
            pass
        else:
            raise ValueError(f"Unknown skip connection type {inner_skip}")

        # normalisation layer
        if norm_layer == "layer_norm":
            self.norm = nn.LayerNorm(normalized_shape=grid_out.shape, eps=1e-6)
        elif norm_layer == "instance_norm":
            self.norm = nn.InstanceNorm2d(num_features=output_dim, eps=1e-6, affine=True, track_running_stats=False)
        elif norm_layer == "none":
            self.norm = nn.Identity()
        else:
            raise NotImplementedError(f"Error, normalization {norm_layer} not implemented.")

        # dropout
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        gain_factor = 1.0
        if outer_skip == "linear" or outer_skip == "identity":
            gain_factor /= 2.0

        if use_mlp == True:
            mlp_hidden_dim = int(output_dim * mlp_ratio)
            self.mlp = MLP(
                in_features=output_dim,
                out_features=input_dim,
                hidden_features=mlp_hidden_dim,
                act_layer=act_layer,
                drop_rate=drop_rate,
                checkpointing=False,
                gain=gain_factor,
            )

        if outer_skip == "linear":
            # only the MLP maps the branch back to input_dim, the channels of the outer skip
            if not use_mlp and input_dim != output_dim:
                raise ValueError(f"outer_skip='linear' without an MLP requires input_dim == output_dim, got input_dim={input_dim}, output_dim={output_dim}")
            self.outer_skip = nn.Conv2d(input_dim, input_dim, 1, 1)
            torch.nn.init.normal_(self.outer_skip.weight, std=math.sqrt(gain_factor / input_dim))
        elif outer_skip == "identity":
            if input_dim != output_dim:
                raise ValueError(f"outer_skip='identity' requires input_dim == output_dim, got input_dim={input_dim}, output_dim={output_dim}")
            self.outer_skip = nn.Identity()
        elif outer_skip == "none":
            pass
        else:
            raise ValueError(f"Unknown skip connection type {outer_skip}")

    def forward(self, x):
        """
        Apply the block.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, input_dim, *grid_in.shape)``

        Returns
        -------
        torch.Tensor
            Output of shape ``(batch, input_dim, *grid_out.shape)``, or ``(batch, output_dim, *grid_out.shape)``
            with ``use_mlp=False``
        """

        residual = x

        if hasattr(self, "global_conv"):
            x = self.global_conv(x)
        elif hasattr(self, "local_conv"):
            x = self.local_conv(x)

        x = self.norm(x)

        if hasattr(self, "inner_skip"):
            x = x + self.inner_skip(residual)

        if hasattr(self, "mlp"):
            x = self.mlp(x)

        x = self.drop_path(x)

        if hasattr(self, "outer_skip"):
            x = x + self.outer_skip(residual)

        return x


class LocalSphericalNeuralOperator(nn.Module):
    """
    Local Spherical Neural Operator (LSNO), which combines local and global integral operators :cite:`LiuSchiaffini2024`.

    The architecture is based on the Spherical Fourier Neural Operator :cite:`Bonev2023` and adds local
    integral operators, DISCO convolutions, both in the blocks and in the encoder and decoder. A
    :class:`DiscreteContinuousEncoder` maps the input onto ``grid_internal``, a stack of
    :class:`SphericalNeuralOperatorBlock` processes it, every ``sfno_block_frequency``-th of them with a
    spectral convolution and the others with a DISCO convolution, and a :class:`DiscreteContinuousDecoder`
    maps the result back onto ``grid``.

    Parameters
    ----------
    grid : RegularGridS2
        Grid the input and output fields live on, e.g.
        ``as_grid("equiangular", nlat=128, nlon=256)``.
    grid_internal : RegularGridS2
        Grid the operator blocks work on, usually coarser than ``grid``, e.g.
        ``as_grid("legendre-gauss", nlat=43, nlon=86)``. The DISCO encoder maps
        ``grid`` onto it and the decoder back.
    in_chans : int, optional
        Number of input channels, by default 3
    out_chans : int, optional
        Number of output channels, by default 3
    embed_dim : int, optional
        Number of channels inside the network, by default 256
    num_layers : int, optional
        Number of blocks, by default 4
    activation_function : str, optional
        Activation function: ``"relu"``, ``"gelu"`` or ``"identity"``, by default "gelu"
    kernel_shape : int or tuple of int, optional
        Kernel shape of the DISCO convolutions in the blocks, by default (3, 3); an int for ``"zernike"``
    encoder_kernel_shape : int or tuple of int, optional
        Kernel shape of the DISCO convolutions in the encoder and decoder, by default (3, 3); an int for ``"zernike"``
    filter_basis_type : str, optional
        Filter basis type of all DISCO convolutions: ``"piecewise linear"``, ``"harmonic"``, ``"fourier-bessel"`` or ``"zernike"``, by default "harmonic"
    use_mlp : bool, optional
        Whether to use MLPs in the blocks, by default True
    mlp_ratio : float, optional
        Ratio of the hidden channels to ``embed_dim`` in the block MLPs, by default 2.0
    drop_rate : float, optional
        Dropout rate after the encoder and inside the block MLPs, by default 0.0
    drop_path_rate : float, optional
        Drop path rate of the last block; the rate grows linearly from 0 over the blocks, by default 0.0
    normalization_layer : str, optional
        Normalization in the blocks: ``"layer_norm"``, ``"instance_norm"`` or ``"none"``, by default "none"
    sfno_block_frequency : int, optional
        Every ``sfno_block_frequency``-th block (block ``i`` with ``i % sfno_block_frequency == sfno_block_frequency - 1``)
        uses a spectral convolution, the others a DISCO convolution, by default 2
    hard_thresholding_fraction : float, optional
        Fraction of the spectral modes the spectral blocks keep. Both ``lmax`` and ``mmax`` are set to
        ``int(min(nlat, nlon // 2) * hard_thresholding_fraction)`` of ``grid_internal``, by default 1.0
    residual_prediction : bool, optional
        Whether to add the input to the output; requires ``in_chans == out_chans``, by default False
    pos_embed : str, optional
        Position embedding on ``grid_internal``, added after the encoder: ``"none"``, ``"sequence"``,
        ``"spectral"``, ``"learnable lat"`` or ``"learnable latlon"``, by default "none"
    upsample_sht : bool, optional
        Whether the decoder upsamples with a spherical harmonic transform round trip instead of bilinear
        interpolation, by default False
    bias : bool, optional
        Whether the convolutions in the blocks learn a bias; the encoder and decoder have none, by default False

    Examples
    --------
    >>> from torch_harmonics import as_grid
    >>> model = LocalSphericalNeuralOperator(
    ...         grid=as_grid("equiangular", nlat=128, nlon=256),
    ...         grid_internal=as_grid("legendre-gauss", nlat=32, nlon=64),
    ...         in_chans=2,
    ...         out_chans=2,
    ...         embed_dim=16,
    ...         num_layers=4,
    ...         use_mlp=True,)
    >>> model(torch.randn(1, 2, 128, 256)).shape
    torch.Size([1, 2, 128, 256])

    References
    ----------
    :cite:`LiuSchiaffini2024`, :cite:`Bonev2023`
    """

    def __init__(
        self,
        grid,
        grid_internal,
        in_chans=3,
        out_chans=3,
        embed_dim=256,
        num_layers=4,
        activation_function="gelu",
        kernel_shape=(3, 3),
        encoder_kernel_shape=(3, 3),
        filter_basis_type="harmonic",
        use_mlp=True,
        mlp_ratio=2.0,
        drop_rate=0.0,
        drop_path_rate=0.0,
        normalization_layer="none",
        sfno_block_frequency=2,
        hard_thresholding_fraction=1.0,
        residual_prediction=False,
        pos_embed="none",
        upsample_sht=False,
        bias=False,
    ):
        super().__init__()

        self.grid = require_regular_grid(grid, "grid")
        self.grid_internal = require_regular_grid(grid_internal, "grid_internal")
        self.img_size = self.grid.shape
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.encoder_kernel_shape = encoder_kernel_shape
        self.hard_thresholding_fraction = hard_thresholding_fraction
        self.normalization_layer = normalization_layer
        self.use_mlp = use_mlp
        self.residual_prediction = residual_prediction

        # activation function
        if activation_function == "relu":
            self.activation_function = nn.ReLU
        elif activation_function == "gelu":
            self.activation_function = nn.GELU
        # for debugging purposes
        elif activation_function == "identity":
            self.activation_function = nn.Identity
        else:
            raise ValueError(f"Unknown activation function {activation_function}")

        self.h, self.w = self.grid_internal.shape

        # dropout
        self.pos_drop = nn.Dropout(p=drop_rate) if drop_rate > 0.0 else nn.Identity()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, self.num_layers)]

        if pos_embed == "sequence":
            self.pos_embed = SequencePositionEmbedding(self.grid_internal, num_chans=self.embed_dim)
        elif pos_embed == "spectral":
            self.pos_embed = SpectralPositionEmbedding(self.grid_internal, num_chans=self.embed_dim)
        elif pos_embed == "learnable lat":
            self.pos_embed = LearnablePositionEmbedding(self.grid_internal, num_chans=self.embed_dim, embed_type="lat")
        elif pos_embed == "learnable latlon":
            self.pos_embed = LearnablePositionEmbedding(self.grid_internal, num_chans=self.embed_dim, embed_type="latlon")
        elif pos_embed == "none":
            self.pos_embed = nn.Identity()
        else:
            raise ValueError(f"Unknown position embedding type {pos_embed}")

        # encoder
        self.encoder = DiscreteContinuousEncoder(
            grid_in=self.grid,
            grid_out=self.grid_internal,
            inp_chans=self.in_chans,
            out_chans=self.embed_dim,
            kernel_shape=self.encoder_kernel_shape,
            basis_type=filter_basis_type,
            groups=1,
            bias=False,
        )

        # compute the modes for the sht
        modes_lat = self.h
        # due to some spectral artifacts with cufft, we substract one mode here
        modes_lon = (self.w // 2 + 1) - 1

        modes_lat = modes_lon = int(min(modes_lat, modes_lon) * self.hard_thresholding_fraction)

        self.lmax, self.mmax = modes_lat, modes_lon

        self.blocks = nn.ModuleList([])
        for i in range(self.num_layers):

            block = SphericalNeuralOperatorBlock(
                self.grid_internal,
                self.grid_internal,
                self.embed_dim,
                self.embed_dim,
                self.lmax,
                self.mmax,
                conv_type="global" if i % sfno_block_frequency == (sfno_block_frequency - 1) else "local",
                mlp_ratio=mlp_ratio,
                drop_rate=drop_rate,
                drop_path=dpr[i],
                act_layer=self.activation_function,
                norm_layer=self.normalization_layer,
                use_mlp=use_mlp,
                disco_kernel_shape=kernel_shape,
                disco_basis_type=filter_basis_type,
                bias=bias,
            )

            self.blocks.append(block)

        # decoder
        self.decoder = DiscreteContinuousDecoder(
            grid_in=self.grid_internal,
            grid_out=self.grid,
            inp_chans=self.embed_dim,
            out_chans=self.out_chans,
            kernel_shape=self.encoder_kernel_shape,
            basis_type=filter_basis_type,
            groups=1,
            bias=False,
            upsample_sht=upsample_sht,
        )

    @torch.compiler.disable
    def no_weight_decay(self):
        """
        Names of the parameters to exclude from weight decay: those of a learnable position embedding.

        Returns
        -------
        set of str
            Parameter names as :meth:`named_parameters` gives them, e.g. ``{"pos_embed.position_embeddings"}``;
            empty for the fixed position embeddings or none.
        """
        return {f"pos_embed.{name}" for name, _ in self.pos_embed.named_parameters()}

    def forward_features(self, x):
        """
        Apply the dropout after the encoder and the blocks.

        Parameters
        ----------
        x : torch.Tensor
            Encoded input of shape ``(batch, embed_dim, nlat, nlon)`` on ``grid_internal``

        Returns
        -------
        torch.Tensor
            Output of the blocks, of shape ``(batch, embed_dim, nlat, nlon)`` on ``grid_internal``
        """
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        return x

    def forward(self, x):
        """
        Apply the model.

        Parameters
        ----------
        x : torch.Tensor
            Input of shape ``(batch, in_chans, nlat, nlon)`` on ``grid``

        Returns
        -------
        torch.Tensor
            Output of shape ``(batch, out_chans, nlat, nlon)`` on ``grid``
        """

        if self.residual_prediction:
            residual = x

        x = self.encoder(x)

        x = self.pos_embed(x)

        x = self.forward_features(x)

        x = self.decoder(x)

        if self.residual_prediction:
            x = x + residual

        return x
