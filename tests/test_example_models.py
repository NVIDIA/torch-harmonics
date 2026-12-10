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
Tests for the example models and solvers in :mod:`torch_harmonics.examples`.

They pin the descriptor interface -- every model takes the grid of its data and the
grid(s) it works on internally, rather than a shape, a grid name and a scale factor --
and that each model maps a field on ``grid`` to a field on ``grid``. They are not
accuracy tests; the grids are as small as the layers allow.
"""

import unittest

import torch
from parameterized import parameterized
from testutils import compare_tensors, float64_buffers, move_as_to_mps

import torch_harmonics as th
from torch_harmonics import as_grid
from torch_harmonics.examples import ShallowWaterDataset, ShallowWaterSolver, SphereSolver
from torch_harmonics.examples.models import (
    LocalSphericalNeuralOperator,
    SphericalFourierNeuralOperator,
    SphericalSegformer,
    SphericalTransformer,
    SphericalUNet,
)
from torch_harmonics.examples.models._layers import InverseRealFFT2, LayerScale, RealFFT2

_GRID = as_grid("equiangular", nlat=17, nlon=32)
_LATENT = as_grid("legendre-gauss", nlat=9, nlon=16)
_PYRAMID = [as_grid("equiangular", nlat=8, nlon=16), as_grid("equiangular", nlat=4, nlon=8)]


def _models():
    return [
        ("sfno", lambda: SphericalFourierNeuralOperator(_GRID, _LATENT, in_chans=2, out_chans=3, embed_dim=8, num_layers=2, pos_embed="spectral")),
        ("lsno", lambda: LocalSphericalNeuralOperator(_GRID, _LATENT, in_chans=2, out_chans=3, embed_dim=8, num_layers=2)),
        ("s2transformer", lambda: SphericalTransformer(_GRID, _LATENT, in_chans=2, out_chans=3, embed_dim=8, num_layers=1, attention_mode="global")),
        ("s2ntransformer", lambda: SphericalTransformer(_GRID, _LATENT, in_chans=2, out_chans=3, embed_dim=8, num_layers=1, attention_mode="neighborhood")),
        ("s2unet", lambda: SphericalUNet(_GRID, _PYRAMID, in_chans=2, out_chans=3, embed_dims=[4, 8], depths=[1, 1])),
        ("s2segformer", lambda: SphericalSegformer(_GRID, _PYRAMID, in_chans=2, out_chans=3, embed_dims=[4, 8], heads=[1, 2], depths=[1, 1])),
    ]


class TestExampleModels(unittest.TestCase):

    @parameterized.expand(_models())
    def test_maps_a_field_on_the_grid_to_a_field_on_the_grid(self, name, build):
        torch.manual_seed(333)
        model = build().eval()
        with torch.no_grad():
            out = model(torch.randn(2, 2, *_GRID.shape))
        self.assertEqual(tuple(out.shape), (2, 3, *_GRID.shape))
        self.assertTrue(torch.isfinite(out).all())

    def test_spectral_blocks_run_the_library_convolution(self):
        """
        The spectral blocks of SFNO and LSNO run the library's SpectralConvS2 with the truncation
        the model computes, and only the SFNO blocks that change the grid project their skip.
        """
        sfno = SphericalFourierNeuralOperator(_GRID, _LATENT, in_chans=2, out_chans=3, embed_dim=8, num_layers=3)
        lsno = LocalSphericalNeuralOperator(_GRID, _LATENT, in_chans=2, out_chans=3, embed_dim=8, num_layers=2)
        for model in (sfno, lsno):
            convs = [blk.global_conv for blk in model.blocks if hasattr(blk, "global_conv")]
            self.assertTrue(convs)
            for conv in convs:
                self.assertIsInstance(conv, th.SpectralConvS2)
                self.assertEqual((conv.lmax, conv.mmax), (model.lmax, model.mmax))
        self.assertEqual([hasattr(blk, "residual_projection") for blk in sfno.blocks], [True, False, True])
        self.assertEqual([blk.global_conv.grid_in for blk in sfno.blocks], [_GRID, _LATENT, _LATENT])
        self.assertEqual([blk.global_conv.grid_out for blk in sfno.blocks], [_LATENT, _LATENT, _GRID])

    def test_sfno_keeps_its_residual_stream_in_float32_under_autocast(self):
        """The skips take the block input in float32, so half-precision blocks do not round the residual stream."""
        model = SphericalFourierNeuralOperator(_GRID, _LATENT, in_chans=2, out_chans=3, embed_dim=8, num_layers=3)
        dtypes = []
        for blk in model.blocks:
            blk.register_forward_hook(lambda module, args, out: dtypes.append(out.dtype))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            model(torch.randn(1, 2, *_GRID.shape))
        self.assertEqual(dtypes, [torch.float32] * 3)

    def test_layer_scale_broadcasts_per_channel_and_backpropagates(self):
        layer = LayerScale(num_chans=3, init_value=0.25)
        self.assertTrue(compare_tensors("initial scale", layer.weight, torch.full((3,), 0.25), atol=0.0, rtol=0.0))

        weights = torch.tensor([0.5, -1.0, 2.0])
        with torch.no_grad():
            layer.weight.copy_(weights)
        x = torch.arange(1.0, 25.0).reshape(2, 3, 2, 2).requires_grad_()
        out = layer(x)
        expected = torch.stack((0.5 * x[:, 0], -x[:, 1], 2.0 * x[:, 2]), dim=1)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(compare_tensors("scaled channels", out, expected, atol=0.0, rtol=0.0))

        grad_x, grad_weight = torch.autograd.grad(out.sum(), (x, layer.weight))
        self.assertTrue(compare_tensors("input gradient", grad_x, weights[None, :, None, None].expand_as(x), atol=0.0, rtol=0.0))
        self.assertTrue(compare_tensors("scale gradient", grad_weight, x.sum(dim=(0, 2, 3)), atol=0.0, rtol=0.0))

    def test_sfno_layer_scale_preserves_the_projected_outer_skip(self):
        torch.manual_seed(333)
        model = SphericalFourierNeuralOperator(_GRID, _LATENT, in_chans=2, out_chans=3, embed_dim=8, num_layers=2, layer_scale=0.0)
        block = model.blocks[0]
        x = torch.randn(2, model.embed_dim, *_GRID.shape)

        with torch.no_grad():
            skip = block.residual_projection(x)
            self.assertTrue(compare_tensors("zero scale", block(x), skip, atol=0.0, rtol=0.0))

            block.layer_scale.weight.fill_(0.25)
            branch = block.mlp(block.global_conv(x))
            self.assertTrue(compare_tensors("scaled branch plus skip", block(x), skip + 0.25 * branch, atol=0.0, rtol=0.0))

    def test_the_old_shape_and_scale_factor_arguments_are_rejected(self):
        with self.assertRaises(TypeError):
            SphericalFourierNeuralOperator(img_size=(17, 32), grid="equiangular", scale_factor=2)
        # a grid name where a descriptor belongs is refused by the grid guard
        with self.assertRaises(TypeError):
            SphericalFourierNeuralOperator("equiangular", _LATENT)

    @parameterized.expand(
        [
            ("lsno", lambda: LocalSphericalNeuralOperator(_GRID, _LATENT, in_chans=2, out_chans=3, embed_dim=8, num_layers=2, filter_basis_type="morlet")),
            ("s2transformer", lambda: SphericalTransformer(_GRID, _LATENT, in_chans=2, out_chans=3, embed_dim=8, num_layers=1, filter_basis_type="morlet")),
            ("s2unet", lambda: SphericalUNet(_GRID, _PYRAMID, in_chans=2, out_chans=3, embed_dims=[4, 8], depths=[1, 1], filter_basis_type="morlet")),
            ("s2segformer", lambda: SphericalSegformer(_GRID, _PYRAMID, in_chans=2, out_chans=3, embed_dims=[4, 8], heads=[1, 2], depths=[1, 1], filter_basis_type="morlet")),
        ]
    )
    def test_the_removed_morlet_basis_names_its_replacement(self, name, build):
        """The models reject the removed "morlet" basis with the library's message, not a KeyError of their own."""
        with self.assertRaisesRegex(ValueError, "use 'harmonic'"):
            build()

    def test_a_pyramid_needs_one_grid_per_stage(self):
        with self.assertRaises(ValueError):
            SphericalUNet(_GRID, _PYRAMID[:1], embed_dims=[4, 8], depths=[1, 1])


class TestExampleFFT2(unittest.TestCase):

    @parameterized.expand([[1, 3], [3, 3], [4, 3], [12, 7]])
    def test_roundtrip_matches_truncated_native_fft(self, lmax, mmax, verbose=False):
        nlat, nlon = 12, 12
        generator = torch.Generator().manual_seed(333)
        field = torch.randn((2, nlat, nlon), dtype=torch.float64, generator=generator)
        full = torch.fft.rfft2(field, norm="ortho")
        modes = torch.fft.fftfreq(nlat, d=1 / nlat, dtype=torch.float64)
        retained = (modes >= -(lmax // 2)) & (modes < (lmax + 1) // 2)
        expected_coeffs = full[..., retained, :mmax]
        truncated = full.clone()
        truncated[..., ~retained, :] = 0.0
        truncated[..., mmax:] = 0.0
        expected = torch.fft.irfft2(truncated, s=(nlat, nlon), norm="ortho")

        coeffs = RealFFT2(nlat, nlon, lmax=lmax, mmax=mmax)(field)
        self.assertEqual(coeffs.shape, expected_coeffs.shape)
        self.assertTrue(compare_tensors("packed spectrum", coeffs, expected_coeffs, atol=1e-13, rtol=0.0, verbose=verbose))
        actual = InverseRealFFT2(nlat, nlon, lmax=lmax, mmax=mmax)(coeffs)
        self.assertTrue(compare_tensors("restored latitude frequencies", actual, expected, atol=1e-13, rtol=0.0, verbose=verbose))


class TestExampleSolvers(unittest.TestCase):

    def test_shallow_water_solver_steps_on_its_grid(self):
        grid = as_grid("equiangular", nlat=16, nlon=32)
        solver = ShallowWaterSolver(grid, dt=60.0, lmax=8, mmax=8)
        self.assertEqual((solver.nlat, solver.nlon), grid.shape)
        uspec = solver.timestep(solver.random_initial_condition(mach=0.1), 2)
        self.assertTrue(torch.isfinite(solver.spec2grid(uspec)).all())

    def test_sphere_solver_takes_a_descriptor(self):
        grid = as_grid("legendre-gauss", nlat=16, nlon=32)
        solver = SphereSolver(grid, dt=1e-3, lmax=8, mmax=8)
        self.assertEqual(tuple(solver.lats.shape[-1:]), (16,))

    @parameterized.expand([[False], [True]])
    def test_ginzburg_landau_tendency_matches_analytic_complex_field(self, nonconstant, verbose=False):
        grid = as_grid("legendre-gauss", nlat=8, nlon=16)
        solver = SphereSolver(grid, dt=1e-3, radius=2.0, coeff=0.1)
        if nonconstant:
            # cos(colatitude) is a degree-one harmonic. Its cubic fits this grid's band.
            field = ((1.0 + 2.0j) * grid.colats.cos()[:, None]).expand(1, *grid.shape).contiguous()
            laplacian = -0.5 * field
        else:
            field = torch.ones((1, *grid.shape), dtype=torch.complex128)
            laplacian = torch.zeros_like(field)
        expected = field + (1.0 + 2.0j) * (0.1 * laplacian - field.abs().square() * field)
        uspec = solver.sht(torch.stack((field.real, field.imag), dim=-3))
        tendency = solver.dudtspec(uspec, pde="ginzburg-landau")
        real, imag = solver.isht(tendency).unbind(dim=-3)

        self.assertTrue(compare_tensors("complex tendency", torch.complex(real, imag), expected, atol=1e-12, rtol=0.0, verbose=verbose))
        self.assertTrue(compare_tensors("complex analysis", solver.grid2spec(field), uspec, atol=1e-12, rtol=0.0, verbose=verbose))
        self.assertTrue(compare_tensors("complex round trip", solver.spec2grid(uspec, complex_field=True), field, atol=1e-12, rtol=0.0, verbose=verbose))

    @parameterized.expand([["allen-cahn"], ["ginzburg-landau"]])
    def test_sphere_solver_keeps_float64_buffers_and_casts_at_use(self, pde):
        """The buffers are real float64 and cast at use, so a float32 state steps in float32 and agrees with the float64 one, rounded."""
        solver = SphereSolver(as_grid("equiangular", nlat=16, nlon=32), dt=1e-3, lmax=8, mmax=8)
        self.assertEqual({b.dtype for b in solver.buffers() if b.is_floating_point()}, {torch.float64})
        self.assertFalse([name for name, b in solver.named_buffers() if b.is_complex()])

        torch.manual_seed(333)
        u64 = solver.randspec(complex_field=pde == "ginzburg-landau")
        self.assertEqual(u64.dtype, torch.complex128)
        out64 = solver.dudtspec(u64, pde)
        out32 = solver.dudtspec(u64.to(torch.complex64), pde)

        self.assertEqual(out32.dtype, torch.complex64)
        self.assertTrue(compare_tensors("float32 derivative", out32.to(torch.complex128), out64, atol=0.0, rtol=0.0, ulps=16, eps_dtype=torch.float32))

    @parameterized.expand([["allen-cahn"], ["ginzburg-landau"]])
    def test_sphere_solver_casts_to_float32_on_the_cpu(self, pde):
        """Cast to float32 on the CPU, the solver draws and steps in complex64 and stays close to the float64 reference."""
        grid = as_grid("equiangular", nlat=16, nlon=32)
        solver64 = SphereSolver(grid, dt=1e-3, lmax=8, mmax=8)
        solver32 = SphereSolver(grid, dt=1e-3, lmax=8, mmax=8).float()
        self.assertFalse(float64_buffers(solver32))
        complex_field = pde == "ginzburg-landau"
        self.assertEqual(solver32.randspec(complex_field=complex_field).dtype, torch.complex64)

        torch.manual_seed(333)
        u64 = solver64.randspec(complex_field=complex_field)
        out64 = solver64.dudtspec(u64, pde)
        out32 = solver32.dudtspec(u64.to(torch.complex64), pde)

        self.assertEqual(out32.dtype, torch.complex64)
        self.assertTrue(torch.isfinite(out32).all())
        self.assertTrue(compare_tensors("float32 solver derivative", out32.to(torch.complex128), out64, atol=0.0, rtol=0.0, ulps=16, eps_dtype=torch.float32))

    def test_sphere_solver_moves_to_a_device_without_float64(self):
        """Moved to a device without float64 such as MPS, every buffer is downcast to float32, and a float32 state gives the same derivative."""
        solver = SphereSolver(as_grid("equiangular", nlat=16, nlon=32), dt=1e-3, lmax=8, mmax=8)
        torch.manual_seed(333)
        uspec = solver.randspec().to(torch.complex64)
        expected = solver.dudtspec(uspec)

        solver = move_as_to_mps(solver)
        self.assertFalse(float64_buffers(solver))
        self.assertEqual(solver.randspec().dtype, torch.complex64)
        torch.testing.assert_close(solver.dudtspec(uspec), expected)

    @unittest.skipUnless(torch.backends.mps.is_available(), "needs an MPS device")
    def test_sphere_solver_runs_on_mps(self):
        """The solver moves to MPS and its derivative agrees with the CPU one."""
        solver = SphereSolver(as_grid("equiangular", nlat=16, nlon=32), dt=1e-3, lmax=8, mmax=8)
        torch.manual_seed(333)
        uspec = solver.randspec().to(torch.complex64)
        expected = solver.dudtspec(uspec)
        out = solver.to("mps").dudtspec(uspec.to("mps")).cpu()
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-5)

    def test_pde_dataset_generates_samples_on_its_grid(self):
        grid = as_grid("equiangular", nlat=16, nlon=32)
        dataset = ShallowWaterDataset(dt=60.0, nsteps=1, grid=grid, num_examples=1, normalize=False)
        inp, tar = dataset[0]
        self.assertEqual(tuple(inp.shape[-2:]), grid.shape)
        self.assertEqual(tuple(tar.shape[-2:]), grid.shape)

    @parameterized.expand([["random"], ["galewsky"]])
    def test_shallow_water_initial_conditions_come_in_the_requested_dtype(self, ictype):
        """
        An initial condition comes in the dtype asked for, by default the default dtype,
        whatever the precision of the solver's buffers; the same draw in float32 is the
        float64 one, rounded.
        """
        solver = ShallowWaterSolver(as_grid("equiangular", nlat=16, nlon=32), dt=60.0, lmax=8, mmax=8)

        def generate(**kwargs):
            torch.manual_seed(333)
            return solver.random_initial_condition(mach=0.1, **kwargs) if ictype == "random" else solver.galewsky_initial_condition(**kwargs)

        self.assertEqual(generate().dtype, solver._complex_dtype(torch.get_default_dtype()))
        u64 = generate(dtype=torch.float64)
        u32 = generate(dtype=torch.float32)
        self.assertEqual((u64.dtype, u32.dtype), (torch.complex128, torch.complex64))
        self.assertTrue(torch.equal(u32, u64.to(torch.complex64)))

    def test_shallow_water_solver_steps_in_the_precision_of_the_state(self):
        """The buffers stay float64 and are cast at use, so a float32 state steps in float32 and agrees with a float64 step, rounded."""
        solver = ShallowWaterSolver(as_grid("equiangular", nlat=16, nlon=32), dt=60.0, lmax=8, mmax=8)
        self.assertEqual({b.dtype for b in solver.buffers() if b.is_floating_point()}, {torch.float64})

        torch.manual_seed(333)
        u64 = solver.random_initial_condition(mach=0.1, dtype=torch.float64)
        out32 = solver.timestep(u64.to(torch.complex64), 2)
        out64 = solver.timestep(u64, 2)

        self.assertEqual(out32.dtype, torch.complex64)
        # within float32 rounding of the largest spectral coefficient (measured: 0.3 ULPs)
        self.assertTrue(compare_tensors("float32 step", out32.to(torch.complex128), out64, atol=0.0, rtol=0.0, ulps=16, eps_dtype=torch.float32))

    def test_shallow_water_dataset_keeps_float64_solver_buffers(self):
        """The dataset generates float32 samples by casting at use, not by casting its solver."""
        grid = as_grid("equiangular", nlat=16, nlon=32)
        dataset = ShallowWaterDataset(dt=60.0, nsteps=1, grid=grid, num_examples=1, normalize=False)
        self.assertEqual({b.dtype for b in dataset.solver.buffers() if b.is_floating_point()}, {torch.float64})
        inp, tar = dataset[0]
        self.assertEqual((inp.dtype, tar.dtype), (torch.float32, torch.float32))

    def test_shallow_water_solver_moves_to_a_device_without_float64(self):
        """
        Moved to a device without float64 such as MPS, every buffer of the solver and its
        SHTs is downcast to float32, and a float32 step gives the same result.
        """
        solver = ShallowWaterSolver(as_grid("equiangular", nlat=16, nlon=32), dt=60.0, lmax=8, mmax=8)
        torch.manual_seed(333)
        uspec = solver.random_initial_condition(mach=0.1, dtype=torch.float32)
        expected = solver.timestep(uspec, 2)

        solver = move_as_to_mps(solver)
        self.assertFalse(float64_buffers(solver))
        # the buffers were cast to float32 at use before the move, so the step agrees
        torch.testing.assert_close(solver.timestep(uspec, 2), expected)


class TestExampleFixes(unittest.TestCase):
    """Behaviour fixed after an audit of the examples against their documentation."""

    def setUp(self):
        self.grid = as_grid("equiangular", nlat=16, nlon=32)

    def test_sfno_block_refuses_an_unknown_norm(self):
        from torch_harmonics.examples.models.sfno import SphericalFourierNeuralOperatorBlock

        with self.assertRaisesRegex(NotImplementedError, "batch_norm"):
            SphericalFourierNeuralOperatorBlock(self.grid, self.grid, 4, 4, 8, 8, norm_layer="batch_norm")

    def test_lsno_block_refuses_a_linear_outer_skip_it_cannot_add(self):
        from torch_harmonics.examples.models.lsno import SphericalNeuralOperatorBlock

        with self.assertRaisesRegex(ValueError, "without an MLP"):
            SphericalNeuralOperatorBlock(self.grid, self.grid, 4, 6, 8, 8, outer_skip="linear", use_mlp=False)

    @parameterized.expand([("zernike", 3), ("fourier-bessel", (3, 3)), ("harmonic", (3, 3)), ("piecewise linear", (3, 3))])
    def test_cutoff_radius_for_every_basis(self, basis_type, kernel_shape):
        from torch_harmonics.examples.models._layers import _compute_cutoff_radius

        self.assertGreater(_compute_cutoff_radius(16, kernel_shape, basis_type), 0.0)

    def test_cutoff_radius_refuses_a_removed_basis_with_the_library_message(self):
        from torch_harmonics.examples.models._layers import _compute_cutoff_radius

        with self.assertRaisesRegex(ValueError, "morlet"):
            _compute_cutoff_radius(16, (3, 3), "morlet")

    def test_lsno_with_a_zernike_basis(self):
        model = LocalSphericalNeuralOperator(
            grid=self.grid,
            grid_internal=as_grid("legendre-gauss", nlat=8, nlon=16),
            in_chans=2,
            out_chans=2,
            embed_dim=4,
            num_layers=1,
            kernel_shape=3,
            encoder_kernel_shape=3,
            filter_basis_type="zernike",
        )
        self.assertEqual(model(torch.randn(1, 2, 16, 32)).shape, (1, 2, 16, 32))

    def test_decoder_bias(self):
        from torch_harmonics.examples.models.lsno import DiscreteContinuousDecoder

        coarse = as_grid("legendre-gauss", nlat=8, nlon=16)
        self.assertIsNotNone(DiscreteContinuousDecoder(coarse, self.grid, 2, 2, bias=True).conv.bias)
        self.assertIsNone(DiscreteContinuousDecoder(coarse, self.grid, 2, 2, bias=False).conv.bias)

    @parameterized.expand([("learnable latlon", True), ("spectral", False), ("none", False)])
    def test_no_weight_decay_names_the_learnable_embedding(self, pos_embed, learnable):
        model = SphericalFourierNeuralOperator(grid=self.grid, grid_internal=self.grid, in_chans=2, out_chans=2, embed_dim=4, num_layers=1, pos_embed=pos_embed)
        names = model.no_weight_decay()
        self.assertEqual(bool(names), learnable)
        self.assertLessEqual(names, set(dict(model.named_parameters())))

    def test_layer_norm_uses_its_eps(self):
        from torch_harmonics.examples.models._layers import LayerNorm

        self.assertEqual(LayerNorm(4, eps=1e-3).norm.eps, 1e-3)

    def test_drop_path_default_trains(self):
        from torch_harmonics.examples.models._layers import DropPath

        x = torch.randn(2, 3, 4, 4)
        torch.testing.assert_close(DropPath().train()(x), x)

    def test_dimensionless_shifts_only_the_mean(self):
        """A state at rest with the mean geopotential everywhere is zero in dimensionless variables."""
        solver = ShallowWaterSolver(self.grid, dt=60.0, lmax=8, mmax=8)
        rest = torch.zeros(3, *self.grid.shape, dtype=torch.float32)
        rest[0] = float(solver.havg * solver.gravity)
        scaled = solver.spec2grid(solver.dimensionless(solver.grid2spec(rest)))
        torch.testing.assert_close(scaled, torch.zeros_like(scaled), atol=1e-4, rtol=0)

    def test_dataset_refuses_an_unknown_initial_condition(self):
        with self.assertRaisesRegex(ValueError, "galewsky"):
            ShallowWaterDataset(dt=60.0, nsteps=1, grid=self.grid, initial_condition="galewski", num_examples=1, normalize=False)

    def test_random_initial_condition_spectral_extent(self):
        """lmax_ic sets how far the random spectrum extends; the default keeps the former 120."""
        solver = ShallowWaterSolver(self.grid, dt=60.0, lmax=16, mmax=16)
        torch.manual_seed(0)
        default = solver.random_initial_condition(mach=0.1, dtype=torch.float64)
        torch.manual_seed(0)
        explicit = solver.random_initial_condition(mach=0.1, dtype=torch.float64, lmax_ic=120)
        torch.testing.assert_close(default, explicit, atol=0, rtol=0)

        narrow = solver.random_initial_condition(mach=0.1, dtype=torch.float64, lmax_ic=4)
        self.assertEqual(torch.count_nonzero(narrow[1:, 4:, :]).item(), 0)
        self.assertEqual(torch.count_nonzero(narrow[1:, :, 4:]).item(), 0)
        self.assertGreater(torch.count_nonzero(narrow[1:, :4, :4]).item(), 0)
        with self.assertRaisesRegex(ValueError, "lmax_ic"):
            solver.random_initial_condition(lmax_ic=0)

    def test_segformer_refuses_attention_dropout_it_cannot_apply(self):
        """NeighborhoodAttentionS2 has no attention dropout, so a rate for it is refused rather than ignored."""
        from torch_harmonics.examples.models.s2segformer import AttentionWrapper

        with self.assertRaisesRegex(NotImplementedError, "neighborhood"):
            AttentionWrapper(4, self.grid, heads=1, attention_drop_rate=0.1, attention_mode="neighborhood")
