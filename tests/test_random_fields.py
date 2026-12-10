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

import math
import unittest

import torch
from parameterized import parameterized, parameterized_class
from testutils import compare_tensors, set_seed

from torch_harmonics import as_grid
from torch_harmonics.random_fields import GaussianRandomFieldS2

_devices = [(torch.device("cpu"),)]
if torch.cuda.is_available():
    _devices.append((torch.device("cuda"),))


def _expected_sqrt_eig(lmax, mmax, alpha, tau, radius, sigma, dtype, device):
    """sqrt(C_l) per (l, m): the Matérn shape normalized to the pointwise variance sigma^2, 1/sqrt(2) at m > 0."""
    degrees = torch.arange(lmax, dtype=torch.float64, device=device)
    shape = (degrees * (degrees + 1) / radius**2 + tau**2).pow(-alpha)
    shape[0] = 0.0
    power = sigma**2 * shape / (torch.sum((2 * degrees + 1) * shape) / (4 * math.pi))
    expected = torch.tril(power.sqrt()[:, None].expand(-1, mmax))
    expected[:, 1:] /= 2.0**0.5
    return expected.unsqueeze(0).to(dtype)


@parameterized_class(("device"), _devices)
class TestGaussianRandomFieldS2(unittest.TestCase):
    """Tests for GaussianRandomFieldS2."""

    @parameterized.expand(
        [(grid, conversion) for grid in ("equiangular", "legendre-gauss", "lobatto") for conversion in ("double", "float", "parent_to", "parent_double", "direct_to", "unchanged")]
    )
    def test_sampler_follows_module_conversion(self, grid, conversion, verbose=False):
        initial_dtype = torch.float64 if conversion == "float" else torch.float32
        field = GaussianRandomFieldS2(as_grid(grid, nlat=8, nlon=16), dtype=initial_dtype).to(self.device)
        if conversion == "double":
            field.double()
        elif conversion == "float":
            field.float()
        elif conversion == "parent_to":
            torch.nn.Sequential(field).to(dtype=torch.float64)
        elif conversion == "parent_double":
            torch.nn.Sequential(field).double()
        elif conversion == "direct_to":
            field.to(dtype=torch.float64)

        # Rebuild the reference distribution from the module's current buffers.
        # A cached Normal retains the old tensors when Module replaces them.
        shape = (2, field.isht.lmax, field.isht.mmax, 2)
        set_seed(333)
        reference_noise = torch.distributions.Normal(field.mean, field.var).sample(shape).squeeze(-1)
        expected = field(2, xi=torch.view_as_complex(reference_noise))
        set_seed(333)
        actual = field(2)
        self.assertTrue(compare_tensors("converted samples", expected, actual, atol=0, rtol=0, verbose=verbose))
        self.assertEqual(field.gaussian_noise.loc.dtype, field.mean.dtype)
        self.assertEqual(field.gaussian_noise.loc.device, field.mean.device)

    @parameterized.expand(
        [
            [torch.float64, torch.float32, 3.0, 1.0],
            [torch.float32, torch.float64, 3.0, 1.0],
            [torch.float64, torch.float32, 1e20, 1.0],
            [torch.float64, torch.float32, 3.0, 1e-12],
        ]
    )
    def test_spectral_amplitudes_are_computed_in_requested_dtype(self, dtype, default_dtype, tau, radius):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(default_dtype)
            field = GaussianRandomFieldS2(as_grid("equiangular", nlat=8, nlon=16), dtype=dtype, tau=tau, radius=radius, sigma=1.0).to(self.device)
        finally:
            torch.set_default_dtype(previous)
        self.assertEqual(field.sqrt_eig.dtype, dtype)
        expected = _expected_sqrt_eig(field.isht.lmax, field.isht.mmax, 2.0, tau, radius, 1.0, dtype, self.device)
        tolerance = 1e-13 if dtype == torch.float64 else 2e-6
        torch.testing.assert_close(field.sqrt_eig, expected, rtol=tolerance, atol=0)
        xi = torch.ones((2, field.isht.lmax, field.isht.mmax), dtype=torch.complex128 if dtype == torch.float64 else torch.complex64, device=self.device)
        actual = field(2, xi=xi)
        reference = field.isht(xi * expected)
        self.assertEqual(actual.dtype, dtype)
        self.assertTrue(bool(torch.isfinite(actual).all()))
        self.assertGreater(float(actual.abs().max()), 0.0)
        # the inverse SHT sums over every mode, so an entry that cancels carries an error set by
        # the field's range rather than its own value
        self.assertTrue(compare_tensors("field", actual, reference, atol=0.0, rtol=tolerance, ulps=64))

    @parameterized.expand(
        [
            ("legendre-gauss", dict(nlat=24, nlon=48)),
            ("legendre-gauss", dict(nlat=24, nlon=72)),
            ("equiangular", dict(nlat=33, nlon=66)),
            ("lobatto", dict(nlat=25, nlon=50)),
            ("fejer1", dict(nlat=24, nlon=48)),
            ("healpix", dict(nside=8)),
        ]
    )
    def test_variance_is_independent_of_position(self, grid, params):
        # A power spectrum C_l is rotation invariant, so the pointwise variance cannot depend on
        # position. It is exact: the field is linear in the noise, so one unit per noise component,
        # squared and summed, is the variance. On HEALPix the rings differ in length.
        grid = as_grid(grid, **params)
        field = GaussianRandomFieldS2(grid, alpha=1.5, tau=3.0, sigma=1.0, dtype=torch.float64).to(self.device)
        lmax, mmax = field.isht.lmax, field.isht.mmax
        count = 2 * lmax * mmax
        noise = torch.eye(count, dtype=torch.float64, device=self.device).reshape(count, lmax, mmax, 2)
        samples = field(count, xi=torch.view_as_complex(noise))
        self.assertEqual(samples.shape, (count, *grid.shape))
        variance = samples.pow(2).sum(dim=0)
        spread = (variance.max() - variance.min()) / variance.mean()
        self.assertLess(float(spread), 1e-10)
        # and it is sigma^2, the normalization's point
        torch.testing.assert_close(variance.mean().item(), 1.0, rtol=1e-12, atol=0)

    def test_float32_spectrum_preserves_representable_amplitudes_after_wide_intermediates(self):
        field = GaussianRandomFieldS2(as_grid("equiangular", nlat=8, nlon=16), dtype=torch.float32, alpha=1.1, tau=1e20, sigma=1.0).to(self.device)
        expected = _expected_sqrt_eig(field.isht.lmax, field.isht.mmax, 1.1, 1e20, 1.0, 1.0, torch.float32, self.device)

        self.assertEqual(field.sqrt_eig.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(field.sqrt_eig).all()))
        self.assertGreater(float(field.sqrt_eig.abs().max()), 0.0)
        torch.testing.assert_close(field.sqrt_eig, expected, rtol=2e-6, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA for a real device transfer")
    def test_sampler_follows_parent_cuda_and_cpu(self, verbose=False):
        field = GaussianRandomFieldS2(as_grid("equiangular", nlat=8, nlon=16))
        parent = torch.nn.Sequential(field).cuda()
        for device in ("cuda", "cpu"):
            parent.to(device)
            shape = (2, field.isht.lmax, field.isht.mmax, 2)
            set_seed(333)
            noise = torch.distributions.Normal(field.mean, field.var).sample(shape).squeeze(-1)
            expected = field(2, xi=torch.view_as_complex(noise))
            set_seed(333)
            actual = field(2)
            self.assertTrue(compare_tensors("transferred samples", expected, actual, atol=0, rtol=0, verbose=verbose))
            self.assertEqual(actual.device.type, device)

    @parameterized.expand(
        [
            [16, 2.0, 3.0, 1.0, "equiangular"],
            [16, 3.0, 2.0, 1.0, "legendre-gauss"],
            [16, 2.0, 3.0, 1.0, "lobatto"],
            [16, 2.0, 3.0, 1.0, "equiangular"],
        ],
        skip_on_empty=True,
    )
    def test_reproducibility(self, nlat, alpha, tau, sigma, grid, verbose=False):
        """Fixed seed produces identical output across two calls."""
        field = GaussianRandomFieldS2(as_grid(grid, nlat=nlat, nlon=2 * nlat), alpha=alpha, tau=tau, sigma=sigma).to(self.device)

        set_seed(333)
        u1 = field(4)
        set_seed(333)
        u2 = field(4)

        self.assertTrue(compare_tensors("reproducibility", u1, u2, atol=0.0, rtol=0.0, verbose=verbose))

    @parameterized.expand(
        [
            [16, 2.0, 3.0, 1.0, "equiangular"],
            [16, 3.0, 2.0, 1.0, "legendre-gauss"],
            [16, 2.0, 3.0, 1.0, "lobatto"],
            [16, 2.0, 3.0, 1.0, "equiangular"],
        ],
        skip_on_empty=True,
    )
    def test_custom_xi(self, nlat, alpha, tau, sigma, grid, verbose=False):
        """Providing xi explicitly bypasses sampling and gives deterministic output."""
        field = GaussianRandomFieldS2(as_grid(grid, nlat=nlat, nlon=2 * nlat), alpha=alpha, tau=tau, sigma=sigma).to(self.device)

        lmax = field.isht.lmax
        mmax = field.isht.mmax
        set_seed(333)
        xi = torch.view_as_complex(torch.randn(4, lmax, mmax, 2, dtype=torch.float32, device=self.device))

        u1 = field(4, xi=xi)
        u2 = field(4, xi=xi)

        self.assertTrue(compare_tensors("custom xi determinism", u1, u2, atol=0.0, rtol=0.0, verbose=verbose))

    @parameterized.expand(
        [
            [16, 2.0, 3.0, 1.0, "equiangular"],
            [16, 3.0, 2.0, 1.0, "legendre-gauss"],
        ],
        skip_on_empty=True,
    )
    def test_zero_xi(self, nlat, alpha, tau, sigma, grid, verbose=False):
        """xi=0 → output is zero everywhere (ISHT is linear)."""
        field = GaussianRandomFieldS2(as_grid(grid, nlat=nlat, nlon=2 * nlat), alpha=alpha, tau=tau, sigma=sigma).to(self.device)

        lmax = field.isht.lmax
        mmax = field.isht.mmax
        xi = torch.zeros(4, lmax, mmax, dtype=torch.complex64, device=self.device)
        u = field(4, xi=xi)

        expected = torch.zeros_like(u)
        self.assertTrue(compare_tensors("zero xi", u, expected, atol=1e-5, rtol=1e-5, verbose=verbose))

    @parameterized.expand([[None], [0.0], [-1.0], [float("inf")]])
    def test_sigma_must_be_a_positive_number(self, sigma):
        """sigma is the pointwise standard deviation: anything but a positive number is refused."""
        with self.assertRaisesRegex(ValueError, "positive number"):
            GaussianRandomFieldS2(as_grid("equiangular", nlat=16, nlon=32), sigma=sigma)

    @parameterized.expand(
        [
            [grid, params, alpha, tau, radius, sigma]
            for grid, params in (("legendre-gauss", dict(nlat=24, nlon=48)), ("healpix", dict(nside=8)))
            for alpha, tau, radius, sigma in ((2.0, 3.0, 1.0, 1.0), (0.5, 1.0, 2.0, 2.5), (4.0, 20.0, 1.0, 0.3), (3.0, 1e20, 1.0, 1.0))
        ]
    )
    def test_variance_is_sigma_squared(self, grid, params, alpha, tau, radius, sigma):
        """Exactly sigma^2 at every point, whatever alpha, tau and radius: one unit per noise component, squared and summed."""
        field = GaussianRandomFieldS2(as_grid(grid, **params), alpha=alpha, tau=tau, radius=radius, sigma=sigma, dtype=torch.float64).to(self.device)
        lmax, mmax = field.isht.lmax, field.isht.mmax
        count = 2 * lmax * mmax
        noise = torch.eye(count, dtype=torch.float64, device=self.device).reshape(count, lmax, mmax, 2)
        variance = field(count, xi=torch.view_as_complex(noise)).pow(2).sum(dim=0)
        torch.testing.assert_close(variance, torch.full_like(variance, sigma**2), rtol=1e-10, atol=0)

    @parameterized.expand(
        [
            [16, 2.0, 3.0, 0.5, "equiangular"],
            [16, 0.5, 3.0, 2.0, "equiangular"],  # alpha <= 1 is allowed
        ],
        skip_on_empty=True,
    )
    def test_explicit_sigma(self, nlat, alpha, tau, sigma, grid, verbose=False):
        """Any alpha, including alpha <= 1, with an explicit sigma samples finite fields."""
        field = GaussianRandomFieldS2(as_grid(grid, nlat=nlat, nlon=2 * nlat), alpha=alpha, tau=tau, sigma=sigma).to(self.device)

        set_seed(333)
        u = field(4)

        self.assertEqual(u.shape, (4, nlat, 2 * nlat))
        self.assertTrue(torch.isfinite(u).all(), "output contains non-finite values")

    @parameterized.expand(
        [
            [16, "equiangular"],
            [16, "legendre-gauss"],
            [16, "lobatto"],
        ],
        skip_on_empty=True,
    )
    def test_single_sample_preserves_batch_dimension(self, nlat, grid, verbose=False):
        """Sampling one field preserves the leading batch dimension."""
        field = GaussianRandomFieldS2(as_grid(grid, nlat=nlat, nlon=2 * nlat)).to(self.device)

        set_seed(333)
        u = field(1)

        self.assertEqual(u.shape, (1, nlat, 2 * nlat))
        self.assertTrue(torch.isfinite(u).all(), "output contains non-finite values")

    @parameterized.expand(
        [
            [2, "equiangular"],
            [2, "lobatto"],
        ],
        skip_on_empty=True,
    )
    def test_sampling_preserves_tiny_truncation_dimensions(self, nlat, grid, verbose=False):
        """Sampling with lmax=mmax=1 preserves the sample and spectral dimensions."""
        field = GaussianRandomFieldS2(as_grid(grid, nlat=nlat, nlon=2 * nlat)).to(self.device)

        for num_samples in [1, 2, 4]:
            set_seed(333)
            u = field(num_samples)

            self.assertEqual(u.shape, (num_samples, nlat, 2 * nlat))
            self.assertTrue(torch.isfinite(u).all(), "output contains non-finite values")


@parameterized_class(("device"), _devices)
class TestGaussianRandomFieldS2Probabilistic(unittest.TestCase):
    """Statistical tests for GaussianRandomFieldS2. All use fixed seeds for determinism."""

    @parameterized.expand(
        [
            [16, 2.0, 3.0, "equiangular", 500, 0.2],
            [16, 2.0, 3.0, "legendre-gauss", 500, 0.2],
        ]
    )
    def test_zero_mean(self, nlat, alpha, tau, grid, num_samples, atol, verbose=False):
        """Sample mean over many realizations is near zero (DC spectral coefficient is forced to 0)."""
        field = GaussianRandomFieldS2(as_grid(grid, nlat=nlat, nlon=2 * nlat), alpha=alpha, tau=tau).to(self.device)

        set_seed(333)
        u = field(num_samples)  # (num_samples, nlat, 2*nlat)

        batch_mean = u.mean(dim=0)
        expected = torch.zeros_like(batch_mean)
        self.assertTrue(compare_tensors("zero mean", batch_mean, expected, atol=atol, rtol=0.0, verbose=verbose))

    @parameterized.expand(
        [
            [16, 2.0, 4.0, 3.0, "equiangular", 200],
            [16, 2.0, 4.0, 3.0, "legendre-gauss", 200],
        ]
    )
    def test_power_spectrum_ordering(self, nlat, alpha_rough, alpha_smooth, tau, grid, num_samples, verbose=False):
        """Larger alpha moves the variance from high degrees to low ones: a smoother field, with smaller differences between neighbouring points."""
        field_rough = GaussianRandomFieldS2(as_grid(grid, nlat=nlat, nlon=2 * nlat), alpha=alpha_rough, tau=tau).to(self.device)
        field_smooth = GaussianRandomFieldS2(as_grid(grid, nlat=nlat, nlon=2 * nlat), alpha=alpha_smooth, tau=tau).to(self.device)

        set_seed(333)
        u_rough = field_rough(num_samples)
        set_seed(333)
        u_smooth = field_smooth(num_samples)

        roughness_rough = torch.diff(u_rough, dim=-1).pow(2).mean().item()
        roughness_smooth = torch.diff(u_smooth, dim=-1).pow(2).mean().item()
        self.assertLess(roughness_smooth, roughness_rough, "Larger alpha should produce a smoother field")
