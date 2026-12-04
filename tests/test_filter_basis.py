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

import math
import unittest
from fractions import Fraction

import torch
from parameterized import parameterized
from testutils import compare_tensors

from torch_harmonics.filter_basis import (
    FourierBesselFilterBasis,
    HarmonicFilterBasis,
    PiecewiseLinearFilterBasis,
    ZernikeFilterBasis,
    get_filter_basis,
)


# quadrature grid on the disk for integration tests
def _disk_quadrature(r_cutoff, nr=100, nphi=400):
    """Midpoint-rule quadrature on the disk: returns (r, phi, dr, dphi)."""
    dr = r_cutoff / nr
    dphi = 2 * math.pi / nphi
    r = (torch.arange(nr, dtype=torch.float64) + 0.5) * dr
    phi = torch.arange(nphi, dtype=torch.float64) * dphi
    r, phi = torch.meshgrid(r, phi, indexing="ij")
    return r, phi, dr, dphi


def _eval_dense(basis, r, phi, r_cutoff):
    """Evaluate all basis functions on a dense grid, returning (kernel_size, nr, nphi)."""
    iidx, vals = basis.compute_support_vals(r, phi, r_cutoff=r_cutoff)
    nr, nphi = r.shape
    with torch.sparse.check_sparse_tensor_invariants(enable=False):
        psi = torch.sparse_coo_tensor(iidx.t(), vals, size=(basis.kernel_size, nr, nphi)).to_dense()
    return psi


def _zernike_radial_exact(n, m, r):
    """R_n^m(r) from its closed-form sum, in exact rational arithmetic."""
    total = Fraction(0)
    for k in range((n - m) // 2 + 1):
        coefficient = Fraction(math.factorial(n - k), math.factorial(k) * math.factorial((n + m) // 2 - k) * math.factorial((n - m) // 2 - k))
        total += (-1) ** k * coefficient * r ** (n - 2 * k)
    return total


class TestFilterBasis(unittest.TestCase):
    """Tests for filter basis analytical properties."""

    # ------------------------------------------------------------------
    # L2 normalization: ||psi_i||_L2 ~ 1 for normalized bases
    # ------------------------------------------------------------------
    # The piecewise-linear basis is intentionally excluded: it is a partition-of-unity
    # interpolation basis (its defining property is that the hat functions sum to 1 in
    # the interior support), not an L2-orthonormal expansion. Imposing unit L2 norm on
    # its hats would break the partition-of-unity property that test_piecewise_linear_partition_of_unity
    # checks.
    @parameterized.expand(
        [
            # basis_type, kernel_shape, r_cutoff
            ["harmonic", (2, 2), 0.5],
            ["harmonic", (3, 3), 0.3],
            ["zernike", (3,), 0.5],
            ["zernike", (4,), 0.3],
            ["fourier-bessel", (3, 3), 0.5],
            ["fourier-bessel", (2, 2), 0.3],
        ],
        skip_on_empty=True,
    )
    def test_l2_normalization(self, basis_type, kernel_shape, r_cutoff, tol=1e-2):
        """L2-normalized bases have unit norm on the unit disk.

        On a physical disk of radius R the norm equals R (Jacobian factor),
        so we check ||psi_i||_{L2(disk R)} ~ R.
        """
        basis = get_filter_basis(kernel_shape=kernel_shape, basis_type=basis_type)
        r, phi, dr, dphi = _disk_quadrature(r_cutoff, nr=150, nphi=600)
        psi = _eval_dense(basis, r, phi, r_cutoff)

        for i in range(basis.kernel_size):
            norm_sq = (psi[i] ** 2 * r * dr * dphi).sum()
            norm = norm_sq.sqrt().item()
            self.assertAlmostEqual(norm, r_cutoff, delta=tol, msg=f"basis {basis_type} k={i}: ||psi||={norm:.6f}, expected ~{r_cutoff}")

    # ------------------------------------------------------------------
    # Orthogonality: <psi_i, psi_j> ~ 0 for i != j
    # ------------------------------------------------------------------
    # The harmonic basis is intentionally excluded: it is a Hann-windowed tensor product of
    # sin/cos in Cartesian (x, y), which is orthogonal on a square but not on the disk
    # (cross terms like int_disk cos(pi x) cos(pi y) hann^2(r) r dr dphi are not zero).
    @parameterized.expand(
        [
            ["zernike", (3,), 0.5],
            ["zernike", (4,), 0.3],
            ["fourier-bessel", (3, 3), 0.5],
            ["fourier-bessel", (2, 2), 0.3],
        ],
        skip_on_empty=True,
    )
    def test_orthogonality(self, basis_type, kernel_shape, r_cutoff, tol=5e-2):
        """Inner products <psi_i, psi_j> should be ~0 for i != j on orthogonal bases."""
        basis = get_filter_basis(kernel_shape=kernel_shape, basis_type=basis_type)
        r, phi, dr, dphi = _disk_quadrature(r_cutoff, nr=150, nphi=600)
        psi = _eval_dense(basis, r, phi, r_cutoff)

        K = basis.kernel_size
        # compute Gram matrix G_ij = <psi_i, psi_j> with disk measure r dr dphi
        weight = r * dr * dphi
        gram = torch.einsum("inm,jnm,nm->ij", psi, psi, weight)

        # off-diagonal should be near zero
        off_diag = gram - torch.diag(gram.diag())
        max_off = off_diag.abs().max().item()
        self.assertLess(max_off, tol, msg=f"basis {basis_type}: max off-diagonal inner product = {max_off:.6f}")

    # ------------------------------------------------------------------
    # kernel_size consistency: number of returned basis functions matches kernel_size
    # ------------------------------------------------------------------
    @parameterized.expand(
        [
            ["piecewise linear", (3,)],
            ["piecewise linear", (3, 3)],
            ["piecewise linear", (4, 2)],
            ["harmonic", (2, 2)],
            ["harmonic", (3, 3)],
            ["zernike", (3,)],
            ["zernike", (5,)],
            ["fourier-bessel", (3, 3)],
        ],
        skip_on_empty=True,
    )
    def test_kernel_size_consistency(self, basis_type, kernel_shape):
        """compute_support_vals should return exactly kernel_size distinct basis functions."""
        basis = get_filter_basis(kernel_shape=kernel_shape, basis_type=basis_type)
        r_cutoff = 0.5
        r, phi, _, _ = _disk_quadrature(r_cutoff, nr=50, nphi=200)
        iidx, vals = basis.compute_support_vals(r, phi, r_cutoff=r_cutoff)

        # kernel indices returned should span [0, kernel_size)
        kernel_ids = iidx[:, 0].unique()
        self.assertEqual(len(kernel_ids), basis.kernel_size, msg=f"{basis_type}: expected {basis.kernel_size} basis functions, got {len(kernel_ids)}")
        self.assertEqual(kernel_ids.min().item(), 0)
        self.assertEqual(kernel_ids.max().item(), basis.kernel_size - 1)

    # ------------------------------------------------------------------
    # Support: no values outside the cutoff radius
    # ------------------------------------------------------------------
    @parameterized.expand(
        [
            ["piecewise linear", (3,), 0.3],
            ["piecewise linear", (3, 3), 0.5],
            ["harmonic", (3, 3), 0.3],
            ["zernike", (3,), 0.5],
            ["fourier-bessel", (3, 3), 0.5],
        ],
        skip_on_empty=True,
    )
    def test_support_within_cutoff(self, basis_type, kernel_shape, r_cutoff):
        """All returned values should come from r <= r_cutoff."""
        basis = get_filter_basis(kernel_shape=kernel_shape, basis_type=basis_type)
        # use a grid that extends beyond r_cutoff
        r_max = r_cutoff * 2.0
        nr, nphi = 100, 200
        dr = r_max / nr
        dphi = 2 * math.pi / nphi
        r = (torch.arange(nr, dtype=torch.float64) + 0.5) * dr
        phi = torch.arange(nphi, dtype=torch.float64) * dphi
        r, phi = torch.meshgrid(r, phi, indexing="ij")

        iidx, vals = basis.compute_support_vals(r, phi, r_cutoff=r_cutoff)
        r_vals = r[iidx[:, 1], iidx[:, 2]]
        self.assertTrue((r_vals <= r_cutoff).all(), msg=f"{basis_type}: found values at r > r_cutoff")

    # ------------------------------------------------------------------
    # Isotropy: isotropic basis functions should be rotationally invariant
    # ------------------------------------------------------------------
    @parameterized.expand(
        [
            ["piecewise linear", (3,), 0.5],
            ["piecewise linear", (3, 3), 0.3],
            ["harmonic", (3, 3), 0.3],
            ["zernike", (3,), 0.5],
            ["fourier-bessel", (3, 3), 0.5],
        ],
        skip_on_empty=True,
    )
    def test_isotropic_invariance(self, basis_type, kernel_shape, r_cutoff, tol=1e-10):
        """Basis functions marked isotropic should not depend on phi."""
        basis = get_filter_basis(kernel_shape=kernel_shape, basis_type=basis_type)

        # evaluate on two phi slices at the same radii
        nr = 50
        dr = r_cutoff / nr
        r1d = (torch.arange(nr, dtype=torch.float64) + 0.5) * dr
        phi_a = torch.full_like(r1d, 0.0)
        phi_b = torch.full_like(r1d, math.pi / 3)

        r_a = r1d.unsqueeze(1)
        r_b = r1d.unsqueeze(1)
        phi_a = phi_a.unsqueeze(1)
        phi_b = phi_b.unsqueeze(1)

        psi_a = _eval_dense(basis, r_a, phi_a, r_cutoff)
        psi_b = _eval_dense(basis, r_b, phi_b, r_cutoff)

        for k, is_iso in enumerate(basis.isotropic_mask):
            if is_iso:
                diff = (psi_a[k] - psi_b[k]).abs().max().item()
                self.assertLess(diff, tol, msg=f"{basis_type} k={k}: isotropic basis varies with phi, max diff={diff:.2e}")

    # ------------------------------------------------------------------
    # Fourier-Bessel: boundary condition psi(r_cutoff, phi) = 0
    # ------------------------------------------------------------------
    @parameterized.expand(
        [
            [(2, 2), 0.3],
            [(3, 3), 0.5],
        ],
        skip_on_empty=True,
    )
    def test_fourier_bessel_boundary(self, kernel_shape, r_cutoff, tol=1e-10):
        """Fourier-Bessel basis should vanish at r = r_cutoff (Dirichlet BC)."""
        basis = get_filter_basis(kernel_shape=kernel_shape, basis_type="fourier-bessel")

        nphi = 100
        dphi = 2 * math.pi / nphi
        r = torch.full((1, nphi), r_cutoff, dtype=torch.float64)
        phi = (torch.arange(nphi, dtype=torch.float64) * dphi).unsqueeze(0)

        # the support filter r <= r_cutoff is inclusive, so points exactly at r_cutoff
        # pass through; r/r_cutoff = 1 then makes J_m(alpha) = 0 by construction.
        psi = _eval_dense(basis, r, phi, r_cutoff)

        for k in range(basis.kernel_size):
            max_val = psi[k].abs().max().item()
            self.assertLess(max_val, tol, msg=f"fourier-bessel k={k}: |psi(r_cutoff)|={max_val:.2e}, expected ~0")

    # ------------------------------------------------------------------
    # Zernike: R_n^m(1) = 1 for all (n, m)
    # ------------------------------------------------------------------
    @parameterized.expand([[n, m] for n in (0, 1, 3, 5, 6, 8, 12, 16, 20) for m in range(n % 2, n + 1, 2)], skip_on_empty=True)
    def test_zernike_radial_matches_closed_form(self, n, m, tol=1e-10, verbose=False):
        """R_n^m against the closed-form sum evaluated in rational arithmetic."""
        basis = get_filter_basis(kernel_shape=(n + 1,), basis_type="zernike")
        nodes = [Fraction(i, 16) for i in range(17)]
        expected = [float(_zernike_radial_exact(n, m, node)) for node in nodes]
        r = torch.tensor([float(node) for node in nodes], dtype=torch.float64)
        degree, order = torch.full_like(r, n, dtype=torch.int64), torch.full_like(r, m, dtype=torch.int64)

        actual = basis.zernikeradial(r, degree, order)

        expected = torch.tensor(expected, dtype=torch.float64)
        self.assertTrue(compare_tensors("radial polynomial", actual, expected, atol=tol, rtol=0.0, verbose=verbose))

    @parameterized.expand(
        [
            [torch.float32, [(24, 0), (31, 5)], 8e-6],
            [torch.float64, [(40, 0)], 1e-12],
            [torch.float64, [(42, 0), (60, 4), (61, 61)], 1e-12],
        ],
        skip_on_empty=True,
    )
    def test_zernike_radial_high_order_matches_closed_form(self, dtype, pairs, atol, verbose=False):
        """Use exact factorials to check cancellation near the rim and degrees beyond the old overflow."""
        basis = get_filter_basis(kernel_shape=max(n for n, _ in pairs) + 1, basis_type="zernike")
        nodes = [Fraction(0), Fraction(1, 2), Fraction(15, 16), Fraction(255, 256), Fraction(1)]
        r = torch.tensor([float(node) for node in nodes], dtype=dtype).expand(len(pairs), -1)
        degree, order = torch.tensor(pairs).T.unsqueeze(-1)
        expected = torch.tensor([[float(_zernike_radial_exact(n, m, node)) for node in nodes] for n, m in pairs], dtype=dtype)

        actual = basis.zernikeradial(r, degree, order)

        self.assertTrue(compare_tensors("high-order radial polynomial", actual, expected, atol=atol, rtol=0.0, verbose=verbose))

    def test_zernike_radial_broadcasts_degree_and_order(self, n=6, m=2, tol=1e-10):
        """One (n, m) pair at several radii, as one-element or zero-dimensional tensors."""
        basis = get_filter_basis(kernel_shape=(n + 1,), basis_type="zernike")
        nodes = [Fraction(i, 16) for i in range(17)]
        r = torch.tensor([float(node) for node in nodes], dtype=torch.float64)
        expected = torch.tensor([float(_zernike_radial_exact(n, m, node)) for node in nodes], dtype=torch.float64)
        for degree, order in [(torch.tensor([n]), torch.tensor([m])), (torch.tensor(n), torch.tensor(m))]:
            actual = basis.zernikeradial(r, degree, order)
            self.assertEqual(actual.shape, r.shape)
            self.assertLess((actual - expected).abs().max().item(), tol)

    @parameterized.expand([[4], [7], [10]])
    def test_zernike_poly_matches_closed_form(self, kernel_shape, tol=1e-10):
        """Every basis function of one call at once, with both the cosine and the sine branch, against the closed form."""
        basis = get_filter_basis(kernel_shape=(kernel_shape,), basis_type="zernike")
        generator = torch.Generator().manual_seed(333)
        npoints = 20
        r = torch.rand(npoints, dtype=torch.float64, generator=generator)
        phi = 2 * math.pi * torch.rand(npoints, dtype=torch.float64, generator=generator)
        # one entry per (basis function, point), as compute_support_vals lays them out
        n = torch.tensor([i for i in range(kernel_shape) for _ in range(i + 1) for _ in range(npoints)])
        l = torch.tensor([j for i in range(kernel_shape) for j in range(i + 1) for _ in range(npoints)])
        r, phi = r.repeat(basis.kernel_size), phi.repeat(basis.kernel_size)
        actual = basis.zernikepoly(r, phi, n, l)

        expected = []
        for ni, li, ri, pi in zip(n.tolist(), l.tolist(), r.tolist(), phi.tolist()):
            mi = 2 * li - ni
            radial = float(_zernike_radial_exact(ni, abs(mi), Fraction(ri)))
            expected.append(radial * (math.sin(mi * pi) if mi < 0 else math.cos(mi * pi)))
        self.assertLess((actual - torch.tensor(expected, dtype=torch.float64)).abs().max().item(), tol)

    @parameterized.expand([[torch.float16], [torch.bfloat16]])
    def test_zernike_radial_in_low_precision(self, dtype, tol=5e-2):
        """Check that the radial polynomials remain finite and accurate for low-precision inputs."""
        basis = get_filter_basis(kernel_shape=(11,), basis_type="zernike")
        for n, m in [(9, 9), (9, 1), (10, 2), (10, 0)]:
            for node in (Fraction(1, 2), Fraction(1)):
                r = torch.tensor([float(node)], dtype=dtype)
                actual = basis.zernikeradial(r, torch.tensor([n]), torch.tensor([m]))
                self.assertTrue(bool(torch.isfinite(actual).all()), msg=f"R_{n}^{m}({node}) in {dtype}")
                self.assertLess(abs(actual.item() - float(_zernike_radial_exact(n, m, node))), tol, msg=f"R_{n}^{m}({node}) in {dtype}")

    @parameterized.expand(
        [
            [(3,)],
            [(4,)],
            [(5,)],
            [(9,)],
            [(13,)],
            [(21,)],
        ],
        skip_on_empty=True,
    )
    def test_zernike_radial_at_boundary(self, kernel_shape, tol=1e-10):
        """Zernike radial polynomial R_n^|m|(1) should equal 1."""
        basis = get_filter_basis(kernel_shape=kernel_shape, basis_type="zernike")

        # evaluate R_n^m at r=1 by setting r=r_cutoff and phi=0
        r_cutoff = 1.0
        r = torch.ones(1, 1, dtype=torch.float64)
        phi = torch.zeros(1, 1, dtype=torch.float64)

        iidx, vals = basis.compute_support_vals(r, phi, r_cutoff=r_cutoff)

        # group by kernel index to check each basis function
        nmax = kernel_shape[0] if isinstance(kernel_shape, tuple) else kernel_shape
        idx = 0
        for n in range(nmax):
            for l in range(n + 1):
                m = 2 * l - n
                # at r=1, phi=0: Z_n^m = R_n^|m|(1) * cos(m*0) = R_n^|m|(1) * 1 for m >= 0
                # for m < 0: Z_n^m = R_n^|m|(1) * sin(m*0) = 0
                mask = iidx[:, 0] == idx
                if mask.any():
                    v = vals[mask].item()
                    # L2 normalization factor
                    epsilon_m = 2.0 if m == 0 else 1.0
                    norm = math.sqrt(math.pi * epsilon_m / (2.0 * (n + 1)))
                    if m >= 0:
                        # R_n^m(1) = 1, angular = cos(m*0) = 1, so val = 1/norm
                        expected = 1.0 / norm
                        self.assertAlmostEqual(v, expected, delta=tol, msg=f"zernike (n={n},m={m}): R(1)={v*norm:.6f}, expected 1.0")
                    else:
                        # angular = sin(m*0) = 0
                        self.assertAlmostEqual(v, 0.0, delta=tol, msg=f"zernike (n={n},m={m}): expected 0 at phi=0")
                idx += 1

    # ------------------------------------------------------------------
    # Piecewise linear: partition of unity for isotropic case
    # ------------------------------------------------------------------
    @parameterized.expand(
        [
            [(3,), 0.3],
            [(5,), 0.5],
            [(7,), 0.4],
        ],
        skip_on_empty=True,
    )
    def test_piecewise_linear_partition_of_unity(self, kernel_shape, r_cutoff, tol=1e-10):
        """Isotropic piecewise-linear basis should sum to ~1 between the inner collocation points."""
        basis = get_filter_basis(kernel_shape=kernel_shape, basis_type="piecewise linear")
        nr_grid = 200
        dr_grid = r_cutoff / nr_grid
        r = (torch.arange(nr_grid, dtype=torch.float64) + 0.5) * dr_grid
        phi = torch.zeros_like(r)  # isotropic, phi doesn't matter

        r = r.unsqueeze(1)
        phi = phi.unsqueeze(1)

        psi = _eval_dense(basis, r, phi, r_cutoff)
        total = psi.sum(dim=0).squeeze()

        # Partition of unity only holds up to the last collocation point. Collocation
        # points sit at 0, dr, ..., (K-1)*dr where dr = 2*r_cutoff/(nr+1) and
        # K = (nr+1)//2 is the number of distinct radii. Past (K-1)*dr only the outermost
        # hat contributes and the sum decays linearly to 0 at r_cutoff.
        nr = kernel_shape[0]
        dr_basis = 2.0 * r_cutoff / (nr + 1)
        K = (nr + 1) // 2
        r_last = (K - 1) * dr_basis
        interior = r.squeeze() <= r_last
        interior_sum = total[interior]
        max_err = (interior_sum - 1.0).abs().max().item()
        self.assertLess(max_err, tol, msg=f"piecewise linear {kernel_shape}: partition-of-unity error = {max_err:.2e}")

    # ------------------------------------------------------------------
    # isotropic_mask length matches kernel_size
    # ------------------------------------------------------------------
    @parameterized.expand(
        [
            ["piecewise linear", (3,)],
            ["piecewise linear", (3, 3)],
            ["harmonic", (3, 3)],
            ["zernike", (4,)],
            ["fourier-bessel", (3, 3)],
        ],
        skip_on_empty=True,
    )
    def test_isotropic_mask_length(self, basis_type, kernel_shape):
        """isotropic_mask should have exactly kernel_size entries."""
        basis = get_filter_basis(kernel_shape=kernel_shape, basis_type=basis_type)
        self.assertEqual(len(basis.isotropic_mask), basis.kernel_size)


class TestFilterBasisEquality(unittest.TestCase):
    """Bases compare and hash by what defines them, not by identity: psi is shared by that key."""

    @parameterized.expand(
        [
            [PiecewiseLinearFilterBasis, (3, 2)],
            [HarmonicFilterBasis, (2, 3)],
            [ZernikeFilterBasis, 4],
            [FourierBesselFilterBasis, 5],
        ]
    )
    def test_bases_built_alike_are_equal(self, cls, kernel_shape):
        a, b = cls(kernel_shape=kernel_shape), cls(kernel_shape=kernel_shape)
        self.assertIsNot(a, b)
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(len({a, b}), 1)

    def test_equivalent_kernel_shapes_are_equal(self):
        """Spellings each basis normalizes to the same shape give the same basis."""
        self.assertEqual(PiecewiseLinearFilterBasis(3), PiecewiseLinearFilterBasis((3, 1)))
        self.assertEqual(HarmonicFilterBasis(3), HarmonicFilterBasis([3, 3]))
        self.assertEqual(ZernikeFilterBasis(4), ZernikeFilterBasis((4,)))

    def test_bases_that_differ_are_not_equal(self):
        self.assertNotEqual(PiecewiseLinearFilterBasis((3, 2)), PiecewiseLinearFilterBasis((3, 3)))
        # the same kernel shape, but a different family of functions
        self.assertNotEqual(ZernikeFilterBasis(4), FourierBesselFilterBasis(4))
        self.assertNotEqual(PiecewiseLinearFilterBasis(3), "piecewise linear")

    def test_normalization_is_part_of_the_basis(self):
        """The unnormalized harmonic basis has other values, so it is not equal."""
        self.assertNotEqual(HarmonicFilterBasis(3), HarmonicFilterBasis(3, normalize=False))
        self.assertEqual(get_filter_basis(kernel_shape=(3, 3), basis_type="harmonic"), HarmonicFilterBasis(3))

    def test_the_morlet_alias_is_removed(self):
        """'morlet', the unnormalized harmonic basis, is no longer a basis type; the error names the replacements."""
        with self.assertRaisesRegex(ValueError, "harmonic.*normalize=False"):
            get_filter_basis(kernel_shape=(3, 3), basis_type="morlet")
