# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks for the real UHF bridge, including non-interchangeable spin pairs."""

from types import SimpleNamespace

import numpy as np
import pytest

from cudaq_algorithms import chemistry, fermion


def _blocks():
    h = {"alpha": np.diag([2., 3.]), "beta": np.diag([4., 5.])}
    g = {k: np.zeros((2, ) * 4) for k in ("aa", "ab", "bb")}
    g["ab"][0, 0, 1, 1] = 6.
    g["ab"][1, 1, 0, 0] = 8.
    return h, g


def test_pair_exchange_switches_spin_labels():
    h, g = _blocks()
    one, two = chemistry.spin_orbital_tensors(h, g)
    np.testing.assert_array_equal(one, np.diag([2., 4., 3., 5.]))
    expected = np.zeros_like(two)
    expected[0, 3, 3, 0] = expected[3, 0, 0, 3] = 3.
    expected[2, 1, 1, 2] = expected[1, 2, 2, 1] = 4.
    np.testing.assert_array_equal(two, expected)


@pytest.mark.parametrize("key", ["alpha", "beta", "aa", "ab", "bb"])
def test_required_blocks(key):
    h, g = _blocks()
    del (h if key in h else g)[key]
    with pytest.raises(ValueError, match=key):
        chemistry.spin_orbital_tensors(h, g)


@pytest.mark.parametrize("key", ["aa", "bb"])
def test_same_spin_pair_exchange_is_required(key):
    h, g = _blocks()
    g[key][0, 0, 1, 1] = 7.
    with pytest.raises(ValueError, match="pair-exchange"):
        chemistry.spin_orbital_tensors(h, g)


@pytest.mark.parametrize("index", [(1, 0, 0, 0), (0, 0, 1, 0)])
def test_mixed_spin_within_pair_symmetry(index):
    h, g = _blocks()
    g["ab"][index] = 1.
    with pytest.raises(ValueError, match="within each pair"):
        chemistry.spin_orbital_tensors(h, g)
    chemistry.spin_orbital_tensors(h, g, validate_symmetry=False)


def test_incompatible_blocks():
    h, g = _blocks()
    for one, eri, error in [
        (h, g["ab"], "both"),
        (h["alpha"], g, "both"),
        (dict(h, beta=np.eye(3)), g, "square"),
        (dict(h, beta=np.triu(np.ones((2, 2)))), g, "symmetric"),
        (dict(h, alpha=1j * h["alpha"]), g, "real"),
        (h, dict(g, aa=np.zeros((3, ) * 4)), "matching"),
        (h, dict(g, ba=g["ab"]), "exactly"),
        (h, dict(g, bb=np.full((2, ) * 4, np.nan)), "finite"),
    ]:
        with pytest.raises(ValueError, match=error):
            chemistry.qubit_hamiltonian(one, eri)


@pytest.fixture(scope="module")
def oh():
    pytest.importorskip("pyscf")
    from pyscf import gto, scf

    mol = gto.M(atom="O 0 0 0; H 0 0 0.97",
                unit="Angstrom",
                basis="sto-3g",
                spin=1,
                verbose=0)
    mf = scf.UHF(mol).run()
    assert mf.converged
    return mf, chemistry.from_pyscf(mf)


def test_mixed_orbitals_against_atomic_integrals(oh):
    mf, (h, g, _) = oh
    alpha, beta = mf.mo_coeff
    assert not np.allclose(alpha, beta)
    ao = mf.mol.intor("int2e", aosym="s1")
    # Contract the AO integrals directly, independent of ao2mo.
    for key, left, right in [("aa", alpha, alpha), ("ab", alpha, beta),
                             ("bb", beta, beta), ("ba", beta, alpha)]:
        expected = np.einsum("ijkl,ip,jq,kr,ls->pqrs",
                             ao,
                             left,
                             left,
                             right,
                             right,
                             optimize=True)
        actual = g["ab"].transpose(2, 3, 0, 1) if key == "ba" else g[key]
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    for key, c in h.items():
        coeff = alpha if key == "alpha" else beta
        np.testing.assert_allclose(c,
                                   coeff.T @ mf.get_hcore() @ coeff,
                                   atol=1e-10,
                                   rtol=0)
    assert not np.allclose(g["ab"], g["ab"].transpose(2, 3, 0, 1))


def _terms(operator, width):
    return {
        t.get_pauli_word(width): complex(t.evaluate_coefficient())
        for t in operator
    }


def test_uhf_determinant_energy_and_jordan_wigner(oh):
    mf, (h, g, offset) = oh
    occ = np.asarray(mf.mo_occ).T.ravel()
    direct = chemistry.qubit_hamiltonian(h, g, scalar_offset=offset)
    terms = _terms(direct, len(occ))
    # Only I/Z words have diagonal matrix elements in a determinant.
    energy = sum(v * (-1)**sum(occ[i] for i, p in enumerate(word) if p == "Z")
                 for word, v in terms.items() if not set(word) & {"X", "Y"})
    assert abs(energy - mf.e_tot) < 1e-9
    expanded = chemistry.spin_orbital_tensors(h, g)
    explicit = fermion.jordan_wigner(*expanded,
                                     scalar_offset=offset,
                                     tolerance=1e-12)
    assert terms == pytest.approx(_terms(explicit, len(occ)), abs=1e-11)


@pytest.mark.parametrize("restricted", ["RHF", "ROHF"])
def test_identical_orbitals_recover_restricted_tensors(restricted):
    pytest.importorskip("pyscf")
    from pyscf import gto, scf

    mol = gto.M(atom="H 0 0 0; H 0 0 0.74",
                basis="sto-3g",
                spin=0 if restricted == "RHF" else 2,
                verbose=0)
    mf = getattr(scf, restricted)(mol).run()
    assert mf.converged
    h, g, e = chemistry.from_pyscf(mf)
    assert isinstance(h, np.ndarray) and isinstance(g, np.ndarray)
    copy = SimpleNamespace(mol=mol,
                           mo_coeff=np.stack([mf.mo_coeff] * 2),
                           get_hcore=mf.get_hcore,
                           energy_nuc=mf.energy_nuc)
    blocks, pairs, offset = chemistry.from_pyscf(copy)
    assert offset == e
    for a, b in zip(chemistry.spin_orbital_tensors(h, g),
                    chemistry.spin_orbital_tensors(blocks, pairs)):
        np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)


def test_invalid_coefficients(oh):
    mf, _ = oh
    for c, error in [(mf.mo_coeff * 1j, "real UHF"),
                     (mf.mo_coeff[:1], "mo_coeff"),
                     (mf.mo_coeff[:, :-1, :], "dimensions"),
                     ((mf.mo_coeff[0], mf.mo_coeff[1, :,
                                                   1:]), "match in shape")]:
        bad = SimpleNamespace(mol=mf.mol, mo_coeff=c, get_hcore=mf.get_hcore)
        with pytest.raises(ValueError, match=error):
            chemistry.from_pyscf(bad)
