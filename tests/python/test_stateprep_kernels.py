# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate the state-preparation kernels against dense references.

Each ansatz kernel is checked against an independently computed dense
reference: the ordered product of single-term matrix exponentials
``prod_j exp(i * theta_k * c_kj * P_kj)`` applied to the Hartree-Fock
determinant, with the terms taken from the operator pool in kernel
parameter order. The terms within one generator mutually commute, so the
reference is exact even where the circuits interleave the term
exponentials in a different order; the check pins the circuits, the pool
contents, and the parameter ordering.

Invalid-input tests pin the host-side validation: the error cases the
C++ bindings defined (odd qubit counts, odd electrons at spin 0, odd
spin-orbital counts) plus explicit guards where the C++ had undefined
behavior (counts that are negative, fractional, or mutually
inconsistent).
"""

import numpy as np
import pytest

import cudaq
import cudaq_algorithms as algorithms
from cudaq_algorithms.stateprep._kernels import _ordered_double_excitation

from dense_references import dense_matrix

# ----------------------------------------------------------------------------
# Entry kernels
# ----------------------------------------------------------------------------


@cudaq.kernel
def _uccsd_entry(num_qubits: int, occupied: list[int], thetas: list[float],
                 num_electrons: int, spin: int):
    q = cudaq.qvector(num_qubits)
    for i in range(len(occupied)):
        x(q[occupied[i]])
    algorithms.stateprep.uccsd(q, thetas, num_electrons, spin)


@cudaq.kernel
def _uccgsd_entry(num_qubits: int, occupied: list[int], thetas: list[float],
                  words: list[list[cudaq.pauli_word]],
                  coeffs: list[list[float]]):
    q = cudaq.qvector(num_qubits)
    for i in range(len(occupied)):
        x(q[occupied[i]])
    algorithms.stateprep.uccgsd(q, thetas, words, coeffs)


@cudaq.kernel
def _upccgsd_entry(num_qubits: int, occupied: list[int], thetas: list[float],
                   words: list[list[cudaq.pauli_word]],
                   coeffs: list[list[float]]):
    q = cudaq.qvector(num_qubits)
    for i in range(len(occupied)):
        x(q[occupied[i]])
    algorithms.stateprep.upccgsd(q, thetas, words, coeffs)


@cudaq.kernel
def _ceo_entry(num_qubits: int, occupied: list[int], thetas: list[float],
               words: list[list[cudaq.pauli_word]], coeffs: list[list[float]]):
    q = cudaq.qvector(num_qubits)
    for i in range(len(occupied)):
        x(q[occupied[i]])
    algorithms.stateprep.ceo(q, thetas, words, coeffs)


# ----------------------------------------------------------------------------
# Dense reference machinery
# ----------------------------------------------------------------------------


def _hf_occupation(num_electrons, spin):
    if spin == 0:
        return list(range(num_electrons))
    n_occ_beta = (num_electrons - spin) // 2
    n_occ_alpha = num_electrons - n_occ_beta
    return sorted([2 * i for i in range(n_occ_alpha)] +
                  [2 * i + 1 for i in range(n_occ_beta)])


def _hf_ket(num_qubits, occupation):
    index = sum(1 << orbital for orbital in occupation)
    ket = np.zeros(1 << num_qubits, dtype=np.complex128)
    ket[index] = 1.0
    return ket


def _thetas(seed, count):
    rng = np.random.default_rng(seed)
    return (0.4 * rng.standard_normal(count)).tolist()


def _uccsd_angles(recipe, num_qubits, num_electrons, count):
    # "random" draws both signs. "arithmetic" keeps every |theta| >= 0.2.
    if recipe == "random":
        return _thetas(num_qubits * 100 + num_electrons, count)
    if recipe == "arithmetic":
        return [0.2 + 0.01 * index for index in range(count)]
    raise ValueError(f"unknown UCCSD angle recipe: {recipe}")


def _pool_term_groups(ops, num_qubits):
    """(word, coefficient) term lists per pool operator, in term order."""
    return [[(str(term.get_pauli_word(num_qubits)),
              float(term.evaluate_coefficient().real))
             for term in cudaq.SpinOperator(op)] for op in ops]


def _dense_product_reference(term_groups, thetas, num_qubits, ket, scale=1.0):
    """Apply prod_k prod_j exp(i scale theta_k c_kj P_kj) to ket, in order.

    exp_pauli(angle, qubits, word) implements exp(i * angle * P), so the
    uccgsd/upccgsd/ceo kernels realize scale = +1. The uccsd CNOT-ladder
    circuit uses rz(0.5 * theta) / rz(0.125 * theta) gadgets, which come
    out as exp(-i * (theta / 2) * c * P) in the pool convention:
    scale = -1/2.
    """
    from scipy.linalg import expm

    for theta, terms in zip(thetas, term_groups):
        for word, coefficient in terms:
            generator = dense_matrix([(1.0, word)], num_qubits)
            ket = expm(1.0j * scale * theta * coefficient * generator) @ ket
    return ket


def _state(kernel, *args):
    return np.array(cudaq.get_state(kernel, *args))


def _assert_close(actual, reference):
    # fp32 targets (e.g. the default `nvidia` simulator) land around 5e-6.
    single_precision = np.dtype(cudaq.complex()) == np.dtype(np.complex64)
    tol = 5e-5 if single_precision else 1e-12
    assert np.max(np.abs(actual - reference)) < tol


# ----------------------------------------------------------------------------
# Dense-exponential validation
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("angles", ["random", "arithmetic"])
@pytest.mark.parametrize(
    "num_qubits,num_electrons,spin",
    # (6, 2, 0) emits swapped and sorted mixed doubles in one ansatz.
    # (10, 5, 1) is open-shell (spin>0) and large enough to emit same-spin
    # alpha *and* beta doubles (3 each) -- the occupancy split the smaller
    # (6, 3, 1) case leaves empty.
    # (8, 4, 2) interleaves the occupied alpha and virtual beta indices; the
    # assertion below checks that the direct circuit still matches the pool.
    [(4, 2, 0), (6, 2, 0), (6, 3, 1), (8, 4, 0), (10, 5, 1), (8, 4, 2)])
def test_uccsd_kernel_matches_dense_exponential(num_qubits, num_electrons,
                                                spin, angles):
    pool = algorithms.stateprep.make_uccsd_operator_pool(
        num_qubits, num_electrons, spin)
    term_groups = _pool_term_groups(pool, num_qubits)
    thetas = _uccsd_angles(angles, num_qubits, num_electrons, len(pool))
    occupation = _hf_occupation(num_electrons, spin)

    actual = _state(_uccsd_entry, num_qubits, occupation, thetas,
                    num_electrons, spin)
    # One scale for every excitation. The pool carries the swap minus, so
    # swapped mixed doubles use -1/2 as well.
    reference = _dense_product_reference(term_groups,
                                         thetas,
                                         num_qubits,
                                         _hf_ket(num_qubits, occupation),
                                         scale=-0.5)
    _assert_close(actual, reference)


def test_uccsd_interleaved_mixed_double_matches_dense_exponential():
    num_qubits, num_electrons, spin = 8, 4, 2
    excitations = algorithms.stateprep.get_uccsd_excitations(
        num_qubits, num_electrons, spin)
    pool = algorithms.stateprep.make_uccsd_operator_pool(
        num_qubits, num_electrons, spin)
    mixed_offset = len(excitations[0]) + len(excitations[1])
    parameter_index = mixed_offset + excitations[2].index([4, 1, 3, 6])
    thetas = [0.0] * len(pool)
    thetas[parameter_index] = 0.4
    occupation = _hf_occupation(num_electrons, spin)

    actual = _state(_uccsd_entry, num_qubits, occupation, thetas,
                    num_electrons, spin)
    reference = _dense_product_reference(_pool_term_groups(pool, num_qubits),
                                         thetas,
                                         num_qubits,
                                         _hf_ket(num_qubits, occupation),
                                         scale=-0.5)
    # Only the [4, 1] -> [3, 6] amplitude is non-zero, so this assertion
    # isolates the mixed double whose occupied and virtual ranges overlap.
    _assert_close(actual, reference)


@pytest.mark.parametrize("num_qubits", [4, 6])
def test_uccgsd_kernel_matches_dense_exponential(num_qubits):
    words, coeffs = algorithms.stateprep.get_uccgsd_pauli_lists(num_qubits)
    pool = algorithms.stateprep.make_uccgsd_operator_pool(num_qubits)
    term_groups = _pool_term_groups(pool, num_qubits)
    thetas = _thetas(num_qubits, len(words))
    occupation = list(range(num_qubits // 2))

    actual = _state(_uccgsd_entry, num_qubits, occupation, thetas, words,
                    coeffs)
    reference = _dense_product_reference(term_groups, thetas, num_qubits,
                                         _hf_ket(num_qubits, occupation))
    _assert_close(actual, reference)


@pytest.mark.parametrize("num_qubits", [4, 8])
def test_upccgsd_kernel_matches_dense_exponential(num_qubits):
    words, coeffs = algorithms.stateprep.get_upccgsd_pauli_lists(num_qubits)
    pool = algorithms.stateprep.make_upccgsd_operator_pool(num_qubits)
    term_groups = _pool_term_groups(pool, num_qubits)
    thetas = _thetas(num_qubits + 7, len(words))
    occupation = list(range(num_qubits // 2))

    actual = _state(_upccgsd_entry, num_qubits, occupation, thetas, words,
                    coeffs)
    reference = _dense_product_reference(term_groups, thetas, num_qubits,
                                         _hf_ket(num_qubits, occupation))
    _assert_close(actual, reference)


# num_orbitals = 4 is the smallest size with same-spin doubles
# (they need four descending spatial orbitals).
@pytest.mark.parametrize("num_orbitals", [2, 3, 4])
def test_ceo_kernel_matches_dense_exponential(num_orbitals):
    num_qubits = 2 * num_orbitals
    words, coeffs = algorithms.stateprep.get_ceo_pauli_lists(num_orbitals)
    pool = algorithms.stateprep.make_ceo_operator_pool(num_orbitals)
    term_groups = _pool_term_groups(pool, num_qubits)
    thetas = _thetas(num_orbitals + 13, len(words))
    occupation = list(range(num_qubits // 2))

    actual = _state(_ceo_entry, num_qubits, occupation, thetas, words, coeffs)
    reference = _dense_product_reference(term_groups, thetas, num_qubits,
                                         _hf_ket(num_qubits, occupation))
    _assert_close(actual, reference)


# ----------------------------------------------------------------------------
# Host-side input validation
# ----------------------------------------------------------------------------


def test_invalid_inputs_raise():
    stateprep = algorithms.stateprep

    # Error cases the C++ bindings also defined (as ValueError, like every
    # other input guard in the package).
    with pytest.raises(ValueError, match="should be even"):
        stateprep.get_uccsd_excitations(5, 2, 0)
    with pytest.raises(ValueError, match="spin multiplicity"):
        stateprep.get_uccsd_excitations(4, 3, 0)
    with pytest.raises(ValueError, match="even number"):
        stateprep.make_upccgsd_operator_pool(7)

    # Guards where the C++ had undefined behavior (unsigned underflow)
    # or rejected the value at the size_t type level.
    with pytest.raises(ValueError, match="num_electrons cannot exceed"):
        stateprep.get_uccsd_excitations(4, 6, 0)
    with pytest.raises(ValueError, match="spin cannot exceed"):
        stateprep.get_uccsd_excitations(4, 1, 3)
    with pytest.raises(ValueError, match="does not fit"):
        stateprep.get_uccsd_excitations(4, 4, 2)
    with pytest.raises(ValueError, match="non-negative integer"):
        stateprep.get_uccsd_excitations(4, 2.5, 0)
    with pytest.raises(ValueError, match="non-negative integer"):
        stateprep.make_uccgsd_operator_pool(-4)
    with pytest.raises(ValueError, match="non-negative integer"):
        stateprep.make_ceo_operator_pool(-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        stateprep.get_ceo_pauli_lists(1.5)
    with pytest.raises(ValueError, match="non-negative integer"):
        stateprep.make_ceo_operator_pool(True)


def test_uccsd_rejects_open_shell_spin_with_odd_electron_difference():
    # spin is 2*S_z, so (num_electrons - spin) must be even when spin > 0.
    # An odd difference floors to spin+1, so (8, 4, 1) aliases (8, 4, 2).
    stateprep = algorithms.stateprep

    # Even electron count and odd spin: the enumerator itself must raise.
    with pytest.raises(ValueError, match="must be even when spin > 0"):
        stateprep.get_uccsd_excitations(8, 4, 1)
    # Odd electron count and even spin > 0. The pool is built by the same
    # enumerator, so the rejection must surface on this entry point too.
    with pytest.raises(ValueError, match="must be even when spin > 0"):
        stateprep.make_uccsd_operator_pool(6, 3, 2)
    # (10, 5, 2) would otherwise be a non-empty pool at the promoted spin 3.
    # The parameter counter uses the same enumerator and must raise first.
    with pytest.raises(ValueError, match="must be even when spin > 0"):
        stateprep.get_num_uccsd_parameters(10, 5, 2)


# ----------------------------------------------------------------------------
# UCCSD ladder / pool angle scale
# ----------------------------------------------------------------------------


@cudaq.kernel
def _one_double_entry(theta: float, p_occ: int, q_occ: int, r_virt: int,
                      s_virt: int):
    qubits = cudaq.qvector(4)
    x(qubits[0])
    x(qubits[1])
    algorithms.stateprep.double_excitation(qubits, theta, p_occ, q_occ, r_virt,
                                           s_virt)


@cudaq.kernel
def _double_excitation_entry(theta: float, p_occ: int, q_occ: int, r_virt: int,
                             s_virt: int):
    qubits = cudaq.qvector(4)
    # Superpose active |p_occ, q_occ> with inactive |q_occ> to check both
    # excitation amplitude/phase and identity action outside the 2D subspace.
    h(qubits[p_occ])
    x(qubits[q_occ])
    algorithms.stateprep.double_excitation(qubits, theta, p_occ, q_occ, r_virt,
                                           s_virt)


def test_double_excitation_negates_one_index_swap():
    # Swapping one pair sends tau = adag_r adag_s a_q a_p - h.c. to -tau.
    # The ladder must keep that minus: +theta on the H2 order [0, 1, 3, 2]
    # is -theta on the sorted order [0, 1, 2, 3]. The pool applies the
    # same minus, so both APIs stay antisymmetric.
    theta = 0.4
    swapped = _state(_one_double_entry, theta, 0, 1, 3, 2)
    ordered = _state(_one_double_entry, -theta, 0, 1, 2, 3)
    # Same state, not merely the same probabilities: the relative phase
    # between the Hartree-Fock determinant and the double excitation is
    # the correlation sign.
    _assert_close(swapped, ordered)


@pytest.mark.parametrize(
    "p_occ,q_occ,r_virt,s_virt",
    [
        (1, 3, 0, 2),
        (3, 1, 0, 2),
        (1, 3, 2, 0),
        (3, 1, 2, 0),
        (0, 3, 1, 2),
        (1, 2, 0, 3),
        (2, 3, 0, 1),
    ],
)
def test_double_excitation_overlapping_orderings_match_dense_generator(
        p_occ, q_occ, r_virt, s_virt):
    from scipy.linalg import expm

    num_qubits = 4
    theta = 0.4
    actual = _state(_double_excitation_entry, theta, p_occ, q_occ, r_virt,
                    s_virt)

    annihilation = []
    for mode in range(num_qubits):
        operator = np.zeros((1 << num_qubits, 1 << num_qubits),
                            dtype=np.complex128)
        for basis in range(1 << num_qubits):
            if basis & (1 << mode):
                lower_occupations = basis & ((1 << mode) - 1)
                sign = (-1)**lower_occupations.bit_count()
                operator[basis ^ (1 << mode), basis] = sign
        annihilation.append(operator)

    excitation = (annihilation[r_virt].conj().T @ annihilation[s_virt].conj().T
                  @ annihilation[q_occ] @ annihilation[p_occ])
    generator = 1.0j * (excitation - excitation.conj().T)
    initial = np.zeros(1 << num_qubits, dtype=np.complex128)
    initial[1 << q_occ] = 1.0 / np.sqrt(2.0)
    initial[(1 << p_occ) | (1 << q_occ)] = 1.0 / np.sqrt(2.0)
    reference = expm(-0.5j * theta * generator) @ initial

    _assert_close(actual, reference)


@cudaq.kernel
def _ordered_double_entry(theta: float, p_occ: int, q_occ: int, r_virt: int,
                          s_virt: int):
    qubits = cudaq.qvector(4)
    h(qubits[0])
    x(qubits[1])
    _ordered_double_excitation(qubits, theta, p_occ, q_occ, r_virt, s_virt)


@pytest.mark.parametrize(
    "indices,sign",
    [
        pytest.param((1, 0, 3, 2), 1, id="both-pairs-reversed"),
        pytest.param((0, 1, 3, 2), -1, id="virtual-pair-reversed"),
        pytest.param((1, 0, 2, 3), -1, id="occupied-pair-reversed"),
    ],
)
def test_ordered_double_excitation_pair_swap_sign(indices, sign):
    # A single swap flips the excitation amplitude; two swaps preserve it.
    # The untouched |0010> amplitude anchors the relative phase.
    theta = 0.4
    reference = np.zeros(16)
    reference[0b0010] = 1.0
    reference[0b0011] = np.cos(theta / 2)
    reference[0b1100] = sign * np.sin(theta / 2)
    _assert_close(_state(_ordered_double_entry, theta, *indices),
                  reference / np.sqrt(2.0))
