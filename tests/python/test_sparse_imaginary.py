# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The purely imaginary convention: ``H = iA`` for a real antisymmetric ``A``.

What this file pins:

- ``OracleKernels(phase="imaginary")`` makes ``SparseOracleEncoding``
  encode ``iA / alpha`` with ``alpha = d_padded * h`` unchanged and one
  value-scratch qubit fewer (no ``upper`` bit), both with reverse-paired
  slots (``+d`` / ``-d``, a non-trivial ``slot_flip``) and with the
  self-paired matchings of ``qrom_oracles``;
- ``U_A`` stays an involution;
- ``encode_sparse(A, antisymmetric=True)`` keeps the system width of ``A``
  (no dilation) and reports it;
- ``recover_real_time_evolution(..., hamiltonian="imaginary")`` returns
  ``exp(A t) u`` for a real ``u``, where the real-Hamiltonian recovery does
  not;
- non-antisymmetric input, nonzero diagonals, ``dilate`` together with
  ``antisymmetric``, an unknown ``phase`` and imaginary oracles in
  ``from_general_oracles`` all raise.

Circuit checks follow the two-level culture of ``test_sparse_oracle``: the
block against the exactly encoded (fixed-point) matrix at 1e-10, and that
matrix against the ideal one within the quantization bound.
"""

import math

import numpy as np
import pytest
import scipy.linalg

import cudaq

from cudaq_algorithms import (PauliLCU, PhaseSequence, QSVT,
                              recover_real_time_evolution)
from cudaq_algorithms import sim_utils as sim
from cudaq_algorithms.common_kernels import state_from
from cudaq_algorithms.sparse import (OracleKernels, SparseOracleEncoding,
                                     encode_sparse, qrom_oracles)
from dense_references import dense_matrix


def quantized_angle(value: float, h: float, value_bits: int) -> int:
    """Test-local copy of the oracle contract's fixed-point angle."""
    theta = math.asin(math.sqrt(min(1.0, abs(value) / h)))
    return min((1 << value_bits) - 1,
               int(round(theta / (0.5 * math.pi) * (1 << value_bits))))


def quantized_dense(matrix: np.ndarray, h: float,
                    value_bits: int) -> np.ndarray:
    """Each element's magnitude replaced by ``h sin^2(theta_q)``, signs
    exact."""
    quantized = np.zeros_like(matrix)
    for i, j in zip(*np.nonzero(matrix)):
        angle = quantized_angle(matrix[i, j], h, value_bits)
        magnitude = h * math.sin(angle / (1 << value_bits) * 0.5 * math.pi)**2
        quantized[i, j] = math.copysign(magnitude, matrix[i, j])
    return quantized


def quantization_atol(h: float, value_bits: int) -> float:
    return h * 0.5 * math.pi * 2.0**(-value_bits)


def real_ket(dim: int, seed: int = 11) -> np.ndarray:
    ket = np.random.default_rng(seed).normal(size=dim)
    return (ket / np.linalg.norm(ket)).astype(np.complex128)


def encoded_matrix(encoding) -> np.ndarray:
    dim = 1 << encoding.num_system
    kernel = encoding.encode_kernel()
    block = np.zeros((dim, dim), dtype=np.complex128)
    for j in range(dim):
        column = np.zeros(dim, dtype=np.complex128)
        column[j] = 1.0
        block[:, j] = np.array(cudaq.get_state(kernel,
                                               state_from(column)))[:dim]
    return block


def antisymmetric_matrix() -> np.ndarray:
    """4x4, three edges in two matchings ({0<->1}, {0<->3, 1<->2})."""
    a = np.zeros((4, 4))
    for i, j, value in [(1, 0, 0.5), (2, 1, -0.25), (3, 0, 1.0)]:
        a[i, j] = value
        a[j, i] = -value
    return a


# ----------------------------------------------------------------------
# Hand-written flat oracles with reverse-paired slots (+1 / -1)
# ----------------------------------------------------------------------
#
# A[x + 1, x] = 1 and A[x, x + 1] = -1 on 2 system qubits, h = 1,
# value_bits = 2 (angle 3 after the clamp). Slot 0 maps y -> y + 1 and
# owns the subdiagonal (rows 1..3, sign clear); slot 1 maps y -> y - 1 and
# owns the superdiagonal (rows 0..2, sign set). The wrap-around mappings
# (row 0 of slot 0, row 3 of slot 1) are fillers and load nothing.

_BAND_VALUE_BITS = 2


@cudaq.kernel
def _band_o_loc(slot: cudaq.qview, system: cudaq.qview, work: cudaq.qview):
    # slot 0: increment (b1 ^= b0, then b0 ^= 1)
    x(slot[0])
    x.ctrl(slot[0], system[0], system[1])
    x.ctrl(slot[0], system[0])
    x(slot[0])
    # slot 1: decrement (b0 ^= 1, then b1 ^= b0)
    x.ctrl(slot[0], system[0])
    x.ctrl(slot[0], system[0], system[1])


@cudaq.kernel
def _band_o_loc_adj(slot: cudaq.qview, system: cudaq.qview, work: cudaq.qview):
    x.ctrl(slot[0], system[0], system[1])
    x.ctrl(slot[0], system[0])
    x(slot[0])
    x.ctrl(slot[0], system[0])
    x.ctrl(slot[0], system[0], system[1])
    x(slot[0])


@cudaq.kernel
def _band_o_val(slot: cudaq.qview, system: cudaq.qview,
                value_and_sign: cudaq.qview, work: cudaq.qview):
    # slot 0, rows 1..3: angle 0b11, sign clear (load all rows, unload 0)
    x(slot[0])
    for k in range(2):
        x.ctrl(slot[0], value_and_sign[k])
    x(system[0])
    x(system[1])
    for k in range(2):
        x.ctrl(slot[0], system[0], system[1], value_and_sign[k])
    x(system[1])
    x(system[0])
    x(slot[0])
    # slot 1, rows 0..2: angle 0b11, sign set (load all rows, unload 3)
    for k in range(3):
        x.ctrl(slot[0], value_and_sign[k])
    for k in range(3):
        x.ctrl(slot[0], system[0], system[1], value_and_sign[k])


def band_matrix() -> np.ndarray:
    return np.eye(4, k=-1) - np.eye(4, k=1)


def band_encoding() -> SparseOracleEncoding:
    oracles = OracleKernels(o_loc=_band_o_loc,
                            o_loc_adj=_band_o_loc_adj,
                            o_val=_band_o_val,
                            o_val_adj=_band_o_val,
                            d=2,
                            h=1.0,
                            value_bits=_BAND_VALUE_BITS,
                            num_work=0,
                            slot_flip=[1, 0],
                            num_system=2,
                            phase="imaginary")
    return SparseOracleEncoding(oracles, num_system=2)


def test_reverse_paired_slots_encode_i_times_a():
    encoding = band_encoding()
    assert encoding.phase == "imaginary"
    assert encoding.alpha == pytest.approx(2.0)
    # slot(1) + flags(2) + dual(2) + angle/sign(3) + work(1, padded)
    assert encoding.num_ancilla == 9
    assert "phase='imaginary'" in repr(encoding)
    a = band_matrix()
    expected = 1j * quantized_dense(a, 1.0, _BAND_VALUE_BITS)
    block = encoding.alpha * encoded_matrix(encoding)
    np.testing.assert_allclose(block, expected, atol=1e-10)
    np.testing.assert_allclose(block,
                               1j * a,
                               atol=quantization_atol(1.0, _BAND_VALUE_BITS))


def test_imaginary_encoding_is_an_involution():
    encoding = band_encoding()
    apply_u = encoding.apply_kernel()
    n_anc = encoding.num_ancilla

    @cudaq.kernel
    def twice(state: cudaq.State):
        system = cudaq.qvector(state)
        ancilla = cudaq.qvector(n_anc)
        apply_u(ancilla, system)
        apply_u(ancilla, system)

    rng = np.random.default_rng(5)
    ket = rng.normal(size=4) + 1j * rng.normal(size=4)
    ket = (ket / np.linalg.norm(ket)).astype(np.complex128)
    out = np.array(cudaq.get_state(twice, state_from(ket)))
    expected = np.zeros_like(out)
    expected[:4] = ket
    np.testing.assert_allclose(out, expected, atol=1e-10)


def test_qsvt_time_evolution_of_imaginary_encoding():
    # exp(-i H t) = exp(A t) on a real input, through the QSVT cos/sin
    # runs and the imaginary recovery.
    encoding = band_encoding()
    transformer = QSVT(encoding)
    time = 0.6
    cos_phases, sin_phases = _qsppack_hamiltonian_simulation_phases(
        encoding.alpha * time, 12)
    u = real_ket(4, seed=3)
    cos_state = sim.transform(transformer, u,
                              PhaseSequence(cos_phases, convention="qsp"))
    sin_state = sim.transform(transformer, u,
                              PhaseSequence(sin_phases, convention="qsp"))
    evolved = recover_real_time_evolution(cos_state,
                                          sin_state,
                                          cos_phases,
                                          sin_phases,
                                          hamiltonian="imaginary")
    a_q = quantized_dense(band_matrix(), 1.0, _BAND_VALUE_BITS)
    exact = scipy.linalg.expm(a_q * time) @ u.real
    assert np.abs(evolved.imag).max() == 0.0
    assert np.linalg.norm(evolved.real - exact) < 1e-8


# ----------------------------------------------------------------------
# encode_sparse / qrom_oracles with antisymmetric=True
# ----------------------------------------------------------------------


def test_encode_sparse_antisymmetric_encodes_without_dilation():
    a = antisymmetric_matrix()
    value_bits = 3
    encoding = encode_sparse(a, value_bits=value_bits, antisymmetric=True)
    report = encoding.report
    assert encoding.phase == "imaginary"
    assert encoding.num_system == 2 and report["dim"] == 4
    assert report["antisymmetric"] is True and report["dilated"] is False
    assert report["slots"] == 2
    assert report["alpha"] == pytest.approx(encoding.alpha)
    assert encoding.alpha == pytest.approx(2.0)
    assert report["qubits"] == encoding.num_system + encoding.num_ancilla
    assert "antisymmetric (H = iA)" in repr(encoding)

    ket = real_ket(4, seed=17)
    out = np.array(cudaq.get_state(encoding.encode_kernel(), state_from(ket)))
    block = encoding.alpha * out[:4]
    expected = 1j * quantized_dense(a, 1.0, value_bits)
    np.testing.assert_allclose(block, expected @ ket, atol=1e-10)
    np.testing.assert_allclose(block, (1j * a) @ ket,
                               atol=2.0 * quantization_atol(1.0, value_bits))


def test_antisymmetric_saves_the_dilation_and_the_upper_bit():
    # The report prices both routes classically (no circuit simulated).
    a = antisymmetric_matrix()
    direct = encode_sparse(a, value_bits=4, antisymmetric=True)
    oracles = qrom_oracles(a, 4, antisymmetric=True)
    assert oracles.phase == "imaginary"
    dilated = encode_sparse(a, value_bits=4, dilate=True)
    assert direct.num_system == 2 and dilated.num_system == 3
    assert direct.num_scratch - direct.report["slots"] == (
        dilated.num_scratch - dilated.report["slots"] - 3)
    # At least: system + dual from the dilation, the upper bit, and the
    # out/ladder work qubits of the wider system register.
    assert dilated.report["qubits"] >= direct.report["qubits"] + 5


def test_antisymmetric_validation_raises():
    symmetric = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="not antisymmetric"):
        encode_sparse(symmetric, antisymmetric=True)
    with pytest.raises(ValueError, match="not antisymmetric"):
        qrom_oracles(symmetric, 4, antisymmetric=True)
    one_sided = ([1], [0], [0.5])
    with pytest.raises(ValueError, match=r"not antisymmetric at \(1, 0\)"):
        encode_sparse(one_sided, dim=2, antisymmetric=True)
    diagonal = np.array([[0.3, -1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match=r"not antisymmetric at \(0, 0\)"):
        encode_sparse(diagonal, antisymmetric=True)
    with pytest.raises(ValueError, match="exclusive"):
        encode_sparse(antisymmetric_matrix(), dilate=True, antisymmetric=True)


def test_phase_validation_raises():
    bundle = dict(o_loc=_band_o_loc,
                  o_loc_adj=_band_o_loc_adj,
                  o_val=_band_o_val,
                  o_val_adj=_band_o_val,
                  d=2,
                  h=1.0,
                  value_bits=_BAND_VALUE_BITS,
                  slot_flip=[1, 0])
    with pytest.raises(ValueError, match="oracles.phase"):
        SparseOracleEncoding(OracleKernels(phase="complex", **bundle),
                             num_system=2)
    with pytest.raises(ValueError, match="phase='real'"):
        SparseOracleEncoding.from_general_oracles(OracleKernels(
            phase="imaginary", **bundle),
                                                  num_system=2)


# ----------------------------------------------------------------------
# recover_real_time_evolution(hamiltonian="imaginary")
# ----------------------------------------------------------------------


def _qsppack_hamiltonian_simulation_phases(tau, degree):
    qsppack = pytest.importorskip("qsppack")
    special = pytest.importorskip("scipy.special")
    cos_coefficients = np.array([0.5 * special.jv(0, tau)] +
                                [((-1)**k) * special.jv(2 * k, tau)
                                 for k in range(1, degree // 2 + 1)],
                                dtype=np.float64)
    sin_coefficients = np.array([((-1)**k) * special.jv(2 * k + 1, tau)
                                 for k in range(degree // 2)],
                                dtype=np.float64)
    options = {
        "criteria": 1e-12,
        "method": "Newton",
        "typePhi": "full",
        "useReal": True,
    }
    cos_phases, _ = qsppack.solve(cos_coefficients, 0, {
        **options, "targetPre": True
    })
    sin_phases, _ = qsppack.solve(sin_coefficients, 1, {
        **options, "targetPre": False
    })
    return [float(p) for p in cos_phases], [float(p) for p in sin_phases]


def test_imaginary_recovery_matches_exact_evolution():
    # One Y per term: H is purely imaginary, H = iA with A real
    # antisymmetric, and exp(-i H t) u = exp(A t) u is real for a real u.
    terms = {"YZ": 0.6, "XY": 0.8}
    enc = PauliLCU(terms)
    transformer = QSVT(enc)
    time = 0.5
    cos_phases, sin_phases = _qsppack_hamiltonian_simulation_phases(
        enc.alpha * time, 12)
    u = real_ket(4, seed=21)
    cos_state = sim.transform(transformer, u,
                              PhaseSequence(cos_phases, convention="qsp"))
    sin_state = sim.transform(transformer, u,
                              PhaseSequence(sin_phases, convention="qsp"))

    matrix = dense_matrix([(c, w) for w, c in terms.items()], 2)
    assert np.abs(matrix.real).max() == 0.0
    exact = scipy.linalg.expm(-1j * time * matrix) @ u
    assert np.abs(exact.imag).max() < 1e-12

    evolved = recover_real_time_evolution(cos_state,
                                          sin_state,
                                          cos_phases,
                                          sin_phases,
                                          hamiltonian="imaginary")
    assert np.linalg.norm(evolved - exact) < 1e-8
    # The real-Hamiltonian recovery puts the sine part in the wrong
    # component for this H.
    wrong = recover_real_time_evolution(cos_state, sin_state, cos_phases,
                                        sin_phases)
    assert np.linalg.norm(wrong - exact) > 1e-2


def test_recovery_rejects_unknown_hamiltonian_kind():
    with pytest.raises(ValueError, match="hamiltonian"):
        recover_real_time_evolution([1.0], [0.0], [0.0], [0.0],
                                    hamiltonian="complex")
