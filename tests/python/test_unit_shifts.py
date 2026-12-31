# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coherent unit shifts, with qubit 0 least significant."""

import cudaq
import numpy as np
import pytest

from cudaq_algorithms.primitives import (add_constant, add_constant_qft,
                                         decrement, increment,
                                         subtract_constant,
                                         subtract_constant_qft)


@cudaq.kernel
def _shift(state: cudaq.State, operation: int):
    q = cudaq.qvector(state)
    if operation != 1:
        increment(q)
    if operation != 0:
        decrement(q)


@cudaq.kernel
def _controlled(state: cudaq.State, low: int, inverse: int):
    q = cudaq.qvector(state)
    n = q.size() - 1
    if low < n:
        if inverse == 0:
            cudaq.control(increment, q[n], q[low:n])
        else:
            cudaq.control(decrement, q[n], q[low:n])


@cudaq.kernel
def _slice(state: cudaq.State, low: int, inverse: int):
    q = cudaq.qvector(state)
    if low < q.size():
        if inverse == 0:
            increment(q[low:])
        else:
            decrement(q[low:])


@cudaq.kernel
def _empty(state: cudaq.State, inverse: int, controlled: int):
    spectator = cudaq.qvector(state)
    empty = cudaq.qvector(0)
    if controlled == 0:
        if inverse == 0:
            increment(empty)
        else:
            decrement(empty)
    else:
        if inverse == 0:
            cudaq.control(increment, spectator[0], empty)
        else:
            cudaq.control(decrement, spectator[0], empty)


@cudaq.kernel
def _constant(state: cudaq.State, bits: list[int], inverse: int):
    q = cudaq.qvector(state)
    work = cudaq.qvector(q.size())
    carry = cudaq.qvector(1)
    if inverse == 0:
        add_constant(q, bits, work, carry)
    else:
        subtract_constant(q, bits, work, carry)


@cudaq.kernel
def _fourier(state: cudaq.State, inverse: int):
    q = cudaq.qvector(state)
    if inverse == 0:
        add_constant_qft(q, 1)
    else:
        subtract_constant_qft(q, 1)


def _run(kernel, ket, *args):
    return np.array(cudaq.get_state(kernel, cudaq.State.from_data(ket), *args))


def _ket(n):
    rng = np.random.default_rng(108 + n)
    a = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    return a / np.linalg.norm(a)


@pytest.mark.parametrize("n", range(1, 6))
def test_basis_and_round_trip(n):
    # Includes all ones and all zeros, where the two directions wrap.
    for ket in np.eye(1 << n, dtype=complex):
        for operation, step in enumerate((1, -1, 0)):
            np.testing.assert_allclose(_run(_shift, ket, operation),
                                       np.roll(ket, step),
                                       atol=1e-12,
                                       rtol=0)


@pytest.mark.parametrize("inverse", [0, 1])
def test_empty_view(inverse):
    ket = _ket(1)
    for controlled in (0, 1):
        np.testing.assert_allclose(_run(_empty, ket, inverse, controlled),
                                   ket,
                                   atol=1e-12,
                                   rtol=0)


@pytest.mark.parametrize("n", range(1, 6))
@pytest.mark.parametrize("inverse", [0, 1])
def test_slices_and_coherent_control(n, inverse):
    # The high control bit is in superposition. Compare complex amplitudes
    # on both branches, including phases between the two halves.
    ket = _ket(n)
    joint = _ket(n + 1)
    # Guard a slice at the end before asking CUDA-Q to construct it.
    for low in range(n + 1):
        step = (-1 if inverse else 1) << low
        expected = joint.copy()
        expected[1 << n:] = np.roll(joint[1 << n:], step)
        np.testing.assert_allclose(_run(_controlled, joint, low, inverse),
                                   expected,
                                   atol=1e-12,
                                   rtol=0)
        np.testing.assert_allclose(_run(_slice, ket, low, inverse),
                                   np.roll(ket, step),
                                   atol=1e-12,
                                   rtol=0)
    np.testing.assert_allclose(_run(_shift, ket, 2), ket, atol=1e-12, rtol=0)


@pytest.mark.parametrize("n", range(1, 5))
@pytest.mark.parametrize("inverse", [0, 1])
def test_agrees_with_constant_adders(n, inverse):
    ket = _ket(n)
    actual = _run(_shift, ket, inverse)
    np.testing.assert_allclose(_run(_fourier, ket, inverse),
                               actual,
                               atol=1e-10,
                               rtol=0)
    ripple = _run(_constant, ket, [1] + [0] * (n - 1), inverse)
    np.testing.assert_allclose(ripple[:1 << n], actual, atol=1e-12, rtol=0)
    np.testing.assert_allclose(ripple[1 << n:], 0, atol=1e-12, rtol=0)


@cudaq.kernel
def _resources(n: int, inverse: int):
    q = cudaq.qvector(n)
    if inverse == 0:
        increment(q)
    else:
        decrement(q)


@pytest.mark.skipif(not hasattr(cudaq, "estimate_resources"),
                    reason="resource counter unavailable")
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("inverse", [0, 1])
def test_logical_resources(n, inverse):
    result = cudaq.estimate_resources(_resources, n, inverse)
    assert result.num_qubits == n
    assert result.count("x") == n
    assert all(result.count_controls("x", k) == 1 for k in range(n))


@cudaq.kernel
def _window(state: cudaq.State, lo: int, hi: int, inverse: int,
            controlled: int):
    q = cudaq.qvector(state)
    view = q[lo:hi]
    if controlled:
        if inverse:
            cudaq.control(decrement, q[hi], view)
        else:
            cudaq.control(increment, q[hi], view)
    else:
        if inverse:
            decrement(view)
        else:
            increment(view)


@pytest.fixture
def compile_api():
    # CUDA-Q 0.16 ships a different experimental compile target API.
    from conftest import cudaq_version
    version = cudaq_version()
    if version is not None and version < (0, 17, 0):
        pytest.skip("These compile target options require CUDA-Q 0.17")
    from cudaq import _experimental
    return _experimental


def test_dynamic_empty_slice(compile_api):
    # On 0.17 a slice can reach the callee before its size has folded to
    # zero. Repeat the Python cleanup once the shift has been inlined.
    target = compile_api.CompileTarget(
        custom_pipeline="func.func(py-frontend-cleanup,canonicalize)")
    cudaq.set_target("qpp-cpu", compile_target=target)
    ket = _ket(4)
    for lo, hi in [(0, 0), (2, 2), (3, 3), (4, 4), (1, 3)]:
        for inverse in (0, 1):
            # A control at q[hi] selects the odd blocks of size 2**hi.
            for controlled in range(2 if hi < 4 else 1):
                blocks = ket.reshape(-1, 1 << hi)
                expected = blocks.copy()
                step = (-1 if inverse else 1) << lo
                active = slice(1, None, 2) if controlled else slice(None)
                expected[active] = np.roll(blocks[active], step, axis=1)
                actual = _run(_window, ket, lo, hi, inverse, controlled)
                np.testing.assert_allclose(actual,
                                           expected.ravel(),
                                           atol=1e-12,
                                           rtol=0)


def test_unit_shift_qir_base(compile_api):
    # The simulator accepts arbitrary control counts. Base-profile QIR
    # needs those controls decomposed before translation.
    profile = compile_api.QuakeReferenceSemanticsProfile(
        basis_gates=["h", "s", "t", "x", "x(1)"])
    target = compile_api.CompileTarget(ir_output_profile=profile,
                                       codegen="qir-base")
    cudaq.set_target("qpp-cpu", compile_target=target)
    for inverse, shift in enumerate((increment, decrement)):
        specialized = cudaq.translate(_resources,
                                      4,
                                      inverse,
                                      format="qir-base")
        shift.compile()
        circuit = cudaq.make_kernel()
        circuit.apply_call(shift, circuit.qalloc(4))
        fixed = cudaq.translate(circuit, format="qir-base")
        assert any(
            line.startswith("define void ") and "()" in line
            for line in fixed.splitlines())
        for qir in (specialized, fixed):
            assert '"qir_profiles"="base_profile"' in qir
            assert "__quantum__qis__cnot__body" in qir
            assert "generalizedInvoke" not in qir
