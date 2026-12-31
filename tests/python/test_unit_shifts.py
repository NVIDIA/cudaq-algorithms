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
