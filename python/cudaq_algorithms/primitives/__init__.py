# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fault-tolerant circuit primitives: unary iteration, QROM, arithmetic.

``unary_iteration_kernels`` mints unary iteration (Babbush et al.,
`arXiv:1805.03662`, Fig. 7) in its strictly unitary form — no
measurement-based uncomputation, i.e. the fused select(V) walk of
Childs et al. (`arXiv:1711.10980`, Appendix G.4) — applying a
per-address body exactly when the address register equals ``k``.
``QROM`` builds coherent
classical-table lookups on top of it, either as the plain
unary-iteration SELECT or as the SELECT-SWAP / QROAM construction of
Low, Kliuchnikov and Schaeffer (`arXiv:1812.00954`), either one
optionally under an external control (``controlled=True``).

Everything here is strictly unitary: the papers' headline Toffoli counts
assume measurement-based ancilla uncomputation, which this library does
not use (primitives must stay statevector-testable and
inverse-composable); the module docstrings state the coherent costs the
minted kernels actually have, and the resource tests pin them against
the compiler.

For a one-step cyclic shift, ``increment`` and ``decrement`` act in place
without a work register.

The reversible integer arithmetic device kernels (:mod:`._arithmetic`)
are the in-place little-endian adders and comparators the lookup-based
constructions compose with: the CDKM/Cuccaro ripple-carry family
(``add_register`` / ``subtract_register``, ``add_constant`` /
``subtract_constant``, ``cmp_ge_constant``, and the register-register
comparators ``cmp_ge_register`` / ``cmp_gt_register``) and the ancilla-free Draper
QFT family (``qft`` / ``iqft``, the Fourier-basis adder ``phase_add_constant``,
``add_constant_qft`` / ``subtract_constant_qft``, and the
``cmp_ge_constant_qft_shift`` / ``cmp_ge_constant_qft_shift_adj`` pair). Every
inverse is hand-written and the gate prices are compiler-pinned by the resource
tests. Autodoc does not render ``@cudaq.kernel`` objects; the indexed
:doc:`arithmetic API reference </api/arithmetic>` provides explicit signatures
and register contracts. Each kernel's own docstring also carries its contract.

``AliasSamplingPrepare`` composes both: the coherent alias-sampling
PREPARE-with-garbage of Babbush et al. (`arXiv:1805.03662`, Sec. III.D)
— integer Vose preprocessing, a QROM lookup of the (alias, keep) table
priced by ``variant="auto"``, and the CDKM comparator — realizing a
weighted index-register marginal exactly, up to a derived ``mu``-bit
discretization bound.

Composition: minted kernels are building blocks — call them from your
own kernels, and wrap the whole composition in ``cudaq.control`` to
obtain the controlled operation. This is the intended consumption model
for SELECT-style constructions (the select_swap QROM is itself a parent
kernel composing a walk, a routing network and a copy), and it is pinned
by ``tests/python/test_primitives_composition.py``. Where a controlled
walk is what you need, the factory's ``controlled=True`` variants are
the cheaper route by a wide margin: ``cudaq.control`` over a composition
adds a control to every gate, so each of the walk's Toffolis becomes a
3-controlled X and each root or ladder CNOT becomes a Toffoli, while the
factory folds the control into the root gadgets. Measured with
``cudaq.estimate_resources`` on CUDA-Q 0.16.0 (one-gate bodies): a 4-bit,
16-item walk costs 44 Toffolis plus 19 3-controlled X under
``cudaq.control`` against 23 Toffolis from the factory; a 5-bit, 32-item
walk 87 Toffolis plus 43 3-controlled X against 47.

Import the subpackage directly (``from cudaq_algorithms.primitives
import QROM``); nothing here is re-exported from the package root.
"""

from ._alias_sampling import AliasSamplingPrepare
from ._arithmetic import (add_constant, add_constant_qft, add_register,
                          cmp_ge_constant, cmp_ge_constant_qft_shift,
                          cmp_ge_constant_qft_shift_adj, cmp_ge_register,
                          cmp_gt_register, decrement, increment, iqft,
                          phase_add_constant, qft, subtract_constant,
                          subtract_constant_qft, subtract_register)
from ._qrom import QROM
from ._unary_iteration import UnaryIterationKernels, unary_iteration_kernels

__all__ = [
    "AliasSamplingPrepare",
    "QROM",
    "UnaryIterationKernels",
    "add_constant",
    "add_constant_qft",
    "add_register",
    "cmp_ge_constant",
    "cmp_ge_constant_qft_shift",
    "cmp_ge_constant_qft_shift_adj",
    "cmp_ge_register",
    "cmp_gt_register",
    "decrement",
    "increment",
    "iqft",
    "phase_add_constant",
    "qft",
    "subtract_constant",
    "subtract_constant_qft",
    "subtract_register",
    "unary_iteration_kernels",
]
