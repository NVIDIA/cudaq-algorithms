# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chemistry-input bridges between classical tensors and qubit Hamiltonians.

Connects the double-factorization preprocessing to the quantum primitives:
chemist-notation spatial integrals (the form the DF module consumes and
reconstructs) are spin-expanded and passed through the ``fermion``
subpackage's Jordan-Wigner transform, yielding a ``cudaq.SpinOperator``
ready for ``PauliLCU``/``Walk``/``QSVT``.

``spin_orbital_tensors`` is pure NumPy and always importable and usable.
``qubit_hamiltonian`` additionally uses ``fermion.jordan_wigner`` (imported
lazily); importing this module never raises, and if ``fermion`` is
unavailable the ``ImportError`` surfaces when ``qubit_hamiltonian`` is
called, not at import.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "from_fcidump", "spin_orbital_tensors", "qubit_hamiltonian", "from_pyscf",
    "from_psi4"
]

_Input = ArrayLike | Mapping[str, ArrayLike]
_Integrals = np.ndarray | dict[str, np.ndarray]


def _spin_blocks(one, eri, validate):
    """Return the alpha and beta matrices and the four spin-pair views."""
    if not isinstance(one, Mapping) or not isinstance(eri, Mapping):
        raise ValueError("one_body and eri must both be spin block mappings")
    if set(one) != {"alpha", "beta"}:
        raise ValueError("one_body requires exactly alpha and beta blocks")
    if set(eri) != {"aa", "ab", "bb"}:
        raise ValueError("eri requires exactly aa, ab and bb blocks")

    def block(value, key):
        a = np.asarray(value)
        if not np.issubdtype(a.dtype, np.number) or not np.isrealobj(a):
            raise ValueError(f"block {key} must contain real numbers")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"block {key} must be finite")
        return np.asarray(a, dtype=np.float64)

    alpha = block(one["alpha"], "alpha")
    beta = block(one["beta"], "beta")
    if (alpha.ndim != 2 or not alpha.size or alpha.shape[0] != alpha.shape[1]
            or beta.shape != alpha.shape):
        raise ValueError("alpha and beta must be matching square matrices")
    if validate:
        for key, h in (("alpha", alpha), ("beta", beta)):
            if not np.allclose(h, h.T, atol=1e-8):
                raise ValueError(f"one_body block {key} must be symmetric")

    pairs = {}
    for key in ("aa", "ab", "bb"):
        a = block(eri[key], key)
        if a.shape != (alpha.shape[0], ) * 4:
            raise ValueError(f"eri block {key} must have shape (n, n, n, n) "
                             "matching one_body")
        if validate:
            if not (np.allclose(a, a.swapaxes(0, 1), atol=1e-8)
                    and np.allclose(a, a.swapaxes(2, 3), atol=1e-8)):
                raise ValueError(
                    f"eri block {key} must be symmetric within each pair")
            if key != "ab" and not np.allclose(
                    a, a.transpose(2, 3, 0, 1), atol=1e-8):
                raise ValueError(
                    f"eri block {key} must have pair-exchange symmetry")
        pairs[key] = a
    # Exchanging the pairs changes which spin labels the first pair.
    pairs["ba"] = pairs["ab"].transpose(2, 3, 0, 1)
    return (alpha, beta), pairs


def spin_orbital_tensors(
        one_body: _Input,
        eri: _Input,
        *,
        validate_symmetry: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Spin-expand chemist-notation spatial integrals.

    ``one_body`` is the ``(n, n)`` core Hamiltonian and ``eri`` the
    ``(n, n, n, n)`` chemist-notation ``(pq|rs)`` two-electron tensor over
    real spatial orbitals — the exact convention the double-factorization
    module documents. Returns ``(one_body_so, two_body_so)`` over ``2n``
    spin orbitals (interleaved spins: ``2p`` up, ``2p + 1`` down), where
    ``two_body_so[p, q, r, s]`` is the coefficient of
    ``a^dag_p a^dag_q a_r a_s`` as consumed by ``fermion.jordan_wigner``.

    Real unrestricted inputs use dictionaries with ``alpha`` and ``beta``
    matrices in ``one_body`` and ``aa``, ``ab`` and ``bb`` tensors in ``eri``.
    In ``ab[p,q,r,s]`` the first orbital pair has alpha spin and the
    second beta. Exchanging the pairs produces the beta-alpha block.
    Each pair is symmetric internally. Only same-spin blocks are
    invariant under pair exchange. All blocks share orbital dimension n.

    A restricted ``eri`` must obey the real-orbital chemist permutation symmetry
    (``(pq|rs) = (qp|rs) = (pq|sr) = (rs|pq)`` and their compositions) —
    this is what makes the resulting qubit Hamiltonian Hermitian, and it
    holds for reconstructed DF integrals and mean-field integrals. It is
    checked by default; pass ``validate_symmetry=False`` to skip the check
    (e.g. for genuinely complex integrals, whose symmetry differs).
    """
    if isinstance(one_body, Mapping) or isinstance(eri, Mapping):
        one, pairs = _spin_blocks(one_body, eri, validate_symmetry)
    else:
        one_body = np.asarray(one_body, dtype=np.complex128)
        eri = np.asarray(eri, dtype=np.complex128)
        if one_body.ndim != 2 or one_body.shape[0] != one_body.shape[1]:
            raise ValueError("one_body must be a square (n, n) matrix")
        n = one_body.shape[0]
        if eri.shape != (n, n, n, n):
            raise ValueError(
                "eri must be an (n, n, n, n) chemist-notation tensor matching "
                "one_body")
        if validate_symmetry:
            # The three generators of the real-orbital 8-fold symmetry; an
            # asymmetric eri would yield a non-Hermitian operator that the
            # primitives would silently consume as if Hermitian.
            for axes in ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)):
                if not np.allclose(eri, eri.transpose(axes), atol=1e-8):
                    raise ValueError(
                        "eri must obey the chemist-notation permutation symmetry "
                        "(pq|rs) = (qp|rs) = (pq|sr) = (rs|pq); pass "
                        "validate_symmetry=False to skip this check")
        one = (one_body, one_body)
        pairs = dict.fromkeys(("aa", "ab", "ba", "bb"), eri)

    # Chemist (pq|rs) -> coefficients of adag_p adag_q a_r a_s.
    m = 2 * one[0].shape[0]
    one_body_so = np.zeros((m, m), dtype=np.complex128)
    two_body_so = np.zeros((m, m, m, m), dtype=np.complex128)
    for i, spin in enumerate("ab"):
        one_body_so[i::2, i::2] = one[i]
        for j, other in enumerate("ab"):
            integral = pairs[spin + other].transpose(0, 2, 3, 1)
            np.multiply(integral, 0.5, out=two_body_so[i::2, j::2, j::2, i::2])
    return one_body_so, two_body_so


def qubit_hamiltonian(one_body: _Input,
                      eri: _Input,
                      *,
                      scalar_offset: float = 0.0,
                      tolerance: float = 1e-12,
                      validate_symmetry: bool = True):
    """Qubit Hamiltonian (``cudaq.SpinOperator``) from chemist integrals.

    Spin-expands restricted arrays or UHF blocks (see ``spin_orbital_tensors``, whose
    ``eri`` symmetry precondition and ``validate_symmetry`` flag apply here
    too) and applies the Jordan-Wigner transform. ``scalar_offset`` is
    added as an identity term (e.g. the nuclear repulsion energy);
    ``tolerance`` prunes negligible terms inside the transform.

    Combined with the double-factorization module this closes the
    classical-to-quantum loop::

        factorization = compressed_double_factorization(eri, num_leaves=T)
        h_truncated = qubit_hamiltonian(one_body,
                                        reconstruct_eri(factorization))
        encoding = PauliLCU(h_truncated)   # -> Walk / QSVT
    """
    from . import fermion  # imported lazily; ImportError here if unavailable

    one_body_so, two_body_so = spin_orbital_tensors(
        one_body, eri, validate_symmetry=validate_symmetry)
    return fermion.jordan_wigner(one_body_so,
                                 two_body_so,
                                 scalar_offset=float(scalar_offset),
                                 tolerance=float(tolerance))


def from_pyscf(mean_field) -> tuple[_Integrals, _Integrals, float]:
    """Chemist ``(pq|rs)`` MO integrals + nuclear repulsion from PySCF.

    ``mean_field`` is a converged real mean field (e.g. the result
    of ``pyscf.scf.RHF(mol).run()``). Returns
    ``(one_body, eri, nuclear_repulsion)`` in the molecular-orbital basis
    and chemist notation -- exactly the arguments
    :func:`qubit_hamiltonian` expects (pass ``nuclear_repulsion`` as its
    ``scalar_offset``).

    RHF and ROHF return the usual spatial arrays. For UHF the first
    two results are dictionaries with keys ``alpha``, ``beta`` and
    ``aa``, ``ab``, ``bb`` respectively. See ``spin_orbital_tensors``
    for ordering and symmetries.
    """
    from functools import reduce

    from pyscf import ao2mo

    mol = mean_field.mol
    try:
        coefficients = np.asarray(mean_field.mo_coeff)
    except ValueError as exc:
        raise ValueError(
            "alpha and beta coefficients must match in shape") from exc
    if coefficients.ndim == 3 and coefficients.shape[0] == 2:
        alpha, beta = coefficients
        core = np.asarray(mean_field.get_hcore())
        if not np.isrealobj(coefficients) or not np.isrealobj(core):
            raise ValueError("only real UHF references are supported")
        if not alpha.size or core.shape != (alpha.shape[0], ) * 2:
            raise ValueError("UHF coefficients and core dimensions must agree")
        n = alpha.shape[1]

        def transform(left, right):
            # Preserve the spin ordering of the two pairs even when their
            # spatial orbitals differ. PySCF returns a matrix of pairs.
            tensor = ao2mo.general(mol, (left, left, right, right),
                                   compact=False)
            return np.ascontiguousarray(tensor.reshape((n, ) * 4))

        one = {"alpha": alpha.T @ core @ alpha, "beta": beta.T @ core @ beta}
        eri = {
            "aa": transform(alpha, alpha),
            "ab": transform(alpha, beta),
            "bb": transform(beta, beta)
        }
        return one, eri, float(mean_field.energy_nuc())
    if coefficients.ndim != 2:
        raise ValueError(
            "mo_coeff must have shape (nao, nmo) or (2, nao, nmo)")
    num_orbitals = coefficients.shape[1]

    # get_hcore() is the AO-basis core Hamiltonian the mean field actually
    # used: kinetic + nuclear plus any ECP (ECPscalar), X2C, or QM/MM
    # contribution. Rebuilding it as int1e_kin + int1e_nuc silently drops
    # those (e.g. the ECP term for effective-core-potential molecules).
    core_ao = mean_field.get_hcore()
    one_body = reduce(np.dot, (coefficients.T, core_ao, coefficients))

    # ao2mo.full returns chemist-notation MO integrals in symmetry-packed
    # (at most 4-fold) storage; restore(1, ...) expands them to the dense
    # (n, n, n, n) tensor.
    eri = ao2mo.restore(1, ao2mo.full(mol, coefficients), num_orbitals)

    return (np.ascontiguousarray(one_body), np.ascontiguousarray(eri),
            float(mean_field.energy_nuc()))


def from_psi4(wavefunction) -> tuple[np.ndarray, np.ndarray, float]:
    """Chemist ``(pq|rs)`` MO integrals + nuclear repulsion from Psi4.

    ``wavefunction`` is a converged restricted wavefunction, e.g. the
    second return value of ``psi4.energy("scf", return_wfn=True)``. Returns
    ``(one_body, eri, nuclear_repulsion)`` in the molecular-orbital basis
    and chemist notation -- identical in meaning and convention to
    :func:`from_pyscf`, so either drives :func:`qubit_hamiltonian`
    unchanged.

    Restricted references only (uses ``Ca``); ``mo_eri`` already returns
    the chemist ``(pq|rs)`` ordering, matching the PySCF path.

    The wavefunction must be computed in C1 symmetry (``symmetry c1`` in
    the Psi4 geometry). The extraction reads ``Ca`` as a single dense
    block, so an irrep-blocked (higher-symmetry) wavefunction is rejected.
    """
    import psi4

    if wavefunction.nirrep() != 1:
        raise ValueError(
            "from_psi4 requires a C1 (single-irrep) wavefunction; got "
            f"{wavefunction.nirrep()} irreps. Recompute with 'symmetry c1' "
            "in the Psi4 geometry.")
    if not wavefunction.same_a_b_orbs():
        raise ValueError(
            "from_psi4 requires a restricted (RHF/RKS) wavefunction; the "
            "alpha and beta orbitals differ (unrestricted reference).")

    coefficients_matrix = wavefunction.Ca()
    coefficients = np.asarray(coefficients_matrix)

    # Core Hamiltonian (kinetic + potential) in the AO basis -> MO basis.
    core_ao = np.asarray(wavefunction.H())
    one_body = coefficients.T @ core_ao @ coefficients

    mints = psi4.core.MintsHelper(wavefunction.basisset())
    eri = np.asarray(
        mints.mo_eri(coefficients_matrix, coefficients_matrix,
                     coefficients_matrix, coefficients_matrix))

    nuclear_repulsion = wavefunction.molecule().nuclear_repulsion_energy()

    return (np.ascontiguousarray(one_body), np.ascontiguousarray(eri),
            float(nuclear_repulsion))


# The eight index tuples of the real-orbital chemist symmetry orbit of
# (pq|rs): swap p<->q, r<->s, and (pq)<->(rs). A set dedups the diagonal
# records (e.g. (pp|pp) collapses to one tuple).
def _eri_symmetry_orbit(p, q, r, s):
    return {(p, q, r, s), (q, p, r, s), (p, q, s, r), (q, p, s, r),
            (r, s, p, q), (s, r, p, q), (r, s, q, p), (s, r, q, p)}


def from_fcidump(contents: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Parse FCIDUMP *contents* into chemist-notation spatial integrals.

    Takes the integral data as a string -- the text of the file, already
    read -- not a path; the caller does the file I/O::

        one_body, eri, core = from_fcidump(Path("mol.fcidump").read_text())

    Keeping the parse pure (no file access) lets callers and tests inject
    the integrals directly. Returns ``(one_body, eri, core_energy)``: the
    ``(n, n)`` core Hamiltonian, the dense ``(n, n, n, n)`` chemist-notation
    ``(pq|rs)`` two-electron tensor (all eight symmetry partners of each
    stored record populated), and the scalar core/constant energy -- the
    ``(one_body, eri, core_energy)`` triple, in the exact convention
    ``qubit_hamiltonian`` and the block encodings consume::

        one_body, eri, core = from_fcidump(text)
        hamiltonian = qubit_hamiltonian(one_body, eri, scalar_offset=core)

    FCIDUMP indices are Fortran 1-based; a ``value i j k l`` record with all
    of ``i,j,k,l`` nonzero is a two-electron integral, with ``k == l == 0``
    a one-electron integral ``h_ij`` (its transpose is filled too), and with
    all indices zero the core energy.

    Only real (RHF/ROHF-style) FCIDUMP files are supported; unrestricted
    variants (Molpro's ``IUHF=1`` or Psi4's ``UHF=.TRUE.``) store a
    spin-resolved integral set with a different index symmetry and are
    rejected up front by a header guard.
    """
    header_lines: list[str] = []
    body_lines: list[str] = []
    state = "pre"
    for raw in contents.splitlines():
        line = raw.strip()
        if state == "body":
            if line and not line.startswith(("#", "!")):
                body_lines.append(line)
            continue
        if not line:
            continue
        if state == "pre":
            lowered = line.lower()
            if not (lowered.startswith("&fci") or lowered.startswith("$fci")):
                raise ValueError(
                    "FCIDUMP contents must begin with an &FCI header namelist")
            state = "header"
            line = line[4:].strip()
            if not line:
                continue
        # state == "header"
        ended = bool(re.search(r"&end|\$end", line, re.IGNORECASE))
        line = re.sub(r"&end|\$end", " ", line, flags=re.IGNORECASE)
        if "/" in line:
            line = line.split("/", 1)[0]
            ended = True
        header_lines.append(line)
        if ended:
            state = "body"
    if state == "pre":
        raise ValueError(
            "FCIDUMP contents must begin with an &FCI header namelist")
    if state == "header":
        raise ValueError(
            "FCIDUMP header namelist was never terminated (&END, $END, or /)")
    if not body_lines:
        raise ValueError("FCIDUMP contains no integral records")

    header = " ".join(header_lines)
    # Unrestricted files store spin-resolved (alpha/beta/mixed) blocks whose
    # spatial-slot records would silently overwrite one another here; reject
    # them by header rather than return a wrong tensor. Molpro spells it
    # IUHF=1; Psi4 spells it UHF=.TRUE.. The \b keeps UHF from matching the
    # I(UHF) substring.
    if (re.search(r"IUHF\s*=\s*[1-9]", header, re.IGNORECASE) or re.search(
            r"\bUHF\s*=\s*\.?\s*(?:T|TRUE|1)", header, re.IGNORECASE)):
        raise ValueError(
            "unrestricted FCIDUMP files (IUHF=1 / UHF=.TRUE.) are not "
            "supported; only real RHF/ROHF integrals are read")
    match = re.search(r"NORB\s*=\s*(\d+)", header, re.IGNORECASE)
    if match is None:
        raise ValueError("FCIDUMP header must specify NORB")
    n = int(match.group(1))
    if n <= 0:
        raise ValueError("FCIDUMP NORB must be a positive integer")

    one_body = np.zeros((n, n))
    eri = np.zeros((n, n, n, n))
    core_energy = 0.0
    for line in body_lines:
        tokens = line.split()
        if len(tokens) != 5:
            raise ValueError(
                "FCIDUMP integral line must have 5 fields (value i j k l), "
                f"got: {line!r}")
        try:
            # Some writers emit a Fortran 'D' exponent (1.0D-3).
            value = float(tokens[0].replace("D", "E").replace("d", "e"))
            i, j, k, l = (int(token) for token in tokens[1:])
        except ValueError as error:
            raise ValueError(
                f"malformed FCIDUMP integral line: {line!r}") from error
        if max(i, j, k, l) > n or min(i, j, k, l) < 0:
            raise ValueError(
                f"FCIDUMP orbital index out of range [0, {n}]: {line!r}")
        if i and j and k and l:
            for a, b, c, d in _eri_symmetry_orbit(i - 1, j - 1, k - 1, l - 1):
                eri[a, b, c, d] = value
        elif i and j and not k and not l:
            one_body[i - 1, j - 1] = value
            one_body[j - 1, i - 1] = value
        elif i and not (j or k or l):
            # Orbital-energy record (value i 0 0 0): a standard optional
            # entry in the Knowles-Handy format (Psi4 emits these under
            # oe_ints=['EIGENVALUES']). It carries no integral data we
            # consume, so skip it.
            continue
        elif not (i or j or k or l):
            core_energy = value
        else:
            raise ValueError(f"unexpected FCIDUMP index pattern: {line!r}")
    return (np.ascontiguousarray(one_body), np.ascontiguousarray(eri),
            float(core_energy))
