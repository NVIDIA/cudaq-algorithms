# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefab sparse-access oracles for banded matrices.

``banded_oracles`` compiles a band description — diagonal offsets and one
value per band — into an ``OracleKernels`` bundle for
``SparseOracleEncoding``: the location oracle is a slot-multiplexed
constant adder (Draper QFT form: no work qubits), and the value oracle
selects each band's precomputed fixed-point angle behind a slot match and
a boundary comparator. Bands are clipped by default. Periodic bands keep
their values across the boundary and use the comparator for row ordering.

The kernels are *flat* — the QFT and comparator circuits of
``cudaq_algorithms.primitives._arithmetic`` are inlined rather than
called — so that ``from_general_oracles`` can place them under
``cudaq.control`` as plain gate sequences. The inlined circuits are the
same ones pinned exhaustively by
``tests/python/test_primitives_arithmetic.py``.

For ``hermitian=True`` (direct encoding) the offsets must be closed under
negation (modulo the dimension for periodic bands). Paired bands must
have symmetric values. The sign convention requires a non-negative
diagonal (see ``_sparse_oracle``). The ``+o/-o`` pairs differ in slot bit 0
so the reverse-slot involution is synthesizable. With ``hermitian=False``
the bands may describe any real matrix ``A``; the returned bundle has
``slot_flip=None`` and is meant for
``SparseOracleEncoding.from_general_oracles`` (Hermitian dilation).

These oracles implement the banded construction of Camps, Lin, Van
Beeumen and Yang, "Explicit quantum circuits for block encodings of
certain sparse matrices" (arXiv:2203.10236, Sec. 4.2): the location
oracle is their shift/adder ``O_c`` and the value oracle their Ry-rotation
``O_A``, feeding the Hermitian ``T-dagger S T`` assembler of
``SparseOracleEncoding`` (that paper's Thm. 8.1). Use ``boundary="periodic"``
to encode a circulant.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import cudaq

from ._sparse_oracle import OracleKernels, _retain

__all__ = ["banded_oracles", "quantized_angle"]


def quantized_angle(value: float, h: float, value_bits: int) -> int:
    """Fixed-point angle for ``|value|``: ``round(theta / (pi/2) * 2^vb)``.

    ``theta = arcsin(sqrt(|value| / h))``; the result is clamped to
    ``2^value_bits - 1`` (the ``|value| = h`` edge loses one ulp). Shared
    by the oracle factory and the dense-reference tests, so the tests pin
    the exact encoded (quantized) operator at simulator precision.
    """
    theta = math.asin(math.sqrt(min(1.0, abs(value) / h)))
    return min((1 << value_bits) - 1,
               int(round(theta / (0.5 * math.pi) * (1 << value_bits))))


def _residues(constant: int, bits: int) -> list[int]:
    """``constant mod 2^(t+1)`` for ``t`` in ``range(bits)``: the per-bit
    constants of a Fourier-basis adder, exact integers (negative constants
    reduce to their non-negative residues, i.e. subtraction mod 2^bits)."""
    return [constant % (1 << (t + 1)) for t in range(bits)]


def banded_oracles(offsets: Sequence[int],
                   band_values: Sequence[float],
                   num_system: int,
                   value_bits: int,
                   *,
                   h: float | None = None,
                   hermitian: bool = True,
                   boundary: str = "open") -> OracleKernels:
    """Build sparse-access oracles for clipped or periodic bands.

    Parameters
    ----------
    offsets
        Distinct integer band offsets ``o`` (``|o| < 2^num_system``); band
        ``o`` holds the elements ``H[j + o, j]`` subject to ``boundary``.
        Offsets of any allowed magnitude are applied exactly:
        the adder and comparator rotations take each constant reduced per
        bit as an integer.
    band_values
        One real value per offset.
    num_system
        System register width ``n`` (the matrix is ``2^n x 2^n``).
    value_bits
        Fixed-point bits for the angle register.
    h
        Value normalization (defaults to ``max |band_values|``); must
        satisfy ``h >= max |band_values|``.
    hermitian
        Validate and lay out for direct encoding (see the module
        docstring): offsets closed under negation, band values symmetric
        to ``1e-12 * max |band_values|``, non-negative diagonal; ``False``
        produces a dilation-only bundle (``slot_flip=None``).
    boundary
        ``"open"`` (default) discards out-of-range entries. With
        ``"periodic"``, row indices and reverse offsets wrap modulo
        ``N = 2**num_system``. Offsets must then be distinct modulo N.
        Combine coincident coefficients before calling, e.g. use one
        offset 1 of weight -2 for the two neighbours of a two-site ring.
        A single half-period shift is its own reverse. Wrapping is
        one-dimensional, including for a flattened input.
    """
    if boundary not in ("open", "periodic"):
        raise ValueError("boundary must be 'open' or 'periodic'")
    periodic = boundary == "periodic"
    for o in offsets:
        if isinstance(o, bool) or int(o) != o:
            raise ValueError(f"band offsets must be integers, got {o!r}")
    offsets = [int(o) for o in offsets]
    values = [float(v) for v in band_values]
    if len(offsets) == 0:
        raise ValueError("offsets must be non-empty")
    if len(offsets) != len(values):
        raise ValueError("offsets and band_values must have the same length")
    if len(set(offsets)) != len(offsets):
        raise ValueError("offsets must be distinct")
    if int(num_system) != num_system or num_system < 1:
        raise ValueError("num_system must be a positive integer")
    if int(value_bits) != value_bits or value_bits < 1:
        raise ValueError("value_bits must be a positive integer")
    dimension = 1 << int(num_system)
    if any(abs(o) >= dimension for o in offsets):
        raise ValueError(
            f"band offsets must satisfy |offset| < 2^num_system = {dimension}")
    half = dimension // 2
    if periodic:
        # Use one representative per shift in (-N/2, N/2]. The half turn
        # has a single slot even if the caller specified it as -N/2.
        offsets = [(o + half - 1) % dimension - half + 1 for o in offsets]
        if len(set(offsets)) != len(offsets):
            raise ValueError("periodic offsets must be distinct modulo "
                             "2^num_system. Combine coincident bands first.")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("band values must be finite")
    max_value = max(abs(v) for v in values)
    if max_value == 0.0:
        raise ValueError("band values are all zero: nothing to encode")
    if h is None:
        h = max_value
    h = float(h)
    if not (h > 0.0) or not math.isfinite(h):
        raise ValueError("h must be positive and finite (h > 0)")
    if h < max_value:
        raise ValueError(f"h={h} is smaller than max |band value| "
                         f"{max_value}: the encoding requires h >= max|H_ij|")

    by_offset = dict(zip(offsets, values))
    if hermitian:
        for o, v in by_offset.items():
            if periodic and o == half:
                continue
            if -o not in by_offset:
                raise ValueError(
                    f"hermitian banded oracles need offsets closed under "
                    f"negation: offset {o} has no partner {-o} (pass "
                    f"hermitian=False for a dilation-only bundle)")
            # Scale-relative, like the matrix-data symmetry check: a fixed
            # absolute floor would call lopsided tiny bands symmetric.
            if abs(v - by_offset[-o]) > 1e-12 * max_value:
                raise ValueError(
                    f"hermitian banded oracles need symmetric values: "
                    f"band {o} has {v} but band {-o} has {by_offset[-o]}")
        if by_offset.get(0, 0.0) < 0.0:
            raise ValueError(
                "negative diagonal band values are not representable by the "
                "symmetric sparse-oracle construction (the diagonal phase "
                "contribution is always +1); shift the diagonal or encode "
                "the Hermitian dilation via from_general_oracles")
        # Put reverse pairs on bit-0-adjacent slots, then the fixed
        # points of negation (diagonal and periodic half turn).
        ordered = []
        for o in sorted(o for o in by_offset if o > 0):
            if not (periodic and o == half):
                ordered.extend([o, -o])
        paired = len(ordered)
        if 0 in by_offset:
            ordered.append(0)
        if periodic and half in by_offset:
            ordered.append(half)
    else:
        ordered = list(offsets)

    d = len(ordered)
    m = max(1, (d - 1).bit_length())
    d_padded = 1 << m
    if hermitian:
        slot_flip = []
        for s in range(d_padded):
            if s < paired:
                slot_flip.append(s ^ 1)
            else:
                slot_flip.append(s)
    else:
        slot_flip = None

    # Per padded slot classical tables (pads: offset 0, value 0, skipped).
    slot_offsets = [ordered[s] if s < d else 0 for s in range(d_padded)]
    slot_values = [
        by_offset[ordered[s]] if s < d else 0.0 for s in range(d_padded)
    ]
    angle_bits: list[int] = []
    signs: list[int] = []
    uppers: list[int] = []
    cmp_constants: list[int] = []
    cmp_inverts: list[int] = []
    skips: list[int] = []
    for s in range(d_padded):
        o = slot_offsets[s]
        v = slot_values[s]
        a = quantized_angle(v, h, value_bits) if v != 0.0 else 0
        angle_bits.extend((a >> k) & 1 for k in range(value_bits))
        signs.append(1 if v < 0.0 else 0)
        if periodic:
            # O_val sees row i. Its column is (i - o) mod N. Hence
            # i < column iff i < (o mod N). Keep the comparator's
            # underflow bit for this test. Dilation supplies its own upper.
            uppers.append(int(hermitian and o != 0))
            cmp_constants.append(o % dimension if hermitian else 0)
            cmp_inverts.append(1)
        elif o > 0:
            uppers.append(0)
            cmp_constants.append(o)
            cmp_inverts.append(0)
        elif o < 0:
            uppers.append(int(hermitian))
            cmp_constants.append(dimension - abs(o))
            cmp_inverts.append(1)
        else:
            uppers.append(0)
            cmp_constants.append(0)  # constant-true comparator
            cmp_inverts.append(0)
        skips.append(1 if (a == 0 and v >= 0.0) else 0)

    n = int(num_system)
    vb = int(value_bits)
    big_d = d_padded
    # Fourier-basis rotations take the constant reduced per bit as an
    # integer: bit t of a Draper adder sees only K mod 2^(t+1), and
    # reducing first keeps the rotation argument in [0, 2 pi) instead of
    # pushing a large K through a double (exact for any offset, including
    # |K| >= 2^53, where 2 pi K / 2^(t+1) as a float loses the low bits).
    loc_residues = [r for offset in slot_offsets for r in _residues(offset, n)]
    cmp_residues = [
        r for constant in cmp_constants for r in _residues(constant, n + 1)
    ]

    @cudaq.kernel
    def banded_o_loc(slot: cudaq.qview, system: cudaq.qview,
                     work: cudaq.qview):
        """Slot-multiplexed Draper constant adder: |s>|j> -> |s>|j + o_s>."""
        # QFT (inlined; see the module docstring).
        for j in range(n):
            t = n - 1 - j
            h(system[t])
            for c in range(t):
                r1.ctrl(3.141592653589793 / (1 << (t - c)), system[c],
                        system[t])
        for s in range(big_d):
            offset = slot_offsets[s]
            if offset != 0:
                for b in range(m):
                    if ((s >> b) & 1) == 0:
                        x(slot[b])
                for t in range(n):
                    r1.ctrl(
                        6.283185307179586 * loc_residues[s * n + t] /
                        (1 << (t + 1)), slot, system[t])
                for b in range(m):
                    if ((s >> b) & 1) == 0:
                        x(slot[b])
        # Inverse QFT (inlined).
        for t in range(n):
            for k in range(t):
                c = t - 1 - k
                r1.ctrl(-3.141592653589793 / (1 << (t - c)), system[c],
                        system[t])
            h(system[t])

    @cudaq.kernel
    def banded_o_loc_adj(slot: cudaq.qview, system: cudaq.qview,
                         work: cudaq.qview):
        """Hand-written inverse of ``banded_o_loc`` (negated phases)."""
        for j in range(n):
            t = n - 1 - j
            h(system[t])
            for c in range(t):
                r1.ctrl(3.141592653589793 / (1 << (t - c)), system[c],
                        system[t])
        for s in range(big_d):
            offset = slot_offsets[s]
            if offset != 0:
                for b in range(m):
                    if ((s >> b) & 1) == 0:
                        x(slot[b])
                for t in range(n):
                    r1.ctrl(
                        -6.283185307179586 * loc_residues[s * n + t] /
                        (1 << (t + 1)), slot, system[t])
                for b in range(m):
                    if ((s >> b) & 1) == 0:
                        x(slot[b])
        for t in range(n):
            for k in range(t):
                c = t - 1 - k
                r1.ctrl(-3.141592653589793 / (1 << (t - c)), system[c],
                        system[t])
            h(system[t])

    @cudaq.kernel
    def banded_o_val(slot: cudaq.qview, system: cudaq.qview,
                     value_and_sign: cudaq.qview, work: cudaq.qview):
        """Comparator-gated angle/sign/upper loads per band.

        Per slot: a slot match into ``work[0]``, the boundary comparator
        (inlined Draper form of ``cmp_ge_constant_qft``) into ``work[1]``,
        XOR loads, then explicit uncomputation. In open mode the
        comparator gates every load. In periodic mode it gates only
        the upper bit. Each per-slot block is its own inverse and blocks
        for distinct slots commute, so this kernel is an involution and
        doubles as ``o_val_adj``.
        """
        for s in range(big_d):
            if skips[s] == 0:
                for b in range(m):
                    if ((s >> b) & 1) == 0:
                        x(slot[b])
                x.ctrl(slot, work[0])
                for b in range(m):
                    if ((s >> b) & 1) == 0:
                        x(slot[b])
                # Comparator compute (inlined cmp_ge_constant_qft on
                # [system, work[1]]).
                constant = cmp_constants[s]
                if constant > 0:
                    h(work[1])
                    for c in range(n):
                        r1.ctrl(3.141592653589793 / (1 << (n - c)), system[c],
                                work[1])
                    for j in range(n):
                        t = n - 1 - j
                        h(system[t])
                        for c in range(t):
                            r1.ctrl(3.141592653589793 / (1 << (t - c)),
                                    system[c], system[t])
                    for t in range(n):
                        r1(
                            -6.283185307179586 *
                            cmp_residues[s * (n + 1) + t] / (1 << (t + 1)),
                            system[t])
                    r1(
                        -6.283185307179586 * cmp_residues[s * (n + 1) + n] /
                        (1 << (n + 1)), work[1])
                    for t in range(n):
                        for k in range(t):
                            c = t - 1 - k
                            r1.ctrl(-3.141592653589793 / (1 << (t - c)),
                                    system[c], system[t])
                        h(system[t])
                    for k in range(n):
                        c = n - 1 - k
                        r1.ctrl(-3.141592653589793 / (1 << (n - c)), system[c],
                                work[1])
                    h(work[1])
                if cmp_inverts[s] == 0:
                    x(work[1])
                if periodic:
                    for k in range(vb):
                        if angle_bits[s * vb + k] == 1:
                            x.ctrl(work[0], value_and_sign[k])
                    if signs[s] == 1:
                        x.ctrl(work[0], value_and_sign[vb])
                else:
                    for k in range(vb):
                        if angle_bits[s * vb + k] == 1:
                            x.ctrl(work[0], work[1], value_and_sign[k])
                    if signs[s] == 1:
                        x.ctrl(work[0], work[1], value_and_sign[vb])
                if uppers[s] == 1:
                    x.ctrl(work[0], work[1], value_and_sign[vb + 1])
                # Comparator uncompute (inlined cmp_ge_constant_qft_adj).
                if cmp_inverts[s] == 0:
                    x(work[1])
                if constant > 0:
                    h(work[1])
                    for c in range(n):
                        r1.ctrl(3.141592653589793 / (1 << (n - c)), system[c],
                                work[1])
                    for j in range(n):
                        t = n - 1 - j
                        h(system[t])
                        for c in range(t):
                            r1.ctrl(3.141592653589793 / (1 << (t - c)),
                                    system[c], system[t])
                    r1(
                        6.283185307179586 * cmp_residues[s * (n + 1) + n] /
                        (1 << (n + 1)), work[1])
                    for k in range(n):
                        t = n - 1 - k
                        r1(
                            6.283185307179586 * cmp_residues[s * (n + 1) + t] /
                            (1 << (t + 1)), system[t])
                    for t in range(n):
                        for k in range(t):
                            c = t - 1 - k
                            r1.ctrl(-3.141592653589793 / (1 << (t - c)),
                                    system[c], system[t])
                        h(system[t])
                    for k in range(n):
                        c = n - 1 - k
                        r1.ctrl(-3.141592653589793 / (1 << (n - c)), system[c],
                                work[1])
                    h(work[1])
                # Slot-match uncompute.
                for b in range(m):
                    if ((s >> b) & 1) == 0:
                        x(slot[b])
                x.ctrl(slot, work[0])
                for b in range(m):
                    if ((s >> b) & 1) == 0:
                        x(slot[b])

    _retain(banded_o_loc, banded_o_loc_adj, banded_o_val)
    return OracleKernels(o_loc=banded_o_loc,
                         o_loc_adj=banded_o_loc_adj,
                         o_val=banded_o_val,
                         o_val_adj=banded_o_val,
                         d=d,
                         h=h,
                         value_bits=vb,
                         num_work=2,
                         slot_flip=slot_flip,
                         num_system=num_system)
