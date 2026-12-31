# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Solve a four-site periodic diffusion problem with sparse-access QSVT.

Run ``python3 periodic_sparse_solve.py`` with CUDA-Q and qsppack installed.
The stencil is (2 + 4/9) I - S - S.T, where S is one cyclic shift. A
unit source at site zero reaches the last site through a negative corner
entry. The CPU example uses four angle bits so matrix rounding is visible.

The inverse polynomial interpolates this ring's three distinct eigenvalues.
It has no accuracy guarantee between the nodes. Extracting a real response
from simulator amplitudes is a verification step, not a hardware readout.
"""

# [Begin Documentation]
import contextlib
import io
import os

import cudaq
import numpy as np
from numpy.polynomial import Polynomial, chebyshev

from cudaq_algorithms import PhaseSequence, QSVT
from cudaq_algorithms import sim_utils as sim
from cudaq_algorithms.sparse import SparseOracleEncoding, banded_oracles


def inverse_filter(nodes):
    """An odd polynomial matching scale/x at the positive spectral nodes."""
    try:
        import qsppack
    except ImportError as exc:
        raise SystemExit("Install QSPPACK with pip install qsppack") from exc

    # The product equals one at zero and vanishes at each +/- node.
    # Subtract it from one, then divide by x by dropping the zero constant.
    residual = Polynomial([1.])
    for node in nodes:
        residual *= Polynomial([1., 0., -1. / node**2])
    coefficients = chebyshev.poly2cheb(-residual.coef[1:])
    # |T_k(x)| <= 1 on [-1,1], so this bounds the entire filter by 0.9.
    scale = .9 / np.sum(np.abs(coefficients))
    coefficients *= scale
    options = dict(criteria=1e-12,
                   method="Newton",
                   typePhi="full",
                   useReal=True,
                   targetPre=True)
    with contextlib.redirect_stdout(io.StringIO()):
        angles, _ = qsppack.solve(coefficients[1::2].copy(), 1, options)
    return coefficients, scale, [float(angle) for angle in angles]


def main():
    cudaq.set_target(os.environ.get("CUDAQ_DEFAULT_SIMULATOR", "qpp-cpu"))
    n, bits = 2, 4
    size = 1 << n
    diagonal = 2. + 4. / 9.
    oracles = banded_oracles([-1, 0, 1], [-1., diagonal, -1.],
                             num_system=n,
                             value_bits=bits,
                             boundary="periodic")
    enc = SparseOracleEncoding(oracles, num_system=n)
    print(
        f"system={n}, block={enc.num_block_ancilla}, scratch={enc.num_scratch}, "
        f"total={n + enc.num_ancilla}, slots={enc.d}/{enc.d_padded}, "
        f"angle bits={bits}, h={enc.h}, alpha={enc.alpha}",
        flush=True)
    np.testing.assert_allclose(enc.alpha, 4 * diagonal)

    # Independently quantize both stencil magnitudes, including saturation
    # for the largest entry, which cannot use the code 2**bits.
    step = np.pi / (2 * (1 << bits))
    theta = np.arcsin(np.sqrt(np.array([diagonal, 1.]) / enc.h))
    codes = np.minimum(np.rint(theta / step), (1 << bits) - 1)
    center, neighbour = enc.h * np.sin(step * codes)**2
    # Multipliers for k=0,1,2,3 of S + S.T on the four-point Fourier grid.
    modes = np.array([2., 0., -2., 0.])
    spectrum = center - neighbour * modes
    if np.min(spectrum) <= 0:
        raise ValueError("the quantized stencil must be positive definite")
    rhs = np.zeros(size)
    rhs[0] = 1.
    source = np.fft.fft(rhs)
    ideal = np.fft.ifft(source / (diagonal - modes)).real
    quantized = np.fft.ifft(source / spectrum).real

    normalized = spectrum / enc.alpha
    coefficients, scale, phases = inverse_filter(np.unique(normalized))
    response = chebyshev.chebval(normalized, coefficients)
    filtered = np.fft.ifft(source * response / (scale * enc.alpha)).real
    np.testing.assert_allclose(filtered, quantized, atol=1e-10, rtol=0)
    print(f"degree={len(phases) - 1}, scale={scale:.9g}", flush=True)
    raw = sim.run_on_large_stack(sim.transform, QSVT(enc), rhs.astype(complex),
                                 PhaseSequence(phases, convention="qsp"))
    # The walk has signal -A/alpha. Undo the odd polynomial's sign and
    # the known global phase of the doubled projector rotations.
    solved = -(raw * np.exp(-1j * sum(phases))).real / (scale * enc.alpha)
    np.testing.assert_allclose(solved, filtered, atol=1e-7, rtol=0)
    print("Solution", solved)
    for label, difference in [("Matrix quantization", quantized - ideal),
                              ("Inverse polynomial", filtered - quantized),
                              ("Phase synthesis and circuit",
                               solved - filtered),
                              ("Total versus ideal FFT", solved - ideal)]:
        print(f"{label} L2 error = {np.linalg.norm(difference):.6g}")


if __name__ == "__main__":
    main()
