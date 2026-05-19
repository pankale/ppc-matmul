#!/usr/bin/env python3
"""
Quick validation for true dense 4x4 Clements mesh test blocks.

Checks:
1) Dense 4x4 circuit can be instantiated and simulated.
2) 4x4 optical transfer matrix (out <- in) can be extracted.
3) Cross-group couplings are non-zero (not block-diagonal 2x2+2x2).
"""

from __future__ import annotations

import os
import sys

import numpy as np

from optical_matmul_4x4_circuit import ProgrammableDenseClements4x4


def extract_optical_4x4(circuit: ProgrammableDenseClements4x4, wavelength: float = 1.55) -> np.ndarray:
    """Return 4x4 optical transfer matrix with rows=out1..out4, cols=in1..in4."""
    S = circuit.CircuitModel().get_smatrix(
        wavelengths=np.array([float(wavelength)]),
        validate_netlist=False,
        verbose=False,
    )
    in_ports = ["in1", "in2", "in3", "in4"]
    out_ports = ["out1", "out2", "out3", "out4"]
    T = np.empty((4, 4), dtype=complex)
    for i, outp in enumerate(out_ports):
        for j, inp in enumerate(in_ports):
            T[i, j] = complex(np.asarray(S[outp, inp], dtype=complex).reshape(-1)[0])
    return T


def main() -> int:
    cell = ProgrammableDenseClements4x4()
    T = extract_optical_4x4(cell, wavelength=1.55)

    print("Dense 4x4 transfer |T| (rows=out, cols=in):")
    with np.printoptions(precision=4, suppress=True):
        print(np.abs(T))

    # For block diagonal 2x2+2x2, these off-blocks would be ~0.
    cross_block_upper = np.max(np.abs(T[0:2, 2:4]))
    cross_block_lower = np.max(np.abs(T[2:4, 0:2]))
    print(f"\nCross-block max |T[0:2,2:4]| = {cross_block_upper:.6f}")
    print(f"Cross-block max |T[2:4,0:2]| = {cross_block_lower:.6f}")

    if cross_block_upper < 1e-4 and cross_block_lower < 1e-4:
        raise AssertionError(
            "Dense 4x4 check failed: matrix behaves block-diagonal (cross couplings too small)."
        )

    # Passive sanity check: per-input output power should be finite and non-trivial.
    col_powers = np.sum(np.abs(T) ** 2, axis=0)
    print("\nPer-input output power sum:")
    for j, p in enumerate(col_powers):
        print(f"  in{j+1}: {float(p):.4f}")

    gds_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dense_4x4_clements.gds")
    cell.Layout().write_gdsii(gds_path)
    print(f"\nWrote dense 4x4 layout: {gds_path}")
    print("Dense 4x4 block test: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
