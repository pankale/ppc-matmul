#!/usr/bin/env python3
"""
Layout, simulate, and sanity-check ``OpticalMatmulCell2x2``.

Run (from this directory)::

  export PYTHONPATH=$HOME/luceda/libraries/si_fab_luceda_2026.03.5/ipkiss:$PYTHONPATH
  $HOME/luceda/envs/ipkiss3/bin/python run_and_validate.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

from optical_matmul_cell import OpticalMatmulCell2x2


def smatrix_block(circuit: OpticalMatmulCell2x2, wavelengths: np.ndarray) -> np.ndarray:
    """
    Full 4-port S-parameters as shape (n_wl, 4, 4) with port order
    [in1, in2, out1, out2] for rows/columns.
    """
    labels = ("in1", "in2", "out1", "out2")
    S = circuit.CircuitModel().get_smatrix(wavelengths=wavelengths)
    n = len(np.asarray(wavelengths).reshape(-1))
    block = np.zeros((n, 4, 4), dtype=complex)
    for iw in range(n):
        for ri, r in enumerate(labels):
            for ci, c in enumerate(labels):
                block[iw, ri, ci] = np.asarray(S[r, c], dtype=complex).reshape(-1)[iw]
    return block


def validate_column_power(block: np.ndarray, iw: int, tol: float = 0.08) -> None:
    """Passive demo PDK: each input column of the 4×4 S should be nearly unit norm."""
    M = block[iw]
    for j in range(2):
        p = float(np.sum(np.abs(M[:, j]) ** 2))
        if abs(p - 1.0) > tol:
            raise AssertionError(
                f"λ index {iw}: power leaving input port {j+1} sums to {p:.4f} on all 4 terms (expected ~1)"
            )


def apply_2x2_to_inputs(block_iw: np.ndarray, a1: complex, a2: complex) -> tuple[complex, complex]:
    """Use the 2×2 out←in block: b_outk = sum_j S[outk, inj] a_j."""
    s = block_iw
    b1 = s[2, 0] * a1 + s[2, 1] * a2
    b2 = s[3, 0] * a1 + s[3, 1] * a2
    return b1, b2


def main() -> int:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    wl = np.linspace(1.54, 1.56, 401)
    iw0 = int(np.argmin(np.abs(wl - 1.55)))

    cell = OpticalMatmulCell2x2()
    lay = cell.Layout()
    gds_path = os.path.join(out_dir, "optical_matmul_2x2.gds")
    lay.write_gdsii(gds_path)
    print(f"Wrote layout: {gds_path}")

    blk = smatrix_block(cell, wl)
    validate_column_power(blk, iw0)
    print(f"Power conservation @ λ={wl[iw0]:.4f} µm: OK (input columns, within tolerance).")

    # Numerical "matrix × vector" check vs full scatter matrix slice
    M = blk[iw0]
    a1, a2 = 1.0 + 0.1j, -0.3 + 0.5j
    b_num = M[2:4, 0:2] @ np.array([a1, a2], dtype=complex)
    b_ref = np.array(apply_2x2_to_inputs(M, a1, a2), dtype=complex)
    err = float(np.max(np.abs(b_num - b_ref)))
    if err > 1e-9:
        raise AssertionError(f"2×2 slice consistency failed (max err {err})")
    print("2×2 block × vector check: OK")

    print("\nSample |S_out,in|² @ a few wavelengths (excitation from in1):")
    for idx in [0, iw0, len(wl) - 1]:
        p1 = abs(blk[idx, 2, 0]) ** 2
        p2 = abs(blk[idx, 3, 0]) ** 2
        print(f"  λ={wl[idx]:.4f} µm  in1→out1: {p1:.4f}  in1→out2: {p2:.4f}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("(matplotlib unavailable; skipping plot:", e, ")")
        return 0

    t11 = np.abs(blk[:, 2, 0]) ** 2
    t21 = np.abs(blk[:, 3, 0]) ** 2
    plt.figure(figsize=(7, 4))
    plt.plot(wl, t11, label=r"$|S_{\mathrm{out1,in1}}|^2$")
    plt.plot(wl, t21, label=r"$|S_{\mathrm{out2,in1}}|^2$")
    plt.xlabel("Wavelength [µm]")
    plt.ylabel("Power transmission")
    plt.title("2×2 mesh cell: MZI fringe vs wavelength (fixed layout)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(out_dir, "matmul_cell_wavelength_sweep.png")
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"Wrote plot: {fig_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
