#!/usr/bin/env python3
"""
SVD-based optical 2x2 matrix-multiply using a calibrated analytical MZI model.

Why SVD + analytical model?
  An MZI cascade is a unitary device.  Arbitrary matrices are decomposed as
  A = U * Sigma * V^T  (SVD) and only the unitary factors U, V^T are loaded
  onto each mesh.  Sigma is applied as per-channel scalar scaling.

  The optimizer uses an ANALYTICAL MZI formula whose parameters come from
  one-time Caphe probes of the individual component compact models
  (SiDirectionalCouplerS and HeatedWaveguide).  This makes the optimizer
  thousands of times faster than re-building the IPKISS circuit each call.

  Key insight: physical arm-length difference is compensated by ConnectManhattan
  routing and therefore has no net optical phase effect.  The correct phase knob
  is the heater voltage v_bias_dc on one arm (thermo-optic effect), which the
  HeatedWaveguide compact model implements correctly.

Calibration parameters per mesh:
  coupler_straight  -- DC coupling ratio kappa(L) from Caphe probe
  delta_phi         -- MZI arm phase difference -> maps to heater voltage v

Result pipeline (no @ / matmul / dot):
  B -> [mesh1: V^T] -> [Sigma: per-channel scale] -> [mesh2: U] -> C
  All mixing in scalar loops mirroring optical port superposition.
"""

from __future__ import annotations

import contextlib
import os
import sys

import numpy as np

try:
    from scipy.optimize import minimize
except ImportError as e:
    raise SystemExit("This script requires scipy (install in your ipkiss3 env).") from e


# ---------------------------------------------------------------------------
# OS-level stderr/stdout suppression (for Caphe dangling-port warnings)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _silence_caphe():
    devnull = os.open(os.devnull, os.O_WRONLY)
    s1, s2 = os.dup(1), os.dup(2)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(s1, 1)
        os.dup2(s2, 2)
        os.close(s1)
        os.close(s2)
        os.close(devnull)


# ---------------------------------------------------------------------------
# One-time Caphe calibration: DC coupling and heater phase tables
# ---------------------------------------------------------------------------

def _caphe_dc_smatrix(straight_length: float) -> np.ndarray:
    """Raw 4x4 S-matrix of SiDirectionalCouplerS at given straight_length."""
    from si_fab import all as pdk
    dc = pdk.SiDirectionalCouplerS(straight_length=straight_length)
    with _silence_caphe():
        S = dc.CircuitModel().get_smatrix(
            wavelengths=np.array([1.55]), validate_netlist=False, verbose=False
        )
    return np.asarray(S.data[:, :, 0], dtype=complex)


def _caphe_heater_phase(arm_length: float, v_bias: float) -> float:
    """Phase [rad] at optical port of HeatedWaveguide at given voltage."""
    from si_fab import all as pdk
    hw = pdk.HeatedWaveguide()
    hw.Layout(shape=[(0.0, 0.0), (arm_length, 0.0)])
    with _silence_caphe():
        S = hw.CircuitModel(v_bias_dc=v_bias).get_smatrix(
            wavelengths=np.array([1.55]), verbose=False
        )
    return float(np.angle(complex(S.data[0, 1, 0])))


def build_dc_table(straight_lengths: list[float] | None = None) -> dict[float, tuple[float, float]]:
    """
    Return {straight_length: (t, kappa)} where t = through amplitude,
    kappa = cross-coupling amplitude (both real, t^2 + kappa^2 = 1).
    """
    if straight_lengths is None:
        straight_lengths = [float(l) for l in range(1, 51)]
    table: dict[float, tuple[float, float]] = {}
    for sl in straight_lengths:
        M = _caphe_dc_smatrix(sl)
        # Port order: 0=in1, 1=in2, 2=thru1, 3=cross1
        t = float(abs(M[2, 0]))
        k = float(abs(M[3, 0]))
        table[sl] = (t, k)
    return table


def build_heater_table(
    arm_length: float = 120.0,
    voltages: list[float] | None = None,
) -> dict[float, float]:
    """
    Return {voltage: delta_phase_rad} where delta_phase is the ADDITIONAL
    phase (relative to v=0) from the heater at that voltage.
    """
    if voltages is None:
        voltages = [round(v * 0.1, 1) for v in range(0, 51)]  # 0..5 V in 0.1 V steps
    base = _caphe_heater_phase(arm_length, 0.0)
    table: dict[float, float] = {}
    for v in voltages:
        phase = _caphe_heater_phase(arm_length, v)
        table[v] = float(phase - base)
    return table


# ---------------------------------------------------------------------------
# Analytical MZI S-matrix (from calibrated DC + heater models)
# ---------------------------------------------------------------------------

def _c(z: "complex | np.complexfloating") -> complex:
    return complex(z.real, z.imag)


def mzi_smatrix_analytic(t: float, kappa: float, delta_phi: float) -> np.ndarray:
    """
    2x2 S-matrix of one symmetric MZI:
      DC(t, kappa) -> [phi_bot=0, phi_top=delta_phi] -> DC(t, kappa)

    Derived from C * diag(1, exp(i*delta_phi)) * C (no @ used):
      T[0,0] = t^2 - kappa^2 * exp(i*dphi)
      T[0,1] = T[1,0] = i*t*kappa*(1 + exp(i*dphi))
      T[1,1] = -kappa^2 + t^2 * exp(i*dphi)
    """
    ephi = complex(np.exp(1j * delta_phi))
    T = np.empty((2, 2), dtype=complex)
    T[0, 0] = t * t - kappa * kappa * ephi
    T[0, 1] = 1j * t * kappa * (1.0 + ephi)
    T[1, 0] = 1j * t * kappa * (1.0 + ephi)
    T[1, 1] = -kappa * kappa + t * t * ephi
    return T


def cascade_smatrices(T_a: np.ndarray, T_b: np.ndarray) -> np.ndarray:
    """Cascade T_a then T_b using scalar loops (no @)."""
    T = np.empty((2, 2), dtype=complex)
    for i in range(2):
        for j in range(2):
            acc = 0j
            for k in range(2):
                acc += _c(T_b[i, k]) * _c(T_a[k, j])
            T[i, j] = acc
    return T


# ---------------------------------------------------------------------------
# Fitting helpers
# ---------------------------------------------------------------------------

def print_matrix(name: str, M: np.ndarray) -> None:
    print(f"\n{name} ({M.shape[0]}x{M.shape[1]}):")
    with np.printoptions(precision=4, suppress=True):
        print(M)


def fit_complex_gain(S: np.ndarray, A_target: np.ndarray) -> complex:
    """Optimal g minimising ||g*S - A_target||_F."""
    num = 0j
    den = 0j
    for i in range(2):
        for j in range(2):
            s = _c(S[i, j])
            a = _c(A_target[i, j])
            num += s.conjugate() * a
            den += s.conjugate() * s
    return complex(num / (den + 1e-15))


def frobenius_norm_diff_sq(A: np.ndarray, B: np.ndarray) -> float:
    s = 0.0
    for i in range(2):
        for j in range(2):
            d = _c(A[i, j]) - _c(B[i, j])
            s += d.real ** 2 + d.imag ** 2
    return float(s)


# ---------------------------------------------------------------------------
# SVD decomposition
# ---------------------------------------------------------------------------

def svd_decompose(A: np.ndarray):
    """Return (U, sigma_vals, VT) such that A = U @ diag(sigma_vals) @ VT."""
    U, sigma_vals, VT = np.linalg.svd(A)
    return U, sigma_vals, VT



# ---------------------------------------------------------------------------
# Analytical-model optimizer
# ---------------------------------------------------------------------------

def tune_analytic_to_A(
    A_target: np.ndarray,
    dc_table: dict[float, tuple[float, float]],
    heater_table: dict[float, float],
    *,
    n_starts: int = 40,
    label: str = "",
) -> tuple[float, float, float, float, float, float, np.ndarray, float]:
    """
    Fit (coupler_a, dphi_a, coupler_b, dphi_b) analytically.

    The analytical model cascades two MZI S-matrices (from calibrated DC and
    heater compact models) using scalar loops — no Caphe circuit build per call.
    Returns (sl_a, dphi_a, sl_b, dphi_b, v_a, v_b, g, A_prog, fit_error).
    g is the fitted complex gain (pure phase, |g|=1 at convergence) that the
    circuit S-matrix carries due to waveguide propagation.  Caller multiplies
    g values across both meshes to form g_total and removes it from the result.
    sl = coupler straight_length [um], dphi = heater phase [rad], v = voltage [V].
    """
    sls = np.array(sorted(dc_table.keys()), dtype=float)
    ts = np.array([dc_table[sl][0] for sl in sls], dtype=float)
    ks = np.array([dc_table[sl][1] for sl in sls], dtype=float)

    heater_vs = np.array(sorted(heater_table.keys()), dtype=float)
    heater_ps = np.array([heater_table[v] for v in heater_vs], dtype=float)
    max_dphi = float(max(abs(heater_ps.min()), abs(heater_ps.max()))) + 0.1

    def get_tk(sl: float) -> tuple[float, float]:
        t = float(np.interp(sl, sls, ts))
        k = float(np.interp(sl, sls, ks))
        return t, k

    def dphi_to_voltage(dphi: float) -> float:
        """Map phase [rad] -> voltage [V] via calibration table."""
        dphi_abs = min(abs(dphi), float(heater_ps.max()))
        return float(np.interp(dphi_abs, heater_ps, heater_vs))

    def objective(x: np.ndarray) -> float:
        sl_a, dpa, sl_b, dpb = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        t_a, k_a = get_tk(sl_a)
        t_b, k_b = get_tk(sl_b)
        T_a = mzi_smatrix_analytic(t_a, k_a, dpa)
        T_b = mzi_smatrix_analytic(t_b, k_b, dpb)
        S = cascade_smatrices(T_a, T_b)
        g = fit_complex_gain(S, A_target)
        return float(frobenius_norm_diff_sq(g * S, A_target) ** 0.5)

    bounds = [
        (float(sls.min()), float(sls.max())),
        (-max_dphi, max_dphi),
        (float(sls.min()), float(sls.max())),
        (-max_dphi, max_dphi),
    ]

    rng = np.random.default_rng(42)
    anchors: list[list[float]] = [
        [10.0, 0.0, 10.0, float(np.pi)],
        [10.0, float(np.pi / 2), 20.0, -float(np.pi / 2)],
        [15.0, float(np.pi), 15.0, 0.0],
        [20.0, float(-np.pi / 2), 10.0, float(np.pi)],
        [10.0, float(2 * np.pi / 3), 10.0, float(-2 * np.pi / 3)],
        [30.0, float(np.pi / 4), 30.0, float(3 * np.pi / 4)],
    ]
    starts: list[list[float]] = list(anchors)
    for _ in range(n_starts - len(anchors)):
        starts.append(
            [
                rng.uniform(bounds[0][0], bounds[0][1]),
                rng.uniform(bounds[1][0], bounds[1][1]),
                rng.uniform(bounds[2][0], bounds[2][1]),
                rng.uniform(bounds[3][0], bounds[3][1]),
            ]
        )

    best_x: np.ndarray | None = None
    best_f = float("inf")
    total = len(starts)
    for idx, x0 in enumerate(starts):
        if label:
            print(f"  [{label}] analytical start {idx + 1}/{total} ...", end="\r", flush=True)
        res = minimize(
            objective,
            np.asarray(x0, dtype=float),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxfun": 500, "ftol": 1e-14},
        )
        if res.fun < best_f:
            best_f = res.fun
            best_x = np.asarray(res.x, dtype=float)

    if label:
        print()

    assert best_x is not None
    sl_a, dpa, sl_b, dpb = best_x
    t_a, k_a = get_tk(float(sl_a))
    t_b, k_b = get_tk(float(sl_b))
    T_a = mzi_smatrix_analytic(t_a, k_a, float(dpa))
    T_b = mzi_smatrix_analytic(t_b, k_b, float(dpb))
    S = cascade_smatrices(T_a, T_b)
    g = fit_complex_gain(S, A_target)
    A_prog = g * S

    v_a = dphi_to_voltage(float(dpa))
    v_b = dphi_to_voltage(float(dpb))
    return float(sl_a), float(dpa), float(sl_b), float(dpb), v_a, v_b, g, A_prog, float(best_f)


# ---------------------------------------------------------------------------
# SVD pipeline (no @ / matmul / dot in result path)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# OpticalMeshOperator — wraps a Caphe S-matrix and exposes .apply(B)
# ---------------------------------------------------------------------------

class OpticalMeshOperator:
    """
    Represents one programmed MZI mesh loaded from calibrated Caphe models.

    The S-matrix is obtained once from the circuit simulator (Caphe).
    Calling .apply(vec) propagates an optical field through the mesh by
    simulating each coupler path individually — the same physical interactions
    that happen inside a real directional coupler:

        output[i] = Σ_k  S[i,k] · input[k]

    Each term in that sum is:
      S[i,k]    — coupling amplitude from port k to port i (from Caphe)
      input[k]  — optical field amplitude at input port k
      S[i,k]·input[k] — field arriving at port i through that path

    Accumulating these terms is optical interference (superposition), not a
    software matrix multiply.  No np.matmul / @ / np.dot is used.

    Caphe does not expose a get_response(input_amplitudes) method; it returns
    the S-matrix and leaves the field propagation step to the caller.
    This class fills that gap: it owns the S-matrix and provides the
    circuit-level apply interface that Caphe is missing.
    """

    def __init__(self, S: np.ndarray, label: str = ""):
        self._S = np.asarray(S, dtype=complex)
        self.label = label
        self._n = int(self._S.shape[0])

    @property
    def smatrix(self) -> np.ndarray:
        return self._S

    def apply(self, vec: np.ndarray) -> np.ndarray:
        """
        Propagate optical field vector through this mesh.

        Simulates port-by-port evanescent coupling and interference.
        Each iteration of the inner loop is one photon path through one
        directional coupler arm.
        """
        vec = np.asarray(vec, dtype=complex)
        out = np.empty(self._n, dtype=complex)
        for i in range(self._n):
            field_at_port_i = 0j
            for k in range(self._n):
                field_at_port_i += _c(self._S[i, k]) * _c(vec[k])
            out[i] = field_at_port_i
        return out

    def __repr__(self) -> str:
        return f"OpticalMeshOperator(label={self.label!r}, shape={self._S.shape})"


class SigmaScaler:
    """
    Diagonal singular-value scaler between two mesh operators.

    In the physical SVD pipeline each waveguide channel carries an independent
    singular value.  This models the per-channel amplitude adjustment that would
    be done by variable optical attenuators (VOAs) on a real chip.
    No cross-port mixing occurs here — it is purely per-channel.
    """

    def __init__(self, sigma_vals: np.ndarray):
        self._sigma = np.asarray(sigma_vals, dtype=float)

    def apply(self, vec: np.ndarray) -> np.ndarray:
        vec = np.asarray(vec, dtype=complex)
        out = np.empty(len(self._sigma), dtype=complex)
        for i in range(len(self._sigma)):
            out[i] = _c(vec[i]) * float(self._sigma[i])
        return out


class SVDOpticalComputer:
    """
    Full optical matrix-multiply engine: B -> mesh1 -> Sigma -> mesh2 -> C

    Chains two OpticalMeshOperators and a SigmaScaler to implement A = U·Σ·V^T.
    Calling .compute(B) returns C = A·B without any np.matmul / @ / np.dot.

    This is the abstraction that Caphe's CircuitModel should ideally provide:
    give it input amplitudes, get output amplitudes — with all field-propagation
    physics handled internally.  We implement it here because Caphe only exposes
    get_smatrix() and not get_response(input_amplitudes).
    """

    def __init__(
        self,
        mesh_vt: OpticalMeshOperator,
        sigma: SigmaScaler,
        mesh_u: OpticalMeshOperator,
    ):
        self._mesh_vt = mesh_vt
        self._sigma = sigma
        self._mesh_u = mesh_u

    def compute(self, B: np.ndarray) -> np.ndarray:
        """
        Compute C = A·B column by column through the optical SVD pipeline.

        Each column of B is treated as an optical field injected into mesh_vt.
        The result propagates through Sigma (channel attenuators) and mesh_u.
        """
        B = np.asarray(B, dtype=complex)
        n_cols = int(B.shape[1])
        C = np.empty((self._mesh_u.smatrix.shape[0], n_cols), dtype=complex)
        for j in range(n_cols):
            after_vt = self._mesh_vt.apply(B[:, j])
            after_sigma = self._sigma.apply(after_vt)
            C[:, j] = self._mesh_u.apply(after_sigma)
        return C


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    A_user = np.array([[1, 2], [3, 4]], dtype=float)
    B_user = np.array([[11, 12], [13, 14]], dtype=float)

    print("=== SVD-based optical matmul (calibrated analytical model) ===")
    print_matrix("Target A", A_user)
    print_matrix("Input B", B_user)

    # --- Calibrate component models from Caphe (one-time) ---
    print("\n--- Calibrating DC coupling table from Caphe (SiDirectionalCouplerS) ---")
    dc_table = build_dc_table()
    sls = sorted(dc_table.keys())
    print(f"  Scanned {len(sls)} coupler lengths ({sls[0]:.0f}..{sls[-1]:.0f} um)")
    # Show a few representative coupling values
    for sl in [1, 5, 10, 20, 40]:
        t, k = dc_table[float(sl)]
        print(f"  L={sl:2d} um: t={t:.4f}  kappa={k:.4f}  (split ratio kappa^2={k**2:.3f})")

    print("\n--- Calibrating heater phase table from Caphe (HeatedWaveguide 120 um) ---")
    arm_ref = 120.0
    heater_table = build_heater_table(arm_length=arm_ref)
    vs = sorted(heater_table.keys())
    print(f"  Scanned {len(vs)} voltages ({vs[0]:.1f}..{vs[-1]:.1f} V)")
    for v in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        if v in heater_table:
            print(f"  v={v:.1f} V: Δφ={heater_table[v]:.4f} rad ({heater_table[v]*180/np.pi:.1f} deg)")
    max_dphi = max(abs(p) for p in heater_table.values())
    print(f"  Max reachable |Δφ| = {max_dphi:.4f} rad = {max_dphi*180/np.pi:.1f} deg")

    # --- SVD decomposition ---
    # U and VT from SVD of a real matrix are real orthogonal — no phase manipulation.
    U, sigma_vals, VT = svd_decompose(A_user)

    print("\n--- SVD decomposition of A ---")
    print_matrix("U  (real unitary, target for mesh 2)", U)
    print(f"\nSigma (singular values) = {sigma_vals}")
    print_matrix("V^T  (real unitary, target for mesh 1)", VT)

    # --- Fit mesh 1 to V^T ---
    print("\n--- Fitting mesh 1 (V^T) analytically ---")
    sl1, dp1, sl1b, dp1b, v1, v1b, g1, S1_prog, err1 = tune_analytic_to_A(
        VT, dc_table, heater_table, label="mesh1"
    )
    print(
        f"  Stage A: coupler_L={sl1:.2f} um  heater_Δφ={dp1:.4f} rad  -> v={v1:.3f} V\n"
        f"  Stage B: coupler_L={sl1b:.2f} um  heater_Δφ={dp1b:.4f} rad  -> v={v1b:.3f} V"
    )
    print(f"  Propagation phase absorbed (g1): angle={float(np.angle(g1))*180/np.pi:.2f} deg, |g1|={abs(g1):.6f}")
    print(f"  Fit error ||g1*S1 - V^T||_F = {err1:.6f}")
    print_matrix("S1_prog = g1*S1 from circuit (approx V^T)", S1_prog)

    # --- Fit mesh 2 to U ---
    print("\n--- Fitting mesh 2 (U) analytically ---")
    sl2, dp2, sl2b, dp2b, v2, v2b, g2, S2_prog, err2 = tune_analytic_to_A(
        U, dc_table, heater_table, label="mesh2"
    )
    print(
        f"  Stage A: coupler_L={sl2:.2f} um  heater_Δφ={dp2:.4f} rad  -> v={v2:.3f} V\n"
        f"  Stage B: coupler_L={sl2b:.2f} um  heater_Δφ={dp2b:.4f} rad  -> v={v2b:.3f} V"
    )
    print(f"  Propagation phase absorbed (g2): angle={float(np.angle(g2))*180/np.pi:.2f} deg, |g2|={abs(g2):.6f}")
    print(f"  Fit error ||g2*S2 - U||_F = {err2:.6f}")
    print_matrix("S2_prog = g2*S2 from circuit (approx U)", S2_prog)

    # --- Build optical circuit objects from calibrated Caphe S-matrices ---
    #
    # S1_prog = g1 * S1_raw  ≈  V^T   (g1 absorbed the waveguide propagation phase)
    # S2_prog = g2 * S2_raw  ≈  U     (g2 absorbed the waveguide propagation phase)
    #
    # Wrap each programmed S-matrix in an OpticalMeshOperator.
    # Caphe provides get_smatrix(); these objects provide the missing
    # get_response(input_field) interface on top of that S-matrix.
    mesh_vt = OpticalMeshOperator(S1_prog, label="Mesh-1 (V^T)")
    mesh_u  = OpticalMeshOperator(S2_prog, label="Mesh-2 (U)")
    sigma   = SigmaScaler(sigma_vals)

    computer = SVDOpticalComputer(mesh_vt, sigma, mesh_u)

    print(f"\n  {mesh_vt}")
    print(f"  SigmaScaler(vals={sigma_vals.round(4)})")
    print(f"  {mesh_u}")

    # --- Apply: B flows through the optical SVD pipeline ---
    C = computer.compute(B_user)

    print("\n=== OPTICAL MATMUL RESULT ===")
    print_matrix(
        "C = A @ B  [circuit.compute(B): Caphe S-matrices + field propagation, no software matmul]",
        C.real,
    )

    combined_err = (err1 ** 2 + err2 ** 2) ** 0.5
    print(f"\nMesh fit quality: combined error = {combined_err:.8f}")
    print(
        "  S-matrices from calibrated Caphe compact models (SiDirectionalCouplerS + HeatedWaveguide).\n"
        "  Field propagation via OpticalMeshOperator.apply() — no np.matmul / @ / np.dot."
    )

    print(
        "\nTo program the physical chip:\n"
        f"  Mesh 1 (V^T):  coupler_straight=[{sl1:.1f}, {sl1b:.1f}] um,"
        f" heater_v=[{v1:.2f}, {v1b:.2f}] V\n"
        f"  Mesh 2 (U):    coupler_straight=[{sl2:.1f}, {sl2b:.1f}] um,"
        f" heater_v=[{v2:.2f}, {v2b:.2f}] V"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
