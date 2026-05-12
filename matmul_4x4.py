#!/usr/bin/env python3
"""
SVD-based optical 4×4 matrix-multiply on a Programmable Photonic Circuit (PPC).

Architecture
------------
A 4×4 matrix A is decomposed as  A = U · Σ · Vᵀ  (SVD).
Each unitary factor is loaded onto one Clements 6-MZI mesh:

  Mesh 1  →  implements Vᵀ  (4×4 unitary)
  Σ       →  per-channel amplitude scaling  (4 VOA-style scalers)
  Mesh 2  →  implements U   (4×4 unitary)

Computation flow
----------------
  B[:,j]  →  [Caphe get_time_response: Vᵀ mesh]
          →  [SigmaScaler: per-channel Σ scale]
          →  [Caphe get_time_response: U mesh]
          →  C[:,j]

Caphe's circuit solver propagates the optical field through the directional
couplers and heated arms internally.  User code performs no S[i,k]*input[k].

Clements decomposition
----------------------
Any N×N unitary can be written as a product of 2×2 MZI unitaries T_{mn}(θ,φ).
For N=4, 6 MZIs suffice.  We use the Clements rectangular mesh (balanced depth):

  Layer 1 even:  T_12, T_34
  Layer 2 odd:   T_23
  Layer 3 even:  T_12b, T_34b
  Layer 4 odd:   T_23b

The analytical optimizer finds (coupler_straight, delta_phi) per MZI so that
the cascade of 6 MZI S-matrices approximates the target 4×4 unitary (up to a
global phase).  Routing phase corrections are calibrated empirically via TD probes.

See README.md and docs/design_document.md for full architecture documentation.
"""

from __future__ import annotations

import contextlib
import os
import sys
import itertools

import numpy as np

try:
    from scipy.optimize import minimize, differential_evolution
except ImportError as e:
    raise SystemExit("This script requires scipy.") from e


# ---------------------------------------------------------------------------
# Silence Caphe dangling-port warnings
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _silence_caphe():
    devnull = os.open(os.devnull, os.O_WRONLY)
    s1, s2 = os.dup(1), os.dup(2)
    try:
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(devnull, 1); os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(s1, 1); os.dup2(s2, 2)
        os.close(s1); os.close(s2); os.close(devnull)


# ---------------------------------------------------------------------------
# Calibration: DC coupling table
# ---------------------------------------------------------------------------

def build_dc_table(
    lengths: list[float] | None = None,
) -> dict[float, tuple[float, float]]:
    """
    {coupler_straight [µm]: (t, kappa)} from Caphe S-matrix of SiDirectionalCouplerS.
    Scans the given lengths (default 1..50 µm in 1 µm steps).
    """
    from si_fab import all as pdk
    if lengths is None:
        lengths = [float(i) for i in range(1, 51)]
    table: dict[float, tuple[float, float]] = {}
    for sl in lengths:
        dc = pdk.SiDirectionalCouplerS(straight_length=sl)
        with _silence_caphe():
            S = dc.CircuitModel().get_smatrix(
                wavelengths=np.array([1.55]), validate_netlist=False, verbose=False
            )
        t     = abs(complex(S["out1", "in1"][0]))
        kappa = abs(complex(S["out2", "in1"][0]))
        table[sl] = (t, kappa)
    return table


# ---------------------------------------------------------------------------
# Calibration: heater phase table
# ---------------------------------------------------------------------------

def _caphe_heater_phase(arm_length: float, voltage: float) -> float:
    """Phase at output of HeatedWaveguide driven via v_bias_dc."""
    from si_fab import all as pdk
    hw = pdk.HeatedWaveguide(name=f"_hw_cal_{arm_length}_{voltage:.3f}")
    hw.Layout(shape=[(0.0, 0.0), (arm_length, 0.0)])
    with _silence_caphe():
        S = hw.CircuitModel(v_bias_dc=voltage).get_smatrix(
            wavelengths=np.array([1.55]), validate_netlist=False, verbose=False
        )
    return float(np.angle(complex(S["out", "in"][0])))


def build_heater_table(
    arm_length: float = 120.0,
    voltages: list[float] | None = None,
) -> dict[float, float]:
    """
    {voltage [V]: delta_phase [rad]} via v_bias_dc static model.
    Used by the analytical optimizer only.
    """
    if voltages is None:
        voltages = [round(v * 0.1, 1) for v in range(0, 51)]
    raw = [_caphe_heater_phase(arm_length, v) for v in voltages]
    unwrapped = list(np.unwrap(raw))
    base = unwrapped[0]
    return {v: float(phi - base) for v, phi in zip(voltages, unwrapped)}


# ---------------------------------------------------------------------------
# Analytical Clements model helpers
# ---------------------------------------------------------------------------

def _c(z) -> complex:
    return complex(z.real, z.imag)


def mzi_smatrix_analytic(t: float, kappa: float, delta_phi: float) -> np.ndarray:
    """2×2 S-matrix of a symmetric MZI with given coupler (t, kappa) and phase shift."""
    ephi = complex(np.exp(1j * delta_phi))
    T = np.empty((2, 2), dtype=complex)
    T[0, 0] = t * t - kappa * kappa * ephi
    T[0, 1] = 1j * t * kappa * (1.0 + ephi)
    T[1, 0] = 1j * t * kappa * (1.0 + ephi)
    T[1, 1] = -kappa * kappa + t * t * ephi
    return T


def embed_2x2_in_4x4(T2: np.ndarray, mode_i: int, mode_j: int) -> np.ndarray:
    """
    Embed a 2×2 MZI S-matrix into a 4×4 identity, acting on modes (mode_i, mode_j).
    mode indices are 0-based.
    """
    T4 = np.eye(4, dtype=complex)
    T4[mode_i, mode_i] = T2[0, 0]
    T4[mode_i, mode_j] = T2[0, 1]
    T4[mode_j, mode_i] = T2[1, 0]
    T4[mode_j, mode_j] = T2[1, 1]
    return T4


def clements_cascade_analytic(
    couplers: list[tuple[float, float]],
    dphis: list[float],
    dc_table: dict[float, tuple[float, float]],
) -> np.ndarray:
    """
    Compute 4×4 S-matrix for the Clements mesh analytically.

    Args:
        couplers: list of 6 coupler straight_lengths [um], one per MZI in order:
                  [sl_12, sl_23, sl_34, sl_12b, sl_23b, sl_34b]
        dphis:    list of 6 phase shifts [rad], same order
        dc_table: {straight_length: (t, kappa)} calibration

    Clements layer order (matches ProgrammableMesh4x4 topology):
        Layer 1: T_12  (modes 0,1),  T_34  (modes 2,3)
        Layer 2: T_23  (modes 1,2)
        Layer 3: T_12b (modes 0,1),  T_34b (modes 2,3)
        Layer 4: T_23b (modes 1,2)
    """
    sls = np.array(sorted(dc_table.keys()), dtype=float)
    ts  = np.array([dc_table[s][0] for s in sls], dtype=float)
    ks  = np.array([dc_table[s][1] for s in sls], dtype=float)

    def get_tk(sl: float) -> tuple[float, float]:
        return float(np.interp(sl, sls, ts)), float(np.interp(sl, sls, ks))

    # Unpack parameters
    sl_12,  sl_23,  sl_34,  sl_12b, sl_23b, sl_34b  = couplers
    dp_12,  dp_23,  dp_34,  dp_12b, dp_23b, dp_34b  = dphis

    # Build individual 2×2 S-matrices
    T_12  = mzi_smatrix_analytic(*get_tk(sl_12),  dp_12)
    T_23  = mzi_smatrix_analytic(*get_tk(sl_23),  dp_23)
    T_34  = mzi_smatrix_analytic(*get_tk(sl_34),  dp_34)
    T_12b = mzi_smatrix_analytic(*get_tk(sl_12b), dp_12b)
    T_23b = mzi_smatrix_analytic(*get_tk(sl_23b), dp_23b)
    T_34b = mzi_smatrix_analytic(*get_tk(sl_34b), dp_34b)

    # Embed into 4×4 (0-indexed modes)
    M_12  = embed_2x2_in_4x4(T_12,  0, 1)
    M_23  = embed_2x2_in_4x4(T_23,  1, 2)
    M_34  = embed_2x2_in_4x4(T_34,  2, 3)
    M_12b = embed_2x2_in_4x4(T_12b, 0, 1)
    M_23b = embed_2x2_in_4x4(T_23b, 1, 2)
    M_34b = embed_2x2_in_4x4(T_34b, 2, 3)

    # Cascade: layer1 = M_34 @ M_12, layer2 = M_23, layer3 = M_34b @ M_12b, layer4 = M_23b
    # Full = layer4 @ layer3 @ layer2 @ layer1 (scalar loop, no @)
    def mat_mul_4x4(A, B):
        C = np.zeros((4, 4), dtype=complex)
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    C[i, j] += _c(A[i, k]) * _c(B[k, j])
        return C

    layer1 = mat_mul_4x4(M_34,  M_12)
    l1_l2  = mat_mul_4x4(M_23,  layer1)
    layer3 = mat_mul_4x4(M_34b, M_12b)
    l3_l4  = mat_mul_4x4(M_23b, layer3)
    return mat_mul_4x4(l3_l4, l1_l2)


# ---------------------------------------------------------------------------
# Fitting helpers
# ---------------------------------------------------------------------------

def fit_complex_gain(S: np.ndarray, A_target: np.ndarray) -> complex:
    """Optimal g minimising ||g*S - A_target||_F (scalar, not matmul)."""
    num, den = 0j, 0j
    n = S.shape[0]
    for i in range(n):
        for j in range(n):
            s = _c(S[i, j]); a = _c(A_target[i, j])
            num += s.conjugate() * a
            den += s.conjugate() * s
    return complex(num / (den + 1e-15))


def frobenius_err(A: np.ndarray, B: np.ndarray) -> float:
    n = A.shape[0]
    s = 0.0
    for i in range(n):
        for j in range(n):
            d = _c(A[i, j]) - _c(B[i, j])
            s += d.real ** 2 + d.imag ** 2
    return float(s ** 0.5)


def dphi_to_v_lookup(dphi: float, heater_table: dict[float, float]) -> float:
    vs = np.array(sorted(heater_table.keys()), dtype=float)
    ps = np.array([heater_table[v] for v in vs], dtype=float)
    dphi_abs = min(abs(float(dphi)), float(ps.max()))
    return float(np.interp(dphi_abs, ps, vs))


def print_matrix(name: str, M: np.ndarray) -> None:
    print(f"\n{name} ({M.shape[0]}x{M.shape[1]}):")
    with np.printoptions(precision=4, suppress=True):
        print(M)


# ---------------------------------------------------------------------------
# Analytical optimizer for one 4×4 unitary target
# ---------------------------------------------------------------------------

def tune_analytic_4x4(
    A_target: np.ndarray,
    dc_table: dict[float, tuple[float, float]],
    heater_table: dict[float, float],
    *,
    n_starts: int = 60,
    label: str = "",
) -> tuple[list[float], list[float], list[float], complex, np.ndarray, float]:
    """
    Find Clements mesh parameters so that the 6-MZI cascade ≈ A_target.

    Returns:
        couplers   — list of 6 coupler_straight values [µm]
        dphis      — list of 6 heater phase shifts [rad]
        voltages   — list of 6 heater voltages [V]
        g          — fitted complex gain
        S_prog     — g * S_analytic (4×4)
        fit_error  — ||g*S - A_target||_F
    """
    sls = np.array(sorted(dc_table.keys()), dtype=float)
    heater_vs = np.array(sorted(heater_table.keys()), dtype=float)
    heater_ps = np.array([heater_table[v] for v in heater_vs], dtype=float)
    max_dphi = float(heater_ps.max()) + 0.1

    def objective(x: np.ndarray) -> float:
        couplers = list(x[:6])
        dphis    = list(x[6:])
        S = clements_cascade_analytic(couplers, dphis, dc_table)
        g = fit_complex_gain(S, A_target)
        gS = np.array([[complex(g) * _c(S[i, j]) for j in range(4)] for i in range(4)])
        return frobenius_err(gS, A_target)

    sl_min, sl_max = float(sls.min()), float(sls.max())
    bounds = [(sl_min, sl_max)] * 6 + [(-max_dphi, max_dphi)] * 6

    rng = np.random.default_rng(42)
    # Anchor starts: balanced 50/50 splitters + varied phases
    anchors = [
        [10.0]*6 + [0.0, np.pi/2, 0.0, np.pi/2, 0.0, np.pi/2],
        [10.0]*6 + [np.pi/4, -np.pi/4, np.pi/4, -np.pi/4, np.pi/4, -np.pi/4],
        [10.0]*6 + [np.pi/2, np.pi, np.pi/2, np.pi, np.pi/2, np.pi],
        [15.0]*6 + [0.0]*6,
        [10.0, 15.0, 10.0, 15.0, 10.0, 15.0] + [np.pi/3]*6,
        [20.0]*6 + [-np.pi/2, np.pi/2, -np.pi/2, np.pi/2, -np.pi/2, np.pi/2],
    ]
    starts = list(anchors)
    for _ in range(n_starts - len(anchors)):
        x0 = list(rng.uniform(sl_min, sl_max, 6)) + list(rng.uniform(-max_dphi, max_dphi, 6))
        starts.append(x0)

    best_x, best_f = None, float("inf")
    total = len(starts)
    for idx, x0 in enumerate(starts):
        if label:
            print(f"  [{label}] start {idx+1}/{total} ...", end="\r", flush=True)
        res = minimize(
            objective,
            np.asarray(x0, dtype=float),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxfun": 2000, "ftol": 1e-14},
        )
        if res.fun < best_f:
            best_f = res.fun
            best_x = res.x.copy()

    print()
    couplers = [float(best_x[i]) for i in range(6)]
    dphis    = [float(best_x[6 + i]) for i in range(6)]
    voltages = [dphi_to_v_lookup(dp, heater_table) for dp in dphis]

    S = clements_cascade_analytic(couplers, dphis, dc_table)
    g = fit_complex_gain(S, A_target)
    gS = np.array([[complex(g) * _c(S[i, j]) for j in range(4)] for i in range(4)])
    err = frobenius_err(gS, A_target)
    return couplers, dphis, voltages, g, gS, err


# ---------------------------------------------------------------------------
# Time-domain simulation helpers (Caphe get_time_response)
# ---------------------------------------------------------------------------

_uid_counter = itertools.count()


def _opt_excitation(amplitude: complex):
    """CW optical FunctionExcitation at 1.55 µm."""
    from ipkiss3 import all as i3
    a = complex(amplitude)
    return i3.FunctionExcitation(
        port_domain=i3.OpticalDomain,
        excitation_function=i3.CWExcitationFunction(amplitude=a),
    )


def _elec_excitation(voltage: float):
    """DC electrical FunctionExcitation."""
    from ipkiss3 import all as i3
    return i3.FunctionExcitation(
        port_domain=i3.ElectricalDomain,
        excitation_function=i3.CWExcitationFunction(amplitude=float(voltage)),
    )


def run_mesh4x4_time_response(
    couplers: list[float],
    dphis: list[float],
    voltages: list[float],
    input_vec: np.ndarray,
    *,
    arm_length: float = 120.0,
    wavelength: float = 1.55,
    dt: float = 1e-12,
    t1: float = 5e-11,
) -> np.ndarray:
    """
    Inject a 4-element complex field into ProgrammableMesh4x4 via Caphe
    get_time_response and return the 4 steady-state output amplitudes.

    couplers: [sl_12, sl_23, sl_34, sl_12b, sl_23b, sl_34b]  (µm)
    dphis:    [dp_12, dp_23, dp_34, dp_12b, dp_23b, dp_34b]  (rad)
    voltages: [v_12,  v_23,  v_34,  v_12b,  v_23b,  v_34b]  (V)
    input_vec: 4-element complex array
    """
    from ipkiss3 import all as i3
    from optical_matmul_4x4_mesh import ProgrammableMesh4x4

    sl_12, sl_23, sl_34, sl_12b, sl_23b, sl_34b = couplers
    dp_12, dp_23, dp_34, dp_12b, dp_23b, dp_34b = dphis
    v_12,  v_23,  v_34,  v_12b,  v_23b,  v_34b  = voltages

    uid = next(_uid_counter)
    mesh = ProgrammableMesh4x4(
        name=f"mesh4_td_{uid}",
        coupler_12=sl_12,   coupler_23=sl_23,   coupler_34=sl_34,
        coupler_12b=sl_12b, coupler_23b=sl_23b, coupler_34b=sl_34b,
        arm_12=arm_length,  arm_23=arm_length,  arm_34=arm_length,
        arm_12b=arm_length, arm_23b=arm_length, arm_34b=arm_length,
    )

    # Voltage sign convention (same as 2x2): dp > 0 → heat bottom arm
    def split_v(dp, v):
        """(v_top, v_bot) given phase shift sign and magnitude voltage."""
        vf = float(v)
        return (0.0 if dp >= 0 else vf), (vf if dp >= 0 else 0.0)

    v12_top,  v12_bot  = split_v(dp_12,  v_12)
    v23_top,  v23_bot  = split_v(dp_23,  v_23)
    v34_top,  v34_bot  = split_v(dp_34,  v_34)
    v12b_top, v12b_bot = split_v(dp_12b, v_12b)
    v23b_top, v23b_bot = split_v(dp_23b, v_23b)
    v34b_top, v34b_bot = split_v(dp_34b, v_34b)

    b = [complex(input_vec[i]) for i in range(4)]

    testbench = i3.ConnectComponents(
        name=f"td4_tb_{uid}",
        child_cells={
            "mesh":       mesh,
            "src1":       _opt_excitation(b[0]),
            "src2":       _opt_excitation(b[1]),
            "src3":       _opt_excitation(b[2]),
            "src4":       _opt_excitation(b[3]),
            # MZI 12 heaters
            "v12_top_p":  _elec_excitation(v12_top),
            "v12_top_n":  _elec_excitation(0.0),
            "v12_bot_p":  _elec_excitation(v12_bot),
            "v12_bot_n":  _elec_excitation(0.0),
            # MZI 23 heaters
            "v23_top_p":  _elec_excitation(v23_top),
            "v23_top_n":  _elec_excitation(0.0),
            "v23_bot_p":  _elec_excitation(v23_bot),
            "v23_bot_n":  _elec_excitation(0.0),
            # MZI 34 heaters
            "v34_top_p":  _elec_excitation(v34_top),
            "v34_top_n":  _elec_excitation(0.0),
            "v34_bot_p":  _elec_excitation(v34_bot),
            "v34_bot_n":  _elec_excitation(0.0),
            # MZI 12b heaters
            "v12b_top_p": _elec_excitation(v12b_top),
            "v12b_top_n": _elec_excitation(0.0),
            "v12b_bot_p": _elec_excitation(v12b_bot),
            "v12b_bot_n": _elec_excitation(0.0),
            # MZI 23b heaters
            "v23b_top_p": _elec_excitation(v23b_top),
            "v23b_top_n": _elec_excitation(0.0),
            "v23b_bot_p": _elec_excitation(v23b_bot),
            "v23b_bot_n": _elec_excitation(0.0),
            # MZI 34b heaters
            "v34b_top_p": _elec_excitation(v34b_top),
            "v34b_top_n": _elec_excitation(0.0),
            "v34b_bot_p": _elec_excitation(v34b_bot),
            "v34b_bot_n": _elec_excitation(0.0),
            # Output probes
            "probe1": i3.Probe(port_domain=i3.OpticalDomain),
            "probe2": i3.Probe(port_domain=i3.OpticalDomain),
            "probe3": i3.Probe(port_domain=i3.OpticalDomain),
            "probe4": i3.Probe(port_domain=i3.OpticalDomain),
        },
        links=[
            ("src1:out",      "mesh:in1"),
            ("src2:out",      "mesh:in2"),
            ("src3:out",      "mesh:in3"),
            ("src4:out",      "mesh:in4"),
            # MZI 12 electrical
            ("v12_top_p:out",  "mesh:elec_12_top_1"),
            ("v12_top_n:out",  "mesh:elec_12_top_2"),
            ("v12_bot_p:out",  "mesh:elec_12_bot_1"),
            ("v12_bot_n:out",  "mesh:elec_12_bot_2"),
            # MZI 23 electrical
            ("v23_top_p:out",  "mesh:elec_23_top_1"),
            ("v23_top_n:out",  "mesh:elec_23_top_2"),
            ("v23_bot_p:out",  "mesh:elec_23_bot_1"),
            ("v23_bot_n:out",  "mesh:elec_23_bot_2"),
            # MZI 34 electrical
            ("v34_top_p:out",  "mesh:elec_34_top_1"),
            ("v34_top_n:out",  "mesh:elec_34_top_2"),
            ("v34_bot_p:out",  "mesh:elec_34_bot_1"),
            ("v34_bot_n:out",  "mesh:elec_34_bot_2"),
            # MZI 12b electrical
            ("v12b_top_p:out", "mesh:elec_12b_top_1"),
            ("v12b_top_n:out", "mesh:elec_12b_top_2"),
            ("v12b_bot_p:out", "mesh:elec_12b_bot_1"),
            ("v12b_bot_n:out", "mesh:elec_12b_bot_2"),
            # MZI 23b electrical
            ("v23b_top_p:out", "mesh:elec_23b_top_1"),
            ("v23b_top_n:out", "mesh:elec_23b_top_2"),
            ("v23b_bot_p:out", "mesh:elec_23b_bot_1"),
            ("v23b_bot_n:out", "mesh:elec_23b_bot_2"),
            # MZI 34b electrical
            ("v34b_top_p:out", "mesh:elec_34b_top_1"),
            ("v34b_top_n:out", "mesh:elec_34b_top_2"),
            ("v34b_bot_p:out", "mesh:elec_34b_bot_1"),
            ("v34b_bot_n:out", "mesh:elec_34b_bot_2"),
            # Probes
            ("mesh:out1", "probe1:in"),
            ("mesh:out2", "probe2:in"),
            ("mesh:out3", "probe3:in"),
            ("mesh:out4", "probe4:in"),
        ],
    )

    with _silence_caphe():
        result = testbench.CircuitModel().get_time_response(
            t0=0.0, dt=dt, t1=t1,
            center_wavelength=float(wavelength),
            validate_netlist=False,
            verbose=False,
        )

    return np.array([
        complex(result["probe1"][-1]),
        complex(result["probe2"][-1]),
        complex(result["probe3"][-1]),
        complex(result["probe4"][-1]),
    ], dtype=complex)


def measure_td_smatrix_4x4(
    couplers: list[float],
    dphis: list[float],
    voltages: list[float],
    *,
    arm_length: float = 120.0,
) -> np.ndarray:
    """
    Probe the actual 4×4 Caphe S-matrix by injecting the 4 standard basis vectors.
    Returns a 4×4 complex array (columns = responses to each unit input).
    """
    S = np.empty((4, 4), dtype=complex)
    for j in range(4):
        e_j = np.zeros(4, dtype=complex)
        e_j[j] = 1.0 + 0j
        col = run_mesh4x4_time_response(couplers, dphis, voltages, e_j,
                                        arm_length=arm_length)
        S[:, j] = col
    return S


# ---------------------------------------------------------------------------
# Routing phase correction for 4×4 mesh
# ---------------------------------------------------------------------------

def calibrate_routing_correction_4x4(
    couplers: list[float],
    dphis: list[float],
    voltages: list[float],
    target: np.ndarray,
    *,
    arm_length: float = 120.0,
) -> tuple[np.ndarray, complex, float]:
    """
    Measure S_caphe for the programmed mesh and find g such that
    g * (D_out @ S_caphe @ D_in) ≈ target, where D_out, D_in are diagonal
    phase matrices calibrated at zero heaters.

    For simplicity we first try:
      1. No correction:        g * S_caphe ≈ target
      2. Pd correction:        g * (Pd4 @ S_caphe @ Pd4) ≈ target
    and return the best-fitting variant along with the corrected S and fit error.

    In a full implementation, a per-layer diagonal phase calibration can replace
    the Pd4 heuristic.
    """
    Pd4 = np.diag([1.0, -1.0, 1.0, -1.0]).astype(complex)

    S_caphe = measure_td_smatrix_4x4(couplers, dphis, voltages, arm_length=arm_length)

    # Variant 1: no correction
    g1 = fit_complex_gain(S_caphe, target)
    gS1 = np.array([[complex(g1) * _c(S_caphe[i,j]) for j in range(4)] for i in range(4)])
    err1 = frobenius_err(gS1, target)

    # Variant 2: Pd4 correction (generalised P_diff for 4 modes)
    S_pd = np.array([[_c(S_caphe[i,j]) * (1.0 if (i+j)%2==0 else -1.0)
                      for j in range(4)] for i in range(4)], dtype=complex)
    g2 = fit_complex_gain(S_pd, target)
    gS2 = np.array([[complex(g2) * _c(S_pd[i,j]) for j in range(4)] for i in range(4)])
    err2 = frobenius_err(gS2, target)

    if err1 <= err2:
        return S_caphe, g1, err1
    else:
        return S_pd, g2, err2


# ---------------------------------------------------------------------------
# Sigma scaler — 4 channels
# ---------------------------------------------------------------------------

class SigmaScaler4:
    """Apply 4 independent amplitude scale factors (VOA-style). No matmul."""
    def __init__(self, sigma_vals: np.ndarray):
        self._s = [float(sigma_vals[i]) for i in range(4)]

    def apply(self, vec: np.ndarray) -> np.ndarray:
        out = np.empty(4, dtype=complex)
        for i in range(4):
            out[i] = self._s[i] * complex(vec[i])
        return out


# ---------------------------------------------------------------------------
# Operator: wraps a programmed 4×4 mesh
# ---------------------------------------------------------------------------

class OpticalMesh4x4Operator:
    """
    Injects a 4-element field into ProgrammableMesh4x4 via Caphe get_time_response
    and returns the phase-corrected output.

    routing_pd: if True, applies Pd4 = diag(1,−1,1,−1) to input and output,
                correcting the generalised P_diff routing phase.
    """
    def __init__(
        self,
        couplers: list[float],
        dphis: list[float],
        voltages: list[float],
        g: complex,
        label: str = "",
        routing_pd: bool = False,
        arm_length: float = 120.0,
    ):
        self._couplers    = list(couplers)
        self._dphis       = list(dphis)
        self._voltages    = list(voltages)
        self._g           = complex(g)
        self.label        = label
        self._routing_pd  = routing_pd
        self._arm_length  = arm_length

    def apply(self, vec: np.ndarray) -> np.ndarray:
        in_vec = np.asarray(vec, dtype=complex)
        if self._routing_pd:
            # Pd4 @ in_vec: negate elements 1 and 3 (scalar ops only)
            in_vec = np.array([
                complex(in_vec[0]),
                -complex(in_vec[1]),
                complex(in_vec[2]),
                -complex(in_vec[3]),
            ], dtype=complex)

        raw = run_mesh4x4_time_response(
            self._couplers, self._dphis, self._voltages, in_vec,
            arm_length=self._arm_length,
        )

        if self._routing_pd:
            raw = np.array([
                complex(raw[0]),
                -complex(raw[1]),
                complex(raw[2]),
                -complex(raw[3]),
            ], dtype=complex)

        out = np.empty(4, dtype=complex)
        for i in range(4):
            out[i] = self._g * complex(raw[i])
        return out

    def __repr__(self):
        return (
            f"OpticalMesh4x4Operator(label={self.label!r}, "
            f"couplers={[round(c,1) for c in self._couplers]}um, "
            f"v={[round(v,2) for v in self._voltages]}V, "
            f"routing_pd={self._routing_pd})"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

MZI_NAMES = ["12", "23", "34", "12b", "23b", "34b"]


def main() -> int:
    export_env = os.path.join(
        os.path.expanduser("~"),
        "luceda/libraries/si_fab_luceda_2026.03.5/ipkiss",
    )
    if export_env not in sys.path:
        sys.path.insert(0, export_env)

    # ------------------------------------------------------------------
    # User inputs
    # ------------------------------------------------------------------
    A_user = np.array([
        [1.0, 2.0, 0.5, 1.5],
        [3.0, 4.0, 1.0, 2.0],
        [0.5, 1.0, 2.0, 0.5],
        [1.5, 2.0, 0.5, 3.0],
    ], dtype=float)

    B_user = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [2.0, 1.0, 4.0, 3.0],
        [4.0, 3.0, 2.0, 1.0],
    ], dtype=float)

    C_target = A_user @ B_user   # software reference (not used in compute path)

    print("=== SVD-based optical 4×4 matmul (PPC time-domain simulation) ===\n")
    print_matrix("Target A (4×4)", A_user)
    print_matrix("Input B (4×4)", B_user)
    print_matrix("Expected C = A @ B (software reference)", C_target)

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    print("\n--- [Calibration 1/2] DC coupling table ---")
    dc_table = build_dc_table()
    print(f"  Scanned {len(dc_table)} coupler lengths")

    print("\n--- [Calibration 2/2] Heater phase table (static, for optimizer) ---")
    heater_table = build_heater_table()
    print(f"  Scanned {len(heater_table)} voltages")
    for v in [0, 1, 2, 3, 4, 5]:
        vf = float(v)
        if vf in heater_table:
            dp = heater_table[vf]
            print(f"  v={v} V: Δφ={dp:.4f} rad ({dp*180/np.pi:.1f} deg)")

    # ------------------------------------------------------------------
    # SVD decomposition
    # ------------------------------------------------------------------
    U, sigma_vals, VT = np.linalg.svd(A_user)
    print("\n--- SVD decomposition of A ---")
    print_matrix("U  (programs mesh 2)", U)
    print(f"\nSigma = {sigma_vals}")
    print_matrix("V^T  (programs mesh 1)", VT)

    # Routing-corrected optimizer targets (same P_diff principle as 2x2)
    Pd4 = np.diag([1.0, -1.0, 1.0, -1.0])
    VT_opt = Pd4 @ VT @ Pd4
    U_opt  = Pd4 @ U  @ Pd4

    # ------------------------------------------------------------------
    # Fit Mesh 1 (V^T)
    # ------------------------------------------------------------------
    print("\n--- Fitting mesh 1 (V^T) --- (this may take 1-2 minutes)")
    c1, dp1, v1, g1, S1_prog, err1 = tune_analytic_4x4(
        VT_opt, dc_table, heater_table, n_starts=60, label="mesh1"
    )
    print(f"  Analytical fit error = {err1:.6f}")
    for i, name in enumerate(MZI_NAMES):
        print(f"  MZI-{name}: coupler_L={c1[i]:.2f} um  Δφ={dp1[i]:.4f} rad  v={v1[i]:.3f} V")

    print("  Calibrating Caphe S-matrix for mesh 1 (4 TD probes) ...")
    S1_caphe, g1_caphe, caphe_err1 = calibrate_routing_correction_4x4(
        c1, dp1, v1, VT
    )
    print(f"  Caphe gain g1: |g1|={abs(g1_caphe):.6f}  ∠g1={float(np.angle(g1_caphe))*180/np.pi:.2f}°")
    print(f"  Caphe fit error ||g1·S1 - V^T||_F = {caphe_err1:.6f}")
    routing_pd1 = caphe_err1 > 0.1   # use Pd correction if raw fit is poor
    print(f"  routing_pd for mesh 1 = {routing_pd1}")

    # ------------------------------------------------------------------
    # Fit Mesh 2 (U)
    # ------------------------------------------------------------------
    print("\n--- Fitting mesh 2 (U) --- (this may take 1-2 minutes)")
    c2, dp2, v2, g2, S2_prog, err2 = tune_analytic_4x4(
        U_opt, dc_table, heater_table, n_starts=60, label="mesh2"
    )
    print(f"  Analytical fit error = {err2:.6f}")
    for i, name in enumerate(MZI_NAMES):
        print(f"  MZI-{name}: coupler_L={c2[i]:.2f} um  Δφ={dp2[i]:.4f} rad  v={v2[i]:.3f} V")

    print("  Calibrating Caphe S-matrix for mesh 2 (4 TD probes) ...")
    S2_caphe, g2_caphe, caphe_err2 = calibrate_routing_correction_4x4(
        c2, dp2, v2, U
    )
    print(f"  Caphe gain g2: |g2|={abs(g2_caphe):.6f}  ∠g2={float(np.angle(g2_caphe))*180/np.pi:.2f}°")
    print(f"  Caphe fit error ||g2·S2 - U||_F = {caphe_err2:.6f}")
    routing_pd2 = caphe_err2 > 0.1
    print(f"  routing_pd for mesh 2 = {routing_pd2}")

    print(f"\n  Combined Caphe mesh fit error = {(caphe_err1**2 + caphe_err2**2)**0.5:.6f}")

    # ------------------------------------------------------------------
    # PPC time-domain matmul
    # ------------------------------------------------------------------
    print("\n" + "=" * 64)
    print("=== PPC OPTICAL 4×4 MATMUL  (Caphe get_time_response) ===")
    print("=" * 64)
    print("  Pipeline:  B[:,j]  →  [Caphe: V^T mesh]  →  [Sigma: 4-ch scale]")
    print("                     →  [Caphe: U mesh]  →  C[:,j]")

    mesh_vt = OpticalMesh4x4Operator(c1, dp1, v1, g1_caphe,
                                     label="Mesh-1 (V^T)", routing_pd=routing_pd1)
    sigma   = SigmaScaler4(sigma_vals)
    mesh_u  = OpticalMesh4x4Operator(c2, dp2, v2, g2_caphe,
                                     label="Mesh-2 (U)",   routing_pd=routing_pd2)

    print(f"\n  {mesh_vt}")
    print(f"  SigmaScaler4(vals={sigma_vals.round(4)})")
    print(f"  {mesh_u}")

    print("\n  Running Caphe time-domain simulation for each column of B ...")
    C = np.empty((4, 4), dtype=complex)
    for j in range(4):
        after_vt    = mesh_vt.apply(B_user[:, j].astype(complex))
        after_sigma = sigma.apply(after_vt)
        C[:, j]     = mesh_u.apply(after_sigma)

    print("\n=== RESULT: C = A @ B ===")
    print_matrix("C  [Caphe get_time_response — no user-level matrix multiply]", C.real)
    print_matrix("Expected C = A @ B (software reference)", C_target)

    # Per-element error
    print("\nPer-element relative errors:")
    max_rel = 0.0
    for i in range(4):
        for j in range(4):
            exp = float(C_target[i, j])
            got = float(C.real[i, j])
            rel = abs(got - exp) / (abs(exp) + 1e-9) * 100
            max_rel = max(max_rel, rel)
            print(f"  C[{i},{j}]: expected={exp:.3f}  got={got:.3f}  err={rel:.2f}%")
    print(f"\nMax relative error: {max_rel:.2f}%")

    print(
        "\nTo program the physical chip:\n"
        f"  Mesh 1 (V^T): couplers={[round(x,1) for x in c1]} um\n"
        f"                heaters={[round(x,3) for x in v1]} V\n"
        f"  Mesh 2 (U):   couplers={[round(x,1) for x in c2]} um\n"
        f"                heaters={[round(x,3) for x in v2]} V"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
