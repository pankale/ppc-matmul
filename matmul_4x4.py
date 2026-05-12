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
import json
import os
import sys
import itertools

import numpy as np

try:
    from scipy.optimize import minimize, differential_evolution
except ImportError as e:
    raise SystemExit("This script requires scipy.") from e

# Use numpy matrix multiply internally in the analytical cascade — it is only
# used inside the optimizer (not in the Caphe compute path) and is safe here.
_np_matmul = np.matmul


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
# Disk cache helpers  (saves re-running the three calibration steps on re-run)
# ---------------------------------------------------------------------------

_CACHE_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".matmul_cache")
_CACHE_FILE = os.path.join(_CACHE_DIR, "calibration_v1.json")


def _load_calibration_cache() -> dict | None:
    """Return parsed JSON cache, or None if it doesn't exist / is corrupt."""
    try:
        with open(_CACHE_FILE) as f:
            return json.load(f)
    except Exception:
        return None


def _save_calibration_cache(
    dc_table: dict,
    heater_table: dict,
    routing_phases_ref: list,
    arm_length: float,
) -> None:
    os.makedirs(_CACHE_DIR, exist_ok=True)
    payload = {
        "arm_length":         arm_length,
        "dc_table":           {str(k): list(v) for k, v in dc_table.items()},
        "heater_table":       {str(k): v       for k, v in heater_table.items()},
        "routing_phases_ref": list(routing_phases_ref),
    }
    with open(_CACHE_FILE, "w") as f:
        json.dump(payload, f, indent=2)


def _decode_calibration_cache(data: dict) -> tuple[dict, dict, list]:
    dc_table     = {float(k): (float(v[0]), float(v[1])) for k, v in data["dc_table"].items()}
    heater_table = {float(k): float(v)                    for k, v in data["heater_table"].items()}
    routing_ref  = [float(x) for x in data["routing_phases_ref"]]
    return dc_table, heater_table, routing_ref


# ---------------------------------------------------------------------------
# Calibration: DC coupling table
# ---------------------------------------------------------------------------

def build_dc_table(
    lengths: list[float] | None = None,
) -> dict[float, tuple[float, float]]:
    """
    {coupler_straight [µm]: (t_signed, k_imag)} from the Caphe S-matrix.

    t_signed — real part of S["out1","in1"]; can be negative past the first
               coupling maximum (the coupler completes more than a half cycle).
    k_imag   — imaginary part of S["out2","in1"]; also signed.

    The MZI off-diagonal element is t_signed × k_imag × i × (1+e^{iφ}),
    so both signs must be preserved to get the correct interference pattern
    in cascades of multiple MZIs.
    """
    from si_fab import all as pdk
    if lengths is None:
        lengths = [float(i) for i in range(1, 71)]  # 1..70 µm for wider coupling coverage
    table: dict[float, tuple[float, float]] = {}
    for sl in lengths:
        dc = pdk.SiDirectionalCouplerS(straight_length=sl)
        with _silence_caphe():
            S = dc.CircuitModel().get_smatrix(
                wavelengths=np.array([1.55]), validate_netlist=False, verbose=False
            )
        t_c = complex(S["out1", "in1"][0])
        k_c = complex(S["out2", "in1"][0])
        # t_c is real (0 imaginary part); k_c is imaginary (0 real part) for a
        # lossless symmetric coupler — store the signed scalar values.
        table[sl] = (float(t_c.real), float(k_c.imag))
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


def mzi_smatrix_analytic(t_signed: float, k_imag: float, delta_phi: float) -> np.ndarray:
    """2×2 S-matrix of a symmetric MZI — top arm heated by delta_phi [rad].

    The directional coupler S-matrix is  [[t_c, ik_r], [ik_r, t_c]]  where
    t_c  = t_signed  (real, possibly negative past the first coupling maximum)
    ik_r = i*k_imag  (k_imag is the imaginary part of S[out2,in1])

    Full derivation (top arm heated):
      T[0,0] = t_c² + (ik_r)² e^{iφ}   = t_signed² - k_imag² × e^{iφ}
      T[0,1] = t_c  ×  ik_r × (1+e^{iφ}) = i × t_signed × k_imag × (1+e^{iφ})
      T[1,1] = (ik_r)² + t_c² e^{iφ}   = -k_imag² + t_signed² × e^{iφ}
    """
    ephi = complex(np.exp(1j * delta_phi))
    T = np.empty((2, 2), dtype=complex)
    T[0, 0] = t_signed * t_signed - k_imag * k_imag * ephi
    T[0, 1] = 1j * t_signed * k_imag * (1.0 + ephi)   # uses SIGNED product
    T[1, 0] = T[0, 1]
    T[1, 1] = -k_imag * k_imag + t_signed * t_signed * ephi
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
    routing_phases: list[float] | None = None,
) -> np.ndarray:
    """
    Compute 4×4 S-matrix for the Clements mesh analytically.

    Args:
        couplers: list of 6 coupler straight_lengths [um], one per MZI in order:
                  [sl_12, sl_23, sl_34, sl_12b, sl_23b, sl_34b]
        dphis:    list of 6 phase shifts [rad], same order
        dc_table: {straight_length: (t, kappa)} calibration
        routing_phases: optional list of 10 inter-column routing phases [rad].
            These represent phase accumulated by each optical mode on the routing
            waveguides *between* the MZI layers (Manhattan-routed S-bends in layout).

            Layout:  in → [col0: MZI_12, MZI_34] → D1 → [col1: MZI_23]
                         → D2 → [col2: MZI_12b, MZI_34b] → D3 → [col3: MZI_23b] → out

            routing_phases[0:4]   = D1 phases for modes [0,1,2,3] after col0
            routing_phases[4:6]   = D2 phases for modes [1,2]   after col1
                                    (modes 0,3 bypass col1, their phase is in D1)
            routing_phases[6:10]  = D3 phases for modes [0,1,2,3] after col2

    Clements layer order (matches ProgrammableMesh4x4 topology):
        Layer 1: T_12  (modes 0,1),  T_34  (modes 2,3)
        Layer 2: T_23  (modes 1,2)
        Layer 3: T_12b (modes 0,1),  T_34b (modes 2,3)
        Layer 4: T_23b (modes 1,2)
    """
    sls      = np.array(sorted(dc_table.keys()), dtype=float)
    ts_sign  = np.array([dc_table[s][0] for s in sls], dtype=float)   # signed t
    ks_imag  = np.array([dc_table[s][1] for s in sls], dtype=float)   # signed k_imag

    def get_tk(sl: float) -> tuple[float, float]:
        """Return (t_signed, k_imag) by linear interpolation of signed values."""
        return float(np.interp(sl, sls, ts_sign)), float(np.interp(sl, sls, ks_imag))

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

    # --- Column 0: MZI_12 and MZI_34 in parallel ---
    col0 = _np_matmul(M_34, M_12)  # M_12 and M_34 commute (disjoint mode pairs)

    # --- Optional: routing phase D1 after col0 (before col1 / bypass) ---
    if routing_phases is not None:
        d1 = np.diag(np.exp(1j * np.asarray(routing_phases[0:4], dtype=float)))
        col0 = _np_matmul(d1, col0)

    # --- Column 1: MZI_23 ---
    col1 = _np_matmul(M_23, col0)

    # --- Optional: routing phase D2 after col1 (modes 1,2 only; modes 0,3 bypass) ---
    if routing_phases is not None:
        d2 = np.eye(4, dtype=complex)
        d2[1, 1] = np.exp(1j * float(routing_phases[4]))
        d2[2, 2] = np.exp(1j * float(routing_phases[5]))
        col1 = _np_matmul(d2, col1)

    # --- Column 2: MZI_12b and MZI_34b in parallel ---
    col2 = _np_matmul(_np_matmul(M_34b, M_12b), col1)

    # --- Optional: routing phase D3 after col2 (before col3 / output) ---
    if routing_phases is not None:
        d3 = np.diag(np.exp(1j * np.asarray(routing_phases[6:10], dtype=float)))
        col2 = _np_matmul(d3, col2)

    # --- Column 3: MZI_23b ---
    return _np_matmul(M_23b, col2)


# ---------------------------------------------------------------------------
# Routing phase calibration
# ---------------------------------------------------------------------------

def calibrate_routing_phases(
    dc_table: dict[float, tuple[float, float]],
    *,
    arm_length: float = 120.0,
    ref_couplers: list[float] | None = None,
    label: str = "",
) -> list[float]:
    """
    Calibrate 10 inter-column routing phases for the 4×4 Clements mesh.

    The routing phases are set by the connecting waveguide geometry between MZI
    columns.  They DEPEND on the MZI footprint (which changes with coupler_straight),
    so they must be re-calibrated whenever the coupler lengths change significantly.

    Procedure:
      1. Measure the Caphe S-matrix at the given coupler lengths with V=0 for all
         heaters (4 TD probes).
      2. Fit 10 routing phases [D1(4), D2(2), D3(4)] by minimising
         ||cascade_analytic(ref, 0V, routing) − S_caphe_ref||_F using DE + polish.

    Args:
        dc_table:     coupler calibration table
        arm_length:   heater arm length [µm]
        ref_couplers: list of 6 coupler_straight values [µm] at which to calibrate;
                      defaults to [10.0]*6 for an initial generic calibration.
        label:        short label for progress prints

    Returns:
        routing_phases: list of 10 floats [rad]
            [0:4]  = D1 – after col0 (all 4 modes)
            [4:6]  = D2 – after col1 (modes 1,2 only)
            [6:10] = D3 – after col2 (all 4 modes)
    """
    if ref_couplers is None:
        ref_couplers = [10.0] * 6
    ref_dphis    = [0.0] * 6
    ref_voltages = [0.0] * 6
    tag = f"[{label}] " if label else ""

    print(f"  {tag}[routing-cal] Measuring Caphe S-matrix at V=0 (4 TD probes)...", flush=True)
    S_ref_caphe = measure_td_smatrix_4x4(ref_couplers, ref_dphis, ref_voltages,
                                          arm_length=arm_length)

    def objective(rp: np.ndarray) -> float:
        S_a = clements_cascade_analytic(ref_couplers, ref_dphis, dc_table,
                                        routing_phases=list(rp))
        return frobenius_err(S_a, S_ref_caphe)

    bounds = [(-np.pi, np.pi)] * 10
    best_de = None
    for _seed in [42, 7, 13, 99]:
        _r = differential_evolution(
            objective, bounds, seed=_seed,
            popsize=10, maxiter=150, tol=1e-12,
            mutation=(0.5, 1.5), recombination=0.9, polish=False,
        )
        if best_de is None or _r.fun < best_de.fun:
            best_de = _r
        if best_de.fun < 0.005:
            break
    pol = minimize(objective, best_de.x, method="L-BFGS-B", bounds=bounds,
                   options={"maxfun": 10000, "ftol": 1e-15})
    rp_best = pol.x if pol.fun < best_de.fun else best_de.x

    err_before = frobenius_err(
        clements_cascade_analytic(ref_couplers, ref_dphis, dc_table), S_ref_caphe
    )
    err_after  = objective(rp_best)
    print(f"  {tag}[routing-cal] Frobenius error: {err_before:.4f} → {err_after:.4f}")
    return list(rp_best)


# ---------------------------------------------------------------------------
# Fitting helpers
# ---------------------------------------------------------------------------

def fit_complex_gain(S: np.ndarray, A_target: np.ndarray) -> complex:
    """Optimal g minimising ||g*S - A_target||_F."""
    s_flat = S.ravel()
    a_flat = A_target.ravel()
    num = complex(np.dot(s_flat.conj(), a_flat))
    den = complex(np.dot(s_flat.conj(), s_flat))
    return complex(num / (den + 1e-15))


def frobenius_err(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(A - B, "fro"))


def dphi_to_v_lookup(dphi: float, heater_table: dict[float, float]) -> float:
    """Return heater voltage [V] for a given phase shift [rad].

    Phase shifts are always non-negative (top arm heated).  Values above the
    table maximum (≈ 7.85 rad = 2.5 π) are clamped to avoid extrapolation.
    """
    vs = np.array(sorted(heater_table.keys()), dtype=float)
    ps = np.array([heater_table[v] for v in vs], dtype=float)
    dphi_clamped = float(np.clip(float(dphi), 0.0, float(ps.max())))
    return float(np.interp(dphi_clamped, ps, vs))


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
    label: str = "",
    routing_phases: list[float] | None = None,
    n_de_seeds: int = 7,
    x0_init: np.ndarray | None = None,
    fixed_couplers: list[float] | None = None,
) -> tuple[list[float], list[float], list[float], list[float], complex, np.ndarray, float]:
    """
    Find Clements mesh parameters so that the 6-MZI cascade ≈ A_target.

    Parameters (16 total for full search, 10 for phase-only refinement):
      Full mode (fixed_couplers=None):
        x[0..5]   — 6 coupler_straight values [µm]
        x[6..11]  — 6 heater phase shifts [rad]
        x[12..15] — 4 output diagonal phase shifts [rad]

      Phase-only mode (fixed_couplers provided):
        x[0..5]   — 6 heater phase shifts [rad]  (couplers fixed)
        x[6..9]   — 4 output diagonal phase shifts [rad]

    Strategy:
      1. differential_evolution — global search.
      2. L-BFGS-B polish from the DE best.

    Returns:
        couplers      — list of 6 coupler_straight values [µm]
        dphis         — list of 6 heater phase shifts [rad]
        voltages      — list of 6 heater voltages [V]
        out_phases    — list of 4 output diagonal phases [rad]
        g             — fitted complex gain
        S_prog        — g * D @ S_analytic  (4×4, D = diag output phases)
        fit_error     — ||g*D*S - A_target||_F
    """
    sls = np.array(sorted(dc_table.keys()), dtype=float)
    sl_min, sl_max = float(sls.min()), float(sls.max())

    phase_only = fixed_couplers is not None

    if phase_only:
        # 10-parameter search: only phases (couplers are fixed)
        bounds = ([(0.0, 2 * np.pi)] * 6 + [(-np.pi, np.pi)] * 4)

        def objective(x: np.ndarray) -> float:
            S = clements_cascade_analytic(fixed_couplers, list(x[:6]), dc_table,
                                          routing_phases=routing_phases)
            D = np.diag(np.exp(1j * x[6:10]))
            DS = _np_matmul(D, S)
            g = fit_complex_gain(DS, A_target)
            return frobenius_err(g * DS, A_target)
    else:
        # 16-parameter full search: couplers + phases
        bounds = ([(sl_min, sl_max)] * 6
                  + [(0.0, 2 * np.pi)] * 6
                  + [(-np.pi, np.pi)] * 4)

        def objective(x: np.ndarray) -> float:
            S = clements_cascade_analytic(list(x[:6]), list(x[6:12]), dc_table,
                                          routing_phases=routing_phases)
            D = np.diag(np.exp(1j * x[12:16]))
            DS = _np_matmul(D, S)
            g = fit_complex_gain(DS, A_target)
            return frobenius_err(g * DS, A_target)

    n_params = 10 if phase_only else 16

    if x0_init is not None:
        # --- Local-only mode: skip DE, run L-BFGS-B from provided starting point ---
        if label:
            print(f"  [{label}] L-BFGS-B local refinement ({n_params} params) ...",
                  end="\r", flush=True)
        pol = minimize(
            objective, x0_init, method="L-BFGS-B", bounds=bounds,
            options={"maxfun": 20000, "ftol": 1e-15},
        )
        best_x = pol.x
        print()
    else:
        # --- Global mode: differential evolution (multi-seed) + L-BFGS-B polish ---
        _de_seeds = [42, 7, 13, 99, 0, 17, 31][:n_de_seeds]
        best_de = None
        for _seed in _de_seeds:
            if label:
                print(
                    f"  [{label}] DE seed={_seed} ({n_params} params) ...",
                    end="\r", flush=True,
                )
            _r = differential_evolution(
                objective,
                bounds,
                seed=_seed,
                popsize=15,
                maxiter=600,
                tol=1e-12,
                mutation=(0.5, 1.5),
                recombination=0.9,
                polish=False,
            )
            if best_de is None or _r.fun < best_de.fun:
                best_de = _r
            if best_de.fun < 0.015:
                break
        de_result = best_de

        if label:
            print(f"  [{label}] L-BFGS-B polish ...                    ", end="\r", flush=True)
        pol = minimize(
            objective, de_result.x, method="L-BFGS-B", bounds=bounds,
            options={"maxfun": 10000, "ftol": 1e-15},
        )
        best_x = pol.x if pol.fun < de_result.fun else de_result.x
        print()

    if phase_only:
        couplers   = list(fixed_couplers)
        dphis      = [float(best_x[i])     for i in range(6)]
        out_phases = [float(best_x[6 + i]) for i in range(4)]
    else:
        couplers   = [float(best_x[i])      for i in range(6)]
        dphis      = [float(best_x[6 + i])  for i in range(6)]
        out_phases = [float(best_x[12 + i]) for i in range(4)]

    voltages = [dphi_to_v_lookup(dp, heater_table) for dp in dphis]

    S = clements_cascade_analytic(couplers, dphis, dc_table,
                                   routing_phases=routing_phases)
    D = np.diag(np.exp(1j * np.array(out_phases)))
    DS = _np_matmul(D, S)
    g = fit_complex_gain(DS, A_target)
    gDS = g * DS
    err = frobenius_err(gDS, A_target)
    return couplers, dphis, voltages, out_phases, g, gDS, err


# ---------------------------------------------------------------------------
# Time-domain simulation helpers (Caphe get_time_response)
# ---------------------------------------------------------------------------

_uid_counter = itertools.count()


def _opt_excitation(amplitude: complex):
    """CW optical FunctionExcitation."""
    from ipkiss3 import all as i3
    a = complex(amplitude)
    return i3.FunctionExcitation(
        port_domain=i3.OpticalDomain,
        excitation_function=(lambda t, _a=a: _a),
    )


def _elec_excitation(voltage: float):
    """DC electrical FunctionExcitation."""
    from ipkiss3 import all as i3
    v = float(voltage)
    return i3.FunctionExcitation(
        port_domain=i3.ElectricalDomain,
        excitation_function=(lambda t, _v=v: _v),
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

    # The analytical MZI model T[0,0] = t²-κ²·e^{iφ} describes the case
    # where the TOP arm (in2 path = arm_top) is heated by φ.  Always drive
    # arm_top so that the physical Caphe circuit matches the model exactly.
    def split_v(dp, v):
        """(v_top, v_bot): heat the TOP arm (arm_top carries in2/mode-1 signal)."""
        return float(v), 0.0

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

def find_full_diagonal_routing_correction(
    S_caphe: np.ndarray,
    S_analytic: np.ndarray,
    target: np.ndarray,
    out_phases: list[float] | None = None,
) -> tuple[complex, float, np.ndarray, np.ndarray]:
    """
    Find D_out = diag(exp(iθ_out)), D_in = diag(exp(iθ_in)), and global gain g
    such that  g * D_out @ S_caphe @ D_in^{-1} ≈ target.

    The routing phases θ_out / θ_in are extracted ANALYTICALLY from the ratio
    of S_caphe to S_analytic (the model prediction at the same parameters):

        S_caphe[i,j]     = D_out_route[i,i] * S_analytic[i,j] * D_in_route[j,j]
        θ_out[i] − θ_in[j] = angle(S_caphe[i,j]) − angle(S_analytic[i,j])

    This is a rank-7 overdetermined linear system (8 unknowns, 16 equations,
    gauge fix θ_in[0]=0), solved by weighted least squares.  It gives the
    exact routing phases without any gradient-based search.

    A final L-BFGS-B polish refines against `target` directly.

    Returns: (g, fit_error, thetas_out, thetas_in)
    """
    N = S_caphe.shape[0]

    # ---------------------------------------------------------------------------
    # Stage 1: Analytical routing phase extraction
    # ---------------------------------------------------------------------------
    # Only use elements where |S_analytic| is large enough to give reliable angle
    threshold = 0.05
    rows, cols_idx, phase_diffs = [], [], []
    for i in range(N):
        for j in range(N):
            if abs(S_analytic[i, j]) > threshold:
                vec = np.zeros(2 * N)
                vec[i]     = 1.0   # θ_out[i]
                vec[N + j] = -1.0  # -θ_in[j]
                rows.append(vec)
                diff = float(np.angle(S_caphe[i, j])) - float(np.angle(S_analytic[i, j]))
                phase_diffs.append(diff)
    # Gauge fix: θ_in[0] = 0
    gauge = np.zeros(2 * N); gauge[N] = 1.0
    rows.append(gauge); phase_diffs.append(0.0)

    A_mat = np.array(rows, dtype=float)
    b_vec = np.array(phase_diffs, dtype=float)
    x_ls, _, _, _ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
    th_out_0 = x_ls[:N]
    th_in_0  = x_ls[N:]

    # ---------------------------------------------------------------------------
    # Stage 2: L-BFGS-B polish directly against `target`
    # ---------------------------------------------------------------------------
    def objective(x: np.ndarray) -> float:
        D_out  = np.diag(np.exp(1j * x[:N]))
        D_in   = np.diag(np.exp(-1j * x[N:]))
        S_corr = _np_matmul(_np_matmul(D_out, S_caphe), D_in)
        return frobenius_err(fit_complex_gain(S_corr, target) * S_corr, target)

    # Incorporate the analytical output phases into the D_out initialisation:
    # the calibration targets `target` (= U or V^T), but the circuit S-matrix
    # (S_analytic) was optimised to D_op^{-1} @ target (the output phases are
    # NOT physically applied). Adding op[i] corrects for this.
    if out_phases is not None:
        th_out_0 = th_out_0 + np.array(out_phases, dtype=float)

    x0 = np.concatenate([th_out_0, th_in_0])
    bounds = [(-2 * np.pi, 2 * np.pi)] * (2 * N)  # widened to capture op-phase offset
    pol = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                   options={"maxfun": 10000, "ftol": 1e-15})
    best_x = pol.x

    th_out = best_x[:N]
    th_in  = best_x[N:]
    D_out  = np.diag(np.exp(1j * th_out))
    D_in   = np.diag(np.exp(-1j * th_in))
    S_corr = _np_matmul(_np_matmul(D_out, S_caphe), D_in)
    g      = fit_complex_gain(S_corr, target)
    err    = frobenius_err(g * S_corr, target)
    return g, err, th_out, th_in


def calibrate_routing_correction_4x4(
    couplers: list[float],
    dphis: list[float],
    voltages: list[float],
    target: np.ndarray,
    dc_table: dict[float, tuple[float, float]],
    out_phases: list[float],
    *,
    arm_length: float = 120.0,
    S_caphe_measured: np.ndarray | None = None,
    routing_phases: list[float] | None = None,
) -> tuple[complex, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Find per-mode routing corrections D_out, D_in such that
      ||g * D_out @ S_caphe @ D_in^{-1} - target||_F  is minimised.

    If S_caphe_measured is provided (a pre-measured 4×4 complex array) it is
    used directly; otherwise S_caphe is measured via 4 TD probe runs.

    The analytical S-matrix (at the same parameters, including routing_phases)
    is used as a reference to extract the residual D_out/D_in corrections.

    Returns (g, fit_error, thetas_out, thetas_in, S_caphe).
    """
    if S_caphe_measured is not None:
        S_caphe = S_caphe_measured
    else:
        S_caphe = measure_td_smatrix_4x4(couplers, dphis, voltages, arm_length=arm_length)
    S_analytic = clements_cascade_analytic(couplers, dphis, dc_table,
                                           routing_phases=routing_phases)
    g, err, th_out, th_in = find_full_diagonal_routing_correction(
        S_caphe, S_analytic, target, out_phases=out_phases
    )
    return g, err, th_out, th_in, S_caphe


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

    out_phases:     4 Clements decomposition output phases [rad], applied as
                    scalar multiplications after the mesh.
    routing_th_out: 4 routing output correction phases [rad] from calibration.
    routing_th_in:  4 routing input correction phases [rad] from calibration.
                    Applied as D_in^{-1} pre-multiplication to the input vector
                    (each element is a scalar*scalar product).
    """
    def __init__(
        self,
        couplers: list[float],
        dphis: list[float],
        voltages: list[float],
        g: complex,
        out_phases: list[float],
        routing_th_out: list[float],
        routing_th_in: list[float],
        label: str = "",
        arm_length: float = 120.0,
    ):
        self._couplers     = list(couplers)
        self._dphis        = list(dphis)
        self._voltages     = list(voltages)
        self._g            = complex(g)
        self._out_phases   = [complex(np.exp(1j * float(p))) for p in out_phases]
        self._rt_out       = [complex(np.exp(1j * float(t))) for t in routing_th_out]
        # D_in^{-1}: exp(-iθ_in)
        self._rt_in_inv    = [complex(np.exp(-1j * float(t))) for t in routing_th_in]
        self.label         = label
        self._arm_length   = arm_length

    def __repr__(self) -> str:
        cs = [round(c, 1) for c in self._couplers]
        vs = [round(v, 2) for v in self._voltages]
        return (f"OpticalMesh4x4Operator(label='{self.label}', "
                f"couplers={cs}um, v={vs}V)")

    def apply(self, vec: np.ndarray) -> np.ndarray:
        # Pre-apply D_in^{-1}: per-mode scalar multiply on input
        in_corr = np.array(
            [self._rt_in_inv[i] * complex(vec[i]) for i in range(4)], dtype=complex
        )
        raw = run_mesh4x4_time_response(
            self._couplers, self._dphis, self._voltages, in_corr,
            arm_length=self._arm_length,
        )
        # Post-apply D_out * global gain (routing correction absorbs output phases)
        out = np.empty(4, dtype=complex)
        for i in range(4):
            out[i] = self._g * self._rt_out[i] * complex(raw[i])
        return out

    def __repr__(self):
        return (
            f"OpticalMesh4x4Operator(label={self.label!r}, "
            f"couplers={[round(c,1) for c in self._couplers]}um, "
            f"v={[round(v,2) for v in self._voltages]}V)"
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
    # User inputs — whole numbers (no floating-point literals)
    # ------------------------------------------------------------------
    A_user = np.array([
        [1, 2, 1, 2],
        [3, 4, 1, 2],
        [1, 1, 2, 1],
        [2, 2, 1, 3],
    ], dtype=float)

    B_user = np.array([
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [2, 1, 4, 3],
        [4, 3, 2, 1],
    ], dtype=float)

    C_target = A_user @ B_user   # software reference (not used in compute path)

    print("=== SVD-based optical 4×4 matmul (PPC time-domain simulation) ===\n")
    print_matrix("Target A (4×4)", A_user)
    print_matrix("Input B (4×4)", B_user)
    print_matrix("Expected C = A @ B (software reference)", C_target)

    # ------------------------------------------------------------------
    # Calibration (all three tables cached to disk after the first run)
    # ------------------------------------------------------------------
    arm_length = 120.0
    _cache = _load_calibration_cache()
    if _cache is not None and _cache.get("arm_length") == arm_length:
        print("\n--- [Calibration] Loading dc_table / heater_table / routing_phases from cache ---")
        dc_table, heater_table, routing_phases_ref = _decode_calibration_cache(_cache)
        print(f"  dc_table: {len(dc_table)} entries, heater_table: {len(heater_table)} entries")
        print(f"  routing_phases_ref: {[round(p,4) for p in routing_phases_ref]}")
    else:
        print("\n--- [Calibration 1/3] DC coupling table ---")
        dc_table = build_dc_table()
        print(f"  Scanned {len(dc_table)} coupler lengths")

        print("\n--- [Calibration 2/3] Heater phase table (static, for optimizer) ---")
        heater_table = build_heater_table(arm_length=arm_length)
        print(f"  Scanned {len(heater_table)} voltages")
        for v in [0, 1, 2, 3, 4, 5]:
            vf = float(v)
            if vf in heater_table:
                dp = heater_table[vf]
                print(f"  v={v} V: Δφ={dp:.4f} rad ({dp*180/np.pi:.1f} deg)")

        print("\n--- [Calibration 3/3] Inter-column routing phases (reference at sl=10 µm) ---")
        print("  (Routing phases depend on MZI footprint; re-calibrated after coupler lengths are chosen)")
        routing_phases_ref = calibrate_routing_phases(dc_table)

        _save_calibration_cache(dc_table, heater_table, routing_phases_ref, arm_length)
        print("  [cache saved — subsequent runs will skip the three calibration steps]")
    print(f"  D1 phases [modes 0-3]: {[round(float(p),4) for p in routing_phases_ref[0:4]]} rad")
    print(f"  D2 phases [modes 1-2]: {[round(float(p),4) for p in routing_phases_ref[4:6]]} rad")
    print(f"  D3 phases [modes 0-3]: {[round(float(p),4) for p in routing_phases_ref[6:10]]} rad")

    # ------------------------------------------------------------------
    # SVD decomposition
    # ------------------------------------------------------------------
    U, sigma_vals, VT = np.linalg.svd(A_user)
    print("\n--- SVD decomposition of A ---")
    print_matrix("U  (programs mesh 2)", U)
    print(f"\nSigma = {sigma_vals}")
    print_matrix("V^T  (programs mesh 1)", VT)

    def _fit_and_calibrate_mesh(
        target: np.ndarray,
        mesh_label: str,
        *,
        initial_routing: list[float],
    ) -> tuple[list[float], list[float], list[float], list[float],
               complex, float, np.ndarray, np.ndarray]:
        """
        Iterative mesh fitting with routing phase recalibration:
          Stage 0: 16-param global DE search with reference routing → initial c_0.
          Iter 1..N: L-BFGS-B local refinement starting from previous solution,
                     with routing phases recalibrated at the current coupler lengths.
                     Each iteration:  recal routing (4 TD) → L-BFGS-B (< 5 s).
                     Stop when max coupler change < 0.5 µm (converged).
          Final: Routing correction (D_out, D_in) on the measured Caphe S-matrix.

        This avoids the Stage-A/Stage-B coupler mismatch by keeping the couplers
        near the point where routing phases were calibrated.
        """
        sls = np.array(sorted(dc_table.keys()), dtype=float)
        sl_min, sl_max = float(sls.min()), float(sls.max())

        # Stage 0: global search
        print(f"\n--- Fitting {mesh_label} (global DE, 16-param, reference routing) ---"
              " (may take 1-2 min)")
        c, dp, v, op, _, _, err0 = tune_analytic_4x4(
            target, dc_table, heater_table, label=f"{mesh_label}-0",
            routing_phases=initial_routing
        )
        print(f"  Stage-0 analytical fit error = {err0:.6f}")
        for i, nm in enumerate(MZI_NAMES):
            print(f"  MZI-{nm}: coupler_L={c[i]:.2f} um  Δφ={dp[i]:.4f} rad  v={v[i]:.3f} V")

        # Iterative local refinement (≤ 4 iterations)
        rp_current = list(initial_routing)
        x_current  = np.array(list(c) + list(dp) + list(op), dtype=float)
        for iteration in range(1, 5):
            print(f"  [Iter {iteration}] Recalibrating routing at current couplers (4 TD)...")
            rp_current = calibrate_routing_phases(
                dc_table, ref_couplers=c, arm_length=120.0,
                label=f"{mesh_label}-R{iteration}"
            )
            print(f"  [Iter {iteration}] L-BFGS-B local refinement with updated routing...")
            c_new, dp_new, v_new, op_new, _, _, err_new = tune_analytic_4x4(
                target, dc_table, heater_table, label=f"{mesh_label}-L{iteration}",
                routing_phases=rp_current,
                x0_init=x_current,
            )
            coupler_change = max(abs(c_new[i] - c[i]) for i in range(6))
            print(f"  [Iter {iteration}] Analytical error = {err_new:.6f}  "
                  f"max coupler change = {coupler_change:.2f} µm")
            c, dp, v, op = c_new, dp_new, v_new, op_new
            x_current = np.concatenate([
                np.clip(c, sl_min, sl_max),
                np.mod(dp, 2 * np.pi),
                np.mod(op, 2 * np.pi) - np.pi,
            ])
            if coupler_change < 0.5 and err_new < 0.025:
                print(f"  Converged after {iteration} iteration(s).")
                break
        else:
            print(f"  Warning: did not fully converge in 4 iterations.")

        for i, nm in enumerate(MZI_NAMES):
            print(f"  MZI-{nm}: coupler_L={c[i]:.2f} um  Δφ={dp[i]:.4f} rad  v={v[i]:.3f} V")
        print(f"  Output phases: {[round(p,4) for p in op]} rad")

        # Final: measure actual Caphe S-matrix and apply D_out / D_in correction
        print(f"  Measuring Caphe S-matrix ({mesh_label}, 4 TD probes)...")
        S_caphe_raw = measure_td_smatrix_4x4(c, dp, v)
        sv = np.linalg.svd(S_caphe_raw, compute_uv=False)
        S_analytic_raw = clements_cascade_analytic(c, dp, dc_table, routing_phases=rp_current)
        print(f"  S_caphe singular values:   {np.round(sv, 4)}")
        print(f"  S_analytic singular values: "
              f"{np.round(np.linalg.svd(S_analytic_raw, compute_uv=False), 4)}")
        print("  Magnitude |S_caphe| vs |S_analytic| (row×col):")
        for i in range(4):
            row = "  ".join(
                f"|S_C[{i},{j}]|={abs(S_caphe_raw[i,j]):.3f}≈"
                f"|S_A|={abs(S_analytic_raw[i,j]):.3f}"
                for j in range(4)
            )
            print("   ", row)
        g_c, caphe_err, rt_out, rt_in, _ = calibrate_routing_correction_4x4(
            c, dp, v, target, dc_table, op,
            S_caphe_measured=S_caphe_raw, routing_phases=rp_current
        )
        print(f"  Caphe gain: |g|={abs(g_c):.6f}  ∠g={float(np.angle(g_c))*180/np.pi:.2f}°")
        print(f"  Routing θ_out: {[round(float(t),4) for t in rt_out]} rad")
        print(f"  Routing θ_in:  {[round(float(t),4) for t in rt_in]} rad")
        print(f"  Caphe fit error ||g·D_out·S·D_in^{{-1}} - {mesh_label}||_F = {caphe_err:.6f}")
        return c, dp, v, op, g_c, caphe_err, rt_out, rt_in

    # ------------------------------------------------------------------
    # Fit Mesh 1 (V^T)
    # ------------------------------------------------------------------
    c1, dp1, v1, op1, g1_caphe, caphe_err1, rt1_out, rt1_in = _fit_and_calibrate_mesh(
        VT, "V^T", initial_routing=routing_phases_ref
    )

    # ------------------------------------------------------------------
    # Fit Mesh 2 (U)
    # ------------------------------------------------------------------
    c2, dp2, v2, op2, g2_caphe, caphe_err2, rt2_out, rt2_in = _fit_and_calibrate_mesh(
        U, "U", initial_routing=routing_phases_ref
    )

    print(f"\n  Combined Caphe mesh fit error = {(caphe_err1**2 + caphe_err2**2)**0.5:.6f}")

    # ------------------------------------------------------------------
    # PPC time-domain matmul
    # ------------------------------------------------------------------
    print("\n" + "=" * 64)
    print("=== PPC OPTICAL 4×4 MATMUL  (Caphe get_time_response) ===")
    print("=" * 64)
    print("  Pipeline:  B[:,j]  →  [Caphe: V^T mesh]  →  [Sigma: 4-ch scale]")
    print("                     →  [Caphe: U mesh]  →  C[:,j]")

    mesh_vt = OpticalMesh4x4Operator(c1, dp1, v1, g1_caphe, op1, rt1_out, rt1_in,
                                     label="Mesh-1 (V^T)")
    sigma   = SigmaScaler4(sigma_vals)
    mesh_u  = OpticalMesh4x4Operator(c2, dp2, v2, g2_caphe, op2, rt2_out, rt2_in,
                                     label="Mesh-2 (U)")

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
    print("\nPer-element errors:")
    max_rel = 0.0
    for i in range(4):
        row_parts = []
        for j in range(4):
            exp = int(round(C_target[i, j]))
            got = float(C.real[i, j])
            rel = abs(got - exp) / (abs(exp) + 1e-9) * 100
            max_rel = max(max_rel, rel)
            row_parts.append(f"C[{i},{j}]: exp={exp:3d}  got={got:7.2f}  err={rel:.2f}%")
        print("  " + "    ".join(row_parts))
    print(f"\nMax relative error across all elements: {max_rel:.2f}%")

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
