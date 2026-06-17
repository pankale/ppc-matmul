#!/usr/bin/env python3
"""
SVD-based optical 2x2 matrix-multiply on a Programmable Photonic Circuit (PPC).

Architecture
------------
An MZI cascade is a unitary device.  An arbitrary matrix A is decomposed as
  A = U · Σ · Vᵀ   (SVD)
and each unitary factor is loaded onto one mesh.  Σ is applied as per-channel
VOA-style scaling between the two meshes.

Computation flow
----------------
  B[:,j]  →  [Caphe get_time_response: Vᵀ mesh]
          →  [SigmaScaler: per-channel Σ scale]
          →  [Caphe get_time_response: U mesh]
          →  C[:,j]

Caphe's circuit solver propagates the optical field through the directional
couplers and heated arms internally.  User code performs no S[i,k]*input[k].

Calibration (one-time, three stages)
-------------------------------------
  1. DC coupling table   — coupler_straight → (t, κ)  via get_smatrix
  2. Static heater table — voltage → Δφ via v_bias_dc parameter (optimizer only)
  3. TD heater table     — voltage → Δφ via electrical-port driving (testbench);
                           one table per stage arm length (A=120 µm, B=145 µm).
                           Tables are cached under ``calibration_cache/`` as .npz
                           files keyed by arm length (reused on subsequent runs).

The optimizer uses the analytical MZI formula + static calibration (fast).
The time-domain testbench uses the TD calibration table (correct model).

See README.md for full architecture documentation.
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

    Uses ``v_bias_dc`` on the static S-matrix model.  Used only for the
    optimizer (fitting phase), NOT for the time-domain testbench voltage
    lookup — see ``build_heater_table_td`` for that.
    """
    if voltages is None:
        voltages = [round(v * 0.1, 1) for v in range(0, 51)]  # 0..5 V in 0.1 V steps
    raw_phases = [_caphe_heater_phase(arm_length, v) for v in voltages]
    # np.angle returns values in [-π, π]; unwrap removes 2π jumps so the
    # phase is monotonically increasing — required for correct interpolation.
    unwrapped = list(np.unwrap(raw_phases))
    base = unwrapped[0]
    table: dict[float, float] = {}
    for v, phi in zip(voltages, unwrapped):
        table[v] = float(phi - base)
    return table


def _caphe_heater_phase_td(
    arm_length: float,
    v_elec: float,
    *,
    dt: float = 1e-7,
    t1: float = 2e-5,
) -> float:
    """
    Steady-state output phase of a HeatedWaveguide driven via its electrical
    port in a Caphe ``get_time_response`` testbench.

    Builds:  FunctionExcitation(optical) → HeatedWaveguide → Probe(optical)
             FunctionExcitation(electrical, v_elec) → hw:elec1
             FunctionExcitation(electrical, 0)      → hw:elec2
    Returns the phase angle of the Probe output at the last time step.
    """
    from ipkiss3 import all as i3
    from si_fab import all as pdk

    _TD_CALL_COUNT[0] += 1
    uid = _TD_CALL_COUNT[0]

    hw = pdk.HeatedWaveguide(name=f"hw_cal_{uid}")
    hw.Layout(shape=[(0.0, 0.0), (float(arm_length), 0.0)])

    src = i3.FunctionExcitation(
        port_domain=i3.OpticalDomain,
        excitation_function=lambda t: 1.0 + 0j,
    )
    v_pos = i3.FunctionExcitation(
        port_domain=i3.ElectricalDomain,
        excitation_function=(lambda t, _v=float(v_elec): _v),
    )
    v_gnd = i3.FunctionExcitation(
        port_domain=i3.ElectricalDomain,
        excitation_function=lambda t: 0.0,
    )
    probe = i3.Probe(port_domain=i3.OpticalDomain)

    tb = i3.ConnectComponents(
        name=f"hw_cal_tb_{uid}",
        child_cells={"hw": hw, "src": src, "vp": v_pos, "vn": v_gnd, "prb": probe},
        links=[
            ("src:out", "hw:in"),
            ("vp:out", "hw:elec1"),
            ("vn:out", "hw:elec2"),
            ("hw:out", "prb:in"),
        ],
    )

    with _silence_caphe():
        result = tb.CircuitModel().get_time_response(
            t0=0.0, dt=dt, t1=t1,
            center_wavelength=1.55,
            validate_netlist=False,
            verbose=False,
        )

    return float(np.angle(complex(result["prb"][-1])))


# TD heater calibration cache (see build_heater_table_td).
TD_HEATER_CACHE_VERSION = 1
TD_HEATER_CACHE_DIRNAME = "calibration_cache"
TD_CALIB_WAVELENGTH = 1.55
TD_CALIB_DT = 1e-7
TD_CALIB_T1 = 2e-5


def _default_td_voltages() -> list[float]:
    return [round(v * 0.1, 1) for v in range(0, 101)]  # 0..10 V in 0.1 V steps


def _td_heater_cache_dir(cache_dir: str | None = None) -> str:
    if cache_dir is None:
        cache_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            TD_HEATER_CACHE_DIRNAME,
        )
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _td_heater_cache_path(arm_length: float, cache_dir: str) -> str:
    tag = f"L{arm_length:.4f}".replace(".", "p")
    fname = f"heater_td_{tag}_v{TD_HEATER_CACHE_VERSION}.npz"
    return os.path.join(cache_dir, fname)


def _voltages_match(expected: list[float], stored: np.ndarray) -> bool:
    if len(expected) != int(stored.size):
        return False
    return bool(np.allclose(np.asarray(expected, dtype=float), stored, atol=1e-9, rtol=0.0))


def _load_td_heater_cache(
    path: str,
    arm_length: float,
    voltages: list[float],
) -> dict[float, float] | None:
    try:
        data = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return None

    required = (
        "cache_version",
        "arm_length",
        "wavelength",
        "dt",
        "t1",
        "voltages",
        "delta_phi",
    )
    if not all(key in data.files for key in required):
        return None

    if int(data["cache_version"]) != TD_HEATER_CACHE_VERSION:
        return None
    if not np.isclose(float(data["arm_length"]), float(arm_length), atol=1e-6, rtol=0.0):
        return None
    if not np.isclose(float(data["wavelength"]), TD_CALIB_WAVELENGTH, atol=1e-9, rtol=0.0):
        return None
    if not np.isclose(float(data["dt"]), TD_CALIB_DT, atol=1e-12, rtol=0.0):
        return None
    if not np.isclose(float(data["t1"]), TD_CALIB_T1, atol=1e-12, rtol=0.0):
        return None
    if not _voltages_match(voltages, np.asarray(data["voltages"], dtype=float)):
        return None

    stored_v = np.asarray(data["voltages"], dtype=float)
    stored_phi = np.asarray(data["delta_phi"], dtype=float)
    return {float(v): float(phi) for v, phi in zip(stored_v, stored_phi)}


def _save_td_heater_cache(
    path: str,
    arm_length: float,
    voltages: list[float],
    table: dict[float, float],
) -> None:
    v_arr = np.asarray(sorted(table.keys()), dtype=float)
    phi_arr = np.asarray([table[float(v)] for v in v_arr], dtype=float)
    np.savez(
        path,
        cache_version=np.int32(TD_HEATER_CACHE_VERSION),
        arm_length=np.float64(arm_length),
        wavelength=np.float64(TD_CALIB_WAVELENGTH),
        dt=np.float64(TD_CALIB_DT),
        t1=np.float64(TD_CALIB_T1),
        voltages=v_arr,
        delta_phi=phi_arr,
    )


def _build_heater_table_td_uncached(
    arm_length: float,
    voltages: list[float],
) -> dict[float, float]:
    raw_phases = [_caphe_heater_phase_td(arm_length, v) for v in voltages]
    unwrapped = list(np.unwrap(raw_phases))
    base = unwrapped[0]
    table: dict[float, float] = {}
    for v, phi in zip(voltages, unwrapped):
        table[v] = float(phi - base)
    return table


def build_heater_table_td(
    arm_length: float = 120.0,
    voltages: list[float] | None = None,
    *,
    use_cache: bool = True,
    cache_dir: str | None = None,
) -> tuple[dict[float, float], bool]:
    """
    Time-domain heater calibration: {voltage → delta_phase_rad}.

    Drives a standalone HeatedWaveguide via ``FunctionExcitation`` on its
    electrical port (``elec1``/``elec2``) and reads the steady-state output
    phase from ``get_time_response``.

    This matches the same electrical model used in ``run_mesh_time_response``,
    so voltages from this table are directly applicable to the PPC testbench —
    unlike the ``v_bias_dc``-based ``build_heater_table()`` which can have a
    different voltage-to-phase mapping inside the HeatedWaveguide compact model.

    Returns
    -------
    table
        Voltage-to-phase lookup table.
    from_cache
        True when loaded from ``calibration_cache/*.npz`` instead of Caphe.
    """
    if voltages is None:
        voltages = _default_td_voltages()

    if use_cache:
        cache_root = _td_heater_cache_dir(cache_dir)
        cache_path = _td_heater_cache_path(arm_length, cache_root)
        cached = _load_td_heater_cache(cache_path, arm_length, voltages)
        if cached is not None:
            return cached, True

    table = _build_heater_table_td_uncached(arm_length, voltages)

    if use_cache:
        cache_root = _td_heater_cache_dir(cache_dir)
        cache_path = _td_heater_cache_path(arm_length, cache_root)
        _save_td_heater_cache(cache_path, arm_length, voltages, table)

    return table, False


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

def _matrix_is_integer_like(M: np.ndarray, tol: float = 1e-9) -> bool:
    """True when every element is (near) a real integer."""
    arr = np.asarray(M)
    if np.iscomplexobj(arr) and not np.allclose(arr.imag, 0.0, atol=tol, rtol=0.0):
        return False
    real = np.real(arr)
    return bool(np.allclose(real, np.round(real), atol=tol, rtol=0.0))


def print_matrix(name: str, M: np.ndarray, *, as_int: bool | None = None) -> None:
    print(f"\n{name} ({M.shape[0]}x{M.shape[1]}):")
    arr = np.asarray(M)
    if as_int is None:
        as_int = _matrix_is_integer_like(arr)
    if as_int:
        display = np.round(np.real(arr)).astype(int)
        print(np.array2string(display, separator=" "))
    else:
        with np.printoptions(precision=4, suppress=True):
            print(arr)


def matmul_reference_2x2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Reference 2x2 matrix product using scalar loops (verification only)."""
    C = np.zeros((2, 2), dtype=float)
    for i in range(2):
        for j in range(2):
            acc = 0.0
            for k in range(2):
                acc += float(A[i, k]) * float(B[k, j])
            C[i, j] = acc
    return C


def relative_error_percent(actual: np.ndarray, expected: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Element-wise relative error percentage: |a-e|/max(|e|,eps)*100."""
    rel = np.zeros((2, 2), dtype=float)
    for i in range(2):
        for j in range(2):
            e = float(expected[i, j])
            a = float(actual[i, j])
            denom = max(abs(e), eps)
            rel[i, j] = abs(a - e) / denom * 100.0
    return rel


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


def dphi_to_v_lookup(dphi: float, heater_table: dict[float, float]) -> float:
    """Map a phase shift [rad] to the nearest voltage [V] in *any* heater table.

    Works for both the static ``build_heater_table()`` table and the
    time-domain ``build_heater_table_td()`` table, so callers can choose
    which model to use for the voltage lookup.
    """
    vs = np.array(sorted(heater_table.keys()), dtype=float)
    ps = np.array([heater_table[v] for v in vs], dtype=float)
    dphi_abs = min(abs(float(dphi)), float(ps.max()))
    return float(np.interp(dphi_abs, ps, vs))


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
        # Compute ||g*S - A_target||_F element-by-element (scalar*scalar only, no broadcast)
        err = 0.0
        for i in range(2):
            for j in range(2):
                gs_ij = complex(g) * _c(S[i, j])   # one coupling coeff scaled by phase
                d = gs_ij - _c(A_target[i, j])
                err += d.real * d.real + d.imag * d.imag
        return float(err ** 0.5)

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
    # Build A_prog element-by-element (scalar*scalar only, no numpy broadcast)
    A_prog = np.empty((2, 2), dtype=complex)
    for i in range(2):
        for j in range(2):
            A_prog[i, j] = complex(g) * _c(S[i, j])

    v_a = dphi_to_voltage(float(dpa))
    v_b = dphi_to_voltage(float(dpb))
    return float(sl_a), float(dpa), float(sl_b), float(dpb), v_a, v_b, g, A_prog, float(best_f)


# ---------------------------------------------------------------------------
# SVD pipeline — Caphe time-domain testbench is the sole compute engine
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Time-domain testbench: Caphe get_time_response is the sole compute engine
# ---------------------------------------------------------------------------
#
# How it works (mirrors the Luceda PPC tutorial approach):
#
#   i3.FunctionExcitation(OpticalDomain)    → injects column of B as CW field
#   i3.FunctionExcitation(ElectricalDomain) → drives heater with constant V
#   i3.Probe(OpticalDomain)                 → reads output field amplitude
#   i3.ConnectComponents                    → wires into a testbench circuit
#   CircuitModel().get_time_response()      → Caphe propagates the field;
#                                             user code has zero S[i,k]*input[k]
#
# Heater voltages come from build_heater_table_td() which is calibrated against
# the same electrical-port model used in the testbench.
#
# Reference: Luceda Academy – Rectangular PPC simulation tutorial
#   https://docs.lucedaphotonics.com/training/topical_training/ppc/ppc_design_simulation.html

# Module-level counter to ensure unique IPKISS cell names across calls.
_TD_CALL_COUNT: list[int] = [0]

# Match ProgrammableCascade2x2Mesh defaults (stage A shorter, stage B longer).
ARM_A_REF = 120.0
ARM_B_REF = 145.0


def _opt_excitation(amplitude: complex):
    """Constant CW optical field excitation at given complex amplitude."""
    from ipkiss3 import all as i3
    return i3.FunctionExcitation(
        port_domain=i3.OpticalDomain,
        excitation_function=(lambda t, _a=complex(amplitude): _a),
    )


def _elec_excitation(voltage: float):
    """Constant DC electrical excitation at given voltage."""
    from ipkiss3 import all as i3
    return i3.FunctionExcitation(
        port_domain=i3.ElectricalDomain,
        excitation_function=(lambda t, _v=float(voltage): _v),
    )


def run_mesh_time_response(
    coupler_a: float,
    coupler_b: float,
    dp_a: float,
    dp_b: float,
    v_a: float,
    v_b: float,
    input_vec: np.ndarray,
    *,
    arm_a: float = ARM_A_REF,
    arm_b: float = ARM_B_REF,
    wavelength: float = 1.55,
    dt: float = 1e-7,
    t1: float = 1e-5,
) -> np.ndarray:
    """
    Propagate ``input_vec`` through a ProgrammableCascade2x2Mesh via
    Caphe's ``get_time_response()`` testbench.

    The circuit simulator handles all field propagation and phase shifting
    internally.  User code performs **no S-matrix application** — the
    multiplication of field amplitudes by coupling coefficients is done
    inside Caphe, the same way it would happen on a physical chip.

    Heater sign convention
    ----------------------
    ``dp`` > 0  →  heat the top arm;  bottom arm grounded.
    ``dp`` < 0  →  heat the bottom arm;  top arm grounded.
    The magnitude ``v`` is the calibrated voltage for ``|dp|``.

    Returns
    -------
    np.ndarray of shape (2,), complex
        Raw output field amplitudes from the Caphe solver at steady state.
        Multiply by the fit gain ``g`` to recover ``A_target @ input``.
    """
    from ipkiss3 import all as i3
    from optical_matmul_4x4_circuit import ProgrammableCascade2x2Mesh

    _TD_CALL_COUNT[0] += 1
    uid = _TD_CALL_COUNT[0]

    mesh = ProgrammableCascade2x2Mesh(
        name=f"td_mesh_{uid}",
        coupler_a=float(coupler_a),
        coupler_b=float(coupler_b),
        arm_a=float(arm_a),
        arm_b=float(arm_b),
    )

    b1, b2 = complex(input_vec[0]), complex(input_vec[1])

    # dp = phase(bottom_arm) - phase(top_arm) (from mzi_smatrix_analytic).
    # dp > 0 → bottom arm has more phase  → heat BOTTOM arm.
    # dp < 0 → top arm has more phase     → heat TOP arm.
    # Previous code had this inverted; now corrected.
    va_top = 0.0 if dp_a >= 0 else float(v_a)   # heat top only when dp < 0
    va_bot = float(v_a) if dp_a >= 0 else 0.0   # heat bottom only when dp >= 0
    vb_top = 0.0 if dp_b >= 0 else float(v_b)
    vb_bot = float(v_b) if dp_b >= 0 else 0.0

    testbench = i3.ConnectComponents(
        name=f"td_tb_{uid}",
        child_cells={
            "mesh":        mesh,
            "src1":        _opt_excitation(b1),
            "src2":        _opt_excitation(b2),
            "va_top_p":    _elec_excitation(va_top),
            "va_top_n":    _elec_excitation(0.0),
            "va_bot_p":    _elec_excitation(va_bot),
            "va_bot_n":    _elec_excitation(0.0),
            "vb_top_p":    _elec_excitation(vb_top),
            "vb_top_n":    _elec_excitation(0.0),
            "vb_bot_p":    _elec_excitation(vb_bot),
            "vb_bot_n":    _elec_excitation(0.0),
            "probe1":      i3.Probe(port_domain=i3.OpticalDomain),
            "probe2":      i3.Probe(port_domain=i3.OpticalDomain),
        },
        links=[
            ("src1:out",    "mesh:in1"),
            ("src2:out",    "mesh:in2"),
            ("va_top_p:out","mesh:elec_a_top_1"),
            ("va_top_n:out","mesh:elec_a_top_2"),
            ("va_bot_p:out","mesh:elec_a_bot_1"),
            ("va_bot_n:out","mesh:elec_a_bot_2"),
            ("vb_top_p:out","mesh:elec_b_top_1"),
            ("vb_top_n:out","mesh:elec_b_top_2"),
            ("vb_bot_p:out","mesh:elec_b_bot_1"),
            ("vb_bot_n:out","mesh:elec_b_bot_2"),
            ("mesh:out1",   "probe1:in"),
            ("mesh:out2",   "probe2:in"),
        ],
    )

    with _silence_caphe():
        result = testbench.CircuitModel().get_time_response(
            t0=0.0, dt=dt, t1=t1,
            center_wavelength=float(wavelength),
            validate_netlist=False,
            verbose=False,
        )

    out1 = complex(result["probe1"][-1])
    out2 = complex(result["probe2"][-1])
    return np.array([out1, out2], dtype=complex)


def measure_td_smatrix(
    coupler_a: float,
    coupler_b: float,
    dp_a: float,
    dp_b: float,
    v_a: float,
    v_b: float,
    *,
    arm_a: float = ARM_A_REF,
    arm_b: float = ARM_B_REF,
) -> np.ndarray:
    """
    Measure the 2×2 S-matrix of a programmed mesh via two TD simulations.

    Injects the two standard basis vectors [1,0] and [0,1] in turn and
    assembles the columns into a complex 2×2 array.  This gives the ACTUAL
    Caphe S-matrix of the full circuit (including routing waveguide phases)
    rather than the analytical approximation — needed to compute the correct
    global-phase gain ``g`` for use in ``OpticalMeshTimeDomainOperator``.
    """
    e1 = np.array([1.0 + 0j, 0.0 + 0j])
    e2 = np.array([0.0 + 0j, 1.0 + 0j])
    col1 = run_mesh_time_response(coupler_a, coupler_b, dp_a, dp_b, v_a, v_b, e1,
                                  arm_a=arm_a, arm_b=arm_b)
    col2 = run_mesh_time_response(coupler_a, coupler_b, dp_a, dp_b, v_a, v_b, e2,
                                  arm_a=arm_a, arm_b=arm_b)
    return np.column_stack([col1, col2])


class OpticalMeshTimeDomainOperator:
    """
    Wraps a programmed MZI mesh and propagates optical fields via Caphe
    ``get_time_response()`` — the circuit is the compute engine.

    The circuit simulator (Caphe) propagates the optical field through
    the physical directional couplers and phase-shifted arms internally.
    User code sees only:  inject field → read output.

    The scalar gain ``g`` corrects for the waveguide propagation phase
    that the physical circuit carries beyond the intended unitary target
    (g * S_circuit ≈ A_target).  Multiplying by g is a per-element
    scalar operation, not a matrix multiply.
    """

    def __init__(
        self,
        coupler_a: float,
        coupler_b: float,
        dp_a: float,
        dp_b: float,
        v_a: float,
        v_b: float,
        g: complex,
        label: str = "",
        routing_pd: bool = False,
        arm_a: float = ARM_A_REF,
        arm_b: float = ARM_B_REF,
    ):
        self._coupler_a = coupler_a
        self._coupler_b = coupler_b
        self._dp_a = dp_a
        self._dp_b = dp_b
        self._v_a = v_a
        self._v_b = v_b
        self._arm_a = float(arm_a)
        self._arm_b = float(arm_b)
        self._g = complex(g)
        self.label = label
        # Some coupler geometries cause the interconnect waveguide between the
        # two MZI stages to NOT introduce the P_diff = diag(1,-1) routing phase.
        # In that case the circuit implements Pd@target@Pd instead of target.
        # Setting routing_pd=True wraps the Caphe call with:
        #   result = g * Pd @ circuit(Pd @ input)
        # so that g*(Pd@S_caphe@Pd) @ x  ≈  target @ x.
        self._routing_pd = routing_pd

    def apply(self, vec: np.ndarray) -> np.ndarray:
        """
        Inject vec into the physical MZI mesh via Caphe time-domain
        simulation and return the phase-corrected output field.

        Steps:
          1. (optional) Apply Pd = diag(1,-1) to the input if routing_pd.
          2. Caphe propagates the field through the circuit (no user mul).
          3. (optional) Apply Pd to the output if routing_pd.
          4. Scale each output element by g (scalar*scalar, not matmul).
        """
        in_vec = np.asarray(vec, dtype=complex)
        if self._routing_pd:
            # Pd @ in_vec: negate second element (scalar operation, not matmul)
            in_vec = np.array([complex(in_vec[0]), -complex(in_vec[1])], dtype=complex)

        raw = run_mesh_time_response(
            self._coupler_a, self._coupler_b,
            self._dp_a, self._dp_b,
            self._v_a, self._v_b,
            in_vec,
            arm_a=self._arm_a,
            arm_b=self._arm_b,
        )

        if self._routing_pd:
            # Pd @ raw: negate second element
            raw = np.array([complex(raw[0]), -complex(raw[1])], dtype=complex)

        # Apply propagation-phase correction element-by-element (scalar*scalar)
        out = np.empty(len(raw), dtype=complex)
        for i in range(len(raw)):
            out[i] = self._g * complex(raw[i])
        return out

    def __repr__(self) -> str:
        return (
            f"OpticalMeshTimeDomainOperator(label={self.label!r}, "
            f"coupler=[{self._coupler_a:.1f},{self._coupler_b:.1f}]um, "
            f"v=[{self._v_a:.2f},{self._v_b:.2f}]V)"
        )


class SVDOpticalComputerTimeDomain:
    """
    SVD optical computer that uses Caphe ``get_time_response()`` for both
    mesh stages.  Field propagation is done inside the circuit simulator;
    user code only applies per-element Sigma scaling between the meshes.

    This is the approach demonstrated in the Luceda PPC tutorial (§2.3):
    inject optical pulses at input ports, apply heater voltages at
    electrical ports, read output power at probes — all orchestrated by
    Caphe's circuit solver with no user-level S-matrix multiplication.
    """

    def __init__(
        self,
        mesh_vt: OpticalMeshTimeDomainOperator,
        sigma: SigmaScaler,
        mesh_u: OpticalMeshTimeDomainOperator,
    ):
        self._mesh_vt = mesh_vt
        self._sigma = sigma
        self._mesh_u = mesh_u

    def compute(self, B: np.ndarray) -> np.ndarray:
        """
        Compute C = A·B column by column through the time-domain pipeline:

          B[:,j] → [Caphe: mesh_vt V^T] → [Sigma: per-element scale]
                 → [Caphe: mesh_u U] → C[:,j]

        Caphe handles the field propagation through each mesh.
        Sigma is per-element scalar scaling (not matmul) between meshes.
        """
        B = np.asarray(B, dtype=complex)
        n_cols = int(B.shape[1])
        C = np.empty((2, n_cols), dtype=complex)
        for j in range(n_cols):
            after_vt    = self._mesh_vt.apply(B[:, j])      # Caphe computes V^T @ B[:,j]
            after_sigma = self._sigma.apply(after_vt)        # per-element Sigma scale
            C[:, j]     = self._mesh_u.apply(after_sigma)   # Caphe computes U @ after_sigma
        return C


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    A_user = np.array([[1, 2], [3, 4]], dtype=float)
    B_user = np.array([[11, 12], [13, 14]], dtype=float)

    print("=== SVD-based optical matmul (PPC time-domain simulation) ===")
    print_matrix("Target A", A_user)
    print_matrix("Input B", B_user)

    # -------------------------------------------------------------------
    # Step 1: One-time Caphe calibration
    # -------------------------------------------------------------------
    # DC coupling table — static S-matrix, used only by the optimizer.
    print("\n--- [Calibration 1/3] DC coupling (SiDirectionalCouplerS) ---")
    arm_ref_a = ARM_A_REF
    arm_ref_b = ARM_B_REF
    dc_table = build_dc_table()
    sls = sorted(dc_table.keys())
    print(f"  Scanned {len(sls)} coupler lengths ({sls[0]:.0f}..{sls[-1]:.0f} um)")
    for sl in [1, 5, 10, 20, 40]:
        t, k = dc_table[float(sl)]
        print(f"  L={sl:2d} um: t={t:.4f}  kappa={k:.4f}  (split ratio kappa^2={k**2:.3f})")

    # Static heater table — v_bias_dc model, used only by the optimizer to
    # find the right phase shifts.  NOT used to drive the time-domain testbench.
    print("\n--- [Calibration 2/3] Heater phase via v_bias_dc (for optimizer only) ---")
    heater_table_static = build_heater_table(arm_length=arm_ref_a)
    vs = sorted(heater_table_static.keys())
    print(f"  Scanned {len(vs)} voltages ({vs[0]:.1f}..{vs[-1]:.1f} V)")
    for v in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        if v in heater_table_static:
            dp = heater_table_static[v]
            print(f"  v={v:.1f} V: Δφ={dp:.4f} rad ({dp*180/np.pi:.1f} deg)")

    # Time-domain heater tables — per-stage arm lengths, same electrical-port
    # model as run_mesh_time_response / get_time_response.
    print("\n--- [Calibration 3/3] Heater phase via get_time_response (for PPC testbench) ---")
    heater_table_td_a, cached_td_a = build_heater_table_td(arm_length=arm_ref_a)
    heater_table_td_b, cached_td_b = build_heater_table_td(arm_length=arm_ref_b)
    for arm_label, heater_table_td, from_cache in (
        ("stage A", heater_table_td_a, cached_td_a),
        ("stage B", heater_table_td_b, cached_td_b),
    ):
        vs_td = sorted(heater_table_td.keys())
        source = "loaded from cache" if from_cache else f"scanned {len(vs_td)} voltages via Caphe"
        print(f"  {arm_label}: {source} ({vs_td[0]:.1f}..{vs_td[-1]:.1f} V)")
        for v in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
            if v in heater_table_td:
                dp = heater_table_td[v]
                print(f"    v={v:.1f} V: Δφ={dp:.4f} rad ({dp*180/np.pi:.1f} deg)")

    # -------------------------------------------------------------------
    # Step 2: SVD decomposition of A
    # -------------------------------------------------------------------
    U, sigma_vals, VT = svd_decompose(A_user)
    print("\n--- SVD decomposition of A ---")
    print_matrix("U  (unitary, programs mesh 2)", U)
    print(f"\nSigma (singular values) = {sigma_vals}")
    print_matrix("V^T  (unitary, programs mesh 1)", VT)

    # -------------------------------------------------------------------
    # Step 3: Optimizer — find coupler lengths and heater phase shifts.
    #
    # The physical routing waveguide between the two MZIs adds an effective
    # P_diff = diag(1, -1) differential phase, so the circuit implements:
    #   S_caphe ≈ alpha * P_diff @ cascade @ P_diff
    # rather than just `cascade`.
    # To compensate, the optimizer's target is pre-multiplied by P_diff on
    # both sides:  target_opt = P_diff @ target @ P_diff.
    # After optimisation the actual S_caphe is measured (2 TD probe runs per
    # mesh) and g_caphe = fit_complex_gain(S_caphe, original_target) gives
    # near-zero fit error.
    # -------------------------------------------------------------------
    Pd = np.array([[1.0, 0.0], [0.0, -1.0]])   # routing phase correction
    VT_opt = Pd @ VT @ Pd
    U_opt  = Pd @ U  @ Pd

    print("\n--- Fitting mesh 1 (V^T) via analytical optimizer (routing-corrected target) ---")
    sl1, dp1, sl1b, dp1b, _v1_static, _v1b_static, g1, S1_prog, err1 = tune_analytic_to_A(
        VT_opt, dc_table, heater_table_static, label="mesh1"
    )
    # Convert phase shifts → voltages using TD tables (stage A vs stage B arms).
    v1_td  = dphi_to_v_lookup(dp1,  heater_table_td_a)
    v1b_td = dphi_to_v_lookup(dp1b, heater_table_td_b)
    print(
        f"  Stage A: coupler_L={sl1:.2f} um  Δφ={dp1:.4f} rad  → v_td={v1_td:.3f} V\n"
        f"  Stage B: coupler_L={sl1b:.2f} um  Δφ={dp1b:.4f} rad  → v_td={v1b_td:.3f} V"
    )
    print(f"  Analytical fit error ||g1·S1 - VT_opt||_F = {err1:.6f}")
    print_matrix("  g1·S1 ≈ P_diff·V^T·P_diff (analytical)", S1_prog)

    # Calibrate actual Caphe S-matrix for mesh 1 (includes routing phase).
    # For mesh 1 (sl≈9.6 um), the Manhattan routing between the two MZI stages
    # introduces a P_diff = diag(1,-1) routing phase.  The optimizer targets
    # Pd@VT@Pd so that Caphe's Pd routing cancels it: S1_caphe ≈ g * VT.
    print("  Calibrating Caphe S-matrix for mesh 1 (2 TD probes) ...")
    S1_caphe = measure_td_smatrix(sl1, sl1b, dp1, dp1b, v1_td, v1b_td,
                                  arm_a=arm_ref_a, arm_b=arm_ref_b)
    g1_caphe = fit_complex_gain(S1_caphe, VT)   # fit against original VT
    caphe_err1 = float(frobenius_norm_diff_sq(
        np.array([[complex(g1_caphe) * _c(S1_caphe[i,j]) for j in range(2)] for i in range(2)]),
        VT
    ) ** 0.5)
    print(f"  Caphe gain g1: |g1|={abs(g1_caphe):.6f}  ∠g1={float(np.angle(g1_caphe))*180/np.pi:.2f}°")
    print(f"  Caphe fit error ||g1·S1_caphe - V^T||_F = {caphe_err1:.6f}")

    print("\n--- Fitting mesh 2 (U) via analytical optimizer (routing-corrected target) ---")
    sl2, dp2, sl2b, dp2b, _v2_static, _v2b_static, g2, S2_prog, err2 = tune_analytic_to_A(
        U_opt, dc_table, heater_table_static, label="mesh2"
    )
    v2_td  = dphi_to_v_lookup(dp2,  heater_table_td_a)
    v2b_td = dphi_to_v_lookup(dp2b, heater_table_td_b)
    print(
        f"  Stage A: coupler_L={sl2:.2f} um  Δφ={dp2:.4f} rad  → v_td={v2_td:.3f} V\n"
        f"  Stage B: coupler_L={sl2b:.2f} um  Δφ={dp2b:.4f} rad  → v_td={v2b_td:.3f} V"
    )
    print(f"  Analytical fit error ||g2·S2 - U_opt||_F = {err2:.6f}")
    print_matrix("  g2·S2 ≈ P_diff·U·P_diff (analytical)", S2_prog)

    # Calibrate actual Caphe S-matrix for mesh 2.
    # For mesh 2 (sl≈27 um), the longer coupler changes the MZI physical size
    # so the routing between stages does NOT add a Pd phase.  The circuit
    # therefore implements S2_caphe ≈ g * Pd@U@Pd (not g*U).
    # Correct fit: use Pd @ S2_caphe @ Pd ≈ (1/g2_Pd) * U.
    # The operator uses routing_pd=True so the input/output Pd transforms are
    # applied inside the call, yielding the correct U @ x result.
    print("  Calibrating Caphe S-matrix for mesh 2 (2 TD probes) ...")
    S2_caphe = measure_td_smatrix(sl2, sl2b, dp2, dp2b, v2_td, v2b_td,
                                  arm_a=arm_ref_a, arm_b=arm_ref_b)
    S2_Pd    = np.array([[_c(S2_caphe[i,j]) * (1.0 if (i+j) % 2 == 0 else -1.0)
                          for j in range(2)] for i in range(2)], dtype=complex)
    g2_caphe = fit_complex_gain(S2_Pd, U)       # fit Pd@S2@Pd against U
    caphe_err2 = float(frobenius_norm_diff_sq(
        np.array([[complex(g2_caphe) * _c(S2_Pd[i,j]) for j in range(2)] for i in range(2)]),
        U
    ) ** 0.5)
    print(f"  Caphe gain g2: |g2|={abs(g2_caphe):.6f}  ∠g2={float(np.angle(g2_caphe))*180/np.pi:.2f}°")
    print(f"  Caphe fit error ||g2·(Pd·S2·Pd) - U||_F = {caphe_err2:.6f}")

    combined_err = (caphe_err1 ** 2 + caphe_err2 ** 2) ** 0.5
    print(f"\n  Combined Caphe mesh fit error = {combined_err:.8f}")

    # -------------------------------------------------------------------
    # Step 4: PPC time-domain computation — Caphe is the matmul engine
    # -------------------------------------------------------------------
    # Each column of B is injected as a CW optical field.  The circuit
    # (directed couplers + heated phase arms) mixes and interferes the
    # fields internally.  User code only reads the Probe outputs.
    # No S[i,k]*vec[k] in user code — all field propagation is inside Caphe.
    # -------------------------------------------------------------------
    print("\n" + "=" * 64)
    print("=== PPC OPTICAL MATMUL  (Caphe get_time_response) ===")
    print("=" * 64)
    print(
        "  Pipeline:  B[:,j]"
        "  →  [Caphe: V^T mesh]"
        "  →  [Sigma: per-channel scale]"
        "  →  [Caphe: U mesh]"
        "  →  C[:,j]"
    )
    print(
        "  Caphe propagates fields through directional couplers and heated\n"
        "  arms — the circuit IS the matmul engine; user code does not\n"
        "  compute any S[i,k]*input[k]."
    )

    # Mesh 1: Caphe routing at sl≈9.6 um adds Pd, so S1_caphe ≈ g*VT (no extra Pd needed)
    td_mesh_vt = OpticalMeshTimeDomainOperator(
        sl1, sl1b, dp1, dp1b, v1_td, v1b_td, g1_caphe,
        label="Mesh-1 (V^T)", routing_pd=False,
        arm_a=arm_ref_a, arm_b=arm_ref_b,
    )
    td_sigma = SigmaScaler(sigma_vals)
    # Mesh 2: Caphe routing at sl≈27 um does NOT add Pd, so S2_caphe ≈ g*Pd@U@Pd.
    # routing_pd=True applies Pd to input and output so the net effect is U.
    td_mesh_u = OpticalMeshTimeDomainOperator(
        sl2, sl2b, dp2, dp2b, v2_td, v2b_td, g2_caphe,
        label="Mesh-2 (U)", routing_pd=True,
        arm_a=arm_ref_a, arm_b=arm_ref_b,
    )

    print(f"\n  {td_mesh_vt}")
    print(f"  SigmaScaler(vals={sigma_vals.round(4)})")
    print(f"  {td_mesh_u}")

    computer = SVDOpticalComputerTimeDomain(td_mesh_vt, td_sigma, td_mesh_u)

    print("\n  Running Caphe time-domain simulation for each column of B ...")
    C = computer.compute(B_user)
    C_real = C.real
    C_expected = matmul_reference_2x2(A_user, B_user)
    abs_err = np.abs(C_real - C_expected)
    rel_err = relative_error_percent(C_real, C_expected)

    print("\n=== RESULT: C = A @ B ===")
    print_matrix(
        "C  [from Caphe get_time_response — no user-level matrix multiply]",
        C_real,
    )
    print_matrix("Expected C = A @ B (reference)", C_expected)
    print_matrix("Absolute error |C_optical - C_expected|", abs_err)
    print_matrix("Relative error (%)", rel_err)
    print(
        f"\nError margin: max={float(np.max(rel_err)):.4f}%  "
        f"mean={float(np.mean(rel_err)):.4f}%"
    )
    print(
        "\nTo program the physical chip:\n"
        f"  Mesh 1 (V^T):  coupler_straight=[{sl1:.1f}, {sl1b:.1f}] um,"
        f"  heater_v=[{v1_td:.2f}, {v1b_td:.2f}] V\n"
        f"  Mesh 2 (U):    coupler_straight=[{sl2:.1f}, {sl2b:.1f}] um,"
        f"  heater_v=[{v2_td:.2f}, {v2b_td:.2f}] V"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
