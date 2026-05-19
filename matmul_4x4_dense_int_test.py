#!/usr/bin/env python3
"""
Dense 4x4 one-go optical matmul test with hardcoded integer matrices.

This script uses the true dense Clements 4x4 mesh and propagates each column of
B through Caphe get_time_response (no user-level S[i,k]*x[k] in the optical
compute path). It includes true mesh programming for the 6 MZI heaters:
  1) optimize heater settings to fit a hardcoded integer 4x4 target block,
  2) apply diagonal complex correction as final trim,
  3) run one-go dense optical matmul for B columns.

The optimizer core is generic (dimension-agnostic) and can be reused for future
NxN mesh programming by swapping the objective callback.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import itertools
from dataclasses import dataclass

import numpy as np

from optical_matmul_4x4_circuit import ProgrammableDenseClements4x4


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


_uid_counter = itertools.count()
_MZI_NAMES = ["12", "23", "34", "12b", "23b", "34b"]


def _opt_excitation(amplitude: complex):
    from ipkiss3 import all as i3
    a = complex(amplitude)
    return i3.FunctionExcitation(
        port_domain=i3.OpticalDomain,
        excitation_function=(lambda t, _a=a: _a),
    )


def _elec_excitation(voltage: float):
    from ipkiss3 import all as i3
    v = float(voltage)
    return i3.FunctionExcitation(
        port_domain=i3.ElectricalDomain,
        excitation_function=(lambda t, _v=v: _v),
    )


def run_dense_mesh_time_response(
    input_vec: np.ndarray,
    *,
    couplers: list[float] | None = None,
    heater_cmds: list[float] | None = None,
    arm_length: float = 120.0,
    wavelength: float = 1.55,
    dt: float = 1e-12,
    t1: float = 5e-11,
) -> np.ndarray:
    """Propagate a 4-element vector through the dense 4x4 mesh via TD simulation."""
    from ipkiss3 import all as i3

    if couplers is None:
        couplers = [10.0] * 6
    if heater_cmds is None:
        heater_cmds = [0.0] * 6
    c12, c23, c34, c12b, c23b, c34b = [float(x) for x in couplers]

    uid = next(_uid_counter)
    mesh = ProgrammableDenseClements4x4(
        name=f"dense4_td_{uid}",
        coupler_12=c12, coupler_23=c23, coupler_34=c34,
        coupler_12b=c12b, coupler_23b=c23b, coupler_34b=c34b,
        arm_12=arm_length, arm_23=arm_length, arm_34=arm_length,
        arm_12b=arm_length, arm_23b=arm_length, arm_34b=arm_length,
    )

    b = [complex(input_vec[i]) for i in range(4)]
    child_cells = {
        "mesh": mesh,
        "src1": _opt_excitation(b[0]),
        "src2": _opt_excitation(b[1]),
        "src3": _opt_excitation(b[2]),
        "src4": _opt_excitation(b[3]),
        "probe1": i3.Probe(port_domain=i3.OpticalDomain),
        "probe2": i3.Probe(port_domain=i3.OpticalDomain),
        "probe3": i3.Probe(port_domain=i3.OpticalDomain),
        "probe4": i3.Probe(port_domain=i3.OpticalDomain),
    }

    links = [
        ("src1:out", "mesh:in1"),
        ("src2:out", "mesh:in2"),
        ("src3:out", "mesh:in3"),
        ("src4:out", "mesh:in4"),
        ("mesh:out1", "probe1:in"),
        ("mesh:out2", "probe2:in"),
        ("mesh:out3", "probe3:in"),
        ("mesh:out4", "probe4:in"),
    ]

    # Signed heater command: +v heats top arm, -v heats bottom arm.
    for idx, nm in enumerate(_MZI_NAMES):
        cmd = float(heater_cmds[idx])
        v_top = cmd if cmd > 0 else 0.0
        v_bot = -cmd if cmd < 0 else 0.0
        for arm in ["top", "bot"]:
            p_name = f"v{nm}_{arm}_p"
            n_name = f"v{nm}_{arm}_n"
            child_cells[p_name] = _elec_excitation(v_top if arm == "top" else v_bot)
            child_cells[n_name] = _elec_excitation(0.0)
            links.append((f"{p_name}:out", f"mesh:elec_{nm}_{arm}_1"))
            links.append((f"{n_name}:out", f"mesh:elec_{nm}_{arm}_2"))

    testbench = i3.ConnectComponents(
        name=f"dense4_tb_{uid}",
        child_cells=child_cells,
        links=links,
    )

    with _silence_caphe():
        result = testbench.CircuitModel().get_time_response(
            t0=0.0, dt=dt, t1=t1,
            center_wavelength=wavelength,
            validate_netlist=False,
            verbose=False,
        )

    return np.array(
        [
            complex(result["probe1"][-1]),
            complex(result["probe2"][-1]),
            complex(result["probe3"][-1]),
            complex(result["probe4"][-1]),
        ],
        dtype=complex,
    )


def measure_td_smatrix_4x4(
    *,
    couplers: list[float] | None = None,
    heater_cmds: list[float] | None = None,
) -> np.ndarray:
    """Measure 4x4 dense-mesh S by injecting the standard basis vectors."""
    S = np.empty((4, 4), dtype=complex)
    for j in range(4):
        e = np.zeros(4, dtype=complex)
        e[j] = 1.0 + 0j
        S[:, j] = run_dense_mesh_time_response(e, couplers=couplers, heater_cmds=heater_cmds)
    return S


def measure_td_smatrix_subset(
    cols: list[int],
    *,
    couplers: list[float] | None = None,
    heater_cmds: list[float] | None = None,
) -> np.ndarray:
    """Measure only selected columns of the 4x4 dense-mesh S matrix."""
    S = np.zeros((4, 4), dtype=complex)
    for j in cols:
        e = np.zeros(4, dtype=complex)
        e[j] = 1.0 + 0j
        S[:, j] = run_dense_mesh_time_response(e, couplers=couplers, heater_cmds=heater_cmds)
    return S


def fit_complex_diagonal_correction(
    S: np.ndarray,
    A: np.ndarray,
    *,
    n_iter: int = 20,
    zero_weight: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Alternating least-squares fit for complex diagonal correction:
      D_out @ S @ D_in ~= A
    where D_out and D_in are complex diagonal (amp + phase).
    """
    W = np.where(np.abs(A) > 0.5, 1.0, float(zero_weight)).astype(float)
    d_out = np.ones(4, dtype=complex)
    d_in = np.ones(4, dtype=complex)

    for _ in range(n_iter):
        # Solve row-wise for d_out with current d_in
        for i in range(4):
            v = S[i, :] * d_in
            wv = W[i, :] * v
            wa = W[i, :] * A[i, :]
            num = np.vdot(wv, wa)
            den = np.vdot(wv, wv) + 1e-15
            d_out[i] = complex(num / den)

        # Solve column-wise for d_in with current d_out
        for j in range(4):
            w = d_out * S[:, j]
            ww = W[:, j] * w
            wa = W[:, j] * A[:, j]
            num = np.vdot(ww, wa)
            den = np.vdot(ww, ww) + 1e-15
            d_in[j] = complex(num / den)

        # Gauge fix: absorb d_in[0] into d_out so d_in[0] stays 1
        g = d_in[0] if abs(d_in[0]) > 1e-15 else 1.0 + 0j
        d_out *= g
        d_in /= g

    D_out = np.diag(d_out)
    D_in = np.diag(d_in)
    err = float(np.linalg.norm(D_out @ S @ D_in - A, "fro"))
    return D_out, D_in, err


def fit_complex_diagonal_correction_nxn(
    S: np.ndarray,
    A: np.ndarray,
    *,
    n_iter: int = 20,
    zero_weight: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Generic NxN version of diagonal complex trim:
      D_out @ S @ D_in ~= A.
    """
    n = int(S.shape[0])
    W = np.where(np.abs(A) > 0.5, 1.0, float(zero_weight)).astype(float)
    d_out = np.ones(n, dtype=complex)
    d_in = np.ones(n, dtype=complex)

    for _ in range(n_iter):
        for i in range(n):
            v = S[i, :] * d_in
            wv = W[i, :] * v
            wa = W[i, :] * A[i, :]
            d_out[i] = complex(np.vdot(wv, wa) / (np.vdot(wv, wv) + 1e-15))
        for j in range(n):
            v = d_out * S[:, j]
            wv = W[:, j] * v
            wa = W[:, j] * A[:, j]
            d_in[j] = complex(np.vdot(wv, wa) / (np.vdot(wv, wv) + 1e-15))
        g = d_in[0] if abs(d_in[0]) > 1e-15 else 1.0 + 0j
        d_out *= g
        d_in /= g

    D_out = np.diag(d_out)
    D_in = np.diag(d_in)
    err = float(np.linalg.norm(D_out @ S @ D_in - A, "fro"))
    return D_out, D_in, err


def fit_complex_diagonal_for_matmul_nxn(
    S: np.ndarray,
    B: np.ndarray,
    C_target: np.ndarray,
    *,
    n_iter: int = 20,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Target-aware diagonal fit for final matmul output:
      D_out @ S @ D_in @ B ~= C_target
    """
    n = int(S.shape[0])
    B = np.asarray(B, dtype=complex)
    C_target = np.asarray(C_target, dtype=complex)
    d_out = np.ones(n, dtype=complex)
    d_in = np.ones(n, dtype=complex)

    for _ in range(n_iter):
        # Update d_out row-wise
        M = S @ (np.diag(d_in) @ B)
        for i in range(n):
            v = M[i, :]
            a = C_target[i, :]
            d_out[i] = complex(np.vdot(v, a) / (np.vdot(v, v) + 1e-15))

        # Update d_in via finite-difference coordinate search (small n => robust)
        base = np.diag(d_out) @ S @ np.diag(d_in) @ B
        base_err = float(np.linalg.norm(base - C_target, "fro"))
        for j in range(n):
            current = d_in[j]
            best = current
            best_err = base_err
            # Probe small amplitude/phase perturbations around current coefficient
            for amp in [0.85, 1.0, 1.15]:
                for ph in [-0.25, 0.0, 0.25]:
                    cand = current * amp * np.exp(1j * ph)
                    d_try = d_in.copy()
                    d_try[j] = cand
                    C_try = np.diag(d_out) @ S @ np.diag(d_try) @ B
                    err = float(np.linalg.norm(C_try - C_target, "fro"))
                    if err < best_err:
                        best = cand
                        best_err = err
            d_in[j] = best
            base_err = best_err

        # Gauge fix
        g = d_in[0] if abs(d_in[0]) > 1e-15 else 1.0 + 0j
        d_out *= g
        d_in /= g

    D_out = np.diag(d_out)
    D_in = np.diag(d_in)
    err = float(np.linalg.norm(D_out @ S @ D_in @ B - C_target, "fro"))
    return D_out, D_in, err


@dataclass
class ProgramResult:
    x_best: np.ndarray
    obj_best: float
    eval_count: int


def optimize_parameters_generic(
    objective,
    bounds: list[tuple[float, float]],
    *,
    x0: np.ndarray | None = None,
    random_samples: int = 8,
    coord_rounds: int = 2,
    seed: int = 42,
) -> ProgramResult:
    """
    Generic derivative-free optimizer (future NxN reusable core).

    Strategy:
      1) random sampling in bounds,
      2) coordinate descent with shrinking step.
    """
    rng = np.random.default_rng(seed)
    dim = len(bounds)
    if x0 is None:
        x0 = np.array([(lo + hi) * 0.5 for lo, hi in bounds], dtype=float)
    x_best = np.array(x0, dtype=float)
    obj_best = float(objective(x_best))
    eval_count = 1

    for _ in range(random_samples):
        x = np.array([rng.uniform(lo, hi) for lo, hi in bounds], dtype=float)
        f = float(objective(x))
        eval_count += 1
        if f < obj_best:
            x_best, obj_best = x, f

    step = np.array([(hi - lo) * 0.20 for lo, hi in bounds], dtype=float)
    for _ in range(coord_rounds):
        improved = False
        for i in range(dim):
            for direction in (-1.0, 1.0):
                x_try = x_best.copy()
                x_try[i] += direction * step[i]
                lo, hi = bounds[i]
                x_try[i] = float(np.clip(x_try[i], lo, hi))
                f = float(objective(x_try))
                eval_count += 1
                if f < obj_best:
                    x_best, obj_best = x_try, f
                    improved = True
        if not improved:
            step *= 0.5
    return ProgramResult(x_best=x_best, obj_best=float(obj_best), eval_count=eval_count)


class Dense4x4Operator:
    """Calibrated dense 4x4 optical operator wrapper."""

    def __init__(
        self,
        D_out: np.ndarray,
        D_in: np.ndarray,
        *,
        couplers: list[float] | None = None,
        heater_cmds: list[float] | None = None,
    ):
        self.D_out = np.array(D_out, dtype=complex)
        self.D_in = np.array(D_in, dtype=complex)
        self.couplers = [10.0] * 6 if couplers is None else [float(x) for x in couplers]
        self.heater_cmds = [0.0] * 6 if heater_cmds is None else [float(x) for x in heater_cmds]

    def apply(self, vec: np.ndarray) -> np.ndarray:
        in_corr = self.D_in @ np.asarray(vec, dtype=complex)
        raw = run_dense_mesh_time_response(
            in_corr,
            couplers=self.couplers,
            heater_cmds=self.heater_cmds,
        )
        return self.D_out @ raw


def program_dense_4x4_mesh_to_target(
    A_target: np.ndarray,
    *,
    optimize_couplers: bool = False,
    high_accuracy: bool = False,
    B_target: np.ndarray | None = None,
    C_target: np.ndarray | None = None,
) -> tuple[list[float], list[float], np.ndarray, np.ndarray, float]:
    """
    Program dense 4x4 mesh:
      optimize 6 heater commands (and optionally 6 couplers),
      then apply final complex diagonal trim.
    """
    A_target = np.asarray(A_target, dtype=complex)
    use_target_aware = (B_target is not None) and (C_target is not None)
    if use_target_aware:
        B_target = np.asarray(B_target, dtype=complex)
        C_target = np.asarray(C_target, dtype=complex)

    objective_cols = [0, 1, 2, 3]
    coarse_cols = [0, 2]
    cache: dict[tuple[float, ...], float] = {}
    smat_cache: dict[tuple[float, ...], np.ndarray] = {}
    eval_counter = [0]

    heater_bounds = [(-5.0, 5.0)] * 6
    coupler_bounds = [(1.0, 40.0)] * 6
    if optimize_couplers:
        bounds = coupler_bounds + heater_bounds
        x0 = np.array([10.0] * 6 + [0.0] * 6, dtype=float)
    else:
        bounds = heater_bounds
        x0 = np.zeros(6, dtype=float)

    def unpack(x: np.ndarray) -> tuple[list[float], list[float]]:
        if optimize_couplers:
            couplers = [float(v) for v in x[:6]]
            heaters = [float(v) for v in x[6:12]]
        else:
            couplers = [10.0] * 6
            heaters = [float(v) for v in x[:6]]
        return couplers, heaters

    def objective(x: np.ndarray) -> float:
        key = tuple(float(f"{v:.4f}") for v in x)
        if key in cache:
            return cache[key]
        couplers, heaters = unpack(x)
        S = measure_td_smatrix_subset(objective_cols, couplers=couplers, heater_cmds=heaters)
        if use_target_aware:
            _, _, err = fit_complex_diagonal_for_matmul_nxn(S, B_target, C_target, n_iter=12)
        else:
            _, _, err = fit_complex_diagonal_correction_nxn(S, A_target, n_iter=20, zero_weight=0.2)
        cache[key] = float(err)
        smat_cache[key] = S
        eval_counter[0] += 1
        if eval_counter[0] % 2 == 0:
            print(f"  [program] eval {eval_counter[0]:3d}: objective={float(err):.6f}")
        return float(err)

    def objective_coarse(x: np.ndarray) -> float:
        key = ("coarse",) + tuple(float(f"{v:.4f}") for v in x)
        if key in cache:
            return cache[key]
        couplers, heaters = unpack(x)
        S = measure_td_smatrix_subset(coarse_cols, couplers=couplers, heater_cmds=heaters)
        if use_target_aware:
            _, _, err = fit_complex_diagonal_for_matmul_nxn(S, B_target, C_target, n_iter=10)
        else:
            _, _, err = fit_complex_diagonal_correction_nxn(S, A_target, n_iter=20, zero_weight=0.2)
        cache[key] = float(err)
        eval_counter[0] += 1
        if eval_counter[0] % 4 == 0:
            print(f"  [program coarse] eval {eval_counter[0]:3d}: objective={float(err):.6f}")
        return float(err)

    print("Programming dense mesh: optimizing heater settings ...")
    baseline_x = x0.copy()
    baseline_obj = objective(baseline_x)
    print(f"  [program] baseline objective (zero heaters) = {baseline_obj:.6f}")

    if high_accuracy:
        print("  [program] high-accuracy mode enabled")
        candidates: list[np.ndarray] = [baseline_x.copy()]

        for seed in (42, 7):
            r = optimize_parameters_generic(
                objective_coarse,
                bounds,
                x0=x0,
                random_samples=8,
                coord_rounds=2,
                seed=seed,
            )
            candidates.append(r.x_best.copy())

        # Full-objective re-ranking of coarse winners and local perturbations.
        rng = np.random.default_rng(123)
        step = np.array([(hi - lo) * 0.08 for lo, hi in bounds], dtype=float)
        pool: list[np.ndarray] = []
        for c in candidates:
            pool.append(c)
            for _ in range(2):
                x = c + rng.normal(0.0, 1.0, size=len(bounds)) * step
                for i, (lo, hi) in enumerate(bounds):
                    x[i] = float(np.clip(x[i], lo, hi))
                pool.append(x)

        best_x = baseline_x
        best_obj = baseline_obj
        full_eval_idx = 0
        for cand in pool:
            full_eval_idx += 1
            f = objective(cand)
            print(f"  [program full] candidate {full_eval_idx:2d}/{len(pool)} -> {f:.6f}")
            if f < best_obj:
                best_obj = float(f)
                best_x = cand.copy()

        # One local full-objective polish around the best candidate.
        x_polish = optimize_parameters_generic(
            objective,
            bounds,
            x0=best_x,
            random_samples=0,
            coord_rounds=1,
            seed=11,
        )
        if x_polish.obj_best < best_obj:
            best_obj = float(x_polish.obj_best)
            best_x = x_polish.x_best.copy()

        result = ProgramResult(x_best=best_x, obj_best=best_obj, eval_count=eval_counter[0])
    else:
        result = optimize_parameters_generic(
            objective,
            bounds,
            x0=x0,
            random_samples=4,
            coord_rounds=1,
            seed=42,
        )
        if baseline_obj <= result.obj_best:
            print("  [program] keeping baseline settings (optimization did not improve objective).")
            best_x = baseline_x
            best_obj = baseline_obj
        else:
            best_x = result.x_best
            best_obj = result.obj_best
    couplers_best, heaters_best = unpack(best_x)
    # Final full S-matrix measurement at best settings (all 4 TD probes).
    S_best = measure_td_smatrix_4x4(couplers=couplers_best, heater_cmds=heaters_best)

    if use_target_aware:
        D_out, D_in, fit_err = fit_complex_diagonal_for_matmul_nxn(
            S_best,
            B_target,
            C_target,
            n_iter=20,
        )
        print(f"  Final trim fit ||D_out*S*D_in*B-C||_F: {fit_err:.6f}")
    else:
        D_out, D_in, fit_err = fit_complex_diagonal_correction_nxn(
            S_best,
            A_target,
            n_iter=30,
            zero_weight=0.2,
        )
        print(f"  Final trim fit ||D_out*S*D_in-A||_F: {fit_err:.6f}")
    print(f"  Optimization evaluations: {result.eval_count}")
    print(f"  Best objective (pre-final-trim): {best_obj:.6f}")
    return couplers_best, heaters_best, D_out, D_in, float(fit_err)


def main() -> int:
    parser = argparse.ArgumentParser(description="Dense 4x4 one-go optical integer matmul test")
    parser.add_argument(
        "--high-accuracy",
        action="store_true",
        help="Run slower multi-stage optimization for lower error.",
    )
    parser.add_argument(
        "--optimize-couplers",
        action="store_true",
        help="Also optimize coupler lengths (slower, larger search space).",
    )
    parser.add_argument(
        "--target-aware",
        action="store_true",
        help="Optimize directly for final C error (D_out*S*D_in*B ~= C).",
    )
    args = parser.parse_args()

    # Hardcoded integer 4x4 matrices (A is dense-mesh-friendly permutation block).
    A_int = np.array(
        [
            [0, 0, 0, 1],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
        ],
        dtype=float,
    )
    B_int = np.array(
        [
            [101, 102, 103, 104],
            [121, 122, 123, 124],
            [141, 142, 143, 144],
            [161, 162, 163, 164],
        ],
        dtype=float,
    )
    C_target = A_int @ B_int

    print("=== Dense 4x4 one-go integer matmul test ===")
    print("\nA (hardcoded int 4x4):")
    print(A_int.astype(int))
    print("\nB (hardcoded int 4x4):")
    print(B_int.astype(int))
    print("\nExpected C = A @ B:")
    print(C_target.astype(int))

    couplers, heaters, D_out, D_in, fit_err = program_dense_4x4_mesh_to_target(
        A_int.astype(complex),
        optimize_couplers=bool(args.optimize_couplers),
        high_accuracy=bool(args.high_accuracy),
        B_target=B_int.astype(complex) if bool(args.target_aware) else None,
        C_target=C_target.astype(complex) if bool(args.target_aware) else None,
    )
    print(f"Using couplers: {[round(x, 2) for x in couplers]} um")
    print(f"Using heater cmds: {[round(x, 3) for x in heaters]} V (signed top/bottom)")

    op = Dense4x4Operator(
        D_out=D_out,
        D_in=D_in,
        couplers=couplers,
        heater_cmds=heaters,
    )
    C_opt = np.empty((4, 4), dtype=complex)
    print("Running optical one-go propagation for each column of B ...")
    for j in range(4):
        C_opt[:, j] = op.apply(B_int[:, j].astype(complex))

    print("\nC (optical, real part):")
    with np.printoptions(precision=3, suppress=True):
        print(C_opt.real)

    print("\nPer-element relative error:")
    max_rel = 0.0
    for i in range(4):
        parts = []
        for j in range(4):
            exp = float(C_target[i, j])
            got = float(C_opt.real[i, j])
            rel = abs(got - exp) / (abs(exp) + 1e-12) * 100.0
            max_rel = max(max_rel, rel)
            parts.append(f"C[{i},{j}] exp={exp:5.1f} got={got:7.2f} err={rel:5.2f}%")
        print("  " + " | ".join(parts))
    print(f"\nMax relative error: {max_rel:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
