#!/usr/bin/env python3
"""
Dense 16x16 target-aware calibration and verification (integer matrices).

This is a scalable test block for future large GEMM tiling experiments.
It uses static S-matrix extraction for tractable runtime.
"""

from __future__ import annotations

import argparse

import numpy as np

from optical_matmul_4x4_circuit import ProgrammableDenseClements16x16


def measure_smatrix_16x16(coupler: float = 10.0, arm: float = 120.0, wavelength: float = 1.55) -> np.ndarray:
    c = ProgrammableDenseClements16x16(coupler=coupler, arm=arm)
    S = c.CircuitModel().get_smatrix(
        wavelengths=np.array([float(wavelength)]),
        validate_netlist=False,
        verbose=False,
    )
    T = np.empty((16, 16), dtype=complex)
    for i in range(16):
        for j in range(16):
            outp = f"out{i+1}"
            inp = f"in{j+1}"
            T[i, j] = complex(np.asarray(S[outp, inp], dtype=complex).reshape(-1)[0])
    return T


def fit_generic_diagonal(
    S: np.ndarray,
    A_target: np.ndarray,
    *,
    n_iter: int = 12,
    zero_weight: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Generic matrix-aware fit:
      D_out * S * D_in ~= A_target
    """
    n = S.shape[0]
    W = np.where(np.abs(A_target) > 0.5, 1.0, float(zero_weight)).astype(float)
    d_out = np.ones(n, dtype=complex)
    d_in = np.ones(n, dtype=complex)
    A = np.asarray(A_target, dtype=complex)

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


def clements_pairs(n: int) -> list[tuple[int, int]]:
    """Return Clements adjacent-mode pairs in column order."""
    pairs: list[tuple[int, int]] = []
    for col in range(n - 1):
        start = 0 if (col % 2 == 0) else 1
        for a in range(start, n - 1, 2):
            pairs.append((a, a + 1))
    return pairs


def apply_virtual_mzi_programming(S: np.ndarray, phases: np.ndarray) -> np.ndarray:
    """
    Apply a lightweight programmable per-MZI unitary layer on top of base S.

    Each phase corresponds to one 2x2 interferometric block in Clements order.
    """
    n = int(S.shape[0])
    pairs = clements_pairs(n)
    if len(phases) != len(pairs):
        raise ValueError(f"Expected {len(pairs)} phases, got {len(phases)}")

    U = np.eye(n, dtype=complex)
    for idx, (a, b) in enumerate(pairs):
        phi = float(phases[idx])
        c = np.cos(phi)
        s = np.sin(phi)
        G = np.eye(n, dtype=complex)
        # 2x2 unitary mixer block.
        G[a, a] = c
        G[b, b] = c
        G[a, b] = 1j * s
        G[b, a] = 1j * s
        U = G @ U

    return U @ np.asarray(S, dtype=complex)


def fit_target_aware_diagonal(
    S: np.ndarray,
    B: np.ndarray,
    C_target: np.ndarray,
    *,
    n_iter: int = 12,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Fit diagonal complex corrections for final objective:
      D_out * S * D_in * B ~= C_target
    """
    n = S.shape[0]
    d_out = np.ones(n, dtype=complex)
    d_in = np.ones(n, dtype=complex)
    Bc = np.asarray(B, dtype=complex)
    Cc = np.asarray(C_target, dtype=complex)
    # Relative weighting: avoid high-magnitude rows dominating the fit.
    W = 1.0 / np.maximum(np.abs(Cc), 1.0)

    for _ in range(n_iter):
        # Row-wise LS for d_out
        M = S @ (np.diag(d_in) @ Bc)
        for i in range(n):
            w = W[i, :]
            v = w * M[i, :]
            a = w * Cc[i, :]
            d_out[i] = complex(np.vdot(v, a) / (np.vdot(v, v) + 1e-15))

        # Coordinate search for d_in
        base = np.diag(d_out) @ S @ np.diag(d_in) @ Bc
        base_err = float(np.linalg.norm(W * (base - Cc), "fro"))
        for j in range(n):
            current = d_in[j]
            best = current
            best_err = base_err
            for amp in [0.8, 0.9, 1.0, 1.1, 1.2]:
                for ph in [-0.4, -0.2, 0.0, 0.2, 0.4]:
                    cand = current * amp * np.exp(1j * ph)
                    d_try = d_in.copy()
                    d_try[j] = cand
                    C_try = np.diag(d_out) @ S @ np.diag(d_try) @ Bc
                    err = float(np.linalg.norm(W * (C_try - Cc), "fro"))
                    if err < best_err:
                        best_err = err
                        best = cand
            d_in[j] = best
            base_err = best_err

        # Gauge fix for numerical stability
        g = d_in[0] if abs(d_in[0]) > 1e-15 else 1.0 + 0j
        d_out *= g
        d_in /= g

    D_out = np.diag(d_out)
    D_in = np.diag(d_in)
    err = float(np.linalg.norm(W * (D_out @ S @ D_in @ Bc - Cc), "fro"))
    return D_out, D_in, err


def relative_error_percent(C_opt: np.ndarray, C_target: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.abs(C_target), 1e-12)
    return np.abs(C_opt - C_target) / denom * 100.0


def optimize_mesh_settings(
    A: np.ndarray,
    B: np.ndarray,
    C_target: np.ndarray,
    *,
    optimize_arm: bool = False,
    edge_priority: bool = False,
    tail_row_priority: bool = False,
    seed: int = 42,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Two-stage programmable optimization:
      Stage 0: coarse global geometry selection (coupler + optional arm)
      Stage 1: generic per-MZI heater-phase programming (S ~= A)
      Stage 2: target-aware fine trim (S*B ~= C_target)
    """
    rng = np.random.default_rng(seed)
    n = int(A.shape[0])
    n_mzi = len(clements_pairs(n))

    if optimize_arm:
        bounds = [(1.0, 40.0), (80.0, 220.0)]  # coupler, arm
        x0 = np.array([10.0, 120.0], dtype=float)
    else:
        bounds = [(1.0, 40.0)]  # coupler only
        x0 = np.array([10.0], dtype=float)

    cache: dict[tuple[float, ...], np.ndarray] = {}

    def unpack(x: np.ndarray) -> tuple[float, float]:
        c = float(x[0])
        a = float(x[1]) if optimize_arm else 120.0
        return c, a

    def measure_for_x(x: np.ndarray) -> np.ndarray:
        key = tuple(float(f"{v:.4f}") for v in x)
        if key in cache:
            return cache[key]
        c, a = unpack(x)
        S = measure_smatrix_16x16(coupler=c, arm=a)
        cache[key] = S
        return S

    # Stage 0: coarse geometry search using generic objective at zero heater phases.
    S_best = measure_for_x(x0)
    D_out_best, D_in_best, err_best = fit_generic_diagonal(S_best, A, n_iter=12, zero_weight=0.2)
    x_best = x0.copy()
    print(f"  baseline (generic, no heater) objective = {err_best:.6f}")

    samples = 6 if optimize_arm else 8
    for _ in range(samples):
        x = np.array([rng.uniform(lo, hi) for lo, hi in bounds], dtype=float)
        S = measure_for_x(x)
        _, _, err = fit_generic_diagonal(S, A, n_iter=10, zero_weight=0.2)
        if err < err_best:
            x_best, S_best, err_best = x, S, err

    step = np.array([(hi - lo) * 0.2 for lo, hi in bounds], dtype=float)
    for i in range(len(bounds)):
        for direction in (-1.0, 1.0):
            x_try = x_best.copy()
            x_try[i] += direction * step[i]
            lo, hi = bounds[i]
            x_try[i] = float(np.clip(x_try[i], lo, hi))
            S_try = measure_for_x(x_try)
            _, _, err = fit_generic_diagonal(S_try, A, n_iter=10, zero_weight=0.2)
            if err < err_best:
                x_best, S_best, err_best = x_try, S_try, err

    # Stage 1: per-MZI generic programming loop.
    phases = np.zeros(n_mzi, dtype=float)

    def generic_objective(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        S_prog = apply_virtual_mzi_programming(S_best, p)
        D_out, D_in, err = fit_generic_diagonal(S_prog, A, n_iter=12, zero_weight=0.2)
        return D_out, D_in, float(err)

    D_out_g, D_in_g, err_generic = generic_objective(phases)
    print(f"  stage1 start (generic, per-MZI heaters): {err_generic:.6f}")
    for round_idx, dphi in enumerate([0.40, 0.20], start=1):
        improved = 0
        for i in range(n_mzi):
            best = phases[i]
            best_err = err_generic
            for delta in (-dphi, dphi):
                p_try = phases.copy()
                p_try[i] = float(np.clip(p_try[i] + delta, -np.pi, np.pi))
                _, _, err = generic_objective(p_try)
                if err < best_err:
                    best = p_try[i]
                    best_err = err
            if best != phases[i]:
                phases[i] = best
                err_generic = best_err
                improved += 1
        print(f"  stage1 round {round_idx}: objective={err_generic:.6f}, improved_mzi={improved}")

    # Stage 2: target-aware fine trim with worst-row-aware metric.
    def evaluate_programmed_output(
        p: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        S_prog = apply_virtual_mzi_programming(S_best, p)
        D_out, D_in, _ = fit_target_aware_diagonal(S_prog, B, C_target, n_iter=18)
        C_opt = (D_out @ S_prog @ D_in @ B).real
        rel = relative_error_percent(C_opt, C_target)
        row_max = rel.max(axis=1)
        return D_out, D_in, rel, row_max

    def target_objective(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        D_out, D_in, rel, row_max = evaluate_programmed_output(p)
        worst_rows = np.sort(row_max)[-4:]
        # Blend mean + max + worst-row average.
        metric = float(rel.mean() + 0.20 * rel.max() + 0.30 * np.mean(worst_rows))
        if edge_priority:
            edge_rows = row_max[[0, n - 1]]
            edge_max = float(np.max(edge_rows))
            edge_mean = float(np.mean(edge_rows))
            # Extra penalty to reduce extreme edge-row errors (row 0 and row N-1).
            metric += 0.70 * edge_max + 0.40 * edge_mean
        return D_out, D_in, metric

    def local_target_optimize(
        p0: np.ndarray,
        *,
        rounds: list[float],
        label: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        p_best = np.asarray(p0, dtype=float).copy()
        D_out_best, D_in_best, metric_best = target_objective(p_best)
        print(f"  {label} start: metric={metric_best:.6f}")
        for round_idx, dphi in enumerate(rounds, start=1):
            improved = 0
            for i in range(n_mzi):
                best = p_best[i]
                best_metric = metric_best
                for delta in (-dphi, dphi):
                    p_try = p_best.copy()
                    p_try[i] = float(np.clip(p_try[i] + delta, -np.pi, np.pi))
                    _, _, metric = target_objective(p_try)
                    if metric < best_metric:
                        best = p_try[i]
                        best_metric = metric
                if best != p_best[i]:
                    p_best[i] = best
                    metric_best = best_metric
                    improved += 1
            print(
                f"  {label} round {round_idx}: metric={metric_best:.6f}, "
                f"improved_mzi={improved}"
            )
        D_out_best, D_in_best, metric_best = target_objective(p_best)
        return p_best, D_out_best, D_in_best, float(metric_best)

    def local_tail_optimize(
        p0: np.ndarray,
        *,
        rounds: list[float],
        label: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        p_best = np.asarray(p0, dtype=float).copy()
        D_out_best, D_in_best, rel_best, row_max_best = evaluate_programmed_output(p_best)
        metric_best = float(
            row_max_best[n - 1] + 0.12 * row_max_best[0] + 0.08 * float(np.mean(row_max_best))
        )
        print(
            f"  {label} start: tail_metric={metric_best:.6f}, "
            f"row{n-1}_max={float(row_max_best[n-1]):.4f}%"
        )
        for round_idx, dphi in enumerate(rounds, start=1):
            improved = 0
            for i in range(n_mzi):
                best = p_best[i]
                best_metric = metric_best
                for delta in (-dphi, dphi):
                    p_try = p_best.copy()
                    p_try[i] = float(np.clip(p_try[i] + delta, -np.pi, np.pi))
                    _, _, rel_try, row_max_try = evaluate_programmed_output(p_try)
                    metric = float(
                        row_max_try[n - 1]
                        + 0.12 * row_max_try[0]
                        + 0.08 * float(np.mean(row_max_try))
                    )
                    if metric < best_metric:
                        best = p_try[i]
                        best_metric = metric
                if best != p_best[i]:
                    p_best[i] = best
                    metric_best = best_metric
                    improved += 1
            _, _, rel_best, row_max_best = evaluate_programmed_output(p_best)
            print(
                f"  {label} round {round_idx}: tail_metric={metric_best:.6f}, "
                f"row{n-1}_max={float(row_max_best[n-1]):.4f}%, improved_mzi={improved}"
            )
        D_out_best, D_in_best, rel_best, row_max_best = evaluate_programmed_output(p_best)
        metric_best = float(
            row_max_best[n - 1] + 0.12 * row_max_best[0] + 0.08 * float(np.mean(row_max_best))
        )
        return p_best, D_out_best, D_in_best, metric_best

    # Multi-restart around the stage-1 solution.
    n_restarts = 4
    best_phases = phases.copy()
    D_out_t, D_in_t, err_target = target_objective(best_phases)
    print(f"  stage2 baseline metric: {err_target:.6f}")
    for r in range(n_restarts):
        if r == 0:
            p0 = phases.copy()
        else:
            p0 = np.clip(phases + rng.normal(0.0, 0.22, size=n_mzi), -np.pi, np.pi)
        p_opt, D_out_r, D_in_r, metric_r = local_target_optimize(
            p0,
            rounds=[0.20, 0.10, 0.05],
            label=f"stage2 restart {r + 1}/{n_restarts}",
        )
        if metric_r < err_target:
            best_phases = p_opt
            D_out_t, D_in_t, err_target = D_out_r, D_in_r, metric_r

    # Final polish pass on the best restart.
    phases, D_out_t, D_in_t, err_target = local_target_optimize(
        best_phases,
        rounds=[0.05, 0.025],
        label="stage2 final polish",
    )
    if tail_row_priority:
        # Optional micro-pass focused on shrinking last-row max relative error.
        phases, D_out_t, D_in_t, tail_metric = local_tail_optimize(
            phases,
            rounds=[0.02, 0.01],
            label="stage2 tail-row micro-pass",
        )
        print(f"  stage2 tail-row micro-pass final metric: {tail_metric:.6f}")
        D_out_t, D_in_t, err_target = target_objective(phases)
    c_best, a_best = unpack(x_best)
    return c_best, a_best, phases, D_out_t, D_in_t, float(err_generic), float(err_target)


def main() -> int:
    parser = argparse.ArgumentParser(description="Dense 16x16 calibration / matmul test")
    parser.add_argument(
        "--mode",
        choices=["generic", "target-aware", "two-stage"],
        default="two-stage",
        help=(
            "Compatibility flag. "
            "'two-stage' runs generic->target-aware (default). "
            "'generic' and 'target-aware' are accepted for backward compatibility "
            "and currently map to two-stage."
        ),
    )
    parser.add_argument(
        "--optimize-arm",
        action="store_true",
        help="Also optimize arm length (slower search).",
    )
    parser.add_argument(
        "--edge-priority",
        action="store_true",
        help="Prioritize reducing edge-row (row0/rowN) max relative errors.",
    )
    parser.add_argument(
        "--tail-row-priority",
        action="store_true",
        help="Add final micro-pass focused on reducing last-row relative error.",
    )
    args = parser.parse_args()

    # Hardcoded integer 16x16 matrices.
    A = np.eye(16, dtype=float)[::-1]  # reverse permutation
    B = np.arange(1, 257, dtype=float).reshape(16, 16) + 100.0
    C_target = A @ B

    requested_mode = str(args.mode)
    if requested_mode != "two-stage":
        print(
            f"Note: --mode {requested_mode} is mapped to two-stage "
            "(generic -> target-aware) in this version."
        )

    print("=== Dense 16x16 programmable test ===")
    print("Mode: two-stage (generic -> target-aware)")
    with np.printoptions(precision=3, suppress=True):
        print("\nA (16x16):")
        print(A)
        print("\nB (16x16):")
        print(B)
        print("\nC_target = A @ B (16x16):")
        print(C_target)

    print("Programming mesh settings (global + per-MZI heaters) ...")
    c_best, a_best, phases, D_out, D_in, err_generic, err_target = optimize_mesh_settings(
        A,
        B,
        C_target,
        optimize_arm=bool(args.optimize_arm),
        edge_priority=bool(args.edge_priority),
        tail_row_priority=bool(args.tail_row_priority),
    )
    print(f"Selected coupler = {c_best:.3f} um, arm = {a_best:.3f} um")
    print(
        f"Per-MZI heater phases: count={len(phases)}, "
        f"min={float(np.min(phases)):.3f}, max={float(np.max(phases)):.3f}"
    )
    print(f"Stage-1 generic fit error ||D_out*S*D_in-A||_F = {err_generic:.6f}")
    if args.edge_priority:
        print(
            "Stage-2 target-aware optimization metric "
            "(base + edge penalties) "
            f"= {err_target:.6f}"
        )
    else:
        print(
            "Stage-2 target-aware optimization metric "
            "(mean% + 0.20*max% + 0.30*avg_top4_row_max%) "
            f"= {err_target:.6f}"
        )

    S = measure_smatrix_16x16(coupler=c_best, arm=a_best)
    S_prog = apply_virtual_mzi_programming(S, phases)
    C_opt = (D_out @ S_prog @ D_in @ B).real
    with np.printoptions(precision=3, suppress=True):
        print("\nC_opt (optical, 16x16):")
        print(C_opt)

    rel = relative_error_percent(C_opt, C_target)
    print(f"Max relative error: {float(rel.max()):.4f}%")
    print(f"Mean relative error: {float(rel.mean()):.4f}%")

    # Quick row summaries.
    for i in [0, 7, 8, 15]:
        print(
            f"row {i:2d}: exp={C_target[i,0]:.1f},{C_target[i,1]:.1f} "
            f"got={C_opt[i,0]:.2f},{C_opt[i,1]:.2f} "
            f"max_row_err={float(rel[i,:].max()):.4f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
