# Future Work: Multi-B Calibration-Set Target-Aware Mode

## Goal

Improve robustness of optical matrix programming for realistic workloads (for example, LLM inference) by avoiding overfitting to a single input matrix `B`.

Scope note:

- **In scope:** inference-time programming/calibration robustness.
- **Out of scope:** full photonic training loop design.

Current single-target-aware mode optimizes for one `(B, C_target)` pair.  
Future mode should optimize over a **set of B samples** so the programmed mesh generalizes better across changing inputs.

---

## Problem with Single-B Target-Aware Tuning

When objective uses only one input batch/vector:

- The optimizer may find settings that work extremely well for that case only.
- Error may increase on unseen inputs.
- This is risky for dynamic workloads where activations vary token-by-token.

---

## Proposed Solution: Multi-B Calibration Set

Use a calibration set:

- `B1, B2, ..., Bk` (sampled from expected workload distribution)
- `Ci_target = A @ Bi` for each sample

Optimize mesh and correction terms against all samples jointly.

### Objective (concept)

Minimize a robust aggregate such as:

- mean relative error across all samples
- plus a worst-case penalty term

Example:

`objective = mean_i( rel_err(Bi) ) + lambda * max_i( rel_err(Bi) )`

This reduces overfitting and improves held-out performance.

---

## Implementation Plan

1. **CLI and configuration**
   - Add options like:
     - `--calib-set-size`
     - `--eval-set-size`
     - `--activation-dist` (for synthetic sets)
     - optional dataset file path for real activation dumps

2. **Calibration-set generation/loading**
   - Generate synthetic `B` samples (or load real activation samples).
   - Keep a held-out evaluation set not used during tuning.

3. **Two-stage optimization flow**
   - Stage 1: generic fit (`S ~= A`)
   - Stage 2: multi-B target-aware fine trim (aggregate objective)

4. **Metrics and reporting**
   - Report:
     - mean error
     - p95 error
     - max error
   - Report separately for:
     - calibration set
     - held-out evaluation set

5. **Regression test hooks**
   - Add reproducible seed and small default set sizes for CI-friendly checks.

---

## Expected Benefits

- Better generalization under varying inputs.
- More realistic LLM-style robustness before deployment.
- Lower risk of optimization overfitting artifacts.

---

## Notes for Future Extension

- Add optional per-layer activation statistics ingestion from real model traces.
- Compare multiple robust objectives (mean+max, CVaR-style, row-priority variants).
- Track runtime vs robustness trade-off as mesh size scales.

