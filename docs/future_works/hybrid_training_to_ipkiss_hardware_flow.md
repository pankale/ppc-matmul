# Future Work: Hybrid Training-to-Hardware Flow

## Objective

Define a practical path for **inference-stage deployment** that combines:

- **Abstract ONN simulation** (Neuroptica-style, fast, scalable), and
- **Physical mesh programming/verification** (IPKISS/Caphe, PDK-aware, realistic),

while keeping full photonic training out of scope for now.

## Current scope boundary

- **In scope now:** inference, calibration, programming, verification, drift handling.
- **Out of scope now:** end-to-end photonic training loops.

---

## Why this is needed

Current work is strong on physical calibration and matmul correctness for fixed operators.
For inference deployment, we still need:

- robustness to real hardware non-idealities,
- deterministic mapping from pre-trained weights/operators to heater/coupler settings,
- a stable runtime control policy.

---

## Proposed end-to-end pipeline

## 1) Abstract model-prep stage (fast loop)

- Prepare pre-trained network layers in an abstract optical simulator (or PyTorch bridge).
- Support mesh topology variants (Reck/Clements/Diamond-like).
- Optionally run robustness analysis sweeps:
  - phase perturbation sensitivity,
  - insertion-loss sensitivity,
  - quantization sensitivity.

**Outputs per layer/block:**

- target linear operators (complex matrices),
- decomposition metadata (unitary + scaling factors),
- optional confidence/importance stats for robust mapping.

## 2) Operator decomposition and blocking

- Partition model weights into photonic-block-compatible operators (e.g., 4x4/16x16 tiles).
- Decompose each operator into realizable photonic forms:
  - `A = U * Sigma * V^T` or equivalent mesh parameterization.
- Produce a deployment manifest per block.

## 3) Hardware mapping stage (IPKISS/Caphe)

- Map each block target to physical mesh instances.
- Run programming/calibration:
  - generic mesh fit (`S ~= A`),
  - calibration-set target-aware fit (multi-B),
  - optional edge/tail priority passes when needed.
- Export hardware control payloads:
  - heater commands,
  - coupler settings,
  - diagonal correction terms.

Note: physical PIC hardware does **not** auto-program itself for target operators.
Control electronics and software must set heater/coupler commands and maintain them.

## 4) Physical verification stage

- Evaluate on held-out input sets through Caphe-level simulation.
- Report:
  - mean / p95 / max relative error,
  - row/column outlier statistics,
  - power/loss budget metrics.
- Feed residual error signatures back to Stage 1 model-prep/robustness analysis.

---

## Data interfaces (to standardize)

## A) Abstract -> Hardware mapping interface

- `layer_id`
- `mesh_topology`
- `operator_target` (complex matrix/tiled blocks)
- `decomposition_type` and parameters
- `calib_set_spec` (distribution or explicit sample file)
- constraints (heater bounds, coupler bounds, precision limits)

## B) Hardware -> Abstract feedback interface

- programmed mesh parameters
- achieved transfer matrices
- held-out error metrics
- sensitivity maps (which blocks are most unstable)

---

## Implementation milestones

1. Define JSON schema for the two interfaces above.
2. Add export utilities from abstract simulator outputs into that schema.
3. Add import/runner in IPKISS scripts to consume manifest and execute calibration.
4. Add automated held-out evaluation and report generator.
5. Add hardware-aware residual compensation hook (without full photonic retraining).

---

## Risks and mitigations

- **Risk:** Abstract simulator assumptions diverge from physical model.  
  **Mitigation:** Regularly close loop with Caphe-held-out metrics and residual-aware compensation.

- **Risk:** Runtime too high for full-network physical verification.  
  **Mitigation:** Use sampled block verification and prioritized calibration on sensitive blocks.

- **Risk:** Overfitting calibration to narrow workloads.  
  **Mitigation:** Use multi-B calibration sets and separate held-out validation sets.

---

## Success criteria

- Same pre-trained model can be mapped to IPKISS meshes via one reproducible manifest flow.
- Physical held-out error remains within target budget for representative workloads.
- Calibration and compensation loops converge without manual per-block intervention.

