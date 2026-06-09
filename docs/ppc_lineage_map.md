# PPC Lineage Map: Luceda Baseline vs This Project

This document maps what comes directly from Luceda PPC training examples and what is added in this repository for optical matrix multiplication.

---

## 1) What is inherited from Luceda PPC examples

The project keeps the same core simulation pattern used in Luceda PPC tutorials:

- Build a testbench using `i3.ConnectComponents`.
- Drive optical inputs with `i3.FunctionExcitation(port_domain=i3.OpticalDomain, ...)`.
- Drive heaters/electrical ports with `i3.FunctionExcitation(port_domain=i3.ElectricalDomain, ...)`.
- Read outputs using `i3.Probe(port_domain=i3.OpticalDomain)`.
- Run propagation using Caphe:
  - `CircuitModel().get_time_response(...)` (time-domain)
  - `CircuitModel().get_smatrix(...)` (frequency-domain)

Reference Luceda examples in local academy install:

- `training/topical_training/ppc/ppc_design/ppc_simulation_test_benches.py`
- `training/topical_training/ppc/example_ppc_simulation.py`

---

## 2) What is added in this project

This repository adds a full compute stack on top of that baseline.

### A) Custom photonic compute cells and meshes

- `optical_matmul_cell.py`: reusable 2x2 MZI compute cell (`OpticalMatmulCell2x2`).
- `optical_matmul_4x4_circuit.py`:
  - Cascade meshes for backward compatibility and 2x2 workflows.
  - True dense Clements 4x4 mesh.
  - Scalable dense `NxN` and 16x16 wrappers.

### B) Matrix-computation algorithms

- SVD-driven programming flow for optical matmul (`A = U * Sigma * V^T`).
- Mesh fitting/programming routines for target transfer behavior.
- Workload-aware optimization (`target-aware`) for minimizing final `C` error.

### C) Calibration and correction layers

- Heater and coupler calibration loops for programmable operation.
- Complex diagonal correction (`D_out`, `D_in`) to absorb routing/phase/amplitude residuals.
- Generic and target-aware fitting modes.
- Multi-stage, multi-restart, and row-priority refinements for 16x16.

### D) Verification harnesses and CLI controls

- Integer matrix test scripts for dense 4x4 and dense 16x16.
- Row-wise, element-wise, max/mean relative error reporting.
- Runtime flags for optimization depth and strategy (`--high-accuracy`, `--target-aware`, etc.).

---

## 3) Relationship summary

- **Derived from Luceda PPC examples:** simulation/testbench mechanics and Caphe APIs.
- **Added by this repo:** architecture generation, matrix math decomposition/programming, optimization strategy, accuracy engineering, and benchmarking workflows.

In short: Luceda provides the photonic simulation framework; this project builds a programmable optical matmul system on top of it.

