# Target-Aware Programming for Dense Optical Matmul

This note explains what **target-aware programming** is, why it can give much
lower error than a generic S-matrix fit, and how to use it safely for real PIC
flows and future scaling.

---

## 1) What is target-aware programming?

In a dense mesh, we usually program the circuit by matching its transfer matrix
to a target matrix:

- **Generic (matrix-aware) objective**:
  - `D_out * S * D_in ~= A`

Where:
- `S` is the measured/simulated mesh transfer matrix,
- `D_out`, `D_in` are diagonal correction matrices (per-channel gain/phase),
- `A` is the intended operator.

Target-aware programming instead optimizes for the **actual final workload**:

- **Target-aware objective**:
  - `D_out * S * D_in * B ~= C_target`
  - where `C_target = A @ B`

This means the optimizer is judged by final output correctness (`C`) instead of
intermediate matrix closeness (`S ~= A`).

Layman analogy:
- Generic mode: tune the instrument to perfect standard pitch.
- Target-aware mode: tune it so this specific song sounds best.

---

## 2) Why did target-aware mode improve error so much?

In this project, dense 4x4 generic fitting gave about `~5.76%` max relative
error for the tested integer matrix multiply, while target-aware mode reduced
it to around `~0.03%`.

Reason:
- Generic fitting minimizes operator mismatch globally.
- But final error depends on:
  - routing-induced mode biases,
  - diagonal amplitude/phase residuals,
  - the structure and scale of the actual `B`.

Target-aware fitting optimizes exactly what we read out, so those residuals are
compensated in the direction that matters for the deployed workload.

---

## 3) Is this a hack, or physically valid?

It is physically valid and common as a **calibration strategy**.

- Not a layout/fabrication hack.
- The PIC topology is unchanged (still true dense mesh, 6 MZIs for 4x4).
- Foundry receives GDS/layout, not optimizer internals.

What changes is only the tuning objective used during programming.

---

## 4) Trade-offs: generic vs target-aware

### Generic matrix-aware (`S ~= A`)

Pros:
- More reusable across many unknown inputs `B`.
- Better as a canonical "operator programming" baseline.

Cons:
- May leave avoidable output error for specific workloads.

### Target-aware (`S*B ~= C`)

Pros:
- Best output quality on known workload(s).
- Excellent for fixed pipelines and deployment-specific calibration.

Cons:
- Can overfit one workload if not validated on others.
- Less "universal" if runtime inputs vary a lot.

Recommended production pattern:
1. Generic programming first (`S ~= A`),
2. optional target-aware fine trim for known deployment distribution.

---

## 5) Why simulation is slow but hardware can still be fast

### Slow in simulation
- Many repeated TD solves,
- objective evaluations over parameter space,
- extra probe runs for calibration.

### Fast on real hardware (inference path)
- Once programmed, optical propagation is one-pass and very fast.
- Main time cost shifts to:
  - initial tuning,
  - periodic drift correction.

So simulation runtime does not imply slow deployed inference.

---

## 6) Why some rows had higher error before target-aware mode

Before target-aware mode, rows 3/4 looked worse because:
- residual channel bias/crosstalk was not minimized directly for final `C`,
- relative-error percentage is harsher on smaller expected magnitudes.

Target-aware objective corrects exactly this by minimizing final output error
itself, not just operator mismatch.

---

## 7) Scaling guidance (4x4 -> 16x16)

Dense unitary meshes scale as:
- MZI count ~ `N(N-1)/2` per mesh.
- 4x4 => 6 MZIs,
- 16x16 => 120 MZIs (per unitary mesh).

For full SVD deployment (`U * Sigma * V^T`), you need two unitary meshes plus
the diagonal stage.

Main bottleneck at scale:
- programming/calibration complexity, not optical inference speed.

Practical scaling strategy:
- cache calibration tables,
- warm-start from previous states,
- hierarchical/blockwise tuning,
- target-aware fine trim near deployment point.

---

## 8) Current project references

- Dense mesh topology class:
  - `optical_matmul_4x4_circuit.py`
  - `ProgrammableDenseClements4x4`
- Dense integer test + objectives:
  - `matmul_4x4_dense_int_test.py`
  - flags:
    - `--target-aware`
    - `--high-accuracy`
    - `--optimize-couplers`
- Dense block sanity script:
  - `run_dense_4x4_blocks.py`

---

## 9) Recommended usage

For best output quality on known matrices:

```bash
cd ~/luceda/TestDesign
export PYTHONPATH="$HOME/luceda/libraries/si_fab_luceda_2026.03.5/ipkiss:$PYTHONPATH"
"$HOME/luceda/envs/ipkiss3/bin/python" matmul_4x4_dense_int_test.py --target-aware
```

For conservative generic operator programming:

```bash
"$HOME/luceda/envs/ipkiss3/bin/python" matmul_4x4_dense_int_test.py
```

Use both and compare to understand robustness vs workload-optimized accuracy.


9. Similarity to GPUs vs ASICs
-------------------------------------------------------
Hardware	                  |Flexibility	  |Efficiency
-------------------------------------------------------
GPU	                        |very high	    |moderate
TPU	                        |medium	        |high
ASIC	                      |low	very      |high
TPU	                        |medium	        |high
Target-aware photonics	    |lower	        |potentially extreme

10. Very important insight

Large AI models already have:

- repeated layers
- repeated statistics
- structured matrices

So even “different models” often share similar operating regions.

Meaning:

- calibration reuse is possible
- partial retuning may suffice

11. The deeper truth

Photonic AI probably will NOT become:

-  universal CPU replacement

Instead it will likely become:

- ultra-efficient inference acceleration for:
- large repeated tensor operations
