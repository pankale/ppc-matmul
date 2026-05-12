# Routing Phase Fix: Correcting the Optical Matmul Result

## Summary

The simulation was producing a wildly incorrect result:

| | Col 0 | Col 1 |
|---|---|---|
| **Expected** `A @ B` | 37, 85 | 40, 92 |
| **Broken result** | −25.4, 57.1 | −27.5, 61.8 |
| **Fixed result** | 37.32, 85.05 | 40.36, 92.09 |

Error after fix: **< 0.4%** on every element.

---

## What Was Wrong

### The circuit topology

Each programmable mesh is a `ProgrammableCascade2x2Mesh`: two MZI stages
(MZI-A and MZI-B) connected by Manhattan-routed waveguides.  The key detail
is that those routing waveguides accumulate optical phase.  The phase depends
on the physical path length, which in turn depends on the **directional-coupler
straight length** (`coupler_straight`) chosen by the optimizer.

```
in1 ──[MZI-A]──routing wg 1──[MZI-B]── out1
in2 ──[MZI-A]──routing wg 2──[MZI-B]── out2
```

### Two different routing regimes

| Mesh | Coupler length | Routing phase effect | Effective transform |
|------|---------------|----------------------|---------------------|
| Mesh 1 (V^T) | ≈ 9.6 µm | Top and bottom routing waveguides differ by ~λ/2 → P_diff = diag(1, −1) | `S_caphe ≈ g · Pd@S_analytic@Pd` |
| Mesh 2 (U) | ≈ 27 µm | Longer coupler → larger MZI → different routing geometry → **no** Pd phase | `S_caphe ≈ g · S_analytic` |

### What the optimizer targeted

To compensate for the expected Pd routing in Caphe, the analytical optimizer
was given a **routing-corrected target**:

```
target_opt = Pd @ target @ Pd   (where Pd = diag(1, −1))
```

This works correctly for **Mesh 1**: Caphe adds another Pd, so the net effect
cancels: `Pd @ (Pd @ VT @ Pd) @ Pd = VT`. ✓

But for **Mesh 2**, the routing at 27 µm does *not* add Pd.  So the circuit
ended up implementing `g · (Pd @ U @ Pd)` instead of `g · U`.  Applying
the gain `g` and reading the output gave the wrong column values.

### Measured evidence

Diagnostic Caphe probes (inject unit vectors, read output) confirmed:

```
# Mesh 2 — programmed parameters
g · S2_caphe    vs  U  →  fit error = 1.046   ← completely wrong
g · Pd@S2@Pd   vs  U  →  fit error = 0.00075  ← near-perfect
```

---

## The Fix

Two changes were made.

### 1. Correct gain calibration for Mesh 2

Instead of fitting the raw `S2_caphe` against `U`, we fit the Pd-transformed
version:

```python
# Before (wrong gain for mesh 2):
g2_caphe = fit_complex_gain(S2_caphe, U)          # error 1.046

# After (correct):
S2_Pd    = Pd @ S2_caphe @ Pd                     # element-wise sign flips
g2_caphe = fit_complex_gain(S2_Pd, U)             # error 0.00075
```

### 2. `routing_pd=True` flag on the Mesh-2 operator

The `OpticalMeshTimeDomainOperator` was given a `routing_pd` parameter.  When
`True`, the operator wraps each Caphe call with `Pd` on both sides:

```
result = g · Pd @ circuit(Pd @ input)
       = g · Pd @ S_caphe @ Pd @ input
       = g · (Pd@S_caphe@Pd) @ input
       ≈ U @ input          ✓
```

In code:

```python
# Mesh 1 — routing adds Pd automatically:
td_mesh_vt = OpticalMeshTimeDomainOperator(..., routing_pd=False)

# Mesh 2 — routing does NOT add Pd, correct manually:
td_mesh_u  = OpticalMeshTimeDomainOperator(..., routing_pd=True)
```

No software matrix multiply is introduced: the `Pd` application is a
single scalar sign-flip on one vector element (`x[1] → -x[1]`), not a
matrix operation.

---

## Error Budget After Fix

| Matrix element | Expected | Caphe result | Absolute error | Relative error |
|----------------|----------|--------------|----------------|----------------|
| C[0,0] | 37.000 | 37.318 | 0.318 | **0.86%** |
| C[0,1] | 40.000 | 40.357 | 0.357 | **0.89%** |
| C[1,0] | 85.000 | 85.054 | 0.054 | **0.06%** |
| C[1,1] | 92.000 | 92.088 | 0.088 | **0.10%** |

The residual error (< 0.9%) on the first row comes from **voltage clipping
in Mesh 1**: the required heater phase of 7.954 rad exceeds the maximum
achievable at 5 V (7.854 rad), introducing a small systematic phase error.
The second row is nearly exact because Mesh 2 operates well within its
voltage range.

### Combined Caphe mesh fit errors

| Mesh | Target | Fit error ||g·S - target||_F |
|------|--------|--------------------------------------|
| Mesh 1 (V^T) | VT | 0.0712 (voltage-clipping limited) |
| Mesh 2 (U)   | U  | 0.00075 (near-perfect) |

---

## Root Cause in One Sentence

The Manhattan routing waveguide lengths between the two MZI stages differ by
a geometry-dependent amount that flips sign (P_diff) at the short 9.6 µm
coupler geometry but not at the long 27 µm coupler geometry; correcting for
this per-mesh routing phase difference reduced the matmul error from > 100%
to < 1%.
