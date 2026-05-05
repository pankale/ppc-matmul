# Design Document: Optical Matrix Multiplication on a Programmable Photonic Circuit

**Project:** `ppc-matmul`
**Platform:** Luceda IPKISS 2026.03 / si_fab PDK / Caphe circuit simulator
**Repository:** https://github.com/pankale/ppc-matmul

---

## 1. Overview

### What problem does this solve?

Matrix multiplication is one of the most fundamental operations in computing.
It drives artificial intelligence, scientific simulation, signal processing,
and computer graphics. On a conventional processor it is performed by executing
millions of individual multiply-and-add instructions, consuming time and
electrical power.

This project demonstrates that a **beam of light passing through a silicon
photonic chip can perform the same multiplication physically** — not as a
sequence of digital instructions but as a single electromagnetic wave
interaction. The result emerges at the output ports of the chip at the speed
of light, with no arithmetic performed in software.

### What does the circuit compute?

Given a 2×2 matrix **A** (programmed into the chip once by setting heater
voltages) and a 2×2 input matrix **B** (encoded as laser beam amplitudes),
the circuit produces:

```
C = A × B
```

Default values used in the code:

```
A = [[1, 2],      B = [[11, 12],      C = A×B = [[ 37,  40],
     [3, 4]]           [13, 14]]                  [ 85,  92]]
```

---

## 2. Background and Key Concepts

### 2.1 Waveguide

A waveguide is a microscopic channel (≈500 nm wide) etched into a silicon
chip that confines and guides light, in the same way that an optical fibre
guides light but on a silicon surface. Light travels through waveguides
without spreading out.

### 2.2 Directional Coupler (DC)

When two waveguides run close together (within ≈200 nm), light leaks from
one into the other through a phenomenon called **evanescent coupling**. By
controlling the length of the parallel section (`coupler_straight`), you
control exactly how much light crosses over — from 0% to 100%. This is the
fundamental beam-splitter/mixer on a photonic chip.

### 2.3 Phase Shifter (Heated Waveguide)

A resistive heater made of titanium nitride (TiN) sits on top of a
waveguide. Applying a voltage heats the silicon beneath it. Silicon's
refractive index (the measure of how fast light travels through it) changes
with temperature — this is called the **thermo-optic effect**. A higher
refractive index slows the light down, which shifts the phase of the light
wave (delays its peaks and troughs). This phase shift is the tuning knob
that programmes the circuit.

### 2.4 Mach-Zehnder Interferometer (MZI)

An MZI is the core building block of all programmable photonic processors:

```
     in1 ──┐                          ┌── out1
            ╠═ Coupler 1 ═╗ top arm ╔═ Coupler 2 ╣
     in2 ──┘              ╚ bot arm ╝              └── out2
```

Light enters at `in1` and `in2`, is split by the first coupler, travels
through two arms (one of which has a heater), then recombines at the second
coupler. Depending on whether the two beams arrive **in phase** (peaks
aligned) or **out of phase** (peaks cancel troughs), the output at `out1`
and `out2` varies continuously. This interference is the mathematical
operation — no computation is performed in software.

The 2×2 scattering matrix (S-matrix) of one MZI, where `t` and `κ` are the
through and cross-coupling amplitudes and `Δφ` is the heater phase shift, is:

```
T = [ t² − κ²·e^(iΔφ)        i·t·κ·(1 + e^(iΔφ)) ]
    [ i·t·κ·(1 + e^(iΔφ))   −κ² + t²·e^(iΔφ)     ]
```

By choosing `coupler_straight` (sets t and κ) and heater voltage (sets Δφ)
this matrix can be tuned to any 2×2 unitary transformation.

### 2.5 S-matrix (Scattering Matrix)

The S-matrix describes how an optical circuit mixes its input fields to
produce output fields. Entry `S[i, k]` is the complex amplitude of the
field at output port `i` when port `k` alone is excited. For a lossless
(energy-conserving) circuit the S-matrix is **unitary** (its rows and
columns are orthonormal).

### 2.6 Unitary Matrix

A unitary matrix preserves the total energy of the vector it operates on —
analogous to a rotation in geometry. A passive, lossless optical circuit
always implements a unitary transformation, because light cannot be created
or destroyed inside the waveguides.

### 2.7 Singular Value Decomposition (SVD)

SVD states that any matrix **A** — including non-unitary ones — can be
factored as:

```
A  =  U · Σ · Vᵀ
```

Where:
- **U** is a unitary matrix (rotation)
- **Σ** is a diagonal matrix of positive real numbers (singular values)
- **Vᵀ** is another unitary matrix (rotation)

This is essential: a photonic mesh can only implement a unitary directly.
By splitting A into two unitaries plus a diagonal scaling, we can implement
A using two meshes and a per-channel attenuator stage.

---

## 3. Circuit Architecture

### 3.1 Unit Cell — `OpticalMatmulCell2x2`

**File:** `optical_matmul_cell.py`

One MZI unit cell with full heater port exposure for external control:

| Port type | Port names | Purpose |
|---|---|---|
| Optical input | `in1`, `in2` | Inject laser field amplitudes |
| Optical output | `out1`, `out2` | Read mixed output fields |
| Electrical heater (top arm) | `elec_top_1`, `elec_top_2` | + and − terminals of top heater |
| Electrical heater (bottom arm) | `elec_bot_1`, `elec_bot_2` | + and − terminals of bottom arm |

Components inside:
- `SiDirectionalCouplerS` × 2 — S-shaped silicon directional couplers
- `HeatedWaveguide` × 2 (top and bottom arms) — waveguides with TiN heaters

Layout parameters:
- `coupler_straight` — straight section length of each DC [µm]; controls coupling ratio
- `arm_length` — length of each heated arm [µm]; default 120 µm
- `bend_radius` — radius of routing bends [µm]; default 10 µm

### 3.2 Programmable Mesh — `ProgrammableCascade2x2Mesh`

**File:** `optical_matmul_4x4_circuit.py`

Two `OpticalMatmulCell2x2` instances connected in series:

```
in1 ──[ MZI-A (stage A) ]── routing ──[ MZI-B (stage B) ]── out1
in2 ──[                 ]──          ──[                 ]── out2
```

The cascade of two MZIs spans the full space of 2×2 unitary matrices (up to
a global phase). All 8 heater terminals are exposed at the mesh level so the
time-domain testbench can drive them individually.

Exposed electrical ports:

```
elec_a_top_1/2   stage A top arm heater
elec_a_bot_1/2   stage A bottom arm heater
elec_b_top_1/2   stage B top arm heater
elec_b_bot_1/2   stage B bottom arm heater
```

### 3.3 Full SVD Pipeline

```
       ┌─────────────────────────────────────────────────────────────────┐
       │                       Optical Chip                             │
       │                                                                 │
B[:,j] │  in1 ──┬─── Mesh 1 (Vᵀ) ───┬─ VOA 1 (σ₁) ─┬─ Mesh 2 (U) ─┬── out1  │  C[0,j]
       │       │                   │                 │              │         │
       │  in2 ──┘                  └─ VOA 2 (σ₂) ───┘              └── out2  │  C[1,j]
       │                                                                 │
       └─────────────────────────────────────────────────────────────────┘
```

| Stage | Circuit block | What it computes | Physical mechanism |
|---|---|---|---|
| **Vᵀ** | `ProgrammableCascade2x2Mesh` (mesh 1) | Rotates input vector | Directional coupling + phase interference |
| **Σ** | Variable Optical Attenuators (VOAs) | Scales each channel by its singular value | Amplitude attenuation per waveguide |
| **U** | `ProgrammableCascade2x2Mesh` (mesh 2) | Rotates intermediate vector | Directional coupling + phase interference |

The output `C[:,j] = A·B[:,j]` emerges directly as the field amplitudes at
the two output ports.

---

## 4. Computation Flow in Software

### 4.1 High-level flow

```
┌──────────────────────────────────────────────────────────────┐
│  PRE-PROCESSING (Python)                                     │
│                                                              │
│  1. Calibrate components via Caphe (one-time)               │
│  2. SVD: decompose A → U, Σ, Vᵀ                            │
│  3. Optimise: find coupler lengths and heater phase shifts   │
│     that make each mesh approximate its target unitary       │
│  4. Convert phase shifts → voltages (TD calibration table)  │
└───────────────────────────┬──────────────────────────────────┘
                            │  circuit parameters (voltages)
                            ▼
┌──────────────────────────────────────────────────────────────┐
│  OPTICAL COMPUTATION (Caphe get_time_response)               │
│                                                              │
│  For each column j of B:                                     │
│    ① Inject B[:,j] as CW optical field (FunctionExcitation) │
│    ② Apply heater voltages (FunctionExcitation, electrical) │
│    ③ Caphe propagates fields through DCs and heated arms    │
│    ④ Read C[:,j] from Probe at output ports                 │
└──────────────────────────────────────────────────────────────┘
```

No software matrix multiply occurs in step ③ or ④. Field propagation is
solved internally by the Caphe circuit solver.

### 4.2 Calibration — three stages

| Stage | Function | Caphe API | Used for |
|---|---|---|---|
| 1 | `build_dc_table` | `get_smatrix` on `SiDirectionalCouplerS` | Optimizer: coupling ratio vs coupler length |
| 2 | `build_heater_table` | `get_smatrix` on `HeatedWaveguide` via `v_bias_dc` | Optimizer: phase vs voltage (fast static model) |
| 3 | `build_heater_table_td` | `get_time_response` on `HeatedWaveguide` via `elec1/elec2` ports | Testbench: phase vs voltage (correct dynamic model) |

Stage 3 is critical because the `v_bias_dc` parameter (a static shortcut)
and the electrical-port thermal ODE (used in time-domain simulation) can
produce different voltage-to-phase curves inside the `HeatedWaveguide`
compact model. The testbench must use stage-3 voltages.

### 4.3 Optimizer — circuit programming only

The optimizer (`tune_analytic_to_A`) finds the four parameters
`(coupler_straight_A, Δφ_A, coupler_straight_B, Δφ_B)` that minimise the
Frobenius-norm distance between the circuit's analytical S-matrix and the
target unitary (Vᵀ or U).

It uses an **analytical formula** for the MZI cascade (no Caphe circuit
rebuild per call), evaluated using the calibration tables from stages 1 and
2. This makes it thousands of times faster than building the IPKISS circuit
on every optimizer iteration.

The optimizer is **circuit programming**, not matmul computation. Once it
converges, its output is a list of voltages that are written to the
testbench. After that, the circuit is the compute engine.

### 4.4 Time-domain testbench

For each column `b = [b₁, b₂]` of B the code builds:

```python
i3.ConnectComponents(
    child_cells = {
        "mesh":    ProgrammableCascade2x2Mesh(...),
        "src1":    FunctionExcitation(OpticalDomain,    lambda t: b₁),
        "src2":    FunctionExcitation(OpticalDomain,    lambda t: b₂),
        "va_top":  FunctionExcitation(ElectricalDomain, lambda t: V_a_top),
        ...
        "probe1":  Probe(OpticalDomain),
        "probe2":  Probe(OpticalDomain),
    },
    links = [src1→mesh:in1, src2→mesh:in2, ..., mesh:out1→probe1, ...]
)
result = testbench.CircuitModel().get_time_response(...)
C[0,j] = result["probe1"][-1]   # steady-state field amplitude
C[1,j] = result["probe2"][-1]
```

`get_time_response` propagates CW fields through the circuit until steady
state is reached. The Probe values are the optical matmul result. The only
Python operations after this point are reading two numbers from a dictionary.

### 4.5 Where software multiplication still appears

| Location | Operation | Role | Part of matmul result? |
|---|---|---|---|
| `mzi_smatrix_analytic` | Scalar × scalar in MZI formula | Builds analytical model for optimizer | No — pre-processing |
| `cascade_smatrices` | Scalar loop over 2×2 elements | Cascades two MZI S-matrices analytically | No — pre-processing |
| `build_heater_table` / `build_heater_table_td` | `np.interp` | Voltage lookup | No — chip programming |
| `np.linalg.svd` | Full NumPy SVD | Decomposes A into U, Σ, Vᵀ | No — pre-processing |
| `SigmaScaler.apply` | One scalar per waveguide channel | Models VOA amplitude control | Placeholder for hardware VOA |
| Optimizer objective | Scalar×scalar Frobenius norm | Measures fit quality | No — pre-processing |

The matmul result path `B[:,j] → mesh_vt.apply → sigma.apply → mesh_u.apply → C[:,j]`
contains zero matrix multiplies. Each `mesh.apply` call triggers a full
Caphe time-domain simulation.

---

## 5. Software Architecture

### 5.1 File map

```
TestDesign/
├── optical_matmul_cell.py          MZI unit cell (IPKISS Circuit definition)
├── optical_matmul_4x4_circuit.py   Two-MZI cascade mesh (IPKISS Circuit)
├── matmul_2x2.py                   Main script: calibration → SVD → PPC matmul
├── run_and_validate.py             Unit-cell sanity check (S-matrix + layout export)
├── README.md                       Quick-start and architecture summary
└── docs/
    └── design_document.md          This document
```

### 5.2 Key classes and functions

| Symbol | File | Purpose |
|---|---|---|
| `OpticalMatmulCell2x2` | `optical_matmul_cell.py` | MZI unit cell circuit |
| `ProgrammableCascade2x2Mesh` | `optical_matmul_4x4_circuit.py` | Two-MZI programmable mesh |
| `build_dc_table` | `matmul_2x2.py` | Calibrate DC coupling vs length |
| `build_heater_table` | `matmul_2x2.py` | Calibrate heater phase via v_bias_dc |
| `build_heater_table_td` | `matmul_2x2.py` | Calibrate heater phase via get_time_response |
| `tune_analytic_to_A` | `matmul_2x2.py` | Optimizer: fit circuit parameters to target unitary |
| `dphi_to_v_lookup` | `matmul_2x2.py` | Map phase shift → voltage for any heater table |
| `run_mesh_time_response` | `matmul_2x2.py` | Build and run one Caphe TD testbench |
| `OpticalMeshTimeDomainOperator` | `matmul_2x2.py` | Wraps a mesh; `.apply(vec)` runs a TD simulation |
| `SigmaScaler` | `matmul_2x2.py` | Applies diagonal singular-value scaling |
| `SVDOpticalComputerTimeDomain` | `matmul_2x2.py` | Chains Vᵀ mesh → Σ → U mesh; `.compute(B)` gives C |

---

## 6. How to Run

### Prerequisites

- Luceda IPKISS 2026.03 with a valid licence
- si_fab PDK 2026.03.5 installed under `~/luceda/libraries/`
- `scipy` available in the `ipkiss3` conda environment

### Environment

```bash
export PYTHONPATH=$HOME/luceda/libraries/si_fab_luceda_2026.03.5/ipkiss:$PYTHONPATH
cd ~/luceda/TestDesign
```

### Full optical matmul simulation

```bash
$HOME/luceda/envs/ipkiss3/bin/python matmul_2x2.py
```

Expected output:

```
=== SVD-based optical matmul (PPC time-domain simulation) ===

Target A (2x2):
[[1. 2.]
 [3. 4.]]

--- [Calibration 1/3] DC coupling ...
--- [Calibration 2/3] Heater phase via v_bias_dc ...
--- [Calibration 3/3] Heater phase via get_time_response ...
--- SVD decomposition of A ---
--- Fitting mesh 1 (V^T) ---
--- Fitting mesh 2 (U) ---

=== PPC OPTICAL MATMUL  (Caphe get_time_response) ===
  Pipeline: B[:,j] → [Caphe: V^T mesh] → [Sigma] → [Caphe: U mesh] → C[:,j]

=== RESULT: C = A @ B ===
C (2x2):
[[ 37.  40.]
 [ 85.  92.]]
```

### Unit-cell layout and S-matrix validation

```bash
$HOME/luceda/envs/ipkiss3/bin/python run_and_validate.py
```

Writes `optical_matmul_2x2.gds` (open in KLayout) and verifies energy
conservation at every wavelength in a 1.54–1.56 µm sweep.

---

## 7. Real-Hardware Mapping

The simulation is a faithful model of what would happen on a fabricated chip:

| Simulation object | Physical hardware equivalent |
|---|---|
| `FunctionExcitation(OpticalDomain, amplitude)` | CW laser + electro-optic modulator, coupled via lensed fibre or grating coupler |
| `FunctionExcitation(ElectricalDomain, voltage)` | DAC / op-amp driver connected to TiN heater bond pad |
| Directional coupler | Two evanescently coupled Si waveguides; photons split and recombine physically |
| `HeatedWaveguide` phase shift | Thermo-optic Δn in Si; light accumulates phase in the waveguide — no computation |
| `Probe(OpticalDomain)` | Ge p-i-n photodetector wire-bonded to ADC |
| `SigmaScaler` | On-chip MZI used as a variable optical attenuator (VOA), one per channel |

End-to-end on real hardware:

```
Laser → [grating coupler]
      → [Vᵀ mesh: DCs + TiN heaters]
      → [VOA bank: σ₁, σ₂]
      → [U mesh: DCs + TiN heaters]
      → [Ge photodetectors]
      → [ADC] → C
```

Every element of C is produced by photons interfering in silicon directional
couplers. No multiply instruction is ever executed.

---

## 8. Limitations and Future Work

| Limitation | Description | Suggested fix |
|---|---|---|
| 2×2 only | Circuit scales to 2 modes; real applications need 64×64 or larger | Extend to Clements/Reck mesh architecture with N(N-1)/2 MZIs |
| SigmaScaler in software | VOA hardware not yet modelled in si_fab PDK | Add a VOA compact model and replace `SigmaScaler` with a third time-domain mesh operator |
| Heater calibration mismatch | `v_bias_dc` (static) and electrical-port (dynamic) models may diverge for large voltages | Use `build_heater_table_td` for all calibration (already implemented); validate against measured data |
| Phase-only heater | Only one arm heated per stage; differential push-pull would double phase range | Drive both arms with opposite voltages: +V on top, −V on bottom |
| Single wavelength | Calibration runs at λ = 1.55 µm only | Add wavelength sweep to calibration for broadband operation |
| Global phase ignored | Fit gain `g` is a scalar phase correction applied per mesh | In a real detector only intensity (|field|²) is measured; phase correction is automatic |
