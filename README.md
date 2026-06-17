# Optical Matrix Multiplication on a Programmable Photonic Circuit

A 2×2 matrix multiplier implemented entirely in silicon photonics using
Luceda IPKISS / Caphe.  The circuit performs **A × B** where A is programmed
into two MZI meshes and each column of B is injected as an optical field.
The output fields, read by on-chip photodetectors (simulated here by Caphe
`Probe` objects), directly give the columns of **C = A × B** — with no
software matrix multiplication anywhere in the result path.

This repository now also includes dense one-go programmable flows for:

- **4×4** (`matmul_4x4_dense_int_test.py`, including `--target-aware` mode)
- **16×16** (`matmul_16x16_dense_target_aware_test.py`, with multi-stage tuning options)

---

## What the circuit is expected to perform

Given a 2×2 matrix **A** and a 2×2 input matrix **B**, compute:

```
C = A × B
```

For the default parameters in the code:

```
A = [[1, 2],      B = [[11, 12],      C = A×B = [[37,  40],
     [3, 4]]           [13, 14]]                  [85,  92]]
```

The multiplication is performed **optically**: each element of C is the
result of optical interference (constructive and destructive superposition)
of laser fields passing through directional couplers and phase-shifted
waveguide arms.  The silicon chip does the arithmetic; the computer only
programs it and reads the result.

---

## Circuit architecture

### Unit cell — `OpticalMatmulCell2x2`

```
     in1 ──┐                         ┌── out1
            ╠═ DC1 ═╗ arm_bot ╔═ DC2 ╣
     in2 ──┘        ╚ arm_top ╝      └── out2
```

One unit cell is a **Mach-Zehnder Interferometer (MZI)**:

| Component | Function |
|---|---|
| `SiDirectionalCouplerS` × 2 | Split and recombine optical power. Coupling ratio set by `coupler_straight` length. |
| `HeatedWaveguide` (top arm) | Introduce a thermo-optic phase shift Δφ via a TiN heater resistor. |
| `HeatedWaveguide` (bottom arm) | Reference arm; driven with 0 V or the opposite sign. |

The 2×2 scattering matrix of one MZI (with coupling amplitudes t, κ and
arm phase difference Δφ) is:

```
T = [t² − κ²·e^(iΔφ)        i·t·κ·(1 + e^(iΔφ)) ]
    [i·t·κ·(1 + e^(iΔφ))   −κ² + t²·e^(iΔφ)     ]
```

By choosing `coupler_straight` (sets t and κ) and heater voltage (sets Δφ)
you can tune T to any 2×2 unitary matrix.

### Programmable mesh — `ProgrammableCascade2x2Mesh`

Two MZI unit cells are connected in series:

```
in1 ──[ MZI-A ]── interconnect ──[ MZI-B ]── out1
in2 ──[       ]──               ──[       ]── out2
```

The cascade of two MZIs spans a larger parameter space and can approximate
any 2×2 unitary matrix up to a global phase.

**Exposed electrical ports** (for the time-domain testbench):

```
elec_a_top_1/2   — heater terminals of MZI-A top arm
elec_a_bot_1/2   — heater terminals of MZI-A bottom arm
elec_b_top_1/2   — heater terminals of MZI-B top arm
elec_b_bot_1/2   — heater terminals of MZI-B bottom arm
```

### Full SVD pipeline

An arbitrary 2×2 matrix **A** cannot be implemented directly by a passive
lossless mesh (a mesh is inherently unitary — energy-conserving).
The solution is **Singular Value Decomposition**:

```
A  =  U · Σ · Vᵀ
```

| Factor | Hardware block |
|---|---|
| **Vᵀ** (unitary) | Mesh 1 — programmed by fitting `coupler_straight` and heater Δφ |
| **Σ** (diagonal, positive) | Variable Optical Attenuators (VOAs) — one per waveguide channel; in this code modelled by `SigmaScaler` |
| **U** (unitary) | Mesh 2 — programmed the same way |

The full computation for each column **b** of B:

```
                  Vᵀ mesh         Σ scaling        U mesh
b  ─→  [Caphe time-domain]  ─→  [per-channel]  ─→  [Caphe time-domain]  ─→  A·b
```

---

## How the simulator-based matmul works

### The key principle

In a real photonic chip, the matrix multiplication happens because two
evanescent optical fields overlap inside a directional coupler gap and
interfere.  That is not a numerical operation — it is the wave equation
unfolding in silicon at the speed of light.

In simulation, Caphe's `get_time_response()` solves exactly that wave
equation numerically inside the compact models.  **User code never
multiplies field amplitudes by coupling coefficients.**

### The testbench (mirrors Luceda PPC tutorial)

For each column **b = [b₁, b₂]** of B, the code builds this testbench:

```
FunctionExcitation(optical, b₁) ──→ mesh:in1
FunctionExcitation(optical, b₂) ──→ mesh:in2

FunctionExcitation(electrical, V_top) ──→ mesh:elec_a_top_1  ┐
FunctionExcitation(electrical, 0)     ──→ mesh:elec_a_top_2  │ heater drives
FunctionExcitation(electrical, V_bot) ──→ mesh:elec_a_bot_1  │
...                                                            ┘

Probe(optical) ──← mesh:out1   →  c₁
Probe(optical) ──← mesh:out2   →  c₂
```

`CircuitModel().get_time_response()` propagates the CW fields through the
circuit to steady state.  The Probe values at the last time step are the
output field amplitudes **[c₁, c₂]** — the result of the optical matmul
for that column.

### Calibration (three stages, one-time)

| Stage | What it calibrates | Caphe API used |
|---|---|---|
| 1 — DC coupling table | `coupler_straight` length → (t, κ) split amplitudes | `get_smatrix` on `SiDirectionalCouplerS` |
| 2 — Static heater table | Voltage → phase shift via `v_bias_dc` parameter | `get_smatrix` on `HeatedWaveguide` |
| 3 — **Time-domain heater table** | Voltage → phase shift via electrical port driving | `get_time_response` on `HeatedWaveguide` |

Stage 3 is critical: `v_bias_dc` and the electrical-port thermal ODE inside
`HeatedWaveguide` can have different voltage-to-phase curves.  The
time-domain testbench uses stage-3 voltages so the calibration matches the
actual simulation model.

### What the optimizer does (circuit programming, not matmul)

The optimizer finds `(coupler_straight_A, Δφ_A, coupler_straight_B, Δφ_B)`
that make the circuit's S-matrix approximate the target unitary (Vᵀ or U).
It uses an analytical MZI formula evaluated in Python — this is circuit
*programming*, not the matmul computation itself.  Once the parameters are
found, they are written to the testbench as laser intensities and heater
voltages; after that, Caphe does all the arithmetic.

### Where software multiplication still appears (and why it is acceptable)

| Location | Operation | Role |
|---|---|---|
| `tune_analytic_to_A` optimizer | Scalar × scalar in MZI formula and cascade | Finds circuit parameters — pre-processing only |
| `build_heater_table` / `build_heater_table_td` | `np.interp` | Maps phase → voltage for chip programming — pre-processing only |
| `SigmaScaler.apply` | One scalar multiply per waveguide channel | Models VOA hardware; no cross-port mixing |
| `np.linalg.svd` | Full NumPy SVD | Decomposes A into (U, Σ, Vᵀ) — pre-processing only |

None of these appear in the result path `B[:,j] → mesh_vt → sigma → mesh_u → C[:,j]`.
The field propagation through each mesh is handled entirely by Caphe.

---

## Files

| File | Purpose |
|---|---|
| `optical_matmul_cell.py` | `OpticalMatmulCell2x2` — the MZI unit cell circuit definition |
| `optical_matmul_4x4_circuit.py` | `ProgrammableCascade2x2Mesh` — two MZIs in series; exposes all heater electrical ports |
| `matmul_2x2.py` | Main script: calibration → SVD → optimizer → PPC time-domain matmul |
| `matmul_4x4_dense_int_test.py` | Dense 4×4 one-go matmul with optional target-aware and high-accuracy programming |
| `matmul_16x16_dense_target_aware_test.py` | Dense 16×16 programmable calibration/matmul test with generic→target-aware flow |
| `run_dense_4x4_blocks.py` | Quick dense 4×4 mesh structure and S-matrix sanity checks |
| `run_and_validate.py` | Basic layout export + S-matrix power-conservation check for the unit cell |
| `docs/target_aware_programming.md` | Target-aware vs generic programming, hardware implications, and scaling guidance |
| `docs/ppc_lineage_map.md` | Luceda PPC baseline vs repository-added matmul layers |
| `docs/future_works/README.md` | Index of planned future enhancements |

---

## How to run

### Prerequisites

- Luceda IPKISS 2026.03 with a valid license
- si_fab PDK 2026.03.5
- scipy (available in the `ipkiss3` conda environment)

### Environment setup

```bash
export PYTHONPATH=$HOME/luceda/libraries/si_fab_luceda_2026.03.5/ipkiss:$PYTHONPATH
cd ~/luceda/TestDesign
```

### Run the full optical matmul

```bash
$HOME/luceda/envs/ipkiss3/bin/python matmul_2x2.py
```

### Run dense 4×4 one-go matmul

```bash
$HOME/luceda/envs/ipkiss3/bin/python matmul_4x4_dense_int_test.py --target-aware
```

Useful options:

- `--high-accuracy` (slower, usually lower error)
- `--optimize-couplers` (largest search space, slowest)

### Run dense 16×16 programmable test

```bash
$HOME/luceda/envs/ipkiss3/bin/python matmul_16x16_dense_target_aware_test.py --mode target-aware
```

Useful options:

- `--optimize-arm`
- `--edge-priority`
- `--tail-row-priority`

### Recommended command presets

#### Dense 4×4

- **Fast sanity run**
  ```bash
  $HOME/luceda/envs/ipkiss3/bin/python matmul_4x4_dense_int_test.py
  ```
- **Balanced (recommended)**
  ```bash
  $HOME/luceda/envs/ipkiss3/bin/python matmul_4x4_dense_int_test.py --target-aware
  ```
- **Highest-accuracy search (slowest)**
  ```bash
  $HOME/luceda/envs/ipkiss3/bin/python matmul_4x4_dense_int_test.py --target-aware --high-accuracy --optimize-couplers
  ```

#### Dense 16×16

- **Fast baseline**
  ```bash
  $HOME/luceda/envs/ipkiss3/bin/python matmul_16x16_dense_target_aware_test.py --mode target-aware
  ```
- **Balanced (recommended)**
  ```bash
  $HOME/luceda/envs/ipkiss3/bin/python matmul_16x16_dense_target_aware_test.py --mode target-aware --optimize-arm
  ```
- **Edge/tail-row focused tuning (slowest)**
  ```bash
  $HOME/luceda/envs/ipkiss3/bin/python matmul_16x16_dense_target_aware_test.py --mode target-aware --optimize-arm --edge-priority --tail-row-priority
  ```

Expected output (truncated):

```
=== SVD-based optical matmul (PPC time-domain simulation) ===

Target A (2x2):
[[1. 2.]
 [3. 4.]]

Input B (2x2):
[[11. 12.]
 [13. 14.]]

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

### Run the unit-cell layout and S-matrix validation

```bash
$HOME/luceda/envs/ipkiss3/bin/python run_and_validate.py
```

This writes `optical_matmul_2x2.gds` (viewable in KLayout) and checks that
optical power is conserved at the output ports.

---

## Real-hardware mapping

| Simulation object | Physical hardware |
|---|---|
| `FunctionExcitation(OpticalDomain, amplitude)` | CW laser + modulator, coupled via lensed fibre or grating coupler |
| `FunctionExcitation(ElectricalDomain, voltage)` | DAC / op-amp driving TiN heater bond pad |
| Directional coupler in the mesh | Evanescently coupled Si waveguides — photons split and recombine physically |
| Heated arm phase shift | Thermo-optic Δn in Si — light accumulates phase in the waveguide, no computation |
| `Probe(OpticalDomain)` | Ge p-i-n photodetector at output port |
| `SigmaScaler` | On-chip VOA (MZI used as attenuator) — one per waveguide channel |

On real hardware:

```
Laser → [grating coupler] → [Vᵀ mesh: DCs + heaters]
      → [VOA bank: Σ]     → [U mesh: DCs + heaters]
      → [Ge photodetectors] → ADC → C
```

Every element of C is the result of photons interfering in a silicon
directional coupler.  No multiply has ever been executed in software.
