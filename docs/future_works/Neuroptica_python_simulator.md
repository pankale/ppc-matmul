# Neuroptica vs Current Implementation

Neuroptica ([Xoreus/neuroptica](https://github.com/Xoreus/neuroptica)) is a Python/NumPy ONN simulator with configurable mesh topologies (Reck/Clements/Diamond-like), dataset workflows, and robustness studies.

## Scope alignment for this repository

- We are currently **inference-focused**, not photonic-training focused.
- Neuroptica is used mainly as an **abstract simulation reference**, not as a direct physical deployment flow.

## Similarities

- Both use MZI mesh-based programmable photonics.
- Both care about phase settings, mesh programmability, and non-ideality robustness.
- Both can benefit from multi-sample objectives instead of single-case fitting.

## Key differences

- Our project uses **Luceda IPKISS/Caphe** (port-level device/circuit simulation).
- Neuroptica is mostly **algorithm-level ONN simulation** in NumPy (not PDK compact-model level).
- Our current work emphasizes GEMM/matmul **inference correctness + physical calibration**.
- Neuroptica emphasizes abstract network behavior and topology exploration.

## Topology comparison

| Topology | Structure intuition | Typical strengths | Typical challenges |
|---|---|---|---|
| Reck | Triangular MZI cascade | Canonical decomposition, simple baseline | More path imbalance as N scales |
| Clements | Rectangular alternating adjacent couplings | Better path balance, hardware-friendly regularity | Still calibration-heavy for large N |
| Diamond-like | Symmetric/interleaved mesh variants | Often robust to selected non-idealities | More custom mapping/control complexity |

## Which model our implementation is closest to

Our dense implementation is closest to a **Clements-like rectangular mesh**:

- `ProgrammableDenseClements4x4` is explicitly Clements-structured.
- `ProgrammableDenseClementsNxN` / `16x16` follow alternating adjacent couplings in Clements style.

So, among Reck/Clements/Diamond-like, our current physical pipeline is most aligned with **Clements**.

## Practical takeaway

- Neuroptica is useful for fast abstract exploration.
- IPKISS/Caphe is required for physical-fidelity programming and deployment checks.
- Neuroptica ideas we should borrow for inference robustness:
  - multi-sample objectives,
  - robustness sweeps (phase error, insertion loss),
  - calibration-dependent uncertainty modeling.