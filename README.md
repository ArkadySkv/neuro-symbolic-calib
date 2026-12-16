# Neuro-Symbolic & Quantum Spinor Online LiDAR–Camera Extrinsic Calibration

[![Paper 1 DOI](https://shields.io)](https://doi.org)
[![Paper 2 DOI](https://shields.io)](https://doi.org)
[![License: MIT](https://shields.io)](LICENSE)

Targetless online 6-DoF extrinsic calibration (\(\mathbf{T}_{CL} \in \mathrm{SE}(3)\)) between 3D LiDAR and RGB cameras engineered for **degenerate multi-lane highways** (`KITTI Seq 01`), **structured urban environments** (`KITTI Seq 05`), and **highway-to-urban recovery transitions** (`Seq 01 -> Seq 05`) under large initial miscalibrations (\(\pm 5^\circ\), \(\pm 50\,\text{cm}\))—without external calibration targets, IMU pre-integration, or HD maps.

---

## Published Preprints (Zenodo Two-Part Series)

1. **Paper 1 (`v1.0.0`) — [DOI: 10.5281/zenodo.25236786](https://doi.org)**  
   *Neuro-Symbolic and Manifold-Stochastic Online LiDAR–Camera Extrinsic Calibration on Degenerate Highways*  
   - Quantifies the **\(7.47\times\)** surge in the Fisher Information condition number \(\kappa(\mathcal{I})\) (\(1.40 \times 10^5 \to 1.04 \times 10^6\)) when transitioning from structured urban canyons to open multi-lane highways.
   - Combines algebraic Cauchy Logic Tensor Networks (`LTNtorch`), analytical Laplace–Gauss–Newton MAP on \(\mathrm{SE}(3)\), potential Nash subspace allocation, velocity-adaptive Geometric VPIN (`G-VPIN`) with out-of-fold CATE gating, and canonical split-bundle stochastic parallel transport on \(\mathrm{SE}(3) = \mathbb{R}^3 \rtimes \mathrm{SO}(3)\) with a Top-\(40\%\) ZigZag-persistent Riemannian Fréchet barycenter.
   - Includes a native C++/ATen damped Cholesky solver (`csrc/se3_optimizer.cpp`) running at **\(2.323\,\text{ms/frame}\) (\(430.5\,\text{Hz}\))**.

2. **Paper 2 (`v2.0.0`) — [DOI: 10.5281/zenodo.25270143](https://doi.org)**  
   *Quantum Spinor Filtering, Entangled Potential Games, and Observability Recovery Hysteresis on \(\mathrm{SU}(2) \ltimes \mathbb{R}^3\) for LiDAR–Camera Calibration*  
   - Lifts rotational trajectories to the four-dimensional unit spinor sphere \(\mathbb{S}^3 \cong \mathrm{SU}(2)\) restricted to the canonical upper hemisphere \(\mathbb{S}^3_+ = \{q_0 \ge 0\}\), eliminating \(\mathrm{U}(1)\) gauge phase loss and \(\pm\mathbf{U}\) sign jumps.
   - Unifies a two-qubit **Eisert–Wilkens–Lewenstein (EWL)** entangled potential game in \(\mathbb{C}^2 \otimes \mathbb{C}^2\), a **Petz–von Neumann entropy depolarizing channel** on skewed observation covariances, an anisotropic \(3\times 3\) Kraus tensor channel on \(\mathbb{S}^3\), and a regime-adaptive **Schrödinger–Bures–Wasserstein** optimal transport curve.
   - Halves urban rotation MAE (\(0.211^\circ \to \mathbf{0.108^\circ}\), \(0.404^\circ \to \mathbf{0.200^\circ}\) geodesic; \(2.0\,\text{s}\) block Wilcoxon \(p = 4.28 \times 10^{-14}\)), reaches the physical \(0.08^\circ\text{--}0.15^\circ\) angular beam spacing of the Velodyne HDL-64E, advances highway accuracy to **\(2.60\,\text{cm} / 1.471^\circ\)** geodesic (\(p = 1.64 \times 10^{-4}\)), and cuts **highway-to-urban recovery hysteresis loop area by \(41.8\%\)** (\(3.83 \to \mathbf{2.23\,\text{deg}\cdot\text{s}}\)).

---

## Key Results (KITTI Odometry)

Evaluated across **3,862 unseen frames** under uniform per-frame perturbations \(\Delta\theta \sim \mathcal{U}(-5^\circ, +5^\circ)\) and \(\Delta t \sim \mathcal{U}(-50\,\text{cm}, +50\,\text{cm})\):

| Benchmark Regime | Method | Trans MAE (cm) | X / Y / Z (cm) | Rot MAE (°) | Geodesic Rot (°) | Hysteresis Area (\(\text{deg}\cdot\text{s}\)) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Urban (`Seq 05`, 2,761 frames)** | Baseline (LCCNet) | 10.88 | 25.10 / 2.84 / 4.69 | 0.435 | 1.001 | — |
| **Urban (`Seq 05`, 2,761 frames)** | Paper 1: Canonical \(\mathrm{SE}(3)\) (`v1.0.0`) | 3.28 | 2.27 / 2.58 / 5.00 | 0.211 | 0.404 | — |
| **Urban (`Seq 05`, 2,761 frames)** | **Paper 2: Quantum \(\mathbb{S}^3\) Synthesis (`v2.0.0`)** | **3.27** | **2.27 / 2.53 / 5.01** | **0.108** | **0.200** | — |
| **Highway (`Seq 01`, 1,101 frames)** | Baseline (LCCNet) | 14.68 | 25.37 / 11.55 / 7.11 | 1.614 | 3.303 | — |
| **Highway (`Seq 01`, 1,101 frames)** | Paper 1: Canonical \(\mathrm{SE}(3)\) (`v1.0.0`) | 2.61 | 4.01 / 1.72 / 2.10 | 0.827 | 1.498 | 3.83 |
| **Highway (`Seq 01`, 1,101 frames)** | **Paper 2: Quantum \(\mathbb{S}^3\) Synthesis (`v2.0.0`)** | **2.60** | **4.08 / 1.67 / 2.06** | 0.833 | **1.471** | **2.23 (-41.8%)** |

---

## Formula-to-Code Traceability

| Component | Theoretical Reference | Implementation |
| :--- | :--- | :--- |
| Cost-Volume Regressor & Lie Maps | Lv et al. (2021); Solà et al. (2018) | `models/cost_volume.py`, `csrc/lidar_proj_kernel.cu` |
| C++/ATen Damped Cholesky \(\mathrm{SE}(3)\) Step (430.5 Hz) | Nocedal & Wright (2006); Barfoot (2024) | `csrc/se3_optimizer.cpp`, `scripts/benchmark_se3_cpp.py` |
| Differentiable Cauchy LTN Axioms | Badreddine et al. (2022); Jang (1993) | `models/symbolic_losses.py` |
| Bayesian Laplace–Gauss–Newton MAP | Nocedal & Wright (2006); Daxberger et al. (2021) | `models/se3_refiner_dp.py` |
| Nash Subspace Allocation, Velocity `G-VPIN` & CATE | Monderer & Shapley (1996); Easley et al. (2012); Skvortsov (SSRN 7704859) | `scripts/generate_paper_artifacts.py` |
| Split-Bundle \(\mathrm{SE}(3)\) SDE & ZigZag Fréchet | Hsu (2002); Pennec (2006); Skvortsov (Zenodo 25184426) | `scripts/generate_paper_artifacts.py` |
| Two-Qubit EWL Entangled Potential Game (\(\mathbb{C}^2 \otimes \mathbb{C}^2\)) | Eisert, Wilkens, & Lewenstein (1999) | `scripts/experiment_quantum_v2.py` |
| Petz–Von Neumann Denoising & Anisotropic \(\mathbb{S}^3\) Kraus | Belavkin (1992); Lindblad (1976); Kraus (1983); Petz (1986); Wilde (2017) | `scripts/experiment_quantum_v2_2.py` |
| Adaptive Schrödinger Bridge & Bures–Wasserstein Curve | Léonard (2014); Cuturi (2013); Bhatia et al. (2019) | `scripts/experiment_quantum_v2.py`, `scripts/experiment_quantum_v2_2.py` |
| Recovery Hysteresis & 9 Negative Controls Audit | Chirikjian (2016); Connes (1994); Csiszár (1975); Amari (2000) | `scripts/build_paper2_complete.py`, `scripts/run_negative_controls.py` |

---

## Dataset Setup (KITTI Odometry)

1. Download the official **KITTI Odometry** benchmark archives from the Karlsruhe Institute of Technology (`cvlibs.net/datasets/kitti/eval_odometry.php`):
   - **Color images:** `data_odometry_color.zip` (left RGB camera `image_2`)
   - **Velodyne point clouds:** `data_odometry_velodyne.zip` (64-beam HDL-64E binary scans `velodyne`)
   - **Calibration files:** `data_odometry_calib.zip` (camera-to-LiDAR calibration matrices `calib.txt`)
2. Extract the archives into `dataset/sequences/` following this exact directory structure:

```text
dataset/sequences/
├── 00/  # Training split (4,541 structured urban frames)
│   ├── calib.txt
│   ├── image_2/
│   └── velodyne/
├── 01/  # Degenerate multi-lane highway stress-test (1,101 frames)
│   ├── calib.txt
│   ├── image_2/
│   └── velodyne/
└── 05/  # Structured urban test split (2,761 frames)
    ├── calib.txt
    ├── image_2/
    └── velodyne/
```

*(Note: For production L4/autonomous-truck stacks operating on open highways without target boards or IMU pre-integration, only raw RGB frames, point clouds, and camera intrinsics `P2` from `calib.txt` are required.)*

---

## Quickstart & Reproduction

### 1. Environment Setup & C++/CUDA Extension Build
```bash
python3 -m venv virtenv && source virtenv/bin/activate
pip install -r requirements.txt
python3 setup.py build_ext --inplace
```

### 2. Benchmark Real-Time C++/ATen Solver (`430.5 Hz`)
```bash
python3 -m scripts.benchmark_se3_cpp
```

### 3. Reproduce Paper 1 (`v1.0.0`) & Paper 2 (`v2.0.0`) Benchmarks
```bash
# Paper 1: Classical Split-Bundle SE(3) ablation, Wilcoxon tests & 300 DPI figures
python3 -m scripts.generate_paper_artifacts

# Paper 2: Quantum S^3 Kraus + EWL + Adaptive Schrodinger Bridge + Bures-Wasserstein benchmark
python3 -m scripts.experiment_quantum_v2_2

# Paper 2: Generate all figures & run Highway-to-Urban Recovery Hysteresis (-41.8%) test
python3 -m scripts.build_paper2_complete

# Complete Reproducible Audit of All 9 Negative Controls (Phase 1: 6a-6d & Phase 2: P2-Neg1..5)
python3 -m scripts.run_negative_controls
```

---

## Documentation & Governance Logs

- [`DECISIONS.md`](DECISIONS.md) — Architectural and empirical engineering decisions (`D1`–`D16`).
- [`LESSONS.md`](LESSONS.md) — Research, Lie-group, and quantum-information lessons learned across Phase 1 and Phase 2.
- [`SCIENTIFIC_PAPERS.md`](SCIENTIFIC_PAPERS.md) — Annotated bibliography of foundational papers cited across the two-part series.
- [`docs/MATH_FORMULAS.md`](docs/MATH_FORMULAS.md) — Complete mathematical formulation and equation reference for Paper 1 and Paper 2.
