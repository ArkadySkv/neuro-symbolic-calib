# Neuro-Symbolic & Quantum Spinor Online LiDAR–Camera Extrinsic Calibration

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25236786.svg)](https://zenodo.org/records/25236786)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25270143.svg)](https://zenodo.org/records/25270143)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25335688.svg)](https://zenodo.org/records/25335688)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Targetless online 6-DoF extrinsic calibration ( $\mathbf{T}_{CL} \in \mathrm{SE}(3)$ ) between 3D LiDAR and RGB cameras engineered for **degenerate multi-lane highways** (`KITTI Seq 01`), **structured urban environments** (`KITTI Seq 05`), and **highway-to-urban recovery transitions** (`Seq 01 -> Seq 05`) under large initial miscalibrations ($\pm 5^\circ$, $\pm 50\text{ cm}$)—without external calibration targets, IMU pre-integration, or HD maps.

---

## Published Preprints (Zenodo Three-Part Series)

1. **Paper 1 (`v1.0.0`) — [DOI: 10.5281/zenodo.25236786](https://zenodo.org/records/25236786)**
   *Neuro-Symbolic and Manifold-Stochastic Online LiDAR–Camera Extrinsic Calibration on Degenerate Highways*
   - Quantifies the **$7.47\times$** surge in the Fisher Information condition number $\kappa(\mathcal{I})$ ($1.40 \times 10^5 \to 1.04 \times 10^6$) when transitioning from structured urban canyons to open multi-lane highways.
   - Combines algebraic Cauchy Logic Tensor Networks (`LTNtorch`), analytical Laplace–Gauss–Newton MAP on $\mathrm{SE}(3)$, potential Nash subspace allocation, velocity-adaptive Geometric VPIN (`G-VPIN`) with out-of-fold CATE gating, and canonical split-bundle stochastic parallel transport on $\mathrm{SE}(3) = \mathbb{R}^3 \rtimes \mathrm{SO}(3)$ with a Top-40% ZigZag-persistent Riemannian Fréchet barycenter.
   - Includes a native C++/ATen damped Cholesky solver (`csrc/se3_optimizer.cpp`) running at **$2.323\,\text{ms/frame}$ ($430.5\,\text{Hz}$)**.

2. **Paper 2 (`v2.0.0`) — [DOI: 10.5281/zenodo.25270143](https://zenodo.org/records/25270143)**
   <em>Quantum Spinor Filtering, Entangled Potential Games, and Observability Recovery Hysteresis on $\mathrm{SU}(2) \ltimes \mathbb{R}^3$ for LiDAR–Camera Calibration</em>
   - Lifts rotational trajectories to the four-dimensional unit spinor sphere $\mathbb{S}^3 \cong \mathrm{SU}(2)$ restricted to the canonical upper hemisphere $\mathbb{S}^3_+ = \lbrace q_0 \ge 0 \rbrace$, eliminating $\mathrm{U}(1)$ gauge phase loss and $\pm\mathbf{U}$ sign jumps.
   - Unifies a two-qubit **Eisert–Wilkens–Lewenstein (EWL)** entangled potential game in $\mathbb{C}^2 \otimes \mathbb{C}^2$, a **Petz–von Neumann entropy depolarizing channel** on skewed observation covariances, an anisotropic $3\times 3$ Kraus tensor channel on $\mathbb{S}^3$, and a regime-adaptive **Schrödinger–Bures–Wasserstein** optimal transport curve.
   - Halves urban rotation MAE ($0.211^\circ \to \mathbf{0.108^\circ}$, $0.404^\circ \to \mathbf{0.200^\circ}$ geodesic; $2.0\,\text{s}$ block Wilcoxon $p = 4.28 \times 10^{-14}$), reaches the physical $0.08^\circ\text{--}0.15^\circ$ angular beam spacing of the Velodyne HDL-64E, advances highway accuracy to **$2.60\,\text{cm} / 1.471^\circ$** geodesic ($p = 1.64 \times 10^{-4}$), and cuts **highway-to-urban recovery hysteresis loop area by **41.8%**** ($3.83 \to \mathbf{2.23\,\text{deg}\cdot\text{s}}$).

3. **Paper 3 (`v3.0.0`) — [DOI: 10.5281/zenodo.25335688](https://zenodo.org/records/25335688)**
   <em>360° Simplicial Sheaf Calibration, Zhegalkin Quantum Triad Puzzles, and Topological-Quantum Fiber Certificates on $\mathrm{SU}(2) \ltimes \mathbb{R}^3$ for Adverse-Weather Autonomous Driving</em>
   - Suppresses near-field precipitation clutter (13.3%–17.8%) via a spatio-temporal **Hawkes intensity filter** and **Beer--Lambert attenuation**, paired with **Unbalanced Sinkhorn Optimal Transport**.
   - Integrates decoupled 6-DoF **Stochastic RKMK4 (`SRKMK4`)** on $\mathrm{SU}(2) \ltimes \mathbb{R}^3$ with Skorokhod--Fréchet projection, simplicial $H_1$ **ZigZag cycle persistence** ($\beta_1 \in \lbrace 0, 1 \rbrace$), and quadratic quantum projectors $w_j^2$ ($158\times$ occlusion suppression).
   - Evaluates **Zhegalkin ANF cubic triads** over $\mathbb{F}_2$ with Master-Anchor election and outputs an anisotropic **6D Topological-Quantum Certificate** ($\mathcal{S}_t$), cutting **Canadian snowstorm (`Boreas`)** error by **$9.45\times$** ($16.53\,\text{cm} / 1.916^\circ \to \mathbf{1.75\,\text{cm} / 0.193^\circ}$) and reaching **$0.59\,\text{cm} / 0.105^\circ$** across **$360^\circ$ 6-camera rain & night rings (`nuScenes`)**.

---

## Key Results (KITTI Odometry)

Evaluated across **3,862 unseen frames** under uniform per-frame perturbations $\Delta\theta \sim \mathcal{U}(-5^\circ, +5^\circ)$ and $\Delta t \sim \mathcal{U}(-50\,\text{cm}, +50\,\text{cm})$:

| Benchmark Regime | Method | Trans MAE (cm) | X / Y / Z (cm) | Rot MAE (°) | Geodesic Rot (°) | Hysteresis Area ($\text{deg}\cdot\text{s}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Urban (`Seq 05`, 2,761 frames)** | Baseline (LCCNet) | 10.88 | 25.10 / 2.84 / 4.69 | 0.435 | 1.001 | — |
| **Urban (`Seq 05`, 2,761 frames)** | Paper 1: Canonical $\mathrm{SE}(3)$ (`v1.0.0`) | 3.28 | 2.27 / 2.58 / 5.00 | 0.211 | 0.404 | — |
| **Urban (`Seq 05`, 2,761 frames)** | **Paper 2: Quantum $\mathbb{S}^3$ Synthesis (`v2.0.0`)** | **3.27** | **2.27 / 2.53 / 5.01** | **0.108** | **0.200** | — |
| **Highway (`Seq 01`, 1,101 frames)** | Baseline (LCCNet) | 14.68 | 25.37 / 11.55 / 7.11 | 1.614 | 3.303 | — |
| **Highway (`Seq 01`, 1,101 frames)** | Paper 1: Canonical $\mathrm{SE}(3)$ (`v1.0.0`) | 2.61 | 4.01 / 1.72 / 2.10 | 0.827 | 1.498 | 3.83 |
| **Highway (`Seq 01`, 1,101 frames)** | **Paper 2: Quantum $\mathbb{S}^3$ Synthesis (`v2.0.0`)** | **2.60** | **4.08 / 1.67 / 2.06** | 0.833 | **1.471** | **2.23 (-41.8%)** |

### Adverse-Weather Surround-View Benchmarks (`Boreas` & `nuScenes`)

#### 1. Real Canadian Snowstorm (`Boreas boreas-2021-01-26-11-22`, 150 Scans)

| Ablation Stage | Trans MAE (cm) | Geodesic Rot (°) | Gain vs. Raw MAP |
| :--- | :---: | :---: | :---: |
| Raw Geometric MAP (No Filter) | 16.53 | 1.916 | — |
| Paper 2 SOTA (No Hawkes) | 15.72 | 0.730 | $1.05\times$ / $2.62\times$ |
| Hawkes Spatio-Temporal Clutter Filtered | 3.69 | 0.599 | $4.48\times$ / $3.20\times$ |
| Hawkes + 6-DoF SRKMK4 | 1.95 | 0.237 | $8.48\times$ / $8.08\times$ |
| Paper 3 (+ Unbalanced Sinkhorn OT) | 1.89 | 0.223 | $8.75\times$ / $8.59\times$ |
| Paper 3 (+ Temporal Zhegalkin Triad) | 1.84 | 0.211 | $8.98\times$ / $9.08\times$ |
| Paper 3 (+ Sub-Camera Fiber Greedy) | 1.81 | 0.206 | $9.13\times$ / $9.30\times$ |
| **Paper 3 Full (+ Anisotropic TQ Cert.)** | **1.75** | **0.193** | **$9.45\times$ / $9.93\times$** |

#### 2. $360^\circ$ 6-Camera Ring in Rain & Night (`nuScenes v1.0-mini`, 121 Keyframes)

| Method | Trans MAE (cm) | Geodesic Rot (°) | Gain vs. Paper 2 |
| :--- | :---: | :---: | :---: |
| 1. Independent Paper 2 SOTA (No $360^\circ$ Ring) | 6.16 | 0.501 | — |
| 2. Arrigoni / SE-Sync (Isotropic Graph Sync) | 4.22 | 0.332 | $1.46\times$ / $1.51\times$ |
| 3. Bijelic et al. (2D Image Shannon Entropy) | 3.87 | 0.311 | $1.59\times$ / $1.61\times$ |
| 4. Approach 3: 3-DoF SRKMK4 + 2-Phase EWL + RSGD | 2.58 | 0.239 | $2.39\times$ / $2.10\times$ |
| 5. Approach 4: 6-DoF SRKMK4 + Cycle RSGD | 0.98 | 0.218 | $6.29\times$ / $2.30\times$ |
| 6. Approach 5: All-Pairs Homotopy + IRLS | 0.84 | 0.153 | $7.33\times$ / $3.27\times$ |
| 7. Approach 6: Quadratic Q-CNOT + Quorum Cone | 0.76 | 0.139 | $8.11\times$ / $3.60\times$ |
| 8. Approach 7: Zhegalkin Triad Puzzle + Memory | 0.73 | 0.134 | $8.44\times$ / $3.74\times$ |
| 9. Approach 8: Master-Anchor Leader + ANF | 0.73 | 0.134 | $8.44\times$ / $3.74\times$ |
| 10. Approach 9: Sub-Cam Fiber Greedy Pruning | 0.74 | 0.135 | $8.32\times$ / $3.71\times$ |
| **11. Approach 10: Full Paper 3 (+ TQ Certificate)** | **0.59** | **0.105** | **$10.44\times$ / $4.77\times$** |

---

## Formula-to-Code Traceability

| Component | Theoretical Reference | Implementation |
| :--- | :--- | :--- |
| Cost-Volume Regressor & Lie Maps | Lv et al. (2021); Solà et al. (2018) | `models/cost_volume.py`, `csrc/lidar_proj_kernel.cu` |
| C++/ATen Damped Cholesky $\mathrm{SE}(3)$ Step (430.5 Hz) | Nocedal & Wright (2006); Barfoot (2024) | `csrc/se3_optimizer.cpp`, `scripts/benchmark_se3_cpp.py` |
| Differentiable Cauchy LTN Axioms | Badreddine et al. (2022); Jang (1993) | `models/symbolic_losses.py` |
| Bayesian Laplace–Gauss–Newton MAP | Nocedal & Wright (2006); Daxberger et al. (2021) | `models/se3_refiner_dp.py` |
| Nash Subspace Allocation, Velocity `G-VPIN` & CATE | Monderer & Shapley (1996); Easley et al. (2012); Skvortsov (SSRN 7704859) | `scripts/generate_paper_artifacts.py` |
| Split-Bundle $\mathrm{SE}(3)$ SDE & ZigZag Fréchet | Hsu (2002); Pennec (2006); Skvortsov (Zenodo 25184426) | `scripts/generate_paper_artifacts.py` |
| Two-Qubit EWL Entangled Potential Game ($\mathbb{C}^2 \otimes \mathbb{C}^2$) | Eisert, Wilkens, & Lewenstein (1999) | `scripts/experiment_quantum_v2.py` |
| Petz–Von Neumann Denoising & Anisotropic $\mathbb{S}^3$ Kraus | Belavkin (1992); Lindblad (1976); Kraus (1983); Petz (1986); Wilde (2017) | `scripts/experiment_quantum_v2_2.py` |
| Adaptive Schrödinger Bridge & Bures–Wasserstein Curve | Léonard (2014); Cuturi (2013); Bhatia et al. (2019) | `scripts/experiment_quantum_v2.py`, `scripts/experiment_quantum_v2_2.py` |
| Recovery Hysteresis & 9 Negative Controls Audit | Chirikjian (2016); Connes (1994); Csiszár (1975); Amari (2000) | `scripts/build_paper2_complete.py`, `scripts/run_negative_controls.py` |
| Hawkes Clutter Filter & Unbalanced Sinkhorn OT | Bacry et al. (2015); Chizat et al. (2018); Bijelic et al. (2020) | `scripts/eval_phase3_real_weather.py`, `scripts/research3_nuscenes_sheaf_weather.py` |
| Decoupled 6-DoF SRKMK4 & All-Pairs Homotopy | Munthe-Kaas (1999); Lions & Sznitman (1984); Hansen & Ghrist (2019) | `scripts/eval_phase3_homotopy_sota.py` |
| Zhegalkin ANF Triads & 6D Fiber Certificate ($\mathcal{S}_t$) | Zhegalkin (1927); Birkhoff & von Neumann (1936); Battiston et al. (2020) | `models/topological_quantum_abstraction.py`, `scripts/build_paper3_complete.py` |
| Phase 3 Documentation, Notebooks & 300 DPI Figures | Full Architecture & Negative Controls (`paper3/DECISIONS_PAPER3.md`) | `paper3/MATH_PAPER3.md`, `paper3/DECISIONS_PAPER3.md`, `notebooks/`, `scripts/generate_paper3_figures_clean.py` |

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

(Note: For production L4/autonomous-truck stacks operating on open highways without target boards or IMU pre-integration, only raw RGB frames, point clouds, and camera intrinsics P2 from calib.txt are required.)

## Quickstart & Reproduction

### 1. Environment Setup & C++/CUDA Extension Build

```bash
python3 -m venv virtenv && source virtenv/bin/activate
pip install -r requirements.txt
python3 setup.py build_ext --inplace
```

### 2. Benchmark Real-Time C++/ATen Solver (430.5 Hz)

```bash
python3 -m scripts.benchmark_se3_cpp
```

### 3. Reproduce Paper 1 (v1.0.0) & Paper 2 (v2.0.0) Benchmarks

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

### 4. Reproduce Paper 3 (v3.0.0) Adverse-Weather ($360^\circ$) Benchmarks

```bash
# Run full Boreas snowstorm (150 scans) & nuScenes 6-camera rain/night (121 keyframes) suite
python3 -m scripts.build_paper3_complete

# Generate crisp 300 DPI vector figures in paper3/figures/
python3 -m scripts.generate_paper3_figures_clean
```
