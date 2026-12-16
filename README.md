# Neuro-Symbolic & Manifold-Stochastic Online LiDAR–Camera Calibration

Targetless online extrinsic calibration ($\mathbf{T}_{CL} \in \mathrm{SE}(3)$) engineered for degenerate highway regimes (KITTI Seq 01) and structured urban environments (KITTI Seq 05) under large initial miscalibrations (±5°, ±50 cm), without external targets, IMU, or HD maps.


## Key Results (KITTI Odometry)

| Benchmark | Method | Trans MAE (cm) | X / Y / Z (cm) | Rot MAE (°) | Geodesic Rot (°) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Urban (Seq 05, 2,761 frames) | Baseline (LCCNet) | 10.88 | 25.10 / 2.84 / 4.69 | 0.435 | 1.001 |
| Urban (Seq 05, 2,761 frames) | Canonical $\mathrm{SE}(3)$ (Ours) | **3.28** | **2.27 / 2.58 / 5.00** | **0.211** | **0.404** |
| Highway (Seq 01, 1,101 frames) | Baseline (LCCNet) | 14.68 | 25.37 / 11.55 / 7.11 | 1.614 | 3.303 |
| Highway (Seq 01, 1,101 frames) | Canonical $\mathrm{SE}(3)$ (Ours) | **2.61** | **4.01 / 1.72 / 2.10** | **0.827** | **1.498** |

*Paired two-sided Wilcoxon signed-rank tests against Baseline: $p < 10^{-100}$ across all metrics and sequences.*

## Formula-to-Code Traceability

| Component | Theoretical Reference | Implementation |
| :--- | :--- | :--- |
| Cost-Volume Regressor & Lie Maps | Lv et al. (2021); Solà et al. (2018) | `models/cost_volume.py`, `csrc/lidar_proj_kernel.cu` |
| C++/ATen Damped Cholesky $\mathrm{SE}(3)$ Step (430.5 Hz) | Nocedal & Wright (2006); Barfoot (2024) | `csrc/se3_optimizer.cpp`, `scripts/benchmark_se3_cpp.py` |
| Differentiable Cauchy LTN Axioms | Badreddine et al. (2022); Jang (1993) | `models/symbolic_losses.py` |
| Bayesian Laplace–Gauss-Newton | Nocedal & Wright (2006); Barfoot (2024) | `models/se3_refiner_dp.py` |
| Nash Game, Velocity G-VPIN & CATE | Monderer & Shapley (1996); Easley et al. (2012); Skvortsov (SSRN 7704859) | `scripts/generate_paper_artifacts.py` |
| Split-Bundle $\mathrm{SE}(3)$ SDE & ZigZag Fréchet | Hsu (2002); Pennec (2006); Skvortsov (Zenodo 25184426) | `scripts/generate_paper_artifacts.py` |


## Dataset Setup (KITTI Odometry)

Download the **KITTI Odometry** benchmark (color images `data_odometry_color.zip`, Velodyne laser scans `data_odometry_velodyne.zip`, and calibration files `data_odometry_calib.zip`) and extract them into `dataset/sequences/`:

```text
dataset/sequences/
├── 00/  # Training split (4,541 urban frames)
│   ├── calib.txt
│   ├── image_2/
│   └── velodyne/
├── 01/  # Degenerate highway stress-test (1,101 frames)
└── 05/  # Structured urban test split (2,761 frames)
```

*(Note: For production L4/autonomous-truck stacks operating on open highways without target boards or IMU pre-integration, only raw RGB frames, point clouds, and camera intrinsics `P2` from `calib.txt` are required.)*

## Quickstart

```bash
# 1. Build C++/CUDA projection & SE(3) extension
python3 setup.py build_ext --inplace

# 2. Generate publication figures (300 DPI PDF/PNG) & run Wilcoxon significance tests
python3 -m scripts.generate_paper_artifacts
```
