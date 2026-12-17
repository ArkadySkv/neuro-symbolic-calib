# Phase 3 Architectural & Empirical Decisions Log (`paper3/DECISIONS_PAPER3.md`)

**Author:** Arkadii O. Skvortsov  
**Date:** 2026-12-17  
**Scope:** Engineering, mathematical, and experimental governance decisions for Part III of the calibration trilogy ($360^\circ$ simplicial sheaf calibration, Zhegalkin quantum triad puzzles, and adverse-weather validation on `Boreas` and `nuScenes`).

---

## 1. Dual-Dataset Adverse Weather Validation: `nuScenes v1.0-mini` + `Boreas` Snowstorm (`D17`)
- **Decision:** Paired `nuScenes v1.0-mini` (6-camera $360^\circ$ surround-view ring `CAM_FRONT`..`CAM_FRONT_LEFT` + 32-beam `LIDAR_TOP` across real rain and night scenes `scene-1077`, `scene-1094`, `scene-1100`) with real Canadian winter blizzard scans from `Boreas` (`boreas-2021-01-26-11-22`, 128-beam Velodyne Alpha-Prime).
- **Reason:** Mirrors production L4/L5 driverless truck sensor suites operating across multi-camera blind-spot occlusions and heavy precipitation backscatter without human fallback.

## 2. Spatio-Temporal Hawkes Clutter Filter + Unbalanced Sinkhorn OT (`D18`)
- **Decision:** Modeled near-field snowflake swirls and raindrop splashes (`13.3%` mean, `17.8%` peak point fraction in `Boreas` within a $0.5\text{--}6.5\,\text{m}$ near-sensor vortex evaluated over $1.5\,\text{m}$ spatial neighborhoods) via a self-exciting Hawkes intensity kernel $\lambda_{\text{snow}}(\mathbf{p})$ (Bacry et al., 2015) coupled with Beer–Lambert range attenuation $I(d) = I_0 e^{-2\beta_{\text{ext}}d}$ (Bijelic et al., 2020) and Unbalanced Sinkhorn Optimal Transport ($\tau_{\text{KL}} = 0.30$, Chizat et al., 2018).
- **Impact:** Reduced real Canadian snowstorm calibration error from `16.53 cm / 1.916°` to `3.69 cm / 0.599°` (spatial filter alone) and `1.89 cm / 0.223°` with 6-DoF `SRKMK4` + Unbalanced OT.

## 3. Decoupled 6-DoF Stochastic RKMK4 (`SRKMK4`) on $\mathrm{SU}(2) \ltimes \mathbb{R}^3$ (`D19`)
- **Decision:** Replaced first-order Euler updates with a 4th-order Runge–Kutta–Munthe–Kaas stochastic integrator (`SRKMK4`, Munthe-Kaas, 1999) using inverse exponential differential commutator corrections $d\exp_u^{-1}(v) = v - \frac{1}{2}[u,v]$ and Skorokhod–Fréchet normal-cone trust-ball projection (Lions & Sznitman, 1984), extracting pure $3\times 3$ rotations into $\mathrm{SU}(2)$ separately from $\mathbb{R}^3$ translations (`Approach 4`: `0.98 cm / 0.218°`).
- **Reason:** Coupled $\mathfrak{se}(3)$ twist logs mix large translational offsets ($18\,\text{cm}$) into rotation via the inverse left Jacobian $\mathbf{V}^{-1}(\phi)$, causing $12.9^\circ\text{--}13.6^\circ$ rotational drift.

## 4. Simplicial $H_1$ ZigZag Cycle Persistence ($\beta_1 \in \{0, 1\}$) & All-Pairs $(N-1)$ Homotopy (`D20`)
- **Decision:** Represented the 6-camera ring as a cellular sheaf (Hansen & Ghrist, 2019) and simplicial 1-cycle $H_1$ (Battiston et al., 2020) governed by ZigZag Betti-1 barcodes ($\beta_1(t) \in \{0, 1\}$), expanding pairwise coupling across all $\binom{6}{2} = 15$ edges ($N(N-1)=30$ directed homotopies) weighted by Cauchy IRLS M-estimation (Hartley et al., 2013; `Approach 5`: `0.84 cm / 0.153°`).
- **Negative Control A (Rejected):** Naive cumulative cover shifts around $S^1$ without Baker–Campbell–Hausdorff (`BCH`) curvature projection diverged to `10.84 cm / 21.526°`.

## 5. Quadratic Quantum Purity Projectors ($w_j^2$) Over Hard Binary Cutoffs (`D21`)
- **Decision:** Replaced hard binary thresholds (`Negative Control B`: $\{0, 1\}$ cutoffs on `nuScenes`, `0.96 cm / 0.185°`) with quadratic quantum purity projectors $w_j^2 = (w_j^{\text{VN}} w_j^{\text{IRLS}})^2$ (Birkhoff & von Neumann, 1936) in `float64` (`Approach 6`: `0.76 cm / 0.139°`), suppressing mud-occluded cameras by $158\times$ ($0.88^2 / 0.07^2 = 158.0$) while preserving residual road-plane pitch observability.

## 6. Zhegalkin Polynomial (ANF over $\mathbb{F}_2$) Triad Consensus & Master-Anchor Invariance (`D22`)
- **Decision:** Evaluated cubic monomials $x_a x_b x_c$ in the Zhegalkin Algebraic Normal Form over $\mathbb{F}_2$ (Zhegalkin, 1927) weighted by inverse triad holonomy curvature $(1 + 30\kappa_{abc})^{-1}$ (`Approach 7`: `0.73 cm / 0.134°`) and verified exact gauge invariance under dynamic Master-Anchor leader election $c^* = \arg\max_j W_j^{\text{ANF}}$ (`Approach 8`: `0.73 cm / 0.134°`).

## 7. Sub-Camera 1D Fiber Decomposition & Greedy Barycentric Pruning (`D23`)
- **Decision:** Split $\mathfrak{se}(3) = \mathfrak{su}(2) \ltimes \mathbb{R}^3$ into six individual 1D Lie-algebra fibers $(t_x, t_y, t_z, \phi_x, \phi_y, \phi_z)$ and applied $O(N \log N)$ greedy barycentric pruning per fiber (`Approach 9`: `0.74 cm / 0.135°` on `nuScenes`, `1.81 cm / 0.206°` on `Boreas`).

## 8. Unified 6D Topological-Quantum Certificate ($\mathcal{S}_t$) & Trilogy Closure (`D24`)
- **Decision:** Extracted a 4-component state abstraction $\mathcal{S}_t = (\mathbf{T}_t, \mathbf{p}_t \in [0,1]^6, (\beta_1, \kappa_{\text{ANF}}, c^*), \boldsymbol{\Sigma}_{6\times 6})$ (`models/topological_quantum_abstraction.py`) and closed an anisotropic Cramér–Rao Kalman–Fréchet loop (`Approach 10`), achieving **`0.59 cm / 0.105°`** on `nuScenes` rain/night ($10.44\times$ over independent Paper 2, $7.15\times$ / $3.16\times$ over SE-Sync, $6.56\times$ / $2.96\times$ over Bijelic et al.) and **`1.75 cm / 0.193°`** on `Boreas` snowstorm ($9.45\times$ / $9.93\times$ over Raw MAP). Froze the trilogy at Paper 3.
