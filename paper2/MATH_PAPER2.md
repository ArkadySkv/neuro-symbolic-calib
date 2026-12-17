# Mathematical & Algorithmic Architecture (Paper 2)

## 1. Upper-Hemisphere 4D Spinor Lifting on SU(2)
- **Spinor Map:** $\mathbf{U}(\phi) = \cos(\|\phi\|/2)\mathbf{I}_2 - i\sin(\|\phi\|/2)(\hat{\phi}\cdot\boldsymbol{\sigma}) \in \mathbb{S}^3_+ \cong \mathrm{SU}(2)$ restricted to $q_0 \ge 0$.
- **Gauge Stability:** Eliminates $\mathrm{U}(1)$ phase ambiguity and $\pm\mathbf{U}$ sign jumps across continuous trajectories.

## 2. Petz-Von Neumann Channel & EWL Potential Game
- **Density Matrix Denoising:** Normalized observation covariance $\rho_{\text{obs}}$ processed via Petz recovery map and anisotropic $3\times 3$ Kraus operators on $\mathbb{S}^3$ (`0.108°` urban axis MAE).
- **Two-Qubit EWL Game:** Entangled strategy space $\mathbb{C}^2 \otimes \mathbb{C}^2$ balancing sensor trust against prior inertia (`2.60 cm / 1.471°` highway accuracy).

## 3. Schrodinger-Bures-Wasserstein Transport & Hysteresis
- **Bures-Wasserstein Metric:** $d_{\text{BW}}^2(\rho_1, \rho_2) = \operatorname{Tr}(\rho_1 + \rho_2 - 2(\rho_1^{1/2}\rho_2\rho_1^{1/2})^{1/2})$.
- **Recovery Hysteresis:** Compresses highway-to-urban (`Seq 01 -> Seq 05`) post-exit covariance lag loop area by $41.8\%$ (`3.83 -> 2.23 deg·s`).
