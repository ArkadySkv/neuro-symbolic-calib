# Mathematical & Algorithmic Architecture (Paper 1)

## 1. Left-Multiplicative SE(3) Gauss-Newton MAP
- **Manifold Update:** $\mathbf{T}_{\text{pred}} = \exp(-\xi^\wedge)\mathbf{T}_{\text{init}}$, where $\xi = [\rho^\top, \phi^\top]^\top \in \mathfrak{se}(3)$.
- **Damped Cholesky Solver:** $(\mathcal{I}(\mathbf{T}) + \lambda \mathbf{I}_6)\Delta\xi = -\mathbf{g}(\mathbf{T})$ solved in C++/ATen (`2.323 ms/frame`, `430.5 Hz`).
- **Observability Condition Number:** $\kappa(\mathcal{I}) = \lambda_{\max}(\mathcal{I}) / \lambda_{\min}(\mathcal{I})$ surges $7.47\times$ on open highways (`Seq 01` vs. `Seq 05`).

## 2. Cauchy Logic Tensor Networks & Game-Theoretic Gating
- **Cauchy LTN Axioms:** Differentiable `pMeanError` aggregation over geometric reprojection and normal-alignment predicates (`models/symbolic_losses.py`).
- **Potential Nash Allocation & G-VPIN:** Velocity-adaptive geometric toxicity index coupled with 2-fold out-of-fold CATE uplift gating.

## 3. Split-Bundle SDE & ZigZag Persistent Fréchet Barycenter
- **Split-Bundle Transport:** Canonical decomposition $\mathrm{SE}(3) = \mathbb{R}^3 \rtimes \mathrm{SO}(3)$ preventing translational lever-arm coupling.
- **ZigZag Persistence:** Top-$40\%$ persistent Riemannian Fréchet barycenter $\arg\min_{\mathbf{T}} \sum_k w_k d_{\mathrm{SE}(3)}^2(\mathbf{T}, \mathbf{T}_k)$.
