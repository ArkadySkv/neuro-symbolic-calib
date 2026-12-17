# Mathematical & Algorithmic Architecture (Paper 3)

## 1. Hawkes Clutter Filter & Unbalanced Sinkhorn OT
- **Spatial Hawkes Intensity:** $\lambda_{\text{snow}}(\mathbf{p}_i) = \sum_{j \in \mathcal{N}_{1.5\,\text{m}}(i)} \alpha_h \beta_r e^{-\beta_r \|\mathbf{p}_i - \mathbf{p}_j\|_2}$ (Bacry et al., 2015).
- **Beer-Lambert Attenuation:** $I(d) = I_0 e^{-2\beta_{\text{ext}}d}$ (Bijelic et al., 2020).
- **Unbalanced Sinkhorn OT:** Marginal scaling exponent $p_{\text{ub}} = \tau_{\text{KL}} / (\tau_{\text{KL}} + \varepsilon)$ (Chizat et al., 2018).

## 2. Decoupled 6-DoF SRKMK4 & Quadratic Quantum Projectors
- **6-DoF SRKMK4:** 4th-order Runge-Kutta-Munthe-Kaas integration on $\mathrm{SU}(2) \ltimes \mathbb{R}^3$ (Munthe-Kaas, 1999) with Skorokhod-Frechet normal-cone projection (Lions & Sznitman, 1984).
- **Quadratic Quantum Projectors:** $w_j^2 = (w_j^{\text{VN}} \cdot w_j^{\text{IRLS}})^2$ (Birkhoff & von Neumann, 1936; Hartley et al., 2013), achieving $158\times$ occlusion suppression.

## 3. Simplicial H1 ZigZag, Zhegalkin ANF & 6D Fiber Certificate
- **Sheaf & Simplicial Ring:** Cellular sheaf coboundary $\Omega_{ij} = \mathbf{T}_i \mathbf{T}_j^{-1} \mathbf{T}_{ij}^{-1}$ (Hansen & Ghrist, 2019; Battiston et al., 2020) with Betti-1 invariant $\beta_1 \in \{0, 1\}$.
- **Zhegalkin ANF Triads:** Cubic monomials $x_a x_b x_c$ over $\mathbb{F}_2$ (Zhegalkin, 1927) weighted by $(1 + 30\kappa_{abc})^{-1}$ and Master-Anchor election $c^* = \arg\max_j W_j^{\text{ANF}}$.
- **6D Certificate:** $\mathcal{S}_t = (\mathbf{T}_t, \mathbf{p}_t \in [0,1]^6, (\beta_1, \kappa_{\text{ANF}}, c^*), \boldsymbol{\Sigma}_{6\times 6})$ with anisotropic gain $\mathbf{K}_t = \operatorname{diag}(0.45\mathbf{p}_t)(\mathbf{I}_6 + 450\boldsymbol{\Sigma}_{6\times 6})^{-1}$.
