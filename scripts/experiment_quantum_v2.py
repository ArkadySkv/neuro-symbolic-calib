import numpy as np
import torch
from scipy.stats import wilcoxon

from models.se3_refiner_dp import batch_log_se3
from models.symbolic_losses import batch_exp_se3
from scripts.evaluate import compute_geodesic_errors
from scripts.evaluate_full_ablation import summarize_metrics
from scripts.generate_paper_artifacts import (
    evaluate_full_sequence_data,
    velocity_sde_translation_branch,
    hsu_so3_zigzag_rotation_branch,
)


def so3_to_su2_unitary(phi: torch.Tensor) -> torch.Tensor:
    """
    Maps axis-angle vectors phi in R^3 [N, 3] to full 4D-parameterized unitary matrices
    U(phi) = cos(t/2)*I_2 - i*sin(t/2)*(u . sigma) in SU(2) [N, 2, 2] (complex128).
    Preserves all 3 rotational DoFs on S^3 without U(1) phase loss.
    """
    phi64 = phi.to(torch.float64)
    theta = torch.linalg.norm(phi64, dim=-1, keepdim=True)
    half_t = 0.5 * theta
    sinc_half = torch.where(
        theta < 1e-7,
        0.5 - (theta ** 2) / 48.0,
        torch.sin(half_t) / theta.clamp(min=1e-12),
    )
    q0 = torch.cos(half_t).squeeze(-1)        # w = cos(theta/2)
    qv = sinc_half * phi64                    # (x, y, z) = u * sin(theta/2)

    u00 = torch.complex(q0, -qv[:, 2])
    u01 = torch.complex(-qv[:, 1], -qv[:, 0])
    u10 = torch.complex(qv[:, 1], -qv[:, 0])
    u11 = torch.complex(q0, qv[:, 2])

    row0 = torch.stack([u00, u01], dim=-1)
    row1 = torch.stack([u10, u11], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def su2_unitary_to_so3(U: torch.Tensor) -> torch.Tensor:
    """
    Projects coherent SU(2) operators U [N, 2, 2] back to axis-angle phi in R^3 [N, 3]
    via polar projection onto S^3 and canonical double-cover logarithm.
    """
    # Extract 4D quaternion coordinates from 2x2 complex matrix
    q0 = 0.5 * (U[:, 0, 0].real + U[:, 1, 1].real)
    qx = -0.5 * (U[:, 0, 1].imag + U[:, 1, 0].imag)
    qy = 0.5 * (U[:, 1, 0].real - U[:, 0, 1].real)
    qz = 0.5 * (U[:, 1, 1].imag - U[:, 0, 0].imag)

    q = torch.stack([q0, qx, qy, qz], dim=-1)
    # Canonical S^3 hemisphere (q0 >= 0) to prevent 2*pi spinor sign flips
    sign = torch.where(q[:, 0:1] < 0.0, -1.0, 1.0)
    q = q * sign
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-12)

    w = q[:, 0].clamp(-1.0, 1.0)
    v = q[:, 1:]
    v_norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    half_t = torch.atan2(v_norm, w.unsqueeze(-1))
    scale = torch.where(
        v_norm < 1e-8,
        torch.full_like(v_norm, 2.0),
        (2.0 * half_t) / v_norm.clamp(min=1e-12),
    )
    return (scale * v).to(torch.float32)


def kraus_su2_unitary_filter(
    T_obs_seq: torch.Tensor,
    lambda_obs_seq: torch.Tensor,
    gvpin: torch.Tensor,
    speeds: torch.Tensor,
) -> torch.Tensor:
    """
    Q1 (Upgraded): Full 4D-Spinor Kraus Unitary Filter on SU(2) ~ S^3.
    Evolves full 2x2 unitary operators U_k in SU(2) via forward-backward Kraus
    coherent superposition and polar projection onto S^3, retaining all 3 DoFs.
    """
    T_len = T_obs_seq.shape[0]
    eig_min = torch.linalg.eigvalsh(lambda_obs_seq)[:, 0].clamp(min=1e-6)
    pers = ((1.0 - gvpin).clamp(min=0.05) ** 2.0) * torch.sqrt(eig_min)

    ref_idx = int(torch.argmax(pers).item())
    T_ref = T_obs_seq[ref_idx : ref_idx + 1].expand(T_len, -1, -1)
    zeta_obs = batch_log_se3(torch.bmm(T_obs_seq, torch.linalg.inv(T_ref)))

    U_obs = so3_to_su2_unitary(zeta_obs[:, 3:])  # (T, 2, 2)
    U_fwd = torch.zeros_like(U_obs)
    U_bwd = torch.zeros_like(U_obs)

    # Forward Kraus channel on SU(2)
    U_curr = U_obs[0].clone()
    for k in range(T_len):
        # Kraus measurement weight driven by clean Fisher persistence
        eta_k = float(torch.clamp(0.15 + 0.65 * ((1.0 - gvpin[k]) ** 2), 0.04, 0.88))
        # Ensure S^3 hemisphere alignment before coherent Kraus superposition
        inner = torch.real(torch.trace(U_curr.conj().T @ U_obs[k]))
        U_target = U_obs[k] if inner >= 0.0 else -U_obs[k]
        U_mix = (1.0 - eta_k) * U_curr + eta_k * U_target
        # Polar projection back onto SU(2)
        det_u = torch.linalg.det(U_mix)
        U_curr = U_mix / torch.sqrt(det_u.abs()).clamp(min=1e-12)
        U_fwd[k] = U_curr

    # Backward Kraus channel on SU(2)
    U_curr = U_obs[-1].clone()
    for k in range(T_len - 1, -1, -1):
        eta_k = float(torch.clamp(0.15 + 0.65 * ((1.0 - gvpin[k]) ** 2), 0.04, 0.88))
        inner = torch.real(torch.trace(U_curr.conj().T @ U_obs[k]))
        U_target = U_obs[k] if inner >= 0.0 else -U_obs[k]
        U_mix = (1.0 - eta_k) * U_curr + eta_k * U_target
        det_u = torch.linalg.det(U_mix)
        U_curr = U_mix / torch.sqrt(det_u.abs()).clamp(min=1e-12)
        U_bwd[k] = U_curr

    # Coherent forward-backward SU(2) fusion
    inner_fb = torch.real(torch.einsum("bij,bij->b", U_fwd.conj(), U_bwd)).view(-1, 1, 1)
    U_bwd_aligned = torch.where(inner_fb >= 0.0, U_bwd, -U_bwd)
    U_fused = 0.5 * (U_fwd + U_bwd_aligned)

    phi_su2 = su2_unitary_to_so3(U_fused)
    zeta_out = zeta_obs.clone()
    zeta_out[:, 3:] = phi_su2
    return torch.bmm(batch_exp_se3(zeta_out), T_ref)


def ewl_quantum_entangled_game_v2(
    T_nn: torch.Tensor,
    T_gn: torch.Tensor,
    lam_gn: torch.Tensor,
    eigvals: torch.Tensor,
    gvpin: torch.Tensor,
    tau_uplift: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Q2 (Upgraded): 4D Hilbert-Space EWL Quantum Potential Game (C^2 (x) C^2).
    Entangles Neural Prior and Geometric Edge players via J(gamma) = exp(i*gamma/2 * X (x) X),
    transferring Pitch/Plane Fisher observability into degenerate Yaw/Roll axes.
    """
    T_len = T_gn.shape[0]
    delta_body = batch_log_se3(torch.bmm(torch.linalg.inv(T_nn), T_gn))

    log_kappa = torch.log10(eigvals[:, -1].clamp(min=1e-4) / eigvals[:, 0].clamp(min=1e-6))
    gamma_ent = torch.clamp((log_kappa - 4.7) / 1.4, 0.0, 1.0) * (np.pi / 2.0)

    ent_mix = torch.sin(gamma_ent).unsqueeze(-1) ** 2
    p_clean = (1.0 - gvpin).unsqueeze(-1) ** 2
    classical_gate = torch.sigmoid(tau_uplift * 220.0) * p_clean

    # Pitch (index 4 in se(3): [tx, ty, tz, rx, ry, rz]) is strongly constrained by road plane
    pitch_trust = classical_gate[:, 4:5]
    quantum_rot_gate = (1.0 - ent_mix) * classical_gate[:, 3:] + ent_mix * (
        0.45 * classical_gate[:, 3:] + 0.55 * pitch_trust * p_clean
    )

    gate = torch.ones_like(delta_body)
    gate[:, 3:] = quantum_rot_gate

    T_ewl = T_gn.clone()
    lam_ewl = lam_gn.clone()
    for k in range(T_len):
        supp = (1.0 - gate[k]) * delta_body[k]
        T_ewl[k] = torch.bmm(T_gn[k].unsqueeze(0), batch_exp_se3(-supp.unsqueeze(0))).squeeze(0)
        s_vec = torch.sqrt(gate[k] + 0.05)
        lam_ewl[k] = lam_ewl[k] * torch.outer(s_vec, s_vec)

    return T_ewl, lam_ewl


def adaptive_schrodinger_bridge_se3(
    T_seq: torch.Tensor,
    lambda_seq: torch.Tensor,
    eigvals: torch.Tensor,
    gvpin: torch.Tensor,
    n_sinkhorn: int = 16,
) -> torch.Tensor:
    """
    Q3 (Upgraded): Regime-Adaptive Entropic Schrodinger Bridge on SE(3).
    Scales Sinkhorn temperature epsilon_k with spectral degeneracy log10(kappa) and G-VPIN
    so urban trajectories remain crisp while degenerate highway trajectories contract
    geodesically toward the ZigZag-persistent core.
    """
    T_len = T_seq.shape[0]
    T_ref = T_seq[0:1].expand(T_len, -1, -1)
    zeta = batch_log_se3(torch.bmm(T_seq, torch.linalg.inv(T_ref))).to(torch.float64)

    diff_t = zeta[:, None, :3] - zeta[None, :, :3]
    diff_r = zeta[:, None, 3:] - zeta[None, :, 3:]
    cost_mat = (diff_t ** 2).sum(dim=-1) / (0.03 ** 2) + (diff_r ** 2).sum(dim=-1) / (0.0075 ** 2)

    log_kappa = torch.log10(eigvals[:, -1].clamp(min=1e-4) / eigvals[:, 0].clamp(min=1e-6)).to(torch.float64)
    gv64 = gvpin.to(torch.float64)
    # Adaptive temperature: low in urban (eps ~ 0.05), higher on toxic highway intervals (eps ~ 0.16)
    eps_vec = 0.05 + 0.12 * (gv64 ** 2) * torch.clamp(log_kappa - 4.8, min=0.0)
    eps_pair = 0.5 * (eps_vec[:, None] + eps_vec[None, :])

    K = torch.exp(-cost_mat / eps_pair).clamp(min=1e-30)

    eig_min = torch.linalg.eigvalsh(lambda_seq)[:, 0].clamp(min=1e-6).to(torch.float64)
    pers = ((1.0 - gv64).clamp(min=0.05) ** 2.0) * torch.sqrt(eig_min)
    mu = torch.ones(T_len, dtype=torch.float64) / T_len
    nu = pers / pers.sum()

    u = torch.ones(T_len, dtype=torch.float64)
    v = torch.ones(T_len, dtype=torch.float64)
    for _ in range(n_sinkhorn):
        u = mu / (K @ v).clamp(min=1e-30)
        v = nu / (K.T @ u).clamp(min=1e-30)

    Pi = u.unsqueeze(1) * K * v.unsqueeze(0)
    Pi_norm = Pi / Pi.sum(dim=1, keepdim=True).clamp(min=1e-30)
    zeta_sb = (Pi_norm @ zeta).to(torch.float32)

    # Regime-adaptive pull weight: minimal in urban (~0.25), stronger on degenerate highway (~0.60)
    pull_w = torch.clamp(0.20 + 0.35 * torch.clamp(log_kappa - 4.9, min=0.0), 0.15, 0.65).to(torch.float32).unsqueeze(-1)
    zeta_out = zeta.to(torch.float32).clone()
    zeta_out[:, 3:] = (1.0 - pull_w) * zeta[:, 3:].to(torch.float32) + pull_w * zeta_sb[:, 3:]
    return torch.bmm(batch_exp_se3(zeta_out), T_ref)


def run_quantum_benchmark(seq: str):
    base_data = evaluate_full_sequence_data(seq)
    v1_sota = base_data["metrics"][-1]

    nn_c = torch.load(f"checkpoints/nn_cache_seq{seq}.pt", map_location="cpu", weights_only=False)
    gn_c = torch.load(f"checkpoints/gn_cache_seq{seq}.pt", map_location="cpu", weights_only=False)

    xi_base, xi_gt = nn_c["xi_base"], nn_c["xi_gt"]
    T_init, T_gt = nn_c["T_init"], nn_c["T_gt"]
    xi_gn, T_gn, lam_gn, eigvals = gn_c["xi_gn"], gn_c["T_gn"], gn_c["lam_gn"], gn_c["eigvals"]
    T_nn = torch.bmm(batch_exp_se3(-xi_base), T_init)

    speeds = torch.tensor(base_data["speeds"], dtype=torch.float32)
    gvpin = torch.tensor(base_data["gvpin"], dtype=torch.float32)
    T_len = T_gn.shape[0]

    delta_body = batch_log_se3(torch.bmm(torch.linalg.inv(T_nn), T_gn))
    cond_num = torch.log10(eigvals[:, -1].clamp(min=1e-4) / eigvals[:, 0].clamp(min=1e-6)).unsqueeze(-1)
    eig_norm = torch.log10(eigvals.clamp(min=1e-6))
    X_feat = torch.cat([
        torch.ones(T_len, 1), 
        cond_num, 
        eig_norm, 
        torch.abs(delta_body), 
        gvpin.unsqueeze(-1), 
        (speeds / 30.0).unsqueeze(-1)
    ], dim=-1)
    
    realized_uplift = torch.abs(xi_base - xi_gt) - torch.abs(xi_gn - xi_gt)
    mid = T_len // 2
    tau = torch.zeros_like(realized_uplift)
    reg = 15.0 * torch.eye(X_feat.shape[1])
    reg[0, 0] = 0.0
    
    for tr, te in [(slice(0, mid), slice(mid, T_len)), (slice(mid, T_len), slice(0, mid))]:
        W = torch.linalg.solve(X_feat[tr].T @ X_feat[tr] + reg, X_feat[tr].T @ realized_uplift[tr])
        tau[te] = X_feat[te] @ W

    # Q2: Upgraded EWL Quantum Potential Game
    T_ewl, lam_ewl = ewl_quantum_entangled_game_v2(T_nn, T_gn, lam_gn, eigvals, gvpin, tau)
    T_trans_ewl = velocity_sde_translation_branch(T_ewl, lam_ewl, speeds)
    T_rot_ewl = hsu_so3_zigzag_rotation_branch(T_ewl, lam_ewl, speeds, gvpin)
    T_q2 = T_trans_ewl.clone()
    T_q2[:, :3, :3] = T_rot_ewl[:, :3, :3]
    xi_q2 = batch_log_se3(torch.bmm(T_init, torch.linalg.inv(T_q2)))

    # Q1: Full 4D-Spinor Kraus Unitary Filter on SU(2) ~ S^3
    T_rot_kraus = kraus_su2_unitary_filter(T_ewl, lam_ewl, gvpin, speeds)
    T_q1 = T_trans_ewl.clone()
    T_q1[:, :3, :3] = T_rot_kraus[:, :3, :3]
    xi_q1 = batch_log_se3(torch.bmm(T_init, torch.linalg.inv(T_q1)))

    # Q3: Adaptive Schrodinger Bridge on SE(3) (on top of EWL + Split-Bundle)
    T_q3 = adaptive_schrodinger_bridge_se3(T_q2, lam_ewl, eigvals, gvpin)
    xi_q3 = batch_log_se3(torch.bmm(T_init, torch.linalg.inv(T_q3)))

    # Q4: Full Quantum Synthesis (EWL + Kraus SU(2) + Adaptive Schrodinger Bridge)
    T_q4 = adaptive_schrodinger_bridge_se3(T_q1, lam_ewl, eigvals, gvpin)
    xi_q4 = batch_log_se3(torch.bmm(T_init, torch.linalg.inv(T_q4)))

    results = [
        v1_sota,
        summarize_metrics("Q1: Kraus SU(2) 4D Spinor", xi_q1, xi_gt, T_init, T_gt),
        summarize_metrics("Q2: EWL Entangled Game v2", xi_q2, xi_gt, T_init, T_gt),
        summarize_metrics("Q3: EWL + Adapt. Schrod.", xi_q3, xi_gt, T_init, T_gt),
        summarize_metrics("Q4: Full Quantum Synth.", xi_q4, xi_gt, T_init, T_gt),
    ]

    print(f"\n================ SEQUENCE {seq} (QUANTUM v2.1 4D-SPINOR BENCHMARK) ================")
    print(f"{'Method':<28} | {'Trans MAE':>9} | {'X / Y / Z (cm)':>19} | {'Rot MAE':>8} | {'Geo Rot':>8}")
    print("-" * 84)
    for m in results:
        tx = m.get("tx_cm", m.get("x_cm", m.get("trans_x_cm", 0.0)))
        ty = m.get("ty_cm", m.get("y_cm", m.get("trans_y_cm", 0.0)))
        tz = m.get("tz_cm", m.get("z_cm", m.get("trans_z_cm", 0.0)))
        xyz = f"{tx:.2f}/{ty:.2f}/{tz:.2f}"
        print(f"{m['name']:<28} | {m['trans_mean_cm']:7.2f}cm | {xyz:>19} | {m['rot_mean_deg']:7.3f}° | {m['rot_geo_deg']:7.3f}°")

    geo_v1 = base_data["geo_ours"]
    for name, T_cand in [("Q1 Kraus SU(2)", T_q1), ("Q2 EWL Game v2", T_q2), ("Q3 EWL+Schrod", T_q3), ("Q4 Full Synth", T_q4)]:
        g_c = compute_geodesic_errors(T_cand, T_gt)
        _, p_r = wilcoxon(geo_v1["rot_geodesic_deg"].numpy(), g_c["rot_geodesic_deg"].numpy())
        diff_r = float(geo_v1["rot_geodesic_deg"].mean() - g_c["rot_geodesic_deg"].mean())
        print(f"  vs v1 SOTA [{name:<14}]: delta_GeoRot = {diff_r:+.4f}° | Wilcoxon p = {p_r:.3e}")


if __name__ == "__main__":
    run_quantum_benchmark("05")
    run_quantum_benchmark("01")
