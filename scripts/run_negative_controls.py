"""
Reproducible Negative Controls Suite:
- Phase 1 (6a-6d): Exact post-hoc variants reported in Paper 1 (DOI: 10.5281/zenodo.25236786)
- Phase 2 (P2-Neg1..P2-Neg5): All 5 rejected quantum spinor / spectral variants from Paper 2
"""
import numpy as np
import torch

from models.se3_refiner_dp import batch_log_se3
from models.symbolic_losses import batch_exp_se3
from scripts.evaluate_full_ablation import summarize_metrics
from scripts.generate_paper_artifacts import (
    evaluate_full_sequence_data,
    velocity_sde_translation_branch,
    hsu_so3_zigzag_rotation_branch,
    split_bundle_parallel_transport,
)
from scripts.experiment_quantum_v2 import (
    kraus_su2_unitary_filter,
    ewl_quantum_entangled_game_v2,
    adaptive_schrodinger_bridge_se3,
)
from scripts.experiment_quantum_v2_2 import (
    so3_to_su2_unitary,
    su2_unitary_to_so3,
    log_su2_map,
    exp_su2_map,
    su2_mul,
    su2_conj_t,
)

def belavkin_bloch_1qubit(T_obs_seq: torch.Tensor, lambda_obs_seq: torch.Tensor, gvpin: torch.Tensor) -> torch.Tensor:
    """P2-Neg1: 1-Qubit Bloch Sphere S^2 Belavkin Filter (loses U(1) gauge phase)."""
    T_len = T_obs_seq.shape[0]
    eig_min = torch.linalg.eigvalsh(lambda_obs_seq)[:, 0].clamp(min=1e-6)
    pers = ((1.0 - gvpin).clamp(min=0.05) ** 2.0) * torch.sqrt(eig_min)
    ref_idx = int(torch.argmax(pers).item())
    T_ref = T_obs_seq[ref_idx : ref_idx + 1].expand(T_len, -1, -1)
    zeta_obs = batch_log_se3(torch.bmm(T_obs_seq, torch.linalg.inv(T_ref)))

    phi64 = zeta_obs[:, 3:].to(torch.float64)
    theta = torch.linalg.norm(phi64, dim=-1, keepdim=True)
    half_t = 0.5 * theta
    sinc_h = torch.where(theta < 1e-7, 0.5 - (theta ** 2) / 48.0, torch.sin(half_t) / theta.clamp(min=1e-12))
    c, sv = torch.cos(half_t).squeeze(-1), sinc_h * phi64
    psi = torch.stack([torch.complex(c, -sv[:, 2]), torch.complex(sv[:, 1], -sv[:, 0])], dim=-1)
    psi = psi / torch.linalg.norm(psi, dim=-1, keepdim=True).clamp(min=1e-12)
    proj = torch.einsum("bi,bj->bij", psi, psi.conj())
    eye2 = torch.eye(2, dtype=torch.complex128)

    rho_f = torch.zeros((T_len, 2, 2), dtype=torch.complex128)
    rho_curr = proj[0].clone()
    for k in range(T_len):
        g_dep = float(0.03 + 0.25 * gvpin[k])
        rho_p = (1.0 - g_dep) * rho_curr + 0.5 * g_dep * eye2
        eta = float(torch.clamp(0.18 + 0.55 * ((1.0 - gvpin[k]) ** 2), 0.05, 0.85))
        rho_curr = (1.0 - eta) * rho_p + eta * proj[k]
        rho_f[k] = rho_curr

    _, evecs = torch.linalg.eigh(rho_f)
    p_dom = evecs[:, :, 1] * torch.exp(-1j * torch.angle(evecs[:, 0:1, 1]))
    s_vec = torch.stack([-p_dom[:, 1].imag, p_dom[:, 1].real, -p_dom[:, 0].imag], dim=-1)
    sn = torch.linalg.norm(s_vec, dim=-1, keepdim=True)
    sc = torch.where(sn < 1e-8, torch.full_like(sn, 2.0), (2.0 * torch.atan2(sn, p_dom[:, 0:1].real.clamp(-1.0, 1.0))) / sn.clamp(min=1e-12))
    zeta_out = zeta_obs.clone()
    zeta_out[:, 3:] = (sc * s_vec).to(torch.float32)
    return torch.bmm(batch_exp_se3(zeta_out), T_ref)

def raw_or_deflated_s3_kraus(T_obs_seq: torch.Tensor, lambda_obs_seq: torch.Tensor, gvpin: torch.Tensor, speeds: torch.Tensor, deflate: bool = False) -> torch.Tensor:
    """P2-Neg4 (raw S^3 Kraus without von Neumann denoising) & P2-Neg5 (hard spectral deflation)."""
    T_len = T_obs_seq.shape[0]
    dtype = torch.float64
    eye3 = torch.eye(3, dtype=dtype)
    rot_rad = float(np.deg2rad(0.020))
    Q_rot_base = torch.diag(torch.tensor([rot_rad ** 2] * 3, dtype=dtype))
    U_obs = so3_to_su2_unitary(batch_log_se3(T_obs_seq)[:, 3:])
    U_fwd = torch.zeros_like(U_obs)
    P_filt = torch.zeros((T_len, 3, 3), dtype=dtype)
    log_k = torch.log10(torch.linalg.eigvalsh(lambda_obs_seq)[:, -1].clamp(min=1e-4) / torch.linalg.eigvalsh(lambda_obs_seq)[:, 0].clamp(min=1e-6))

    for k in range(T_len):
        Lam_raw = lambda_obs_seq[k, 3:, 3:].to(dtype) + 1e-6 * eye3
        if deflate:
            evals, evecs = torch.linalg.eigh(Lam_raw)
            degen_k = float(torch.sigmoid((log_k[k] - 5.30) * 6.0))
            gv_k = float(gvpin[k])
            rel = (evals / evals[-1].clamp(min=1e-6)) ** (1.0 + 2.5 * degen_k * gv_k)
            Lam_rot = evecs @ torch.diag((evals * rel * (1.0 - 0.85 * degen_k * (gv_k ** 1.5))).clamp(min=1e-6)) @ evecs.T
        else:
            Lam_rot = Lam_raw
        Sigma_obs = torch.linalg.inv(Lam_rot)
        if k == 0:
            U_p, P_p = U_obs[0], Sigma_obs
        else:
            U_p = U_fwd[k - 1]
            dT_step = (T_obs_seq[k] @ torch.linalg.inv(T_obs_seq[k - 1])).unsqueeze(0)
            Phi_k = split_bundle_parallel_transport(dT_step)[0, 3:, 3:].to(dtype)
            v_k = float(speeds[k])
            warp = 0.35 * np.exp(-0.045 * v_k) + 0.65 / ((1.0 + 0.055 * v_k) ** 2)
            P_p = Phi_k @ P_filt[k - 1] @ Phi_k.T + Q_rot_base * warp
        dU_innov = su2_mul(U_obs[k : k + 1], su2_conj_t(U_p.unsqueeze(0)))
        innov_su2 = log_su2_map(dU_innov)[0].to(dtype)
        P_post = torch.linalg.inv(torch.linalg.inv(P_p + 1e-7 * eye3) + Lam_rot)
        corr_su2 = ((P_post @ Lam_rot) @ innov_su2).to(torch.float32).unsqueeze(0)
        U_fwd[k] = su2_mul(exp_su2_map(corr_su2), U_p.unsqueeze(0))[0]
        P_filt[k] = P_post

    T_out = T_obs_seq.clone()
    T_out[:, :3, :3] = batch_exp_se3(torch.cat([torch.zeros(T_len, 3), su2_unitary_to_so3(U_fwd)], dim=-1))[:, :3, :3]
    return T_out

def run_all_negative_controls(seq: str):
    d = evaluate_full_sequence_data(seq)
    nn_c = torch.load(f"checkpoints/nn_cache_seq{seq}.pt", map_location="cpu", weights_only=False)
    gn_c = torch.load(f"checkpoints/gn_cache_seq{seq}.pt", map_location="cpu", weights_only=False)
    xi_base, xi_gt, T_init, T_gt = nn_c["xi_base"], nn_c["xi_gt"], nn_c["T_init"], nn_c["T_gt"]
    _, T_gn, lam_gn, eigvals = gn_c["xi_gn"], gn_c["T_gn"], gn_c["lam_gn"], gn_c["eigvals"]
    T_nn = torch.bmm(batch_exp_se3(-xi_base), T_init)
    speeds = torch.tensor(d["speeds"], dtype=torch.float32)
    gvpin = torch.tensor(d["gvpin"], dtype=torch.float32)

    # Reconstruct exact Paper 1 SOTA trajectory (Canonical SE(3))
    T_ewl, lam_ewl = ewl_quantum_entangled_game_v2(T_nn, T_gn, lam_gn, eigvals, gvpin, torch.zeros_like(xi_gt))
    T_tr = velocity_sde_translation_branch(T_ewl, lam_ewl, speeds)
    T_rot = hsu_so3_zigzag_rotation_branch(T_ewl, lam_ewl, speeds, gvpin)
    T_v1 = T_tr.clone()
    T_v1[:, :3, :3] = T_rot[:, :3, :3]

    # Phase 1 Negative Controls (applied post-hoc on top of Paper 1 SOTA)
    T_ref = T_v1[0:1].expand(T_v1.shape[0], -1, -1)
    z_v1 = batch_log_se3(torch.bmm(T_v1, torch.linalg.inv(T_ref)))
    fft_z = torch.fft.rfft(z_v1, dim=0)
    freqs = torch.linspace(0.0, 1.0, fft_z.shape[0]).unsqueeze(-1)
    T_6a = torch.bmm(batch_exp_se3(torch.fft.irfft(fft_z / (1.0 + (freqs / 0.22) ** 4), n=T_v1.shape[0], dim=0)), T_ref)

    idx = torch.arange(T_v1.shape[0], dtype=torch.float32)
    Kh = torch.exp(-((idx[:, None] - idx[None, :]) ** 2) / (2.0 * (1.4 ** 2)))
    T_6b = torch.bmm(batch_exp_se3((Kh / Kh.sum(1, keepdim=True)) @ z_v1), T_ref)

    z_kl = z_v1.clone()
    for k in range(T_v1.shape[0]):
        s, e = max(0, k - 4), min(T_v1.shape[0], k + 5)
        z_kl[k] = torch.linalg.solve(lam_ewl[s:e].sum(0) + 1e-4 * torch.eye(6), torch.einsum("bij,bj->i", lam_ewl[s:e], z_v1[s:e]))
    T_6c = torch.bmm(batch_exp_se3(z_kl), T_ref)

    z_ch = z_v1.clone()
    for k in range(T_v1.shape[0]):
        s, e = max(0, k - 7), min(T_v1.shape[0], k + 8)
        z_ch[k] = 0.5 * (z_v1[s:e].min(0).values + z_v1[s:e].max(0).values)
    T_6d = torch.bmm(batch_exp_se3(z_ch), T_ref)

    # Phase 2 Negative Controls (all 5 rejected quantum variants)
    T_p2_1 = T_tr.clone(); T_p2_1[:, :3, :3] = belavkin_bloch_1qubit(T_ewl, lam_ewl, gvpin)[:, :3, :3]
    T_p2_2 = adaptive_schrodinger_bridge_se3(T_p2_1, lam_ewl, eigvals, gvpin)
    T_p2_3 = T_tr.clone(); T_p2_3[:, :3, :3] = kraus_su2_unitary_filter(T_ewl, lam_ewl, gvpin, speeds)[:, :3, :3]
    T_p2_4 = T_tr.clone(); T_p2_4[:, :3, :3] = raw_or_deflated_s3_kraus(T_ewl, lam_ewl, gvpin, speeds, deflate=False)[:, :3, :3]
    T_p2_5 = T_tr.clone(); T_p2_5[:, :3, :3] = raw_or_deflated_s3_kraus(T_ewl, lam_ewl, gvpin, speeds, deflate=True)[:, :3, :3]

    models = [
        ("P1-6a: Non-Abelian FFT Wiener", T_6a),
        ("P1-6b: Hardy H^2 & Connes Heat", T_6b),
        ("P1-6c: Hypergraph KL I-Proj.", T_6c),
        ("P1-6d: Fisher-Rao Cheb. Poly.", T_6d),
        ("P2-Neg1: 1-Qubit Bloch S^2", T_p2_1),
        ("P2-Neg2: Bloch + Schrod. Hybrid", T_p2_2),
        ("P2-Neg3: Scalar Kraus SU(2)", T_p2_3),
        ("P2-Neg4: Raw S^3 Kraus (no VN)", T_p2_4),
        ("P2-Neg5: Hard Spectral Defl.", T_p2_5),
    ]

    print(f"\n=== COMPLETE NEGATIVE CONTROLS AUDIT (SEQ {seq}) ===")
    for name, T_m in models:
        xi_m = batch_log_se3(torch.bmm(T_init, torch.linalg.inv(T_m)))
        m = summarize_metrics(name, xi_m, xi_gt, T_init, T_gt)
        print(f"{name:<32} | Trans: {m['trans_mean_cm']:6.2f}cm | Rot: {m['rot_mean_deg']:6.3f}° | Geo: {m['rot_geo_deg']:6.3f}°")

if __name__ == "__main__":
    run_all_negative_controls("05")
    run_all_negative_controls("01")
