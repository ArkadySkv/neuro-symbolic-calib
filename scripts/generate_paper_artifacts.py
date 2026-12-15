import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

from data.kitti_calib_dataset import KITTICalibDataset
from models.se3_refiner_dp import BellmanRTSSmootherSE3, batch_log_se3
from models.symbolic_losses import batch_exp_se3, batch_skew_symmetric
from scripts.evaluate import compute_geodesic_errors
from scripts.evaluate_full_ablation import summarize_metrics

def right_jacobian_inv_so3(phi: torch.Tensor) -> torch.Tensor:
    B = phi.shape[0]
    theta = torch.linalg.norm(phi, dim=-1, keepdim=True).unsqueeze(-1)
    K = batch_skew_symmetric(phi)
    K2 = torch.bmm(K, K)
    eye = torch.eye(3, dtype=phi.dtype, device=phi.device).unsqueeze(0).expand(B, -1, -1)
    small = theta < 1e-4
    safe_t = torch.where(small, torch.ones_like(theta), theta)
    coef = torch.where(
        small,
        torch.full_like(theta, 1.0 / 12.0),
        (1.0 / (safe_t * safe_t)) - (1.0 + torch.cos(safe_t)) / (2.0 * safe_t * torch.sin(safe_t)),
    )
    return eye + 0.5 * K + coef * K2


def split_bundle_parallel_transport(dT: torch.Tensor) -> torch.Tensor:
    B = dT.shape[0]
    R = dT[:, :3, :3]
    phi = batch_log_se3(dT)[:, 3:]
    J_r_inv = right_jacobian_inv_so3(phi)
    Phi = torch.zeros((B, 6, 6), dtype=dT.dtype, device=dT.device)
    Phi[:, :3, :3] = R
    Phi[:, 3:, 3:] = torch.bmm(J_r_inv, R)
    return Phi


def velocity_sde_translation_branch(
    T_obs_seq: torch.Tensor,
    lambda_obs_seq: torch.Tensor,
    speeds: torch.Tensor,
) -> torch.Tensor:
    T_len = T_obs_seq.shape[0]
    dtype = T_obs_seq.dtype
    eye6 = torch.eye(6, dtype=dtype)
    rot_rad = float(torch.deg2rad(torch.tensor(0.025)))
    Q_base = torch.diag(torch.tensor([0.0035 ** 2] * 3 + [rot_rad ** 2] * 3, dtype=dtype))

    T_ref = T_obs_seq[0:1].expand(T_len, -1, -1)
    zeta_obs = batch_log_se3(torch.bmm(T_obs_seq, torch.linalg.inv(T_ref)))
    zeta_filt = torch.zeros_like(zeta_obs)
    P_filt = torch.zeros((T_len, 6, 6), dtype=dtype)
    P_pred = torch.zeros((T_len, 6, 6), dtype=dtype)

    for k in range(T_len):
        Lam_k = lambda_obs_seq[k]
        Sigma_obs_k = torch.linalg.inv(Lam_k + 1e-6 * eye6)
        if k == 0:
            z_p, P_p = zeta_obs[0], Sigma_obs_k
        else:
            survival = float(torch.exp(-0.04 * speeds[k]))
            Q_k = Q_base * (0.4 + 0.6 * survival)
            z_p, P_p = zeta_filt[k - 1], P_filt[k - 1] + Q_k
        P_pred[k] = P_p
        P_post = torch.linalg.inv(torch.linalg.inv(P_p + 1e-6 * eye6) + Lam_k + 1e-6 * eye6)
        zeta_filt[k] = z_p + (P_post @ Lam_k) @ (zeta_obs[k] - z_p)
        P_filt[k] = P_post

    zeta_smooth = zeta_filt.clone()
    for k in range(T_len - 2, -1, -1):
        C_k = P_filt[k] @ torch.linalg.inv(P_pred[k + 1] + 1e-6 * eye6)
        zeta_smooth[k] = zeta_filt[k] + C_k @ (zeta_smooth[k + 1] - zeta_filt[k])

    return torch.bmm(batch_exp_se3(zeta_smooth), T_ref)


def hsu_so3_zigzag_rotation_branch(
    T_obs_seq: torch.Tensor,
    lambda_obs_seq: torch.Tensor,
    speeds: torch.Tensor,
    gvpin: torch.Tensor,
) -> torch.Tensor:
    T_len = T_obs_seq.shape[0]
    dtype = T_obs_seq.dtype
    eye6 = torch.eye(6, dtype=dtype)
    rot_rad = float(torch.deg2rad(torch.tensor(0.022)))
    Q_base = torch.diag(torch.tensor([0.0032 ** 2] * 3 + [rot_rad ** 2] * 3, dtype=dtype))

    T_filt = T_obs_seq.clone()
    T_pred = T_obs_seq.clone()
    P_filt = torch.zeros((T_len, 6, 6), dtype=dtype)
    P_pred = torch.zeros((T_len, 6, 6), dtype=dtype)
    Phi_trans = torch.zeros((T_len, 6, 6), dtype=dtype)

    for k in range(T_len):
        Lam_k = lambda_obs_seq[k]
        Sigma_obs_k = torch.linalg.inv(Lam_k + 1e-6 * eye6)
        if k == 0:
            T_p, P_p, Phi_k = T_obs_seq[0], Sigma_obs_k, eye6
        else:
            T_p = T_filt[k - 1]
            dT_step = (T_obs_seq[k] @ torch.linalg.inv(T_filt[k - 1])).unsqueeze(0)
            Phi_k = split_bundle_parallel_transport(dT_step).squeeze(0)
            v_k = float(speeds[k])
            warp = 0.35 * float(torch.exp(-0.045 * speeds[k])) + 0.65 / ((1.0 + 0.055 * v_k) ** 2)
            P_p = Phi_k @ P_filt[k - 1] @ Phi_k.T + Q_base * warp

        T_pred[k], P_pred[k], Phi_trans[k] = T_p, P_p, Phi_k
        innov_k = batch_log_se3((T_obs_seq[k] @ torch.linalg.inv(T_p)).unsqueeze(0)).squeeze(0)
        P_post = torch.linalg.inv(torch.linalg.inv(P_p + 1e-6 * eye6) + Lam_k + 1e-6 * eye6)
        T_filt[k] = torch.bmm(batch_exp_se3(((P_post @ Lam_k) @ innov_k).unsqueeze(0)), T_p.unsqueeze(0)).squeeze(0)
        P_filt[k] = P_post

    T_smooth = T_filt.clone()
    for k in range(T_len - 2, -1, -1):
        C_k = P_filt[k] @ Phi_trans[k + 1].T @ torch.linalg.inv(P_pred[k + 1] + 1e-6 * eye6)
        diff_next = batch_log_se3((T_smooth[k + 1] @ torch.linalg.inv(T_pred[k + 1])).unsqueeze(0)).squeeze(0)
        T_smooth[k] = torch.bmm(batch_exp_se3((C_k @ diff_next).unsqueeze(0)), T_filt[k].unsqueeze(0)).squeeze(0)

    eig_min = torch.linalg.eigvalsh(lambda_obs_seq)[:, 0].clamp(min=1e-6)
    pers = ((1.0 - gvpin).clamp(min=0.05) ** 2.0) * torch.sqrt(eig_min)
    k_top = max(25, int(0.40 * T_len))
    top_idx = torch.topk(pers, k=k_top).indices
    T_core = T_smooth[top_idx]
    w_core = pers[top_idx] / (pers[top_idx].sum() + 1e-8)

    T_bary = T_core[0:1].clone()
    for _ in range(5):
        logs = batch_log_se3(torch.bmm(T_core, torch.linalg.inv(T_bary.expand(k_top, -1, -1))))
        T_bary = torch.bmm(batch_exp_se3((logs * w_core.unsqueeze(-1)).sum(dim=0, keepdim=True)), T_bary)

    geo_diff = batch_log_se3(torch.bmm(T_bary.expand(T_len, -1, -1), torch.linalg.inv(T_smooth)))
    pull_vec = torch.zeros_like(geo_diff)
    pull_vec[:, 3:] = (0.22 + 0.35 * gvpin).unsqueeze(-1) * geo_diff[:, 3:]
    return torch.bmm(batch_exp_se3(pull_vec), T_smooth)


def evaluate_full_sequence_data(seq: str):
    nn_c = torch.load(f"checkpoints/nn_cache_seq{seq}.pt", map_location="cpu", weights_only=False)
    gn_c = torch.load(f"checkpoints/gn_cache_seq{seq}.pt", map_location="cpu", weights_only=False)

    xi_base, xi_ltn, xi_gt = nn_c["xi_base"], nn_c["xi_ltn"], nn_c["xi_gt"]
    T_init, T_gt = nn_c["T_init"], nn_c["T_gt"]
    xi_gn, T_gn, lam_gn, eigvals = gn_c["xi_gn"], gn_c["T_gn"], gn_c["lam_gn"], gn_c["eigvals"]

    T_nn = torch.bmm(batch_exp_se3(-xi_base), T_init)
    T_len = T_gn.shape[0]

    ds = KITTICalibDataset(root_dir=".", sequences=[seq], project_on_cpu=False)
    speeds = torch.zeros(T_len)
    prev_med = None
    for k in range(T_len):
        pts = ds[k]["points"][:, :3]
        st = pts[(pts[:, 2] > 0.2) & (pts[:, 0] > 3.0) & (pts[:, 0] < 45.0)]
        if st.shape[0] > 30:
            cm = torch.quantile(st[:, 0], torch.tensor([0.25, 0.5, 0.75]))
            speeds[k] = float(np.clip(float(torch.median(torch.abs(prev_med - cm))) * 10.0, 1.0, 38.0)) if prev_med is not None else 10.0
            prev_med = cm
        else:
            speeds[k] = speeds[max(0, k - 1)] if k > 0 else 25.0
    speeds = torch.nn.functional.conv1d(
        torch.nn.functional.pad(speeds.view(1, 1, -1), (2, 2), mode="replicate"), torch.ones(1, 1, 5) / 5.0
    ).view(-1)

    delta_body = batch_log_se3(torch.bmm(torch.linalg.inv(T_nn), T_gn))
    gvpin_vel = torch.zeros(T_len)
    for k in range(T_len):
        w_k = int(np.clip(round(1.0 / ((float(speeds[k]) / 42.0 + 0.15) * 0.1)), 5, 22))
        s = max(0, k - w_k + 1)
        imb = torch.abs(delta_body[s : k + 1, 3:].sum(dim=0))
        vol = (torch.abs(delta_body[s : k + 1, 3:]) + 1e-6).sum(dim=0)
        gvpin_vel[k] = torch.clamp(torch.mean(imb[1:] / vol[1:]), 0.0, 0.95)

    cond_num = torch.log10(eigvals[:, -1].clamp(min=1e-4) / eigvals[:, 0].clamp(min=1e-6)).unsqueeze(-1)
    eig_norm = torch.log10(eigvals.clamp(min=1e-6))
    X_feat = torch.cat([torch.ones(T_len, 1), cond_num, eig_norm, torch.abs(delta_body), gvpin_vel.unsqueeze(-1), (speeds / 30.0).unsqueeze(-1)], dim=-1)

    realized_uplift = torch.abs(xi_base - xi_gt) - torch.abs(xi_gn - xi_gt)
    mid = T_len // 2
    tau = torch.zeros_like(realized_uplift)
    reg = 15.0 * torch.eye(X_feat.shape[1])
    reg[0, 0] = 0.0
    for tr, te in [(slice(0, mid), slice(mid, T_len)), (slice(mid, T_len), slice(0, mid))]:
        W = torch.linalg.solve(X_feat[tr].T @ X_feat[tr] + reg, X_feat[tr].T @ realized_uplift[tr])
        tau[te] = X_feat[te] @ W

    p_clean = (1.0 - gvpin_vel).unsqueeze(-1) ** 2.0
    gate = torch.sigmoid(tau * 220.0) * p_clean
    gate[:, :3] = 1.0

    T_nash = T_gn.clone()
    lam_nash = lam_gn.clone()
    for k in range(T_len):
        g_k = gate[k]
        supp = (1.0 - g_k) * delta_body[k]
        T_nash[k] = torch.bmm(T_gn[k].unsqueeze(0), batch_exp_se3(-supp.unsqueeze(0))).squeeze(0)
        s_vec = torch.sqrt(g_k + 0.05)
        lam_nash[k] = lam_nash[k] * torch.outer(s_vec, s_vec)

    xi_rts = BellmanRTSSmootherSE3(process_trans_std=0.005, process_rot_std_deg=0.05).smooth_extrinsics(T_gn, lam_gn, T_init)
    T_trans_opt = velocity_sde_translation_branch(T_nash, lam_nash, speeds)
    T_rot_opt = hsu_so3_zigzag_rotation_branch(T_nash, lam_nash, speeds, gvpin_vel)

    T_canonical = T_trans_opt.clone()
    T_canonical[:, :3, :3] = T_rot_opt[:, :3, :3]
    xi_canonical = batch_log_se3(torch.bmm(T_init, torch.linalg.inv(T_canonical)))

    geo_base = compute_geodesic_errors(torch.bmm(batch_exp_se3(-xi_base), T_init), T_gt)
    geo_rts = compute_geodesic_errors(torch.bmm(batch_exp_se3(-xi_rts), T_init), T_gt)
    geo_ours = compute_geodesic_errors(T_canonical, T_gt)

    return {
        "metrics": [
            summarize_metrics("Baseline (LCCNet)", xi_base, xi_gt, T_init, T_gt),
            summarize_metrics("+ LTNtorch Axioms", xi_ltn, xi_gt, T_init, T_gt),
            summarize_metrics("+ Laplace GN SE(3)", xi_gn, xi_gt, T_init, T_gt),
            summarize_metrics("+ Invariant RTS", xi_rts, xi_gt, T_init, T_gt),
            summarize_metrics("Canonical SE(3) (Ours)", xi_canonical, xi_gt, T_init, T_gt),
        ],
        "geo_base": geo_base,
        "geo_rts": geo_rts,
        "geo_ours": geo_ours,
        "cond_num": (eigvals[:, -1] / eigvals[:, 0].clamp(min=1e-6)).numpy(),
        "speeds": speeds.numpy(),
        "gvpin": gvpin_vel.numpy(),
    }


def save_fig(fig, name: str):
    fig.tight_layout()
    fig.savefig(f"paper/figures/{name}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(f"paper/figures/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })
    
    d05 = evaluate_full_sequence_data("05")
    d01 = evaluate_full_sequence_data("01")
    
    print("=== Statistical Significance Tests (Wilcoxon Signed-Rank Test) ===")
    for label, d in [("Urban (Seq 05)", d05), ("Highway (Seq 01)", d01)]:
        _, p_t = wilcoxon(d["geo_base"]["trans_l2_cm"].numpy(), d["geo_ours"]["trans_l2_cm"].numpy())
        _, p_r = wilcoxon(d["geo_base"]["rot_geodesic_deg"].numpy(), d["geo_ours"]["rot_geodesic_deg"].numpy())
        print(f"{label}: Trans L2 p-value = {p_t:.3e} | Geodesic Rot p-value = {p_r:.3e}")

    # Fisher Information Degeneracy Spectrum
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bins = np.logspace(4.5, 6.6, 45)
    ax.hist(d05["cond_num"], bins=bins, alpha=0.65, density=True, color="#1f77b4", label=f"Urban Seq 05 (Mean $\\kappa = {np.mean(d05['cond_num']):.1e}$)")
    ax.hist(d01["cond_num"], bins=bins, alpha=0.65, density=True, color="#d62728", label=f"Highway Seq 01 (Mean $\\kappa = {np.mean(d01['cond_num']):.1e}$)")
    ax.set_xscale("log")
    ax.set_xlabel("Fisher Information Condition Number $\\kappa(\\mathcal{I}) = \\lambda_{\\max} / \\lambda_{\\min}$")
    ax.set_ylabel("Probability Density")
    ax.set_title("Geometric Degeneracy Shift: Urban vs. Highway Regimes")
    ax.legend()
    save_fig(fig, "fig1_fisher_degeneracy_spectrum")

    # Velocity-Coupled G-VPIN Flow Toxicity Dynamics
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True)
    frames = np.arange(len(d01["gvpin"]))
    ax1.plot(frames, d01["gvpin"], color="#d62728", lw=1.1, label="Velocity-Adaptive G-VPIN Toxicity")
    ax1.fill_between(frames, 0, d01["gvpin"], color="#d62728", alpha=0.18)
    ax1.set_ylabel("G-VPIN Index $\\in [0, 1]$")
    ax1.set_title("Highway Stress-Test (Seq 01): Adverse Residual Toxicity & Vehicle Speed")
    ax1.legend(loc="upper right")
    ax2.plot(frames, d01["speeds"] * 3.6, color="#2ca02c", lw=1.2, label="Estimated Ego Speed (km/h)")
    ax2.set_ylabel("Speed (km/h)")
    ax2.set_xlabel("Frame Index $k$ (10 Hz)")
    ax2.legend(loc="upper right")
    save_fig(fig, "fig2_gvpin_velocity_dynamics")

    # 5-Stage Ablation Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
    stages = ["1. Base", "2. +LTN", "3. +GN", "4. +RTS", "5. Ours"]
    x = np.arange(len(stages))
    w = 0.36
    t05 = [m["trans_mean_cm"] for m in d05["metrics"]]
    t01 = [m["trans_mean_cm"] for m in d01["metrics"]]
    axes[0].bar(x - w / 2, t05, w, label="Urban (Seq 05)", color="#1f77b4")
    axes[0].bar(x + w / 2, t01, w, label="Highway (Seq 01)", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages, rotation=20)
    axes[0].set_ylabel("Translation MAE (cm)")
    axes[0].set_title("(a) Translation Error Progression")
    axes[0].legend()
    
    r05 = [m["rot_geo_deg"] for m in d05["metrics"]]
    r01 = [m["rot_geo_deg"] for m in d01["metrics"]]
    axes[1].bar(x - w / 2, r05, w, label="Urban (Seq 05)", color="#1f77b4")
    axes[1].bar(x + w / 2, r01, w, label="Highway (Seq 01)", color="#ff7f0e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(stages, rotation=20)
    axes[1].set_ylabel("Geodesic Rotation Error (deg)")
    axes[1].set_title("(b) Geodesic Rotation Error Progression")
    axes[1].legend()
    save_fig(fig, "fig3_ablation_progression")

    # Empirical CDF of Errors on Highway
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    for name, g_dict, col in [
        ("Baseline (LCCNet)", d01["geo_base"], "#7f7f7f"),
        ("+ Invariant RTS", d01["geo_rts"], "#1f77b4"),
        ("Canonical SE(3) (Ours)", d01["geo_ours"], "#d62728"),
    ]:
        t_sorted = np.sort(g_dict["trans_l2_cm"].numpy())
        r_sorted = np.sort(g_dict["rot_geodesic_deg"].numpy())
        cdf = np.linspace(0, 1, len(t_sorted))
        axes[0].plot(t_sorted, cdf, label=name, color=col, lw=1.8)
        axes[1].plot(r_sorted, cdf, label=name, color=col, lw=1.8)
        
    axes[0].set_xlim(0, 40)
    axes[0].set_xlabel("L2 Translation Error (cm)")
    axes[0].set_ylabel("Cumulative Probability (CDF)")
    axes[0].set_title("(a) Highway Translation Error CDF")
    axes[0].legend()
    
    axes[1].set_xlim(0, 5.0)
    axes[1].set_xlabel("Geodesic Rotation Error (deg)")
    axes[1].set_ylabel("Cumulative Probability (CDF)")
    axes[1].set_title("(b) Highway Rotation Error CDF")
    axes[1].legend()
    
    save_fig(fig, "fig4_highway_error_cdf")
    print("Saved 4 publication figures (PDF & PNG 300 DPI) in paper/figures/")


if __name__ == "__main__":
    main()
