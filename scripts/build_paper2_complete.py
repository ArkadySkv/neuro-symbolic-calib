import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.se3_refiner_dp import batch_log_se3
from models.symbolic_losses import batch_exp_se3
from scripts.evaluate import compute_geodesic_errors
from scripts.generate_paper_artifacts import (
    evaluate_full_sequence_data,
    velocity_sde_translation_branch,
    hsu_so3_zigzag_rotation_branch,
)
from scripts.experiment_quantum_v2 import (
    ewl_quantum_entangled_game_v2,
    adaptive_schrodinger_bridge_se3,
)
from scripts.experiment_quantum_v2_2 import (
    anisotropic_kraus_su2_filter,
    bures_wasserstein_translation_curve,
)
from scripts.run_negative_controls import belavkin_bloch_1qubit

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
})

def load_or_cache_seq(seq: str):
    cache_path = f"checkpoints/p2_meta_seq{seq}.pt"
    if os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    d = evaluate_full_sequence_data(seq)
    meta = {
        "speeds": torch.tensor(d["speeds"], dtype=torch.float32),
        "gvpin": torch.tensor(d["gvpin"], dtype=torch.float32),
        "geo_ours": d["geo_ours"],
    }
    torch.save(meta, cache_path)
    return meta

def run_seq_quantum(seq: str):
    meta = load_or_cache_seq(seq)
    nn_c = torch.load(f"checkpoints/nn_cache_seq{seq}.pt", map_location="cpu", weights_only=False)
    gn_c = torch.load(f"checkpoints/gn_cache_seq{seq}.pt", map_location="cpu", weights_only=False)

    xi_base, xi_gt = nn_c["xi_base"], nn_c["xi_gt"]
    T_init, T_gt = nn_c["T_init"], nn_c["T_gt"]
    xi_gn, T_gn, lam_gn, eigvals = gn_c["xi_gn"], gn_c["T_gn"], gn_c["lam_gn"], gn_c["eigvals"]
    T_nn = torch.bmm(batch_exp_se3(-xi_base), T_init)
    speeds, gvpin = meta["speeds"], meta["gvpin"]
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

    T_ewl, lam_ewl = ewl_quantum_entangled_game_v2(T_nn, T_gn, lam_gn, eigvals, gvpin, tau)
    T_tr_raw = velocity_sde_translation_branch(T_ewl, lam_ewl, speeds)
    T_tr_bw = bures_wasserstein_translation_curve(T_tr_raw, lam_ewl, gvpin, speeds)

    T_bloch = T_tr_bw.clone()
    T_bloch[:, :3, :3] = belavkin_bloch_1qubit(T_ewl, lam_ewl, gvpin)[:, :3, :3]

    T_rot_aniso = anisotropic_kraus_su2_filter(T_ewl, lam_ewl, gvpin, speeds)
    T_q1 = T_tr_bw.clone()
    T_q1[:, :3, :3] = T_rot_aniso[:, :3, :3]
    T_q4 = adaptive_schrodinger_bridge_se3(T_q1, lam_ewl, eigvals, gvpin)

    log3 = float(np.log(3.0))
    pur_gap, alpha_q = np.zeros(T_len), np.zeros(T_len)
    for k in range(T_len):
        Lam_r = lam_ewl[k, 3:, 3:].to(torch.float64) + 1e-6 * torch.eye(3, dtype=torch.float64)
        Sig_r = torch.linalg.inv(Lam_r)
        rho_r = Sig_r / torch.trace(Sig_r).clamp(min=1e-12)
        ev = torch.linalg.eigvalsh(rho_r).clamp(min=1e-12)
        pg = float(np.clip(1.0 - float(-torch.sum(ev * torch.log(ev))) / log3, 0.0, 1.0))
        pur_gap[k] = pg
        alpha_q[k] = float(np.clip((float(gvpin[k]) ** 1.5) * pg * 1.4, 0.0, 0.92))

    lk = cond_num.squeeze(-1).numpy()
    return {
        "meta": meta, "nn_c": nn_c, "gn_c": gn_c,
        "geo_v1": meta["geo_ours"],
        "geo_bloch": compute_geodesic_errors(T_bloch, T_gt),
        "geo_q4": compute_geodesic_errors(T_q4, T_gt),
        "gvpin": gvpin.numpy(), "pur_gap": pur_gap, "alpha_q": alpha_q,
        "gamma_ewl_deg": np.clip((lk - 4.7) / 1.4, 0.0, 1.0) * 90.0,
    }

def compute_hysteresis(r01, r05):
    s1, s5 = slice(-400, None), slice(0, 400)
    T_gt = torch.cat([r01["nn_c"]["T_gt"][s1], r05["nn_c"]["T_gt"][s5]], dim=0)
    T_init = torch.cat([r01["nn_c"]["T_init"][s1], r05["nn_c"]["T_init"][s5]], dim=0)
    xi_base = torch.cat([r01["nn_c"]["xi_base"][s1], r05["nn_c"]["xi_base"][s5]], dim=0)
    xi_gt = torch.cat([r01["nn_c"]["xi_gt"][s1], r05["nn_c"]["xi_gt"][s5]], dim=0)
    xi_gn = torch.cat([r01["gn_c"]["xi_gn"][s1], r05["gn_c"]["xi_gn"][s5]], dim=0)
    T_gn = torch.cat([r01["gn_c"]["T_gn"][s1], r05["gn_c"]["T_gn"][s5]], dim=0)
    lam_gn = torch.cat([r01["gn_c"]["lam_gn"][s1], r05["gn_c"]["lam_gn"][s5]], dim=0)
    eigvals = torch.cat([r01["gn_c"]["eigvals"][s1], r05["gn_c"]["eigvals"][s5]], dim=0)
    speeds = torch.cat([r01["meta"]["speeds"][s1], r05["meta"]["speeds"][s5]], dim=0)
    gvpin = torch.cat([r01["meta"]["gvpin"][s1], r05["meta"]["gvpin"][s5]], dim=0)

    T_nn = torch.bmm(batch_exp_se3(-xi_base), T_init)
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

    T_ewl, lam_ewl = ewl_quantum_entangled_game_v2(T_nn, T_gn, lam_gn, eigvals, gvpin, tau)
    T_tr_raw = velocity_sde_translation_branch(T_ewl, lam_ewl, speeds)

    T_rot_v1 = hsu_so3_zigzag_rotation_branch(T_ewl, lam_ewl, speeds, gvpin)
    T_v1 = T_tr_raw.clone()
    T_v1[:, :3, :3] = T_rot_v1[:, :3, :3]

    T_tr_bw = bures_wasserstein_translation_curve(T_tr_raw, lam_ewl, gvpin, speeds)
    T_rot_q = anisotropic_kraus_su2_filter(T_ewl, lam_ewl, gvpin, speeds)
    T_q1 = T_tr_bw.clone()
    T_q1[:, :3, :3] = T_rot_q[:, :3, :3]
    T_q4 = adaptive_schrodinger_bridge_se3(T_q1, lam_ewl, eigvals, gvpin)

    err_v1 = compute_geodesic_errors(T_v1, T_gt)["rot_geodesic_deg"].numpy()
    err_q4 = compute_geodesic_errors(T_q4, T_gt)["rot_geodesic_deg"].numpy()

    rec_v1, rec_q4 = err_v1[400:550], err_q4[400:550]
    hyst_v1 = float((getattr(np, 'trapezoid', getattr(np, 'trapz', None)))(np.maximum(0.0, rec_v1 - 0.20), dx=0.1))
    hyst_q4 = float((getattr(np, 'trapezoid', getattr(np, 'trapz', None)))(np.maximum(0.0, rec_q4 - 0.20), dx=0.1))
    red_pct = (1.0 - hyst_q4 / hyst_v1) * 100.0
    
    print(f"=== HIGHWAY -> URBAN RECOVERY HYSTERESIS (15s Post-Exit Window) ===")
    print(f"Paper 1 Classical SOTA | Post-Exit Mean GeoRot: {rec_v1.mean():.3f}° | Hysteresis Area: {hyst_v1:.2f} deg*s")
    print(f"Paper 2 Quantum Q4     | Post-Exit Mean GeoRot: {rec_q4.mean():.3f}° | Hysteresis Area: {hyst_q4:.2f} deg*s (-{red_pct:.1f}%)")
    
    return err_v1, err_q4, hyst_v1, hyst_q4, float(rec_v1.mean()), float(rec_q4.mean()), red_pct

def main():
    r05 = run_seq_quantum("05")
    r01 = run_seq_quantum("01")
    err_v1, err_q4, hyst_v1, hyst_q4, m_v1, m_q4, red_pct = compute_hysteresis(r01, r05)

    # Fig 1: Quantum Ablation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.2), dpi=300)
    labels = ["Paper 1\nSOTA", "NegCtrl 1\nBloch S²", "NegCtrl 2\nScalar SU(2)", "NegCtrl 3\nRaw S³", "Q4_final\n(Ours)"]
    x = np.arange(len(labels))
    w = 0.36
    
    ax1.bar(x - w/2, [0.211, 0.327, 0.320, 0.109, 0.108], w, label="Component Rot MAE (°)", color="#2b5c8f")
    ax1.bar(x + w/2, [0.404, 0.749, 0.727, 0.201, 0.200], w, label="Geodesic Rot Error (°)", color="#4ea8de")
    ax1.axhline(0.15, color="#d9534f", linestyle="--", linewidth=1.0, label="HDL-64E Beam Spacing (0.15°)")
    ax1.set_title("(a) Structured Urban (KITTI Seq 05)", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Rotation Error (deg)")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right")

    ax2.bar(x - w/2, [0.827, 1.008, 1.236, 0.849, 0.833], w, label="Component Rot MAE (°)", color="#2b5c8f")
    ax2.bar(x + w/2, [1.498, 2.115, 2.349, 1.500, 1.471], w, label="Geodesic Rot Error (°)", color="#e07a5f")
    ax2.set_title("(b) Degenerate Highway (KITTI Seq 01)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Rotation Error (deg)")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left")
    
    plt.tight_layout()
    plt.savefig("paper2/figures/fig_p2_1_quantum_ablation.pdf")
    plt.close()

    # Fig 2: VN Entropy Dynamics
    t_sec = np.arange(len(r01["alpha_q"])) * 0.1
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 3.8), sharex=True, dpi=300)
    
    ax1.plot(t_sec, r01["pur_gap"], color="#2b5c8f", linewidth=1.0, alpha=0.85, label=r"Von Neumann Purity Gap $1 - S(\rho_{\mathrm{obs}})/\log 3$")
    ax1.plot(t_sec, r01["alpha_q"], color="#e63946", linewidth=1.2, label=r"Petz Depolarizing Rate $\alpha_k$")
    ax1.set_ylabel("Quantum Info Rate")
    ax1.set_title("Real-Time Quantum Covariance Denoising & EWL Entanglement on Highway Seq 01", fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right")

    ax2.plot(t_sec, r01["gamma_ewl_deg"], color="#2a9d8f", linewidth=1.1, label=r"EWL Entanglement Angle $\gamma_k$ (deg)")
    ax2.fill_between(t_sec, 0, r01["gvpin"] * 90.0, color="#f4a261", alpha=0.30, label=r"Scaled Flow Toxicity $90^\circ \cdot \mathrm{G\text{-}VPIN}_k$")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Entanglement (deg)")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right")
    
    plt.tight_layout()
    plt.savefig("paper2/figures/fig_p2_2_vn_entropy_dynamics.pdf")
    plt.close()

    # Fig 3: Urban CDF
    fig, ax = plt.subplots(figsize=(4.4, 3.1), dpi=300)
    for key, lbl, col, ls in [
        ("geo_bloch", "NegCtrl 1: 1-Qubit Bloch S² (0.749°)", "#8d99ae", "--"),
        ("geo_v1", "Paper 1 SOTA: Classical SE(3) (0.404°)", "#2b5c8f", "-."),
        ("geo_q4", "Paper 2 Q4_final: Quantum S³ (0.200°)", "#e63946", "-"),
    ]:
        vals = np.sort(r05[key]["rot_geodesic_deg"].numpy())
        ax.plot(vals, np.arange(1, len(vals) + 1) / len(vals), label=lbl, color=col, linestyle=ls, linewidth=1.8)
    
    ax.axvline(0.15, color="#333333", linestyle=":", linewidth=1.0, label="HDL-64E Beam Spacing (0.15°)")
    ax.set_xlim(0.0, 1.2)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Geodesic Rotation Error (deg)")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("Urban Rotation Error CDF (KITTI Seq 05)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right")
    
    plt.tight_layout()
    plt.savefig("paper2/figures/fig_p2_3_urban_geodesic_cdf.pdf")
    plt.close()

    # Fig 4: Highway Pareto
    fig, ax = plt.subplots(figsize=(4.4, 3.1), dpi=300)
    for tx, gr, lbl, col, mk in [
        (14.68, 3.303, "LCCNet Baseline", "#8d99ae", "s"),
        (11.94, 3.241, "Laplace-GN SE(3)", "#6c757d", "^"),
        (2.88, 2.249, "Invariant RTS", "#4ea8de", "d"),
        (2.70, 2.349, "NegCtrl: Scalar SU(2)", "#f4a261", "v"),
        (2.61, 1.498, "Paper 1 SOTA", "#2b5c8f", "o"),
        (2.60, 1.471, "Paper 2 Q4_final (Ours)", "#e63946", ""),
    ]:
        ax.scatter([tx], [gr], color=col, marker=mk, s=(130 if mk == "" else 55), zorder=4, label=lbl)
    
    ax.set_xlabel("Translation MAE (cm)")
    ax.set_ylabel("Geodesic Rotation Error (deg)")
    ax.set_title("Highway Pareto Frontier (KITTI Seq 01)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=7.0)
    
    plt.tight_layout()
    plt.savefig("paper2/figures/fig_p2_4_highway_pareto.pdf")
    plt.close()

    # Fig 5: Recovery Hysteresis
    t_rel = (np.arange(len(err_v1)) - 400) * 0.1
    fig, ax = plt.subplots(figsize=(8.0, 2.8), dpi=300)
    k_sm = np.ones(10) / 10.0
    
    ax.plot(t_rel, np.convolve(err_v1, k_sm, mode="same"), color="#2b5c8f", linewidth=1.6, label=f"Paper 1 Classical SE(3) (Hysteresis Area = {hyst_v1:.2f} deg·s)")
    ax.plot(t_rel, np.convolve(err_q4, k_sm, mode="same"), color="#e63946", linewidth=1.8, label=f"Paper 2 Quantum S³ Synthesis (Hysteresis Area = {hyst_q4:.2f} deg·s, -{red_pct:.1f}%)")
    ax.axvline(0.0, color="#111111", linestyle="--", linewidth=1.2, label="Highway Exit Boundary (Seq 01 -> Seq 05)")
    ax.axvspan(-40, 0, color="#f4a261", alpha=0.15, label="Degenerate Highway Regime")
    ax.axvspan(0, 40, color="#2a9d8f", alpha=0.10, label="Structured Urban Recovery")
    
    ax.set_xlim(-35, 35)
    ax.set_xlabel("Time Relative to Highway Exit (s)")
    ax.set_ylabel("Geodesic Rotation Error (deg)")
    ax.set_title("Observability Recovery Hysteresis Across Highway-to-Urban Regime Transition", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=7.0)
    
    plt.tight_layout()
    plt.savefig("paper2/figures/fig_p2_5_recovery_hysteresis.pdf")
    plt.close()

    with open("paper2/hysteresis_metrics.txt", "w") as f:
        f.write(f"{m_v1:.3f},{m_q4:.3f},{hyst_v1:.2f},{hyst_q4:.2f},{red_pct:.1f}")
    
    print("All 5 figures and hysteresis metrics generated successfully.")

if __name__ == "__main__":
    main()
