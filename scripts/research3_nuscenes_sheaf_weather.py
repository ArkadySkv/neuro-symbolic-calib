"""
Research 3 Prototype: 360-Degree Multi-Camera Gauge Bundle & Adverse-Weather
(Rain / Snow / Fog) Extrinsic Calibration on nuScenes.
Builds directly on Paper 2 SOTA (SU(2) x R^3 Von Neumann Kraus + Bures-Wasserstein).
"""
import numpy as np
import torch

from models.se3_refiner_dp import batch_log_se3
from models.symbolic_losses import batch_exp_se3

# 6-Camera Ring Topology in nuScenes (adjacent overlapping pairs)
NUSCENES_CAM_RING = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]

def simulate_beer_lambert_hawkes_weather(
    points_xyz: torch.Tensor,
    intensity: torch.Tensor,
    beta_ext: float = 0.045,
    clutter_rate: float = 0.08,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Physically grounded LiDAR weather degradation & Hawkes clutter scoring:
    1. Beer-Lambert exponential attenuation I(d) = I_0 * exp(-2 * beta_ext * d)
       drops distant low-intensity returns.
    2. Near-field splash/snowflake clutter (0.5m - 3.5m) with spatial self-excitation.
    3. Returns filtered points and per-point weather reliability weights w_weather in (0, 1].
    """
    gen = torch.Generator(device=points_xyz.device).manual_seed(seed)
    dist = torch.linalg.norm(points_xyz, dim=-1).clamp(min=0.1)

    # Beer-Lambert survival probability
    attenuation = torch.exp(-2.0 * beta_ext * dist)
    eff_snr = intensity.clamp(min=0.05) * attenuation
    keep_mask = torch.rand(points_xyz.shape[0], generator=gen) < torch.clamp(eff_snr * 1.35, 0.15, 1.0)
    pts_clean = points_xyz[keep_mask]
    snr_clean = eff_snr[keep_mask]

    # Inject near-field rain/snow splash clutter
    n_clutter = int(pts_clean.shape[0] * clutter_rate)
    if n_clutter > 0:
        r_c = 0.5 + 3.0 * torch.rand(n_clutter, 1, generator=gen)
        dirs = torch.randn(n_clutter, 3, generator=gen)
        dirs = dirs / torch.linalg.norm(dirs, dim=-1, keepdim=True).clamp(min=1e-6)
        clutter_pts = r_c * dirs
        pts_all = torch.cat([pts_clean, clutter_pts], dim=0)
        snr_all = torch.cat([snr_clean, torch.full((n_clutter,), 0.08)], dim=0)
    else:
        pts_all, snr_all = pts_clean, snr_clean

    # Hawkes-inspired local density & range reliability weight (suppresses near-field splash clusters)
    d_all = torch.linalg.norm(pts_all, dim=-1)
    near_penalty = torch.sigmoid((d_all - 3.8) * 1.8)
    w_weather = torch.clamp(snr_all * near_penalty, 0.02, 1.0)
    return pts_all, snr_all, w_weather

def unbalanced_sinkhorn_ot(
    zeta_seq: torch.Tensor,
    pers_weights: torch.Tensor,
    gvpin: torch.Tensor,
    eps: float = 0.08,
    tau_kl: float = 0.35,
    n_iters: int = 20,
) -> torch.Tensor:
    """
    Unbalanced Entropic Optimal Transport (Chizat et al., 2018) on se(3):
    Relaxes marginal conservation via KL penalty tau_kl so frames blinded by
    heavy rain/snow splashes are automatically down-weighted without distorting geometry.
    """
    T_len = zeta_seq.shape[0]
    dtype = torch.float64
    z64 = zeta_seq.to(dtype)

    diff_t = z64[:, None, :3] - z64[None, :, :3]
    diff_r = z64[:, None, 3:] - z64[None, :, 3:]
    cost = (diff_t ** 2).sum(-1) / (0.03 ** 2) + (diff_r ** 2).sum(-1) / (0.008 ** 2)

    K = torch.exp(-cost / eps).clamp(min=1e-30)
    mu = ((1.0 - gvpin.to(dtype)).clamp(min=0.05))
    mu = mu / mu.sum()
    nu = pers_weights.to(dtype).clamp(min=1e-6)
    nu = nu / nu.sum()

    # Unbalanced Sinkhorn scaling exponent: p_ub = tau_kl / (tau_kl + eps)
    p_ub = tau_kl / (tau_kl + eps)
    u = torch.ones(T_len, dtype=dtype)
    v = torch.ones(T_len, dtype=dtype)
    for _ in range(n_iters):
        u = (mu / (K @ v).clamp(min=1e-30)) ** p_ub
        v = (nu / (K.T @ u).clamp(min=1e-30)) ** p_ub

    Pi = u.unsqueeze(1) * K * v.unsqueeze(0)
    Pi_norm = Pi / Pi.sum(dim=1, keepdim=True).clamp(min=1e-30)
    return (Pi_norm @ z64).to(torch.float32)

def sheaf_gauge_ring_synchronization(
    T_cam_lidar: dict[str, torch.Tensor],
    T_cam_ij_prior: dict[tuple[str, str], torch.Tensor],
    vn_purity: dict[str, float],
    n_sheaf_steps: int = 8,
    alpha_step: float = 0.25,
) -> tuple[dict[str, torch.Tensor], float]:
    """
    360-Degree Non-Abelian Sheaf Laplacian Synchronization on SU(2) x R^3:
    Enforces closed-loop cocycle consistency T_{C_i, L} * T_{L, C_j} * T_{C_j, C_i} = I_4
    around the 6-camera ring, weighted by each camera's von Neumann purity 1 - S(rho)/log(3).
    """
    T_est = {c: T.clone() for c, T in T_cam_lidar.items()}
    N = len(NUSCENES_CAM_RING)

    for _ in range(n_sheaf_steps):
        xi_updates = {c: torch.zeros(6, dtype=torch.float32) for c in NUSCENES_CAM_RING}
        for idx in range(N):
            ci = NUSCENES_CAM_RING[idx]
            cj = NUSCENES_CAM_RING[(idx + 1) % N]
            T_ij_rel = T_cam_ij_prior[(ci, cj)]

            # Holonomy loop residual: Omega_ij = T_{ci, L} * inv(T_{cj, L}) * inv(T_{ci, cj})
            Omega_ij = T_est[ci] @ torch.linalg.inv(T_est[cj]) @ torch.linalg.inv(T_ij_rel)
            omega_log = batch_log_se3(Omega_ij.unsqueeze(0))[0]

            # Purity-weighted sheaf diffusion: blind/rain-occluded camera receives stronger pull from clean neighbor
            wi = max(0.05, float(vn_purity[ci]))
            wj = max(0.05, float(vn_purity[cj]))
            share_i = wj / (wi + wj)
            share_j = wi / (wi + wj)

            xi_updates[ci] -= alpha_step * share_i * omega_log
            xi_updates[cj] += alpha_step * share_j * omega_log

        for c in NUSCENES_CAM_RING:
            T_est[c] = batch_exp_se3(xi_updates[c].unsqueeze(0))[0] @ T_est[c]

    # Compute final 360-degree holonomy loop closure error (deg / cm)
    holonomy_total = torch.eye(4)
    for idx in range(N):
        ci = NUSCENES_CAM_RING[idx]
        cj = NUSCENES_CAM_RING[(idx + 1) % N]
        holonomy_total = holonomy_total @ (T_est[ci] @ torch.linalg.inv(T_est[cj]) @ torch.linalg.inv(T_cam_ij_prior[(ci, cj)]))
    loop_err = batch_log_se3(holonomy_total.unsqueeze(0))[0]
    loop_rot_deg = float(np.rad2deg(torch.linalg.norm(loop_err[3:]).item()))
    return T_est, loop_rot_deg

if __name__ == "__main__":
    # Sanity test of 360-degree Sheaf Gauge Synchronization under severe rain occlusion on CAM_FRONT_RIGHT
    torch.manual_seed(0)
    T_gt_ring = {c: batch_exp_se3(0.3 * torch.randn(1, 6))[0] for c in NUSCENES_CAM_RING}
    T_ij_prior = {
        (NUSCENES_CAM_RING[i], NUSCENES_CAM_RING[(i + 1) % 6]): T_gt_ring[NUSCENES_CAM_RING[i]] @ torch.linalg.inv(T_gt_ring[NUSCENES_CAM_RING[(i + 1) % 6]])
        for i in range(6)
    }

    # Perturb cameras; simulate severe rain blinding CAM_FRONT_RIGHT (2.8 deg drift, low von Neumann purity)
    T_noisy = {}
    purities = {}
    for c in NUSCENES_CAM_RING:
        noise = 0.004 * torch.randn(1, 6)
        purities[c] = 0.85
        if c == "CAM_FRONT_RIGHT":
            noise[0, 3:] = torch.deg2rad(torch.tensor([1.5, -1.2, 2.1]))
            purities[c] = 0.08  # Blinded by rain splatter
        T_noisy[c] = batch_exp_se3(noise)[0] @ T_gt_ring[c]

    err_before = np.rad2deg(torch.linalg.norm(batch_log_se3((T_noisy["CAM_FRONT_RIGHT"] @ torch.linalg.inv(T_gt_ring["CAM_FRONT_RIGHT"])).unsqueeze(0))[0, 3:]).item())
    T_synced, loop_deg = sheaf_gauge_ring_synchronization(T_noisy, T_ij_prior, purities)
    err_after = np.rad2deg(torch.linalg.norm(batch_log_se3((T_synced["CAM_FRONT_RIGHT"] @ torch.linalg.inv(T_gt_ring["CAM_FRONT_RIGHT"])).unsqueeze(0))[0, 3:]).item())

    print(f"Rain-blinded CAM_FRONT_RIGHT error: {err_before:.3f}° -> {err_after:.3f}° | 360° Ring Holonomy Closure: {loop_deg:.4f}°")
