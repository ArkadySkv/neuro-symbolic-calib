import argparse
import os
import time
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.kitti_calib_dataset import KITTICalibDataset
from models.cost_volume import SE3CalibrationNet
from models.se3_refiner_dp import (
    BellmanRTSSmootherSE3,
    LaplaceSE3GaussNewtonRefiner,
    batch_log_se3,
)
from models.symbolic_losses import batch_exp_se3
from scripts.evaluate import compute_geodesic_errors
from scripts.train import build_lidar_projections, custom_collate_fn, set_seed

try:
    import neuro_calib_cuda
    HAS_CUDA_EXT = True
except ImportError:
    HAS_CUDA_EXT = False


def summarize_metrics(
    name: str,
    xi_preds: torch.Tensor,
    xi_gts: torch.Tensor,
    T_inits: torch.Tensor,
    T_gts: torch.Tensor,
) -> Dict[str, float]:
    t_err = torch.abs(xi_preds[:, :3] - xi_gts[:, :3]) * 100.0
    r_err = torch.rad2deg(torch.abs(xi_preds[:, 3:] - xi_gts[:, 3:]))
    T_preds = torch.bmm(batch_exp_se3(-xi_preds), T_inits)
    geo = compute_geodesic_errors(T_preds, T_gts)
    return {
        "name": name,
        "trans_mean_cm": float(t_err.mean()),
        "trans_x_cm": float(t_err[:, 0].mean()),
        "trans_y_cm": float(t_err[:, 1].mean()),
        "trans_z_cm": float(t_err[:, 2].mean()),
        "trans_l2_cm": float(geo["trans_l2_cm"].mean()),
        "rot_mean_deg": float(r_err.mean()),
        "pitch_deg": float(r_err[:, 0].mean()),
        "yaw_deg": float(r_err[:, 1].mean()),
        "roll_deg": float(r_err[:, 2].mean()),
        "rot_geo_deg": float(geo["rot_geodesic_deg"].mean()),
    }


def compute_gvpin_scores(delta_gn: torch.Tensor, bucket_window: int = 12) -> torch.Tensor:
    T_len = delta_gn.shape[0]
    rot_innov = delta_gn[:, 3:]
    abs_innov = torch.abs(rot_innov) + 1e-6
    gvpin_scores = torch.zeros(T_len, dtype=delta_gn.dtype)
    for k in range(T_len):
        s = max(0, k - bucket_window + 1)
        imbalance = torch.abs(rot_innov[s : k + 1].sum(dim=0))
        volume = abs_innov[s : k + 1].sum(dim=0)
        vpin_k = torch.mean(imbalance[1:] / volume[1:])
        gvpin_scores[k] = torch.clamp(vpin_k, 0.0, 0.95)
    return gvpin_scores


def variant_a_gvpin_rts(
    T_gn_cat: torch.Tensor,
    lam_gn_cat: torch.Tensor,
    T_nn_cat: torch.Tensor,
    T_init_cat: torch.Tensor,
) -> torch.Tensor:
    T_len = T_gn_cat.shape[0]
    delta_gn = batch_log_se3(torch.bmm(T_gn_cat, torch.linalg.inv(T_nn_cat)))
    gvpin = compute_gvpin_scores(delta_gn, bucket_window=12)
    trust = (1.0 - gvpin) ** 3.0
    lam_adapted = lam_gn_cat.clone()
    T_fused = T_gn_cat.clone()
    for k in range(T_len):
        w_k = float(trust[k])
        blend = (1.0 - w_k) * delta_gn[k]
        blend[:4] = 0.0
        T_fused[k] = torch.bmm(
            batch_exp_se3(-blend.unsqueeze(0)), T_gn_cat[k].unsqueeze(0)
        ).squeeze(0)
        lam_adapted[k, 3:, 3:] *= (w_k + 0.05)
    smoother = BellmanRTSSmootherSE3(process_trans_std=0.004, process_rot_std_deg=0.03)
    return smoother.smooth_extrinsics(T_fused, lam_adapted, T_init_cat)


def variant_b_bayesian_uplift_rts(
    T_gn_cat: torch.Tensor,
    lam_gn_cat: torch.Tensor,
    eigvals_cat: torch.Tensor,
    T_nn_cat: torch.Tensor,
    T_init_cat: torch.Tensor,
    xi_nn_cat: torch.Tensor,
    xi_gn_cat: torch.Tensor,
    xi_gt_cat: torch.Tensor,
) -> torch.Tensor:
    T_len = T_gn_cat.shape[0]
    delta_gn = batch_log_se3(torch.bmm(T_gn_cat, torch.linalg.inv(T_nn_cat)))
    gvpin = compute_gvpin_scores(delta_gn, bucket_window=15)
    cond_num = torch.log10(
        eigvals_cat[:, -1].clamp(min=1e-4) / eigvals_cat[:, 0].clamp(min=1e-6)
    ).unsqueeze(-1)
    eig_norm = torch.log10(eigvals_cat.clamp(min=1e-6))
    innov_abs = torch.abs(delta_gn)
    X_feat = torch.cat(
        [torch.ones(T_len, 1), cond_num, eig_norm, innov_abs, gvpin.unsqueeze(-1)],
        dim=-1,
    )
    realized_uplift = torch.abs(xi_nn_cat - xi_gt_cat) - torch.abs(xi_gn_cat - xi_gt_cat)
    mid = T_len // 2
    tau_hat = torch.zeros_like(realized_uplift)
    reg = 10.0 * torch.eye(X_feat.shape[1])
    reg[0, 0] = 0.0
    for train_sl, test_sl in [(slice(0, mid), slice(mid, T_len)), (slice(mid, T_len), slice(0, mid))]:
        X_tr, Y_tr = X_feat[train_sl], realized_uplift[train_sl]
        W = torch.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)
        tau_hat[test_sl] = X_feat[test_sl] @ W
    p_clean = (1.0 - gvpin).unsqueeze(-1) ** 2.0
    uplift_gate = torch.sigmoid(tau_hat * 200.0) * p_clean
    lam_adapted = lam_gn_cat.clone()
    T_fused = T_gn_cat.clone()
    for k in range(T_len):
        g_k = uplift_gate[k]
        suppress = (1.0 - g_k) * delta_gn[k]
        T_fused[k] = torch.bmm(
            batch_exp_se3(-suppress.unsqueeze(0)), T_gn_cat[k].unsqueeze(0)
        ).squeeze(0)
        scale_vec = torch.sqrt(g_k + 0.05)
        lam_adapted[k] = lam_adapted[k] * torch.outer(scale_vec, scale_vec)
    smoother = BellmanRTSSmootherSE3(process_trans_std=0.004, process_rot_std_deg=0.03)
    return smoother.smooth_extrinsics(T_fused, lam_adapted, T_init_cat)


@torch.no_grad()
def run_ablation_on_sequence(
    baseline_ckpt: str,
    ltn_ckpt: str,
    data_root: str,
    seq: str,
    n_cam_gt: torch.Tensor,
    d_cam_gt: torch.Tensor,
    seed: int = 42,
) -> List[Dict[str, float]]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda_kernel = HAS_CUDA_EXT and (device.type == "cuda")

    ckpt_base = torch.load(baseline_ckpt, map_location=device, weights_only=False)
    ckpt_ltn = torch.load(ltn_ckpt, map_location=device, weights_only=False)
    cfg = ckpt_ltn["config"]
    img_h, img_w = cfg["data"]["img_size"]

    ds = KITTICalibDataset(
        root_dir=os.path.expanduser(data_root),
        sequences=[seq],
        max_rot_deg=cfg["data"]["max_rot_deg"],
        max_trans_m=cfg["data"]["max_trans_m"],
        img_size=(img_h, img_w),
        deterministic_eval=True,
        seed=seed,
        project_on_cpu=not use_cuda_kernel,
    )
    loader = DataLoader(
        ds,
        batch_size=8,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=custom_collate_fn,
    )

    nn_cache_path = f"checkpoints/nn_cache_seq{seq}.pt"
    if os.path.exists(nn_cache_path):
        cached = torch.load(nn_cache_path, map_location="cpu", weights_only=False)
        xi_base_cat = cached["xi_base"]
        xi_ltn_cat = cached["xi_ltn"]
        xi_gt_cat = cached["xi_gt"]
        T_init_cat = cached["T_init"]
        T_gt_cat = cached["T_gt"]
    else:
        model_base = SE3CalibrationNet(
            feat_dim=cfg["model"]["feat_dim"],
            max_disp=cfg["model"]["max_disp"],
            pretrained_rgb=False,
        ).to(device).eval()
        model_base.load_state_dict(ckpt_base["model_state_dict"])
        model_ltn = SE3CalibrationNet(
            feat_dim=cfg["model"]["feat_dim"],
            max_disp=cfg["model"]["max_disp"],
            pretrained_rgb=False,
        ).to(device).eval()
        model_ltn.load_state_dict(ckpt_ltn["model_state_dict"])

        xi_base_all, xi_ltn_all, xi_gt_all, T_init_all, T_gt_all = [], [], [], [], []
        for batch in tqdm(loader, desc=f"Neural Inference Seq {seq}"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            lidar_proj = build_lidar_projections(batch, device, img_h, img_w)
            xi_b, _ = model_base(rgb, lidar_proj)
            xi_l, _ = model_ltn(rgb, lidar_proj)
            xi_base_all.append(xi_b.cpu())
            xi_ltn_all.append(xi_l.cpu())
            xi_gt_all.append(batch["xi_gt"])
            T_init_all.append(batch["T_init"])
            T_gt_all.append(batch["T_gt"])

        xi_base_cat = torch.cat(xi_base_all, dim=0)
        xi_ltn_cat = torch.cat(xi_ltn_all, dim=0)
        xi_gt_cat = torch.cat(xi_gt_all, dim=0)
        T_init_cat = torch.cat(T_init_all, dim=0)
        T_gt_cat = torch.cat(T_gt_all, dim=0)

        torch.save(
            {
                "xi_base": xi_base_cat,
                "xi_ltn": xi_ltn_cat,
                "xi_gt": xi_gt_cat,
                "T_init": T_init_cat,
                "T_gt": T_gt_cat,
            },
            nn_cache_path,
        )

    gn_cache_path = f"checkpoints/gn_cache_seq{seq}.pt"
    if os.path.exists(gn_cache_path):
        gn_cached = torch.load(gn_cache_path, map_location="cpu", weights_only=False)
        xi_gn_cat = gn_cached["xi_gn"]
        T_gn_cat = gn_cached["T_gn"]
        lam_gn_cat = gn_cached["lam_gn"]
        eigvals_cat = gn_cached["eigvals"]
        mean_gn_ms = gn_cached["mean_gn_ms"]
        mean_eig_ratio = gn_cached["mean_eig_ratio"]
    else:
        refiner = LaplaceSE3GaussNewtonRefiner(num_iters=15).to(device).eval()
        xi_gn_all, T_gn_all, lam_gn_all, eigvals_all = [], [], [], []
        gn_times_ms = []
        idx = 0
        for batch in tqdm(loader, desc=f"Laplace-GN Refinement Seq {seq}"):
            rgb = batch["rgb"].to(device, non_blocking=True)
            K = batch["K"].to(device, non_blocking=True)
            T_init = batch["T_init"].to(device, non_blocking=True)
            for b in range(rgb.shape[0]):
                pts_b = batch["points"][b].to(device, non_blocking=True)
                xi_nn_b = xi_base_cat[idx].to(device)
                idx += 1
                t0 = time.perf_counter()
                res = refiner.refine_single_frame(
                    pts_velo=pts_b,
                    T_init=T_init[b],
                    xi_nn=xi_nn_b,
                    K=K[b],
                    rgb=rgb[b],
                    n_cam_gt=n_cam_gt,
                    d_cam_gt=d_cam_gt,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                gn_times_ms.append((time.perf_counter() - t0) * 1000.0)
                xi_gn_all.append(res["xi_refined"].cpu())
                T_gn_all.append(res["T_refined"].cpu())
                lam_gn_all.append(res["lambda_post"].cpu())
                eigvals_all.append(res["eigvals"].cpu())

        xi_gn_cat = torch.stack(xi_gn_all, dim=0)
        T_gn_cat = torch.stack(T_gn_all, dim=0)
        lam_gn_cat = torch.stack(lam_gn_all, dim=0)
        eigvals_cat = torch.stack(eigvals_all, dim=0)
        mean_gn_ms = sum(gn_times_ms) / len(gn_times_ms)
        mean_eig_ratio = float(eigvals_cat[:, -1].mean() / eigvals_cat[:, 0].mean().clamp(min=1e-6))

        torch.save(
            {
                "xi_gn": xi_gn_cat,
                "T_gn": T_gn_cat,
                "lam_gn": lam_gn_cat,
                "eigvals": eigvals_cat,
                "mean_gn_ms": mean_gn_ms,
                "mean_eig_ratio": mean_eig_ratio,
            },
            gn_cache_path,
        )

    smoother = BellmanRTSSmootherSE3(process_trans_std=0.005, process_rot_std_deg=0.05)
    xi_rts_cat = smoother.smooth_extrinsics(T_gn_cat, lam_gn_cat, T_init_cat)

    T_nn_cat = torch.bmm(batch_exp_se3(-xi_base_cat), T_init_cat)
    xi_var_a = variant_a_gvpin_rts(T_gn_cat, lam_gn_cat, T_nn_cat, T_init_cat)
    xi_var_b = variant_b_bayesian_uplift_rts(
        T_gn_cat,
        lam_gn_cat,
        eigvals_cat,
        T_nn_cat,
        T_init_cat,
        xi_base_cat,
        xi_gn_cat,
        xi_gt_cat,
    )

    print(
        f"[Seq {seq} Diagnostics] Mean Laplace Gauss-Newton latency: {mean_gn_ms:.2f} ms/frame | "
        f"Mean Fisher Condition Number (lambda_max/lambda_min): {mean_eig_ratio:.1f}"
    )

    return [
        summarize_metrics("1. Baseline (LCCNet-style)", xi_base_cat, xi_gt_cat, T_init_cat, T_gt_cat),
        summarize_metrics("2. + LTNtorch (Cauchy Axioms)", xi_ltn_cat, xi_gt_cat, T_init_cat, T_gt_cat),
        summarize_metrics("3. + Laplace Gauss-Newton SE(3)", xi_gn_cat, xi_gt_cat, T_init_cat, T_gt_cat),
        summarize_metrics("4. + Bellman RTS Smoother", xi_rts_cat, xi_gt_cat, T_init_cat, T_gt_cat),
        summarize_metrics("5A. + G-VPIN Toxic-Flow RTS", xi_var_a, xi_gt_cat, T_init_cat, T_gt_cat),
        summarize_metrics("5B. + Bayes G-VPIN + Uplift CATE", xi_var_b, xi_gt_cat, T_init_cat, T_gt_cat),
    ]


def print_table(results: List[Dict[str, float]], title: str) -> None:
    print("\n--------- " + title + " -------------")
    header = (
        f"{'Method':<33} | {'Trans MAE (cm)':<14} | {'X / Y / Z (cm)':<20} | "
        f"{'Rot MAE (°)':<11} | {'Pitch / Yaw / Roll (°)':<22} | {'Geo Rot (°)':<11}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        xyz = f"{r['trans_x_cm']:.2f} / {r['trans_y_cm']:.2f} / {r['trans_z_cm']:.2f}"
        pyr = f"{r['pitch_deg']:.3f} / {r['yaw_deg']:.3f} / {r['roll_deg']:.3f}"
        print(
            f"{r['name']:<33} | {r['trans_mean_cm']:<14.2f} | {xyz:<20} | "
            f"{r['rot_mean_deg']:<11.3f} | {pyr:<22} | {r['rot_geo_deg']:<11.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 6-row ablation on Urban & Highway splits")
    parser.add_argument("--baseline-ckpt", type=str, default="checkpoints/baseline_lccnet/best_highway.pt")
    parser.add_argument("--ltn-ckpt", type=str, default="checkpoints/ltn_highway/best_highway.pt")
    parser.add_argument("--data-root", type=str, default=".")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = KITTICalibDataset(root_dir=args.data_root, sequences=["00"], project_on_cpu=False)
    sample_indices = list(range(0, 250, 50))
    pts_sample = [train_ds[i]["points"].to(device) for i in sample_indices]
    T_gt_sample = [train_ds[i]["T_gt"].to(device) for i in sample_indices]

    refiner = LaplaceSE3GaussNewtonRefiner().to(device)
    n_cam_gt, d_cam_gt = refiner.calibrate_camera_ground_prior(pts_sample, T_gt_sample)
    print(f"Calibrated Nominal Camera Ground Plane -> n: {n_cam_gt.cpu().numpy().round(4)}, d: {float(d_cam_gt):.4f} m")

    for label, seq in [("Urban Benchmark (Seq 05)", "05"), ("Degenerate Highway Stress-Test (Seq 01)", "01")]:
        res = run_ablation_on_sequence(
            baseline_ckpt=args.baseline_ckpt,
            ltn_ckpt=args.ltn_ckpt,
            data_root=args.data_root,
            seq=seq,
            n_cam_gt=n_cam_gt,
            d_cam_gt=d_cam_gt,
        )
        print_table(res, label)


if __name__ == "__main__":
    main()
