import argparse
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.kitti_calib_dataset import KITTICalibDataset
from models.cost_volume import SE3CalibrationNet
from models.symbolic_losses import batch_exp_se3
from scripts.train import build_lidar_projections, custom_collate_fn, set_seed

try:
    import neuro_calib_cuda
    HAS_CUDA_EXT = True
except ImportError:
    HAS_CUDA_EXT = False


def compute_geodesic_errors(
    T_pred: torch.Tensor, T_gt: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """
    Compute exact SE(3) residual error T_res = T_pred @ inv(T_gt).
    Returns geodesic rotation error (deg) and L2 translation error (cm).
    """
    T_gt_inv = torch.linalg.inv(T_gt)
    T_res = torch.bmm(T_pred, T_gt_inv)

    R_res = T_res[:, :3, :3]
    t_res = T_res[:, :3, 3]

    # Geodesic distance on SO(3): arccos((trace(R) - 1) / 2)
    trace = R_res[:, 0, 0] + R_res[:, 1, 1] + R_res[:, 2, 2]
    cos_theta = torch.clamp((trace - 1.0) * 0.5, min=-1.0 + 1e-6, max=1.0 - 1e-6)
    rot_geodesic_deg = torch.rad2deg(torch.acos(cos_theta))

    trans_l2_cm = torch.linalg.norm(t_res, dim=-1) * 100.0
    return {
        "rot_geodesic_deg": rot_geodesic_deg,
        "trans_l2_cm": trans_l2_cm,
    }


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str,
    data_root: str,
    sequences: List[str],
    batch_size: int = 8,
    num_workers: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda_kernel = HAS_CUDA_EXT and (device.type == "cuda")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    img_h, img_w = cfg["data"]["img_size"]

    model = SE3CalibrationNet(
        feat_dim=cfg["model"]["feat_dim"],
        max_disp=cfg["model"]["max_disp"],
        pretrained_rgb=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = KITTICalibDataset(
        root_dir=os.path.expanduser(data_root),
        sequences=sequences,
        max_rot_deg=cfg["data"]["max_rot_deg"],
        max_trans_m=cfg["data"]["max_trans_m"],
        img_size=(img_h, img_w),
        deterministic_eval=True,
        seed=seed,
        project_on_cpu=not use_cuda_kernel,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn,
    )

    trans_axis_cm = []
    rot_axis_deg = []
    geo_rot_deg = []
    geo_trans_cm = []

    for batch in tqdm(loader, desc=f"Eval {Path(ckpt_path).parent.name} [{','.join(sequences)}]"):
        rgb = batch["rgb"].to(device, non_blocking=True)
        xi_gt = batch["xi_gt"].to(device, non_blocking=True)
        T_init = batch["T_init"].to(device, non_blocking=True)
        T_gt = batch["T_gt"].to(device, non_blocking=True)

        lidar_proj = build_lidar_projections(batch, device, img_h, img_w)
        xi_pred, _ = model(rgb, lidar_proj)

        # Axis-wise twist errors
        t_err = torch.abs(xi_pred[:, :3] - xi_gt[:, :3]) * 100.0
        r_err = torch.rad2deg(torch.abs(xi_pred[:, 3:] - xi_gt[:, 3:]))
        trans_axis_cm.append(t_err.cpu())
        rot_axis_deg.append(r_err.cpu())

        # Exact manifold residual error
        T_pred = torch.bmm(batch_exp_se3(-xi_pred), T_init)
        geo = compute_geodesic_errors(T_pred, T_gt)
        geo_rot_deg.append(geo["rot_geodesic_deg"].cpu())
        geo_trans_cm.append(geo["trans_l2_cm"].cpu())

    t_all = torch.cat(trans_axis_cm, dim=0)  # (N, 3) -> [X, Y, Z]
    r_all = torch.cat(rot_axis_deg, dim=0)   # (N, 3) -> [Pitch(rx), Yaw(ry), Roll(rz)]
    g_rot = torch.cat(geo_rot_deg, dim=0)
    g_trans = torch.cat(geo_trans_cm, dim=0)

    return {
        "name": cfg["experiment_name"],
        "trans_mean_cm": float(t_all.mean()),
        "trans_x_cm": float(t_all[:, 0].mean()),
        "trans_y_cm": float(t_all[:, 1].mean()),
        "trans_z_cm": float(t_all[:, 2].mean()),
        "trans_l2_cm": float(g_trans.mean()),
        "rot_mean_deg": float(r_all.mean()),
        "pitch_deg": float(r_all[:, 0].mean()),
        "yaw_deg": float(r_all[:, 1].mean()),
        "roll_deg": float(r_all[:, 2].mean()),
        "rot_geo_deg": float(g_rot.mean()),
    }


def print_comparison_table(results: List[Dict[str, float]], split_label: str) -> None:
    print(f"\nEvaluation Results: {split_label}")
    header = (
        f"{'Method':<28} | {'Trans MAE (cm)':<14} | {'X / Y / Z (cm)':<20} | "
        f"{'Rot MAE (deg)':<11} | {'Pitch / Yaw / Roll (deg)':<22} | {'Geo Rot (deg)':<11}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        xyz = f"{r['trans_x_cm']:.2f} / {r['trans_y_cm']:.2f} / {r['trans_z_cm']:.2f}"
        pyr = f"{r['pitch_deg']:.3f} / {r['yaw_deg']:.3f} / {r['roll_deg']:.3f}"
        print(
            f"{r['name']:<28} | {r['trans_mean_cm']:<14.2f} | {xyz:<20} | "
            f"{r['rot_mean_deg']:<11.3f} | {pyr:<22} | {r['rot_geo_deg']:<11.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare calibration checkpoints")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="Paths to checkpoint .pt files (e.g., baseline and LTN models)",
    )
    parser.add_argument("--data-root", type=str, default="~/datasets/kitti_odometry")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    for split_name, seqs in [("Urban (Seq 05)", ["05"]), ("Degenerate Highway (Seq 01)", ["01"])]:
        split_results = []
        for ckpt in args.checkpoints:
            metrics = evaluate_checkpoint(
                ckpt_path=ckpt,
                data_root=args.data_root,
                sequences=seqs,
                batch_size=args.batch_size,
            )
            split_results.append(metrics)
        print_comparison_table(split_results, split_name)


if __name__ == "__main__":
    main()

