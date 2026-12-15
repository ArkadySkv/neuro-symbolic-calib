import argparse
import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.kitti_calib_dataset import KITTICalibDataset
from models.cost_volume import SE3CalibrationNet
from models.symbolic_losses import NeuroSymbolicCalibLoss

try:
    import neuro_calib_cuda
    HAS_CUDA_EXT = True
except ImportError:
    HAS_CUDA_EXT = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def custom_collate_fn(batch: List[Dict]) -> Dict:
    """Collate fixed-size tensors and keep variable-length point clouds as a list."""
    collated = {
        "rgb": torch.stack([b["rgb"] for b in batch], dim=0),
        "K": torch.stack([b["K"] for b in batch], dim=0),
        "T_gt": torch.stack([b["T_gt"] for b in batch], dim=0),
        "T_init": torch.stack([b["T_init"] for b in batch], dim=0),
        "xi_gt": torch.stack([b["xi_gt"] for b in batch], dim=0),
        "points": [b["points"] for b in batch],
        "seq": [b["seq"] for b in batch],
        "frame_id": [b["frame_id"] for b in batch],
    }
    if "lidar_proj_init" in batch[0]:
        collated["lidar_proj_init"] = torch.stack([b["lidar_proj_init"] for b in batch], dim=0)
    return collated


def build_lidar_projections(
    batch: Dict, device: torch.device, img_h: int, img_w: int
) -> torch.Tensor:
    """Project raw point clouds on GPU via custom sm_89 CUDA kernel when available."""
    if "lidar_proj_init" in batch:
        return batch["lidar_proj_init"].to(device, non_blocking=True)

    B = batch["rgb"].shape[0]
    T_init = batch["T_init"].to(device, non_blocking=True)
    K = batch["K"].to(device, non_blocking=True)
    projs = []

    for b in range(B):
        pts_gpu = batch["points"][b].to(device, non_blocking=True)
        proj_b = neuro_calib_cuda.project_lidar_cuda(
            pts_gpu, T_init[b], K[b], img_h, img_w, 0.5
        )
        projs.append(proj_b)

    return torch.stack(projs, dim=0)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    img_h: int,
    img_w: int,
) -> Dict[str, float]:
    """Compute Mean Absolute Error in translation (cm) and rotation (degrees)."""
    model.eval()
    trans_errs_cm = []
    rot_errs_deg = []
    pitch_errs_deg = []

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        xi_gt = batch["xi_gt"].to(device, non_blocking=True)
        lidar_proj = build_lidar_projections(batch, device, img_h, img_w)

        xi_pred, _ = model(rgb, lidar_proj)

        err_trans = torch.abs(xi_pred[:, :3] - xi_gt[:, :3]) * 100.0  # meters -> cm
        err_rot = torch.rad2deg(torch.abs(xi_pred[:, 3:] - xi_gt[:, 3:]))  # rad -> deg

        trans_errs_cm.append(err_trans.mean(dim=1).cpu())
        rot_errs_deg.append(err_rot.mean(dim=1).cpu())
        pitch_errs_deg.append(err_rot[:, 0].cpu())  # Pitch axis (phi_x)

    return {
        "trans_mae_cm": float(torch.cat(trans_errs_cm).mean()),
        "rot_mae_deg": float(torch.cat(rot_errs_deg).mean()),
        "pitch_mae_deg": float(torch.cat(pitch_errs_deg).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Neuro-Symbolic SE(3) Calibrator")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda_kernel = HAS_CUDA_EXT and (device.type == "cuda")
    print(f"Running '{cfg['experiment_name']}' on {device} | Custom CUDA Kernel: {use_cuda_kernel}")

    data_root = os.path.expanduser(cfg["data"]["root_dir"])
    img_h, img_w = cfg["data"]["img_size"]

    # Always return raw points so LTNtorch geometric axioms can evaluate 3D coplanarity
    train_ds = KITTICalibDataset(
        root_dir=data_root,
        sequences=cfg["data"]["train_sequences"],
        max_rot_deg=cfg["data"]["max_rot_deg"],
        max_trans_m=cfg["data"]["max_trans_m"],
        img_size=(img_h, img_w),
        deterministic_eval=False,
        project_on_cpu=not use_cuda_kernel,
    )
    val_urban_ds = KITTICalibDataset(
        root_dir=data_root,
        sequences=cfg["data"]["val_urban_sequences"],
        max_rot_deg=cfg["data"]["max_rot_deg"],
        max_trans_m=cfg["data"]["max_trans_m"],
        img_size=(img_h, img_w),
        deterministic_eval=True,
        project_on_cpu=not use_cuda_kernel,
    )
    val_highway_ds = KITTICalibDataset(
        root_dir=data_root,
        sequences=cfg["data"]["val_highway_sequences"],
        max_rot_deg=cfg["data"]["max_rot_deg"],
        max_trans_m=cfg["data"]["max_trans_m"],
        img_size=(img_h, img_w),
        deterministic_eval=True,
        project_on_cpu=not use_cuda_kernel,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        collate_fn=custom_collate_fn,
        drop_last=True,
    )
    val_urban_loader = DataLoader(
        val_urban_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        collate_fn=custom_collate_fn,
    )
    val_highway_loader = DataLoader(
        val_highway_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        collate_fn=custom_collate_fn,
    )

    model = SE3CalibrationNet(
        feat_dim=cfg["model"]["feat_dim"],
        max_disp=cfg["model"]["max_disp"],
        pretrained_rgb=cfg["model"]["pretrained_rgb"],
    ).to(device)

    criterion = NeuroSymbolicCalibLoss(
        rot_weight=cfg["loss"]["rot_weight"],
        trans_weight=cfg["loss"]["trans_weight"],
        symbolic_weight=cfg["loss"]["symbolic_weight"],
        p_norm=cfg["loss"]["p_norm"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["train"]["epochs"], eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["train"]["use_amp"] and device.type == "cuda")

    save_dir = Path(cfg["train"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    best_highway_rot = float("inf")

    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        running_loss = 0.0
        running_sat = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{cfg['train']['epochs']:02d}")
        for batch in pbar:
            rgb = batch["rgb"].to(device, non_blocking=True)
            xi_gt = batch["xi_gt"].to(device, non_blocking=True)
            T_init = batch["T_init"].to(device, non_blocking=True)
            K = batch["K"].to(device, non_blocking=True)
            points_gpu = [p.to(device, non_blocking=True) for p in batch["points"]]

            lidar_proj = build_lidar_projections(batch, device, img_h, img_w)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=cfg["train"]["use_amp"] and device.type == "cuda"):
                xi_pred, _ = model(rgb, lidar_proj)

            # Evaluate symbolic geometric loss in FP32 for exact trigonometric/SVD stability
            loss, stats = criterion(
                xi_pred.float(),
                xi_gt.float(),
                rgb=rgb.float(),
                points_list=points_gpu,
                T_init=T_init.float(),
                K=K.float(),
            )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip_norm"])
            scaler.step(optimizer)
            scaler.update()

            running_loss += stats["loss_total"]
            running_sat += stats["sat_total"]
            pbar.set_postfix(
                loss=f"{stats['loss_total']:.4f}",
                sat=f"{stats['sat_total']:.3f}",
            )

        scheduler.step()

        urban_metrics = evaluate_split(model, val_urban_loader, device, img_h, img_w)
        hwy_metrics = evaluate_split(model, val_highway_loader, device, img_h, img_w)

        print(
            f"[Epoch {epoch:02d}] Train Loss: {running_loss / len(train_loader):.4f} | "
            f"LTN Sat: {running_sat / len(train_loader):.3f}\n"
            f"  Urban (Seq 05)   -> Trans: {urban_metrics['trans_mae_cm']:.2f} cm | "
            f"Rot: {urban_metrics['rot_mae_deg']:.3f}° | Pitch: {urban_metrics['pitch_mae_deg']:.3f}°\n"
            f"  Highway (Seq 01) -> Trans: {hwy_metrics['trans_mae_cm']:.2f} cm | "
            f"Rot: {hwy_metrics['rot_mae_deg']:.3f}° | Pitch: {hwy_metrics['pitch_mae_deg']:.3f}°"
        )

        if hwy_metrics["rot_mae_deg"] < best_highway_rot:
            best_highway_rot = hwy_metrics["rot_mae_deg"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "urban_metrics": urban_metrics,
                    "highway_metrics": hwy_metrics,
                    "config": cfg,
                },
                save_dir / "best_highway.pt",
            )
            print(f"  -->> Saved new best Highway checkpoint (Rot MAE: {best_highway_rot:.3f}°)")


if __name__ == "__main__":
    main()

