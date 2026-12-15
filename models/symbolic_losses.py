from typing import Dict, Optional, Tuple

import ltn
import torch
import torch.nn as nn
import torch.nn.functional as F


def batch_skew_symmetric(v: torch.Tensor) -> torch.Tensor:
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    zeros = torch.zeros_like(vx)
    row0 = torch.stack([zeros, -vz, vy], dim=-1)
    row1 = torch.stack([vz, zeros, -vx], dim=-1)
    row2 = torch.stack([-vy, vx, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=1)


def batch_exp_se3(xi: torch.Tensor) -> torch.Tensor:
    B = xi.shape[0]
    rho = xi[:, :3]
    phi = xi[:, 3:]

    theta = torch.linalg.norm(phi, dim=-1, keepdim=True)
    theta_sq = theta * theta
    eps = 1e-6

    K = batch_skew_symmetric(phi)
    K2 = torch.bmm(K, K)

    small = theta < eps
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    safe_theta_sq = safe_theta * safe_theta

    A = torch.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        torch.sin(safe_theta) / safe_theta,
    ).unsqueeze(-1)

    B_coef = torch.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - torch.cos(safe_theta)) / safe_theta_sq,
    ).unsqueeze(-1)

    C_coef = torch.where(
        small,
        (1.0 / 6.0) - theta_sq / 120.0 + (theta_sq * theta_sq) / 5040.0,
        (1.0 - A.squeeze(-1)) / safe_theta_sq,
    ).unsqueeze(-1)

    eye = torch.eye(3, device=xi.device, dtype=xi.dtype).unsqueeze(0).expand(B, -1, -1)
    R = eye + A * K + B_coef * K2
    V = eye + B_coef * K + C_coef * K2
    t = torch.bmm(V, rho.unsqueeze(-1)).squeeze(-1)

    T = torch.eye(4, device=xi.device, dtype=xi.dtype).unsqueeze(0).expand(B, -1, -1).clone()
    T[:, :3, :3] = R
    T[:, :3, 3] = t
    return T


def estimate_road_plane_svd(
    points_velo: torch.Tensor,
    z_min: float = -2.5,
    z_max: float = -1.2,
    x_min: float = 4.0,
    x_max: float = 35.0,
    y_abs_max: float = 6.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xyz = points_velo[:, :3]
    roi_mask = (
        (xyz[:, 0] >= x_min)
        & (xyz[:, 0] <= x_max)
        & (xyz[:, 1].abs() <= y_abs_max)
        & (xyz[:, 2] >= z_min)
        & (xyz[:, 2] <= z_max)
    )
    road_pts = xyz[roi_mask]

    if road_pts.shape[0] < 30:
        normal = torch.tensor([0.0, 0.0, 1.0], device=points_velo.device, dtype=points_velo.dtype)
        offset = torch.tensor(1.73, device=points_velo.device, dtype=points_velo.dtype)
        return normal, offset

    centroid = road_pts.mean(dim=0, keepdim=True)
    centered = road_pts - centroid
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0:
        normal = -normal

    offset = -torch.dot(normal, centroid.squeeze(0))
    return normal, offset


class RoadCoplanarityPredicate(nn.Module):
    """
    Heavy-tailed Cauchy fuzzy truth predicate: 1 / (1 + (rms_err / sigma)^2).
    Prevents vanishing gradients at large initial miscalibrations (up to 5 deg).
    """

    def __init__(self, sigma_m: float = 0.35) -> None:
        super().__init__()
        self.inv_sigma_sq = 1.0 / (sigma_m ** 2)

    def forward(
        self,
        cam_pts: torch.Tensor,
        K: torch.Tensor,
        plane_cam_n: torch.Tensor,
        plane_cam_d: torch.Tensor,
        img_h: int,
        img_w: int,
    ) -> torch.Tensor:
        z = cam_pts[:, 2]
        valid = z > 1.0
        pts_v = cam_pts[valid]
        z_v = z[valid]

        if pts_v.shape[0] == 0:
            return torch.tensor(0.5, device=cam_pts.device, dtype=cam_pts.dtype)

        uv = (K @ pts_v.T).T
        u = uv[:, 0] / z_v
        v = uv[:, 1] / z_v

        road_2d_mask = (
            (u >= 0.15 * img_w)
            & (u <= 0.85 * img_w)
            & (v >= 0.55 * img_h)
            & (v < img_h)
        )
        road_3d_pts = pts_v[road_2d_mask]

        if road_3d_pts.shape[0] < 20:
            return torch.tensor(0.5, device=cam_pts.device, dtype=cam_pts.dtype)

        residuals = road_3d_pts @ plane_cam_n + plane_cam_d
        mean_sq_err = (residuals ** 2).mean()
        return 1.0 / (1.0 + mean_sq_err * self.inv_sigma_sq)


class EdgeAlignmentPredicate(nn.Module):
    def __init__(self, depth_jump_thresh: float = 0.6) -> None:
        super().__init__()
        self.depth_jump_thresh = depth_jump_thresh

    def forward(
        self,
        cam_pts: torch.Tensor,
        K: torch.Tensor,
        rgb_grad_mag: torch.Tensor,
    ) -> torch.Tensor:
        _, _, H, W = rgb_grad_mag.shape
        ranges = torch.linalg.norm(cam_pts, dim=-1)
        range_diff = torch.abs(ranges[1:] - ranges[:-1])
        edge_3d_mask = (range_diff > self.depth_jump_thresh) & (cam_pts[1:, 2] > 1.5)

        edge_pts = cam_pts[1:][edge_3d_mask]
        if edge_pts.shape[0] < 10:
            return torch.tensor(0.5, device=cam_pts.device, dtype=cam_pts.dtype)

        z = edge_pts[:, 2]
        uv = (K @ edge_pts.T).T
        u = uv[:, 0] / z
        v = uv[:, 1] / z

        in_bounds = (u >= 0.0) & (u <= W - 1.0) & (v >= 0.0) & (v <= H - 1.0)
        u, v = u[in_bounds], v[in_bounds]
        if u.shape[0] < 10:
            return torch.tensor(0.5, device=cam_pts.device, dtype=cam_pts.dtype)

        u_norm = 2.0 * (u / (W - 1.0)) - 1.0
        v_norm = 2.0 * (v / (H - 1.0)) - 1.0
        grid = torch.stack([u_norm, v_norm], dim=-1).view(1, 1, -1, 2)

        sampled_grads = F.grid_sample(
            rgb_grad_mag, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        return torch.clamp(sampled_grads.mean() * 2.5, min=0.05, max=1.0)


class NeuroSymbolicCalibLoss(nn.Module):
    def __init__(
        self,
        rot_weight: float = 10.0,
        trans_weight: float = 1.0,
        symbolic_weight: float = 0.5,
        p_norm: int = 2,
    ) -> None:
        super().__init__()
        self.rot_weight = rot_weight
        self.trans_weight = trans_weight
        self.symbolic_weight = symbolic_weight

        self.coplanarity_pred = ltn.Predicate(RoadCoplanarityPredicate(sigma_m=0.35))
        self.edge_align_pred = ltn.Predicate(EdgeAlignmentPredicate(depth_jump_thresh=0.6))
        self.SatAgg = ltn.fuzzy_ops.SatAgg(agg_op=ltn.fuzzy_ops.AggregPMeanError(p=p_norm))

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _compute_rgb_grad_mag(self, rgb: torch.Tensor) -> torch.Tensor:
        gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        # Larger 11x11 smoothing kernel widens edge gradient basin of attraction
        gray_smooth = F.avg_pool2d(gray, kernel_size=11, stride=1, padding=5)
        gx = F.conv2d(gray_smooth, self.sobel_x, padding=1)
        gy = F.conv2d(gray_smooth, self.sobel_y, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        max_val = mag.amax(dim=(2, 3), keepdim=True).clamp(min=1e-4)
        return mag / max_val

    def forward(
        self,
        xi_pred: torch.Tensor,
        xi_gt: torch.Tensor,
        rgb: Optional[torch.Tensor] = None,
        points_list: Optional[list] = None,
        T_init: Optional[torch.Tensor] = None,
        K: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_trans = F.smooth_l1_loss(xi_pred[:, :3], xi_gt[:, :3], beta=0.05)
        loss_rot = F.smooth_l1_loss(xi_pred[:, 3:], xi_gt[:, 3:], beta=0.02)
        sup_loss = self.trans_weight * loss_trans + self.rot_weight * loss_rot

        metrics = {
            "loss_trans": float(loss_trans.detach()),
            "loss_rot": float(loss_rot.detach()),
            "sat_coplanar": 0.0,
            "sat_edge": 0.0,
            "sat_total": 0.0,
        }

        if self.symbolic_weight <= 0.0 or rgb is None or points_list is None:
            metrics["loss_total"] = float(sup_loss.detach())
            return sup_loss, metrics

        T_corr = batch_exp_se3(-xi_pred)
        T_pred = torch.bmm(T_corr, T_init)

        grad_mags = self._compute_rgb_grad_mag(rgb)
        _, _, H, W = rgb.shape

        axiom_truths = []
        coplanar_vals = []
        edge_vals = []

        for b in range(xi_pred.shape[0]):
            pts_velo = points_list[b]
            step = max(1, pts_velo.shape[0] // 16384)
            pts_sub = pts_velo[::step]

            n_velo, d_velo = estimate_road_plane_svd(pts_sub)
            R_pred = T_pred[b, :3, :3]
            t_pred = T_pred[b, :3, 3]
            n_cam = R_pred @ n_velo
            d_cam = d_velo - torch.dot(n_cam, t_pred)

            cam_pts = (R_pred @ pts_sub[:, :3].T).T + t_pred

            sat_plane = self.coplanarity_pred.model(cam_pts, K[b], n_cam, d_cam, H, W)
            sat_edge = self.edge_align_pred.model(cam_pts, K[b], grad_mags[b : b + 1])

            # Pass both predicates directly into SatAgg (avoids Product t-norm underflow)
            axiom_truths.append(ltn.LTNObject(sat_plane, []))
            axiom_truths.append(ltn.LTNObject(sat_edge, []))
            coplanar_vals.append(sat_plane.detach())
            edge_vals.append(sat_edge.detach())

        global_sat = self.SatAgg(*axiom_truths)
        sym_loss = 1.0 - global_sat
        total_loss = sup_loss + self.symbolic_weight * sym_loss

        metrics["sat_coplanar"] = float(torch.stack(coplanar_vals).mean())
        metrics["sat_edge"] = float(torch.stack(edge_vals).mean())
        metrics["sat_total"] = float(global_sat.detach())
        metrics["loss_total"] = float(total_loss.detach())

        return total_loss, metrics
