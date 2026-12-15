from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.symbolic_losses import batch_exp_se3, batch_skew_symmetric


def batch_log_se3(T: torch.Tensor) -> torch.Tensor:
    """
    Exact logarithmic map from Lie group SE(3) to Lie algebra se(3).
    Inverse of batch_exp_se3: returns twist xi = [rho (3), phi (3)].
    """
    B = T.shape[0]
    R = T[:, :3, :3]
    t = T[:, :3, 3]

    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    cos_theta = torch.clamp((trace - 1.0) * 0.5, min=-1.0 + 1e-6, max=1.0 - 1e-6)
    theta = torch.acos(cos_theta).unsqueeze(-1)
    theta_sq = theta * theta

    skew = 0.5 * (R - R.transpose(1, 2))
    vee = torch.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], dim=-1)

    small = theta < 1e-5
    safe_theta = torch.where(small, torch.ones_like(theta), theta)
    safe_sin = torch.where(small, torch.ones_like(theta), torch.sin(safe_theta))

    scale = torch.where(small, 1.0 + theta_sq / 6.0, safe_theta / safe_sin)
    phi = scale * vee

    K = batch_skew_symmetric(phi)
    K2 = torch.bmm(K, K)
    eye = torch.eye(3, device=T.device, dtype=T.dtype).unsqueeze(0).expand(B, -1, -1)

    half_theta = 0.5 * safe_theta
    cot_half = torch.cos(half_theta) / torch.where(
        small, torch.ones_like(theta), torch.sin(half_theta)
    )
    coef_k2 = torch.where(
        small,
        torch.full_like(theta, 1.0 / 12.0),
        (1.0 - half_theta * cot_half) / (safe_theta * safe_theta),
    ).unsqueeze(-1)

    V_inv = eye - 0.5 * K + coef_k2 * K2
    rho = torch.bmm(V_inv, t.unsqueeze(-1)).squeeze(-1)

    return torch.cat([rho, phi], dim=-1)


class LaplaceSE3GaussNewtonRefiner(nn.Module):
    """
    Analytical Damped Gauss-Newton / Levenberg-Marquardt MAP Optimizer on SE(3)
    with Armijo Backtracking Line Search and Bayesian Laplace Uncertainty Estimation.
    """

    def __init__(
        self,
        num_iters: int = 15,
        damping_init: float = 1e-3,
        cauchy_plane_sigma: float = 0.06,
        cauchy_edge_sigma: float = 0.25,
        edge_weight: float = 0.45,
        prior_trans_std: float = 0.60,
        prior_rot_std_deg: float = 5.0,
        eff_obs_gain: float = 250.0,
    ) -> None:
        super().__init__()
        self.num_iters = num_iters
        self.damping_init = damping_init
        self.cauchy_plane_sigma = cauchy_plane_sigma
        self.cauchy_edge_sigma = cauchy_edge_sigma
        self.edge_weight = edge_weight
        self.eff_obs_gain = eff_obs_gain

        prior_rot_std = torch.deg2rad(torch.tensor(prior_rot_std_deg))
        prior_var = torch.tensor(
            [prior_trans_std ** 2] * 3 + [float(prior_rot_std) ** 2] * 3,
            dtype=torch.float32,
        )
        self.register_buffer("prior_prec", torch.diag(1.0 / prior_var))

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    @torch.no_grad()
    def calibrate_camera_ground_prior(
        self,
        points_list: List[torch.Tensor],
        T_gt_list: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ground_cam_pts = []
        for pts, T_gt in zip(points_list, T_gt_list):
            xyz = pts[:, :3]
            mask = (
                (xyz[:, 0] >= 5.0)
                & (xyz[:, 0] <= 35.0)
                & (xyz[:, 1].abs() <= 5.0)
                & (xyz[:, 2] >= -2.2)
                & (xyz[:, 2] <= -1.3)
            )
            g_velo = xyz[mask]
            if g_velo.shape[0] > 50:
                g_cam = (T_gt[:3, :3] @ g_velo.T).T + T_gt[:3, 3]
                ground_cam_pts.append(g_cam)

        all_g = torch.cat(ground_cam_pts, dim=0)
        centroid = all_g.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(all_g - centroid, full_matrices=False)
        n_cam = vh[-1]
        if n_cam[1] > 0:
            n_cam = -n_cam
        d_cam = -torch.dot(n_cam, centroid.squeeze(0))
        return n_cam, d_cam

    def _compute_edge_cost_and_grad(
        self, rgb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        gray_blur = F.avg_pool2d(gray, kernel_size=9, stride=1, padding=4)
        gx = F.conv2d(gray_blur, self.sobel_x, padding=1)
        gy = F.conv2d(gray_blur, self.sobel_y, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        mag_norm = mag / mag.amax(dim=(2, 3), keepdim=True).clamp(min=1e-4)

        edge_field = (
            0.35 * mag_norm
            + 0.35 * F.avg_pool2d(mag_norm, kernel_size=15, stride=1, padding=7)
            + 0.30 * F.avg_pool2d(mag_norm, kernel_size=31, stride=1, padding=15)
        )
        edge_field = edge_field / edge_field.amax(dim=(2, 3), keepdim=True).clamp(
            min=1e-4
        )

        cost_map = 1.0 - edge_field
        dD_du = 0.5 * (
            F.pad(cost_map[:, :, :, 1:], (0, 1, 0, 0))
            - F.pad(cost_map[:, :, :, :-1], (1, 0, 0, 0))
        )
        dD_dv = 0.5 * (
            F.pad(cost_map[:, :, 1:, :], (0, 0, 0, 1))
            - F.pad(cost_map[:, :, :-1, :], (0, 0, 1, 0))
        )
        return cost_map, dD_du, dD_dv

    def _evaluate_map_system(
        self,
        pts_velo: torch.Tensor,
        T_curr: torch.Tensor,
        T_init: torch.Tensor,
        xi_nn: torch.Tensor,
        K: torch.Tensor,
        n_cam_gt: torch.Tensor,
        d_cam_gt: torch.Tensor,
        cost_map: torch.Tensor,
        dD_du: torch.Tensor,
        dD_dv: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        _, _, H, W = cost_map.shape
        R = T_curr[:3, :3]
        t = T_curr[:3, 3]
        xyz = pts_velo[:, :3]

        cam_pts = (R @ xyz.T).T + t
        X, Y, Z = cam_pts[:, 0], cam_pts[:, 1], cam_pts[:, 2]
        valid = Z > 1.5

        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        u = fx * (X / Z.clamp(min=0.1)) + cx
        v = fy * (Y / Z.clamp(min=0.1)) + cy

        road_mask = (
            valid
            & (u >= 0.12 * W)
            & (u <= 0.88 * W)
            & (v >= 0.52 * H)
            & (v < H)
            & (Z <= 45.0)
        )
        road_pts = cam_pts[road_mask]

        J_list = []
        r_list = []
        w_list = []
        loss_terms = []

        if road_pts.shape[0] >= 25:
            r_plane = road_pts @ n_cam_gt + d_cam_gt
            # Adaptive Cauchy scale: wider basin initially, tightens near convergence
            med_r = float(
                torch.median(torch.abs(r_plane)).clamp(
                    min=self.cauchy_plane_sigma, max=0.35
                )
            )
            s2_p = med_r ** 2
            w_plane = 1.0 / (1.0 + (r_plane ** 2) / s2_p)
            loss_plane = 0.5 * s2_p * torch.log1p((r_plane ** 2) / s2_p)

            cross_pn = torch.linalg.cross(
                road_pts, n_cam_gt.unsqueeze(0).expand_as(road_pts)
            )
            J_plane = torch.cat(
                [n_cam_gt.unsqueeze(0).expand_as(road_pts), cross_pn], dim=-1
            )

            J_list.append(J_plane)
            r_list.append(r_plane)
            w_list.append(w_plane)
            loss_terms.append(loss_plane)

        ranges = torch.linalg.norm(cam_pts, dim=-1)
        range_jump = torch.abs(ranges[1:] - ranges[:-1])
        edge_mask = (
            (range_jump > 0.55)
            & valid[1:]
            & (u[1:] >= 2.0)
            & (u[1:] <= W - 3.0)
            & (v[1:] >= 2.0)
            & (v[1:] <= H - 3.0)
            & (Z[1:] <= 65.0)
        )
        edge_pts = cam_pts[1:][edge_mask]
        u_e = u[1:][edge_mask]
        v_e = v[1:][edge_mask]

        if edge_pts.shape[0] >= 15:
            u_norm = 2.0 * (u_e / (W - 1.0)) - 1.0
            v_norm = 2.0 * (v_e / (H - 1.0)) - 1.0
            grid = torch.stack([u_norm, v_norm], dim=-1).view(1, 1, -1, 2)

            r_edge = F.grid_sample(cost_map, grid, align_corners=True).view(-1)
            gu = F.grid_sample(dD_du, grid, align_corners=True).view(-1)
            gv = F.grid_sample(dD_dv, grid, align_corners=True).view(-1)

            s2_e = self.cauchy_edge_sigma ** 2
            w_edge = self.edge_weight / (1.0 + (r_edge ** 2) / s2_e)
            loss_edge = (
                self.edge_weight * 0.5 * s2_e * torch.log1p((r_edge ** 2) / s2_e)
            )

            Xe, Ye, Ze = edge_pts[:, 0], edge_pts[:, 1], edge_pts[:, 2]
            inv_Z = 1.0 / Ze
            inv_Z2 = inv_Z * inv_Z

            gx_cam = gu * fx * inv_Z
            gy_cam = gv * fy * inv_Z
            gz_cam = -(gu * fx * Xe + gv * fy * Ye) * inv_Z2
            g_cam = torch.stack([gx_cam, gy_cam, gz_cam], dim=-1)

            cross_pg = torch.linalg.cross(edge_pts, g_cam)
            J_edge = torch.cat([g_cam, cross_pg], dim=-1)

            J_list.append(J_edge)
            r_list.append(r_edge)
            w_list.append(w_edge)
            loss_terms.append(loss_edge)

        T_rel = torch.bmm(
            T_init.unsqueeze(0), torch.linalg.inv(T_curr).unsqueeze(0)
        )
        xi_curr = batch_log_se3(T_rel).squeeze(0)
        delta_prior = xi_curr - xi_nn
        prior_grad = self.prior_prec @ delta_prior
        prior_cost = 0.5 * torch.dot(delta_prior, prior_grad)

        if len(J_list) == 0:
            H_empty = torch.zeros(
                (6, 6), device=pts_velo.device, dtype=pts_velo.dtype
            )
            return H_empty, prior_grad, float(prior_cost)

        J = torch.cat(J_list, dim=0)
        r = torch.cat(r_list, dim=0)
        w = torch.cat(w_list, dim=0)
        all_losses = torch.cat(loss_terms, dim=0)

        M = float(J.shape[0])
        scale = self.eff_obs_gain / M
        Jw = J * w.unsqueeze(-1)
        H_ggn = (Jw.T @ J) * scale
        g_data = (Jw.T @ r) * scale

        g_total = g_data + prior_grad
        cost_total = float(all_losses.mean() * self.eff_obs_gain + prior_cost)
        return H_ggn, g_total, cost_total

    @torch.no_grad()
    def refine_single_frame(
        self,
        pts_velo: torch.Tensor,
        T_init: torch.Tensor,
        xi_nn: torch.Tensor,
        K: torch.Tensor,
        rgb: torch.Tensor,
        n_cam_gt: torch.Tensor,
        d_cam_gt: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        T_curr = torch.bmm(
            batch_exp_se3(-xi_nn.unsqueeze(0)), T_init.unsqueeze(0)
        ).squeeze(0)
        cost_map, dD_du, dD_dv = self._compute_edge_cost_and_grad(rgb.unsqueeze(0))

        step = max(1, pts_velo.shape[0] // 16000)
        pts_sub = pts_velo[::step]

        damping = self.damping_init
        eye6 = torch.eye(6, device=pts_velo.device, dtype=pts_velo.dtype)
        c1_armijo = 1e-4

        H_ggn, g_total, curr_cost = self._evaluate_map_system(
            pts_sub, T_curr, T_init, xi_nn, K,
            n_cam_gt, d_cam_gt, cost_map, dD_du, dD_dv,
        )

        for _ in range(self.num_iters):
            H_reg = H_ggn + self.prior_prec + damping * (
                torch.diag(torch.diag(H_ggn)) + 1e-3 * eye6
            )
            try:
                delta_xi = -torch.linalg.solve(H_reg, g_total)
            except RuntimeError:
                damping *= 10.0
                continue

            delta_xi[:3] = torch.clamp(delta_xi[:3], -0.25, 0.25)
            delta_xi[3:] = torch.clamp(delta_xi[3:], -0.08, 0.08)

            dir_deriv = float(torch.dot(g_total, delta_xi))
            if dir_deriv >= 0.0:
                damping *= 5.0
                continue

            alpha = 1.0
            accepted = False
            for _ in range(5):
                step_xi = alpha * delta_xi
                T_cand = torch.bmm(
                    batch_exp_se3(step_xi.unsqueeze(0)), T_curr.unsqueeze(0)
                ).squeeze(0)

                H_new, g_new, new_cost = self._evaluate_map_system(
                    pts_sub, T_cand, T_init, xi_nn, K,
                    n_cam_gt, d_cam_gt, cost_map, dD_du, dD_dv,
                )

                if new_cost <= curr_cost + c1_armijo * alpha * dir_deriv:
                    T_curr = T_cand
                    H_ggn, g_total, curr_cost = H_new, g_new, new_cost
                    damping = max(1e-5, damping * 0.5)
                    accepted = True
                    break

                alpha *= 0.5

            if not accepted:
                damping = min(10.0, damping * 5.0)
                if damping >= 10.0:
                    break

        lambda_post = H_ggn + self.prior_prec
        eigvals = torch.linalg.eigvalsh(H_ggn)

        T_rel = torch.bmm(
            T_init.unsqueeze(0), torch.linalg.inv(T_curr).unsqueeze(0)
        )
        xi_refined = batch_log_se3(T_rel).squeeze(0)

        return {
            "T_refined": T_curr,
            "xi_refined": xi_refined,
            "lambda_post": lambda_post,
            "eigvals": eigvals,
        }


class BellmanRTSSmootherSE3:
    """
    Invariant Rauch-Tung-Striebel (RTS) / Bellman Dynamic Programming Trajectory Smoother
    operating directly on the physical extrinsic calibration manifold T_{cam<-velo} in SE(3).
    """

    def __init__(
        self,
        process_trans_std: float = 0.005,
        process_rot_std_deg: float = 0.05,
    ) -> None:
        rot_rad = float(torch.deg2rad(torch.tensor(process_rot_std_deg)))
        q_diag = torch.tensor(
            [process_trans_std ** 2] * 3 + [rot_rad ** 2] * 3,
            dtype=torch.float32,
        )
        self.Q = torch.diag(q_diag)

    @torch.no_grad()
    def smooth_extrinsics(
        self,
        T_obs_seq: torch.Tensor,
        lambda_obs_seq: torch.Tensor,
        T_init_seq: torch.Tensor,
    ) -> torch.Tensor:
        """
        Smooth physical extrinsic matrices T_obs_seq (T, 4, 4) around reference
        T_ref = T_obs_seq[0], then map back to decalibration twists
        xi_smooth_k = log(T_init_k * T_smooth_k^{-1})^v.
        """
        T_len = T_obs_seq.shape[0]
        device = T_obs_seq.device
        dtype = T_obs_seq.dtype
        Q = self.Q.to(device=device, dtype=dtype)
        eye6 = torch.eye(6, device=device, dtype=dtype)

        # Left-invariant extrinsic perturbation relative to anchor T_ref
        T_ref = T_obs_seq[0:1].expand(T_len, -1, -1)
        T_err = torch.bmm(T_obs_seq, torch.linalg.inv(T_ref))
        zeta_obs = batch_log_se3(T_err)  # (T_len, 6)

        zeta_filt = torch.zeros_like(zeta_obs)
        P_filt = torch.zeros((T_len, 6, 6), device=device, dtype=dtype)
        P_pred = torch.zeros((T_len, 6, 6), device=device, dtype=dtype)

        for k in range(T_len):
            Lam_k = lambda_obs_seq[k]
            Sigma_obs_k = torch.linalg.inv(Lam_k + 1e-6 * eye6)

            if k == 0:
                z_p = zeta_obs[0]
                P_p = Sigma_obs_k
            else:
                z_p = zeta_filt[k - 1]
                P_p = P_filt[k - 1] + Q

            P_pred[k] = P_p
            P_p_inv = torch.linalg.inv(P_p + 1e-6 * eye6)
            P_post = torch.linalg.inv(P_p_inv + Lam_k + 1e-6 * eye6)
            K_gain = P_post @ Lam_k

            zeta_filt[k] = z_p + K_gain @ (zeta_obs[k] - z_p)
            P_filt[k] = P_post

        zeta_smooth = zeta_filt.clone()
        for k in range(T_len - 2, -1, -1):
            C_k = P_filt[k] @ torch.linalg.inv(P_pred[k + 1] + 1e-6 * eye6)
            zeta_smooth[k] = zeta_filt[k] + C_k @ (
                zeta_smooth[k + 1] - zeta_filt[k]
            )

        T_smooth = torch.bmm(batch_exp_se3(zeta_smooth), T_ref)
        T_rel_smooth = torch.bmm(T_init_seq, torch.linalg.inv(T_smooth))
        return batch_log_se3(T_rel_smooth)
