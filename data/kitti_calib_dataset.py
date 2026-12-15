import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """Convert a 3D vector into a 3x3 skew-symmetric matrix [v]_x."""
    vx, vy, vz = v
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def exp_se3(xi: np.ndarray) -> np.ndarray:
    """
    Exact exponential map from Lie algebra se(3) to Lie group SE(3).
    
    Args:
        xi: 6D twist vector [rho (3,), phi (3,)] where rho is translation
            and phi is axis-angle rotation (in radians).
    
    Returns:
        4x4 rigid transformation matrix T in SE(3).
    """
    rho = xi[:3].astype(np.float64)
    phi = xi[3:].astype(np.float64)
    theta = np.linalg.norm(phi)

    T = np.eye(4, dtype=np.float64)
    if theta < 1e-8:
        # Small angle approximation
        T[:3, :3] = np.eye(3) + skew_symmetric(phi)
        T[:3, 3] = rho
    else:
        # Rodrigues' formula for rotation
        phi_hat = skew_symmetric(phi)
        R = (
            np.eye(3)
            + (np.sin(theta) / theta) * phi_hat
            + ((1 - np.cos(theta)) / (theta**2)) * (phi_hat @ phi_hat)
        )
        T[:3, :3] = R

        # Translation part: V @ rho where V = (I - exp(phi_hat)) @ phi_hat + phi*phi^T / theta^2
        V = (
            np.eye(3)
            + ((1 - np.cos(theta)) / (theta**2)) * phi_hat
            + ((theta - np.sin(theta)) / (theta**3)) * (phi_hat @ phi_hat)
        )
        T[:3, 3] = V @ rho

    return T


def parse_kitti_calib(calib_path: str) -> Dict[str, np.ndarray]:
    """
    Parse KITTI Odometry calib.txt file.
    
    Returns:
        Camera intrinsic matrix K (3x3) for cam2 and extrinsic Tr (4x4)
        transforming points from Velodyne frame to cam0, combined with cam2 rectification.
    """
    raw_calib: Dict[str, np.ndarray] = {}
    with open(calib_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            raw_calib[key.strip()] = np.fromstring(val, sep=" ", dtype=np.float64)

    # P2 is 3x4 projection matrix for left color camera (cam2)
    P2 = raw_calib["P2"].reshape(3, 4)
    K = P2[:3, :3].copy()

    # Baseline offset in P2: P2 = K @ [I | t_cam2]
    t_cam2 = np.linalg.inv(K) @ P2[:, 3]
    T_cam2_cam0 = np.eye(4, dtype=np.float64)
    T_cam2_cam0[:3, 3] = t_cam2

    # Tr transforms Velodyne coordinates -> rectified cam0 coordinates
    Tr = np.eye(4, dtype=np.float64)
    Tr[:3, :4] = raw_calib["Tr"].reshape(3, 4)

    # Full ground-truth transformation from Velodyne to cam2
    T_cam2_velo = T_cam2_cam0 @ Tr

    return {
        "K": K.astype(np.float32),
        "P2": P2.astype(np.float32),
        "T_cam_velo": T_cam2_velo.astype(np.float32),
    }


def project_lidar_to_depth_map(
    points: np.ndarray,
    T_cam_velo: np.ndarray,
    K: np.ndarray,
    img_h: int,
    img_w: int,
) -> np.ndarray:
    """
    CPU NumPy reference Z-buffered projection of 3D LiDAR points to 2D image plane.
    Used for dataloading & unit-testing against the custom C++/CUDA kernel.
    
    Args:
        points: (N, 4) float32 array [x, y, z, reflectance]
        T_cam_velo: (4, 4) extrinsic transformation matrix
        K: (3, 3) camera intrinsic matrix
    
    Returns:
        (2, img_h, img_w) float32 tensor: channel 0 = sparse depth (m), channel 1 = intensity
    """
    xyz = points[:, :3]
    intensity = points[:, 3]

    # Transform to camera coordinate frame
    xyz_h = np.hstack([xyz, np.ones((xyz.shape[0], 1), dtype=np.float32)])
    cam_pts = (T_cam_velo @ xyz_h.T).T[:, :3]

    # Filter points behind the camera
    z = cam_pts[:, 2]
    valid_z = z > 0.5
    cam_pts = cam_pts[valid_z]
    intensity = intensity[valid_z]
    z = z[valid_z]

    # Perspective projection: u = fx * X / Z + cx, v = fy * Y / Z + cy
    uv = (K @ cam_pts.T).T
    u = np.round(uv[:, 0] / z).astype(np.int32)
    v = np.round(uv[:, 1] / z).astype(np.int32)

    in_bounds = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    u = u[in_bounds]
    v = v[in_bounds]
    z = z[in_bounds]
    intensity = intensity[in_bounds]

    # Sort by depth descending so closer points overwrite farther points (Z-buffer)
    order = np.argsort(-z)
    u, v, z, intensity = u[order], v[order], z[order], intensity[order]

    depth_intensity_map = np.zeros((2, img_h, img_w), dtype=np.float32)
    depth_intensity_map[0, v, u] = z
    depth_intensity_map[1, v, u] = intensity

    return depth_intensity_map


class KITTICalibDataset(Dataset):
    """
    KITTI Odometry dataset for self-supervised / neuro-symbolic LiDAR-Camera calibration.
    Applies controlled SE(3) perturbations to simulate extrinsic drift on urban & highway scenes.
    """

    def __init__(
        self,
        root_dir: str,
        sequences: List[str],
        max_rot_deg: float = 5.0,
        max_trans_m: float = 0.5,
        img_size: Tuple[int, int] = (384, 1280),
        deterministic_eval: bool = False,
        seed: int = 42,
        project_on_cpu: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.sequences = sequences
        self.max_rot_rad = np.deg2rad(max_rot_deg)
        self.max_trans_m = max_trans_m
        self.target_h, self.target_w = img_size
        self.deterministic_eval = deterministic_eval
        self.seed = seed
        self.project_on_cpu = project_on_cpu

        self.samples: List[Dict] = []
        self.calib_cache: Dict[str, Dict[str, np.ndarray]] = {}

        for seq in self.sequences:
            seq_dir = self.root_dir / "dataset" / "sequences" / seq
            calib_file = seq_dir / "calib.txt"
            if not calib_file.exists():
                raise FileNotFoundError(f"Missing calibration file: {calib_file}")

            self.calib_cache[seq] = parse_kitti_calib(calib_file)

            img_dir = seq_dir / "image_2"
            velo_dir = seq_dir / "velodyne"
            img_files = sorted(img_dir.glob("*.png"))

            for img_path in img_files:
                velo_path = velo_dir / f"{img_path.stem}.bin"
                if velo_path.exists():
                    self.samples.append(
                        {
                            "seq": seq,
                            "frame_id": img_path.stem,
                            "img_path": img_path,
                            "velo_path": velo_path,
                        }
                    )

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid image/velodyne pairs found in {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def _sample_perturbation(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sample a 6-DoF twist xi = [rho_x, rho_y, rho_z, phi_x, phi_y, phi_z]
        and return both the twist vector and its SE(3) matrix T_err.
        """
        rng = (
            np.random.default_rng(self.seed + idx)
            if self.deterministic_eval
            else np.random.default_rng()
        )

        rho = rng.uniform(-self.max_trans_m, self.max_trans_m, size=3)
        phi = rng.uniform(-self.max_rot_rad, self.max_rot_rad, size=3)
        xi = np.concatenate([rho, phi]).astype(np.float32)

        T_err = exp_se3(xi).astype(np.float32)
        return xi, T_err

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        seq = sample["seq"]
        calib = self.calib_cache[seq]

        # Load and resize RGB image, adjusting camera intrinsics K accordingly
        with Image.open(sample["img_path"]) as img:
            orig_w, orig_h = img.size
            img_resized = img.resize((self.target_w, self.target_h), Image.BILINEAR)
            rgb = np.asarray(img_resized, dtype=np.float32) / 255.0  # (H, W, 3)

        scale_x = self.target_w / float(orig_w)
        scale_y = self.target_h / float(orig_h)
        K = calib["K"].copy()
        K[0][0] *= scale_x
        K[0][2] *= scale_x
        K[1][1] *= scale_y
        K[1][2] *= scale_y

        # Load raw Velodyne point cloud: (N, 4) -> [x, y, z, reflectance]
        points = np.fromfile(sample["velo_path"], dtype=np.float32).reshape(-1, 4)

        # Generate synthetic extrinsic calibration drift
        T_gt = calib["T_cam_velo"]
        xi_gt, T_err = self._sample_perturbation(idx)
        T_init = T_err @ T_gt  # Miscalibrated extrinsic matrix

        output: Dict[str, torch.Tensor] = {
            "rgb": torch.from_numpy(rgb.transpose(2, 0, 1)),  # (3, H, W)
            "K": torch.from_numpy(K),  # (3, 3)
            "T_gt": torch.from_numpy(T_gt),  # (4, 4)
            "T_init": torch.from_numpy(T_init),  # (4, 4)
            "xi_gt": torch.from_numpy(xi_gt),  # (6,) [tx, ty, tz, rx, ry, rz]
            "seq": seq,
            "frame_id": sample["frame_id"],
        }

        if self.project_on_cpu:
            # Project using miscalibrated T_init (network input)
            depth_init = project_lidar_to_depth_map(
                points, T_init, K, self.target_h, self.target_w
            )
            output["lidar_proj_init"] = torch.from_numpy(depth_init)  # (2, H, W)
        else:
            # Pass raw points for GPU/CUDA kernel projection in collate_fn or forward()
            output["points"] = torch.from_numpy(points)

        return output


if __name__ == "__main__":
    # Quick sanity check with synthetic data if KITTI is not yet downloaded
    print("Testing SE(3) exponential map & projection pipeline...")
    xi_test = np.array(
        [0.15, -0.10, 0.25, np.deg2rad(2.0), np.deg2rad(-3.0), np.deg2rad(1.5)],
        dtype=np.float32,
    )
    T_test = exp_se3(xi_test)
    assert np.allclose(
        T_test[:3, :3] @ T_test[:3, :3].T, np.eye(3), atol=1e-6
    ), "Rotation matrix not orthogonal!"

    dummy_pts = np.random.uniform(
        [5.0, -10.0, -2.0, 0.0], [50.0, 10.0, 2.0, 1.0], size=(60000, 4)
    ).astype(np.float32)
    dummy_K = np.array(
        [[721.5, 0.0, 640.0], [0.0, 721.5, 192.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    proj = project_lidar_to_depth_map(dummy_pts, T_test, dummy_K, 384, 1280)
    print(
        f"Sanity check passed! Projected depth map shape: {proj.shape}, "
        f"non-zero pixels: {(proj[0] > 0).sum()}"
    )

