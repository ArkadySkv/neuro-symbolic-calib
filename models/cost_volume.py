from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import LiDARFeatureExtractor, RGBFeatureExtractor


class CostVolume2D(nn.Module):
    """
    Computes local cross-modal cosine correlation volume within a [-d, +d]
    pixel displacement window between RGB and LiDAR feature maps.
    """

    def __init__(self, max_disp: int = 4) -> None:
        super().__init__()
        self.max_disp = max_disp
        self.pad = nn.ZeroPad2d(max_disp)

    def forward(self, feat_rgb: torch.Tensor, feat_lidar: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_rgb: (B, C, H, W)
            feat_lidar: (B, C, H, W)
        Returns:
            cost_vol: (B, (2*max_disp + 1)^2, H, W)
        """
        B, C, H, W = feat_rgb.shape
        rgb_norm = F.normalize(feat_rgb, p=2, dim=1)
        lidar_norm = F.normalize(feat_lidar, p=2, dim=1)

        lidar_padded = self.pad(lidar_norm)
        corrs = []
        window = 2 * self.max_disp + 1

        for dy in range(window):
            for dx in range(window):
                shifted = lidar_padded[:, :, dy : dy + H, dx : dx + W]
                # Channel-wise inner product -> cosine similarity at offset (dx, dy)
                corr = (rgb_norm * shifted).sum(dim=1, keepdim=True)
                corrs.append(corr)

        return torch.cat(corrs, dim=1)


class SE3CalibrationNet(nn.Module):
    """
    Multi-scale Cost-Volume Network predicting extrinsic calibration drift
    twist vector xi_hat = [rho_x, rho_y, rho_z, phi_x, phi_y, phi_z] in se(3).
    """

    def __init__(
        self,
        feat_dim: int = 128,
        max_disp: int = 4,
        pretrained_rgb: bool = True,
    ) -> None:
        super().__init__()
        self.rgb_encoder = RGBFeatureExtractor(pretrained=pretrained_rgb, out_dim=feat_dim)
        self.lidar_encoder = LiDARFeatureExtractor(in_ch=2, out_dim=feat_dim)
        self.cost_vol = CostVolume2D(max_disp=max_disp)

        corr_ch = (2 * max_disp + 1) ** 2  # 81 channels for max_disp=4

        # Compress and fuse cost volumes across 1/32, 1/16, and 1/8 scales
        self.fuse_32 = nn.Sequential(
            nn.Conv2d(corr_ch, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.fuse_16 = nn.Sequential(
            nn.Conv2d(corr_ch + 64, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.fuse_8 = nn.Sequential(
            nn.Conv2d(corr_ch + 64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 256),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Decoupled regression heads for translation (rho) and axis-angle rotation (phi)
        self.shared_fc = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(p=0.1),
        )
        self.trans_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(64, 3),  # [rho_x, rho_y, rho_z] in meters
        )
        self.rot_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(64, 3),  # [phi_x, phi_y, phi_z] in radians
        )

    def forward(
        self, rgb: torch.Tensor, lidar_proj: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            rgb: (B, 3, H, W) normalized in [0, 1]
            lidar_proj: (B, 2, H, W) [depth_m, intensity]
        Returns:
            xi_pred: (B, 6) predicted se(3) twist vector [rho, phi]
            aux: dictionary of intermediate cost volumes for diagnostics/regularization
        """
        r8, r16, r32 = self.rgb_encoder(rgb)
        l8, l16, l32 = self.lidar_encoder(lidar_proj)

        cv32 = self.cost_vol(r32, l32)
        h32 = self.fuse_32(cv32)

        cv16 = self.cost_vol(r16, l16)
        h32_up = F.interpolate(h32, size=cv16.shape[-2:], mode="bilinear", align_corners=False)
        h16 = self.fuse_16(torch.cat([cv16, h32_up], dim=1))

        cv8 = self.cost_vol(r8, l8)
        h16_up = F.interpolate(h16, size=cv8.shape[-2:], mode="bilinear", align_corners=False)
        h8 = self.fuse_8(torch.cat([cv8, h16_up], dim=1))

        emb = self.pool(h8).flatten(1)
        shared = self.shared_fc(emb)

        rho_pred = self.trans_head(shared)
        phi_pred = self.rot_head(shared)
        xi_pred = torch.cat([rho_pred, phi_pred], dim=1)

        aux = {"cv32": cv32, "cv16": cv16, "cv8": cv8}
        return xi_pred, aux


if __name__ == "__main__":
    # Quick forward pass & VRAM check on RTX 4070 Ti
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SE3CalibrationNet(pretrained_rgb=False).to(device)
    dummy_rgb = torch.rand(4, 3, 384, 1280, device=device)
    dummy_lidar = torch.rand(4, 2, 384, 1280, device=device)

    xi_out, _ = model(dummy_rgb, dummy_lidar)
    print(f"Device: {device} | Output xi_pred shape: {xi_out.shape}")
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"Peak VRAM (Batch=4, 384x1280): {peak_mb:.1f} MB")
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import LiDARFeatureExtractor, RGBFeatureExtractor


class CostVolume2D(nn.Module):
    """
    Computes local cross-modal cosine correlation volume within a [-d, +d]
    pixel displacement window between RGB and LiDAR feature maps.
    """

    def __init__(self, max_disp: int = 4) -> None:
        super().__init__()
        self.max_disp = max_disp
        self.pad = nn.ZeroPad2d(max_disp)

    def forward(self, feat_rgb: torch.Tensor, feat_lidar: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat_rgb: (B, C, H, W)
            feat_lidar: (B, C, H, W)
        Returns:
            cost_vol: (B, (2*max_disp + 1)^2, H, W)
        """
        B, C, H, W = feat_rgb.shape
        rgb_norm = F.normalize(feat_rgb, p=2, dim=1)
        lidar_norm = F.normalize(feat_lidar, p=2, dim=1)

        lidar_padded = self.pad(lidar_norm)
        corrs = []
        window = 2 * self.max_disp + 1

        for dy in range(window):
            for dx in range(window):
                shifted = lidar_padded[:, :, dy : dy + H, dx : dx + W]
                # Channel-wise inner product -> cosine similarity at offset (dx, dy)
                corr = (rgb_norm * shifted).sum(dim=1, keepdim=True)
                corrs.append(corr)

        return torch.cat(corrs, dim=1)


class SE3CalibrationNet(nn.Module):
    """
    Multi-scale Cost-Volume Network predicting extrinsic calibration drift
    twist vector xi_hat = [rho_x, rho_y, rho_z, phi_x, phi_y, phi_z] in se(3).
    """

    def __init__(
        self,
        feat_dim: int = 128,
        max_disp: int = 4,
        pretrained_rgb: bool = True,
    ) -> None:
        super().__init__()
        self.rgb_encoder = RGBFeatureExtractor(pretrained=pretrained_rgb, out_dim=feat_dim)
        self.lidar_encoder = LiDARFeatureExtractor(in_ch=2, out_dim=feat_dim)
        self.cost_vol = CostVolume2D(max_disp=max_disp)

        corr_ch = (2 * max_disp + 1) ** 2  # 81 channels for max_disp=4

        # Compress and fuse cost volumes across 1/32, 1/16, and 1/8 scales
        self.fuse_32 = nn.Sequential(
            nn.Conv2d(corr_ch, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.fuse_16 = nn.Sequential(
            nn.Conv2d(corr_ch + 64, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.fuse_8 = nn.Sequential(
            nn.Conv2d(corr_ch + 64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 256),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Decoupled regression heads for translation (rho) and axis-angle rotation (phi)
        self.shared_fc = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(p=0.1),
        )
        self.trans_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(64, 3),  # [rho_x, rho_y, rho_z] in meters
        )
        self.rot_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(64, 3),  # [phi_x, phi_y, phi_z] in radians
        )

    def forward(
        self, rgb: torch.Tensor, lidar_proj: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            rgb: (B, 3, H, W) normalized in [0, 1]
            lidar_proj: (B, 2, H, W) [depth_m, intensity]
        Returns:
            xi_pred: (B, 6) predicted se(3) twist vector [rho, phi]
            aux: dictionary of intermediate cost volumes for diagnostics/regularization
        """
        r8, r16, r32 = self.rgb_encoder(rgb)
        l8, l16, l32 = self.lidar_encoder(lidar_proj)

        cv32 = self.cost_vol(r32, l32)
        h32 = self.fuse_32(cv32)

        cv16 = self.cost_vol(r16, l16)
        h32_up = F.interpolate(h32, size=cv16.shape[-2:], mode="bilinear", align_corners=False)
        h16 = self.fuse_16(torch.cat([cv16, h32_up], dim=1))

        cv8 = self.cost_vol(r8, l8)
        h16_up = F.interpolate(h16, size=cv8.shape[-2:], mode="bilinear", align_corners=False)
        h8 = self.fuse_8(torch.cat([cv8, h16_up], dim=1))

        emb = self.pool(h8).flatten(1)
        shared = self.shared_fc(emb)

        rho_pred = self.trans_head(shared)
        phi_pred = self.rot_head(shared)
        xi_pred = torch.cat([rho_pred, phi_pred], dim=1)

        aux = {"cv32": cv32, "cv16": cv16, "cv8": cv8}
        return xi_pred, aux


if __name__ == "__main__":
    # Quick forward pass & VRAM check on RTX 4070 Ti
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SE3CalibrationNet(pretrained_rgb=False).to(device)
    dummy_rgb = torch.rand(4, 3, 384, 1280, device=device)
    dummy_lidar = torch.rand(4, 2, 384, 1280, device=device)

    xi_out, _ = model(dummy_rgb, dummy_lidar)
    print(f"Device: {device} | Output xi_pred shape: {xi_out.shape}")
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"Peak VRAM (Batch=4, 384x1280): {peak_mb:.1f} MB")

