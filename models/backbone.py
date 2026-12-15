from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class SparseConvBlock(nn.Module):
    """
    Sparsity-aware convolutional block for sparse LiDAR depth/intensity maps.
    Normalizes features by valid mask density so zero-padded empty pixels do not
    dilute activations on long-range highway scans.
    """

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.mask_pool = nn.MaxPool2d(kernel_size, stride=stride, padding=padding)
        self.norm = nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.conv(x * mask)
        next_mask = self.mask_pool(mask)
        feat = self.act(self.norm(feat)) * next_mask
        return feat, next_mask


class ResidualBlock(nn.Module):
    """Standard 2-layer residual block with GroupNorm for stable small-batch training."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)

        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(min(8, out_ch), out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class RGBFeatureExtractor(nn.Module):
    """
    Pretrained ResNet-18 feature pyramid extracting 1/8, 1/16, and 1/32
    multi-scale representations from RGB frames.
    """

    def __init__(self, pretrained: bool = True, out_dim: int = 128) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        base = resnet18(weights=weights)

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)  # 1/4
        self.layer1 = base.layer1  # 1/4, 64 ch
        self.layer2 = base.layer2  # 1/8, 128 ch
        self.layer3 = base.layer3  # 1/16, 256 ch
        self.layer4 = base.layer4  # 1/32, 512 ch

        # Lateral 1x1 projections to unified channel dimension
        self.proj_8 = nn.Conv2d(128, out_dim, kernel_size=1)
        self.proj_16 = nn.Conv2d(256, out_dim, kernel_size=1)
        self.proj_32 = nn.Conv2d(512, out_dim, kernel_size=1)

        # Standard ImageNet normalization buffers
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = (rgb - self.mean) / self.std
        x = self.stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)  # 1/8
        c3 = self.layer3(c2)  # 1/16
        c4 = self.layer4(c3)  # 1/32

        return self.proj_8(c2), self.proj_16(c3), self.proj_32(c4)


class LiDARFeatureExtractor(nn.Module):
    """
    Sparse-to-dense pyramid encoder for projected LiDAR (depth, intensity) maps.
    Outputs aligned feature maps at 1/8, 1/16, and 1/32 spatial resolutions.
    """

    def __init__(self, in_ch: int = 2, out_dim: int = 128) -> None:
        super().__init__()
        self.sparse_stem1 = SparseConvBlock(in_ch, 32, kernel_size=5, stride=2)  # 1/2
        self.sparse_stem2 = SparseConvBlock(32, 64, kernel_size=3, stride=2)    # 1/4

        self.stage_8 = ResidualBlock(64, out_dim, stride=2)     # 1/8
        self.stage_16 = ResidualBlock(out_dim, out_dim, stride=2)  # 1/16
        self.stage_32 = ResidualBlock(out_dim, out_dim, stride=2)  # 1/32

    def forward(self, lidar_proj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Valid pixel mask where projected depth > 0
        valid_mask = (lidar_proj[:, 0:1, :, :] > 0.0).float()

        # Log-scale depth for numerical stability across 1m - 120m range
        depth_log = torch.log1p(lidar_proj[:, 0:1, :, :]) * valid_mask
        intensity = lidar_proj[:, 1:2, :, :] * valid_mask
        x = torch.cat([depth_log, intensity], dim=1)

        x, m = self.sparse_stem1(x, valid_mask)
        x, _ = self.sparse_stem2(x, m)

        f8 = self.stage_8(x)
        f16 = self.stage_16(f8)
        f32 = self.stage_32(f16)
        return f8, f16, f32

