"""ResNet-50 + ASPP U-Net architecture and class definitions."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

INPUT_SIZE: int = 512
NUM_CLASSES: int = 4

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Mapping used during training: 0=Background, 1=Person, 2=Car, 3=Motorbike
CLASS_NAMES: dict[int, str] = {
    0: "Background",
    1: "Person",
    2: "Car",
    3: "Motorbike",
}

FOREGROUND_CLASS_IDS: list[int] = [1, 2, 3]


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling bottleneck."""

    def __init__(
        self,
        in_channels: int = 2048,
        out_channels: int = 512,
        branch_channels: int = 256,
        dilations: tuple[int, ...] = (2, 4, 6),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.atrous_branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        branch_channels,
                        kernel_size=3,
                        padding=d,
                        dilation=d,
                        bias=False,
                    ),
                    nn.BatchNorm2d(branch_channels),
                    nn.ReLU(inplace=True),
                )
                for d in dilations
            ]
        )
        self.gap_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        total_channels = branch_channels * (2 + len(dilations))
        self.project = nn.Sequential(
            nn.Conv2d(total_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial_size = x.shape[2:]
        feats = [self.branch1(x)]
        for branch in self.atrous_branches:
            feats.append(branch(x))
        gap = F.interpolate(
            self.gap_branch(x), size=spatial_size, mode="bilinear", align_corners=False
        )
        feats.append(gap)
        return self.project(torch.cat(feats, dim=1))


class ResNet50ASPPUNet(nn.Module):
    """Pretrained ResNet-50 encoder + ASPP bottleneck + bilinear U-Net decoder.

    Layer names match ``best_resnet50_aspp_unet.pth``.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.aspp = ASPP(
            in_channels=2048,
            out_channels=512,
            branch_channels=256,
            dilations=(2, 4, 6),
            dropout=0.1,
        )

        self.dec4 = DoubleConv(512 + 1024, 256)
        self.dec3 = DoubleConv(256 + 512, 128)
        self.dec2 = DoubleConv(128 + 256, 64)
        self.dec1 = DoubleConv(64 + 64, 64)
        self.dec0 = DoubleConv(64, 32)
        self.final = nn.Conv2d(32, num_classes, kernel_size=1)

    def _upsample_cat(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        e1 = self.layer1(self.pool(s0))
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)

        b = self.aspp(e4)

        d4 = self.dec4(self._upsample_cat(b, e3))
        d3 = self.dec3(self._upsample_cat(d4, e2))
        d2 = self.dec2(self._upsample_cat(d3, e1))
        d1 = self.dec1(self._upsample_cat(d2, s0))
        d0 = self.dec0(F.interpolate(d1, scale_factor=2, mode="bilinear", align_corners=False))
        return self.final(d0)
