"""Exact ResNet50-ASPP-UNet (and legacy ResNet34-UNet) architecture and class definitions from UNET.ipynb."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, ResNet50_Weights, resnet34, resnet50

INPUT_SIZE: int = 512
NUM_CLASSES: int = 4

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Exact mapping used during training in UNET.ipynb:
#   0 -> Background
#   1 -> Person    (VOC id 15)
#   2 -> Car       (VOC id 7)
#   3 -> Motorbike (VOC id 14)
CLASS_NAMES: dict[int, str] = {
    0: "Background",
    1: "Person",
    2: "Car",
    3: "Motorbike",
}

CLASS_NAMES_WITH_BG: list[str] = ["Background", "Person", "Car", "Motorbike"]
FOREGROUND_CLASS_IDS: list[int] = [1, 2, 3]

# High-contrast, polished palette aligned with the dark navy / cyan UI
CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (10, 16, 30),      # Background (deep slate navy)
    1: (244, 63, 94),     # Person (rose / crimson)
    2: (56, 189, 248),    # Car (electric cyan)
    3: (52, 211, 153),    # Motorbike (emerald)
}

CLASS_HEX: dict[int, str] = {
    0: "#0A101E",
    1: "#F43F5E",
    2: "#38BDF8",
    3: "#34D399",
}

VALIDATION_METRICS: dict[str, object] = {
    "fg_miou": 0.8732,
    "fg_dice": 0.9322,
    "four_class_miou": 0.8979,
    "pixel_accuracy": 0.9753,
    "per_class": {
        "Background": {"iou": 0.9722, "dice": 0.9859},
        "Person": {"iou": 0.8838, "dice": 0.9383},
        "Car": {"iou": 0.8884, "dice": 0.9409},
        "Motorbike": {"iou": 0.8475, "dice": 0.9174},
    },
    "tta": {
        "fg_miou": 0.8787,
        "fg_dice": 0.9354,
        "four_class_miou": 0.9023,
        "pixel_accuracy": 0.9761,
        "per_class": {
            "Background": {"iou": 0.9729, "dice": 0.9862},
            "Person": {"iou": 0.8863, "dice": 0.9397},
            "Car": {"iou": 0.8965, "dice": 0.9454},
            "Motorbike": {"iou": 0.8534, "dice": 0.9209},
        },
    },
    "best_epoch": 35,
    "total_epochs": 45,
    "val_images": 545,
}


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


class ResNet34UNet(nn.Module):
    """Pretrained ResNet34 encoder with a custom 5-stage U-Net decoder.

    Mirrors the exact layer names and shapes saved in ``best_unet_fg_miou.pth``.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        backbone = resnet34(weights=weights)

        # Encoder
        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64,  H/2
        self.pool0 = backbone.maxpool                                           # 64,  H/4
        self.enc1 = backbone.layer1                                             # 64,  H/4
        self.enc2 = backbone.layer2                                             # 128, H/8
        self.enc3 = backbone.layer3                                             # 256, H/16
        self.bottleneck = backbone.layer4                                       # 512, H/32

        # Custom U-Net Decoder
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        self.up0 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec0 = DoubleConv(32, 32)

        self.final = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.enc0(x)               # 192x192 for 384 input
        e1 = self.enc1(self.pool0(e0))  # 96x96
        e2 = self.enc2(e1)              # 48x48
        e3 = self.enc3(e2)              # 24x24
        b = self.bottleneck(e3)         # 12x12

        d4 = self.dec4(torch.cat([self.up4(b), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e1], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e0], dim=1))
        d0 = self.dec0(self.up0(d1))
        return self.final(d0)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling bottleneck matching UNET.ipynb."""

    def __init__(
        self,
        in_channels: int = 2048,
        out_channels: int = 512,
        branch_channels: int = 256,
        dilations: tuple[int, ...] = (2, 4, 6),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # Branch 1: 1x1 conv
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        # Branches 2-4: 3x3 atrous convs with dilations [2, 4, 6]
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
        # Branch 5: Global Average Pooling -> 1x1 conv -> BN -> ReLU -> bilinear upsample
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
        gap = self.gap_branch(x)
        gap = F.interpolate(gap, size=spatial_size, mode="bilinear", align_corners=False)
        feats.append(gap)
        out = torch.cat(feats, dim=1)
        return self.project(out)


class ResNet50ASPPUNet(nn.Module):
    """Pretrained ResNet-50 encoder + ASPP bottleneck + bilinear U-Net decoder.

    Mirrors the exact layer names and shapes saved in ``best_resnet50_aspp_unet.pth``.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)

        # Encoder
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64,   H/2
        self.pool = backbone.maxpool                                            # 64,   H/4
        self.layer1 = backbone.layer1                                           # 256,  H/4
        self.layer2 = backbone.layer2                                           # 512,  H/8
        self.layer3 = backbone.layer3                                           # 1024, H/16
        self.layer4 = backbone.layer4                                           # 2048, H/32

        # ASPP Bottleneck (2048 -> 512)
        self.aspp = ASPP(
            in_channels=2048,
            out_channels=512,
            branch_channels=256,
            dilations=(2, 4, 6),
            dropout=0.1,
        )

        # Bilinear-upsampling Decoder
        self.dec4 = DoubleConv(512 + 1024, 256)   # H/16
        self.dec3 = DoubleConv(256 + 512, 128)    # H/8
        self.dec2 = DoubleConv(128 + 256, 64)     # H/4
        self.dec1 = DoubleConv(64 + 64, 64)       # H/2
        self.dec0 = DoubleConv(64, 32)            # H
        self.final = nn.Conv2d(32, num_classes, kernel_size=1)

    def _upsample_cat(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)                   # 64,   256x256 for 512 input
        e1 = self.layer1(self.pool(s0))     # 256,  128x128
        e2 = self.layer2(e1)                # 512,  64x64
        e3 = self.layer3(e2)                # 1024, 32x32
        e4 = self.layer4(e3)                # 2048, 16x16

        b = self.aspp(e4)                   # 512,  16x16

        d4 = self.dec4(self._upsample_cat(b, e3))   # 256, 32x32
        d3 = self.dec3(self._upsample_cat(d4, e2))  # 128, 64x64
        d2 = self.dec2(self._upsample_cat(d3, e1))  # 64,  128x128
        d1 = self.dec1(self._upsample_cat(d2, s0))  # 64,  256x256
        d0 = self.dec0(
            F.interpolate(d1, scale_factor=2, mode="bilinear", align_corners=False)
        )  # 32, 512x512
        return self.final(d0)
