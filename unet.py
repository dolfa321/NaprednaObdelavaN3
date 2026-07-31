"""U-Net-like lightweight model for text segmentation (PyTorch)

Architecture (as requested):
Down block (DoubleConv + MaxPool): 32 -> 64 -> 128
Bottleneck: two convs producing 256 channels
Up blocks: 128 -> 64 -> 32
Final 1x1 conv -> single-channel output (use BCEWithLogitsLoss)

This implementation keeps spatial size with padding=1 for 3x3 convolutions.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DownBlock(nn.Module):
    """DoubleConv followed by MaxPool. Returns (conv_output_before_pool, pooled_output)"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = self.conv(x)
        p = self.pool(c)
        return c, p


class UpBlock(nn.Module):
    """ConvTranspose2d upsample then DoubleConv on (upsampled concat skip)"""

    def __init__(self, in_ch: int, out_ch: int):
        """in_ch: number of channels entering the upsample (from previous layer)
        out_ch: number of channels after upsample (and also the skip channels expected)
        """
        super().__init__()
        # upsample from in_ch -> out_ch
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        # after concat, channels = out_ch (upsampled) + out_ch (skip) = 2*out_ch
        self.conv = DoubleConv(2 * out_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # If needed, crop/pad to match skip spatial size (defensive)
        if x.size(2) != skip.size(2) or x.size(3) != skip.size(3):
            # center-crop or pad skip so it matches x
            diff_y = skip.size(2) - x.size(2)
            diff_x = skip.size(3) - x.size(3)
            if diff_y >= 0 and diff_x >= 0:
                skip = skip[:, :, diff_y // 2: diff_y // 2 + x.size(2), diff_x // 2: diff_x // 2 + x.size(3)]
            else:
                # pad x to match skip
                pad_y = -diff_y
                pad_x = -diff_x
                x = F.pad(x, (pad_x // 2, pad_x - pad_x // 2, pad_y // 2, pad_y - pad_y // 2))
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class UNetLite(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_filters: int = 32):
        super().__init__()
        f = base_filters
        # Encoder
        self.down1 = DownBlock(in_channels, f)       # 3 -> 32
        self.down2 = DownBlock(f, f * 2)            # 32 -> 64
        self.down3 = DownBlock(f * 2, f * 4)        # 64 -> 128

        # Bottleneck: convs producing 256 channels as requested
        self.bottleneck = DoubleConv(f * 4, f * 8)  # 128 -> 256

        # Decoder
        self.up1 = UpBlock(f * 8, f * 4)            # 256 -> up to 128
        self.up2 = UpBlock(f * 4, f * 2)            # 128 -> up to 64
        self.up3 = UpBlock(f * 2, f)                # 64 -> up to 32

        # Final conv -> single channel logits
        self.final_conv = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        c1, p1 = self.down1(x)
        c2, p2 = self.down2(p1)
        c3, p3 = self.down3(p2)

        # Bottleneck
        b = self.bottleneck(p3)

        # Decoder (concatenate skip connections)
        u1 = self.up1(b, c3)
        u2 = self.up2(u1, c2)
        u3 = self.up3(u2, c1)

        logits = self.final_conv(u3)
        return logits


if __name__ == '__main__':
    # quick smoke test
    model = UNetLite()
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    print('Input:', x.shape, 'Output:', y.shape)

