import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()

        self.pool = nn.MaxPool2d(kernel_size=2)
        self.conv = DoubleConv(in_channels, out_channels, dropout=dropout)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, dropout=0.0):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )

        self.conv = DoubleConv(
            out_channels + skip_channels,
            out_channels,
            dropout=dropout,
        )

    def forward(self, x, skip):
        x = self.up(x)

        # Safety alignment in case dimensions ever differ.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)

        return x


class UNetClassifier(nn.Module):

    def __init__(
        self,
        in_channels=3,
        num_classes=10,
        base_channels=64,
        dropout=0.1,
    ):
        super().__init__()

        # Encoder
        self.enc1 = DoubleConv(
            in_channels,
            base_channels,
            dropout=dropout,
        )  # 64 x 32 x 32

        self.enc2 = DownBlock(
            base_channels,
            base_channels * 2,
            dropout=dropout,
        )  # 128 x 16 x 16

        self.enc3 = DownBlock(
            base_channels * 2,
            base_channels * 4,
            dropout=dropout,
        )  # 256 x 8 x 8

        self.enc4 = DownBlock(
            base_channels * 4,
            base_channels * 8,
            dropout=dropout,
        )  # 512 x 4 x 4

        # Bottleneck
        self.bottleneck = DownBlock(
            base_channels * 8,
            base_channels * 16,
            dropout=dropout,
        )  # 1024 x 2 x 2

        # Decoder
        self.up4 = UpBlock(
            in_channels=base_channels * 16,
            skip_channels=base_channels * 8,
            out_channels=base_channels * 8,
            dropout=dropout,
        )  # 512 x 4 x 4

        self.up3 = UpBlock(
            in_channels=base_channels * 8,
            skip_channels=base_channels * 4,
            out_channels=base_channels * 4,
            dropout=dropout,
        )  # 256 x 8 x 8

        self.up2 = UpBlock(
            in_channels=base_channels * 4,
            skip_channels=base_channels * 2,
            out_channels=base_channels * 2,
            dropout=dropout,
        )  # 128 x 16 x 16

        self.up1 = UpBlock(
            in_channels=base_channels * 2,
            skip_channels=base_channels,
            out_channels=base_channels,
            dropout=dropout,
        )  # 64 x 32 x 32

        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(base_channels, num_classes),
        )

    def forward(self, x):
        # Encoder
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)

        # Bottleneck
        x5 = self.bottleneck(x4)

        # Decoder with skip connections
        x = self.up4(x5, x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)

        # Classification logits
        logits = self.classifier(x)

        return logits