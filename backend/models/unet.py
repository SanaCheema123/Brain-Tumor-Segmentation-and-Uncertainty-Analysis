
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two 3D convolution layers with InstanceNorm and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.InstanceNorm3d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv3d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.InstanceNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class DropoutConvBlock(nn.Module):
    """Convolution block followed by 3D dropout."""

    def __init__(self, in_channels, out_channels, p=0.2):
        super().__init__()

        conv = ConvBlock(in_channels, out_channels)

        # This exact nesting matches the trained MC checkpoint.
        self.block = nn.Sequential(
            conv.block,
            nn.Dropout3d(p=p)
        )

    def forward(self, x):
        return self.block(x)


class Small3DUNet(nn.Module):
    """
    Original BraTS 3D U-Net.

    Input:  (B, 4, D, H, W)
    Output: (B, 4, D, H, W)

    mc_dropout=False: Baseline model
    mc_dropout=True:  MC Dropout model
    """

    def __init__(self, mc_dropout=False, dropout=0.2):
        super().__init__()

        self.mc_dropout = mc_dropout

        def make_block(in_c, out_c):
            if mc_dropout:
                return DropoutConvBlock(in_c, out_c, dropout)

            return ConvBlock(in_c, out_c)

        # Encoder
        self.enc1 = make_block(4, 16)
        self.enc2 = make_block(16, 32)
        self.enc3 = make_block(32, 64)

        # Bottleneck
        self.bottleneck = make_block(64, 128)

        self.pool = nn.MaxPool3d(kernel_size=2)

        # Decoder
        self.up3 = nn.ConvTranspose3d(
            128, 64, kernel_size=2, stride=2
        )
        self.dec3 = make_block(128, 64)

        self.up2 = nn.ConvTranspose3d(
            64, 32, kernel_size=2, stride=2
        )
        self.dec2 = make_block(64, 32)

        self.up1 = nn.ConvTranspose3d(
            32, 16, kernel_size=2, stride=2
        )
        self.dec1 = make_block(32, 16)

        # IMPORTANT: Must remain "output" for checkpoint compatibility.
        self.output = nn.Conv3d(16, 4, kernel_size=1)

    def forward(self, x):

        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        # Bottleneck
        b = self.bottleneck(self.pool(e3))

        # Decoder with skip connections
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.output(d1)
