"""Neural network models for Soyjak meme generation.

Implements a pix2pix-style conditional GAN consisting of:
  - :class:`Generator`: U-Net encoder-decoder that maps an input photo to a
    Soyjak-style image of the same spatial resolution.
  - :class:`Discriminator`: PatchGAN that classifies overlapping image patches
    as real or generated, conditioning on the input photo.

Reference:
    Isola, P. et al. "Image-to-Image Translation with Conditional Adversarial
    Networks." CVPR 2017. https://arxiv.org/abs/1611.07004
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class _ConvBlock(nn.Module):
    """Strided convolution or transposed-convolution block with optional BN/dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        down: bool = True,
        use_batchnorm: bool = True,
        dropout: float = 0.0,
        activation: str = "leaky_relu",
    ) -> None:
        super().__init__()
        bias = not use_batchnorm
        if down:
            conv: nn.Module = nn.Conv2d(
                in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=bias
            )
        else:
            conv = nn.ConvTranspose2d(
                in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=bias
            )

        layers: list[nn.Module] = [conv]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        if activation == "leaky_relu":
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        else:
            layers.append(nn.ReLU(inplace=True))

        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class Generator(nn.Module):
    """U-Net Generator for photo-to-Soyjak image translation.

    The model follows the U-Net architecture with skip connections between
    mirrored encoder and decoder layers.  Both input and output are RGB
    images of shape ``(B, 3, 256, 256)``.

    Args:
        in_channels: Number of channels in the input photo (default: 3).
        out_channels: Number of channels in the output Soyjak image (default: 3).
        features: Base feature-map count; doubles at each encoder layer
            (default: 64).

    Example::

        gen = Generator()
        photo = torch.randn(1, 3, 256, 256)
        sojak = gen(photo)          # shape: (1, 3, 256, 256), values in [-1, 1]
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        features: int = 64,
    ) -> None:
        super().__init__()
        f = features

        # ------------------------------------------------------------------
        # Encoder (no BN on the first layer – following pix2pix)
        # ------------------------------------------------------------------
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, f, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc2 = _ConvBlock(f, f * 2)
        self.enc3 = _ConvBlock(f * 2, f * 4)
        self.enc4 = _ConvBlock(f * 4, f * 8)
        self.enc5 = _ConvBlock(f * 8, f * 8)
        self.enc6 = _ConvBlock(f * 8, f * 8)
        self.enc7 = _ConvBlock(f * 8, f * 8)

        # ------------------------------------------------------------------
        # Bottleneck
        # ------------------------------------------------------------------
        self.bottleneck = nn.Sequential(
            nn.Conv2d(f * 8, f * 8, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

        # ------------------------------------------------------------------
        # Decoder – skip connections double the effective in_channels
        # ------------------------------------------------------------------
        self.dec7 = _ConvBlock(f * 8, f * 8, down=False, dropout=0.5, activation="relu")
        self.dec6 = _ConvBlock(f * 16, f * 8, down=False, dropout=0.5, activation="relu")
        self.dec5 = _ConvBlock(f * 16, f * 8, down=False, dropout=0.5, activation="relu")
        self.dec4 = _ConvBlock(f * 16, f * 8, down=False, activation="relu")
        self.dec3 = _ConvBlock(f * 16, f * 4, down=False, activation="relu")
        self.dec2 = _ConvBlock(f * 8, f * 2, down=False, activation="relu")
        self.dec1 = _ConvBlock(f * 4, f, down=False, activation="relu")

        self.final = nn.Sequential(
            nn.ConvTranspose2d(f * 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform an input photo into a Soyjak-style image.

        Args:
            x: Input photo tensor of shape ``(B, 3, 256, 256)`` with values in
               ``[-1, 1]`` (apply standard normalisation before calling).

        Returns:
            Generated Soyjak image tensor of shape ``(B, 3, 256, 256)`` with
            values in ``[-1, 1]``.
        """
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        e6 = self.enc6(e5)
        e7 = self.enc7(e6)
        b = self.bottleneck(e7)

        d7 = self.dec7(b)
        d6 = self.dec6(torch.cat([d7, e7], dim=1))
        d5 = self.dec5(torch.cat([d6, e6], dim=1))
        d4 = self.dec4(torch.cat([d5, e5], dim=1))
        d3 = self.dec3(torch.cat([d4, e4], dim=1))
        d2 = self.dec2(torch.cat([d3, e3], dim=1))
        d1 = self.dec1(torch.cat([d2, e2], dim=1))
        return self.final(torch.cat([d1, e1], dim=1))


# ---------------------------------------------------------------------------
# Discriminator
# ---------------------------------------------------------------------------


class Discriminator(nn.Module):
    """PatchGAN Discriminator for the conditional GAN.

    Receives the *concatenation* of the input photo and a candidate Soyjak
    image (real or generated) and outputs a spatial map of real/fake logits.
    Each output value corresponds to a receptive field / patch in the input.

    Args:
        in_channels: Number of channels in *each* of the two input images
            (default: 3).  The discriminator concatenates them, so the first
            convolutional layer expects ``2 * in_channels`` input channels.

    Example::

        disc = Discriminator()
        photo  = torch.randn(1, 3, 256, 256)
        sojak  = torch.randn(1, 3, 256, 256)
        logits = disc(photo, sojak)   # shape: (1, 1, 30, 30)
    """

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.model = nn.Sequential(
            # Layer 1 – no BN on the first layer
            nn.Conv2d(in_channels * 2, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 2
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 3
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 4 – stride 1, padding 1
            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            # Output – stride 1, padding 1
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, photo: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Classify patches as real or generated.

        Args:
            photo: Input photo tensor ``(B, 3, H, W)``.
            target: Candidate Soyjak image tensor ``(B, 3, H, W)``.

        Returns:
            Patch-level logits ``(B, 1, H', W')``.
        """
        return self.model(torch.cat([photo, target], dim=1))
