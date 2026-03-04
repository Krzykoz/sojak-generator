"""Loss functions, metrics and helper utilities for training and evaluation."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


# ---------------------------------------------------------------------------
# Loss helpers
# ---------------------------------------------------------------------------


class GANLoss(nn.Module):
    """Wrapper around BCEWithLogitsLoss that generates target tensors on-the-fly.

    Args:
        target_real_label: Label value used for *real* samples (default: 1.0).
        target_fake_label: Label value used for *generated* samples (default: 0.0).
    """

    def __init__(
        self,
        target_real_label: float = 1.0,
        target_fake_label: float = 0.0,
    ) -> None:
        super().__init__()
        self.real_label = target_real_label
        self.fake_label = target_fake_label
        self.loss = nn.BCEWithLogitsLoss()

    def _get_target(self, prediction: torch.Tensor, is_real: bool) -> torch.Tensor:
        value = self.real_label if is_real else self.fake_label
        return torch.full_like(prediction, fill_value=value)

    def forward(self, prediction: torch.Tensor, is_real: bool) -> torch.Tensor:
        """Compute GAN loss.

        Args:
            prediction: Discriminator output logits.
            is_real: ``True`` if *prediction* should match real images.

        Returns:
            Scalar loss tensor.
        """
        target = self._get_target(prediction, is_real)
        return self.loss(prediction, target)


# ---------------------------------------------------------------------------
# Image quality metrics
# ---------------------------------------------------------------------------


def compute_psnr(
    prediction: torch.Tensor,
    target: torch.Tensor,
    max_val: float = 2.0,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) between two image tensors.

    Args:
        prediction: Generated image tensor, values in ``[-1, 1]``.
        target: Ground-truth image tensor, values in ``[-1, 1]``.
        max_val: Pixel value range (default: 2.0 for ``[-1, 1]``).

    Returns:
        PSNR value in dB.
    """
    mse = F.mse_loss(prediction, target).item()
    if mse == 0:
        return float("inf")
    return 20.0 * math.log10(max_val) - 10.0 * math.log10(mse)


def compute_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute mean Structural Similarity Index (SSIM) between two image tensors.

    Args:
        prediction: Generated image tensor ``(B, C, H, W)``, values in ``[-1, 1]``.
        target: Ground-truth image tensor, same shape.
        window_size: Size of the Gaussian kernel (default: 11).
        sigma: Standard deviation of the Gaussian kernel (default: 1.5).

    Returns:
        Mean SSIM value in ``[0, 1]`` (higher is better).
    """
    B, C, H, W = prediction.shape

    # Build a 1-D Gaussian kernel
    coords = torch.arange(window_size, dtype=prediction.dtype, device=prediction.device)
    coords -= window_size // 2
    gauss = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gauss /= gauss.sum()

    # Outer product → 2-D kernel, then expand to (C, 1, kH, kW)
    kernel_2d = gauss.unsqueeze(0) * gauss.unsqueeze(1)
    kernel = kernel_2d.expand(C, 1, window_size, window_size)

    pad = window_size // 2

    mu1 = F.conv2d(prediction, kernel, padding=pad, groups=C)
    mu2 = F.conv2d(target, kernel, padding=pad, groups=C)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(prediction ** 2, kernel, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(target ** 2, kernel, padding=pad, groups=C) - mu2_sq
    sigma12 = F.conv2d(prediction * target, kernel, padding=pad, groups=C) - mu1_mu2

    C1 = (0.01 * 2) ** 2
    C2 = (0.03 * 2) ** 2

    ssim_map = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return ssim_map.mean().item()


# ---------------------------------------------------------------------------
# Image preprocessing / postprocessing
# ---------------------------------------------------------------------------

_TO_TENSOR = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a normalised model-input tensor.

    Args:
        image: RGB PIL image of any size.

    Returns:
        Float tensor of shape ``(1, 3, 256, 256)`` with values in ``[-1, 1]``.
    """
    return _TO_TENSOR(image.convert("RGB")).unsqueeze(0)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """Convert a model output tensor back to a PIL image.

    Args:
        tensor: Float tensor of shape ``(1, 3, H, W)`` or ``(3, H, W)`` with
            values in ``[-1, 1]``.

    Returns:
        8-bit RGB PIL image.
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    # Denormalise from [-1, 1] → [0, 255]
    array = ((tensor.detach().cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    # (C, H, W) → (H, W, C)
    return Image.fromarray(array.transpose(1, 2, 0))


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def save_checkpoint(
    epoch: int,
    generator: nn.Module,
    discriminator: nn.Module,
    gen_optimizer: torch.optim.Optimizer,
    disc_optimizer: torch.optim.Optimizer,
    path: str,
) -> None:
    """Save a training checkpoint to *path*.

    Args:
        epoch: Current training epoch (0-indexed).
        generator: Generator model.
        discriminator: Discriminator model.
        gen_optimizer: Generator optimizer.
        disc_optimizer: Discriminator optimizer.
        path: File path for the ``.pt`` checkpoint.
    """
    torch.save(
        {
            "epoch": epoch,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "gen_optimizer_state_dict": gen_optimizer.state_dict(),
            "disc_optimizer_state_dict": disc_optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(
    path: str,
    generator: nn.Module,
    discriminator: nn.Module,
    gen_optimizer: torch.optim.Optimizer | None = None,
    disc_optimizer: torch.optim.Optimizer | None = None,
    device: str = "cpu",
) -> int:
    """Load a checkpoint from *path* into the provided model and optimizer instances.

    Args:
        path: Path to the ``.pt`` checkpoint file.
        generator: Generator model to restore.
        discriminator: Discriminator model to restore.
        gen_optimizer: Optional generator optimizer to restore.
        disc_optimizer: Optional discriminator optimizer to restore.
        device: Device string used when loading tensors.

    Returns:
        The epoch number stored in the checkpoint.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    if gen_optimizer is not None:
        gen_optimizer.load_state_dict(checkpoint["gen_optimizer_state_dict"])
    if disc_optimizer is not None:
        disc_optimizer.load_state_dict(checkpoint["disc_optimizer_state_dict"])
    return int(checkpoint["epoch"])
