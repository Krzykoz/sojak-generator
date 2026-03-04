"""Unit tests for src.utils – loss functions, metrics and image helpers."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.utils import (
    GANLoss,
    compute_psnr,
    compute_ssim,
    load_checkpoint,
    preprocess_image,
    save_checkpoint,
    tensor_to_image,
)
from src.model import Discriminator, Generator


# ---------------------------------------------------------------------------
# GANLoss
# ---------------------------------------------------------------------------


class TestGANLoss:
    def test_real_loss_shape(self) -> None:
        """Loss must be a scalar regardless of prediction shape."""
        loss_fn = GANLoss()
        logits = torch.randn(2, 1, 30, 30)
        loss = loss_fn(logits, is_real=True)
        assert loss.shape == torch.Size([])

    def test_fake_loss_shape(self) -> None:
        logits = torch.randn(2, 1, 30, 30)
        loss_fn = GANLoss()
        loss = loss_fn(logits, is_real=False)
        assert loss.shape == torch.Size([])

    def test_loss_is_positive(self) -> None:
        """BCEWithLogitsLoss is always non-negative."""
        loss_fn = GANLoss()
        logits = torch.randn(4, 1, 16, 16)
        assert loss_fn(logits, is_real=True).item() >= 0.0
        assert loss_fn(logits, is_real=False).item() >= 0.0

    def test_perfect_real_prediction_low_loss(self) -> None:
        """Very high logits for real images → loss near zero."""
        loss_fn = GANLoss()
        logits = torch.full((2, 1, 5, 5), fill_value=100.0)
        loss = loss_fn(logits, is_real=True)
        assert loss.item() < 0.01

    def test_perfect_fake_prediction_low_loss(self) -> None:
        """Very low logits for fake images → loss near zero."""
        loss_fn = GANLoss()
        logits = torch.full((2, 1, 5, 5), fill_value=-100.0)
        loss = loss_fn(logits, is_real=False)
        assert loss.item() < 0.01

    def test_gradients_propagate(self) -> None:
        """Loss must support backpropagation."""
        loss_fn = GANLoss()
        logits = torch.randn(2, 1, 5, 5, requires_grad=True)
        loss = loss_fn(logits, is_real=True)
        loss.backward()
        assert logits.grad is not None


# ---------------------------------------------------------------------------
# compute_psnr
# ---------------------------------------------------------------------------


class TestComputePsnr:
    def test_identical_tensors_infinite_psnr(self) -> None:
        x = torch.zeros(1, 3, 32, 32)
        psnr = compute_psnr(x, x)
        assert psnr == float("inf")

    def test_psnr_positive(self) -> None:
        pred = torch.rand(1, 3, 32, 32) * 2 - 1
        target = torch.rand(1, 3, 32, 32) * 2 - 1
        psnr = compute_psnr(pred, target)
        assert psnr > 0

    def test_higher_error_lower_psnr(self) -> None:
        target = torch.zeros(1, 3, 32, 32)
        small_error = target + 0.01
        large_error = target + 0.5
        assert compute_psnr(small_error, target) > compute_psnr(large_error, target)


# ---------------------------------------------------------------------------
# compute_ssim
# ---------------------------------------------------------------------------


class TestComputeSsim:
    def test_identical_tensors_ssim_one(self) -> None:
        x = torch.rand(1, 3, 64, 64) * 2 - 1
        ssim = compute_ssim(x, x)
        assert ssim > 0.99

    def test_ssim_range(self) -> None:
        pred = torch.rand(1, 3, 64, 64) * 2 - 1
        target = torch.rand(1, 3, 64, 64) * 2 - 1
        ssim = compute_ssim(pred, target)
        assert -1.0 <= ssim <= 1.0

    def test_similar_images_higher_ssim(self) -> None:
        target = torch.rand(1, 3, 64, 64) * 2 - 1
        close = target + torch.randn_like(target) * 0.01
        far = torch.rand_like(target) * 2 - 1
        assert compute_ssim(close, target) > compute_ssim(far, target)


# ---------------------------------------------------------------------------
# preprocess_image / tensor_to_image
# ---------------------------------------------------------------------------


class TestImageConversions:
    def test_preprocess_shape(self) -> None:
        """preprocess_image must return a (1, 3, 256, 256) tensor."""
        img = Image.new("RGB", (100, 150))
        t = preprocess_image(img)
        assert t.shape == (1, 3, 256, 256)

    def test_preprocess_range(self) -> None:
        """Preprocessed tensor must lie in [-1, 1]."""
        img = Image.new("RGB", (64, 64), color=(255, 0, 0))
        t = preprocess_image(img)
        assert t.min().item() >= -1.0 - 1e-4
        assert t.max().item() <= 1.0 + 1e-4

    def test_preprocess_dtype(self) -> None:
        img = Image.new("RGB", (64, 64))
        t = preprocess_image(img)
        assert t.dtype == torch.float32

    def test_tensor_to_image_type(self) -> None:
        """tensor_to_image must return a PIL Image."""
        t = torch.zeros(1, 3, 256, 256)
        img = tensor_to_image(t)
        assert isinstance(img, Image.Image)

    def test_tensor_to_image_size(self) -> None:
        t = torch.zeros(1, 3, 64, 128)
        img = tensor_to_image(t)
        assert img.size == (128, 64)  # PIL size is (width, height)

    def test_tensor_to_image_mode(self) -> None:
        t = torch.zeros(1, 3, 64, 64)
        img = tensor_to_image(t)
        assert img.mode == "RGB"

    def test_roundtrip_shape(self) -> None:
        """PIL → tensor → PIL roundtrip must preserve dimensions."""
        original = Image.new("RGB", (200, 150))
        tensor = preprocess_image(original)
        restored = tensor_to_image(tensor)
        assert restored.size == (256, 256)  # resized during preprocessing

    def test_unbatched_tensor(self) -> None:
        """tensor_to_image must accept (3, H, W) tensors without batch dim."""
        t = torch.zeros(3, 64, 64)
        img = tensor_to_image(t)
        assert img.size == (64, 64)


# ---------------------------------------------------------------------------
# Checkpoint save / load
# ---------------------------------------------------------------------------


class TestCheckpoint:
    def test_save_and_load_restores_weights(self, tmp_path: Path) -> None:
        """Loaded generator weights must match saved ones."""
        gen = Generator(features=8)
        disc = Discriminator()
        gen_opt = torch.optim.Adam(gen.parameters())
        disc_opt = torch.optim.Adam(disc.parameters())

        ckpt_path = str(tmp_path / "test.pt")
        save_checkpoint(1, gen, disc, gen_opt, disc_opt, ckpt_path)

        gen2 = Generator(features=8)
        disc2 = Discriminator()
        gen_opt2 = torch.optim.Adam(gen2.parameters())
        disc_opt2 = torch.optim.Adam(disc2.parameters())

        epoch = load_checkpoint(ckpt_path, gen2, disc2, gen_opt2, disc_opt2)

        assert epoch == 1
        for p1, p2 in zip(gen.parameters(), gen2.parameters()):
            assert torch.allclose(p1, p2), "Generator weights differ after load"

    def test_load_without_optimizers(self, tmp_path: Path) -> None:
        """load_checkpoint must work even when optimizers are not provided."""
        gen = Generator(features=8)
        disc = Discriminator()
        gen_opt = torch.optim.Adam(gen.parameters())
        disc_opt = torch.optim.Adam(disc.parameters())

        ckpt_path = str(tmp_path / "test.pt")
        save_checkpoint(5, gen, disc, gen_opt, disc_opt, ckpt_path)

        gen2 = Generator(features=8)
        disc2 = Discriminator()
        epoch = load_checkpoint(ckpt_path, gen2, disc2)
        assert epoch == 5

    def test_checkpoint_file_created(self, tmp_path: Path) -> None:
        """save_checkpoint must create a file at the specified path."""
        gen = Generator(features=8)
        disc = Discriminator()
        gen_opt = torch.optim.Adam(gen.parameters())
        disc_opt = torch.optim.Adam(disc.parameters())

        ckpt_path = str(tmp_path / "ckpt.pt")
        assert not Path(ckpt_path).exists()
        save_checkpoint(0, gen, disc, gen_opt, disc_opt, ckpt_path)
        assert Path(ckpt_path).exists()
