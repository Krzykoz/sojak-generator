"""Unit tests for src.model – Generator and Discriminator architectures.

All tests use synthetic CPU tensors so that they pass without a GPU or real
training data.
"""

from __future__ import annotations

import pytest
import torch

from src.model import Discriminator, Generator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def generator() -> Generator:
    """Return a small Generator (features=16) for fast CPU tests."""
    return Generator(features=16)


@pytest.fixture
def discriminator() -> Discriminator:
    """Return a Discriminator for 256×256 inputs."""
    return Discriminator()


@pytest.fixture
def batch() -> dict[str, torch.Tensor]:
    """Return a batch of two synthetic 256×256 RGB image pairs."""
    return {
        "photo": torch.randn(2, 3, 256, 256),
        "sojak": torch.randn(2, 3, 256, 256),
    }


# ---------------------------------------------------------------------------
# Generator tests
# ---------------------------------------------------------------------------


class TestGenerator:
    def test_output_shape(self, generator: Generator, batch: dict) -> None:
        """Generator must output a tensor with the same H×W as the input."""
        photo = batch["photo"]
        output = generator(photo)
        assert output.shape == (2, 3, 256, 256), (
            f"Expected (2, 3, 256, 256), got {output.shape}"
        )

    def test_output_range(self, generator: Generator, batch: dict) -> None:
        """Generator output is clamped to [-1, 1] via Tanh activation."""
        output = generator(batch["photo"])
        assert output.min().item() >= -1.0 - 1e-5
        assert output.max().item() <= 1.0 + 1e-5

    def test_no_nan_output(self, generator: Generator, batch: dict) -> None:
        """Generator must not produce NaN values with random input."""
        output = generator(batch["photo"])
        assert not torch.isnan(output).any(), "Generator produced NaN values"

    def test_different_inputs_different_outputs(self, generator: Generator) -> None:
        """Different inputs must produce different outputs."""
        x1 = torch.randn(1, 3, 256, 256)
        x2 = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            out1 = generator(x1)
            out2 = generator(x2)
        assert not torch.allclose(out1, out2), "Generator produced identical outputs for different inputs"

    def test_batch_size_one(self, generator: Generator) -> None:
        """Generator must work with a batch size of 1."""
        photo = torch.randn(1, 3, 256, 256)
        output = generator(photo)
        assert output.shape == (1, 3, 256, 256)

    def test_gradient_flows(self, generator: Generator, batch: dict) -> None:
        """A backward pass must compute gradients for generator parameters."""
        photo = batch["photo"]
        output = generator(photo)
        loss = output.mean()
        loss.backward()
        grad_norms = [
            p.grad.norm().item()
            for p in generator.parameters()
            if p.grad is not None
        ]
        assert grad_norms, "No gradients were computed"
        assert all(g == g for g in grad_norms), "NaN gradient detected"  # NaN != NaN

    def test_eval_mode_no_grad(self, generator: Generator, batch: dict) -> None:
        """Inference in eval mode must work without building a computation graph."""
        generator.eval()
        with torch.no_grad():
            output = generator(batch["photo"])
        assert output.shape == (2, 3, 256, 256)

    def test_custom_channels(self) -> None:
        """Generator must accept arbitrary in/out channel counts."""
        gen = Generator(in_channels=1, out_channels=1, features=8)
        x = torch.randn(1, 1, 256, 256)
        output = gen(x)
        assert output.shape == (1, 1, 256, 256)

    def test_parameter_count(self, generator: Generator) -> None:
        """Tiny generator (features=16) should have a reasonable parameter count."""
        n_params = sum(p.numel() for p in generator.parameters())
        assert n_params > 1_000, f"Parameter count suspiciously low: {n_params}"


# ---------------------------------------------------------------------------
# Discriminator tests
# ---------------------------------------------------------------------------


class TestDiscriminator:
    def test_output_shape(self, discriminator: Discriminator, batch: dict) -> None:
        """Discriminator must output a spatial patch map."""
        photo = batch["photo"]
        sojak = batch["sojak"]
        logits = discriminator(photo, sojak)
        # PatchGAN for 256×256 input produces roughly a 30×30 output
        assert logits.shape[0] == 2  # batch size
        assert logits.shape[1] == 1  # single channel
        assert logits.shape[2] > 1   # spatial height
        assert logits.shape[3] > 1   # spatial width

    def test_no_nan_output(self, discriminator: Discriminator, batch: dict) -> None:
        """Discriminator must not produce NaN values."""
        logits = discriminator(batch["photo"], batch["sojak"])
        assert not torch.isnan(logits).any()

    def test_real_fake_different_logits(self, discriminator: Discriminator) -> None:
        """Discriminator should (statistically) produce different logits for real vs fake."""
        photo = torch.randn(1, 3, 256, 256)
        real_sojak = torch.randn(1, 3, 256, 256)
        fake_sojak = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            real_logits = discriminator(photo, real_sojak)
            fake_logits = discriminator(photo, fake_sojak)
        assert not torch.allclose(real_logits, fake_logits)

    def test_gradient_flows(self, discriminator: Discriminator, batch: dict) -> None:
        """Backward pass must compute gradients for discriminator parameters."""
        logits = discriminator(batch["photo"], batch["sojak"])
        loss = logits.mean()
        loss.backward()
        grad_norms = [
            p.grad.norm().item()
            for p in discriminator.parameters()
            if p.grad is not None
        ]
        assert grad_norms, "No gradients computed for discriminator"

    def test_batch_size_one(self, discriminator: Discriminator) -> None:
        """Discriminator must work with batch size of 1."""
        photo = torch.randn(1, 3, 256, 256)
        sojak = torch.randn(1, 3, 256, 256)
        logits = discriminator(photo, sojak)
        assert logits.shape[0] == 1
