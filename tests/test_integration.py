"""Integration tests for the complete Soyjak Generator pipeline.

These tests exercise the full train → checkpoint → inference flow using a tiny
synthetic dataset and a minimal model configuration so they run quickly on CPU
without any real training data.

They complement the unit tests in test_model.py, test_dataset.py and
test_utils.py by verifying that all the pieces work together correctly.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.inference import generate, load_generator, process_path
from src.train import DEFAULT_CONFIG, _load_config, train

# Root of the repository – used for CLI subprocess calls so they work from any
# working directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Shared helpers / fixtures
# ---------------------------------------------------------------------------


def _make_rgb_image(path: Path, size: tuple[int, int] = (64, 64)) -> None:
    """Save a tiny solid-colour RGB PNG at *path*."""
    Image.new("RGB", size, color=(100, 150, 200)).save(path)


def _build_dataset(root: Path, n_train: int = 4, n_val: int = 2) -> None:
    """Create a minimal paired dataset under *root*."""
    for split, n in [("train", n_train), ("val", n_val)]:
        for sub in ("photos", "sojaks"):
            d = root / split / sub
            d.mkdir(parents=True)
            for i in range(n):
                _make_rgb_image(d / f"{i:04d}.png")


def _minimal_cfg(data_root: Path, output_dir: Path) -> dict:
    """Return a minimal training config that runs in a few seconds on CPU."""
    return {
        **DEFAULT_CONFIG,
        "data_root": str(data_root),
        "output_dir": str(output_dir),
        "num_epochs": 2,
        "batch_size": 2,
        "save_every": 1,
        "sample_every": 1,
        "num_workers": 0,
        "device": "cpu",
    }


@pytest.fixture
def trained_checkpoint(tmp_path: Path) -> Path:
    """Train for 2 epochs and return the path to the final checkpoint."""
    _build_dataset(tmp_path)
    cfg = _minimal_cfg(tmp_path, tmp_path / "output")
    train(cfg)
    return tmp_path / "output" / "checkpoints" / "checkpoint_final.pt"


# ---------------------------------------------------------------------------
# Training pipeline tests
# ---------------------------------------------------------------------------


class TestTrainingPipeline:
    def test_checkpoint_is_created(self, tmp_path: Path) -> None:
        """train() must create a final checkpoint file."""
        _build_dataset(tmp_path)
        cfg = _minimal_cfg(tmp_path, tmp_path / "output")
        train(cfg)
        assert (tmp_path / "output" / "checkpoints" / "checkpoint_final.pt").exists()

    def test_epoch_checkpoint_is_created(self, tmp_path: Path) -> None:
        """train() must create a per-epoch checkpoint when save_every is 1."""
        _build_dataset(tmp_path)
        cfg = _minimal_cfg(tmp_path, tmp_path / "output")
        train(cfg)
        ckpts = list((tmp_path / "output" / "checkpoints").glob("checkpoint_epoch*.pt"))
        assert len(ckpts) > 0, "No per-epoch checkpoint created"

    def test_sample_images_are_generated(self, tmp_path: Path) -> None:
        """train() must write sample images to output/samples/."""
        _build_dataset(tmp_path)
        cfg = _minimal_cfg(tmp_path, tmp_path / "output")
        train(cfg)
        samples = list((tmp_path / "output" / "samples").glob("*.png"))
        assert len(samples) > 0, "No sample images were generated"

    def test_sample_images_are_valid(self, tmp_path: Path) -> None:
        """Each sample image must be a valid 256×256 RGB PNG."""
        _build_dataset(tmp_path)
        cfg = _minimal_cfg(tmp_path, tmp_path / "output")
        train(cfg)
        for sample_path in (tmp_path / "output" / "samples").glob("*.png"):
            img = Image.open(sample_path)
            assert img.size == (256, 256), (
                f"Unexpected size in {sample_path.name}: {img.size}"
            )
            assert img.mode == "RGB", (
                f"Unexpected mode in {sample_path.name}: {img.mode}"
            )

    def test_losses_are_finite(self, tmp_path: Path, capsys) -> None:
        """Reported G and D losses must be finite (not NaN / Inf)."""
        _build_dataset(tmp_path)
        cfg = _minimal_cfg(tmp_path, tmp_path / "output")
        train(cfg)
        captured = capsys.readouterr()
        for line in captured.out.splitlines():
            if line.strip().startswith("[Epoch"):
                parts = line.split()
                g_idx = parts.index("G:") + 1
                d_idx = parts.index("D:") + 1
                g_loss = float(parts[g_idx].rstrip(","))
                d_loss = float(parts[d_idx])
                assert not math.isnan(g_loss), f"Generator loss is NaN: {line}"
                assert not math.isnan(d_loss), f"Discriminator loss is NaN: {line}"
                assert g_loss < 1e6, f"Generator loss is too large: {g_loss}"
                assert d_loss < 1e6, f"Discriminator loss is too large: {d_loss}"

    def test_checkpoint_resume(self, tmp_path: Path) -> None:
        """Training can be resumed from an existing checkpoint."""
        _build_dataset(tmp_path)
        # First run: 1 epoch
        cfg1 = _minimal_cfg(tmp_path, tmp_path / "output")
        cfg1["num_epochs"] = 1
        cfg1["save_every"] = 1
        train(cfg1)
        ckpt = str(tmp_path / "output" / "checkpoints" / "checkpoint_final.pt")
        assert Path(ckpt).exists()

        # Second run: resume and run 1 more epoch
        cfg2 = _minimal_cfg(tmp_path, tmp_path / "output2")
        cfg2["num_epochs"] = 2
        cfg2["resume_checkpoint"] = ckpt
        train(cfg2)
        assert (tmp_path / "output2" / "checkpoints" / "checkpoint_final.pt").exists()

    def test_yaml_config_loading(self, tmp_path: Path) -> None:
        """_load_config() must merge YAML values with defaults correctly."""
        yaml = pytest.importorskip("yaml")
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(
            yaml.dump({"num_epochs": 3, "batch_size": 8, "device": "cpu"})
        )
        cfg = _load_config(str(cfg_path))
        assert cfg["num_epochs"] == 3
        assert cfg["batch_size"] == 8
        assert cfg["device"] == "cpu"
        # Un-overridden defaults must still be present
        assert "learning_rate" in cfg
        assert "lambda_l1" in cfg

    def test_yaml_config_drives_training(self, tmp_path: Path) -> None:
        """A YAML config file can drive the full training run."""
        yaml = pytest.importorskip("yaml")
        _build_dataset(tmp_path)
        cfg_dict = _minimal_cfg(tmp_path, tmp_path / "output")
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(yaml.dump(cfg_dict))

        cfg = _load_config(str(cfg_path))
        train(cfg)
        assert (tmp_path / "output" / "checkpoints" / "checkpoint_final.pt").exists()


# ---------------------------------------------------------------------------
# Inference pipeline tests
# ---------------------------------------------------------------------------


class TestInferencePipeline:
    def test_load_generator_from_checkpoint(self, trained_checkpoint: Path) -> None:
        """load_generator() must return a Generator in eval mode."""
        from src.model import Generator

        device = torch.device("cpu")
        gen = load_generator(str(trained_checkpoint), device)
        assert isinstance(gen, Generator)
        assert not gen.training, "Generator must be in eval mode after load_generator()"

    def test_generate_output_size(self, trained_checkpoint: Path) -> None:
        """generate() must return a 256×256 RGB PIL image."""
        device = torch.device("cpu")
        gen = load_generator(str(trained_checkpoint), device)
        photo = Image.new("RGB", (300, 400), color=(128, 64, 32))
        result = generate(gen, photo, device)
        assert result.size == (256, 256), f"Expected (256, 256), got {result.size}"
        assert result.mode == "RGB"

    def test_generate_output_is_image(self, trained_checkpoint: Path) -> None:
        """generate() must return a PIL Image instance."""
        device = torch.device("cpu")
        gen = load_generator(str(trained_checkpoint), device)
        photo = Image.new("RGB", (256, 256))
        result = generate(gen, photo, device)
        assert isinstance(result, Image.Image)

    def test_generate_different_inputs_different_outputs(
        self, trained_checkpoint: Path
    ) -> None:
        """Two distinct input photos must produce distinct output images."""
        device = torch.device("cpu")
        gen = load_generator(str(trained_checkpoint), device)
        photo1 = Image.new("RGB", (256, 256), color=(0, 0, 0))
        photo2 = Image.new("RGB", (256, 256), color=(255, 255, 255))
        result1 = generate(gen, photo1, device)
        result2 = generate(gen, photo2, device)
        arr1 = np.array(result1).astype(float)
        arr2 = np.array(result2).astype(float)
        assert not (arr1 == arr2).all(), "Same output produced for different inputs"

    def test_batch_inference_single_file(
        self, trained_checkpoint: Path, tmp_path: Path
    ) -> None:
        """process_path() on a single file must create the output file."""
        photo_path = tmp_path / "test_photo.png"
        _make_rgb_image(photo_path)
        out_path = tmp_path / "test_sojak.png"

        device = torch.device("cpu")
        gen = load_generator(str(trained_checkpoint), device)
        process_path(gen, photo_path, out_path, device)

        assert out_path.exists()
        img = Image.open(out_path)
        assert img.size == (256, 256)

    def test_batch_inference_directory(
        self, trained_checkpoint: Path, tmp_path: Path
    ) -> None:
        """process_path() on a directory must generate one output per input image."""
        photos_dir = tmp_path / "photos"
        photos_dir.mkdir()
        for i in range(3):
            _make_rgb_image(photos_dir / f"photo{i}.png")

        results_dir = tmp_path / "results"
        device = torch.device("cpu")
        gen = load_generator(str(trained_checkpoint), device)
        process_path(gen, photos_dir, results_dir, device)

        generated = list(results_dir.glob("*.png"))
        assert len(generated) == 3, f"Expected 3 output images, got {len(generated)}"
        for p in generated:
            img = Image.open(p)
            assert img.size == (256, 256)
            assert img.mode == "RGB"

    def test_batch_inference_empty_directory(
        self, trained_checkpoint: Path, tmp_path: Path, capsys
    ) -> None:
        """process_path() on an empty directory must print a warning, not raise."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        results_dir = tmp_path / "results"

        device = torch.device("cpu")
        gen = load_generator(str(trained_checkpoint), device)
        # Should not raise
        process_path(gen, empty_dir, results_dir, device)
        captured = capsys.readouterr()
        assert "No images found" in captured.out


# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------


class TestCLI:
    def test_train_help(self) -> None:
        """python -m src.train --help must exit 0."""
        result = subprocess.run(
            [sys.executable, "-m", "src.train", "--help"],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
        )
        assert result.returncode == 0
        assert "train" in result.stdout.lower()

    def test_inference_help(self) -> None:
        """python -m src.inference --help must exit 0."""
        result = subprocess.run(
            [sys.executable, "-m", "src.inference", "--help"],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
        )
        assert result.returncode == 0
        assert "checkpoint" in result.stdout.lower()

    def test_inference_cli_single_image(
        self, trained_checkpoint: Path, tmp_path: Path
    ) -> None:
        """CLI inference on a single image must create the output file."""
        photo_path = tmp_path / "photo.png"
        _make_rgb_image(photo_path)
        out_path = tmp_path / "out.png"

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.inference",
                "--checkpoint",
                str(trained_checkpoint),
                "--input",
                str(photo_path),
                "--output",
                str(out_path),
                "--device",
                "cpu",
            ],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
        )
        assert result.returncode == 0, f"CLI failed:\n{result.stderr}"
        assert out_path.exists()
        img = Image.open(out_path)
        assert img.size == (256, 256)
