"""Unit tests for src.dataset – SojakDataset and UnpairedSojakDataset."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from PIL import Image

from src.dataset import SojakDataset, UnpairedSojakDataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_rgb_image(path: Path, size: tuple[int, int] = (64, 64)) -> None:
    """Save a tiny solid-colour RGB PNG at *path*."""
    Image.new("RGB", size, color=(128, 64, 200)).save(path)


def _make_paired_split(root: Path, n: int) -> None:
    """Create a split directory with *n* paired photo/sojak images."""
    (root / "photos").mkdir(parents=True, exist_ok=True)
    (root / "sojaks").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        _make_rgb_image(root / "photos" / f"{i:04d}.png")
        _make_rgb_image(root / "sojaks" / f"{i:04d}.png")


# ---------------------------------------------------------------------------
# SojakDataset
# ---------------------------------------------------------------------------


class TestSojakDataset:
    def test_length(self, tmp_path: Path) -> None:
        """Dataset length should equal the number of image pairs."""
        split_dir = tmp_path / "train"
        _make_paired_split(split_dir, 5)
        ds = SojakDataset(split_dir)
        assert len(ds) == 5

    def test_item_keys(self, tmp_path: Path) -> None:
        """Each item must contain 'photo' and 'sojak' keys."""
        split_dir = tmp_path / "train"
        _make_paired_split(split_dir, 2)
        ds = SojakDataset(split_dir)
        item = ds[0]
        assert "photo" in item
        assert "sojak" in item

    def test_item_shapes(self, tmp_path: Path) -> None:
        """Photo and sojak tensors must have shape (3, 256, 256)."""
        split_dir = tmp_path / "train"
        _make_paired_split(split_dir, 2)
        ds = SojakDataset(split_dir)
        item = ds[0]
        assert item["photo"].shape == (3, 256, 256)
        assert item["sojak"].shape == (3, 256, 256)

    def test_item_value_range(self, tmp_path: Path) -> None:
        """Normalised tensors must lie in [-1, 1]."""
        split_dir = tmp_path / "train"
        _make_paired_split(split_dir, 2)
        ds = SojakDataset(split_dir)
        item = ds[0]
        for key in ("photo", "sojak"):
            assert item[key].min().item() >= -1.0 - 1e-4
            assert item[key].max().item() <= 1.0 + 1e-4

    def test_dtype_float32(self, tmp_path: Path) -> None:
        """Dataset items must be float32 tensors."""
        split_dir = tmp_path / "train"
        _make_paired_split(split_dir, 1)
        ds = SojakDataset(split_dir)
        item = ds[0]
        assert item["photo"].dtype == torch.float32
        assert item["sojak"].dtype == torch.float32

    def test_missing_photo_dir_raises(self, tmp_path: Path) -> None:
        """FileNotFoundError must be raised when photos/ directory is absent."""
        split_dir = tmp_path / "train"
        (split_dir / "sojaks").mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="Photo directory not found"):
            SojakDataset(split_dir)

    def test_missing_sojak_dir_raises(self, tmp_path: Path) -> None:
        """FileNotFoundError must be raised when sojaks/ directory is absent."""
        split_dir = tmp_path / "train"
        (split_dir / "photos").mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="Sojak directory not found"):
            SojakDataset(split_dir)

    def test_count_mismatch_raises(self, tmp_path: Path) -> None:
        """ValueError must be raised when photo and sojak counts differ."""
        split_dir = tmp_path / "train"
        (split_dir / "photos").mkdir(parents=True)
        (split_dir / "sojaks").mkdir(parents=True)
        _make_rgb_image(split_dir / "photos" / "0.png")
        _make_rgb_image(split_dir / "photos" / "1.png")
        _make_rgb_image(split_dir / "sojaks" / "0.png")
        with pytest.raises(ValueError, match="count mismatch"):
            SojakDataset(split_dir)

    def test_augment_flag(self, tmp_path: Path) -> None:
        """Augmented dataset must still produce correctly shaped tensors."""
        split_dir = tmp_path / "train"
        _make_paired_split(split_dir, 2)
        ds = SojakDataset(split_dir, augment=True)
        item = ds[0]
        assert item["photo"].shape == (3, 256, 256)
        assert item["sojak"].shape == (3, 256, 256)

    def test_all_items_accessible(self, tmp_path: Path) -> None:
        """Every item in the dataset must be accessible without error."""
        split_dir = tmp_path / "train"
        _make_paired_split(split_dir, 6)
        ds = SojakDataset(split_dir)
        for i in range(len(ds)):
            item = ds[i]
            assert item["photo"].shape == (3, 256, 256)


# ---------------------------------------------------------------------------
# UnpairedSojakDataset
# ---------------------------------------------------------------------------


class TestUnpairedSojakDataset:
    def _make_dirs(self, root: Path, n_photos: int, n_sojaks: int) -> tuple[Path, Path]:
        photo_dir = root / "photos"
        sojak_dir = root / "sojaks"
        photo_dir.mkdir(parents=True)
        sojak_dir.mkdir(parents=True)
        for i in range(n_photos):
            _make_rgb_image(photo_dir / f"p{i}.png")
        for i in range(n_sojaks):
            _make_rgb_image(sojak_dir / f"s{i}.png")
        return photo_dir, sojak_dir

    def test_length_is_max(self, tmp_path: Path) -> None:
        """Dataset length must equal max(n_photos, n_sojaks)."""
        photo_dir, sojak_dir = self._make_dirs(tmp_path, n_photos=3, n_sojaks=5)
        ds = UnpairedSojakDataset(photo_dir, sojak_dir)
        assert len(ds) == 5

    def test_cycling_photos(self, tmp_path: Path) -> None:
        """Photos are cycled when there are fewer photos than sojaks."""
        photo_dir, sojak_dir = self._make_dirs(tmp_path, n_photos=2, n_sojaks=7)
        ds = UnpairedSojakDataset(photo_dir, sojak_dir)
        assert len(ds) == 7
        for i in range(7):
            item = ds[i]
            assert item["photo"].shape == (3, 256, 256)

    def test_item_shapes(self, tmp_path: Path) -> None:
        """Each item must be a (3, 256, 256) tensor."""
        photo_dir, sojak_dir = self._make_dirs(tmp_path, 4, 4)
        ds = UnpairedSojakDataset(photo_dir, sojak_dir)
        item = ds[0]
        assert item["photo"].shape == (3, 256, 256)
        assert item["sojak"].shape == (3, 256, 256)

    def test_empty_photo_dir_raises(self, tmp_path: Path) -> None:
        """FileNotFoundError must be raised for empty photo directory."""
        photo_dir = tmp_path / "photos"
        sojak_dir = tmp_path / "sojaks"
        photo_dir.mkdir()
        sojak_dir.mkdir()
        _make_rgb_image(sojak_dir / "s0.png")
        with pytest.raises(FileNotFoundError):
            UnpairedSojakDataset(photo_dir, sojak_dir)
