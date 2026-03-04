"""Dataset utilities for loading paired photo / Soyjak training images.

Expected directory layout (``root_dir``)::

    root_dir/
      train/
        photos/   ← real face photos (any common image format)
        sojaks/   ← corresponding Soyjak drawings (same filenames)
      val/
        photos/
        sojaks/

Both sub-directories must contain images with *matching filenames* so that
``photos/0001.jpg`` and ``sojaks/0001.jpg`` form a training pair.

If you only have unpaired data (photos without matching Soyjaks), collect
them in separate ``photos/`` and ``sojaks/`` directories with arbitrary
filenames and use :class:`UnpairedSojakDataset` instead.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# ---------------------------------------------------------------------------
# Default transforms
# ---------------------------------------------------------------------------

_DEFAULT_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)

_AUGMENT_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((286, 286)),
        transforms.RandomCrop(256),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(directory: str | Path) -> list[Path]:
    """Return sorted list of image paths inside *directory*."""
    directory = Path(directory)
    return sorted(
        p for p in directory.iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS
    )


# ---------------------------------------------------------------------------
# Paired dataset
# ---------------------------------------------------------------------------


class SojakDataset(Dataset):
    """Paired dataset of face photos and their Soyjak counterparts.

    Args:
        root_dir: Path to the split directory (e.g. ``data/train``).
        transform: Transform applied to **both** images.  Defaults to a
            resize + normalise transform.  Pass ``None`` to disable.
        augment: When ``True``, uses a training augmentation transform
            (random crop & horizontal flip) instead of the plain one.

    Returns (per item):
        A dict with keys ``"photo"`` and ``"sojak"``, each a
        ``(3, 256, 256)`` float tensor in ``[-1, 1]``.
    """

    def __init__(
        self,
        root_dir: str | Path,
        transform: Callable | None = _DEFAULT_TRANSFORM,
        augment: bool = False,
    ) -> None:
        root_dir = Path(root_dir)
        self.photo_dir = root_dir / "photos"
        self.sojak_dir = root_dir / "sojaks"

        if not self.photo_dir.exists():
            raise FileNotFoundError(f"Photo directory not found: {self.photo_dir}")
        if not self.sojak_dir.exists():
            raise FileNotFoundError(f"Sojak directory not found: {self.sojak_dir}")

        self.photo_paths = _list_images(self.photo_dir)
        self.sojak_paths = _list_images(self.sojak_dir)

        if len(self.photo_paths) != len(self.sojak_paths):
            raise ValueError(
                f"Photo/Sojak count mismatch: {len(self.photo_paths)} photos vs "
                f"{len(self.sojak_paths)} sojaks in {root_dir}"
            )

        if transform is None:
            self.transform: Callable = transforms.ToTensor()
        elif augment:
            self.transform = _AUGMENT_TRANSFORM
        else:
            self.transform = transform

    def __len__(self) -> int:
        return len(self.photo_paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        photo = Image.open(self.photo_paths[idx]).convert("RGB")
        sojak = Image.open(self.sojak_paths[idx]).convert("RGB")
        return {
            "photo": self.transform(photo),
            "sojak": self.transform(sojak),
        }


# ---------------------------------------------------------------------------
# Unpaired dataset (for CycleGAN-style training)
# ---------------------------------------------------------------------------


class UnpairedSojakDataset(Dataset):
    """Unpaired dataset of face photos and Soyjak images.

    Useful when you have separate collections of photos and Soyjak images
    without one-to-one correspondence.  Photos and Soyjaks are cycled
    independently so that the dataset length equals ``max(n_photos, n_sojaks)``.

    Args:
        photo_dir: Directory containing face photos.
        sojak_dir: Directory containing Soyjak reference images.
        transform: Optional image transform applied to both domains.
        augment: When ``True``, applies augmentation transforms.
    """

    def __init__(
        self,
        photo_dir: str | Path,
        sojak_dir: str | Path,
        transform: Callable | None = _DEFAULT_TRANSFORM,
        augment: bool = False,
    ) -> None:
        self.photo_paths = _list_images(photo_dir)
        self.sojak_paths = _list_images(sojak_dir)

        if not self.photo_paths:
            raise FileNotFoundError(f"No images found in: {photo_dir}")
        if not self.sojak_paths:
            raise FileNotFoundError(f"No images found in: {sojak_dir}")

        if transform is None:
            self.transform: Callable = transforms.ToTensor()
        elif augment:
            self.transform = _AUGMENT_TRANSFORM
        else:
            self.transform = transform

    def __len__(self) -> int:
        return max(len(self.photo_paths), len(self.sojak_paths))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        photo = Image.open(self.photo_paths[idx % len(self.photo_paths)]).convert("RGB")
        sojak = Image.open(self.sojak_paths[idx % len(self.sojak_paths)]).convert("RGB")
        return {
            "photo": self.transform(photo),
            "sojak": self.transform(sojak),
        }
