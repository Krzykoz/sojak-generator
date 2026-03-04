"""Training script for the Soyjak Generator conditional GAN.

Usage::

    python -m src.train --config configs/default.yaml

The script reads a YAML config file, prepares the datasets and data loaders,
instantiates the Generator and Discriminator, and runs the training loop.
Checkpoints and generated sample images are written to ``output_dir``.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

from src.dataset import SojakDataset
from src.model import Discriminator, Generator
from src.utils import GANLoss, save_checkpoint, tensor_to_image


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: dict = {
    "data_root": "data",
    "output_dir": "output",
    "image_size": 256,
    "batch_size": 4,
    "num_epochs": 200,
    "learning_rate": 0.0002,
    "beta1": 0.5,
    "beta2": 0.999,
    "lambda_l1": 100.0,
    "save_every": 10,
    "sample_every": 5,
    "num_workers": 4,
    "device": "auto",
    "resume_checkpoint": None,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_config(path: str) -> dict:
    """Load a YAML config file and merge with defaults."""
    if yaml is None:
        raise ImportError("pyyaml is required to load config files: pip install pyyaml")
    with open(path) as f:
        user_cfg = yaml.safe_load(f) or {}
    cfg = {**DEFAULT_CONFIG, **user_cfg}
    return cfg


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _weights_init(module: nn.Module) -> None:
    """Apply standard pix2pix weight initialisation (N(0, 0.02))."""
    classname = module.__class__.__name__
    if classname in ("Conv2d", "ConvTranspose2d"):
        nn.init.normal_(module.weight.data, mean=0.0, std=0.02)  # type: ignore[arg-type]
    elif classname == "BatchNorm2d":
        nn.init.normal_(module.weight.data, mean=1.0, std=0.02)  # type: ignore[arg-type]
        nn.init.constant_(module.bias.data, 0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(cfg: dict) -> None:
    """Run the full training loop using *cfg* as configuration.

    Args:
        cfg: Configuration dictionary (see :data:`DEFAULT_CONFIG` for keys).
    """
    device = _resolve_device(cfg["device"])
    output_dir = Path(cfg["output_dir"])
    samples_dir = output_dir / "samples"
    ckpt_dir = output_dir / "checkpoints"
    samples_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Output: {output_dir}")

    # ------------------------------------------------------------------
    # Datasets and loaders
    # ------------------------------------------------------------------
    train_dataset = SojakDataset(
        root_dir=Path(cfg["data_root"]) / "train",
        augment=True,
    )
    val_dataset = SojakDataset(
        root_dir=Path(cfg["data_root"]) / "val",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfg["num_workers"],
    )

    print(f"Train samples: {len(train_dataset)}  |  Val samples: {len(val_dataset)}")

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    gen = Generator().to(device)
    disc = Discriminator().to(device)
    gen.apply(_weights_init)
    disc.apply(_weights_init)

    # ------------------------------------------------------------------
    # Optimisers
    # ------------------------------------------------------------------
    gen_opt = torch.optim.Adam(
        gen.parameters(),
        lr=cfg["learning_rate"],
        betas=(cfg["beta1"], cfg["beta2"]),
    )
    disc_opt = torch.optim.Adam(
        disc.parameters(),
        lr=cfg["learning_rate"],
        betas=(cfg["beta1"], cfg["beta2"]),
    )

    # ------------------------------------------------------------------
    # Loss functions
    # ------------------------------------------------------------------
    gan_loss = GANLoss().to(device)
    l1_loss = nn.L1Loss()

    # ------------------------------------------------------------------
    # Optional checkpoint resume
    # ------------------------------------------------------------------
    start_epoch = 0
    if cfg.get("resume_checkpoint"):
        from src.utils import load_checkpoint

        start_epoch = load_checkpoint(
            cfg["resume_checkpoint"], gen, disc, gen_opt, disc_opt, device=str(device)
        )
        print(f"Resumed from epoch {start_epoch}")

    # ------------------------------------------------------------------
    # Training epochs
    # ------------------------------------------------------------------
    for epoch in range(start_epoch, cfg["num_epochs"]):
        gen.train()
        disc.train()
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        t0 = time.time()

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg['num_epochs']}", leave=False):
            photos = batch["photo"].to(device)
            sojaks = batch["sojak"].to(device)

            # ---- Discriminator step ----
            disc_opt.zero_grad()
            fake_sojaks = gen(photos).detach()
            real_logits = disc(photos, sojaks)
            fake_logits = disc(photos, fake_sojaks)
            d_loss_real = gan_loss(real_logits, is_real=True)
            d_loss_fake = gan_loss(fake_logits, is_real=False)
            d_loss = (d_loss_real + d_loss_fake) * 0.5
            d_loss.backward()
            disc_opt.step()

            # ---- Generator step ----
            gen_opt.zero_grad()
            fake_sojaks = gen(photos)
            fake_logits = disc(photos, fake_sojaks)
            g_adv_loss = gan_loss(fake_logits, is_real=True)
            g_l1_loss = l1_loss(fake_sojaks, sojaks) * cfg["lambda_l1"]
            g_loss = g_adv_loss + g_l1_loss
            g_loss.backward()
            gen_opt.step()

            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()

        n = len(train_loader)
        elapsed = time.time() - t0
        print(
            f"[Epoch {epoch + 1:>4}/{cfg['num_epochs']}]  "
            f"G: {epoch_g_loss / n:.4f}  D: {epoch_d_loss / n:.4f}  "
            f"({elapsed:.1f}s)"
        )

        # ---- Save sample images ----
        if (epoch + 1) % cfg["sample_every"] == 0:
            gen.eval()
            with torch.no_grad():
                for i, batch in enumerate(val_loader):
                    if i >= 4:
                        break
                    photo = batch["photo"].to(device)
                    fake = gen(photo)
                    tensor_to_image(fake).save(
                        samples_dir / f"epoch{epoch + 1:04d}_sample{i}.png"
                    )

        # ---- Save checkpoint ----
        if (epoch + 1) % cfg["save_every"] == 0:
            save_checkpoint(
                epoch + 1,
                gen,
                disc,
                gen_opt,
                disc_opt,
                str(ckpt_dir / f"checkpoint_epoch{epoch + 1:04d}.pt"),
            )

    # Save final model
    save_checkpoint(
        cfg["num_epochs"],
        gen,
        disc,
        gen_opt,
        disc_opt,
        str(ckpt_dir / "checkpoint_final.pt"),
    )
    print("Training complete.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Soyjak Generator GAN")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    for key, default in DEFAULT_CONFIG.items():
        if default is not None:
            parser.add_argument(
                f"--{key.replace('_', '-')}",
                type=type(default),
                default=None,
                help=f"Override config value for {key} (default: {default})",
            )

    args = parser.parse_args()
    cfg = _load_config(args.config) if os.path.exists(args.config) else dict(DEFAULT_CONFIG)

    # Apply any CLI overrides
    for key in DEFAULT_CONFIG:
        cli_val = getattr(args, key, None)
        if cli_val is not None:
            cfg[key] = cli_val

    train(cfg)


if __name__ == "__main__":
    main()
