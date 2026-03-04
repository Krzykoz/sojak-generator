# sojak-generator

A conditional GAN (pix2pix-style) that transforms face photographs into
**Soyjak**-style meme images.

---

## Installation

**Python 3.10+ required.**

```bash
pip install -r requirements.txt
```

For running the tests, also install the dev dependencies:

```bash
pip install -r requirements-dev.txt
```

---

## Prepare your data

Create the following directory layout under `data/` (see
[`data/README.md`](data/README.md) for tips on collecting images):

```
data/
  train/
    photos/   ← real face photographs
    sojaks/   ← matching Soyjak drawings (same filenames as photos)
  val/
    photos/
    sojaks/
```

Each `photos/` and `sojaks/` pair must contain the same number of images with
matching filenames (e.g. `0001.jpg` ↔ `0001.jpg`).

---

## Train the model

```bash
python -m src.train --config configs/default.yaml
```

Override individual settings directly from the command line — no need to edit
the config file:

```bash
python -m src.train --config configs/default.yaml --batch-size 1 --num-epochs 100 --device cpu
```

Resume training from a checkpoint:

```bash
python -m src.train --config configs/default.yaml --resume-checkpoint output/checkpoints/checkpoint_epoch0050.pt
```

Outputs are written to `output/` by default:

- `output/checkpoints/` — model checkpoints saved every `save_every` epochs
- `output/samples/` — generated validation images saved every `sample_every` epochs

---

## Generate Soyjaks

Once you have a trained checkpoint, run inference on a single photo or an
entire folder:

```bash
# Single image
python -m src.inference \
    --checkpoint output/checkpoints/checkpoint_final.pt \
    --input my_photo.jpg \
    --output my_sojak.png

# Whole directory (outputs saved as <name>_sojak.png in results/)
python -m src.inference \
    --checkpoint output/checkpoints/checkpoint_final.pt \
    --input photos/ \
    --output results/
```

Run on CPU explicitly (useful if you don't have a GPU):

```bash
python -m src.inference \
    --checkpoint output/checkpoints/checkpoint_final.pt \
    --input my_photo.jpg \
    --output my_sojak.png \
    --device cpu
```

---

## Configuration reference

All settings live in `configs/default.yaml`. The most useful ones:

| Key | Default | Description |
|-----|---------|-------------|
| `data_root` | `data` | Root directory of the dataset |
| `output_dir` | `output` | Where checkpoints and samples are saved |
| `batch_size` | `4` | Training mini-batch size (reduce to `1` if out of VRAM) |
| `num_epochs` | `200` | Total training epochs |
| `learning_rate` | `0.0002` | Adam learning rate |
| `lambda_l1` | `100` | Weight of L1 reconstruction loss |
| `save_every` | `10` | Save a checkpoint every N epochs |
| `sample_every` | `5` | Write sample images every N epochs |
| `device` | `auto` | `"auto"` picks CUDA if available, otherwise CPU |
| `resume_checkpoint` | `null` | Path to a `.pt` file to resume from |

---

## Run the tests

```bash
pytest tests/ -v
```

All tests use synthetic data and run on CPU — no GPU or real images required.

---

## How it works

The model is a pix2pix conditional GAN:

- **Generator** — a U-Net that maps an input photo `(3 × 256 × 256)` to a
  Soyjak-style image `(3 × 256 × 256)`.
- **Discriminator** — a PatchGAN that scores overlapping image patches as real
  or generated, conditioned on the original photo.
- **Loss** — adversarial loss + L1 reconstruction loss weighted by `lambda_l1`.

> Reference: Isola et al., *"Image-to-Image Translation with Conditional
> Adversarial Networks"*, CVPR 2017.
