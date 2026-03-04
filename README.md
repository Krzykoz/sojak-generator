# sojak-generator

A conditional GAN (pix2pix-style) that transforms face photographs into
**Soyjak**-style meme images.

---

## How it works

The model uses an image-to-image conditional GAN architecture:

- **Generator** – a U-Net encoder-decoder that maps an RGB face photo
  `(3 × 256 × 256)` to a Soyjak-style cartoon image of the same size.
- **Discriminator** – a PatchGAN that classifies overlapping patches as
  *real Soyjak* or *generated*, conditioning on the original photo.
- **Loss** – adversarial loss + weighted L1 reconstruction loss (λ = 100).

> Reference: Isola et al., *"Image-to-Image Translation with Conditional
> Adversarial Networks"*, CVPR 2017.

---

## Project structure

```
sojak-generator/
├── configs/
│   └── default.yaml      # Training hyper-parameters
├── data/
│   └── README.md         # Data collection & layout guide
├── src/
│   ├── model.py          # Generator (U-Net) + Discriminator (PatchGAN)
│   ├── dataset.py        # SojakDataset and UnpairedSojakDataset
│   ├── train.py          # Training loop
│   ├── inference.py      # Generate Soyjaks from photos
│   └── utils.py          # Loss functions, metrics, image helpers
├── tests/
│   ├── test_model.py
│   ├── test_dataset.py
│   └── test_utils.py
├── requirements.txt
└── pyproject.toml
```

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
# For development (includes pytest):
pip install -r requirements-dev.txt
```

### 2. Prepare training data

See [`data/README.md`](data/README.md) for how to organise your dataset.
The expected layout is:

```
data/
  train/
    photos/   ← real face photographs
    sojaks/   ← matching Soyjak drawings (same filenames)
  val/
    photos/
    sojaks/
```

### 3. Train the model

```bash
python -m src.train --config configs/default.yaml
```

Override any config value via CLI flags:

```bash
python -m src.train --config configs/default.yaml --batch-size 1 --num-epochs 50
```

Checkpoints are saved to `output/checkpoints/` and sample images to
`output/samples/`.

### 4. Generate Soyjaks from photos

```bash
# Single image
python -m src.inference \
    --checkpoint output/checkpoints/checkpoint_final.pt \
    --input my_photo.jpg \
    --output my_sojak.png

# Batch (entire directory)
python -m src.inference \
    --checkpoint output/checkpoints/checkpoint_final.pt \
    --input photos/ \
    --output results/
```

---

## Running the tests

```bash
pytest tests/ -v
```

All tests use synthetic data and run on CPU – no GPU or real images required.

---

## Configuration

Edit `configs/default.yaml` to tune hyper-parameters:

| Key | Default | Description |
|-----|---------|-------------|
| `batch_size` | 4 | Training mini-batch size |
| `num_epochs` | 200 | Total training epochs |
| `learning_rate` | 0.0002 | Adam learning rate |
| `lambda_l1` | 100 | Weight of L1 reconstruction loss |
| `save_every` | 10 | Checkpoint frequency (epochs) |
| `sample_every` | 5 | Sample image frequency (epochs) |
| `device` | auto | `"auto"`, `"cpu"`, or `"cuda"` |

---

## License

See [`LICENSE`](LICENSE) if present.  Training data and generated images are
subject to their own licences.
