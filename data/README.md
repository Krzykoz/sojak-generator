# Training Data

This directory is where you place your training images.
The expected layout is:

```
data/
  train/
    photos/   ← real face photographs
    sojaks/   ← corresponding Soyjak-style drawings
  val/
    photos/
    sojaks/
```

## Paired vs Unpaired data

| Mode | Description | Dataset class |
|------|-------------|---------------|
| **Paired** | Each `photos/XXXX.jpg` has a matching `sojaks/XXXX.jpg` | `SojakDataset` |
| **Unpaired** | Separate collections with no 1:1 correspondence | `UnpairedSojakDataset` |

For best results, use **paired** data.  If you only have a collection of
Soyjak images, use `UnpairedSojakDataset` and pair it with any face-photo
dataset.

---

## Where to find Soyjak images

- [Soyjak.party](https://soyjak.party/) – community wiki and image archive.
- Manually curate a dataset of Soyjak variants from imageboards or meme sites.

## Where to find face photos

- [CelebA](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) – 200k+ celebrity face images.
- [FFHQ](https://github.com/NVlabs/ffhq-dataset) – 70k high-quality face images.
- Any Creative Commons licensed face photo collection.

---

## Recommended dataset size

| Phase | Minimum | Recommended |
|-------|---------|-------------|
| Proof of concept | ~100 pairs | — |
| Good quality | 500+ pairs | 2 000+ pairs |
| High quality | — | 10 000+ pairs |

---

## Pre-processing tips

- Crop images to square (1:1 aspect ratio) before training.
- Use a face detector (e.g. dlib, MediaPipe) to align faces.
- The training pipeline resizes everything to **256 × 256** automatically.
- Filenames in `photos/` and `sojaks/` must match for `SojakDataset`.

---

> **Note:** The `data/` directory (except this README) is excluded from
> version control via `.gitignore` to avoid committing large binary files.
