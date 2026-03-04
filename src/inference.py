"""Inference script – generate Soyjak-style images from face photos.

Usage::

    # Single image
    python -m src.inference --checkpoint output/checkpoints/checkpoint_final.pt \\
                             --input photo.jpg --output sojak.png

    # Batch (all images in a directory)
    python -m src.inference --checkpoint output/checkpoints/checkpoint_final.pt \\
                             --input photos/ --output results/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from src.model import Generator
from src.utils import preprocess_image, tensor_to_image

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_generator(checkpoint_path: str, device: torch.device) -> Generator:
    """Load a trained Generator from a checkpoint.

    Args:
        checkpoint_path: Path to the ``.pt`` checkpoint file saved by the
            training script.
        device: Target device (e.g. ``torch.device("cpu")``).

    Returns:
        Generator in evaluation mode.
    """
    gen = Generator().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    gen.load_state_dict(checkpoint["generator_state_dict"])
    gen.eval()
    return gen


def generate(
    generator: Generator,
    image: Image.Image,
    device: torch.device,
) -> Image.Image:
    """Transform a single PIL image into a Soyjak-style image.

    Args:
        generator: Trained Generator model in evaluation mode.
        image: Input RGB face photo (any size).
        device: Device that the model lives on.

    Returns:
        Generated Soyjak-style RGB PIL image (256 × 256).
    """
    tensor = preprocess_image(image).to(device)
    with torch.no_grad():
        output = generator(tensor)
    return tensor_to_image(output)


def process_path(
    generator: Generator,
    input_path: Path,
    output_path: Path,
    device: torch.device,
) -> None:
    """Process a single file or every image in a directory.

    Args:
        generator: Trained Generator.
        input_path: Path to an image file or a directory of images.
        output_path: Path to the output image file or output directory.
        device: Compute device.
    """
    if input_path.is_dir():
        output_path.mkdir(parents=True, exist_ok=True)
        files = sorted(
            p for p in input_path.iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS
        )
        if not files:
            print(f"No images found in {input_path}")
            return
        for img_path in files:
            out_file = output_path / (img_path.stem + "_sojak.png")
            image = Image.open(img_path).convert("RGB")
            result = generate(generator, image, device)
            result.save(out_file)
            print(f"  {img_path.name} → {out_file.name}")
    else:
        if not input_path.exists():
            raise FileNotFoundError(f"Input not found: {input_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.open(input_path).convert("RGB")
        result = generate(generator, image, device)
        result.save(output_path)
        print(f"Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Soyjak-style memes from face photos"
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the trained model checkpoint (.pt file)",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input image file or directory of images",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output image file or directory",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: 'cpu', 'cuda', or 'auto' (default: auto)",
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print(f"Loading generator from {args.checkpoint} on {device}...")
    gen = load_generator(args.checkpoint, device)
    process_path(gen, Path(args.input), Path(args.output), device)


if __name__ == "__main__":
    main()
