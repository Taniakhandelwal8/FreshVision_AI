"""
FreshVision AI - Image preprocessing and augmentation.
Uses Pillow and NumPy. Original dataset files are never modified.
"""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

IMAGE_SIZE = (224, 224)


def preprocess_image(image_path):
    """Load an image, convert to RGB and resize to 224x224."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img = img.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
        return img.copy()


def image_to_array(image):
    """Convert RGB image to float32 NumPy array."""
    return np.asarray(image, dtype=np.float32)


def augment_image(image):
    """Apply random augmentation to training images only."""
    if random.random() < 0.5:
        image = ImageOps.mirror(image)

    if random.random() < 0.5:
        angle = random.uniform(-15, 15)
        image = image.rotate(
            angle,
            resample=Image.Resampling.BILINEAR
        )

    if random.random() < 0.5:
        image = ImageEnhance.Brightness(image).enhance(
            random.uniform(0.85, 1.15)
        )

    if random.random() < 0.5:
        image = ImageEnhance.Contrast(image).enhance(
            random.uniform(0.85, 1.15)
        )

    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="reports/preprocessing_preview.jpg")
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()

    image = preprocess_image(args.image)

    if args.augment:
        image = augment_image(image)

    array = image_to_array(image)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, quality=95)

    print("Preprocessing successful!")
    print("Image dimensions:", image.size)
    print("Array shape:", array.shape)
    print("Array dtype:", array.dtype)
    print("Pixel range:", float(array.min()), "to", float(array.max()))
    print("Augmentation enabled:", args.augment)
    print("Preview saved:", output.resolve())


if __name__ == "__main__":
    main()
