import random
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision.datasets import OxfordIIITPet


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data/raw"
OUTPUT_DIR = ROOT / "data/processed/oxford_pets"
RESULTS_DIR = ROOT / "results/dataset"

SEED = 42

TRAIN_SIZE = 120
VAL_SIZE = 30
TEST_SIZE = 50


def download_dataset():
    print("Downloading Oxford-IIIT Pet dataset...")

    trainval = OxfordIIITPet(
        root=str(RAW_DIR),
        split="trainval",
        target_types="segmentation",
        download=False
    )

    test = OxfordIIITPet(
        root=str(RAW_DIR),
        split="test",
        target_types="segmentation",
        download=False
    )

    print(f"Available trainval images: {len(trainval)}")
    print(f"Available test images: {len(test)}")

    return trainval, test


def save_split(dataset, indices, split_name, source_split):
    image_dir = OUTPUT_DIR / split_name / "images"
    mask_dir = OUTPUT_DIR / split_name / "masks"

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    manifest = []

    for index in indices:
        image, trimap = dataset[index]

        trimap = np.array(trimap)

        # Convert trimap to binary segmentation mask.
        # Pet and boundary pixels become foreground.
        mask = np.isin(trimap, [1, 3]).astype(np.uint8) * 255

        assert image.size == (mask.shape[1], mask.shape[0])
        assert set(np.unique(mask)).issubset({0, 255})
        assert np.any(mask == 255)

        filename = f"{source_split}_{index:05d}.png"

        image.save(image_dir / filename)
        Image.fromarray(mask).save(mask_dir / filename)

        manifest.append({
            "source_split": source_split,
            "source_index": index,
            "filename": filename
        })

    print(f"{split_name}: {len(indices)} image-mask pairs saved")

    return manifest


def visualize_samples():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    images = sorted(
        (OUTPUT_DIR / "train/images").glob("*.png")
    )[:4]

    fig, axes = plt.subplots(4, 3, figsize=(12, 16))

    for i, image_path in enumerate(images):
        mask_path = (
            OUTPUT_DIR / "train/masks" / image_path.name
        )

        image = np.array(Image.open(image_path))
        mask = np.array(Image.open(mask_path))

        overlay = image.copy()
        foreground = mask == 255

        overlay[foreground] = (
            0.5 * image[foreground]
            + 0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

        axes[i, 0].imshow(image)
        axes[i, 0].set_title("Original Image")

        axes[i, 1].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[i, 1].set_title("Ground Truth Mask")

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title("Mask Overlay")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()

    output = RESULTS_DIR / "dataset_samples.png"

    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Sample visualization saved: {output}")


def main():
    rng = random.Random(SEED)

    trainval, test = download_dataset()

    trainval_indices = rng.sample(
        range(len(trainval)),
        TRAIN_SIZE + VAL_SIZE
    )

    train_indices = trainval_indices[:TRAIN_SIZE]
    val_indices = trainval_indices[TRAIN_SIZE:]

    # Generate original test candidates
    candidates = rng.sample(
        range(len(test)),
        TEST_SIZE
    )

    # Generate replacement candidates without duplicates
    selected = set(candidates)

    remaining = [
        i for i in range(len(test))
        if i not in selected
    ]

    rng.shuffle(remaining)
    candidates.extend(remaining)

    test_indices = []
    skipped_indices = []

    for index in candidates:
        image, trimap = test[index]
        trimap = np.array(trimap)

        # Check for foreground pixels
        foreground = np.isin(trimap, [1, 3])

        if not np.any(foreground):
            print(
                f"Skipping invalid test mask: index {index}, "
                f"pixel values: {np.unique(trimap)}"
            )

            skipped_indices.append(index)
            continue

        test_indices.append(index)

        if len(test_indices) == TEST_SIZE:
            break

    if len(test_indices) != TEST_SIZE:
        raise RuntimeError("Not enough valid test samples")

    print(f"Valid test samples: {len(test_indices)}")
    print(f"Invalid samples skipped: {len(skipped_indices)}")

    assert not set(train_indices).intersection(val_indices)

    manifest = {
        "seed": SEED,
        "foreground_labels": [1, 3],
        "skipped_test_indices": skipped_indices,
        "train": save_split(
            trainval, train_indices, "train", "trainval"
        ),
        "val": save_split(
            trainval, val_indices, "val", "trainval"
        ),
        "test": save_split(
            test, test_indices, "test", "test"
        )
    }

    with open(OUTPUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=4)

    visualize_samples()

    print("\nDataset preparation completed successfully")
    print(f"Training images: {TRAIN_SIZE}")
    print(f"Validation images: {VAL_SIZE}")
    print(f"Testing images: {TEST_SIZE}")
    print(f"Total images: {TRAIN_SIZE + VAL_SIZE + TEST_SIZE}")


if __name__ == "__main__":
    main()
