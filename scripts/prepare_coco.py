import json
import random
import subprocess
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm
from pycocotools.coco import COCO


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data/raw/coco"
ANNOTATIONS_DIR = RAW_DIR / "annotations"
OUTPUT_DIR = ROOT / "data/processed/coco_pets"
RESULTS_DIR = ROOT / "results/coco_dataset"

SEED = 42
CATEGORIES = ["cat", "dog"]


def select_samples(coco, category, count, rng):

    category_id = coco.getCatIds(
        catNms=[category]
    )[0]

    pet_ids = coco.getCatIds(
        catNms=CATEGORIES
    )

    image_ids = sorted(
        coco.getImgIds(catIds=[category_id])
    )

    rng.shuffle(image_ids)

    selected = []

    for image_id in image_ids:

        ann_ids = coco.getAnnIds(
            imgIds=[image_id],
            catIds=pet_ids
        )

        annotations = coco.loadAnns(ann_ids)

        # Select images containing one annotated pet.
        if len(annotations) != 1:
            continue

        annotation = annotations[0]

        if annotation["category_id"] != category_id:
            continue

        if annotation["iscrowd"]:
            continue

        mask = coco.annToMask(annotation)

        if not np.any(mask):
            continue

        selected.append(annotation)

        if len(selected) == count:
            break

    if len(selected) != count:
        raise RuntimeError(
            f"Not enough valid {category} samples"
        )

    return selected


def download_image(image_info, source_split):

    image_dir = RAW_DIR / source_split
    image_dir.mkdir(parents=True, exist_ok=True)

    image_path = image_dir / image_info["file_name"]

    if image_path.exists():

        try:
            with Image.open(image_path) as image:
                image.load()

                if image.size == (
                    image_info["width"],
                    image_info["height"]
                ):
                    return image_path

        except (OSError, ValueError):
            pass

        image_path.unlink()

    url = (
        "https://s3.amazonaws.com/images.cocodataset.org/"
        f"{source_split}/{image_info['file_name']}"
    )

    temporary_path = image_path.with_suffix(".part")

    subprocess.run([
        "curl",
        "-fL",
        "--silent",
        "--show-error",
        "--retry", "3",
        "--connect-timeout", "20",
        "--max-time", "120",
        url,
        "-o", str(temporary_path)
    ], check=True)

    with Image.open(temporary_path) as image:
        image.load()

        assert image.size == (
            image_info["width"],
            image_info["height"]
        )

    temporary_path.replace(image_path)

    return image_path


def save_split(
    coco, annotations, split_name, source_split
):

    image_dir = OUTPUT_DIR / split_name / "images"
    mask_dir = OUTPUT_DIR / split_name / "masks"

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    manifest = []

    for annotation in tqdm(
        annotations,
        desc=f"Preparing {split_name}"
    ):

        image_id = annotation["image_id"]

        image_info = coco.loadImgs([image_id])[0]

        image_path = download_image(
            image_info,
            source_split
        )

        with Image.open(image_path) as original:
            image = original.convert("RGB")

        mask = coco.annToMask(annotation)

        mask = mask.astype(np.uint8) * 255

        assert image.size == (
            mask.shape[1],
            mask.shape[0]
        )

        assert set(np.unique(mask)).issubset(
            {0, 255}
        )

        assert np.any(mask == 255)

        filename = f"coco_{image_id:012d}.png"

        image.save(image_dir / filename)

        Image.fromarray(mask).save(
            mask_dir / filename
        )

        category = coco.loadCats([
            annotation["category_id"]
        ])[0]["name"]

        manifest.append({
            "image_id": image_id,
            "annotation_id": annotation["id"],
            "category": category,
            "source_split": source_split,
            "filename": filename,
            "license_id": image_info.get("license"),
            "source_url": image_info.get("coco_url")
        })

    expected = {
        entry["filename"] for entry in manifest
    }

    assert {
        p.name for p in image_dir.glob("*.png")
    } == expected, "Unexpected image files in split"

    assert {
        p.name for p in mask_dir.glob("*.png")
    } == expected, "Unexpected mask files in split"

    print(
        f"{split_name}: "
        f"{len(manifest)} image-mask pairs saved"
    )

    return manifest


def visualize_samples():

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    manifest_path = OUTPUT_DIR / "manifest.json"

    with open(manifest_path) as f:
        manifest = json.load(f)

    samples = []

    for category in CATEGORIES:

        category_samples = [
            entry for entry in manifest["train"]
            if entry["category"] == category
        ]

        samples.extend(category_samples[:2])

    fig, axes = plt.subplots(
        4, 3, figsize=(12, 16)
    )

    for i, sample in enumerate(samples):

        filename = sample["filename"]

        image_path = (
            OUTPUT_DIR / "train/images" / filename
        )

        mask_path = (
            OUTPUT_DIR / "train/masks" / filename
        )

        image = np.array(
            Image.open(image_path).convert("RGB")
        )

        mask = np.array(
            Image.open(mask_path).convert("L")
        )

        foreground = mask == 255

        overlay = image.copy()

        overlay[foreground] = (
            0.5 * image[foreground]
            + 0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

        axes[i, 0].imshow(image)
        axes[i, 0].set_title(
            f"Original: {sample['category']}"
        )

        axes[i, 1].imshow(
            mask, cmap="gray", vmin=0, vmax=255
        )

        axes[i, 1].set_title("Ground Truth")

        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title("Mask Overlay")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()

    output = RESULTS_DIR / "dataset_samples.png"

    plt.savefig(
        output, dpi=150, bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Visualization saved: {output}")


def main():

    rng = random.Random(SEED)

    print("Loading COCO training annotations...")

    train_coco = COCO(
        str(ANNOTATIONS_DIR / "instances_train2017.json")
    )

    train_annotations = []
    val_annotations = []

    # Select 75 samples per category.
    # 60 for training and 15 for validation.
    for category in CATEGORIES:

        samples = select_samples(
            train_coco, category, 75, rng
        )

        train_annotations.extend(samples[:60])
        val_annotations.extend(samples[60:])

    rng.shuffle(train_annotations)
    rng.shuffle(val_annotations)

    manifest = {
        "dataset": "COCO 2017",
        "seed": SEED,
        "categories": CATEGORIES,
        "selection_policy": (
            "One annotated cat or dog per image; "
            "non-crowd and non-empty masks"
        ),
        "train": save_split(
            train_coco,
            train_annotations,
            "train",
            "train2017"
        ),
        "val": save_split(
            train_coco,
            val_annotations,
            "val",
            "train2017"
        )
    }

    del train_coco

    print("Loading COCO validation annotations...")

    test_coco = COCO(
        str(ANNOTATIONS_DIR / "instances_val2017.json")
    )

    test_annotations = []

    for category in CATEGORIES:

        samples = select_samples(
            test_coco, category, 25, rng
        )

        test_annotations.extend(samples)

    rng.shuffle(test_annotations)

    manifest["test"] = save_split(
        test_coco,
        test_annotations,
        "test",
        "val2017"
    )

    train_ids = {
        item["image_id"]
        for item in manifest["train"]
    }

    val_ids = {
        item["image_id"]
        for item in manifest["val"]
    }

    test_ids = {
        item["image_id"]
        for item in manifest["test"]
    }

    # Prevent data leakage between splits.
    assert len(train_ids) == 120
    assert len(val_ids) == 30
    assert len(test_ids) == 50

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    with open(OUTPUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=4)

    visualize_samples()

    print("\nCOCO dataset preparation completed")
    print(f"Training images: {len(train_ids)}")
    print(f"Validation images: {len(val_ids)}")
    print(f"Testing images: {len(test_ids)}")
    print("Total images: 200")
    print("Data leakage check: PASSED")


if __name__ == "__main__":
    main()
