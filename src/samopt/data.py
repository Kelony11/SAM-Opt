from pathlib import Path

import numpy as np

from PIL import Image
from torch.utils.data import Dataset


class SegmentationDataset(Dataset):

    def __init__(self, root, split="train"):

        self.root = Path(root) / split

        self.image_dir = self.root / "images"
        self.mask_dir = self.root / "masks"

        self.images = sorted(
            self.image_dir.glob("*.png")
        )

        if not self.images:
            raise ValueError(
                f"No images found in {self.image_dir}"
            )

        for image_path in self.images:
            if not (self.mask_dir / image_path.name).exists():
                raise FileNotFoundError(
                    f"Missing mask for {image_path.name}"
                )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]
        mask_path = self.mask_dir / image_path.name

        image = np.array(
            Image.open(image_path).convert("RGB")
        )

        mask = np.array(
            Image.open(mask_path).convert("L")
        )

        # Convert mask values from 0/255 to 0/1.
        mask = (mask > 0).astype(np.float32)

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Image and mask mismatch: {image_path.name}"
            )

        return image, mask
