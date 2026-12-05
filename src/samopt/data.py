from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import cv2
from pycocotools.coco import COCO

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

class COCOSegmentationDataset(Dataset):

    def __init__(
        self,
        root,
        split="train",
        min_area=100
    ):

        self.root = Path(root).parent.parent
        self.split = split
        self.min_area = min_area

        #load COCO
        annotation_file = (
            self.root
            / "annotations_trainval2017"
            / "annotations"
            / f"instances_{split}2017.json"
        )

        self.coco = COCO(str(annotation_file))

        self.image_dir = (
            self.root / f"{split}2017"
        )

        #store obj annotations
        self.annotations = []

        self.images = []

        image_ids = self.coco.getImgIds()

        for image_id in image_ids:

            annotations = self.coco.loadAnns(
                self.coco.getAnnIds(
                    imgIds=[image_id],
                    iscrowd=False
                )
            )

            image_info = self.coco.loadImgs(
                [image_id]
            )[0]

            image_path = (
                self.image_dir
                / image_info["file_name"]
            )

            for ann in annotations:

                #pass over small objects
                if ann["area"] < min_area:
                    continue

                #pass annotations without segmentations
                if not ann.get("segmentation"):
                    continue

                self.annotations.append({
                    "image_id": image_id,
                    "annotation_id": ann["id"],
                    "image_path": image_path
                })

                self.images.append(image_path)

        print(f"Loaded COCO {split} dataset")
        print(f"Object instances: {len(self.annotations)}")
        print(f"Unique images: {len(set(
            x['image_id'] for x in self.annotations
        ))}")

    def __len__(self):

        return len(self.annotations)

    def __getitem__(self, index):

        item = self.annotations[index]

        image = cv2.imread(
            str(item["image_path"])
        )

        if image is None:
            raise RuntimeError(
                f"Could not load image: {item['image_path']}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        #load obj anns
        ann = self.coco.loadAnns(
            [item["annotation_id"]]
        )[0]

        #convert RLE to bin
        mask = self.coco.annToMask(ann)

        mask = (mask > 0).astype(np.uint8)

        if mask.sum() == 0:
            raise RuntimeError(
                f"Empty mask for annotation {ann['id']}"
            )

        return image, mask

