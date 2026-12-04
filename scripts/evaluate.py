import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from tqdm import tqdm
from segment_anything import sam_model_registry, SamPredictor

from src.samopt.data import SegmentationDataset
from src.samopt.metrics import segmentation_metrics


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed/oxford_pets"
CHECKPOINT = ROOT / "models/sam_vit_b_01ec64.pth"
OUTPUT_DIR = ROOT / "results/baseline_evaluation"


def get_device():

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def synchronize(device):

    if device == "cuda":
        torch.cuda.synchronize()

    elif device == "mps":
        torch.mps.synchronize()


def get_bounding_box(mask):

    y, x = np.where(mask > 0)

    if len(x) == 0:
        raise ValueError("Empty foreground mask")

    return np.array(
        [x.min(), y.min(), x.max(), y.max()],
        dtype=np.float32
    )


def predict_mask(predictor, image, box):

    with torch.inference_mode():

        predictor.set_image(image)

        masks, scores, _ = predictor.predict(
            box=box,
            multimask_output=False
        )

    return masks[0], float(scores[0])


def save_visualization(samples, output_dir):

    fig, axes = plt.subplots(
        len(samples), 4,
        figsize=(16, 4 * len(samples)),
        squeeze=False
    )

    for i, sample in enumerate(samples):

        image, ground_truth, prediction, iou = sample

        overlay = image.copy()

        overlay[prediction] = (
            0.5 * image[prediction]
            + 0.5 * np.array([0, 255, 0])
        ).astype(np.uint8)

        axes[i, 0].imshow(image)
        axes[i, 0].set_title("Original Image")

        axes[i, 1].imshow(
            ground_truth, cmap="gray", vmin=0, vmax=1
        )
        axes[i, 1].set_title("Ground Truth")

        axes[i, 2].imshow(
            prediction, cmap="gray", vmin=0, vmax=1
        )
        axes[i, 2].set_title(f"Prediction: IoU={iou:.4f}")

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title("Prediction Overlay")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        output_dir / "evaluation_samples.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--decoder",
        type=Path,
        default=None,
        help="Path to fine-tuned mask decoder checkpoint"
    )

    parser.add_argument(
        "--dataset",
        choices=["oxford", "coco"],
        default="oxford"
    )

    args = parser.parse_args()

    if args.dataset == "oxford":
        data_dir = ROOT / "data/processed/oxford_pets"
        dataset_name = "Oxford-IIIT Pet"
    else:
        data_dir = ROOT / "data/processed/coco_pets"
        dataset_name = "COCO 2017 (cat/dog subset)"


    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    device = get_device()

    decoder_path = args.decoder

    if decoder_path is not None:
        decoder_path = decoder_path.resolve()

        if not decoder_path.is_file():
            raise FileNotFoundError(decoder_path)

        model_name = f"SAM ViT-B ({decoder_path.stem})"

        output_root = ROOT / "results/fine_tuned_evaluation"

        run_name = run_name = (
    f"{decoder_path.stem}_{args.dataset}_{args.split}"
)

    else:
        model_name = "SAM ViT-B"
        output_root = OUTPUT_DIR
        run_name = run_name = f"{args.dataset}_{args.split}"

    if args.limit is not None:
        run_name += f"_smoke_{args.limit}"

    output_dir = output_root / run_name
    output_dir.mkdir(parents=True, exist_ok=True)


    print(f"Device: {device}")
    print(f"Model: {model_name}")
    print(f"Dataset split: {args.split}")

    dataset = SegmentationDataset(
        data_dir,
        split=args.split
    )

    sample_count = len(dataset)

    if args.limit is not None:
        sample_count = min(sample_count, args.limit)

    print(f"Evaluation samples: {sample_count}")

    print("Loading pretrained SAM...")

    sam = sam_model_registry["vit_b"](
        checkpoint=str(CHECKPOINT)
    )

    if decoder_path is not None:
        print(f"Loading fine-tuned decoder: {decoder_path}")

        decoder_weights = torch.load(
            decoder_path,
            map_location="cpu",
            weights_only=True
        )

        sam.mask_decoder.load_state_dict(
            decoder_weights,
            strict=True
        )

        print("Fine-tuned decoder loaded successfully")

    sam.to(device=device)
    sam.eval()

    predictor = SamPredictor(sam)

    # Warm up the model before measuring latency.
    image, mask = dataset[0]

    predict_mask(
        predictor, image, get_bounding_box(mask)
    )

    synchronize(device)

    records = []
    visual_samples = []

    for index in tqdm(
        range(sample_count),
        desc="Evaluating SAM"
    ):

        image, ground_truth = dataset[index]

        box = get_bounding_box(ground_truth)

        synchronize(device)
        start = time.perf_counter()

        prediction, predicted_iou = predict_mask(
            predictor, image, box
        )

        synchronize(device)
        elapsed = time.perf_counter() - start

        metrics = segmentation_metrics(
            prediction, ground_truth
        )

        records.append({
            "image": dataset.images[index].name,
            **metrics,
            "predicted_iou": predicted_iou,
            "inference_time_seconds": elapsed
        })

        if len(visual_samples) < 4:
            visual_samples.append((
                image,
                ground_truth,
                prediction,
                metrics["iou"]
            ))

    df = pd.DataFrame(records)

    df.to_csv(
        output_dir / "per_image_metrics.csv",
        index=False
    )

    summary = {
        "model": model_name,
        "decoder_checkpoint": (
            decoder_path.name
            if decoder_path is not None
            else None
        ),
        "dataset": dataset_name,
        "split": args.split,
        "device": device,
        "samples": len(df),
        "prompt": "ground_truth_bounding_box",
        "multimask_output": False,
        "mean_iou": float(df["iou"].mean()),
        "mean_dice": float(df["dice"].mean()),
        "mean_pixel_accuracy": float(
            df["pixel_accuracy"].mean()
        ),
        "mean_precision": float(df["precision"].mean()),
        "mean_recall": float(df["recall"].mean()),
        "mean_predicted_iou": float(
            df["predicted_iou"].mean()
        ),
        "mean_inference_time_seconds": float(
            df["inference_time_seconds"].mean()
        )
    }

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    save_visualization(visual_samples, output_dir)

    print("\n===== BASELINE EVALUATION RESULTS =====")

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print(f"\nResults saved to: {output_dir}")
    print("Model evaluation completed successfully")


if __name__ == "__main__":
    main()
