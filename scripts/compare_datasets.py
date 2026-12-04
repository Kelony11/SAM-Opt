import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "docs/cross_dataset_results"

OUTPUT.mkdir(parents=True, exist_ok=True)


experiments = [
    (
        "Original SAM",
        "Oxford",
        "baseline_evaluation/oxford_test"
    ),
    (
        "Original SAM",
        "COCO",
        "baseline_evaluation/coco_test"
    ),
    (
        "Oxford-trained SAM",
        "Oxford",
        "fine_tuned_evaluation/bce_dice_best_oxford_test"
    ),
    (
        "Oxford-trained SAM",
        "COCO",
        "fine_tuned_evaluation/bce_dice_best_coco_test"
    ),
    (
        "COCO-trained SAM",
        "Oxford",
        "fine_tuned_evaluation/coco_bce_dice_best_oxford_test"
    ),
    (
        "COCO-trained SAM",
        "COCO",
        "fine_tuned_evaluation/coco_bce_dice_best_coco_test"
    )
]


def main():

    records = []
    reference_images = {}

    manifests = {
        "Oxford": (
            ROOT / "data/processed/oxford_pets/manifest.json"
        ),
        "COCO": (
            ROOT / "data/processed/coco_pets/manifest.json"
        )
    }

    for dataset, path in manifests.items():

        with open(path) as f:
            manifest = json.load(f)

        reference_images[dataset] = {
            item["filename"]
            for item in manifest["test"]
        }

        assert len(reference_images[dataset]) == 50

    for model, dataset, folder in experiments:

        path = RESULTS / folder

        with open(path / "summary.json") as f:
            summary = json.load(f)

        per_image = pd.read_csv(
            path / "per_image_metrics.csv"
        )

        # Verify consistent test conditions.
        assert summary["split"] == "test"
        assert summary["samples"] == 50
        assert summary["prompt"] == (
            "ground_truth_bounding_box"
        )
        assert summary["multimask_output"] is False

        assert len(per_image) == 50
        assert per_image["image"].is_unique

        assert set(per_image["image"]) == (
            reference_images[dataset]
        )

        assert abs(
            per_image["iou"].mean()
            - summary["mean_iou"]
        ) < 1e-6

        records.append({
            "Model": model,
            "Dataset": dataset,
            "mIoU (%)": summary["mean_iou"] * 100,
            "Dice (%)": summary["mean_dice"] * 100,
            "Accuracy (%)": (
                summary["mean_pixel_accuracy"] * 100
            ),
            "Precision (%)": (
                summary["mean_precision"] * 100
            ),
            "Recall (%)": summary["mean_recall"] * 100,
            "Time (s)": (
                summary["mean_inference_time_seconds"]
            )
        })

        # Retain individual image results.
        filename = (
            model.lower().replace(" ", "_")
            + "_"
            + dataset.lower()
        )

        per_image.to_csv(
            OUTPUT / f"{filename}_per_image.csv",
            index=False
        )

        with open(
            OUTPUT / f"{filename}_summary.json", "w"
        ) as f:
            json.dump(summary, f, indent=4)

    df = pd.DataFrame(records)

    baseline = (
        df[df["Model"] == "Original SAM"]
        .set_index("Dataset")["mIoU (%)"]
        .to_dict()
    )

    df["IoU Improvement (pp)"] = df.apply(
        lambda row: (
            row["mIoU (%)"]
            - baseline[row["Dataset"]]
        ),
        axis=1
    )

    df.to_csv(
        OUTPUT / "cross_dataset_comparison.csv",
        index=False
    )

    comparison = df.pivot(
        index="Model",
        columns="Dataset",
        values="mIoU (%)"
    )

    comparison = comparison.reindex(
        index=[
            "Original SAM",
            "Oxford-trained SAM",
            "COCO-trained SAM"
        ],
        columns=["Oxford", "COCO"]
    )

    print("\n===== CROSS-DATASET RESULTS =====\n")
    print(df.round(4).to_string(index=False))

    print("\n===== mIoU COMPARISON =====\n")
    print(comparison.round(2).to_string())

    comparison.to_csv(
        OUTPUT / "miou_comparison.csv"
    )

    ax = comparison.plot(
        kind="bar",
        figsize=(10, 6),
        width=0.7
    )

    ax.set_title(
        "SAM Cross-Dataset Segmentation Performance"
    )

    ax.set_ylabel("Mean IoU (%)")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 110)

    plt.xticks(rotation=0)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f%%",
            padding=3
        )

    plt.legend(title="Test Dataset")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "cross_dataset_comparison.png",
        dpi=200
    )

    plt.close()

    print("\nTest sample consistency: PASSED")
    print(f"Results saved to: {OUTPUT}")
    print("Cross-dataset comparison completed!")


if __name__ == "__main__":
    main()
