import numpy as np


def segmentation_metrics(prediction, ground_truth):

    prediction = np.asarray(prediction, dtype=bool)
    ground_truth = np.asarray(ground_truth, dtype=bool)

    if prediction.shape != ground_truth.shape:
        raise ValueError("Prediction and ground truth shapes differ")

    tp = np.count_nonzero(prediction & ground_truth)
    tn = np.count_nonzero(~prediction & ~ground_truth)
    fp = np.count_nonzero(prediction & ~ground_truth)
    fn = np.count_nonzero(~prediction & ground_truth)

    def safe_divide(numerator, denominator):
        return float(numerator / denominator) if denominator else 0.0

    iou = safe_divide(tp, tp + fp + fn)

    dice = safe_divide(2 * tp, 2 * tp + fp + fn)

    accuracy = safe_divide(
        tp + tn, tp + tn + fp + fn
    )

    precision = safe_divide(tp, tp + fp)

    recall = safe_divide(tp, tp + fn)

    return {
        "iou": iou,
        "dice": dice,
        "pixel_accuracy": accuracy,
        "precision": precision,
        "recall": recall
    }
