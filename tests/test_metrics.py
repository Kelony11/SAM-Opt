import numpy as np
import pytest

from src.samopt.metrics import segmentation_metrics


def test_perfect_prediction():

    mask = np.array([
        [1, 0],
        [0, 1]
    ])

    results = segmentation_metrics(mask, mask)

    for value in results.values():
        assert value == 1.0


def test_completely_wrong_prediction():

    ground_truth = np.array([
        [1, 0],
        [0, 1]
    ])

    prediction = 1 - ground_truth

    results = segmentation_metrics(
        prediction, ground_truth
    )

    assert results["iou"] == 0.0
    assert results["dice"] == 0.0
    assert results["pixel_accuracy"] == 0.0


def test_partial_overlap():

    ground_truth = np.array([
        [1, 1],
        [0, 0]
    ])

    prediction = np.array([
        [1, 0],
        [1, 0]
    ])

    results = segmentation_metrics(
        prediction, ground_truth
    )

    assert results["iou"] == pytest.approx(1 / 3)
    assert results["dice"] == pytest.approx(0.5)
    assert results["pixel_accuracy"] == pytest.approx(0.5)
    assert results["precision"] == pytest.approx(0.5)
    assert results["recall"] == pytest.approx(0.5)


def test_empty_prediction():

    prediction = np.zeros((2, 2))

    ground_truth = np.ones((2, 2))

    results = segmentation_metrics(
        prediction, ground_truth
    )

    assert results["iou"] == 0.0
    assert results["dice"] == 0.0
    assert results["precision"] == 0.0
    assert results["recall"] == 0.0


def test_shape_mismatch():

    with pytest.raises(ValueError):

        segmentation_metrics(
            np.zeros((2, 2)),
            np.zeros((3, 3))
        )
