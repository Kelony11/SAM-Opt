import pytest
import torch

from src.samopt.losses import (
    get_loss_function,
    tversky_loss
)


LOSS_NAMES = [
    "focal_dice",
    "bce",
    "bce_dice",
    "tversky"
]


@pytest.mark.parametrize("name", LOSS_NAMES)
def test_perfect_prediction(name):

    targets = torch.tensor([
        [[[1.0, 0.0],
          [0.0, 1.0]]]
    ])

    logits = (targets * 2.0 - 1.0) * 20.0

    loss_fn = get_loss_function(name)

    loss = loss_fn(logits, targets)

    assert loss.item() < 1e-5


@pytest.mark.parametrize("name", LOSS_NAMES)
def test_wrong_prediction_has_higher_loss(name):

    targets = torch.tensor([
        [[[1.0, 0.0],
          [0.0, 1.0]]]
    ])

    good_logits = (targets * 2.0 - 1.0) * 10.0

    bad_logits = -good_logits

    loss_fn = get_loss_function(name)

    good_loss = loss_fn(good_logits, targets)
    bad_loss = loss_fn(bad_logits, targets)

    assert bad_loss > good_loss


@pytest.mark.parametrize("name", LOSS_NAMES)
def test_gradient_flow(name):

    logits = torch.randn(
        2, 1, 8, 8,
        requires_grad=True
    )

    targets = torch.randint(
        0, 2, (2, 1, 8, 8)
    ).float()

    loss_fn = get_loss_function(name)

    loss = loss_fn(logits, targets)

    assert torch.isfinite(loss)

    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


@pytest.mark.parametrize("name", LOSS_NAMES)
def test_empty_mask_is_finite(name):

    logits = torch.zeros((1, 1, 8, 8))
    targets = torch.zeros((1, 1, 8, 8))

    loss_fn = get_loss_function(name)

    loss = loss_fn(logits, targets)

    assert torch.isfinite(loss)


def test_tversky_false_negative_penalty():

    targets = torch.tensor([
        [[[1.0, 1.0],
          [0.0, 0.0]]]
    ])

    # One false negative
    under_prediction = torch.tensor([
        [[[20.0, -20.0],
          [-20.0, -20.0]]]
    ])

    # One false positive
    over_prediction = torch.tensor([
        [[[20.0, 20.0],
          [20.0, -20.0]]]
    ])

    under_loss = tversky_loss(
        under_prediction, targets
    )

    over_loss = tversky_loss(
        over_prediction, targets
    )

    assert under_loss > over_loss


def test_invalid_loss_name():

    with pytest.raises(ValueError):
        get_loss_function("invalid")


def test_shape_mismatch():

    loss_fn = get_loss_function("bce")

    with pytest.raises(ValueError):

        loss_fn(
            torch.zeros((1, 1, 8, 8)),
            torch.zeros((1, 1, 4, 4))
        )
