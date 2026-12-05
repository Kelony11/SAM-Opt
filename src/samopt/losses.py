import torch
import torch.nn.functional as F


EPSILON = 1e-6


def prepare_inputs(logits, targets):

    if logits.shape != targets.shape:
        raise ValueError(
            "Logits and targets must have identical shapes"
        )

    if logits.ndim < 2:
        raise ValueError("Expected batched mask tensors")

    targets = targets.to(
        device=logits.device,
        dtype=logits.dtype
    )

    return logits, targets


# Binary Cross-Entropy Loss
def bce_loss(logits, targets):

    logits, targets = prepare_inputs(logits, targets)

    return F.binary_cross_entropy_with_logits(
        logits, targets
    )


# Dice Loss
def dice_loss(logits, targets):

    logits, targets = prepare_inputs(logits, targets)

    probs = torch.sigmoid(logits)

    probs = probs.flatten(start_dim=1)
    targets = targets.flatten(start_dim=1)

    intersection = (probs * targets).sum(dim=1)

    denominator = (
        probs.sum(dim=1) + targets.sum(dim=1)
    )

    dice = (
        (2.0 * intersection + EPSILON)
        / (denominator + EPSILON)
    )

    return 1.0 - dice.mean()


# Focal Loss
def focal_loss(
    logits,
    targets,
    alpha=0.25,
    gamma=2.0
):

    logits, targets = prepare_inputs(logits, targets)

    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        reduction="none"
    )

    pt = torch.exp(-bce)

    alpha_t = (
        alpha * targets
        + (1.0 - alpha) * (1.0 - targets)
    )

    loss = alpha_t * (1.0 - pt).pow(gamma) * bce

    return loss.mean()


# Tversky Loss
def tversky_loss(
    logits,
    targets,
    alpha=0.3,
    beta=0.7
):

    logits, targets = prepare_inputs(logits, targets)

    probs = torch.sigmoid(logits)

    probs = probs.flatten(start_dim=1)
    targets = targets.flatten(start_dim=1)

    true_positive = (
        probs * targets
    ).sum(dim=1)

    false_positive = (
        probs * (1.0 - targets)
    ).sum(dim=1)

    false_negative = (
        (1.0 - probs) * targets
    ).sum(dim=1)

    tversky = (
        true_positive + EPSILON
    ) / (
        true_positive
        + alpha * false_positive
        + beta * false_negative
        + EPSILON
    )

    return 1.0 - tversky.mean()


# BCE + Dice
def bce_dice_loss(logits, targets):

    return (
        bce_loss(logits, targets)
        + dice_loss(logits, targets)
    )


# Reference SAM mask loss
def focal_dice_loss(logits, targets):

    return (
        20.0 * focal_loss(logits, targets)
        + dice_loss(logits, targets)
    )


LOSS_FUNCTIONS = {
    "focal_dice": focal_dice_loss,
    "bce": bce_loss,
    "bce_dice": bce_dice_loss,
    "tversky": tversky_loss
}


def get_loss_function(name):

    if name not in LOSS_FUNCTIONS:
        raise ValueError(
            f"Unknown loss function: {name}"
        )

    return LOSS_FUNCTIONS[name]
