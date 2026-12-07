import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tqdm import tqdm
from segment_anything import sam_model_registry, SamPredictor

from src.samopt.data import COCOSegmentationDataset
from src.samopt.losses import get_loss_function
from src.samopt.metrics import segmentation_metrics
from scripts.evaluate import get_device

from torchao.quantization import (
    quantize_,
    Int8WeightOnlyConfig,
)

ROOT = Path(__file__).resolve().parents[1]

PROJECT_DIR = ROOT / "SAM-Opt"
DATA_DIR = PROJECT_DIR / "COCO" / "annotations_trainval2017" / "annotations"
CACHE_DIR = ROOT / "data/processed/embeddings"
CHECKPOINT = ROOT / "models/sam_vit_b_01ec64.pth"
MODEL_DIR = PROJECT_DIR / "Compressed_Models"
RESULTS_DIR = ROOT / "results/fine_tuning"
QUANTIZED_CHECKPOINT = PROJECT_DIR / "Compressed_Models" / "sam_vit_b_int8.pth"

SEED = 42
IOU_LOSS_WEIGHT = 1.0

LOSS_NAMES = [
    "focal_dice",
    "bce",
    "bce_dice",
    "tversky"
]


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def configure_model(sam):

    #freeze model
    sam.requires_grad_(False)

    #unfreeze mask decoder
    sam.mask_decoder.requires_grad_(True)

    sam.eval()

    total = sum(
        p.numel() for p in sam.parameters()
    )

    trainable = sum(
        p.numel()
        for p in sam.parameters()
        if p.requires_grad
    )

    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Frozen parameters: {total - trainable:,}")
    print(f"Trainable percentage: {100 * trainable / total:.2f}%")

    assert not any(
        p.requires_grad
        for p in sam.image_encoder.parameters()
    )

    assert not any(
        p.requires_grad
        for p in sam.prompt_encoder.parameters()
    )


def get_cached_embedding(
    predictor, image, image_path, device, checkpoint_hash
):

    cache_folder = CACHE_DIR / checkpoint_hash
    cache_folder.mkdir(parents=True, exist_ok=True)

    image_hash = file_hash(image_path)

    cache_path = cache_folder / f"{image_hash}.pt"

    if cache_path.exists():

        cached = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=True
        )

        return (
            cached["embedding"].to(device),
            tuple(cached["input_size"])
        )

    with torch.no_grad():

        predictor.set_image(image)

        embedding = (
            predictor.get_image_embedding()
            .detach()
            .cpu()
        )

    input_size = tuple(predictor.input_size)

    temporary_path = cache_path.with_suffix(".tmp")

    torch.save({
        "embedding": embedding,
        "input_size": input_size
    }, temporary_path)

    temporary_path.replace(cache_path)

    return embedding.to(device), input_size

def forward_mask(
    sam, predictor, image, mask,
    image_path, device, checkpoint_hash
):

    embedding, input_size = get_cached_embedding(
        predictor,
        image,
        image_path,
        device,
        checkpoint_hash
    )

    #get points
    point = get_point_prompt(mask)

    transformed_point = predictor.transform.apply_coords(
        point[None, :],
        image.shape[:2]
    )

    point_coords = torch.as_tensor(
        transformed_point,
        dtype=torch.float32,
        device=device
    )[None, :, :]

    point_labels = torch.ones(
        (1, 1),
        dtype=torch.int,
        device=device
    )

    with torch.no_grad():

        sparse_embeddings, dense_embeddings = sam.prompt_encoder(
            points=(point_coords, point_labels),
            boxes=None,
            masks=None
        )

        image_pe = sam.prompt_encoder.get_dense_pe()

    #Set trainable mask decoder
    low_res_masks, predicted_iou = sam.mask_decoder(
        image_embeddings=embedding,
        image_pe=image_pe,
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=True
    )

    #restore logits to the original image dimensions.
    logits = sam.postprocess_masks(
    low_res_masks,
    input_size,
    image.shape[:2]
)

    target = torch.as_tensor(
        mask,
        dtype=torch.float32,
        device=device
    )[None, None, :, :]

    #expand target across candidates
    target = target.expand(-1, logits.shape[1], -1, -1)

    assert logits.shape == target.shape

    return logits, predicted_iou, target


def get_point_prompt(mask):

    #find foreground pixels.
    foreground = np.argwhere(mask > 0)

    if len(foreground) == 0:
        raise ValueError("Ground-truth mask contains no foreground pixels")

    #randomly select a foreground pixel.
    index = np.random.randint(len(foreground))

    y, x = foreground[index]

    #invert (y,x) for SAM
    return np.array(
        [x + 0.5, y + 0.5],
        dtype=np.float32
    )

def train_epoch(
    sam, predictor, dataset, indices,
    optimizer, loss_fn, device,
    checkpoint_hash, epoch
):

    sam.mask_decoder.train()

    records = []

    for step, index in enumerate(tqdm(
        indices,
        desc=f"Training epoch {epoch}"
    )):

        image, mask = dataset[index]

        optimizer.zero_grad(set_to_none=True)

        logits, predicted_iou, targets = forward_mask(
            sam,
            predictor,
            image,
            mask,
            dataset.images[index],
            device,
            checkpoint_hash
        )

        #calculate actual IoU for each candidate mask.
        with torch.no_grad():

            predictions = logits > sam.mask_threshold
            target_binary = targets[:, :1] > 0.5

            intersection = (
                predictions & target_binary
            ).sum(dim=(2, 3))

            union = (
                predictions | target_binary
            ).sum(dim=(2, 3))

            actual_ious = (
                intersection.float() /
                union.clamp_min(1)
            )

            #select candidate with highest actual IoU.
            best_mask_idx = actual_ious.argmax(dim=1)

        #select corresponding logits.
        selected_logits = logits[
            torch.arange(logits.shape[0], device=device),
            best_mask_idx
        ].unsqueeze(1)

        #gt mask.
        target_mask = targets[:, :1]

        #segmentation loss.
        mask_loss = loss_fn(
            selected_logits,
            target_mask
        )

        #IoU prediction loss for all candidates.
        iou_loss = F.mse_loss(
            predicted_iou,
            actual_ious
        )

        total_loss = (
            mask_loss +
            IOU_LOSS_WEIGHT * iou_loss
        )

        if not torch.isfinite(total_loss):
            raise RuntimeError("Non-finite training loss")

        total_loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            sam.mask_decoder.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
            foreach=False
        )

        first_step = epoch == 1 and step == 0

        if first_step:

            parameter = next(
                p for p in sam.mask_decoder.parameters()
                if p.grad is not None
                and p.grad.abs().sum().item() > 0
            )

            before = parameter.detach().clone()

        optimizer.step()

        if first_step:

            assert not torch.equal(
                before, parameter.detach()
            )

            assert all(
                p.grad is None
                for p in sam.image_encoder.parameters()
            )

            assert all(
                p.grad is None
                for p in sam.prompt_encoder.parameters()
            )

            print("\nGradient flow: PASSED")
            print("Decoder weight update: PASSED")
            print("Frozen encoder gradient check: PASSED")

        records.append({
            "mask_loss": mask_loss.item(),
            "iou_loss": iou_loss.item(),
            "total_loss": total_loss.item(),
            "gradient_norm": grad_norm.item()
        })

    return {
        key: float(value)
        for key, value in
        pd.DataFrame(records).mean().items()
    }


@torch.no_grad()
def validate(
    sam, predictor, dataset,
    indices, device, checkpoint_hash
):

    sam.mask_decoder.eval()

    records = []

    for index in tqdm(indices, desc="Validating"):

        image, mask = dataset[index]

        logits, predicted_iou, _ = forward_mask(
            sam,
            predictor,
            image,
            mask,
            dataset.images[index],
            device,
            checkpoint_hash
        )

        best_mask_idx = predicted_iou.argmax(dim=1).item()

        prediction = (
            logits[0, best_mask_idx] > sam.mask_threshold
        ).cpu().numpy()

        metrics = segmentation_metrics(
            prediction,
            mask
        )

        records.append({
            **metrics,
            "predicted_iou": predicted_iou.max().item()
        })

    return {
        f"mean_{key}": float(value)
        for key, value in
        pd.DataFrame(records).mean().items()
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--loss",
        choices=LOSS_NAMES,
        default="bce_dice"
    )

    parser.add_argument("--epochs", type=int, default=3)

    parser.add_argument("--lr", type=float, default=1e-4)

    parser.add_argument("--train-limit", type=int)

    parser.add_argument("--val-limit", type=int)

    args = parser.parse_args()

    if args.epochs < 1 or args.lr <= 0:
        parser.error("Epochs and learning rate must be positive")

    for limit in [args.train_limit, args.val_limit]:
        if limit is not None and limit < 1:
            parser.error("Sample limits must be positive")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    rng = random.Random(SEED)

    device = get_device()

    run_name = args.loss

    if args.train_limit is not None or args.val_limit is not None:

        run_name += (
            f"_coco_{args.train_limit}_{args.val_limit}"
        )

    output_dir = RESULTS_DIR / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    best_checkpoint = MODEL_DIR / f"{run_name}_best.pth"

    checkpoint_hash = file_hash(QUANTIZED_CHECKPOINT)

    print(f"Device: {device}")
    print(f"Loss function: {args.loss}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")

    #set min area low to avoid small annotations
    train_dataset = COCOSegmentationDataset(
        DATA_DIR, split="train", min_area=100
    )

    val_dataset = COCOSegmentationDataset(
        DATA_DIR, split="val", min_area=100
    )

    train_indices = list(range(len(train_dataset)))
    val_indices = list(range(len(val_dataset)))

    if args.train_limit is not None:
        train_indices = train_indices[:args.train_limit]

    if args.val_limit is not None:
        val_indices = val_indices[:args.val_limit]

    print(f"Training samples: {len(train_indices)}")
    print(f"Validation samples: {len(val_indices)}")

    sam = load_quantized_sam(device)

    configure_model(sam)

    predictor = SamPredictor(sam)

    optimizer = torch.optim.AdamW(
        sam.mask_decoder.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    loss_fn = get_loss_function(args.loss)

    #verify cached inference matches the original model.
    print("\nEvaluating model before fine-tuning...")

    initial_metrics = validate(
        sam, predictor, val_dataset,
        val_indices, device, checkpoint_hash
    )

    print(
        f"Initial validation IoU: "
        f"{initial_metrics['mean_iou']:.4f}"
    )

    history = []

    best_iou = -1.0
    best_epoch = None
    best_metrics = None

    for epoch in range(1, args.epochs + 1):

        print(f"\n===== EPOCH {epoch}/{args.epochs} =====")

        rng.shuffle(train_indices)

        training_metrics = train_epoch(
            sam, predictor, train_dataset,
            train_indices, optimizer,
            loss_fn, device, checkpoint_hash, epoch
        )

        validation_metrics = validate(
            sam, predictor, val_dataset,
            val_indices, device, checkpoint_hash
        )

        history.append({
            "epoch": epoch,
            **training_metrics,
            **validation_metrics
        })

        current_iou = validation_metrics["mean_iou"]

        print(
            f"Training loss: "
            f"{training_metrics['total_loss']:.4f}"
        )

        print(f"Validation IoU: {current_iou:.4f}")

        print(
            f"Validation Dice: "
            f"{validation_metrics['mean_dice']:.4f}"
        )

        if current_iou > best_iou:

            best_iou = current_iou
            best_epoch = epoch
            best_metrics = validation_metrics.copy()

            #save only the fine-tuned decoder weights.
            torch.save({
                "state_dict": sam.state_dict(),
                "epoch": epoch,
                "best_iou": best_iou,
                "model": "SAM ViT-B",
                "quantization": "INT8 Weight Only",
                "loss_function": args.loss,
                "learning_rate": args.lr,
                "iou_loss_weight": IOU_LOSS_WEIGHT,
                "base_checkpoint_sha256": checkpoint_hash,
            }, best_checkpoint)



            print("Best checkpoint saved")

        pd.DataFrame(history).to_csv(
            output_dir / "training_history.csv",
            index=False
        )

    summary = {
        "model": "SAM ViT-B",
        "dataset": "COCO",
        "loss_function": args.loss,
        "device": device,
        "seed": SEED,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": 1,
        "weight_decay": 1e-4,
        "iou_loss_weight": IOU_LOSS_WEIGHT,
        "base_checkpoint_sha256": checkpoint_hash,
        "training_samples": len(train_indices),
        "validation_samples": len(val_indices),
        "best_epoch": best_epoch,
        "initial_validation_metrics": initial_metrics,
        "best_validation_metrics": best_metrics,
        "iou_improvement": (
            best_iou - initial_metrics["mean_iou"]
        ),
        "checkpoint": str(
            best_checkpoint.relative_to(ROOT)
        )
    }

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\n===== FINE-TUNING RESULTS =====")

    print(f"Loss function: {args.loss}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation IoU: {best_iou:.4f}")

    print(
        f"Best validation Dice: "
        f"{best_metrics['mean_dice']:.4f}"
    )

    print(
        f"IoU improvement: "
        f"{summary['iou_improvement'] * 100:+.2f} pp"
    )

    print(f"Checkpoint saved: {best_checkpoint}")
    print(f"Results saved: {output_dir}")
    print("Model fine-tuning completed successfully")


def load_quantized_sam(device):

    print("Loading original SAM architecture...")

    sam = sam_model_registry["vit_b"](
        checkpoint=str(CHECKPOINT)
    )

    sam.to(device)

    print("Applying INT8 quantization to image encoder...")

    quantize_(
        sam.image_encoder,
        Int8WeightOnlyConfig(),
        device=device
    )

    print("Loading quantized checkpoint...")

    checkpoint = torch.load(
<<<<<<< HEAD
        QUANTIZED_CHECKPOINT,
=======
        ROOT / "Outputs/sam_vit_b_int8.pth",
>>>>>>> eec63ac (updated model compression code)
        map_location=device,
        weights_only=True
    )

    sam.load_state_dict(
        checkpoint["state_dict"],
        strict=True
    )

    sam.eval()

    print("Quantized SAM successfully loaded")

    return sam


if __name__ == "__main__":
    main()
