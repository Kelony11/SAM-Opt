# SAM-Opt: Loss Function and Dataset Experiments

## 1. Objective

Investigate the effects of alternative loss functions and
dataset-specific fine-tuning on the segmentation accuracy
and generalization capabilities of SAM ViT-B.

## 2. Experimental Environment

- Language: Python 3.11.7
- Framework: PyTorch
- Hardware: Apple Silicon, 16 GB RAM
- Acceleration: Apple MPS
- Model: SAM ViT-B
- Total parameters: 93,735,472
- Trainable parameters: 4,058,340 (4.33%)
- Frozen parameters: 89,677,132 (95.67%)

## 3. Datasets

| Dataset | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Oxford-IIIT Pet | 120 | 30 | 50 | 200 |
| COCO Cat/Dog Subset | 120 | 30 | 50 | 200 |
| Total | 240 | 60 | 100 | 400 |

Both datasets were converted into binary segmentation masks.
All 400 samples passed structural validation.

One invalid Oxford test annotation (index 1858) was
excluded and replaced with a valid sample.

The COCO subset contains 100 cat images and 100 dog images.

## 4. Training Methodology

- Freeze the image encoder and prompt encoder.
- Fine-tune the mask decoder.
- Cache image embeddings to reduce repeated computation.
- Use ground-truth bounding-box prompts.
- Use single-mask prediction.
- Supervise the IoU prediction head consistently.
- Select checkpoints using validation mIoU.

Training configuration:

- Optimizer: AdamW
- Learning rate: 0.0001
- Weight decay: 0.0001
- Epochs: 3
- Batch size: 1
- Random seed: 42
- IoU auxiliary loss weight: 1.0

## 5. Loss Function Comparison

All four loss configurations were evaluated on identical
Oxford-IIIT Pet validation and test splits.

| Model | Validation mIoU | Test mIoU | Test Dice |
|---|---:|---:|---:|
| Original SAM | 66.23% | 77.97% | 86.33% |
| Focal + Dice | 89.17% | 88.42% | 93.53% |
| BCE | 89.34% | 88.37% | 93.46% |
| BCE + Dice | 90.02% | 88.31% | 93.49% |
| Tversky | 89.98% | 88.43% | 93.50% |

BCE + Dice achieved the highest validation mIoU and
was selected before held-out testing.

Tversky achieved the highest observed test mIoU
and recall, although the differences between the
fine-tuned models were small.

The Focal + Dice reference uses a 20:1 weighting
based on the original SAM mask-loss configuration.
It does not reproduce the complete original training
procedure.

## 6. Precision and Recall Tradeoffs

| Model | Test Precision | Test Recall |
|---|---:|---:|
| Original SAM | 95.56% | 79.27% |
| Focal + Dice | 96.19% | 91.52% |
| BCE | 96.65% | 91.12% |
| BCE + Dice | 96.26% | 91.41% |
| Tversky | 94.59% | 93.17% |

Tversky increased recall by 13.90 percentage points
relative to the original SAM, with a small reduction
in precision.

## 7. Cross-Dataset Experiments

BCE + Dice was kept fixed to investigate the effects
of changing the training dataset.

| Model | Oxford Test mIoU | COCO Test mIoU |
|---|---:|---:|
| Original SAM | 77.97% | 83.72% |
| Oxford-trained SAM | 88.31% | 68.55% |
| COCO-trained SAM | 85.41% | 84.53% |

![Cross-Dataset Comparison](cross_dataset_results/cross_dataset_comparison.png)

### Key Findings

- Oxford-specific fine-tuning improved Oxford test
  mIoU by 10.34 percentage points.

- Oxford-specific fine-tuning reduced COCO test
  mIoU by 15.17 percentage points, demonstrating
  negative cross-dataset transfer.

- COCO-specific fine-tuning improved Oxford test
  mIoU by 7.44 percentage points and COCO test
  mIoU by 0.82 percentage points.

- The COCO-trained model achieved the highest
  equally weighted average test mIoU of 84.97%
  across the two datasets.

## 8. Testing and Validation

- 24 automated unit tests passed.
- Four loss configurations passed GPU gradient tests.
- Mask decoder weight updates were verified.
- Frozen encoder gradient checks passed.
- Fine-tuned checkpoint reloading was verified.
- All model comparisons used identical test images
  within each dataset.

## 9. Limitations

- Experiments used relatively small dataset subsets.
- Only one random seed was evaluated.
- Ground-truth bounding boxes were used as prompts.
- Results measure prompted segmentation rather than
  fully automatic segmentation.
- Annotation conventions differ between the datasets.
- Statistical significance between loss functions
  was not established.
- Inference timing differences require repeated,
  controlled benchmarking.
- Decoder-only checkpoints require the original
  frozen model weights and do not constitute
  full-model compression.

## 10. Conclusion

Fine-tuning only 4.33% of SAM's parameters improved
segmentation performance on the Oxford-IIIT Pet test
subset across all four loss configurations.

BCE + Dice achieved the highest validation mIoU,
while Tversky demonstrated a favorable recall tradeoff.

The cross-dataset experiments show that dataset-specific
fine-tuning can improve in-domain performance while
reducing generalization to another dataset.

COCO-based fine-tuning produced the most balanced
performance across the two evaluated test subsets.

## Reference

Kirillov et al., Segment Anything, 2023.

https://arxiv.org/abs/2304.02643

Original implementation:
https://github.com/facebookresearch/segment-anything
