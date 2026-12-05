# SAM-Opt

## Research Results

### Loss Function Optimization

| Model | Validation mIoU | Test mIoU |
|---|---:|---:|
| Original SAM | 66.23% | 77.97% |
| Focal + Dice | 89.17% | 88.42% |
| BCE | 89.34% | 88.37% |
| BCE + Dice | 90.02% | 88.31% |
| Tversky | 89.98% | 88.43% |

### Dataset Generalization

| Model | Oxford Test mIoU | COCO Test mIoU |
|---|---:|---:|
| Original SAM | 77.97% | 83.72% |
| Oxford-trained SAM | 88.31% | 68.55% |
| COCO-trained SAM | 85.41% | 84.53% |

![Cross-Dataset Comparison](docs/cross_dataset_results/cross_dataset_comparison.png)

### Model Fine-Tuning

Train on Oxford-IIIT Pet:

```bash
python -m scripts.train --dataset oxford --loss bce_dice --epochs 3
```

Train on COCO:

```bash
python -m scripts.train --dataset coco --loss bce_dice --epochs 3
```

Evaluate a trained model:

```bash
python -m scripts.evaluate --dataset oxford --split test \
--decoder models/fine_tuned/bce_dice_best.pth
```

Generate cross-dataset comparisons:

```bash
python -m scripts.compare_datasets
```

### Testing

```bash
python -m pytest tests/ -v
```

### Research Documentation

See [Loss Function and Dataset Experiments](docs/LOSS_AND_DATASET_EXPERIMENTS.md)
for detailed methodology, experimental results, and limitations.
