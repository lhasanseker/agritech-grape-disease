# Grape Leaf Disease Classification

A computer vision project that classifies grapevine leaf photographs with PyTorch and EfficientNet-B0. The project measures how well a model trained on a curated dataset transfers to separately collected field photos.

## Classes

| Label | Condition |
| --- | --- |
| `downy_mildew` | Downy mildew |
| `erineum_mite` | Grape erineum mite damage |
| `healthy` | Healthy leaf |
| `powdery_mildew` | Powdery mildew |

## July 2026 baseline

| Evaluation | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Held-out test split (638 images) | 90.60% | 0.9047 |
| Best validation epoch | — | 0.8955 |

Macro F1 weights each class equally. Separate field evaluations recorded substantially lower macro F1, around 0.35–0.38 across archived runs. The original experiments also explored aspect-ratio-preserving padding and background randomization to investigate sensitivity to image composition. See the [evaluation notes](docs/evaluation.md) for the scope of these results.

## Train and evaluate

Use Python 3.11 or 3.12. The commands below use the reconstructed baseline workflow in this repository. They require a labeled image collection with independently prepared splits.

```text
data/
  train/<class_name>/*.jpg
  val/<class_name>/*.jpg
  test/<class_name>/*.jpg
  field/<class_name>/*.jpg   # optional independent evaluation
```

Use all four class names in each split. Keep images from the same leaf or capture session together to reduce leakage. Use images you have permission to process and share.

```sh
python -m pip install -r requirements.txt
python grape_leaf.py train --data data --checkpoint artifacts/model.pt
python grape_leaf.py evaluate --split data/test --checkpoint artifacts/model.pt
python grape_leaf.py evaluate --split data/field --checkpoint artifacts/model.pt
python grape_leaf.py predict --image leaf.jpg --checkpoint artifacts/model.pt
```

Training starts with ImageNet weights, trains the classifier head, then fine-tunes the network at a lower learning rate. Validation macro F1 selects the checkpoint. Evaluation reports accuracy, macro F1, and a per-class breakdown.

## Artifact availability

The original dataset and trained weights were unavailable when this portfolio repository was assembled. The historical checkpoint name was `baseline_4class_f1_9047.pt`. The commands above produce a new checkpoint. Results depend on the supplied dataset and split.
