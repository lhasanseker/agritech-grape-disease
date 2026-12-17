# Evaluation notes

The July 2026 experiment records list a four-class EfficientNet-B0 baseline with a held-out test set of 638 images, accuracy of 0.9059561129, macro F1 of 0.9046808382, and a best validation macro F1 of 0.8955082286. The archived baseline selected a confidence threshold of 0.50.

Separate field runs recorded macro F1 values of 0.3814 and 0.3455. These figures summarize archived runs with their own evaluation settings. The large gap limits how much the held-out result tells us about performance on field photographs.

The public training script reconstructs the two-stage transfer-learning workflow. Its evaluation reports top-1 metrics across the four classes. The archived metrics are historical results, and reproducing them would also require the original images, splits, checkpoint, and evaluation configuration.
