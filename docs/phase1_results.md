# Phase 1 results

These results were produced by executed commands against the official Figshare v5 release. No counts, metrics, or images were fabricated.

## Environment

- Python: 3.13.17, standard Windows CPython in `.venv-win`
- PyTorch: 2.14.0+cu130
- torchvision: 0.29.0+cu130
- CUDA runtime: 13.0
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- Seed: 42

## Dataset audit

Source: Jun Cheng's brain tumor dataset, Figshare article version 5, DOI `10.6084/m9.figshare.1512427.v5`.

The four downloaded archive MD5 checksums matched the official Figshare API metadata. The release README reports and the parser observed:

| Property | Observed value |
|---|---:|
| Image records | 3,064 |
| Patients | 233 |
| Glioma | 1,426 |
| Meningioma | 708 |
| Pituitary | 930 |
| Image dimensions | 256×256×1 and 512×512×1 |
| Tumor masks present | 3,064 |
| Tumor borders present | 3,064 |
| Duplicate image-hash groups | 0 |

The verified source-label mapping is `1=meningioma`, `2=glioma`, and `3=pituitary`.

## Patient-disjoint split

The split was generated with seed 42 and requested fractions 70%/15%/15% for train/validation/test. Stratification was used successfully.

| Split | Images | Patients | Glioma | Meningioma | Pituitary |
|---|---:|---:|---:|---:|---:|
| Train | 2,134 | 163 | 1,016 | 486 | 632 |
| Validation | 451 | 35 | 194 | 100 | 157 |
| Test | 479 | 35 | 216 | 122 | 141 |

The split audit reported zero patient overlap and zero exact image-hash overlap for every split pair.

## Training

Command:

```powershell
python -m src.training.train --data-dir data/raw/extracted --splits-dir data/splits --pretrained --epochs 10 --batch-size 16 --num-workers 0 --device cuda
```

The run used ImageNet-pretrained EfficientNet-B0 with a frozen backbone and the configured 256-unit classification head. The best validation checkpoint was `models/best.pt`.

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.8042 | 0.7062 | 0.5706 | 0.8404 |
| 2 | 0.4893 | 0.8416 | 0.4150 | 0.8492 |
| 3 | 0.3972 | 0.8632 | 0.3703 | 0.8537 |
| 4 | 0.3763 | 0.8580 | 0.3508 | 0.8625 |
| 5 | 0.3532 | 0.8618 | 0.3148 | 0.8692 |
| 6 | 0.3215 | 0.8805 | 0.3499 | 0.8647 |
| 7 | 0.3241 | 0.8814 | 0.3092 | 0.8670 |
| 8 | 0.3173 | 0.8777 | 0.3154 | 0.8758 |
| 9 | 0.2958 | 0.8903 | 0.2981 | 0.8736 |
| 10 | 0.2914 | 0.8913 | 0.2837 | 0.8825 |

Training history and curves are saved under `results/training/`.

## Held-out test evaluation

Command:

```powershell
python -m src.evaluation.evaluation --data-dir data/raw/extracted --test-manifest data/splits/test.csv --checkpoint models/best.pt --output-dir results/evaluation --device cuda
```

| Metric | Value |
|---|---:|
| Accuracy | 0.8058 |
| Macro F1 | 0.7931 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Glioma | 0.8120 | 0.8796 | 0.8444 | 216 |
| Meningioma | 0.7034 | 0.6803 | 0.6917 | 122 |
| Pituitary | 0.8898 | 0.8014 | 0.8433 | 141 |

Confusion matrix order is `[glioma, meningioma, pituitary]`, with rows as true labels and columns as predictions:

```text
[[190, 24,  2],
 [ 27, 83, 12],
 [ 17, 11,113]]
```

Metrics, predictions, and the confusion-matrix image are saved under `results/evaluation/`.

## Grad-CAM

Command:

```powershell
python -m src.explainability.gradcam --data-dir data/raw/extracted --test-manifest data/splits/test.csv --checkpoint models/best.pt --output-dir results/gradcam --max-examples 8 --device cuda
```

Eight held-out test overlays were generated under `results/gradcam/`. The overlays are explanation aids for visual inspection, not proof of tumor localization or clinical reliability.

## Verification

- `pytest`: 20 passed
- `ruff check src app tests`: passed
- `python -m compileall -q src tests`: passed

## Limitations and next work

This is a slice-level research baseline, not a clinical diagnostic system. The dataset contains correlated slices per patient, so patient-disjoint splitting is essential but does not remove all dataset or acquisition bias. Milestone E can be closed with remote CI confirmation; Phase 2 API/UI, Docker packaging, deployment, monitoring, and external validation remain deferred.
