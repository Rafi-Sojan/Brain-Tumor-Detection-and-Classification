# Research results

## Notebook execution

All five numbered notebooks were executed in order against the local dataset. Their 26 code cells have saved execution counts and no stored errors; generated plots are embedded in the notebook outputs and also saved as files under `results/`. Notebook 04 writes its separate fresh checkpoint before notebook 05 generates Grad-CAM artifacts from it.

## Dataset and split audit

The verified Figshare v5 release contains 3,064 MRI images from 233 patients: 1,426 glioma, 708 meningioma, and 930 pituitary examples. The saved patient-level split contains 2,134 training images from 163 patients, 451 validation images from 35 patients, and 479 held-out test images from 35 patients. Pairwise audits found no shared patients and no exact image-hash overlap between partitions.

## Held-out baseline checkpoint results

The documented EfficientNet-B0 run trained for ten epochs with a frozen ImageNet-pretrained backbone. Its best validation accuracy was 0.8891 at epoch 10, with validation loss 0.2826. On the untouched test split, accuracy was 0.8017 and macro-F1 was 0.7898.

| Class | Precision | Recall | F1 | Test slices |
|---|---:|---:|---:|---:|
| Glioma | 0.8069 | 0.8704 | 0.8374 | 216 |
| Meningioma | 0.6975 | 0.6803 | 0.6888 | 122 |
| Pituitary | 0.8898 | 0.8014 | 0.8433 | 141 |

The confusion matrix, class metrics, reliability plot, and corruption comparison are produced in `03_validation.ipynb` and saved under `results/validation/`. Meningioma has the lowest F1 and is most often confused with glioma.

## Fresh notebook training run

Notebook `04_baseline_model_training.ipynb` completed a separate ten-epoch GPU run and saved its checkpoint at `results/baseline_model_training/best.pt`. The best validation checkpoint reached 0.8825 accuracy, 0.8646 macro-F1, and validation loss 0.2846 at epoch 10. Its validation class F1 scores were 0.8819 for glioma, 0.7400 for meningioma, and 0.9720 for pituitary. The test partition was not used in this notebook's training or checkpoint selection. Training history, validation metrics, and curves are saved alongside the checkpoint.

## Calibration and controlled image changes

| Measure | Result |
|---|---:|
| Expected calibration error | 0.0423 |
| Multiclass Brier score | 0.2537 |
| Negative log-likelihood | 0.4304 |
| Brightness accuracy / macro-F1 | 0.7683 / 0.7664 |
| Contrast accuracy / macro-F1 | 0.7808 / 0.7714 |
| Gaussian-noise accuracy / macro-F1 | 0.3841 / 0.3208 |

The Gaussian-noise perturbation caused a substantial performance drop. These controlled changes are internal stress checks; they are not external validation.

## Generated visual artifacts

The numbered notebooks save figures and examples under these paths:

- `results/preprocessing/`: input transformation plots.
- `results/eda/`: class, split, resolution, and patient-count plots.
- `results/validation/`: confusion, class metric, calibration, and corruption plots.
- `results/baseline_model_training/`: fresh-run checkpoint, validation metrics, history, and curves.
- `results/gradcam/`: held-out class heat maps, overlays, and comparison panel.
- `results/filters/`: EfficientNet-B0 stem-filter visualization.
- `results/images/grayscale/`: exported grayscale MRI examples.
- `results/architecture/` and `results/system_design/`: architecture and service-design diagrams.

The current baseline is a slice-level result from one public source. External validation, patient-level prediction aggregation, and clinical evaluation remain outstanding.
