# Project Context

## Identity and purpose

**Project:** Brain Tumor Detection and Classification

**Research objective:** Build a reproducible three-class classifier for contrast-enhanced T1-weighted brain MRI slices:

1. Glioma
2. Meningioma
3. Pituitary tumor

**Intended use:** Academic research prototype and engineering study only. The system is not a clinical diagnostic device and must not be presented as one.

**Primary model direction:** ImageNet-pretrained EfficientNet-B0 with a small classification head, implemented in PyTorch.

## Repository map

```text
configs/       Runtime, class, data, and training configuration
context/       Durable project context and planning documents
data/          Ignored raw data, processed manifests, and split artifacts
docs/          Public-facing methodology and results documentation
models/        Ignored model checkpoints and serialized artifacts
notebooks/     Exploratory and presentation notebooks
results/       Ignored metrics, plots, and explainability outputs
src/data/      MATLAB ingestion, manifests, splitting, and preprocessing
src/models/    Model definitions; EfficientNet-B0 implementation
src/training/  Training pipeline, checkpoints, and history
src/evaluation/ Evaluation metrics and plots
src/explainability/ Grad-CAM overlays
tests/         Dataset, split, preprocessing, and future model tests
```

## Data source and provenance

The planned primary source is Jun Cheng's contrast-enhanced T1-weighted MRI brain tumor dataset on Figshare:

<https://doi.org/10.6084/m9.figshare.1512427.v5>

The verified v5 release contains 3,064 slices from 233 patients across the three tumor classes. The observed class counts are 1,426 glioma, 708 meningioma, and 930 pituitary images; the records include 256×256 and 512×512 grayscale images, tumor masks, and tumor borders.

MRI data must be downloaded manually according to the source terms and placed under `data/raw/`. Data, private metadata, and generated artifacts are ignored by Git.

## Data contract

The parser accepts original Figshare MATLAB records and common nested `cjdata` variants. A valid record must provide:

- image array with finite numeric values;
- numeric source label;
- patient ID;
- image ID or a safe file-stem fallback;
- optional tumor mask and tumor-border metadata.

The manifest preserves:

`image_id`, `patient_id`, `class_label`, `source_label`, `source_file`, image dimensions, channel count, data type, mask availability, and an exact image SHA-256 hash.

The Figshare v5 README confirms the source-label mapping as `1=meningioma`, `2=glioma`, and `3=pituitary`. The parser must still retain this mapping as explicit configuration and record the observed values in the audit.

## Split and leakage policy

- Split by patient, never by individual slice.
- Default fractions: 70% train, 15% validation, 15% test by patient.
- Default seed: 42.
- Stratify by patient-level class where the patient count permits it.
- Fall back to an unstratified split only with an audit note when stratification is mathematically unavailable.
- Assert zero patient overlap across splits.
- Check exact image-hash overlap across splits.
- Do not augment before splitting.
- Keep the held-out test split untouched until final model selection is complete.

## Preprocessing contract

The PyTorch preprocessing contract is shared by training and inference:

- convert grayscale MRI arrays to RGB;
- min-max scale non-uint8 image arrays per image;
- resize to 224×224;
- apply training-only light rotation by default;
- disable horizontal flipping by default unless justified by an experiment;
- convert to tensor;
- normalize with ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`.

Any model artifact must be accompanied by the preprocessing settings and class mapping used to create it.

## Reproducibility and safety rules

- Use configuration files instead of machine-specific paths.
- Seed Python, NumPy, and PyTorch where practical.
- Record Python, PyTorch, torchvision, CUDA, configuration, seed, split identifiers, and checkpoint metadata for real runs.
- Never fabricate counts, metrics, plots, predictions, or training success.
- Do not automatically download the dataset or start lengthy GPU training.
- Do not commit MRI files, patient metadata, checkpoints, secrets, or credentials.
- Retain the research-only limitation in reports and any future UI/API.

## Current implementation boundary

Milestones A through D are complete with real-data evidence: project configuration, Figshare parsing, manifest generation, leakage-safe splitting, preprocessing, EfficientNet-B0 modeling, checkpointed training, evaluation metrics, confusion-matrix plotting, and Grad-CAM. The executed baseline is documented in `docs/phase1_results.md` and reproduced in `notebooks/milestones_a_to_d_reproducibility.ipynb`. Phase 2 now includes a local FastAPI inference service, browser UI, Docker packaging, health/metrics endpoints, and calibration/robustness tooling; external validation and production deployment remain pending.
