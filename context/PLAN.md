# Phase 1 Implementation Plan

## Source and interpretation

This plan is based on the user-provided planning document for the repository. It is maintained here as the project plan of record. The original plan described TensorFlow/Keras; the approved implementation framework is now PyTorch. The scientific scope and acceptance standards remain unchanged.

## Operating instructions

1. Inspect the repository before changing it.
2. Preserve working code and conventions; avoid unnecessary rewrites.
3. Work incrementally and report evidence after each milestone.
4. Keep data paths and hyperparameters configurable.
5. Never invent metrics, counts, sample outputs, or successful training.
6. Keep raw MRI data, private metadata, checkpoints, secrets, and credentials out of Git.
7. Prefer typed, readable Python, small reusable modules, and deterministic tests.
8. Do not automatically download large datasets, start lengthy training, deploy services, or send external messages.
9. Ask for confirmation before resource-intensive work.

## Phase 1 scope

Phase 1 establishes a reproducible initial implementation and feasibility baseline for a three-class research classifier. It includes:

- dataset provenance, problem definition, literature, methodology, and feasibility documentation;
- robust ingestion of the original CE-MRI Figshare MATLAB records;
- image, label, patient-ID, dimension, and integrity validation;
- patient-disjoint train/validation/test splits and leakage audits;
- shared preprocessing with training-only augmentation;
- EfficientNet-B0 three-class classifier in PyTorch;
- reproducible training with checkpoints and configurable settings;
- accuracy, per-class precision/recall/F1, macro F1, confusion matrix, and classification report;
- Grad-CAM overlays for a trained model;
- synthetic unit tests and GitHub Actions that require neither MRI data nor a GPU;
- real initial results only after actual execution.

## Phase 2 scope — deferred

Do not implement these until Phase 1 is reviewed:

- FastAPI inference endpoints and upload UI;
- model loading, input validation, probabilities, and Grad-CAM display;
- Docker packaging, deployment, monitoring, and external validation;
- an optional fourth `no_tumor` class without a separately designed dataset and protocol.

The user later authorized pursuit through the research-validation target. Local Phase 2 implementation now includes the FastAPI service, browser UI, Docker/compose packaging, health and metrics endpoints, CI smoke workflows, calibration metrics, controlled-corruption checks, and an external-manifest validation interface. Production deployment, remote workflow confirmation, and a real second-dataset validation run remain open.

## Milestones and acceptance criteria

### Milestone A — repository audit and setup

Deliver configuration files, class mapping, reproducibility helpers, PyTorch dependencies, README setup instructions, and data/model/output ignore rules.

**Acceptance:** clean setup path in standard CPython 3.11, import smoke test, no secrets or large files tracked, and documented reproducibility commands.

### Milestone B — data ingestion, EDA, and leakage-safe splitting

Deliver the source-aware `.mat` parser, manifest with metadata and hashes, integrity audit, patient-level split utility, split manifests, and synthetic fixtures.

**Acceptance:** synthetic parser tests pass; the verified v5 release produced 3,064 manifest rows; splits are reproducible; patient overlap is zero; exact cross-split hash overlap is zero; labels and images align.

### Milestone C — EfficientNet-B0 and training

Use `torchvision.models.efficientnet_b0` with ImageNet weights when available, replace the classifier with Global Average Pooling-equivalent features, Dense 256, ReLU, Dropout 0.5, and three outputs. Freeze the backbone first, then optionally fine-tune selected upper layers at a lower learning rate.

**Acceptance:** model construction and synthetic forward-pass tests pass; the real-data CUDA baseline completed for 10 epochs and saved `models/best.pt` with its training history.

### Milestone D — evaluation and explainability

Evaluate once on the held-out test split after selection. Save metrics, classification report, confusion matrix, curves, and Grad-CAM examples. Inspect the actual final convolutional feature layer instead of assuming a framework-specific name.

**Acceptance:** metric tests pass; confusion labels are correct; Grad-CAM produces finite, correctly sized maps on a smoke-test model and eight overlays from real trained weights.

### Milestone E — tests and CI

Run lint and synthetic tests in GitHub Actions on Python 3.11. Keep CI independent of the MRI dataset and GPU. Keep Docker and model-validation workflows deferred until their prerequisites exist.

**Acceptance:** local lint/tests pass; workflow syntax is valid; CI does not download data or checkpoints.

## Definition of done for Phase 1

- [ ] Repository audited and existing code preserved where appropriate.
- [x] Actual dataset ingestion and patient-level split validated on downloaded files.
- [x] Class mapping and preprocessing documented.
- [x] EfficientNet-B0 builds and passes a synthetic forward pass.
- [x] Training and evaluation commands work; real results are reported only after real runs.
- [x] Grad-CAM is tested and real overlays are produced.
- [x] Local unit tests and lint pass; remote CI confirmation remains pending.
- [x] README and topic-based research documentation report reproducibility and limitations.
- [ ] No dataset, secrets, or large model artifacts are committed.
