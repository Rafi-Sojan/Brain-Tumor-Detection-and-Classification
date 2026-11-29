# Project Status

**Status date:** 2026-11-30

## Completed

- Repository scaffold audited and documented.
- TensorFlow/Keras dependency direction replaced with PyTorch/torchvision.
- Official Figshare v5 dataset downloaded, checksum-verified, extracted, parsed, and audited.
- Manifest generated for all 3,064 images with patient IDs, dimensions, mask metadata, and exact image hashes.
- Patient-disjoint train/validation/test splits generated with zero patient and hash overlap.
- Shared PyTorch preprocessing contract added and used for training, evaluation, and Grad-CAM.
- EfficientNet-B0 model, checkpointed training, evaluation metrics, confusion-matrix plotting, and Grad-CAM utilities executed on real data.
- Real checkpoint saved to `models/best.pt`.
- Real training history/curves, test metrics/predictions/confusion matrix, and eight Grad-CAM overlays saved under `results/`.
- Five numbered notebooks for preprocessing, exploratory data analysis, validation, baseline training, and Grad-CAM executed with outputs stored in each file.
- FastAPI inference service returns a grayscale scan and optional Grad-CAM overlay through the browser upload UI; health/readiness probes and process-local monitoring counters are implemented.
- Dockerfile, compose configuration, and active Docker/model-validation GitHub workflows added.
- Local validation tooling added for calibration, controlled corruptions, and future external manifests.
- Formal function docstrings and project documentation completed.
- Local verification passed: 24 tests and Ruff. The full test run used a workspace-local pytest temp directory because the sandbox cannot enumerate the global temp directory.

## Real-data evidence

- Dataset: 3,064 images from 233 patients; class counts are glioma 1,426, meningioma 708, pituitary 930.
- Split: train 2,134 / validation 451 / test 479 images; patient counts 163 / 35 / 35.
- Training: 10 epochs, ImageNet-pretrained EfficientNet-B0, frozen backbone, batch size 16, CUDA.
- Held-out test accuracy: 0.8017.
- Held-out macro-F1: 0.7898.

## Phase 2 validation evidence

- Expected calibration error: 0.0423.
- Multiclass Brier score: 0.2537.
- Negative log likelihood: 0.4304.
- Brightness-shift accuracy/macro-F1: 0.7683 / 0.7664.
- Contrast-shift accuracy/macro-F1: 0.7808 / 0.7714.
- Gaussian-noise accuracy/macro-F1: 0.3841 / 0.3208.

The complete results are in `docs/results.md`; architecture and interface flow are in `docs/architecture.md` and `docs/system_design.md`.

The notebook rerun used the same seed, splits, model configuration, and CUDA device as the earlier baseline. GPU training can still show small run-to-run variation; the checkpoint and `results/` artifacts currently on disk correspond to the notebook rerun.

## Deferred scope

- Remote GitHub Actions confirmation remains pending; the local CI-equivalent checks pass.
- Remote Docker build confirmation remains pending; Docker is not installed on the development workstation.
- External-dataset validation remains pending because no second labeled dataset is available or authorized for download.
- Production deployment, persistent monitoring, authentication, rate limiting, and clinical safety controls remain future work.

## Reproducibility note

The validated workstation environment was standard Windows CPython 3.13.17 with PyTorch 2.14.0+cu130, torchvision 0.29.0+cu130, CUDA runtime 13.0, and an NVIDIA GeForce RTX 4060 Laptop GPU. Raw MRI files and generated results remain Git-ignored; `models/best.pt` is tracked as the inference checkpoint for deployments.
