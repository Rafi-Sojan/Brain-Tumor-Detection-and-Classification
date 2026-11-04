# Project Status

**Status date:** 2026-11-04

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
- End-to-end notebook `notebooks/milestones_a_to_d_reproducibility.ipynb` executed successfully through Milestone D.
- Formal function docstrings and project documentation completed.
- Local verification passed: 20 tests, Ruff, and compileall.

## Real-data evidence

- Dataset: 3,064 images from 233 patients; class counts are glioma 1,426, meningioma 708, pituitary 930.
- Split: train 2,134 / validation 451 / test 479 images; patient counts 163 / 35 / 35.
- Training: 10 epochs, ImageNet-pretrained EfficientNet-B0, frozen backbone, batch size 16, CUDA.
- Held-out test accuracy: 0.8017.
- Held-out macro-F1: 0.7898.

The complete tables and commands are in `docs/phase1_results.md`.

The notebook rerun used the same seed, splits, model configuration, and CUDA device as the earlier baseline. GPU training can still show small run-to-run variation; the checkpoint and `results/` artifacts currently on disk correspond to the notebook rerun.

## Deferred scope

- Remote GitHub Actions confirmation remains pending; the local CI-equivalent checks pass.
- Phase 2 API, UI, Docker packaging, deployment, monitoring, and external validation remain deferred.

## Reproducibility note

The validated workstation environment was standard Windows CPython 3.13.17 with PyTorch 2.14.0+cu130, torchvision 0.29.0+cu130, CUDA runtime 13.0, and an NVIDIA GeForce RTX 4060 Laptop GPU. Raw MRI files, checkpoints, and generated results remain Git-ignored.
