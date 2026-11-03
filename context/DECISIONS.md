# Decision Log

## D-001 — Research-only scope

**Decision:** Treat the project as an academic prototype, not a clinical diagnostic system.

**Reason:** The dataset and evaluation plan do not establish clinical validity, generalization, or safe deployment.

**Consequence:** Reports and future UI/API must include a research-only disclaimer and limitations.

## D-002 — Three tumor classes

**Decision:** Keep the initial target as glioma, meningioma, and pituitary tumor.

**Reason:** These are the three classes represented by the primary Figshare dataset.

**Consequence:** Do not add `no_tumor` silently. A fourth class requires a separate dataset and protocol.

## D-003 — Figshare as primary source

**Decision:** Use the original Jun Cheng CE-MRI Figshare release as the primary dataset.

**Reason:** It has a documented source and patient metadata that can support leakage-safe grouping.

**Consequence:** Kaggle repackagings are not independent external tests without provenance and overlap analysis.

## D-004 — Patient-disjoint evaluation

**Decision:** Assign all slices from one patient to exactly one split.

**Reason:** Slice-level random splitting can leak patient-specific image characteristics and inflate metrics.

**Consequence:** Patient overlap and exact image-hash overlap are hard audit failures.

## D-005 — PyTorch for local training

**Decision:** Use PyTorch and torchvision instead of TensorFlow/Keras.

**Reason:** Local Windows CUDA usage is the immediate target, and PyTorch provides the intended Windows/NVIDIA workflow without the TensorFlow native-Windows compatibility issue encountered during setup.

**Consequence:** Model, training, checkpoint, preprocessing, and Grad-CAM implementations use PyTorch APIs.

## D-006 — No automatic dataset download

**Decision:** Require manual dataset download and placement under `data/raw/`.

**Reason:** Dataset size, licensing/terms, provenance, and user-controlled resource usage must remain explicit.

**Consequence:** CI and synthetic tests never require MRI data.

## D-007 — Explicit preprocessing contract

**Decision:** Store and reuse one preprocessing contract for training, validation, evaluation, and inference.

**Reason:** Mismatched scaling, channel conversion, or normalization can invalidate model results.

**Consequence:** Preprocessing configuration must accompany model artifacts.

## D-008 — No results without execution

**Decision:** Report only metrics, counts, plots, and examples produced by an executed command.

**Reason:** Reproducibility and research integrity require evidence rather than expected values.

**Consequence:** The real Phase 1 baseline is recorded only after dataset audit, training, evaluation, and explainability commands completed; future experiments follow the same evidence rule.
