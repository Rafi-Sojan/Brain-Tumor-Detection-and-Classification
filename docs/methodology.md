# Methodology

## Problem definition

The project studies three-class classification of contrast-enhanced T1-weighted brain MRI slices into glioma, meningioma, or pituitary tumor. It is an academic research prototype and is not intended for clinical diagnosis.

## Data and leakage control

The source is the Jun Cheng CE-MRI Figshare dataset, release v5. Source MATLAB records are parsed into a manifest containing image ID, patient ID, source label, class label, source path, dimensions, mask metadata, and an exact image hash. The verified source-label mapping is `1=meningioma`, `2=glioma`, and `3=pituitary`.

All slices from a patient are assigned to exactly one of train, validation, or test. The splitter records class distributions, patient counts, stratification fallback notes, and exact-hash overlap checks. The test split remains untouched until model selection is complete.

## Preprocessing

The PyTorch preprocessing contract converts MRI arrays to RGB, scales non-uint8 arrays per image, resizes to 224×224, applies light training-only rotation, converts to tensors, and applies ImageNet normalization. Horizontal flips are disabled by default because anatomical augmentations require justification. Training and inference use the same contract.

## Model and training

The baseline uses `torchvision.models.efficientnet_b0` with optional ImageNet weights. Its classifier is replaced by a 256-unit linear layer, ReLU, Dropout(0.5), and a three-class output layer. The model returns logits for `CrossEntropyLoss`; probabilities are generated with softmax during evaluation.

Training begins with a frozen backbone and an Adam optimizer for the head. Optional fine-tuning can unfreeze the backbone with a lower learning rate. Checkpoints include model state, optimizer state, epoch, validation loss, class mapping, preprocessing contract, and training configuration.

## Evaluation and explainability

Evaluation computes accuracy, per-class precision/recall/F1, macro F1, a classification report, and a labeled confusion matrix. Grad-CAM attaches hooks to the model's final spatial feature layer, computes a class-conditional activation map, resizes it to input resolution, normalizes it, and can save an overlay for visual inspection.

Grad-CAM is an explanation aid, not proof of tumor localization or clinical reliability. The browser inference interface returns both a grayscale version of the uploaded scan and an optional class-conditional Grad-CAM overlay.

## Evidence status

The executed baseline uses the verified release: 3,064 images from 233 patients are split without patient or exact-hash overlap, a ten-epoch CUDA run produces a checkpoint, and the held-out report records accuracy 0.8017 with macro-F1 0.7898. The numbered notebooks provide separate executable records for preprocessing, exploratory analysis, validation, training, and Grad-CAM. See `docs/results.md` for measured values and artifact locations.
