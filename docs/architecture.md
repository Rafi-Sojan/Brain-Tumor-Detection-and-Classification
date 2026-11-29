# Model architecture

The classifier consumes an RGB representation of a contrast-enhanced T1-weighted MRI slice. Preprocessing scales non-uint8 arrays per image, resizes to 224 × 224 pixels, converts the image to a tensor, and applies ImageNet channel normalization.

The baseline uses an ImageNet-initialized EfficientNet-B0 feature extractor. Its convolutional backbone is frozen for the documented head-training run. The original classifier is replaced with a 256-unit linear layer, ReLU activation, dropout with probability 0.5, and a three-logit output for glioma, meningioma, and pituitary tumor. Softmax converts logits into class probabilities during inference.

Grad-CAM uses gradients at the final spatial feature layer to form a class-specific heat map. The map is resized to the input resolution and blended with the scan for review. It describes image regions influencing a model score; it does not supply tumor segmentation labels or establish clinical localization.

![Classifier and explanation architecture](../results/architecture/model_architecture.svg)

Notebook `04_baseline_model_training.ipynb` reconstructs and trains this model. Notebook `05_gradcam_analysis.ipynb` exports representative stem filters, grayscale inputs, heat maps, and overlays.
