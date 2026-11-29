# System design

## Offline research workflow

MATLAB records are parsed into a manifest with patient identifiers, class labels, image properties, and SHA-256 image hashes. Patients are assigned to one partition only. The training path reads train and validation manifests, writes a checkpoint selected using validation loss, and evaluates the held-out test manifest in a separate step. Results and figures are stored under `results/`.

## Image upload and inference

The browser sends an image to the FastAPI `/predict` endpoint. The service checks the upload, decodes the image, and creates a grayscale PNG for display. The inference engine applies the same deterministic preprocessing used by evaluation, loads the configured checkpoint, and returns the predicted class and probabilities. When requested, Grad-CAM adds a class-conditional overlay. The browser displays the grayscale image and heat-map overlay beside the class probabilities and research disclaimer.

The deployment surface also exposes `/healthz`, `/readyz`, and process-local `/metrics` endpoints. The current implementation is a local research prototype; it does not include authentication, persistent monitoring, clinical workflow integration, or prospective safety evaluation.

![Research inference service design](../results/system_design/inference_service.svg)
