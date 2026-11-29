# PyTorch Adaptation Plan

The original research plan used TensorFlow/Keras terminology. This document records the approved PyTorch translation for local Windows development with an NVIDIA RTX 4060.

| Original concept | PyTorch implementation |
| --- | --- |
| `tf.keras.applications.EfficientNetB0` | `torchvision.models.efficientnet_b0` |
| Keras classifier head | Replace `model.classifier` with Linear/Dropout/Linear layers |
| `.keras` checkpoint | `.pt` or `.pth` state dictionary plus metadata JSON |
| Keras preprocessing | `torchvision.transforms` contract in `src/data/preprocessing.py` |
| Keras callbacks | Explicit PyTorch checkpoint, early-stopping, and history utilities |
| `tf.data` pipeline | `torch.utils.data.Dataset` and `DataLoader` |
| Keras Grad-CAM graph | Forward/backward hooks on the final spatial feature layer |
| `tf.config` GPU check | `torch.cuda.is_available()` and `torch.cuda.get_device_name(0)` |
| TensorFlow/NumPy dependency pair | PyTorch/torchvision runtime pair in `requirements.txt`; full local stack in `requirements-dev.txt` |

## Planned model

```text
MRI image (224 × 224 × 3)
  -> shared PyTorch preprocessing
  -> ImageNet-pretrained EfficientNet-B0 backbone
  -> pooled feature vector
  -> Linear(256) + ReLU + Dropout(0.5)
  -> Linear(3)
  -> CrossEntropyLoss / class probabilities
```

## Local Windows workflow

Use standard Windows CPython rather than the MSYS2 interpreter, because the standard Windows PyTorch wheels target regular CPython Windows builds. The validated local run used CPython 3.13.17 with PyTorch 2.14.0+cu130, torchvision 0.29.0+cu130, and an NVIDIA GeForce RTX 4060 Laptop GPU.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
pytest -q
```

The documented real baseline completed on the verified dataset with a 10-epoch frozen-backbone run, held-out accuracy 0.8017, macro-F1 0.7898, and eight Grad-CAM overlays. See `docs/results.md` for the measured values and audit.

## Training safeguards

- Start with transfer learning and a modest batch size such as 8 or 16.
- Use mixed precision only after the baseline path is correct.
- Keep test data isolated from tuning.
- Save the split audit and preprocessing contract alongside every checkpoint.
- Do not run full training until the actual dataset audit has passed.
