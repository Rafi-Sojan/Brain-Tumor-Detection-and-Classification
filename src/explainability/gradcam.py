"""Grad-CAM generation for trained PyTorch image classifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn


class GradCAM:
    """Compute class-conditional Grad-CAM maps using PyTorch hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        """Attach activation and gradient hooks to a chosen spatial layer.

        Args:
            model: A classifier returning class logits.
            target_layer: Convolutional feature layer. If omitted, the model's
                ``gradcam_target_layer`` property is used when available.

        Raises:
            ValueError: If no target layer can be identified.
        """

        self.model = model
        if target_layer is None:
            target_layer = getattr(model, "gradcam_target_layer", None)
        if target_layer is None:
            raise ValueError("A target_layer or model.gradcam_target_layer is required")
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._forward_handle = target_layer.register_forward_hook(self._save_activations)
        self._backward_handle = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module: nn.Module, _inputs: Any, output: Any) -> None:
        """Store the target layer's forward activation tensor."""

        self.activations = output[0] if isinstance(output, tuple) else output

    def _save_gradients(self, _module: nn.Module, _inputs: Any, output: Any) -> None:
        """Store the target layer's backward gradient tensor."""

        self.gradients = output[0][0] if isinstance(output[0], tuple) else output[0]

    def close(self) -> None:
        """Remove registered hooks so the model can be reused without overhead."""

        self._forward_handle.remove()
        self._backward_handle.remove()

    def __enter__(self) -> Self:
        """Return the hook-enabled object for a context-manager scope."""

        return self

    def __exit__(self, *_exc: object) -> None:
        """Remove hooks when leaving a context-manager scope."""

        self.close()

    def generate(
        self,
        inputs: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate normalized heatmaps and selected class indices.

        Args:
            inputs: A batch of preprocessed image tensors.
            target_class: Optional class index applied to every batch item.

        Returns:
            A tuple `(heatmaps, classes)` where heatmaps have shape `(N,H,W)`
            and values in `[0, 1]`.
        """

        if inputs.ndim != 4:
            raise ValueError("inputs must have shape (batch, channels, height, width)")
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(inputs)
        if logits.ndim != 2:
            raise ValueError("model output must have shape (batch, classes)")
        classes = (
            torch.full(
                (inputs.size(0),),
                target_class,
                dtype=torch.long,
                device=inputs.device,
            )
            if target_class is not None
            else logits.argmax(dim=1)
        )
        scores = logits.gather(1, classes.unsqueeze(1)).sum()
        scores.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        heatmaps = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        heatmaps = F.interpolate(
            heatmaps,
            size=inputs.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        minimum = heatmaps.amin(dim=(1, 2), keepdim=True)
        maximum = heatmaps.amax(dim=(1, 2), keepdim=True)
        heatmaps = (heatmaps - minimum) / (maximum - minimum).clamp_min(1e-8)
        return heatmaps.detach(), classes.detach()


def generate_gradcam(
    model: nn.Module,
    inputs: torch.Tensor,
    *,
    target_class: int | None = None,
    target_layer: nn.Module | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate Grad-CAM heatmaps and clean up hooks automatically."""

    with GradCAM(model, target_layer=target_layer) as explainer:
        return explainer.generate(inputs, target_class=target_class)


def overlay_heatmap(
    image: Image.Image,
    heatmap: torch.Tensor | np.ndarray,
    *,
    alpha: float = 0.45,
) -> Image.Image:
    """Blend a normalized heatmap over an RGB image for visual inspection."""

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    values = heatmap.detach().cpu().numpy() if isinstance(heatmap, torch.Tensor) else np.asarray(heatmap)
    values = np.squeeze(values)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("heatmap must be a finite 2D array")
    values = np.clip(values, 0.0, 1.0)
    resized = Image.fromarray((values * 255).astype(np.uint8), mode="L").resize(image.size)
    values_01 = np.asarray(resized, dtype=np.float32) / 255.0
    colors = np.stack(
        (
            np.clip(1.5 - np.abs(4.0 * values_01 - 3.0), 0.0, 1.0),
            np.clip(1.5 - np.abs(4.0 * values_01 - 2.0), 0.0, 1.0),
            np.clip(1.5 - np.abs(4.0 * values_01 - 1.0), 0.0, 1.0),
        ),
        axis=-1,
    )
    colors = (colors * 255).astype(np.uint8)
    heatmap_image = Image.fromarray(colors, mode="RGB")
    return Image.blend(image.convert("RGB"), heatmap_image, alpha)


def save_gradcam_overlay(
    image: Image.Image,
    heatmap: torch.Tensor | np.ndarray,
    output_path: str | Path,
    *,
    alpha: float = 0.45,
) -> None:
    """Create and save one Grad-CAM overlay image."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay_heatmap(image, heatmap, alpha=alpha).save(path)


def _parse_cli() -> argparse.Namespace:
    """Parse arguments for the explicit Grad-CAM overlay generation command."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/splits/test.csv"))
    parser.add_argument("--class-map", type=Path, default=Path("configs/classes.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/gradcam"))
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    """Generate Grad-CAM overlays for the first test examples using a checkpoint."""

    import pandas as pd
    from torch.utils.data import DataLoader

    from src.data.figshare import load_mat_record
    from src.data.loader import FigshareMatDataset
    from src.data.preprocessing import PreprocessingConfig, image_array_to_pil
    from src.models.efficientnet import EfficientNetB0Classifier
    from src.torch_runtime import load_checkpoint, resolve_device

    args = _parse_cli()
    if args.max_examples < 1:
        raise ValueError("max-examples must be positive")
    class_to_index = json.loads(args.class_map.read_text(encoding="utf-8"))
    class_names = [name for name, _ in sorted(class_to_index.items(), key=lambda item: item[1])]
    test_manifest = pd.read_csv(args.test_manifest)
    dataset = FigshareMatDataset(
        test_manifest,
        args.data_dir,
        class_to_index,
        preprocessing_config=PreprocessingConfig(),
        train=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model = EfficientNetB0Classifier(num_classes=len(class_to_index), pretrained=False)
    device = resolve_device(args.device)
    load_checkpoint(model, args.checkpoint, device=device)
    model.to(device)

    for index, batch in enumerate(loader):
        if index >= args.max_examples:
            break
        inputs = batch["image"].to(device)
        heatmaps, classes = generate_gradcam(model, inputs)
        source_path = args.data_dir / str(batch["source_file"][0])
        original_image = image_array_to_pil(load_mat_record(source_path).image)
        image_id = str(batch["image_id"][0]).replace("/", "_").replace("\\", "_")
        class_name = class_names[int(classes[0])]
        save_gradcam_overlay(
            original_image,
            heatmaps[0],
            args.output_dir / f"{index:04d}_{image_id}_{class_name}.png",
        )
    print(f"Saved up to {args.max_examples} Grad-CAM overlay(s) to {args.output_dir}")


if __name__ == "__main__":
    main()
