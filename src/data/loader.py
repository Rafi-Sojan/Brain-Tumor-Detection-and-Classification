"""PyTorch Dataset and DataLoader helpers for manifest-driven MRI records."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from .figshare import load_mat_record, validate_manifest
from .preprocessing import PreprocessingConfig, preprocess_image


class FigshareMatDataset(Dataset[dict[str, Any]]):
    """Load MATLAB images referenced by a manifest without preloading the dataset."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        data_dir: str | Path,
        class_to_index: Mapping[str, int],
        *,
        preprocessing_config: PreprocessingConfig | None = None,
        train: bool = False,
        transform: Callable[[Any], torch.Tensor] | None = None,
    ) -> None:
        """Initialize a lazy dataset backed by manifest rows.

        Args:
            manifest: Valid manifest or split manifest containing source paths.
            data_dir: Root directory used to resolve relative source paths.
            class_to_index: Mapping from class names to model target indices.
            preprocessing_config: Shared image preprocessing settings.
            train: Whether to enable training-only augmentation.
            transform: Optional custom transform receiving a NumPy image array.

        Raises:
            ValueError: If the manifest or class mapping is invalid.
        """

        validate_manifest(manifest)
        if not class_to_index:
            raise ValueError("class_to_index cannot be empty")
        unknown_classes = set(manifest["class_label"]) - set(class_to_index)
        if unknown_classes:
            raise ValueError(f"Manifest contains unmapped classes: {sorted(unknown_classes)}")

        self.manifest = manifest.reset_index(drop=True).copy()
        self.data_dir = Path(data_dir)
        self.class_to_index = dict(class_to_index)
        self.preprocessing_config = preprocessing_config or PreprocessingConfig()
        self.train = train
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of manifest rows exposed by this dataset."""

        return len(self.manifest)

    def _source_path(self, source_file: str) -> Path:
        """Resolve one manifest source path against the configured data root."""

        path = Path(source_file)
        return path if path.is_absolute() else self.data_dir / path

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load, preprocess, and label one MRI record by manifest index."""

        row = self.manifest.iloc[index]
        record = load_mat_record(self._source_path(str(row["source_file"])))
        image = record.image
        image_tensor = (
            self.transform(image)
            if self.transform is not None
            else preprocess_image(
                image,
                config=self.preprocessing_config,
                train=self.train,
            )
        )
        return {
            "image": image_tensor,
            "label": torch.tensor(self.class_to_index[str(row["class_label"])], dtype=torch.long),
            "image_id": str(row["image_id"]),
            "patient_id": str(row["patient_id"]),
            "source_file": str(row["source_file"]),
        }
