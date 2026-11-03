from __future__ import annotations

import pandas as pd
import pytest

from src.data.splitting import split_manifest


def _manifest() -> pd.DataFrame:
    """Create a balanced multi-patient manifest for deterministic split tests."""

    rows = []
    for patient_number in range(20):
        class_label = "glioma" if patient_number < 10 else "meningioma"
        for slice_number in range(2):
            rows.append(
                {
                    "image_id": f"image-{patient_number}-{slice_number}",
                    "patient_id": f"patient-{patient_number}",
                    "class_label": class_label,
                    "source_label": 1 if class_label == "glioma" else 2,
                    "source_file": f"{patient_number}-{slice_number}.mat",
                    "image_height": 4,
                    "image_width": 4,
                    "channels": 1,
                    "image_sha256": f"hash-{patient_number}-{slice_number}",
                }
            )
    return pd.DataFrame(rows)


def test_split_is_reproducible_and_patient_disjoint():
    """Verify repeated seeds produce identical, leakage-free split assignments."""

    manifest = _manifest()

    first = split_manifest(manifest, seed=42)
    second = split_manifest(manifest, seed=42)

    assert first.manifest["split"].tolist() == second.manifest["split"].tolist()
    assert all(not values for values in first.audit["patient_overlap"].values())
    assert all(not values for values in first.audit["exact_hash_overlap"].values())
    assert sum(first.audit["image_counts"].values()) == len(manifest)


def test_split_rejects_fractions_that_do_not_sum_to_one():
    """Verify invalid split proportions are rejected before any data is assigned."""

    with pytest.raises(ValueError, match="sum to 1.0"):
        split_manifest(_manifest(), train_fraction=0.6, validation_fraction=0.2, test_fraction=0.3)


def test_split_rejects_patients_with_multiple_classes():
    """Verify a patient with conflicting labels cannot enter a class-stratified split."""

    manifest = _manifest()
    manifest.loc[manifest.index[0], "class_label"] = "pituitary"

    with pytest.raises(ValueError, match="one class"):
        split_manifest(manifest)
