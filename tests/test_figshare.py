from __future__ import annotations

import numpy as np
import pytest
from scipy.io import savemat

from src.data.figshare import FigshareParseError, build_manifest, load_mat_record


def _write_record(path, *, label: int = 1, patient_id: int = 7) -> None:
    """Write a minimal nested Figshare-like MATLAB fixture for parser tests."""

    image = np.arange(16, dtype=np.float32).reshape(4, 4)
    savemat(
        path,
        {
            "cjdata": {
                "image": image,
                "label": label,
                "PID": patient_id,
                "tumorMask": np.ones((4, 4), dtype=np.uint8),
            }
        },
    )


def test_load_mat_record_extracts_nested_figshare_fields(tmp_path):
    """Verify extraction of image, label, patient, and mask fields from cjdata."""

    path = tmp_path / "slice_001.mat"
    _write_record(path)

    record = load_mat_record(path)

    assert record.image_id == "slice_001"
    assert record.patient_id == "7"
    assert record.source_label == 1
    assert record.class_label == "meningioma"
    assert record.image.shape == (4, 4)
    assert record.tumor_mask is not None


def test_build_manifest_collects_invalid_files_without_strict_mode(tmp_path):
    """Verify non-strict manifest generation records invalid files and continues."""

    _write_record(tmp_path / "valid.mat")
    (tmp_path / "invalid.mat").write_text("not a MATLAB file", encoding="utf-8")

    result = build_manifest(tmp_path)

    assert len(result.manifest) == 1
    assert len(result.errors) == 1
    assert result.errors[0]["source_file"].endswith("invalid.mat")


def test_strict_manifest_mode_raises_for_invalid_file(tmp_path):
    """Verify strict manifest generation stops on the first invalid MATLAB file."""

    (tmp_path / "invalid.mat").write_text("not a MATLAB file", encoding="utf-8")

    with pytest.raises(FigshareParseError):
        build_manifest(tmp_path, strict=True)


def test_missing_patient_id_is_rejected(tmp_path):
    """Verify the parser refuses to infer a patient ID from a filename."""

    savemat(
        tmp_path / "missing_pid.mat",
        {"cjdata": {"image": np.zeros((4, 4)), "label": 1}},
    )

    with pytest.raises(FigshareParseError, match="patient ID"):
        load_mat_record(tmp_path / "missing_pid.mat")
