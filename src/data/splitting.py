"""Patient-disjoint dataset splitting and leakage audits."""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .figshare import validate_manifest


@dataclass(frozen=True)
class SplitResult:
    """Manifest with a split column and a serializable audit report."""

    manifest: pd.DataFrame
    audit: dict[str, Any]


def _validate_fractions(train_fraction: float, validation_fraction: float, test_fraction: float) -> None:
    """Validate that all split fractions are positive and sum to one."""

    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(fraction <= 0 or fraction >= 1 for fraction in fractions):
        raise ValueError("Train, validation, and test fractions must each be between 0 and 1")
    if abs(sum(fractions) - 1.0) > 1e-8:
        raise ValueError(f"Split fractions must sum to 1.0, got {sum(fractions):.6f}")


def _patient_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Build one class-consistent row per patient for group-level splitting."""

    grouped = manifest.groupby("patient_id", sort=True)["class_label"].nunique()
    mixed = grouped[grouped > 1]
    if not mixed.empty:
        raise ValueError(
            "Each patient must have one class for stratified splitting; mixed patients: "
            f"{mixed.index.tolist()[:5]}"
        )
    return (
        manifest[["patient_id", "class_label"]]
        .drop_duplicates()
        .sort_values("patient_id")
        .reset_index(drop=True)
    )


def _split_patients(
    patients: pd.DataFrame,
    *,
    test_size: float,
    seed: int,
    stratify: bool,
    stage: str,
) -> tuple[pd.DataFrame, pd.DataFrame, bool, str | None]:
    """Split patient rows and record whether requested stratification was used."""

    stratify_values = patients["class_label"] if stratify else None
    try:
        left, right = train_test_split(
            patients,
            test_size=test_size,
            random_state=seed,
            stratify=stratify_values,
        )
        return left, right, stratify_values is not None, None
    except ValueError as exc:
        if not stratify:
            raise
        reason = f"{stage}: stratified split unavailable ({exc}); used unstratified fallback"
        warnings.warn(reason, RuntimeWarning, stacklevel=2)
        left, right = train_test_split(
            patients,
            test_size=test_size,
            random_state=seed,
            stratify=None,
        )
        return left, right, False, reason


def _overlap(values_a: pd.Series, values_b: pd.Series) -> list[str]:
    """Return sorted string identifiers shared by two split columns."""

    return sorted(set(values_a.astype(str)) & set(values_b.astype(str)))


def _hash_overlap(manifest: pd.DataFrame, split_a: str, split_b: str) -> list[str]:
    """Return exact image hashes appearing in both named dataset splits."""

    hashes_a = set(manifest.loc[manifest["split"] == split_a, "image_sha256"].astype(str))
    hashes_b = set(manifest.loc[manifest["split"] == split_b, "image_sha256"].astype(str))
    return sorted(hashes_a & hashes_b)


def split_manifest(
    manifest: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    stratify_by_patient_class: bool = True,
) -> SplitResult:
    """Create deterministic patient-level train/validation/test assignments."""

    _validate_fractions(train_fraction, validation_fraction, test_fraction)
    validate_manifest(manifest)
    patients = _patient_table(manifest)
    if len(patients) < 3:
        raise ValueError("At least three unique patients are required to create three splits")

    train_val, test, test_stratified, test_reason = _split_patients(
        patients,
        test_size=test_fraction,
        seed=seed,
        stratify=stratify_by_patient_class,
        stage="test split",
    )
    validation_relative = validation_fraction / (train_fraction + validation_fraction)
    train, validation, validation_stratified, validation_reason = _split_patients(
        train_val,
        test_size=validation_relative,
        seed=seed + 1,
        stratify=stratify_by_patient_class,
        stage="validation split",
    )

    split_by_patient: dict[str, str] = {}
    for patient_id in train["patient_id"]:
        split_by_patient[str(patient_id)] = "train"
    for patient_id in validation["patient_id"]:
        split_by_patient[str(patient_id)] = "validation"
    for patient_id in test["patient_id"]:
        split_by_patient[str(patient_id)] = "test"

    result_manifest = manifest.copy()
    result_manifest["split"] = result_manifest["patient_id"].map(
        lambda patient_id: split_by_patient.get(str(patient_id))
    )
    if result_manifest["split"].isna().any():
        raise RuntimeError("Some manifest rows were not assigned to a split")

    split_names = ("train", "validation", "test")
    patient_overlaps = {
        f"{first}_{second}": _overlap(
            result_manifest.loc[result_manifest["split"] == first, "patient_id"],
            result_manifest.loc[result_manifest["split"] == second, "patient_id"],
        )
        for index, first in enumerate(split_names)
        for second in split_names[index + 1 :]
    }
    hash_overlaps = {
        f"{first}_{second}": _hash_overlap(result_manifest, first, second)
        for index, first in enumerate(split_names)
        for second in split_names[index + 1 :]
    }
    if any(patient_overlaps.values()):
        raise RuntimeError(f"Patient leakage detected: {patient_overlaps}")
    if any(hash_overlaps.values()):
        raise RuntimeError(f"Exact image-hash overlap detected: {hash_overlaps}")

    class_counts = {
        split: {
            str(label): int(count)
            for label, count in result_manifest.loc[result_manifest["split"] == split, "class_label"]
            .value_counts()
            .sort_index()
            .items()
        }
        for split in split_names
    }
    patient_counts = {
        split: int(result_manifest.loc[result_manifest["split"] == split, "patient_id"].nunique())
        for split in split_names
    }
    reasons = [reason for reason in (test_reason, validation_reason) if reason]
    audit = {
        "seed": seed,
        "requested_fractions": {
            "train": train_fraction,
            "validation": validation_fraction,
            "test": test_fraction,
        },
        "image_counts": {
            split: int((result_manifest["split"] == split).sum()) for split in split_names
        },
        "patient_counts": patient_counts,
        "class_counts": class_counts,
        "stratification_requested": stratify_by_patient_class,
        "stratification_used": test_stratified and validation_stratified,
        "stratification_notes": reasons,
        "patient_overlap": patient_overlaps,
        "exact_hash_overlap": hash_overlaps,
    }
    return SplitResult(manifest=result_manifest, audit=audit)


def save_split_manifests(result: SplitResult, output_dir: str | Path) -> None:
    """Write one CSV per split and a JSON audit report."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        result.manifest.loc[result.manifest["split"] == split].to_csv(
            destination / f"{split}.csv", index=False
        )
    (destination / "split_audit.json").write_text(
        json.dumps(result.audit, indent=2, sort_keys=True), encoding="utf-8"
    )


def _parse_cli() -> argparse.Namespace:
    """Parse command-line arguments for split-manifest generation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Load a manifest, create audited patient-level splits, and save them."""

    args = _parse_cli()
    manifest = pd.read_csv(args.manifest)
    result = split_manifest(manifest, seed=args.seed)
    save_split_manifests(result, args.output_dir)
    print(json.dumps(result.audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
