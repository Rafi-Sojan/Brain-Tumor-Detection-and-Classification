"""Load and validate the original CE-MRI Figshare MATLAB records.

The Figshare release is commonly distributed with a ``cjdata`` structure
containing image, label, and patient-ID fields. This module deliberately
handles field-name and nesting variations while keeping the source label
encoding explicit and configurable.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.io.matlab import MatReadError

DEFAULT_SOURCE_LABEL_MAP: dict[int, str] = {
    1: "meningioma",
    2: "glioma",
    3: "pituitary",
}

REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "patient_id",
    "class_label",
    "source_label",
    "source_file",
    "image_height",
    "image_width",
    "channels",
    "image_sha256",
)


class FigshareParseError(ValueError):
    """Raised when a MATLAB record cannot be interpreted safely."""


class ManifestValidationError(ValueError):
    """Raised when a manifest violates the required data contract."""


@dataclass(frozen=True)
class FigshareRecord:
    """Normalized representation of one source MATLAB record."""

    image_id: str
    patient_id: str
    source_label: int
    class_label: str
    image: np.ndarray
    source_file: str
    tumor_mask: np.ndarray | None = None
    tumor_border: np.ndarray | None = None


@dataclass(frozen=True)
class ManifestBuildResult:
    """Manifest plus parse errors collected in non-strict mode."""

    manifest: pd.DataFrame
    errors: list[dict[str, str]]


def _normalized_name(name: Any) -> str:
    """Normalize a MATLAB field name for case- and punctuation-insensitive lookup."""

    return "".join(character.lower() for character in str(name) if character.isalnum())


def _is_structured(value: Any) -> bool:
    """Return whether a value is a NumPy structured scalar with named fields."""

    return isinstance(value, np.void) and value.dtype.names is not None


def _iter_nested_items(value: Any) -> list[tuple[str, Any]]:
    """Extract named child values from mappings and MATLAB-like structures."""

    if isinstance(value, Mapping):
        return [(str(key), nested) for key, nested in value.items()]
    if _is_structured(value):
        return [(str(field), value[field]) for field in value.dtype.names or ()]
    if isinstance(value, np.ndarray) and value.dtype.names:
        return [(str(field), value[field]) for field in value.dtype.names]
    return []


def _find_field(container: Any, aliases: Sequence[str]) -> Any | None:
    """Recursively find the first field whose normalized name matches an alias."""

    wanted = {_normalized_name(alias) for alias in aliases}
    visited: set[int] = set()

    def visit(value: Any) -> Any | None:
        """Traverse one nested payload while avoiding recursive object graphs."""

        identity = id(value)
        if identity in visited:
            return None
        visited.add(identity)

        items = _iter_nested_items(value)
        for key, nested in items:
            if _normalized_name(key) in wanted:
                return nested
        for _, nested in items:
            found = visit(nested)
            if found is not None:
                return found
        return None

    return visit(container)


def _unwrap(value: Any) -> Any:
    """Remove singleton NumPy wrappers and convert NumPy scalars to Python values."""

    current = value
    while isinstance(current, np.ndarray) and current.size == 1:
        current = current.reshape(-1)[0]
    if isinstance(current, np.generic):
        return current.item()
    return current


def _scalar(value: Any, field_name: str) -> Any:
    """Extract one scalar value or raise a field-specific parsing error."""

    value = _unwrap(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str | int | float):
        return value
    if isinstance(value, np.ndarray) and value.size == 1:
        return _scalar(value.reshape(-1)[0], field_name)
    raise FigshareParseError(f"Field '{field_name}' must contain one scalar value")


def _patient_id(value: Any) -> str:
    """Normalize a source patient identifier to a non-empty string."""

    array = np.asarray(value)
    if array.size > 1 and np.issubdtype(array.dtype, np.integer):
        character_codes = array.reshape(-1).astype(np.int64, copy=False)
        if np.all((character_codes >= 0) & (character_codes <= 0x10FFFF)):
            decoded = "".join(chr(int(code)) for code in character_codes if code != 0).strip()
            if decoded:
                return decoded

    scalar = _scalar(value, "patient_id")
    if isinstance(scalar, float) and scalar.is_integer():
        scalar = int(scalar)
    result = str(scalar).strip()
    if not result or result.lower() in {"nan", "none"}:
        raise FigshareParseError("Patient ID is empty")
    return result


def _source_label(value: Any) -> int:
    """Convert a source class label to a finite integer identifier."""

    scalar = _scalar(value, "label")
    try:
        numeric = float(scalar)
    except (TypeError, ValueError) as exc:
        raise FigshareParseError(f"Label must be numeric, got {scalar!r}") from exc
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise FigshareParseError(f"Label must be a finite integer, got {scalar!r}")
    return int(numeric)


def _image_array(value: Any) -> np.ndarray:
    """Validate and normalize an image value to a finite numeric NumPy array."""

    image = np.asarray(_unwrap(value))
    image = np.squeeze(image)
    if image.dtype == object or image.ndim not in {2, 3}:
        raise FigshareParseError(
            f"Image must be a numeric 2D/3D array, got shape={image.shape}, dtype={image.dtype}"
        )
    if not np.issubdtype(image.dtype, np.number):
        raise FigshareParseError(f"Image dtype must be numeric, got {image.dtype}")
    if not np.isfinite(image).all():
        raise FigshareParseError("Image contains NaN or infinite pixel values")
    if image.ndim == 3 and 1 in image.shape:
        image = np.squeeze(image)
    if image.ndim not in {2, 3}:
        raise FigshareParseError(f"Image has unsupported shape {image.shape}")
    return image


def _optional_array(value: Any | None) -> np.ndarray | None:
    """Convert optional mask or border metadata to an array when it is present."""

    if value is None:
        return None
    array = np.asarray(_unwrap(value))
    return None if array.size == 0 else array


def _load_hdf5(path: Path) -> dict[str, Any]:
    """Load simple v7.3 MATLAB structures when scipy cannot read them."""

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise FigshareParseError(
            f"{path} appears to be MATLAB v7.3/HDF5; install h5py to read it"
        ) from exc

    def convert(value: Any) -> Any:
        """Recursively convert an HDF5 group or dataset into Python containers."""

        if isinstance(value, h5py.Dataset):
            return np.asarray(value)
        if isinstance(value, h5py.Group):
            return {key: convert(child) for key, child in value.items()}
        return value

    with h5py.File(path, "r") as handle:
        return {key: convert(value) for key, value in handle.items()}


def _load_payload(path: Path) -> Mapping[str, Any]:
    """Load a MATLAB payload with scipy first and an HDF5 fallback for v7.3 files."""

    try:
        try:
            payload = loadmat(path, simplify_cells=True)
        except TypeError:  # pragma: no cover - older scipy fallback
            payload = loadmat(path, squeeze_me=True, struct_as_record=False)
        return payload
    except (MatReadError, NotImplementedError, OSError, TypeError, ValueError) as exc:
        # scipy raises several format-specific exception types for truncated or
        # unsupported files; normalize them into the public parser error below.
        try:
            return _load_hdf5(path)
        except (OSError, RuntimeError, ValueError) as hdf5_exc:
            raise FigshareParseError(
                f"Could not read MATLAB file '{path}': {exc}. {hdf5_exc}"
            ) from exc


def load_mat_record(
    path: str | Path,
    *,
    source_label_map: Mapping[int, str] | None = None,
) -> FigshareRecord:
    """Load one Figshare MATLAB record into a normalized object.

    ``source_label_map`` is intentionally explicit. The default reflects the
    commonly documented Figshare encoding, but callers should validate it
    against the exact downloaded release before training.
    """

    file_path = Path(path)
    if not file_path.is_file():
        raise FigshareParseError(f"MATLAB file does not exist: {file_path}")

    mapping = dict(source_label_map or DEFAULT_SOURCE_LABEL_MAP)
    payload = _load_payload(file_path)
    image_value = _find_field(payload, ("image", "img", "pixels"))
    label_value = _find_field(payload, ("label", "class", "class_label"))
    patient_value = _find_field(payload, ("PID", "pid", "patient_id", "patientid"))
    image_id_value = _find_field(payload, ("image_id", "imageid", "slice_id"))
    mask_value = _find_field(payload, ("tumorMask", "tumormask", "mask"))
    border_value = _find_field(payload, ("tumorBorder", "tumorborder", "border"))

    if image_value is None:
        raise FigshareParseError(f"'{file_path}' has no image field")
    if label_value is None:
        raise FigshareParseError(f"'{file_path}' has no label field")
    if patient_value is None:
        raise FigshareParseError(
            f"'{file_path}' has no patient ID; refusing to infer one from the filename"
        )

    source_label = _source_label(label_value)
    if source_label not in mapping:
        raise FigshareParseError(
            f"Unsupported source label {source_label} in '{file_path}'; "
            f"known labels are {sorted(mapping)}"
        )

    image_id = file_path.stem if image_id_value is None else str(_scalar(image_id_value, "image_id"))
    image_id = image_id.strip()
    if not image_id:
        raise FigshareParseError(f"'{file_path}' has an empty image ID")

    return FigshareRecord(
        image_id=image_id,
        patient_id=_patient_id(patient_value),
        source_label=source_label,
        class_label=mapping[source_label],
        image=_image_array(image_value),
        source_file=file_path.as_posix(),
        tumor_mask=_optional_array(mask_value),
        tumor_border=_optional_array(border_value),
    )


def _image_sha256(image: np.ndarray) -> str:
    """Return a stable hash that includes image dtype, shape, and raw bytes."""

    digest = hashlib.sha256()
    digest.update(str(image.dtype).encode("utf-8"))
    digest.update(repr(image.shape).encode("utf-8"))
    digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()


def _record_to_row(record: FigshareRecord, root: Path) -> dict[str, Any]:
    """Convert a normalized record into one manifest row relative to the data root."""

    image = record.image
    if image.ndim == 2:
        height, width, channels = image.shape[0], image.shape[1], 1
    elif image.shape[-1] <= 4:
        height, width, channels = image.shape[0], image.shape[1], image.shape[-1]
    elif image.shape[0] <= 4:
        channels, height, width = image.shape[0], image.shape[1], image.shape[2]
    else:
        raise FigshareParseError(f"Cannot infer spatial dimensions from {image.shape}")

    source_path = Path(record.source_file)
    try:
        relative_source = source_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        relative_source = source_path.as_posix()

    return {
        "image_id": record.image_id,
        "patient_id": record.patient_id,
        "class_label": record.class_label,
        "source_label": record.source_label,
        "source_file": relative_source,
        "image_height": int(height),
        "image_width": int(width),
        "channels": int(channels),
        "pixel_dtype": str(image.dtype),
        "has_mask": record.tumor_mask is not None,
        "has_tumor_border": record.tumor_border is not None,
        "image_sha256": _image_sha256(image),
    }


def build_manifest(
    data_dir: str | Path,
    *,
    source_label_map: Mapping[int, str] | None = None,
    output_path: str | Path | None = None,
    strict: bool = False,
) -> ManifestBuildResult:
    """Parse all ``.mat`` files below ``data_dir`` into a CSV-ready manifest."""

    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    files = sorted(root.rglob("*.mat"))
    if not files:
        raise FileNotFoundError(f"No .mat files found under {root}")

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for file_path in files:
        try:
            record = load_mat_record(file_path, source_label_map=source_label_map)
            rows.append(_record_to_row(record, root))
        except FigshareParseError as exc:
            error = {"source_file": str(file_path), "error": str(exc)}
            errors.append(error)
            if strict:
                raise

    manifest = pd.DataFrame(rows)
    if not manifest.empty:
        manifest = manifest.sort_values(["patient_id", "image_id"]).reset_index(drop=True)
        validate_manifest(manifest)

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(destination, index=False)

    return ManifestBuildResult(manifest=manifest, errors=errors)


def validate_manifest(manifest: pd.DataFrame) -> dict[str, Any]:
    """Validate manifest fields and return an audit summary."""

    missing = [column for column in REQUIRED_MANIFEST_COLUMNS if column not in manifest.columns]
    if missing:
        raise ManifestValidationError(f"Manifest is missing columns: {missing}")
    if manifest.empty:
        raise ManifestValidationError("Manifest is empty")

    for column in ("image_id", "patient_id", "class_label", "source_file"):
        if manifest[column].isna().any() or (manifest[column].astype(str).str.strip() == "").any():
            raise ManifestValidationError(f"Manifest column '{column}' contains empty values")
    if manifest["image_id"].duplicated().any():
        duplicates = manifest.loc[manifest["image_id"].duplicated(), "image_id"].tolist()
        raise ManifestValidationError(f"Duplicate image IDs found: {duplicates[:5]}")
    if (manifest[["image_height", "image_width", "channels"]] <= 0).any().any():
        raise ManifestValidationError("Image dimensions and channels must be positive")

    return {
        "image_count": len(manifest),
        "patient_count": int(manifest["patient_id"].nunique()),
        "class_counts": {str(key): int(value) for key, value in manifest["class_label"].value_counts().items()},
        "duplicate_image_hash_count": int(manifest["image_sha256"].duplicated(keep=False).sum()),
        "image_dimensions": sorted(
            {
                f"{int(row.image_height)}x{int(row.image_width)}x{int(row.channels)}"
                for row in manifest.itertuples()
            }
        ),
    }


def _parse_cli() -> Any:
    """Parse command-line arguments for the manifest-generation entry point."""

    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Build a manifest from command-line arguments and print parse diagnostics."""

    args = _parse_cli()
    result = build_manifest(args.data_dir, output_path=args.output, strict=args.strict)
    print(f"Wrote {len(result.manifest)} manifest rows to {args.output}")
    if result.errors:
        print(f"Skipped {len(result.errors)} invalid file(s):")
        for error in result.errors:
            print(f"- {error['source_file']}: {error['error']}")


if __name__ == "__main__":
    main()
