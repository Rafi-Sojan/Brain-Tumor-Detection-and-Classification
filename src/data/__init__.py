"""Dataset ingestion, validation, splitting, and preprocessing utilities."""

from .figshare import build_manifest, load_mat_record, validate_manifest

__all__ = ["build_manifest", "load_mat_record", "validate_manifest"]
