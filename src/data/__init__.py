"""Dataset ingestion, validation, splitting, and preprocessing utilities."""

from importlib import import_module
from typing import Any

__all__ = ["build_manifest", "load_mat_record", "validate_manifest"]


def __getattr__(name: str) -> Any:
    """Load the MATLAB data helpers only when callers request those exports."""

    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(".figshare", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
