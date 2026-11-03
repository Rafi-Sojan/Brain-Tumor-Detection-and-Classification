from __future__ import annotations

import pytest

from src.utils.config import load_yaml


def test_load_yaml_returns_mapping(tmp_path):
    """Verify a YAML mapping is loaded into ordinary Python values."""

    path = tmp_path / "config.yaml"
    path.write_text("seed: 42\nname: demo\n", encoding="utf-8")

    assert load_yaml(path) == {"seed": 42, "name": "demo"}


def test_load_yaml_rejects_non_mapping_root(tmp_path):
    """Verify configuration files must use a mapping at the YAML root."""

    path = tmp_path / "config.yaml"
    path.write_text("- value\n", encoding="utf-8")

    with pytest.raises(TypeError, match="root must be a mapping"):
        load_yaml(path)
