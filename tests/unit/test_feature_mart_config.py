from __future__ import annotations

from pathlib import Path

import pytest

from opensynhr.generator.feature_mart import load_feature_mart_config


def test_loads_repository_feature_mart_config() -> None:
    config = load_feature_mart_config(
        Path("configs/generator/feature_mart_mini.yaml")
    )

    assert config.observation_start_month == "2021-01"
    assert config.horizon_days == 90
    assert sum(months for _, months in config.split_plan) == 39
    assert config.split_plan[-1] == ("followup", 3)


def test_rejects_missing_feature_mart_config(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_feature_mart_config(tmp_path / "missing.yaml")
