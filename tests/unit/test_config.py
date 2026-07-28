from __future__ import annotations

from pathlib import Path

import pytest

from opensynhr.config import load_scenario


def test_load_baseline_scenario() -> None:
    path = Path("configs/scenarios/S01_baseline.yaml")
    config = load_scenario(path)

    assert config.scenario_id == "S01"
    assert len(config.seeds) == 5
    assert config.target_attrition_rate_range[0] < config.target_attrition_rate_range[1]


def test_rejects_missing_scenario_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_scenario(tmp_path / "missing.yaml")
