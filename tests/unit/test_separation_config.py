from __future__ import annotations

from pathlib import Path

import pytest

from opensynhr.generator.separation import load_separation_config


def test_loads_repository_separation_config() -> None:
    config = load_separation_config(
        Path("configs/generator/separation_mini.yaml")
    )

    assert config.seed == 20260731
    assert config.attendance_lookback_days == 90
    assert dict(config.non_contract_type_weights)[
        "VOLUNTARY_RESIGNATION"
    ] > 0
    assert "CONTRACT_END" in dict(config.reason_weights)


def test_rejects_missing_separation_config(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_separation_config(tmp_path / "missing.yaml")
