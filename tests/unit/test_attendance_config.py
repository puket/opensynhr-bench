from __future__ import annotations

from pathlib import Path

import pytest

from opensynhr.generator.attendance import load_attendance_config


def test_loads_repository_attendance_config() -> None:
    config = load_attendance_config(
        Path("configs/generator/attendance_mini.yaml")
    )

    assert config.seed == 20260730
    assert config.direct_saturday_probability == 0.30
    assert config.high_demand_months == (3, 6, 9, 12)
    assert dict(config.absence_code_weights)["SICK"] > 0


def test_rejects_missing_attendance_config(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_attendance_config(tmp_path / "missing.yaml")
