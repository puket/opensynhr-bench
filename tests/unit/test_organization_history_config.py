from __future__ import annotations

from pathlib import Path

import pytest

from opensynhr.generator.organization_history import (
    load_organization_history_config,
)


def test_loads_repository_organization_history_config() -> None:
    config = load_organization_history_config(
        Path('configs/generator/organization_history_mini.yaml')
    )

    assert config.seed == 20260729
    assert config.maximum_records_per_episode == 5
    assert config.direct_departments
    assert dict(config.change_weights)['department_transfer'] > 0


def test_rejects_missing_organization_history_config(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        load_organization_history_config(tmp_path / 'missing.yaml')
