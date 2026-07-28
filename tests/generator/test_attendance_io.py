from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from opensynhr.generator.attendance import (
    AttendanceGeneratorConfig,
    generate_attendance,
    write_attendance,
)
from opensynhr.generator.organization_history import (
    OrganizationHistoryGeneratorConfig,
    generate_organization_history,
)
from opensynhr.generator.population import (
    PopulationGeneratorConfig,
    generate_population,
)


def test_attendance_can_be_written_and_read(tmp_path: Path) -> None:
    population_config = PopulationGeneratorConfig(
        population_size=20,
        history_start_date=date(2023, 1, 1),
        observation_end_date=date(2024, 3, 31),
        seed=301,
    )
    episodes = generate_population(population_config).employment_episode
    organization_config = OrganizationHistoryGeneratorConfig(
        seed=302,
        observation_end_date=date(2024, 3, 31),
        annual_change_rate=0.8,
    )
    history = generate_organization_history(
        episodes,
        organization_config,
    ).organization_history
    attendance_config = AttendanceGeneratorConfig(
        seed=303,
        observation_end_date=date(2024, 3, 31),
    )
    tables = generate_attendance(
        episodes,
        history,
        attendance_config,
    )
    outputs = write_attendance(tables, tmp_path, attendance_config)

    reloaded = pd.read_parquet(outputs["attendance_daily"])
    summary = json.loads(Path(outputs["summary"]).read_text(encoding="utf-8"))

    assert len(reloaded) == len(tables.attendance_daily)
    assert summary["row_counts"]["attendance_daily"] == len(reloaded)
    assert summary["row_counts"]["employment_episodes"] == reloaded[
        "employment_episode_id"
    ].nunique()
