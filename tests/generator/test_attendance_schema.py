from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from opensynhr.generator.attendance import (
    AttendanceGeneratorConfig,
    generate_attendance,
)
from opensynhr.generator.organization_history import (
    OrganizationHistoryGeneratorConfig,
    generate_organization_history,
)
from opensynhr.generator.population import (
    PopulationGeneratorConfig,
    generate_population,
)


def _json_ready(record: dict[str, object]) -> dict[str, object]:
    converted: dict[str, object] = {}
    for key, value in record.items():
        if value is None or pd.isna(value):
            converted[key] = None
        elif isinstance(value, pd.Timestamp):
            converted[key] = value.isoformat().replace("+00:00", "Z")
        elif isinstance(value, date):
            converted[key] = value.isoformat()
        else:
            converted[key] = value
    return converted


def test_generated_attendance_rows_match_canonical_schema() -> None:
    population_config = PopulationGeneratorConfig(
        population_size=20,
        history_start_date=date(2023, 1, 1),
        observation_end_date=date(2024, 3, 31),
        seed=401,
    )
    episodes = generate_population(population_config).employment_episode
    organization_config = OrganizationHistoryGeneratorConfig(
        seed=402,
        observation_end_date=date(2024, 3, 31),
        annual_change_rate=0.8,
    )
    history = generate_organization_history(
        episodes,
        organization_config,
    ).organization_history
    attendance_config = AttendanceGeneratorConfig(
        seed=403,
        observation_end_date=date(2024, 3, 31),
    )
    attendance = generate_attendance(
        episodes,
        history,
        attendance_config,
    ).attendance_daily

    schema = json.loads(
        Path("schemas/attendance_daily.schema.json").read_text(encoding="utf-8")
    )
    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker(),
    )

    for record in attendance.head(100).to_dict(orient="records"):
        validator.validate(_json_ready(record))
