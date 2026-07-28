from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from opensynhr.generator.separation import (
    SeparationGeneratorConfig,
    generate_separation_events,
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


def test_generated_separation_rows_match_canonical_schema() -> None:
    episodes = pd.DataFrame(
        [
            {
                "employment_episode_id": "E000000001",
                "synthetic_person_id": "P00000001",
                "episode_start_date": date(2023, 1, 1),
                "episode_end_date": date(2024, 1, 31),
                "contract_type": "PERMANENT",
                "labor_type": "DIRECT",
                "planned_contract_end_date": None,
            },
            {
                "employment_episode_id": "E000000002",
                "synthetic_person_id": "P00000002",
                "episode_start_date": date(2023, 2, 1),
                "episode_end_date": date(2024, 2, 29),
                "contract_type": "FIXED_TERM",
                "labor_type": "INDIRECT",
                "planned_contract_end_date": date(2024, 2, 29),
            },
        ]
    )
    attendance = pd.DataFrame(
        [
            {
                "employment_episode_id": "E000000001",
                "work_date": date(2024, 1, 30),
                "absence_code": None,
                "late_minutes": 0,
                "overtime_hours": 1.0,
            },
            {
                "employment_episode_id": "E000000002",
                "work_date": date(2024, 2, 28),
                "absence_code": None,
                "late_minutes": 0,
                "overtime_hours": 0.0,
            },
        ]
    )
    events = generate_separation_events(
        episodes,
        attendance,
        SeparationGeneratorConfig(
            seed=601,
            observation_end_date=date(2024, 3, 31),
        ),
    ).separation_events

    schema = json.loads(
        Path("schemas/separation_events.schema.json").read_text(
            encoding="utf-8"
        )
    )
    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker(),
    )

    for record in events.to_dict(orient="records"):
        validator.validate(_json_ready(record))
