from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
from jsonschema import Draft202012Validator, FormatChecker

from opensynhr.generator.feature_mart import FeatureMartConfig, build_feature_mart


def _json_ready(record: dict[str, object]) -> dict[str, object]:
    converted: dict[str, object] = {}
    for key, value in record.items():
        if value is None or pd.isna(value):
            converted[key] = None
        elif isinstance(value, pd.Timestamp):
            converted[key] = value.isoformat().replace("+00:00", "Z")
        elif isinstance(value, date):
            converted[key] = value.isoformat()
        elif hasattr(value, "item"):
            converted[key] = value.item()
        else:
            converted[key] = value
    return converted


def test_generated_feature_and_split_rows_match_canonical_schemas() -> None:
    episodes = pd.DataFrame(
        [
            {
                "employment_episode_id": "E1",
                "episode_start_date": date(2023, 1, 1),
                "episode_end_date": None,
            }
        ]
    )
    attendance = pd.DataFrame(
        [
            {
                "employment_episode_id": "E1",
                "work_date": date(2024, 1, 15),
                "recorded_at": pd.Timestamp("2024-01-15T12:00:00Z"),
                "overtime_hours": 1.5,
                "absence_code": None,
            }
        ]
    )
    organization = pd.DataFrame(
        [
            {
                "employment_episode_id": "E1",
                "effective_start": pd.Timestamp("2023-01-01T00:00:00Z"),
                "effective_end": None,
                "recorded_at": pd.Timestamp("2023-01-01T00:00:00Z"),
                "shift_code": "DAY",
                "job_level": "J1",
            }
        ]
    )
    separations = pd.DataFrame(
        columns=[
            "employment_episode_id",
            "notice_date",
            "last_working_date",
            "separation_type",
            "recorded_at",
        ]
    )
    config = FeatureMartConfig(
        observation_start_month="2024-01",
        observation_end_date=date(2024, 4, 30),
        split_plan=(("train", 1), ("followup", 3)),
    )
    tables = build_feature_mart(
        episodes,
        attendance,
        organization,
        separations,
        config,
    )

    feature_schema = json.loads(
        Path("schemas/employee_month_features.schema.json").read_text(
            encoding="utf-8"
        )
    )
    split_schema = json.loads(
        Path("schemas/official_splits.schema.json").read_text(encoding="utf-8")
    )
    feature_validator = Draft202012Validator(
        feature_schema,
        format_checker=FormatChecker(),
    )
    split_validator = Draft202012Validator(
        split_schema,
        format_checker=FormatChecker(),
    )

    for record in tables.employee_month_features.to_dict(orient="records"):
        feature_validator.validate(_json_ready(record))
    for record in tables.official_splits.to_dict(orient="records"):
        split_validator.validate(_json_ready(record))
