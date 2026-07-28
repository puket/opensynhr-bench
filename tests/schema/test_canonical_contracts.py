from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

SCHEMA_DIR = Path("schemas")

VALID_EXAMPLES = {
    "employee_master.schema.json": {
        "synthetic_person_id": "P000001",
        "birth_year": 1990,
        "sex_group": "F",
        "education_level": "VOCATIONAL",
        "distance_band": "KM_5_15",
    },
    "employment_episode.schema.json": {
        "employment_episode_id": "E000001",
        "synthetic_person_id": "P000001",
        "episode_start_date": "2022-01-03",
        "episode_end_date": None,
        "contract_type": "PERMANENT",
        "labor_type": "DIRECT",
        "planned_contract_end_date": None,
    },
    "organization_history.schema.json": {
        "employment_episode_id": "E000001",
        "effective_start": "2022-01-03T00:00:00Z",
        "effective_end": None,
        "recorded_at": "2022-01-03T00:00:00Z",
        "department_code": "D01",
        "production_line": "L01",
        "job_level": "J1",
        "salary_band": "S1",
        "shift_code": "SHIFT_A",
        "supervisor_cluster": "SUP01",
    },
    "attendance_daily.schema.json": {
        "employment_episode_id": "E000001",
        "work_date": "2022-01-04",
        "recorded_at": "2022-01-04T23:00:00Z",
        "scheduled_hours": 8.0,
        "actual_hours": 10.0,
        "overtime_hours": 2.0,
        "late_minutes": 0,
        "early_leave_minutes": 0,
        "absence_code": None,
        "shift_code": "SHIFT_A",
    },
    "employment_events.schema.json": {
        "employment_event_id": "EV000001",
        "employment_episode_id": "E000001",
        "event_date": "2023-01-01",
        "recorded_at": "2023-01-02T08:00:00Z",
        "event_type": "PROMOTION",
        "old_value": "J1",
        "new_value": "J2",
    },
    "separation_events.schema.json": {
        "separation_event_id": "SEP000001",
        "employment_episode_id": "E000001",
        "notice_date": "2024-01-01",
        "last_working_date": "2024-01-31",
        "separation_type": "VOLUNTARY_RESIGNATION",
        "reason_code": "VOL_NEW_JOB",
        "recorded_at": "2024-01-01T08:00:00Z",
    },
    "external_context_monthly.schema.json": {
        "context_month": "2024-01",
        "production_demand_index": 105.0,
        "labor_market_pressure_index": 1.2,
        "bonus_period_flag": True,
        "restructuring_flag": False,
        "recorded_at": "2024-01-01T00:00:00Z",
    },
    "employee_month_features.schema.json": {
        "employment_episode_id": "E000001",
        "reference_date": "2023-12-31",
        "available_history_days": 728,
        "available_history_months": 23.9,
        "tenure_months": 23,
        "overtime_hours_1m": 20.0,
        "overtime_hours_3m": 54.0,
        "overtime_hours_6m": 101.0,
        "absence_days_1m": 0.0,
        "absence_days_3m": 1.0,
        "absence_days_6m": 2.0,
        "shift_rotation_3m": 1,
        "months_since_promotion": 11.9,
        "complete_followup_90d": True,
        "competing_event_90d": False,
        "proactive_prediction_eligible": True,
        "voluntary_attrition_90d": 1,
        "official_split": "test",
    },
    "official_splits.schema.json": {
        "reference_month": "2023-12",
        "split": "test",
        "split_order": 37,
    },
    "generation_manifest.schema.json": {
        "dataset_instance_id": "S01-mini-seed201",
        "benchmark_version": "0.2.0",
        "generator_version": "0.2.0",
        "scenario_id": "S01",
        "edition": "mini",
        "seed": 201,
        "config_sha256": "a" * 64,
        "created_at": "2026-07-28T00:00:00Z",
        "row_counts": {"employee_master": 2000},
        "file_sha256": {"employee_master.parquet": "b" * 64},
        "notice_buffer_days": 0,
    },
}


@pytest.mark.parametrize("schema_name", sorted(VALID_EXAMPLES))
def test_valid_example_matches_schema(schema_name: str) -> None:
    schema = json.loads((SCHEMA_DIR / schema_name).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(VALID_EXAMPLES[schema_name]), key=lambda e: e.path)
    assert not errors, [error.message for error in errors]


def test_all_schema_files_are_valid_draft_2020_12() -> None:
    for path in SCHEMA_DIR.glob("*.schema.json"):
        schema = json.loads(path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
