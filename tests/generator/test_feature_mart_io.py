from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from opensynhr.generator.feature_mart import (
    FeatureMartConfig,
    FeatureMartTables,
    write_feature_mart,
)


def test_feature_mart_tables_can_be_written_and_read(tmp_path: Path) -> None:
    features = pd.DataFrame(
        [
            {
                "employment_episode_id": "E1",
                "reference_date": date(2024, 1, 31),
                "available_history_days": 31,
                "available_history_months": 1.0185,
                "tenure_months": 0,
                "overtime_hours_1m": 2.0,
                "overtime_hours_3m": 2.0,
                "overtime_hours_6m": 2.0,
                "absence_days_1m": 0.0,
                "absence_days_3m": 0.0,
                "absence_days_6m": 0.0,
                "shift_rotation_3m": 0,
                "months_since_promotion": None,
                "complete_followup_90d": True,
                "competing_event_90d": False,
                "proactive_prediction_eligible": True,
                "voluntary_attrition_90d": 0,
                "official_split": "train",
            }
        ]
    )
    features["voluntary_attrition_90d"] = features[
        "voluntary_attrition_90d"
    ].astype("Int8")
    splits = pd.DataFrame(
        [
            {
                "reference_month": "2024-01",
                "split": "train",
                "split_order": 1,
            },
            {
                "reference_month": "2024-02",
                "split": "followup",
                "split_order": 2,
            },
            {
                "reference_month": "2024-03",
                "split": "followup",
                "split_order": 3,
            },
            {
                "reference_month": "2024-04",
                "split": "followup",
                "split_order": 4,
            },
        ]
    )
    config = FeatureMartConfig(
        observation_start_month="2024-01",
        observation_end_date=date(2024, 4, 30),
        split_plan=(("train", 1), ("followup", 3)),
    )

    outputs = write_feature_mart(
        FeatureMartTables(
            employee_month_features=features,
            official_splits=splits,
        ),
        tmp_path,
        config,
    )

    reloaded_features = pd.read_parquet(outputs["employee_month_features"])
    reloaded_splits = pd.read_parquet(outputs["official_splits"])
    summary = json.loads(Path(outputs["summary"]).read_text(encoding="utf-8"))

    assert len(reloaded_features) == 1
    assert len(reloaded_splits) == 4
    assert summary["label_counts"]["negative"] == 1
    assert summary["row_counts"]["official_split_months"] == 4
