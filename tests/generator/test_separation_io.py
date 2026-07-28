from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from opensynhr.generator.separation import (
    SeparationGeneratorConfig,
    SeparationTables,
    write_separation_events,
)


def test_separation_events_can_be_written_and_read(tmp_path: Path) -> None:
    events = pd.DataFrame(
        [
            {
                "separation_event_id": "S000000001",
                "employment_episode_id": "E000000001",
                "notice_date": date(2024, 1, 1),
                "last_working_date": date(2024, 1, 31),
                "separation_type": "VOLUNTARY_RESIGNATION",
                "reason_code": "VOL_NEW_JOB",
                "recorded_at": pd.Timestamp(
                    "2024-01-01T12:00:00Z"
                ),
            }
        ]
    )
    config = SeparationGeneratorConfig(
        seed=501,
        observation_end_date=date(2024, 3, 31),
    )
    outputs = write_separation_events(
        SeparationTables(separation_events=events),
        tmp_path,
        config,
        total_episode_count=3,
    )

    reloaded = pd.read_parquet(outputs["separation_events"])
    summary = json.loads(
        Path(outputs["summary"]).read_text(encoding="utf-8")
    )

    assert len(reloaded) == 1
    assert summary["target_events"] == 1
    assert summary["competing_events"] == 0
    assert summary["row_counts"]["censored_open_episodes"] == 2
