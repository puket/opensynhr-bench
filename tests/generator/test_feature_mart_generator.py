from __future__ import annotations

from datetime import date

import pandas as pd

from opensynhr.generator.feature_mart import (
    FeatureMartConfig,
    build_feature_mart,
    build_official_splits,
)


def _config(
    *,
    observation_start_month: str = "2024-01",
    observation_end_date: date = date(2024, 5, 31),
    split_plan: tuple[tuple[str, int], ...] = (
        ("train", 2),
        ("followup", 3),
    ),
) -> FeatureMartConfig:
    return FeatureMartConfig(
        observation_start_month=observation_start_month,
        observation_end_date=observation_end_date,
        split_plan=split_plan,
    )


def _episodes(ids: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "employment_episode_id": episode_id,
                "episode_start_date": date(2023, 1, 1),
                "episode_end_date": None,
            }
            for episode_id in ids
        ]
    )


def _organization(ids: tuple[str, ...]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "employment_episode_id": episode_id,
                "effective_start": pd.Timestamp("2023-01-01T00:00:00Z"),
                "effective_end": None,
                "recorded_at": pd.Timestamp("2023-01-01T00:00:00Z"),
                "shift_code": "DAY",
                "job_level": "J1",
            }
            for episode_id in ids
        ]
    )


def _empty_attendance() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "employment_episode_id",
            "work_date",
            "recorded_at",
            "overtime_hours",
            "absence_code",
        ]
    )


def _empty_separations() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "employment_episode_id",
            "notice_date",
            "last_working_date",
            "separation_type",
            "recorded_at",
        ]
    )


def test_official_splits_cover_every_month_and_exclude_followup_rows() -> None:
    config = _config()
    splits = build_official_splits(config)

    assert splits["reference_month"].tolist() == [
        "2024-01",
        "2024-02",
        "2024-03",
        "2024-04",
        "2024-05",
    ]
    assert splits["split"].tolist() == [
        "train",
        "train",
        "followup",
        "followup",
        "followup",
    ]

    mart = build_feature_mart(
        _episodes(("E1",)),
        _empty_attendance(),
        _organization(("E1",)),
        _empty_separations(),
        config,
    ).employee_month_features
    assert set(mart["official_split"]) == {"train"}
    assert mart["reference_date"].tolist() == [
        date(2024, 1, 31),
        date(2024, 2, 29),
    ]


def test_as_of_windows_exclude_late_recorded_attendance() -> None:
    config = FeatureMartConfig(
        observation_start_month="2024-03",
        observation_end_date=date(2024, 6, 30),
        split_plan=(("train", 1), ("followup", 3)),
    )
    attendance = pd.DataFrame(
        [
            {
                "employment_episode_id": "E1",
                "work_date": date(2024, 1, 15),
                "recorded_at": pd.Timestamp("2024-01-15T12:00:00Z"),
                "overtime_hours": 1.0,
                "absence_code": None,
            },
            {
                "employment_episode_id": "E1",
                "work_date": date(2024, 2, 15),
                "recorded_at": pd.Timestamp("2024-02-15T12:00:00Z"),
                "overtime_hours": 2.0,
                "absence_code": "SICK",
            },
            {
                "employment_episode_id": "E1",
                "work_date": date(2024, 3, 30),
                "recorded_at": pd.Timestamp("2024-04-02T12:00:00Z"),
                "overtime_hours": 4.0,
                "absence_code": "PERSONAL",
            },
        ]
    )

    row = build_feature_mart(
        _episodes(("E1",)),
        attendance,
        _organization(("E1",)),
        _empty_separations(),
        config,
    ).employee_month_features.iloc[0]

    assert row["overtime_hours_1m"] == 0.0
    assert row["overtime_hours_3m"] == 3.0
    assert row["overtime_hours_6m"] == 3.0
    assert row["absence_days_1m"] == 0.0
    assert row["absence_days_3m"] == 1.0


def test_future_attendance_does_not_change_earlier_features() -> None:
    config = _config()
    base = pd.DataFrame(
        [
            {
                "employment_episode_id": "E1",
                "work_date": date(2024, 1, 20),
                "recorded_at": pd.Timestamp("2024-01-20T12:00:00Z"),
                "overtime_hours": 2.0,
                "absence_code": None,
            }
        ]
    )
    future = pd.concat(
        [
            base,
            pd.DataFrame(
                [
                    {
                        "employment_episode_id": "E1",
                        "work_date": date(2024, 4, 1),
                        "recorded_at": pd.Timestamp("2024-04-01T12:00:00Z"),
                        "overtime_hours": 99.0,
                        "absence_code": "ABSENT",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    first = build_feature_mart(
        _episodes(("E1",)),
        base,
        _organization(("E1",)),
        _empty_separations(),
        config,
    ).employee_month_features
    second = build_feature_mart(
        _episodes(("E1",)),
        future,
        _organization(("E1",)),
        _empty_separations(),
        config,
    ).employee_month_features

    pd.testing.assert_frame_equal(first, second)


def test_shift_rotation_and_promotion_respect_recorded_at() -> None:
    config = FeatureMartConfig(
        observation_start_month="2024-03",
        observation_end_date=date(2024, 7, 31),
        split_plan=(("train", 2), ("followup", 3)),
    )
    organization = pd.DataFrame(
        [
            {
                "employment_episode_id": "E1",
                "effective_start": pd.Timestamp("2023-01-01T00:00:00Z"),
                "effective_end": pd.Timestamp("2024-03-01T00:00:00Z"),
                "recorded_at": pd.Timestamp("2023-01-01T00:00:00Z"),
                "shift_code": "SHIFT_A",
                "job_level": "J1",
            },
            {
                "employment_episode_id": "E1",
                "effective_start": pd.Timestamp("2024-03-01T00:00:00Z"),
                "effective_end": None,
                "recorded_at": pd.Timestamp("2024-04-05T00:00:00Z"),
                "shift_code": "SHIFT_B",
                "job_level": "J2",
            },
        ]
    )
    mart = build_feature_mart(
        _episodes(("E1",)),
        _empty_attendance(),
        organization,
        _empty_separations(),
        config,
    ).employee_month_features.set_index("reference_date")

    march = mart.loc[date(2024, 3, 31)]
    april = mart.loc[date(2024, 4, 30)]
    assert march["shift_rotation_3m"] == 0
    assert pd.isna(march["months_since_promotion"])
    assert april["shift_rotation_3m"] == 1
    assert 1.9 <= april["months_since_promotion"] <= 2.1


def test_primary_labels_competing_events_and_notice_exclusion() -> None:
    ids = ("E-VOL", "E-COMP", "E-NEG", "E-NOTICE")
    episodes = _episodes(ids)
    separations = pd.DataFrame(
        [
            {
                "employment_episode_id": "E-VOL",
                "notice_date": date(2024, 3, 15),
                "last_working_date": date(2024, 4, 15),
                "separation_type": "VOLUNTARY_RESIGNATION",
                "recorded_at": pd.Timestamp("2024-03-15T12:00:00Z"),
            },
            {
                "employment_episode_id": "E-COMP",
                "notice_date": None,
                "last_working_date": date(2024, 4, 1),
                "separation_type": "TERMINATION_EMPLOYER",
                "recorded_at": pd.Timestamp("2024-04-01T12:00:00Z"),
            },
            {
                "employment_episode_id": "E-NOTICE",
                "notice_date": date(2024, 1, 15),
                "last_working_date": date(2024, 3, 1),
                "separation_type": "VOLUNTARY_RESIGNATION",
                "recorded_at": pd.Timestamp("2024-01-15T12:00:00Z"),
            },
        ]
    )
    mart = build_feature_mart(
        episodes,
        _empty_attendance(),
        _organization(ids),
        separations,
        _config(),
    ).employee_month_features
    january = mart.loc[
        mart["reference_date"] == date(2024, 1, 31)
    ].set_index("employment_episode_id")

    assert january.loc["E-VOL", "voluntary_attrition_90d"] == 1
    assert bool(january.loc["E-VOL", "proactive_prediction_eligible"])
    assert bool(january.loc["E-COMP", "competing_event_90d"])
    assert pd.isna(january.loc["E-COMP", "voluntary_attrition_90d"])
    assert january.loc["E-NEG", "voluntary_attrition_90d"] == 0
    assert not bool(
        january.loc["E-NOTICE", "proactive_prediction_eligible"]
    )
    assert pd.isna(january.loc["E-NOTICE", "voluntary_attrition_90d"])


def test_incomplete_followup_has_null_label() -> None:
    config = FeatureMartConfig(
        observation_start_month="2024-01",
        observation_end_date=date(2024, 4, 29),
        split_plan=(("train", 1), ("followup", 3)),
    )
    row = build_feature_mart(
        _episodes(("E1",)),
        _empty_attendance(),
        _organization(("E1",)),
        _empty_separations(),
        config,
    ).employee_month_features.iloc[0]

    assert not bool(row["complete_followup_90d"])
    assert pd.isna(row["voluntary_attrition_90d"])


def test_reference_rows_are_unique_and_within_at_risk_episode() -> None:
    episodes = pd.DataFrame(
        [
            {
                "employment_episode_id": "E1",
                "episode_start_date": date(2024, 1, 10),
                "episode_end_date": date(2024, 2, 29),
            }
        ]
    )
    mart = build_feature_mart(
        episodes,
        _empty_attendance(),
        _organization(("E1",)),
        _empty_separations(),
        _config(),
    ).employee_month_features

    assert mart["reference_date"].tolist() == [date(2024, 1, 31)]
    assert not mart.duplicated(
        ["employment_episode_id", "reference_date"]
    ).any()
