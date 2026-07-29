from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from opensynhr.contracts import (
    COMPETING_SEPARATION_TYPES,
    TARGET_SEPARATION_TYPE,
    ContractType,
    SeparationType,
)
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
from opensynhr.generator.separation import (
    SeparationGeneratorConfig,
    generate_separation_events,
    validate_separation_events,
)


def _upstream(seed: int = 401) -> tuple[pd.DataFrame, pd.DataFrame]:
    population = generate_population(
        PopulationGeneratorConfig(
            population_size=90,
            history_start_date=date(2022, 1, 1),
            observation_end_date=date(2024, 3, 31),
            seed=seed,
            episode_end_probability=0.70,
            rehire_probability=0.25,
            fixed_term_probability=0.35,
        )
    )
    organization = generate_organization_history(
        population.employment_episode,
        OrganizationHistoryGeneratorConfig(
            seed=seed + 1,
            observation_end_date=date(2024, 3, 31),
            annual_change_rate=0.9,
        ),
    )
    attendance = generate_attendance(
        population.employment_episode,
        organization.organization_history,
        AttendanceGeneratorConfig(
            seed=seed + 2,
            observation_end_date=date(2024, 3, 31),
            absence_probability_direct=0.05,
            absence_probability_indirect=0.04,
            late_probability_direct=0.10,
            late_probability_indirect=0.07,
        ),
    )
    return population.employment_episode, attendance.attendance_daily


def _config(seed: int = 404) -> SeparationGeneratorConfig:
    return SeparationGeneratorConfig(
        seed=seed,
        observation_end_date=date(2024, 3, 31),
        late_recording_probability=0.30,
    )


def test_generation_is_deterministic_for_same_seed() -> None:
    episodes, attendance = _upstream()
    first = generate_separation_events(episodes, attendance, _config(seed=10))
    second = generate_separation_events(episodes, attendance, _config(seed=10))

    pd.testing.assert_frame_equal(
        first.separation_events,
        second.separation_events,
    )


def test_different_seed_changes_separation_events() -> None:
    episodes, attendance = _upstream(seed=402)
    first = generate_separation_events(episodes, attendance, _config(seed=11))
    second = generate_separation_events(episodes, attendance, _config(seed=12))

    assert not first.separation_events.equals(second.separation_events)


def test_closed_episodes_have_one_event_and_open_episodes_are_censored() -> None:
    episodes, attendance = _upstream(seed=403)
    events = generate_separation_events(
        episodes,
        attendance,
        _config(seed=13),
    ).separation_events

    closed_ids = set(
        episodes.loc[
            episodes["episode_end_date"].notna(),
            "employment_episode_id",
        ]
    )
    open_ids = set(
        episodes.loc[
            episodes["episode_end_date"].isna(),
            "employment_episode_id",
        ]
    )
    event_ids = set(events["employment_episode_id"])

    assert event_ids == closed_ids
    assert event_ids.isdisjoint(open_ids)
    assert not events["employment_episode_id"].duplicated().any()


def test_last_working_date_matches_episode_end_and_notice_is_valid() -> None:
    episodes, attendance = _upstream(seed=404)
    events = generate_separation_events(
        episodes,
        attendance,
        _config(seed=14),
    ).separation_events
    joined = events.merge(
        episodes[
            [
                "employment_episode_id",
                "episode_start_date",
                "episode_end_date",
            ]
        ],
        on="employment_episode_id",
        validate="one_to_one",
    )

    assert (
        pd.to_datetime(joined["last_working_date"])
        == pd.to_datetime(joined["episode_end_date"])
    ).all()
    has_notice = joined["notice_date"].notna()
    assert (
        pd.to_datetime(joined.loc[has_notice, "notice_date"])
        >= pd.to_datetime(joined.loc[has_notice, "episode_start_date"])
    ).all()
    assert (
        pd.to_datetime(joined.loc[has_notice, "notice_date"])
        <= pd.to_datetime(joined.loc[has_notice, "last_working_date"])
    ).all()


def test_planned_fixed_term_end_is_forced_to_contract_end() -> None:
    episodes = pd.DataFrame(
        [
            {
                "employment_episode_id": "E-FIXED-1",
                "synthetic_person_id": "P-1",
                "episode_start_date": date(2023, 1, 1),
                "episode_end_date": date(2023, 12, 31),
                "contract_type": ContractType.FIXED_TERM.value,
                "labor_type": "DIRECT",
                "planned_contract_end_date": date(2023, 12, 31),
            }
        ]
    )
    attendance = pd.DataFrame(
        [
            {
                "employment_episode_id": "E-FIXED-1",
                "work_date": date(2023, 12, 29),
                "absence_code": None,
                "late_minutes": 0,
                "overtime_hours": 0.0,
            }
        ]
    )

    event = generate_separation_events(
        episodes,
        attendance,
        _config(seed=15),
    ).separation_events.iloc[0]

    assert event["separation_type"] == SeparationType.CONTRACT_END.value
    assert pd.isna(event["notice_date"])
    assert event["reason_code"] == "CONTRACT_COMPLETED"


def test_voluntary_is_target_and_all_other_types_are_competing() -> None:
    episodes, attendance = _upstream(seed=405)
    events = generate_separation_events(
        episodes,
        attendance,
        _config(seed=16),
    ).separation_events

    voluntary = events[
        events["separation_type"] == TARGET_SEPARATION_TYPE.value
    ]
    assert not voluntary.empty
    assert voluntary["notice_date"].notna().all()

    non_target = {
        SeparationType(value)
        for value in events.loc[
            events["separation_type"] != TARGET_SEPARATION_TYPE.value,
            "separation_type",
        ]
    }
    assert non_target.issubset(COMPETING_SEPARATION_TYPES)


def test_future_attendance_rows_do_not_change_generated_events() -> None:
    episodes, attendance = _upstream(seed=406)
    config = _config(seed=17)
    first = generate_separation_events(
        episodes,
        attendance,
        config,
    ).separation_events

    closed_episode = episodes.loc[
        episodes["episode_end_date"].notna()
    ].iloc[0]
    future_row = {
        "employment_episode_id": closed_episode["employment_episode_id"],
        "work_date": pd.Timestamp(closed_episode["episode_end_date"]).date()
        + pd.Timedelta(days=30),
        "absence_code": "ABSENT",
        "late_minutes": 300,
        "overtime_hours": 0.0,
    }
    augmented = pd.concat(
        [attendance, pd.DataFrame([future_row])],
        ignore_index=True,
    )
    second = generate_separation_events(
        episodes,
        augmented,
        config,
    ).separation_events

    pd.testing.assert_frame_equal(first, second)


def test_validator_rejects_notice_after_last_working_date() -> None:
    episodes, attendance = _upstream(seed=407)
    config = _config(seed=18)
    events = generate_separation_events(
        episodes,
        attendance,
        config,
    ).separation_events.copy()
    index = events.index[0]
    events.loc[index, "notice_date"] = (
        pd.Timestamp(events.loc[index, "last_working_date"]).date()
        + pd.Timedelta(days=1)
    )

    with pytest.raises(ValueError, match="notice_date"):
        validate_separation_events(events, episodes, config)
