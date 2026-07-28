from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from opensynhr.generator.attendance import (
    AttendanceGeneratorConfig,
    generate_attendance,
    validate_attendance,
)
from opensynhr.generator.organization_history import (
    OrganizationHistoryGeneratorConfig,
    generate_organization_history,
)
from opensynhr.generator.population import (
    PopulationGeneratorConfig,
    generate_population,
)


def _upstream(seed: int = 101) -> tuple[pd.DataFrame, pd.DataFrame]:
    population_config = PopulationGeneratorConfig(
        population_size=35,
        history_start_date=date(2023, 1, 1),
        observation_end_date=date(2024, 3, 31),
        seed=seed,
        episode_end_probability=0.45,
        rehire_probability=0.20,
    )
    episodes = generate_population(population_config).employment_episode
    organization_config = OrganizationHistoryGeneratorConfig(
        seed=seed + 1,
        observation_end_date=date(2024, 3, 31),
        annual_change_rate=1.2,
        minimum_days_between_changes=45,
    )
    history = generate_organization_history(
        episodes,
        organization_config,
    ).organization_history
    return episodes, history


def _config(seed: int = 202) -> AttendanceGeneratorConfig:
    return AttendanceGeneratorConfig(
        seed=seed,
        observation_end_date=date(2024, 3, 31),
        direct_saturday_probability=0.40,
        absence_probability_direct=0.05,
        absence_probability_indirect=0.04,
        late_probability_direct=0.12,
        late_probability_indirect=0.08,
        early_leave_probability_direct=0.05,
        early_leave_probability_indirect=0.04,
        overtime_probability_direct=0.50,
        overtime_probability_indirect=0.25,
        late_recording_probability=0.25,
    )


def test_generation_is_deterministic_for_same_seed() -> None:
    episodes, history = _upstream()
    first = generate_attendance(episodes, history, _config(seed=7))
    second = generate_attendance(episodes, history, _config(seed=7))

    pd.testing.assert_frame_equal(
        first.attendance_daily,
        second.attendance_daily,
    )


def test_different_seed_changes_attendance() -> None:
    episodes, history = _upstream()
    first = generate_attendance(episodes, history, _config(seed=7))
    second = generate_attendance(episodes, history, _config(seed=8))

    assert not first.attendance_daily.equals(second.attendance_daily)


def test_episode_day_keys_are_unique_and_rows_are_bounded() -> None:
    episodes, history = _upstream(seed=102)
    attendance = generate_attendance(
        episodes,
        history,
        _config(seed=203),
    ).attendance_daily

    assert not attendance.duplicated(
        ["employment_episode_id", "work_date"]
    ).any()
    assert attendance["scheduled_hours"].between(0, 24).all()
    assert attendance["actual_hours"].between(0, 24).all()
    assert attendance["overtime_hours"].between(0, 16).all()
    assert (attendance["late_minutes"] >= 0).all()
    assert (attendance["early_leave_minutes"] >= 0).all()


def test_absence_rows_have_zero_work_behavior_values() -> None:
    episodes, history = _upstream(seed=103)
    attendance = generate_attendance(
        episodes,
        history,
        _config(seed=204),
    ).attendance_daily
    absent = attendance["absence_code"].notna()

    assert absent.any()
    assert (
        attendance.loc[
            absent,
            [
                "actual_hours",
                "overtime_hours",
                "late_minutes",
                "early_leave_minutes",
            ],
        ]
        == 0
    ).all().all()


def test_shift_matches_business_effective_organization_state() -> None:
    episodes, history = _upstream(seed=104)
    config = _config(seed=205)
    attendance = generate_attendance(
        episodes,
        history,
        config,
    ).attendance_daily

    validate_attendance(attendance, episodes, history, config)

    changed_episode_counts = history.groupby("employment_episode_id").size()
    changed_ids = changed_episode_counts[changed_episode_counts > 1].index
    assert len(changed_ids) > 0


def test_recorded_at_is_never_before_work_date() -> None:
    episodes, history = _upstream(seed=105)
    attendance = generate_attendance(
        episodes,
        history,
        _config(seed=206),
    ).attendance_daily

    work_timestamp = pd.to_datetime(attendance["work_date"], utc=True)
    assert (attendance["recorded_at"] >= work_timestamp).all()
    assert (
        attendance["recorded_at"]
        > work_timestamp + pd.Timedelta(hours=23)
    ).any()


def test_validator_rejects_shift_mismatch() -> None:
    episodes, history = _upstream(seed=106)
    config = _config(seed=207)
    attendance = generate_attendance(
        episodes,
        history,
        config,
    ).attendance_daily.copy()
    attendance.loc[attendance.index[0], "shift_code"] = "INVALID_SHIFT"

    with pytest.raises(ValueError, match="shift mismatch"):
        validate_attendance(attendance, episodes, history, config)


def test_validator_handles_mixed_datetime_resolutions() -> None:
    episodes, history = _upstream(seed=107)
    config = _config(seed=208)
    attendance = generate_attendance(
        episodes,
        history,
        config,
    ).attendance_daily.copy()

    # Parquet/date conversions may preserve microsecond work-date resolution
    # while organization timestamps remain nanosecond resolution.
    attendance["work_date"] = pd.to_datetime(
        attendance["work_date"]
    ).astype("datetime64[us]")

    validate_attendance(attendance, episodes, history, config)
