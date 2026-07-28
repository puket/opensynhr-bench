from __future__ import annotations

from datetime import UTC, date, datetime

from opensynhr.contracts import (
    COMPETING_SEPARATION_TYPES,
    PROHIBITED_CLEAN_FEATURE_FIELDS,
    SeparationType,
)


def state_available_as_of(
    *,
    effective_start: datetime,
    effective_end: datetime | None,
    recorded_at: datetime,
    reference_timestamp: datetime,
) -> bool:
    return (
        effective_start <= reference_timestamp
        and (effective_end is None or reference_timestamp < effective_end)
        and recorded_at <= reference_timestamp
    )


def proactive_row_eligible(reference_date: date, notice_date: date | None) -> bool:
    return notice_date is None or reference_date < notice_date


def test_late_recorded_state_is_not_available_early() -> None:
    reference = datetime(2024, 1, 31, 23, 59, 59, tzinfo=UTC)
    assert not state_available_as_of(
        effective_start=datetime(2024, 1, 1, tzinfo=UTC),
        effective_end=None,
        recorded_at=datetime(2024, 2, 5, tzinfo=UTC),
        reference_timestamp=reference,
    )


def test_effective_end_is_exclusive() -> None:
    end = datetime(2024, 2, 1, tzinfo=UTC)
    assert not state_available_as_of(
        effective_start=datetime(2024, 1, 1, tzinfo=UTC),
        effective_end=end,
        recorded_at=datetime(2024, 1, 1, tzinfo=UTC),
        reference_timestamp=end,
    )


def test_reference_date_at_or_after_notice_is_ineligible() -> None:
    notice = date(2024, 1, 20)
    assert proactive_row_eligible(date(2023, 12, 31), notice)
    assert not proactive_row_eligible(date(2024, 1, 20), notice)
    assert not proactive_row_eligible(date(2024, 1, 31), notice)


def test_target_and_competing_types_are_disjoint() -> None:
    assert SeparationType.VOLUNTARY_RESIGNATION not in COMPETING_SEPARATION_TYPES


def test_prohibited_feature_registry_contains_direct_leakage_fields() -> None:
    required = {
        "notice_date",
        "last_working_date",
        "separation_type",
        "reason_code",
        "voluntary_attrition_90d",
    }
    assert required.issubset(PROHIBITED_CLEAN_FEATURE_FIELDS)
