from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from opensynhr.contracts import (
    COMPETING_SEPARATION_TYPES,
    PROHIBITED_CLEAN_FEATURE_FIELDS,
    TARGET_SEPARATION_TYPE,
    OfficialSplit,
    SeparationType,
)

_ALLOWED_SPLITS = frozenset(item.value for item in OfficialSplit)
_PREDICTION_SPLITS = frozenset(
    {
        OfficialSplit.TRAIN.value,
        OfficialSplit.EMBARGO.value,
        OfficialSplit.VALIDATION.value,
        OfficialSplit.TEST.value,
    }
)
_FEATURE_COLUMNS = (
    "employment_episode_id",
    "reference_date",
    "available_history_days",
    "available_history_months",
    "tenure_months",
    "overtime_hours_1m",
    "overtime_hours_3m",
    "overtime_hours_6m",
    "absence_days_1m",
    "absence_days_3m",
    "absence_days_6m",
    "shift_rotation_3m",
    "months_since_promotion",
    "complete_followup_90d",
    "competing_event_90d",
    "proactive_prediction_eligible",
    "voluntary_attrition_90d",
    "official_split",
)


@dataclass(frozen=True)
class FeatureMartConfig:
    observation_start_month: str
    observation_end_date: date
    horizon_days: int = 90
    average_month_days: float = 30.4375
    job_level_order: tuple[str, ...] = ("J1", "J2", "J3", "J4", "J5")
    split_plan: tuple[tuple[str, int], ...] = (
        (OfficialSplit.TRAIN.value, 24),
        (OfficialSplit.EMBARGO.value, 3),
        (OfficialSplit.VALIDATION.value, 6),
        (OfficialSplit.EMBARGO.value, 3),
        (OfficialSplit.TEST.value, 12),
        (OfficialSplit.FOLLOWUP.value, 3),
    )

    def validate(self) -> None:
        try:
            start_period = pd.Period(self.observation_start_month, freq="M")
        except ValueError as exc:
            raise ValueError(
                "observation_start_month must use YYYY-MM format."
            ) from exc
        if str(start_period) != self.observation_start_month:
            raise ValueError(
                "observation_start_month must use canonical YYYY-MM format."
            )
        if self.horizon_days < 1:
            raise ValueError("horizon_days must be positive.")
        if not np.isfinite(self.average_month_days) or self.average_month_days <= 0:
            raise ValueError("average_month_days must be positive and finite.")
        if not self.job_level_order:
            raise ValueError("job_level_order must not be empty.")
        if len(set(self.job_level_order)) != len(self.job_level_order):
            raise ValueError("job_level_order must contain unique values.")
        if not self.split_plan:
            raise ValueError("split_plan must not be empty.")
        if any(split not in _ALLOWED_SPLITS for split, _ in self.split_plan):
            raise ValueError("split_plan contains an unsupported split.")
        if any(months < 1 for _, months in self.split_plan):
            raise ValueError("Every split-plan segment must contain at least one month.")
        if not any(
            split == OfficialSplit.FOLLOWUP.value
            for split, _ in self.split_plan
        ):
            raise ValueError("split_plan must contain a followup segment.")
        if self.split_plan[-1][0] != OfficialSplit.FOLLOWUP.value:
            raise ValueError("The final split-plan segment must be followup.")

        total_months = sum(months for _, months in self.split_plan)
        expected_end = start_period + total_months - 1
        actual_end = pd.Period(self.observation_end_date, freq="M")
        if expected_end != actual_end:
            raise ValueError(
                "split_plan must cover every month from observation_start_month "
                "through observation_end_date exactly."
            )
        followup_months = sum(
            months
            for split, months in self.split_plan
            if split == OfficialSplit.FOLLOWUP.value
        )
        minimum_followup = int(np.ceil(self.horizon_days / self.average_month_days))
        if followup_months < minimum_followup:
            raise ValueError(
                "followup months are insufficient for the configured horizon."
            )


@dataclass(frozen=True)
class FeatureMartTables:
    employee_month_features: pd.DataFrame
    official_splits: pd.DataFrame


def _parse_date(value: Any, *, field_name: str) -> date:
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be an ISO date string.")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} must use YYYY-MM-DD format.") from exc


def _parse_split_plan(
    loaded: dict[str, Any],
    default: tuple[tuple[str, int], ...],
) -> tuple[tuple[str, int], ...]:
    raw = loaded.get(
        "split_plan",
        [{"split": split, "months": months} for split, months in default],
    )
    if not isinstance(raw, list):
        raise TypeError("split_plan must be a YAML sequence.")

    parsed: list[tuple[str, int]] = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, dict):
            raise TypeError(f"split_plan item {index} must be a YAML mapping.")
        if set(item) != {"split", "months"}:
            raise ValueError(
                f"split_plan item {index} must contain split and months."
            )
        parsed.append((str(item["split"]), int(item["months"])))
    return tuple(parsed)


def load_feature_mart_config(path: str | Path) -> FeatureMartConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Feature-mart config not found: {config_path}")

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("Feature-mart config must contain a YAML mapping.")

    required = {"observation_start_month", "observation_end_date"}
    missing = sorted(required - loaded.keys())
    if missing:
        raise ValueError(f"Missing required feature-mart fields: {missing}")

    defaults = FeatureMartConfig(
        observation_start_month=str(loaded["observation_start_month"]),
        observation_end_date=_parse_date(
            loaded["observation_end_date"],
            field_name="observation_end_date",
        ),
    )
    raw_levels = loaded.get("job_level_order", defaults.job_level_order)
    if not isinstance(raw_levels, (list, tuple)):
        raise TypeError("job_level_order must be a YAML sequence.")

    config = FeatureMartConfig(
        observation_start_month=str(loaded["observation_start_month"]),
        observation_end_date=_parse_date(
            loaded["observation_end_date"],
            field_name="observation_end_date",
        ),
        horizon_days=int(loaded.get("horizon_days", defaults.horizon_days)),
        average_month_days=float(
            loaded.get("average_month_days", defaults.average_month_days)
        ),
        job_level_order=tuple(str(level) for level in raw_levels),
        split_plan=_parse_split_plan(loaded, defaults.split_plan),
    )
    config.validate()
    return config


def build_official_splits(config: FeatureMartConfig) -> pd.DataFrame:
    config.validate()
    current = pd.Period(config.observation_start_month, freq="M")
    rows: list[dict[str, Any]] = []
    split_order = 1
    for split, months in config.split_plan:
        for _ in range(months):
            rows.append(
                {
                    "reference_month": str(current),
                    "split": split,
                    "split_order": split_order,
                }
            )
            current += 1
            split_order += 1
    return pd.DataFrame(rows)


def _reference_timestamp(reference_date: date) -> pd.Timestamp:
    return (
        pd.Timestamp(reference_date, tz="UTC")
        + pd.Timedelta(days=1)
        - pd.Timedelta(seconds=1)
    )


def _window_start(reference_date: date, months: int) -> date:
    reference_period = pd.Period(reference_date, freq="M")
    start_period = reference_period - months + 1
    return start_period.start_time.date()


def _completed_months(start_date: date, reference_date: date) -> int:
    months = (
        (reference_date.year - start_date.year) * 12
        + reference_date.month
        - start_date.month
    )
    if reference_date.day < start_date.day:
        months -= 1
    return max(months, 0)


def _to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True)


def _prepare_inputs(
    employment_episode: pd.DataFrame,
    attendance_daily: pd.DataFrame,
    organization_history: pd.DataFrame,
    separation_events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    episodes = employment_episode.copy()
    episodes["episode_start_date"] = pd.to_datetime(
        episodes["episode_start_date"]
    ).dt.date
    episodes["episode_end_date"] = pd.to_datetime(
        episodes["episode_end_date"], errors="coerce"
    ).dt.date

    attendance = attendance_daily.copy()
    attendance["work_date"] = pd.to_datetime(attendance["work_date"]).dt.date
    attendance["recorded_at"] = _to_utc(attendance["recorded_at"])

    organization = organization_history.copy()
    organization["effective_start"] = _to_utc(organization["effective_start"])
    organization["effective_end"] = _to_utc(organization["effective_end"])
    organization["recorded_at"] = _to_utc(organization["recorded_at"])

    separations = separation_events.copy()
    if not separations.empty:
        separations["notice_date"] = pd.to_datetime(
            separations["notice_date"], errors="coerce"
        ).dt.date
        separations["last_working_date"] = pd.to_datetime(
            separations["last_working_date"]
        ).dt.date
        separations["recorded_at"] = _to_utc(separations["recorded_at"])
    return episodes, attendance, organization, separations


def _validate_input_columns(
    employment_episode: pd.DataFrame,
    attendance_daily: pd.DataFrame,
    organization_history: pd.DataFrame,
    separation_events: pd.DataFrame,
) -> None:
    requirements = {
        "employment_episode": {
            "employment_episode_id",
            "episode_start_date",
            "episode_end_date",
        },
        "attendance_daily": {
            "employment_episode_id",
            "work_date",
            "recorded_at",
            "overtime_hours",
            "absence_code",
        },
        "organization_history": {
            "employment_episode_id",
            "effective_start",
            "effective_end",
            "recorded_at",
            "shift_code",
            "job_level",
        },
        "separation_events": {
            "employment_episode_id",
            "notice_date",
            "last_working_date",
            "separation_type",
            "recorded_at",
        },
    }
    frames = {
        "employment_episode": employment_episode,
        "attendance_daily": attendance_daily,
        "organization_history": organization_history,
        "separation_events": separation_events,
    }
    for table_name, required in requirements.items():
        missing = sorted(required - set(frames[table_name].columns))
        if missing:
            raise ValueError(f"{table_name} is missing columns: {missing}")


def _month_ordinal(value: date) -> int:
    return value.year * 12 + value.month


def _attendance_features(
    attendance: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    reference_date: date,
) -> dict[str, float]:
    if attendance is None:
        return {
            "overtime_hours_1m": 0.0,
            "overtime_hours_3m": 0.0,
            "overtime_hours_6m": 0.0,
            "absence_days_1m": 0.0,
            "absence_days_3m": 0.0,
            "absence_days_6m": 0.0,
        }

    work_month, available_month, overtime, absence = attendance
    reference_month = _month_ordinal(reference_date)
    available = (work_month <= reference_month) & (
        available_month <= reference_month
    )

    features: dict[str, float] = {}
    for months in (1, 3, 6):
        in_window = available & (
            work_month >= reference_month - months + 1
        )
        features[f"overtime_hours_{months}m"] = round(
            float(overtime[in_window].sum()),
            2,
        )
        features[f"absence_days_{months}m"] = float(
            absence[in_window].sum()
        )
    return features


def _organization_features(
    organization: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    reference_date: date,
    reference_timestamp: pd.Timestamp,
    config: FeatureMartConfig,
) -> tuple[int, float | None]:
    effective_start, recorded_at, shifts, job_levels = organization
    reference_ns = reference_timestamp.to_datetime64().astype("datetime64[ns]").astype(
        "int64"
    )
    available_mask = (effective_start <= reference_ns) & (
        recorded_at <= reference_ns
    )
    if not available_mask.any():
        raise ValueError("No organization state is available at reference time.")

    available_starts = effective_start[available_mask]
    available_shifts = shifts[available_mask]
    available_levels = job_levels[available_mask]
    shift_window_start = pd.Timestamp(
        _window_start(reference_date, 3),
        tz="UTC",
    ).to_datetime64().astype("datetime64[ns]").astype("int64")

    if len(available_shifts) < 2:
        shift_rotations = 0
    else:
        changed = available_shifts[1:] != available_shifts[:-1]
        inside_window = available_starts[1:] >= shift_window_start
        shift_rotations = int((changed & inside_window).sum())

    rank = {level: index for index, level in enumerate(config.job_level_order)}
    try:
        level_ranks = np.asarray(
            [rank[str(level)] for level in available_levels],
            dtype=np.int16,
        )
    except KeyError as exc:
        raise ValueError(
            f"Unknown job level in organization history: {exc.args[0]}"
        ) from exc

    months_since_promotion = None
    if len(level_ranks) >= 2:
        promotion_positions = np.flatnonzero(level_ranks[1:] > level_ranks[:-1]) + 1
        if len(promotion_positions):
            promotion_ns = available_starts[promotion_positions[-1]]
            promotion_date = pd.Timestamp(promotion_ns, tz="UTC").normalize()
            elapsed_days = (
                pd.Timestamp(reference_date, tz="UTC") - promotion_date
            ).days
            months_since_promotion = round(
                max(elapsed_days, 0) / config.average_month_days,
                4,
            )
    return shift_rotations, months_since_promotion


def _label_fields(
    event: pd.Series | None,
    reference_date: date,
    config: FeatureMartConfig,
) -> tuple[bool, bool, bool, int | None]:
    horizon_end = reference_date + timedelta(days=config.horizon_days)
    event_in_horizon = False
    competing_event = False
    target_event = False
    notice_date: date | None = None

    event_observed = False
    if event is not None:
        event_date = event["last_working_date"]
        notice_value = event["notice_date"]
        notice_date = None if pd.isna(notice_value) else notice_value
        event_in_horizon = reference_date < event_date <= horizon_end
        event_observed = (
            event["recorded_at"]
            <= _reference_timestamp(config.observation_end_date)
        )
        if event_in_horizon and event_observed:
            event_type = SeparationType(str(event["separation_type"]))
            target_event = event_type is TARGET_SEPARATION_TYPE
            competing_event = event_type in COMPETING_SEPARATION_TYPES

    unobserved_event_in_horizon = event_in_horizon and not event_observed
    complete_followup = (
        (event_in_horizon and event_observed)
        or (
            config.observation_end_date >= horizon_end
            and not unobserved_event_in_horizon
        )
    )
    proactive_eligible = notice_date is None or reference_date < notice_date

    label: int | None
    if not proactive_eligible or competing_event or not complete_followup:
        label = None
    elif target_event:
        label = 1
    else:
        label = 0
    return (
        complete_followup,
        competing_event,
        proactive_eligible,
        label,
    )


def build_feature_mart(
    employment_episode: pd.DataFrame,
    attendance_daily: pd.DataFrame,
    organization_history: pd.DataFrame,
    separation_events: pd.DataFrame,
    config: FeatureMartConfig,
) -> FeatureMartTables:
    config.validate()
    _validate_input_columns(
        employment_episode,
        attendance_daily,
        organization_history,
        separation_events,
    )
    episodes, attendance, organization, separations = _prepare_inputs(
        employment_episode,
        attendance_daily,
        organization_history,
        separation_events,
    )

    official_splits = build_official_splits(config)
    prediction_splits = official_splits.loc[
        official_splits["split"].isin(_PREDICTION_SPLITS)
    ].copy()
    prediction_splits["reference_date"] = prediction_splits[
        "reference_month"
    ].map(lambda value: pd.Period(value, freq="M").end_time.date())

    if attendance.empty:
        attendance_monthly = pd.DataFrame(
            columns=[
                "employment_episode_id",
                "work_month",
                "available_month",
                "overtime_hours",
                "absence_days",
            ]
        )
    else:
        attendance["work_month"] = attendance["work_date"].map(_month_ordinal)
        attendance["available_month"] = (
            attendance["recorded_at"].dt.year * 12
            + attendance["recorded_at"].dt.month
        )
        attendance["absence_days"] = attendance["absence_code"].notna().astype(
            "int16"
        )
        attendance_monthly = (
            attendance.groupby(
                [
                    "employment_episode_id",
                    "work_month",
                    "available_month",
                ],
                as_index=False,
                sort=True,
            )
            .agg(
                overtime_hours=("overtime_hours", "sum"),
                absence_days=("absence_days", "sum"),
            )
        )

    attendance_by_episode = {
        str(episode_id): (
            rows["work_month"].to_numpy(dtype=np.int32),
            rows["available_month"].to_numpy(dtype=np.int32),
            rows["overtime_hours"].to_numpy(dtype=float),
            rows["absence_days"].to_numpy(dtype=float),
        )
        for episode_id, rows in attendance_monthly.groupby(
            "employment_episode_id",
            sort=False,
        )
    }
    organization_by_episode = {
        str(episode_id): (
            rows["effective_start"]
            .to_numpy(dtype="datetime64[ns]")
            .astype("int64"),
            rows["recorded_at"]
            .to_numpy(dtype="datetime64[ns]")
            .astype("int64"),
            rows["shift_code"].astype(str).to_numpy(dtype=object),
            rows["job_level"].astype(str).to_numpy(dtype=object),
        )
        for episode_id, rows in organization.sort_values(
            ["employment_episode_id", "effective_start"]
        ).groupby("employment_episode_id", sort=False)
    }
    separation_lookup = {
        str(row.employment_episode_id): pd.Series(row._asdict())
        for row in separations.itertuples(index=False)
    }

    rows: list[dict[str, Any]] = []
    for episode in episodes.sort_values("employment_episode_id").itertuples(
        index=False
    ):
        episode_id = str(episode.employment_episode_id)
        episode_start = episode.episode_start_date
        episode_end = (
            None if pd.isna(episode.episode_end_date) else episode.episode_end_date
        )
        episode_attendance = attendance_by_episode.get(episode_id)
        episode_organization = organization_by_episode.get(episode_id)
        if episode_organization is None:
            raise ValueError(
                f"Employment episode has no organization history: {episode_id}"
            )
        event = separation_lookup.get(episode_id)

        for split_row in prediction_splits.itertuples(index=False):
            reference_date = split_row.reference_date
            if reference_date < episode_start:
                continue
            if episode_end is not None and reference_date >= episode_end:
                continue

            reference_timestamp = _reference_timestamp(reference_date)
            attendance_features = _attendance_features(
                episode_attendance,
                reference_date,
            )
            shift_rotation, months_since_promotion = _organization_features(
                episode_organization,
                reference_date,
                reference_timestamp,
                config,
            )
            (
                complete_followup,
                competing_event,
                proactive_eligible,
                label,
            ) = _label_fields(event, reference_date, config)

            available_history_days = (reference_date - episode_start).days + 1
            rows.append(
                {
                    "employment_episode_id": episode_id,
                    "reference_date": reference_date,
                    "available_history_days": available_history_days,
                    "available_history_months": round(
                        available_history_days / config.average_month_days,
                        4,
                    ),
                    "tenure_months": _completed_months(
                        episode_start,
                        reference_date,
                    ),
                    **attendance_features,
                    "shift_rotation_3m": shift_rotation,
                    "months_since_promotion": months_since_promotion,
                    "complete_followup_90d": complete_followup,
                    "competing_event_90d": competing_event,
                    "proactive_prediction_eligible": proactive_eligible,
                    "voluntary_attrition_90d": label,
                    "official_split": split_row.split,
                }
            )

    employee_month_features = pd.DataFrame(rows, columns=_FEATURE_COLUMNS)
    if not employee_month_features.empty:
        employee_month_features["voluntary_attrition_90d"] = (
            employee_month_features["voluntary_attrition_90d"].astype("Int8")
        )
        employee_month_features = employee_month_features.sort_values(
            ["reference_date", "employment_episode_id"],
            ignore_index=True,
        )

    tables = FeatureMartTables(
        employee_month_features=employee_month_features,
        official_splits=official_splits,
    )
    validate_feature_mart(tables, episodes, separations, config)
    return tables


def validate_feature_mart(
    tables: FeatureMartTables,
    employment_episode: pd.DataFrame,
    separation_events: pd.DataFrame,
    config: FeatureMartConfig,
) -> None:
    features = tables.employee_month_features
    splits = tables.official_splits

    missing_features = sorted(set(_FEATURE_COLUMNS) - set(features.columns))
    if missing_features:
        raise ValueError(f"Feature mart is missing columns: {missing_features}")
    split_columns = {"reference_month", "split", "split_order"}
    missing_splits = sorted(split_columns - set(splits.columns))
    if missing_splits:
        raise ValueError(f"Official splits are missing columns: {missing_splits}")

    prohibited = set(features.columns) & PROHIBITED_CLEAN_FEATURE_FIELDS
    prohibited.discard("voluntary_attrition_90d")
    if prohibited:
        raise ValueError(
            f"Clean feature mart contains prohibited fields: {sorted(prohibited)}"
        )
    if features.duplicated(["employment_episode_id", "reference_date"]).any():
        raise ValueError("Employee-month primary keys must be unique.")
    if splits["reference_month"].duplicated().any():
        raise ValueError("Every reference month must have one official split.")
    if splits["split_order"].tolist() != list(range(1, len(splits) + 1)):
        raise ValueError("Official split_order must be contiguous and one-based.")
    if not set(splits["split"]).issubset(_ALLOWED_SPLITS):
        raise ValueError("Official splits contain an invalid split value.")
    if OfficialSplit.FOLLOWUP.value in set(features["official_split"]):
        raise ValueError("Followup-only months must not be prediction rows.")

    split_lookup = splits.set_index("reference_month")["split"].to_dict()
    for row in features.itertuples(index=False):
        reference_month = pd.Period(row.reference_date, freq="M").strftime("%Y-%m")
        if split_lookup.get(reference_month) != row.official_split:
            raise ValueError("Feature row does not match its official month split.")
        if row.available_history_days < 1 or row.available_history_months < 0:
            raise ValueError("Available-history values must be non-negative.")
        if row.tenure_months < 0:
            raise ValueError("tenure_months must be non-negative.")
        if row.competing_event_90d and not pd.isna(row.voluntary_attrition_90d):
            raise ValueError("Competing-event rows must have a null binary label.")
        if not row.proactive_prediction_eligible and not pd.isna(
            row.voluntary_attrition_90d
        ):
            raise ValueError("Ineligible rows must have a null binary label.")
        if not pd.isna(row.voluntary_attrition_90d):
            if row.voluntary_attrition_90d not in (0, 1):
                raise ValueError("Binary labels must be zero, one, or null.")
            if not row.complete_followup_90d:
                raise ValueError("Observed binary labels require complete follow-up.")

    episode_lookup = employment_episode.set_index("employment_episode_id")
    for row in features.itertuples(index=False):
        episode = episode_lookup.loc[row.employment_episode_id]
        reference_date = row.reference_date
        start_date = episode["episode_start_date"]
        end_value = episode["episode_end_date"]
        if reference_date < start_date:
            raise ValueError("Feature row precedes its employment episode.")
        if not pd.isna(end_value) and reference_date >= end_value:
            raise ValueError("Feature row is not in the episode at-risk period.")

    if not separation_events.empty and separation_events[
        "employment_episode_id"
    ].duplicated().any():
        raise ValueError("At most one separation event is allowed per episode.")
    config.validate()


def write_feature_mart(
    tables: FeatureMartTables,
    output_dir: str | Path,
    config: FeatureMartConfig,
) -> dict[str, str]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    feature_path = destination / "employee_month_features.parquet"
    split_path = destination / "official_splits.parquet"
    summary_path = destination / "feature_mart_summary.json"

    tables.employee_month_features.to_parquet(feature_path, index=False)
    tables.official_splits.to_parquet(split_path, index=False)

    features = tables.employee_month_features
    labels = features["voluntary_attrition_90d"]
    summary = {
        "config": {
            **asdict(config),
            "observation_end_date": config.observation_end_date.isoformat(),
            "job_level_order": list(config.job_level_order),
            "split_plan": [
                {"split": split, "months": months}
                for split, months in config.split_plan
            ],
        },
        "row_counts": {
            "employee_month_features": len(features),
            "employment_episodes": int(
                features["employment_episode_id"].nunique()
            ),
            "official_split_months": len(tables.official_splits),
        },
        "split_row_counts": {
            str(key): int(value)
            for key, value in features["official_split"].value_counts().items()
        },
        "label_counts": {
            "positive": int((labels == 1).sum()),
            "negative": int((labels == 0).sum()),
            "null": int(labels.isna().sum()),
        },
        "eligible_rows": int(
            features["proactive_prediction_eligible"].sum()
        ),
        "complete_followup_rows": int(features["complete_followup_90d"].sum()),
        "competing_event_rows": int(features["competing_event_90d"].sum()),
        "reference_date_range": {
            "minimum": (
                None
                if features.empty
                else features["reference_date"].min().isoformat()
            ),
            "maximum": (
                None
                if features.empty
                else features["reference_date"].max().isoformat()
            ),
        },
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "employee_month_features": str(feature_path),
        "official_splits": str(split_path),
        "summary": str(summary_path),
    }
