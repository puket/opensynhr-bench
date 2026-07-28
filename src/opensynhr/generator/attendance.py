from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from opensynhr.contracts import LaborType

_ALLOWED_ABSENCE_CODES = frozenset(
    {"SICK", "PERSONAL", "UNPAID", "ABSENT", "OTHER"}
)


@dataclass(frozen=True)
class AttendanceGeneratorConfig:
    seed: int
    observation_end_date: date
    weekday_scheduled_hours: float = 8.0
    direct_saturday_probability: float = 0.30
    direct_saturday_hours: float = 8.0
    absence_probability_direct: float = 0.022
    absence_probability_indirect: float = 0.014
    late_probability_direct: float = 0.075
    late_probability_indirect: float = 0.040
    early_leave_probability_direct: float = 0.025
    early_leave_probability_indirect: float = 0.018
    overtime_probability_direct: float = 0.42
    overtime_probability_indirect: float = 0.16
    high_demand_months: tuple[int, ...] = (3, 6, 9, 12)
    high_demand_overtime_multiplier: float = 1.35
    behavior_propensity_sigma: float = 0.30
    mean_late_minutes: float = 12.0
    maximum_late_minutes: int = 120
    mean_early_leave_minutes: float = 35.0
    maximum_early_leave_minutes: int = 240
    maximum_overtime_hours: float = 4.0
    late_recording_probability: float = 0.06
    late_recording_min_days: int = 1
    late_recording_max_days: int = 3
    absence_code_weights: tuple[tuple[str, float], ...] = (
        ("SICK", 0.45),
        ("PERSONAL", 0.25),
        ("UNPAID", 0.10),
        ("ABSENT", 0.15),
        ("OTHER", 0.05),
    )

    def validate(self) -> None:
        probability_fields = {
            "direct_saturday_probability": self.direct_saturday_probability,
            "absence_probability_direct": self.absence_probability_direct,
            "absence_probability_indirect": self.absence_probability_indirect,
            "late_probability_direct": self.late_probability_direct,
            "late_probability_indirect": self.late_probability_indirect,
            "early_leave_probability_direct": self.early_leave_probability_direct,
            "early_leave_probability_indirect": self.early_leave_probability_indirect,
            "overtime_probability_direct": self.overtime_probability_direct,
            "overtime_probability_indirect": self.overtime_probability_indirect,
            "late_recording_probability": self.late_recording_probability,
        }
        for field_name, value in probability_fields.items():
            if not 0 <= value <= 1:
                raise ValueError(f"{field_name} must be between 0 and 1.")

        if not 0 < self.weekday_scheduled_hours <= 24:
            raise ValueError("weekday_scheduled_hours must be in (0, 24].")
        if not 0 < self.direct_saturday_hours <= 24:
            raise ValueError("direct_saturday_hours must be in (0, 24].")
        if self.high_demand_overtime_multiplier <= 0:
            raise ValueError("high_demand_overtime_multiplier must be positive.")
        if self.behavior_propensity_sigma < 0:
            raise ValueError("behavior_propensity_sigma must be non-negative.")
        if self.mean_late_minutes <= 0 or self.maximum_late_minutes < 1:
            raise ValueError("Late-minute parameters must be positive.")
        if (
            self.mean_early_leave_minutes <= 0
            or self.maximum_early_leave_minutes < 1
        ):
            raise ValueError("Early-leave parameters must be positive.")
        if not 0 <= self.maximum_overtime_hours <= 16:
            raise ValueError("maximum_overtime_hours must be between 0 and 16.")
        if self.late_recording_min_days < 1:
            raise ValueError("late_recording_min_days must be positive.")
        if self.late_recording_max_days < self.late_recording_min_days:
            raise ValueError(
                "late_recording_max_days must be at least "
                "late_recording_min_days."
            )
        if not self.high_demand_months:
            raise ValueError("high_demand_months must not be empty.")
        if any(month < 1 or month > 12 for month in self.high_demand_months):
            raise ValueError("high_demand_months must contain months 1 through 12.")
        if len(set(self.high_demand_months)) != len(self.high_demand_months):
            raise ValueError("high_demand_months must contain unique months.")

        weights = dict(self.absence_code_weights)
        unknown = set(weights) - _ALLOWED_ABSENCE_CODES
        missing = _ALLOWED_ABSENCE_CODES - set(weights)
        if unknown:
            raise ValueError(f"Unknown absence codes: {sorted(unknown)}")
        if missing:
            raise ValueError(f"Missing absence-code weights: {sorted(missing)}")
        if any(weight < 0 for weight in weights.values()):
            raise ValueError("Absence-code weights must be non-negative.")
        if sum(weights.values()) <= 0:
            raise ValueError("At least one absence-code weight must be positive.")


@dataclass(frozen=True)
class AttendanceTables:
    attendance_daily: pd.DataFrame


def _parse_date(value: Any, *, field_name: str) -> date:
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be an ISO date string.")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} must use YYYY-MM-DD format.") from exc


def load_attendance_config(path: str | Path) -> AttendanceGeneratorConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Attendance config not found: {config_path}")

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("Attendance config must contain a YAML mapping.")

    required = {"seed", "observation_end_date"}
    missing = sorted(required - loaded.keys())
    if missing:
        raise ValueError(f"Missing required attendance fields: {missing}")

    defaults = AttendanceGeneratorConfig(
        seed=int(loaded["seed"]),
        observation_end_date=_parse_date(
            loaded["observation_end_date"],
            field_name="observation_end_date",
        ),
    )
    raw_weights = loaded.get(
        "absence_code_weights",
        dict(defaults.absence_code_weights),
    )
    if not isinstance(raw_weights, dict):
        raise TypeError("absence_code_weights must be a YAML mapping.")

    raw_months = loaded.get("high_demand_months", defaults.high_demand_months)
    if not isinstance(raw_months, (list, tuple)):
        raise TypeError("high_demand_months must be a YAML sequence.")

    config = AttendanceGeneratorConfig(
        seed=int(loaded["seed"]),
        observation_end_date=_parse_date(
            loaded["observation_end_date"],
            field_name="observation_end_date",
        ),
        weekday_scheduled_hours=float(
            loaded.get(
                "weekday_scheduled_hours",
                defaults.weekday_scheduled_hours,
            )
        ),
        direct_saturday_probability=float(
            loaded.get(
                "direct_saturday_probability",
                defaults.direct_saturday_probability,
            )
        ),
        direct_saturday_hours=float(
            loaded.get("direct_saturday_hours", defaults.direct_saturday_hours)
        ),
        absence_probability_direct=float(
            loaded.get(
                "absence_probability_direct",
                defaults.absence_probability_direct,
            )
        ),
        absence_probability_indirect=float(
            loaded.get(
                "absence_probability_indirect",
                defaults.absence_probability_indirect,
            )
        ),
        late_probability_direct=float(
            loaded.get(
                "late_probability_direct",
                defaults.late_probability_direct,
            )
        ),
        late_probability_indirect=float(
            loaded.get(
                "late_probability_indirect",
                defaults.late_probability_indirect,
            )
        ),
        early_leave_probability_direct=float(
            loaded.get(
                "early_leave_probability_direct",
                defaults.early_leave_probability_direct,
            )
        ),
        early_leave_probability_indirect=float(
            loaded.get(
                "early_leave_probability_indirect",
                defaults.early_leave_probability_indirect,
            )
        ),
        overtime_probability_direct=float(
            loaded.get(
                "overtime_probability_direct",
                defaults.overtime_probability_direct,
            )
        ),
        overtime_probability_indirect=float(
            loaded.get(
                "overtime_probability_indirect",
                defaults.overtime_probability_indirect,
            )
        ),
        high_demand_months=tuple(int(month) for month in raw_months),
        high_demand_overtime_multiplier=float(
            loaded.get(
                "high_demand_overtime_multiplier",
                defaults.high_demand_overtime_multiplier,
            )
        ),
        behavior_propensity_sigma=float(
            loaded.get(
                "behavior_propensity_sigma",
                defaults.behavior_propensity_sigma,
            )
        ),
        mean_late_minutes=float(
            loaded.get("mean_late_minutes", defaults.mean_late_minutes)
        ),
        maximum_late_minutes=int(
            loaded.get(
                "maximum_late_minutes",
                defaults.maximum_late_minutes,
            )
        ),
        mean_early_leave_minutes=float(
            loaded.get(
                "mean_early_leave_minutes",
                defaults.mean_early_leave_minutes,
            )
        ),
        maximum_early_leave_minutes=int(
            loaded.get(
                "maximum_early_leave_minutes",
                defaults.maximum_early_leave_minutes,
            )
        ),
        maximum_overtime_hours=float(
            loaded.get(
                "maximum_overtime_hours",
                defaults.maximum_overtime_hours,
            )
        ),
        late_recording_probability=float(
            loaded.get(
                "late_recording_probability",
                defaults.late_recording_probability,
            )
        ),
        late_recording_min_days=int(
            loaded.get(
                "late_recording_min_days",
                defaults.late_recording_min_days,
            )
        ),
        late_recording_max_days=int(
            loaded.get(
                "late_recording_max_days",
                defaults.late_recording_max_days,
            )
        ),
        absence_code_weights=tuple(
            (str(code), float(weight)) for code, weight in raw_weights.items()
        ),
    )
    config.validate()
    return config


def _active_end_exclusive(
    episode_end_date: object,
    observation_end_date: date,
) -> date:
    observation_end_exclusive = observation_end_date + timedelta(days=1)
    if pd.isna(episode_end_date):
        return observation_end_exclusive
    episode_end_exclusive = pd.Timestamp(episode_end_date).date() + timedelta(
        days=1
    )
    return min(episode_end_exclusive, observation_end_exclusive)


def _scheduled_dates(
    rng: np.random.Generator,
    interval_start: date,
    interval_end_exclusive: date,
    labor_type: str,
    config: AttendanceGeneratorConfig,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    if interval_start >= interval_end_exclusive:
        return pd.DatetimeIndex([], dtype="datetime64[ns]"), np.asarray([])

    all_dates = pd.date_range(
        interval_start,
        interval_end_exclusive - timedelta(days=1),
        freq="D",
    )
    weekday_mask = all_dates.dayofweek < 5
    saturday_mask = all_dates.dayofweek == 5

    selected_mask = np.asarray(weekday_mask, dtype=bool)
    scheduled_hours = np.full(len(all_dates), config.weekday_scheduled_hours)

    if labor_type == LaborType.DIRECT.value and saturday_mask.any():
        saturday_selected = (
            rng.random(int(saturday_mask.sum()))
            < config.direct_saturday_probability
        )
        saturday_positions = np.flatnonzero(np.asarray(saturday_mask, dtype=bool))
        selected_mask[saturday_positions] = saturday_selected
        scheduled_hours[saturday_positions] = config.direct_saturday_hours

    return all_dates[selected_mask], scheduled_hours[selected_mask]


def _scaled_probability(base: float, propensity: float) -> float:
    return float(np.clip(base * propensity, 0.0, 0.95))


def _sample_positive_minutes(
    rng: np.random.Generator,
    count: int,
    mean_minutes: float,
    maximum_minutes: int,
) -> np.ndarray:
    if count == 0:
        return np.zeros(0, dtype=int)
    sampled = rng.exponential(mean_minutes, size=count)
    return np.clip(np.rint(sampled).astype(int) + 1, 1, maximum_minutes)


def _sample_overtime_hours(
    rng: np.random.Generator,
    count: int,
    maximum_hours: float,
) -> np.ndarray:
    if count == 0:
        return np.zeros(0, dtype=float)
    sampled = rng.gamma(shape=2.0, scale=0.65, size=count)
    rounded = np.round(sampled * 2) / 2
    return np.clip(rounded, 0.5, maximum_hours)


def _recorded_timestamps(
    rng: np.random.Generator,
    work_dates: pd.DatetimeIndex,
    config: AttendanceGeneratorConfig,
) -> pd.DatetimeIndex:
    base = work_dates.tz_localize("UTC") + pd.Timedelta(hours=23)
    delays = np.zeros(len(work_dates), dtype=int)
    delayed = rng.random(len(work_dates)) < config.late_recording_probability
    if delayed.any():
        delays[delayed] = rng.integers(
            config.late_recording_min_days,
            config.late_recording_max_days + 1,
            size=int(delayed.sum()),
        )
    return base + pd.to_timedelta(delays, unit="D")


def _generate_interval_rows(
    rng: np.random.Generator,
    *,
    employment_episode_id: str,
    labor_type: str,
    shift_code: str,
    interval_start: date,
    interval_end_exclusive: date,
    behavior_propensity: float,
    config: AttendanceGeneratorConfig,
) -> pd.DataFrame:
    work_dates, scheduled_hours = _scheduled_dates(
        rng,
        interval_start,
        interval_end_exclusive,
        labor_type,
        config,
    )
    row_count = len(work_dates)
    if row_count == 0:
        return pd.DataFrame()

    is_direct = labor_type == LaborType.DIRECT.value
    absence_probability = _scaled_probability(
        config.absence_probability_direct
        if is_direct
        else config.absence_probability_indirect,
        behavior_propensity,
    )
    late_probability = _scaled_probability(
        config.late_probability_direct
        if is_direct
        else config.late_probability_indirect,
        behavior_propensity,
    )
    early_probability = _scaled_probability(
        config.early_leave_probability_direct
        if is_direct
        else config.early_leave_probability_indirect,
        behavior_propensity,
    )
    overtime_probability = _scaled_probability(
        config.overtime_probability_direct
        if is_direct
        else config.overtime_probability_indirect,
        1 / behavior_propensity,
    )

    absent = rng.random(row_count) < absence_probability
    present = ~absent

    absence_codes = np.full(row_count, None, dtype=object)
    if absent.any():
        code_weights = dict(config.absence_code_weights)
        codes = np.asarray(tuple(code_weights), dtype=object)
        probabilities = np.asarray(tuple(code_weights.values()), dtype=float)
        probabilities = probabilities / probabilities.sum()
        absence_codes[absent] = rng.choice(
            codes,
            size=int(absent.sum()),
            p=probabilities,
        )

    late_flags = present & (rng.random(row_count) < late_probability)
    late_minutes = np.zeros(row_count, dtype=int)
    late_minutes[late_flags] = _sample_positive_minutes(
        rng,
        int(late_flags.sum()),
        config.mean_late_minutes,
        config.maximum_late_minutes,
    )

    early_flags = present & (rng.random(row_count) < early_probability)
    early_leave_minutes = np.zeros(row_count, dtype=int)
    early_leave_minutes[early_flags] = _sample_positive_minutes(
        rng,
        int(early_flags.sum()),
        config.mean_early_leave_minutes,
        config.maximum_early_leave_minutes,
    )

    month_multiplier = np.where(
        np.isin(work_dates.month, config.high_demand_months),
        config.high_demand_overtime_multiplier,
        1.0,
    )
    daily_overtime_probability = np.clip(
        overtime_probability * month_multiplier,
        0.0,
        0.95,
    )
    overtime_flags = present & (
        rng.random(row_count) < daily_overtime_probability
    )
    overtime_hours = np.zeros(row_count, dtype=float)
    overtime_hours[overtime_flags] = _sample_overtime_hours(
        rng,
        int(overtime_flags.sum()),
        config.maximum_overtime_hours,
    )

    actual_hours = (
        scheduled_hours
        - late_minutes / 60
        - early_leave_minutes / 60
        + overtime_hours
    )
    actual_hours[absent] = 0.0
    actual_hours = np.clip(actual_hours, 0.0, 24.0)

    return pd.DataFrame(
        {
            "employment_episode_id": employment_episode_id,
            "work_date": work_dates.date,
            "recorded_at": _recorded_timestamps(rng, work_dates, config),
            "scheduled_hours": np.round(scheduled_hours, 2),
            "actual_hours": np.round(actual_hours, 2),
            "overtime_hours": np.round(overtime_hours, 2),
            "late_minutes": late_minutes,
            "early_leave_minutes": early_leave_minutes,
            "absence_code": absence_codes,
            "shift_code": shift_code,
        }
    )


def generate_attendance(
    employment_episode: pd.DataFrame,
    organization_history: pd.DataFrame,
    config: AttendanceGeneratorConfig,
) -> AttendanceTables:
    config.validate()
    required_episode_columns = {
        "employment_episode_id",
        "episode_start_date",
        "episode_end_date",
        "labor_type",
    }
    missing_episode_columns = sorted(
        required_episode_columns - set(employment_episode.columns)
    )
    if missing_episode_columns:
        raise ValueError(
            "Employment episodes are missing columns: "
            f"{missing_episode_columns}"
        )

    required_history_columns = {
        "employment_episode_id",
        "effective_start",
        "effective_end",
        "shift_code",
    }
    missing_history_columns = sorted(
        required_history_columns - set(organization_history.columns)
    )
    if missing_history_columns:
        raise ValueError(
            "Organization history is missing columns: "
            f"{missing_history_columns}"
        )

    rng = np.random.default_rng(config.seed)
    episode_lookup = employment_episode.set_index(
        "employment_episode_id",
        drop=False,
    )
    frames: list[pd.DataFrame] = []

    ordered_history = organization_history.sort_values(
        ["employment_episode_id", "effective_start"],
        ignore_index=True,
    )
    for episode_id, history_rows in ordered_history.groupby(
        "employment_episode_id",
        sort=True,
    ):
        if episode_id not in episode_lookup.index:
            raise ValueError(f"Unknown employment episode: {episode_id}")
        episode = episode_lookup.loc[episode_id]
        labor_type = str(episode["labor_type"])
        episode_start = pd.Timestamp(episode["episode_start_date"]).date()
        episode_end_exclusive = _active_end_exclusive(
            episode["episode_end_date"],
            config.observation_end_date,
        )
        behavior_propensity = float(
            rng.lognormal(mean=0.0, sigma=config.behavior_propensity_sigma)
        )

        for row in history_rows.itertuples(index=False):
            interval_start = max(
                pd.Timestamp(row.effective_start).date(),
                episode_start,
            )
            history_end_exclusive = (
                episode_end_exclusive
                if pd.isna(row.effective_end)
                else pd.Timestamp(row.effective_end).date()
            )
            interval_end_exclusive = min(
                history_end_exclusive,
                episode_end_exclusive,
            )
            frame = _generate_interval_rows(
                rng,
                employment_episode_id=str(episode_id),
                labor_type=labor_type,
                shift_code=str(row.shift_code),
                interval_start=interval_start,
                interval_end_exclusive=interval_end_exclusive,
                behavior_propensity=behavior_propensity,
                config=config,
            )
            if not frame.empty:
                frames.append(frame)

    if frames:
        attendance_daily = pd.concat(frames, ignore_index=True).sort_values(
            ["employment_episode_id", "work_date"],
            ignore_index=True,
        )
    else:
        attendance_daily = pd.DataFrame(
            columns=[
                "employment_episode_id",
                "work_date",
                "recorded_at",
                "scheduled_hours",
                "actual_hours",
                "overtime_hours",
                "late_minutes",
                "early_leave_minutes",
                "absence_code",
                "shift_code",
            ]
        )

    validate_attendance(
        attendance_daily,
        employment_episode,
        organization_history,
        config,
    )
    return AttendanceTables(attendance_daily=attendance_daily)


def _datetime_values_ns(values: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Return UTC timestamps as nanosecond integers with a stable unit.

    Parquet round trips may preserve different datetime resolutions (for
    example, microseconds for date-derived values and nanoseconds for
    timestamp-derived values). Comparing raw ``astype("int64")`` results
    across mixed resolutions can therefore produce invalid as-of positions.
    """
    converted = pd.to_datetime(values, utc=True)
    return converted.to_numpy(dtype="datetime64[ns]").astype("int64")


def validate_attendance(
    attendance_daily: pd.DataFrame,
    employment_episode: pd.DataFrame,
    organization_history: pd.DataFrame,
    config: AttendanceGeneratorConfig,
) -> None:
    required_columns = {
        "employment_episode_id",
        "work_date",
        "recorded_at",
        "scheduled_hours",
        "actual_hours",
        "overtime_hours",
        "late_minutes",
        "early_leave_minutes",
        "absence_code",
        "shift_code",
    }
    missing = sorted(required_columns - set(attendance_daily.columns))
    if missing:
        raise ValueError(f"Attendance is missing columns: {missing}")

    if attendance_daily.duplicated(
        ["employment_episode_id", "work_date"]
    ).any():
        raise ValueError("Attendance episode-day keys must be unique.")

    known_episodes = set(employment_episode["employment_episode_id"])
    unknown = set(attendance_daily["employment_episode_id"]) - known_episodes
    if unknown:
        raise ValueError(f"Unknown employment episodes in attendance: {unknown}")

    if (attendance_daily["scheduled_hours"] < 0).any() or (
        attendance_daily["scheduled_hours"] > 24
    ).any():
        raise ValueError("scheduled_hours must be between 0 and 24.")
    if (attendance_daily["actual_hours"] < 0).any() or (
        attendance_daily["actual_hours"] > 24
    ).any():
        raise ValueError("actual_hours must be between 0 and 24.")
    if (attendance_daily["overtime_hours"] < 0).any() or (
        attendance_daily["overtime_hours"] > 16
    ).any():
        raise ValueError("overtime_hours must be between 0 and 16.")
    if (attendance_daily["late_minutes"] < 0).any():
        raise ValueError("late_minutes must be non-negative.")
    if (attendance_daily["early_leave_minutes"] < 0).any():
        raise ValueError("early_leave_minutes must be non-negative.")

    absent = attendance_daily["absence_code"].notna()
    if not set(attendance_daily.loc[absent, "absence_code"]).issubset(
        _ALLOWED_ABSENCE_CODES
    ):
        raise ValueError("Attendance contains an invalid absence code.")
    absent_numeric = attendance_daily.loc[
        absent,
        [
            "actual_hours",
            "overtime_hours",
            "late_minutes",
            "early_leave_minutes",
        ],
    ]
    if (absent_numeric != 0).any().any():
        raise ValueError("Absent rows must have zero work-behavior values.")

    work_timestamp = pd.to_datetime(
        attendance_daily["work_date"],
        utc=True,
    )
    if (attendance_daily["recorded_at"] < work_timestamp).any():
        raise ValueError("recorded_at must not precede work_date.")
    if (work_timestamp.dt.date > config.observation_end_date).any():
        raise ValueError("Attendance exceeds the observation end date.")

    episode_lookup = employment_episode.set_index("employment_episode_id")
    history_by_episode = {
        str(episode_id): rows.sort_values("effective_start")
        for episode_id, rows in organization_history.groupby(
            "employment_episode_id"
        )
    }

    for episode_id, rows in attendance_daily.groupby("employment_episode_id"):
        episode = episode_lookup.loc[episode_id]
        work_dates = pd.to_datetime(rows["work_date"], utc=True)
        episode_start = pd.Timestamp(
            episode["episode_start_date"],
            tz="UTC",
        )
        if (work_dates < episode_start).any():
            raise ValueError(f"Attendance precedes episode start: {episode_id}")
        if not pd.isna(episode["episode_end_date"]):
            episode_end = pd.Timestamp(
                episode["episode_end_date"],
                tz="UTC",
            )
            if (work_dates > episode_end).any():
                raise ValueError(f"Attendance exceeds episode end: {episode_id}")

        history_rows = history_by_episode.get(str(episode_id))
        if history_rows is None:
            raise ValueError(
                f"Attendance episode has no organization history: {episode_id}"
            )
        starts = _datetime_values_ns(history_rows["effective_start"])
        ends = _datetime_values_ns(history_rows["effective_end"])
        work_values = _datetime_values_ns(rows["work_date"])
        positions = np.searchsorted(starts, work_values, side="right") - 1
        if (positions < 0).any():
            raise ValueError(f"Attendance has no effective state: {episode_id}")

        expected_shifts = history_rows.iloc[positions]["shift_code"].to_numpy()
        actual_shifts = rows["shift_code"].to_numpy()
        if not np.array_equal(expected_shifts, actual_shifts):
            raise ValueError(f"Attendance shift mismatch: {episode_id}")

        selected_ends = ends[positions]
        open_end = np.iinfo(np.int64).min
        invalid_end = (selected_ends != open_end) & (work_values >= selected_ends)
        if invalid_end.any():
            raise ValueError(f"Attendance falls outside effective state: {episode_id}")


def write_attendance(
    tables: AttendanceTables,
    output_dir: str | Path,
    config: AttendanceGeneratorConfig,
) -> dict[str, str]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    attendance_path = destination / "attendance_daily.parquet"
    summary_path = destination / "attendance_generation_summary.json"
    tables.attendance_daily.to_parquet(attendance_path, index=False)

    attendance = tables.attendance_daily
    total_scheduled_hours = float(attendance["scheduled_hours"].sum())
    summary = {
        "config": {
            **asdict(config),
            "observation_end_date": config.observation_end_date.isoformat(),
            "high_demand_months": list(config.high_demand_months),
            "absence_code_weights": dict(config.absence_code_weights),
        },
        "row_counts": {
            "attendance_daily": len(attendance),
            "employment_episodes": int(
                attendance["employment_episode_id"].nunique()
            ),
        },
        "absence_rows": int(attendance["absence_code"].notna().sum()),
        "late_rows": int((attendance["late_minutes"] > 0).sum()),
        "early_leave_rows": int(
            (attendance["early_leave_minutes"] > 0).sum()
        ),
        "overtime_rows": int((attendance["overtime_hours"] > 0).sum()),
        "late_recorded_rows": int(
            (
                attendance["recorded_at"]
                > pd.to_datetime(attendance["work_date"], utc=True)
                + pd.Timedelta(hours=23)
            ).sum()
        ),
        "absence_rate": (
            float(attendance["absence_code"].notna().mean())
            if len(attendance)
            else 0.0
        ),
        "overtime_hours_total": float(attendance["overtime_hours"].sum()),
        "scheduled_hours_total": total_scheduled_hours,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    return {
        "attendance_daily": str(attendance_path),
        "summary": str(summary_path),
    }
