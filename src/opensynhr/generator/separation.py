from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from opensynhr.contracts import (
    COMPETING_SEPARATION_TYPES,
    ContractType,
    SeparationType,
    TARGET_SEPARATION_TYPE,
)

_NON_CONTRACT_TYPES = tuple(
    separation_type
    for separation_type in SeparationType
    if separation_type is not SeparationType.CONTRACT_END
)


@dataclass(frozen=True)
class SeparationGeneratorConfig:
    seed: int
    observation_end_date: date
    attendance_lookback_days: int = 90
    late_recording_probability: float = 0.08
    late_recording_min_days: int = 1
    late_recording_max_days: int = 5
    non_contract_type_weights: tuple[tuple[str, float], ...] = (
        (SeparationType.VOLUNTARY_RESIGNATION.value, 0.56),
        (SeparationType.TERMINATION_EMPLOYER.value, 0.15),
        (SeparationType.RETIREMENT.value, 0.04),
        (SeparationType.INTERNAL_TRANSFER.value, 0.08),
        (SeparationType.DEATH.value, 0.01),
        (SeparationType.MUTUAL_SEPARATION.value, 0.06),
        (SeparationType.ABANDONMENT.value, 0.06),
        (SeparationType.OTHER_NON_TARGET.value, 0.04),
    )
    voluntary_notice_days: tuple[tuple[int, float], ...] = (
        (7, 0.10),
        (14, 0.30),
        (30, 0.42),
        (45, 0.10),
        (60, 0.08),
    )
    other_notice_probabilities: tuple[tuple[str, float], ...] = (
        (SeparationType.TERMINATION_EMPLOYER.value, 0.20),
        (SeparationType.RETIREMENT.value, 0.90),
        (SeparationType.INTERNAL_TRANSFER.value, 0.10),
        (SeparationType.DEATH.value, 0.00),
        (SeparationType.MUTUAL_SEPARATION.value, 0.75),
        (SeparationType.ABANDONMENT.value, 0.00),
        (SeparationType.OTHER_NON_TARGET.value, 0.10),
    )
    reason_weights: tuple[
        tuple[str, tuple[tuple[str, float], ...]], ...
    ] = (
        (
            SeparationType.VOLUNTARY_RESIGNATION.value,
            (
                ("VOL_PERSONAL", 0.16),
                ("VOL_NEW_JOB", 0.22),
                ("VOL_RELOCATION", 0.08),
                ("VOL_EDUCATION", 0.06),
                ("VOL_FAMILY", 0.12),
                ("VOL_COMPENSATION", 0.12),
                ("VOL_CAREER_GROWTH", 0.14),
                ("VOL_WORK_SCHEDULE", 0.07),
                ("VOL_OTHER", 0.03),
            ),
        ),
        (
            SeparationType.TERMINATION_EMPLOYER.value,
            (
                ("TERM_PERFORMANCE", 0.35),
                ("TERM_MISCONDUCT", 0.18),
                ("TERM_RESTRUCTURE", 0.20),
                ("TERM_ATTENDANCE", 0.27),
            ),
        ),
        (
            SeparationType.RETIREMENT.value,
            (("RETIREMENT_STANDARD", 0.80), ("RETIREMENT_EARLY", 0.20)),
        ),
        (
            SeparationType.CONTRACT_END.value,
            (("CONTRACT_COMPLETED", 1.00),),
        ),
        (
            SeparationType.INTERNAL_TRANSFER.value,
            (("INTERNAL_BOUNDARY_TRANSFER", 1.00),),
        ),
        (SeparationType.DEATH.value, (("DEATH_REPORTED", 1.00),)),
        (
            SeparationType.MUTUAL_SEPARATION.value,
            (("MUTUAL_AGREEMENT", 1.00),),
        ),
        (
            SeparationType.ABANDONMENT.value,
            (("JOB_ABANDONMENT", 1.00),),
        ),
        (
            SeparationType.OTHER_NON_TARGET.value,
            (("OTHER_DOCUMENTED", 1.00),),
        ),
    )
    attendance_effects: tuple[tuple[str, float], ...] = (
        ("voluntary_absence", 1.20),
        ("voluntary_late", 0.80),
        ("voluntary_overtime", 0.65),
        ("termination_absence", 2.60),
        ("termination_late", 1.40),
        ("abandonment_absence", 3.20),
        ("abandonment_late", 1.10),
    )

    def validate(self) -> None:
        if self.attendance_lookback_days < 1:
            raise ValueError("attendance_lookback_days must be positive.")
        if not 0 <= self.late_recording_probability <= 1:
            raise ValueError(
                "late_recording_probability must be between 0 and 1."
            )
        if self.late_recording_min_days < 1:
            raise ValueError("late_recording_min_days must be positive.")
        if self.late_recording_max_days < self.late_recording_min_days:
            raise ValueError(
                "late_recording_max_days must be at least the minimum."
            )

        type_weights = dict(self.non_contract_type_weights)
        expected_types = {item.value for item in _NON_CONTRACT_TYPES}
        if set(type_weights) != expected_types:
            raise ValueError(
                "non_contract_type_weights must contain every non-contract "
                "separation type exactly once."
            )
        _validate_weights(type_weights, "non_contract_type_weights")

        notice_days = dict(self.voluntary_notice_days)
        if not notice_days or any(days < 0 for days in notice_days):
            raise ValueError(
                "voluntary_notice_days must contain non-negative day values."
            )
        _validate_weights(notice_days, "voluntary_notice_days")

        notice_probabilities = dict(self.other_notice_probabilities)
        expected_notice_types = expected_types - {
            SeparationType.VOLUNTARY_RESIGNATION.value
        }
        if set(notice_probabilities) != expected_notice_types:
            raise ValueError(
                "other_notice_probabilities must contain every non-voluntary, "
                "non-contract type."
            )
        if any(
            probability < 0 or probability > 1
            for probability in notice_probabilities.values()
        ):
            raise ValueError(
                "other_notice_probabilities must be between 0 and 1."
            )

        reason_map = dict(self.reason_weights)
        expected_reason_types = {item.value for item in SeparationType}
        if set(reason_map) != expected_reason_types:
            raise ValueError(
                "reason_weights must contain every canonical separation type."
            )
        for separation_type, weights in reason_map.items():
            _validate_weights(dict(weights), f"reason_weights[{separation_type}]")

        expected_effects = {
            "voluntary_absence",
            "voluntary_late",
            "voluntary_overtime",
            "termination_absence",
            "termination_late",
            "abandonment_absence",
            "abandonment_late",
        }
        effects = dict(self.attendance_effects)
        if set(effects) != expected_effects:
            raise ValueError(
                "attendance_effects must contain every supported coefficient."
            )
        if any(not np.isfinite(value) for value in effects.values()):
            raise ValueError("attendance_effects must be finite.")


@dataclass(frozen=True)
class SeparationTables:
    separation_events: pd.DataFrame


def _validate_weights(weights: dict[Any, float], field_name: str) -> None:
    if not weights:
        raise ValueError(f"{field_name} must not be empty.")
    if any(weight < 0 for weight in weights.values()):
        raise ValueError(f"{field_name} must be non-negative.")
    if sum(weights.values()) <= 0:
        raise ValueError(f"{field_name} must contain a positive weight.")


def _parse_date(value: Any, *, field_name: str) -> date:
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be an ISO date string.")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} must use YYYY-MM-DD format.") from exc


def _parse_weight_mapping(
    loaded: dict[str, Any],
    field_name: str,
    default: tuple[tuple[str, float], ...],
) -> tuple[tuple[str, float], ...]:
    raw = loaded.get(field_name, dict(default))
    if not isinstance(raw, dict):
        raise TypeError(f"{field_name} must be a YAML mapping.")
    return tuple((str(key), float(value)) for key, value in raw.items())


def _parse_integer_weight_mapping(
    loaded: dict[str, Any],
    field_name: str,
    default: tuple[tuple[int, float], ...],
) -> tuple[tuple[int, float], ...]:
    raw = loaded.get(field_name, dict(default))
    if not isinstance(raw, dict):
        raise TypeError(f"{field_name} must be a YAML mapping.")
    return tuple((int(key), float(value)) for key, value in raw.items())


def _parse_reason_weights(
    loaded: dict[str, Any],
    default: tuple[tuple[str, tuple[tuple[str, float], ...]], ...],
) -> tuple[tuple[str, tuple[tuple[str, float], ...]], ...]:
    default_map = {
        separation_type: dict(weights)
        for separation_type, weights in default
    }
    raw = loaded.get("reason_weights", default_map)
    if not isinstance(raw, dict):
        raise TypeError("reason_weights must be a YAML mapping.")

    parsed: list[tuple[str, tuple[tuple[str, float], ...]]] = []
    for separation_type, weights in raw.items():
        if not isinstance(weights, dict):
            raise TypeError(
                f"reason_weights[{separation_type}] must be a YAML mapping."
            )
        parsed.append(
            (
                str(separation_type),
                tuple(
                    (str(reason_code), float(weight))
                    for reason_code, weight in weights.items()
                ),
            )
        )
    return tuple(parsed)


def load_separation_config(path: str | Path) -> SeparationGeneratorConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Separation config not found: {config_path}")

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("Separation config must contain a YAML mapping.")

    required = {"seed", "observation_end_date"}
    missing = sorted(required - loaded.keys())
    if missing:
        raise ValueError(f"Missing required separation fields: {missing}")

    defaults = SeparationGeneratorConfig(
        seed=int(loaded["seed"]),
        observation_end_date=_parse_date(
            loaded["observation_end_date"],
            field_name="observation_end_date",
        ),
    )
    config = SeparationGeneratorConfig(
        seed=int(loaded["seed"]),
        observation_end_date=_parse_date(
            loaded["observation_end_date"],
            field_name="observation_end_date",
        ),
        attendance_lookback_days=int(
            loaded.get(
                "attendance_lookback_days",
                defaults.attendance_lookback_days,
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
        non_contract_type_weights=_parse_weight_mapping(
            loaded,
            "non_contract_type_weights",
            defaults.non_contract_type_weights,
        ),
        voluntary_notice_days=_parse_integer_weight_mapping(
            loaded,
            "voluntary_notice_days",
            defaults.voluntary_notice_days,
        ),
        other_notice_probabilities=_parse_weight_mapping(
            loaded,
            "other_notice_probabilities",
            defaults.other_notice_probabilities,
        ),
        reason_weights=_parse_reason_weights(
            loaded,
            defaults.reason_weights,
        ),
        attendance_effects=_parse_weight_mapping(
            loaded,
            "attendance_effects",
            defaults.attendance_effects,
        ),
    )
    config.validate()
    return config


def _to_date(value: Any) -> date | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).date()


def _weighted_choice(
    rng: np.random.Generator,
    weights: dict[Any, float],
) -> Any:
    names = np.asarray(tuple(weights), dtype=object)
    probabilities = np.asarray(tuple(weights.values()), dtype=float)
    probabilities = probabilities / probabilities.sum()
    selected = rng.choice(names, p=probabilities)
    return selected.item() if isinstance(selected, np.generic) else selected


def _attendance_features(
    employment_episode: pd.DataFrame,
    attendance_daily: pd.DataFrame,
    config: SeparationGeneratorConfig,
) -> dict[str, dict[str, float]]:
    required = {
        "employment_episode_id",
        "work_date",
        "absence_code",
        "late_minutes",
        "overtime_hours",
    }
    missing = sorted(required - set(attendance_daily.columns))
    if missing:
        raise ValueError(f"Attendance is missing columns: {missing}")

    closed = employment_episode.loc[
        employment_episode["episode_end_date"].notna(),
        ["employment_episode_id", "episode_start_date", "episode_end_date"],
    ].copy()
    if closed.empty:
        return {}

    closed["episode_end_ts"] = pd.to_datetime(
        closed["episode_end_date"], utc=True
    ).astype("datetime64[ns, UTC]")
    closed["lookback_start_ts"] = closed["episode_end_ts"] - pd.to_timedelta(
        config.attendance_lookback_days - 1,
        unit="D",
    )

    attendance = attendance_daily.copy()
    attendance["work_date_ts"] = pd.to_datetime(
        attendance["work_date"], utc=True
    ).astype("datetime64[ns, UTC]")
    joined = attendance.merge(
        closed[
            [
                "employment_episode_id",
                "episode_end_ts",
                "lookback_start_ts",
            ]
        ],
        on="employment_episode_id",
        how="inner",
        validate="many_to_one",
    )
    joined = joined.loc[
        (joined["work_date_ts"] >= joined["lookback_start_ts"])
        & (joined["work_date_ts"] <= joined["episode_end_ts"])
    ].copy()
    if joined.empty:
        return {}

    joined["is_absent"] = joined["absence_code"].notna().astype(float)
    joined["is_late"] = (joined["late_minutes"] > 0).astype(float)
    joined["has_overtime"] = (joined["overtime_hours"] > 0).astype(float)

    grouped = joined.groupby("employment_episode_id", sort=False).agg(
        attendance_rows=("work_date_ts", "size"),
        absence_rate=("is_absent", "mean"),
        late_rate=("is_late", "mean"),
        overtime_rate=("has_overtime", "mean"),
    )
    return {
        str(episode_id): {
            "attendance_rows": float(row.attendance_rows),
            "absence_rate": float(row.absence_rate),
            "late_rate": float(row.late_rate),
            "overtime_rate": float(row.overtime_rate),
        }
        for episode_id, row in grouped.iterrows()
    }


def _is_planned_contract_end(row: Any) -> bool:
    planned_end = _to_date(row.planned_contract_end_date)
    episode_end = _to_date(row.episode_end_date)
    return (
        str(row.contract_type) == ContractType.FIXED_TERM.value
        and planned_end is not None
        and episode_end == planned_end
    )


def _select_separation_type(
    rng: np.random.Generator,
    row: Any,
    attendance_features: dict[str, float],
    config: SeparationGeneratorConfig,
) -> str:
    if _is_planned_contract_end(row):
        return SeparationType.CONTRACT_END.value

    weights = dict(config.non_contract_type_weights)
    effects = dict(config.attendance_effects)
    absence_rate = attendance_features.get("absence_rate", 0.0)
    late_rate = attendance_features.get("late_rate", 0.0)
    overtime_rate = attendance_features.get("overtime_rate", 0.0)

    voluntary_log_multiplier = (
        effects["voluntary_absence"] * absence_rate
        + effects["voluntary_late"] * late_rate
        + effects["voluntary_overtime"] * overtime_rate
    )
    termination_log_multiplier = (
        effects["termination_absence"] * absence_rate
        + effects["termination_late"] * late_rate
    )
    abandonment_log_multiplier = (
        effects["abandonment_absence"] * absence_rate
        + effects["abandonment_late"] * late_rate
    )

    weights[SeparationType.VOLUNTARY_RESIGNATION.value] *= float(
        np.exp(np.clip(voluntary_log_multiplier, -10.0, 10.0))
    )
    weights[SeparationType.TERMINATION_EMPLOYER.value] *= float(
        np.exp(np.clip(termination_log_multiplier, -10.0, 10.0))
    )
    weights[SeparationType.ABANDONMENT.value] *= float(
        np.exp(np.clip(abandonment_log_multiplier, -10.0, 10.0))
    )
    return str(_weighted_choice(rng, weights))


def _notice_date(
    rng: np.random.Generator,
    separation_type: str,
    episode_start: date,
    last_working_date: date,
    config: SeparationGeneratorConfig,
) -> date | None:
    if separation_type == SeparationType.CONTRACT_END.value:
        return None

    if separation_type == SeparationType.VOLUNTARY_RESIGNATION.value:
        notice_days = int(
            _weighted_choice(rng, dict(config.voluntary_notice_days))
        )
    else:
        probability = dict(config.other_notice_probabilities)[separation_type]
        if rng.random() >= probability:
            return None
        if separation_type == SeparationType.RETIREMENT.value:
            notice_days = int(rng.choice(np.asarray([30, 60, 90])))
        elif separation_type == SeparationType.MUTUAL_SEPARATION.value:
            notice_days = int(rng.choice(np.asarray([7, 14, 30])))
        else:
            notice_days = int(rng.choice(np.asarray([0, 7, 14, 30])))

    candidate = last_working_date - timedelta(days=notice_days)
    return max(candidate, episode_start)


def _reason_code(
    rng: np.random.Generator,
    separation_type: str,
    config: SeparationGeneratorConfig,
) -> str:
    reason_map = {
        event_type: dict(weights)
        for event_type, weights in config.reason_weights
    }
    return str(_weighted_choice(rng, reason_map[separation_type]))


def _recorded_at(
    rng: np.random.Generator,
    notice_date: date | None,
    last_working_date: date,
    config: SeparationGeneratorConfig,
) -> pd.Timestamp:
    availability_date = notice_date or last_working_date
    delay_days = 0
    if rng.random() < config.late_recording_probability:
        delay_days = int(
            rng.integers(
                config.late_recording_min_days,
                config.late_recording_max_days + 1,
            )
        )
    return pd.Timestamp(
        availability_date + timedelta(days=delay_days),
        tz="UTC",
    ) + pd.Timedelta(hours=12)


def generate_separation_events(
    employment_episode: pd.DataFrame,
    attendance_daily: pd.DataFrame,
    config: SeparationGeneratorConfig,
) -> SeparationTables:
    config.validate()
    required_episode_columns = {
        "employment_episode_id",
        "episode_start_date",
        "episode_end_date",
        "contract_type",
        "planned_contract_end_date",
    }
    missing = sorted(required_episode_columns - set(employment_episode.columns))
    if missing:
        raise ValueError(f"Employment episodes are missing columns: {missing}")

    rng = np.random.default_rng(config.seed)
    features_by_episode = _attendance_features(
        employment_episode,
        attendance_daily,
        config,
    )
    rows: list[dict[str, Any]] = []
    closed = employment_episode.loc[
        employment_episode["episode_end_date"].notna()
    ].sort_values("employment_episode_id", ignore_index=True)

    for event_index, episode in enumerate(closed.itertuples(index=False), start=1):
        episode_start = _to_date(episode.episode_start_date)
        last_working_date = _to_date(episode.episode_end_date)
        if episode_start is None or last_working_date is None:
            raise ValueError("Closed episodes require valid start and end dates.")
        if last_working_date > config.observation_end_date:
            raise ValueError(
                "Closed episode extends beyond the configured observation end."
            )

        episode_id = str(episode.employment_episode_id)
        separation_type = _select_separation_type(
            rng,
            episode,
            features_by_episode.get(episode_id, {}),
            config,
        )
        notice_date = _notice_date(
            rng,
            separation_type,
            episode_start,
            last_working_date,
            config,
        )
        rows.append(
            {
                "separation_event_id": f"S{event_index:09d}",
                "employment_episode_id": episode_id,
                "notice_date": notice_date,
                "last_working_date": last_working_date,
                "separation_type": separation_type,
                "reason_code": _reason_code(
                    rng,
                    separation_type,
                    config,
                ),
                "recorded_at": _recorded_at(
                    rng,
                    notice_date,
                    last_working_date,
                    config,
                ),
            }
        )

    separation_events = pd.DataFrame(
        rows,
        columns=[
            "separation_event_id",
            "employment_episode_id",
            "notice_date",
            "last_working_date",
            "separation_type",
            "reason_code",
            "recorded_at",
        ],
    )
    validate_separation_events(
        separation_events,
        employment_episode,
        config,
    )
    return SeparationTables(separation_events=separation_events)


def validate_separation_events(
    separation_events: pd.DataFrame,
    employment_episode: pd.DataFrame,
    config: SeparationGeneratorConfig,
) -> None:
    required_columns = {
        "separation_event_id",
        "employment_episode_id",
        "notice_date",
        "last_working_date",
        "separation_type",
        "reason_code",
        "recorded_at",
    }
    missing = sorted(required_columns - set(separation_events.columns))
    if missing:
        raise ValueError(f"Separation events are missing columns: {missing}")

    if separation_events["separation_event_id"].duplicated().any():
        raise ValueError("separation_event_id values must be unique.")
    if separation_events["employment_episode_id"].duplicated().any():
        raise ValueError("Each closed episode must have one separation event.")

    episode_lookup = employment_episode.set_index(
        "employment_episode_id",
        drop=False,
    )
    known_episodes = set(episode_lookup.index.astype(str))
    event_episodes = set(
        separation_events["employment_episode_id"].astype(str)
    )
    unknown = event_episodes - known_episodes
    if unknown:
        raise ValueError(f"Unknown employment episodes: {unknown}")

    closed_episode_ids = set(
        employment_episode.loc[
            employment_episode["episode_end_date"].notna(),
            "employment_episode_id",
        ].astype(str)
    )
    if event_episodes != closed_episode_ids:
        raise ValueError(
            "Separation events must cover every closed episode and no open episode."
        )

    allowed_types = {item.value for item in SeparationType}
    if not set(separation_events["separation_type"]).issubset(allowed_types):
        raise ValueError("Unknown separation_type value.")

    reason_map = {
        separation_type: {reason for reason, _ in weights}
        for separation_type, weights in config.reason_weights
    }

    for event in separation_events.itertuples(index=False):
        episode = episode_lookup.loc[event.employment_episode_id]
        episode_start = _to_date(episode["episode_start_date"])
        episode_end = _to_date(episode["episode_end_date"])
        last_working_date = _to_date(event.last_working_date)
        notice_date = _to_date(event.notice_date)
        if episode_start is None or episode_end is None:
            raise ValueError("Separation event references an open episode.")
        if last_working_date != episode_end:
            raise ValueError(
                "last_working_date must equal the episode_end_date."
            )
        if last_working_date > config.observation_end_date:
            raise ValueError(
                "last_working_date exceeds the observation_end_date."
            )
        if notice_date is not None:
            if notice_date < episode_start or notice_date > last_working_date:
                raise ValueError(
                    "notice_date must fall within the employment episode."
                )
        if (
            event.separation_type
            == SeparationType.VOLUNTARY_RESIGNATION.value
            and notice_date is None
        ):
            raise ValueError("Voluntary resignation requires notice_date.")
        if event.separation_type == SeparationType.CONTRACT_END.value:
            planned_end = _to_date(episode["planned_contract_end_date"])
            if (
                str(episode["contract_type"])
                != ContractType.FIXED_TERM.value
                or planned_end != last_working_date
            ):
                raise ValueError(
                    "CONTRACT_END requires a fixed-term episode ending as planned."
                )
            if notice_date is not None:
                raise ValueError("CONTRACT_END must not have notice_date.")
        elif _is_planned_contract_end(episode):
            raise ValueError(
                "A fixed-term episode ending as planned must use CONTRACT_END."
            )

        allowed_reasons = reason_map[str(event.separation_type)]
        if str(event.reason_code) not in allowed_reasons:
            raise ValueError(
                f"Invalid reason_code for {event.separation_type}."
            )

        availability_date = notice_date or last_working_date
        recorded_at = pd.Timestamp(event.recorded_at)
        if recorded_at.tzinfo is None:
            recorded_at = recorded_at.tz_localize("UTC")
        else:
            recorded_at = recorded_at.tz_convert("UTC")
        availability_timestamp = pd.Timestamp(
            availability_date,
            tz="UTC",
        )
        if recorded_at < availability_timestamp:
            raise ValueError(
                "recorded_at precedes the event availability date."
            )

    voluntary = set(
        separation_events.loc[
            separation_events["separation_type"]
            == TARGET_SEPARATION_TYPE.value,
            "separation_type",
        ]
    )
    if voluntary and voluntary != {TARGET_SEPARATION_TYPE.value}:
        raise ValueError("Only voluntary resignation may be the target event.")

    non_target_types = {
        SeparationType(value)
        for value in separation_events.loc[
            separation_events["separation_type"]
            != TARGET_SEPARATION_TYPE.value,
            "separation_type",
        ]
    }
    if not non_target_types.issubset(COMPETING_SEPARATION_TYPES):
        raise ValueError("Non-target separations must be competing events.")


def _config_as_json(config: SeparationGeneratorConfig) -> dict[str, Any]:
    return {
        "seed": config.seed,
        "observation_end_date": config.observation_end_date.isoformat(),
        "attendance_lookback_days": config.attendance_lookback_days,
        "late_recording_probability": config.late_recording_probability,
        "late_recording_min_days": config.late_recording_min_days,
        "late_recording_max_days": config.late_recording_max_days,
        "non_contract_type_weights": dict(config.non_contract_type_weights),
        "voluntary_notice_days": {
            str(days): weight for days, weight in config.voluntary_notice_days
        },
        "other_notice_probabilities": dict(
            config.other_notice_probabilities
        ),
        "reason_weights": {
            separation_type: dict(weights)
            for separation_type, weights in config.reason_weights
        },
        "attendance_effects": dict(config.attendance_effects),
    }


def write_separation_events(
    tables: SeparationTables,
    output_dir: str | Path,
    config: SeparationGeneratorConfig,
    *,
    total_episode_count: int | None = None,
) -> dict[str, str]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    events_path = destination / "separation_events.parquet"
    summary_path = destination / "separation_generation_summary.json"
    tables.separation_events.to_parquet(events_path, index=False)

    events = tables.separation_events
    type_counts = {
        str(key): int(value)
        for key, value in events["separation_type"].value_counts().items()
    }
    notice_present = events["notice_date"].notna()
    availability_dates = pd.to_datetime(
        events["notice_date"].where(
            notice_present,
            events["last_working_date"],
        ),
        utc=True,
    )
    late_recorded = events["recorded_at"] > availability_dates + pd.Timedelta(
        hours=23,
        minutes=59,
        seconds=59,
    )
    closed_episode_count = len(events)
    summary = {
        "config": _config_as_json(config),
        "row_counts": {
            "separation_events": closed_episode_count,
            "closed_episodes": closed_episode_count,
            "censored_open_episodes": (
                None
                if total_episode_count is None
                else int(total_episode_count - closed_episode_count)
            ),
        },
        "target_events": int(
            (
                events["separation_type"]
                == TARGET_SEPARATION_TYPE.value
            ).sum()
        ),
        "competing_events": int(
            events["separation_type"].isin(
                {item.value for item in COMPETING_SEPARATION_TYPES}
            ).sum()
        ),
        "events_with_notice": int(notice_present.sum()),
        "late_recorded_events": int(late_recorded.sum()),
        "separation_type_counts": type_counts,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return {
        "separation_events": str(events_path),
        "summary": str(summary_path),
    }
