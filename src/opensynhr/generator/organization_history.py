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

_ALLOWED_CHANGE_TYPES = frozenset(
    {
        'department_transfer',
        'promotion',
        'salary_adjustment',
        'shift_change',
        'supervisor_change',
        'line_transfer',
    }
)


@dataclass(frozen=True)
class OrganizationHistoryGeneratorConfig:
    seed: int
    observation_end_date: date
    annual_change_rate: float = 0.80
    maximum_records_per_episode: int = 5
    minimum_days_between_changes: int = 90
    late_recording_probability: float = 0.12
    late_recording_min_days: int = 1
    late_recording_max_days: int = 21
    supervisors_per_department: int = 12
    direct_departments: tuple[str, ...] = ('MFG', 'QA', 'WHS')
    indirect_departments: tuple[str, ...] = (
        'ENG',
        'SCM',
        'HR',
        'FIN',
        'IT',
        'SALES',
        'ADMIN',
    )
    production_lines: tuple[str, ...] = ('L01', 'L02', 'L03', 'L04', 'L05', 'L06')
    direct_shifts: tuple[str, ...] = ('SHIFT_A', 'SHIFT_B', 'SHIFT_C')
    indirect_shifts: tuple[str, ...] = ('DAY',)
    job_levels: tuple[str, ...] = ('J1', 'J2', 'J3', 'J4', 'J5')
    salary_bands: tuple[str, ...] = ('S1', 'S2', 'S3', 'S4', 'S5', 'S6')
    change_weights: tuple[tuple[str, float], ...] = (
        ('department_transfer', 0.20),
        ('promotion', 0.15),
        ('salary_adjustment', 0.20),
        ('shift_change', 0.15),
        ('supervisor_change', 0.20),
        ('line_transfer', 0.10),
    )

    def validate(self) -> None:
        if self.annual_change_rate < 0:
            raise ValueError('annual_change_rate must be non-negative.')
        if self.maximum_records_per_episode < 1:
            raise ValueError('maximum_records_per_episode must be at least 1.')
        if self.minimum_days_between_changes < 1:
            raise ValueError('minimum_days_between_changes must be positive.')
        if not 0 <= self.late_recording_probability <= 1:
            raise ValueError('late_recording_probability must be between 0 and 1.')
        if self.late_recording_min_days < 1:
            raise ValueError('late_recording_min_days must be positive.')
        if self.late_recording_max_days < self.late_recording_min_days:
            raise ValueError(
                'late_recording_max_days must be at least late_recording_min_days.'
            )
        if self.supervisors_per_department < 1:
            raise ValueError('supervisors_per_department must be positive.')

        required_sequences = {
            'direct_departments': self.direct_departments,
            'indirect_departments': self.indirect_departments,
            'production_lines': self.production_lines,
            'direct_shifts': self.direct_shifts,
            'indirect_shifts': self.indirect_shifts,
            'job_levels': self.job_levels,
            'salary_bands': self.salary_bands,
        }
        for field_name, values in required_sequences.items():
            if not values:
                raise ValueError(f'{field_name} must not be empty.')
            if len(set(values)) != len(values):
                raise ValueError(f'{field_name} must contain unique values.')

        weights = dict(self.change_weights)
        unknown = set(weights) - _ALLOWED_CHANGE_TYPES
        missing = _ALLOWED_CHANGE_TYPES - set(weights)
        if unknown:
            raise ValueError(f'Unknown organization change types: {sorted(unknown)}')
        if missing:
            raise ValueError(f'Missing organization change weights: {sorted(missing)}')
        if any(weight < 0 for weight in weights.values()):
            raise ValueError('Organization change weights must be non-negative.')
        if sum(weights.values()) <= 0:
            raise ValueError('At least one organization change weight must be positive.')


@dataclass(frozen=True)
class OrganizationHistoryTables:
    organization_history: pd.DataFrame


def _parse_date(value: Any, *, field_name: str) -> date:
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(f'{field_name} must be an ISO date string.')
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f'{field_name} must use YYYY-MM-DD format.') from exc


def _as_unique_tuple(
    loaded: dict[str, Any],
    field_name: str,
    default: tuple[str, ...],
) -> tuple[str, ...]:
    values = loaded.get(field_name, default)
    if not isinstance(values, (list, tuple)):
        raise TypeError(f'{field_name} must be a YAML sequence.')
    return tuple(str(value) for value in values)


def load_organization_history_config(
    path: str | Path,
) -> OrganizationHistoryGeneratorConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(
            f'Organization-history config not found: {config_path}'
        )

    loaded = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(loaded, dict):
        raise TypeError('Organization-history config must contain a YAML mapping.')

    required = {'seed', 'observation_end_date'}
    missing = sorted(required - loaded.keys())
    if missing:
        raise ValueError(
            f'Missing required organization-history fields: {missing}'
        )

    defaults = OrganizationHistoryGeneratorConfig(
        seed=int(loaded['seed']),
        observation_end_date=_parse_date(
            loaded['observation_end_date'],
            field_name='observation_end_date',
        ),
    )

    raw_weights = loaded.get(
        'change_weights',
        dict(defaults.change_weights),
    )
    if not isinstance(raw_weights, dict):
        raise TypeError('change_weights must be a YAML mapping.')

    config = OrganizationHistoryGeneratorConfig(
        seed=int(loaded['seed']),
        observation_end_date=_parse_date(
            loaded['observation_end_date'],
            field_name='observation_end_date',
        ),
        annual_change_rate=float(
            loaded.get('annual_change_rate', defaults.annual_change_rate)
        ),
        maximum_records_per_episode=int(
            loaded.get(
                'maximum_records_per_episode',
                defaults.maximum_records_per_episode,
            )
        ),
        minimum_days_between_changes=int(
            loaded.get(
                'minimum_days_between_changes',
                defaults.minimum_days_between_changes,
            )
        ),
        late_recording_probability=float(
            loaded.get(
                'late_recording_probability',
                defaults.late_recording_probability,
            )
        ),
        late_recording_min_days=int(
            loaded.get(
                'late_recording_min_days',
                defaults.late_recording_min_days,
            )
        ),
        late_recording_max_days=int(
            loaded.get(
                'late_recording_max_days',
                defaults.late_recording_max_days,
            )
        ),
        supervisors_per_department=int(
            loaded.get(
                'supervisors_per_department',
                defaults.supervisors_per_department,
            )
        ),
        direct_departments=_as_unique_tuple(
            loaded,
            'direct_departments',
            defaults.direct_departments,
        ),
        indirect_departments=_as_unique_tuple(
            loaded,
            'indirect_departments',
            defaults.indirect_departments,
        ),
        production_lines=_as_unique_tuple(
            loaded,
            'production_lines',
            defaults.production_lines,
        ),
        direct_shifts=_as_unique_tuple(
            loaded,
            'direct_shifts',
            defaults.direct_shifts,
        ),
        indirect_shifts=_as_unique_tuple(
            loaded,
            'indirect_shifts',
            defaults.indirect_shifts,
        ),
        job_levels=_as_unique_tuple(
            loaded,
            'job_levels',
            defaults.job_levels,
        ),
        salary_bands=_as_unique_tuple(
            loaded,
            'salary_bands',
            defaults.salary_bands,
        ),
        change_weights=tuple(
            (str(change_type), float(weight))
            for change_type, weight in raw_weights.items()
        ),
    )
    config.validate()
    return config


def _timestamp_utc(value: date) -> pd.Timestamp:
    return pd.Timestamp(value, tz='UTC')


def _choose_different(
    rng: np.random.Generator,
    values: tuple[str, ...],
    current: str,
) -> str:
    alternatives = tuple(value for value in values if value != current)
    if not alternatives:
        return current
    return str(rng.choice(np.asarray(alternatives, dtype=object)))


def _supervisor_cluster(
    rng: np.random.Generator,
    department_code: str,
    config: OrganizationHistoryGeneratorConfig,
    *,
    current: str | None = None,
) -> str:
    choices = tuple(
        f'SUP-{department_code}-{index:02d}'
        for index in range(1, config.supervisors_per_department + 1)
    )
    if current is None or not current.startswith(f'SUP-{department_code}-'):
        return str(rng.choice(np.asarray(choices, dtype=object)))
    return _choose_different(rng, choices, current)


def _salary_for_job_level(
    rng: np.random.Generator,
    job_level: str,
    config: OrganizationHistoryGeneratorConfig,
) -> str:
    level_index = config.job_levels.index(job_level)
    minimum_band_index = min(level_index, len(config.salary_bands) - 1)
    maximum_band_index = min(minimum_band_index + 1, len(config.salary_bands) - 1)
    selected_index = int(
        rng.integers(minimum_band_index, maximum_band_index + 1)
    )
    return config.salary_bands[selected_index]


def _initial_state(
    rng: np.random.Generator,
    labor_type: str,
    config: OrganizationHistoryGeneratorConfig,
) -> dict[str, str | None]:
    is_direct = labor_type == LaborType.DIRECT.value
    departments = (
        config.direct_departments if is_direct else config.indirect_departments
    )
    department = str(rng.choice(np.asarray(departments, dtype=object)))

    if is_direct:
        level_probabilities = np.asarray([0.58, 0.28, 0.10, 0.03, 0.01])
        level_probabilities = level_probabilities[: len(config.job_levels)]
        level_probabilities = level_probabilities / level_probabilities.sum()
        job_level = str(
            rng.choice(
                np.asarray(config.job_levels, dtype=object),
                p=level_probabilities,
            )
        )
        production_line: str | None = str(
            rng.choice(np.asarray(config.production_lines, dtype=object))
        )
        shift_code = str(
            rng.choice(np.asarray(config.direct_shifts, dtype=object))
        )
    else:
        level_probabilities = np.asarray([0.10, 0.42, 0.31, 0.13, 0.04])
        level_probabilities = level_probabilities[: len(config.job_levels)]
        level_probabilities = level_probabilities / level_probabilities.sum()
        job_level = str(
            rng.choice(
                np.asarray(config.job_levels, dtype=object),
                p=level_probabilities,
            )
        )
        production_line = None
        shift_code = str(
            rng.choice(np.asarray(config.indirect_shifts, dtype=object))
        )

    return {
        'department_code': department,
        'production_line': production_line,
        'job_level': job_level,
        'salary_band': _salary_for_job_level(rng, job_level, config),
        'shift_code': shift_code,
        'supervisor_cluster': _supervisor_cluster(
            rng,
            department,
            config,
        ),
    }


def _sample_change_dates(
    rng: np.random.Generator,
    episode_start: date,
    active_end_date: date,
    requested_changes: int,
    minimum_gap_days: int,
) -> list[date]:
    total_days = (active_end_date - episode_start).days
    if requested_changes < 1 or total_days < minimum_gap_days * 2:
        return []

    earliest_offset = minimum_gap_days
    latest_offset = total_days - minimum_gap_days
    if latest_offset < earliest_offset:
        return []

    selected_offsets: list[int] = []
    maximum_attempts = max(100, requested_changes * 100)
    for _ in range(maximum_attempts):
        if len(selected_offsets) >= requested_changes:
            break
        candidate = int(
            rng.integers(earliest_offset, latest_offset + 1)
        )
        if all(
            abs(candidate - existing) >= minimum_gap_days
            for existing in selected_offsets
        ):
            selected_offsets.append(candidate)

    return [
        episode_start + timedelta(days=offset)
        for offset in sorted(selected_offsets)
    ]


def _normalized_change_probabilities(
    config: OrganizationHistoryGeneratorConfig,
    labor_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    weights = dict(config.change_weights)
    if labor_type != LaborType.DIRECT.value:
        weights['line_transfer'] = 0.0
        weights['shift_change'] = weights['shift_change'] * 0.30

    names = np.asarray(tuple(weights), dtype=object)
    probabilities = np.asarray(tuple(weights.values()), dtype=float)
    probabilities = probabilities / probabilities.sum()
    return names, probabilities


def _apply_change(
    rng: np.random.Generator,
    state: dict[str, str | None],
    labor_type: str,
    change_type: str,
    config: OrganizationHistoryGeneratorConfig,
) -> dict[str, str | None]:
    updated = dict(state)
    is_direct = labor_type == LaborType.DIRECT.value

    if change_type == 'department_transfer':
        departments = (
            config.direct_departments if is_direct else config.indirect_departments
        )
        updated['department_code'] = _choose_different(
            rng,
            departments,
            str(state['department_code']),
        )
        if is_direct:
            updated['production_line'] = str(
                rng.choice(np.asarray(config.production_lines, dtype=object))
            )
            updated['shift_code'] = str(
                rng.choice(np.asarray(config.direct_shifts, dtype=object))
            )
        else:
            updated['production_line'] = None
            updated['shift_code'] = str(
                rng.choice(np.asarray(config.indirect_shifts, dtype=object))
            )
        updated['supervisor_cluster'] = _supervisor_cluster(
            rng,
            str(updated['department_code']),
            config,
        )

    elif change_type == 'promotion':
        current_level = str(state['job_level'])
        current_index = config.job_levels.index(current_level)
        if current_index < len(config.job_levels) - 1:
            new_level = config.job_levels[current_index + 1]
            updated['job_level'] = new_level
            minimum_salary_index = min(
                config.job_levels.index(new_level),
                len(config.salary_bands) - 1,
            )
            current_salary_index = config.salary_bands.index(
                str(state['salary_band'])
            )
            updated['salary_band'] = config.salary_bands[
                max(minimum_salary_index, current_salary_index)
            ]
        else:
            updated['supervisor_cluster'] = _supervisor_cluster(
                rng,
                str(state['department_code']),
                config,
                current=str(state['supervisor_cluster']),
            )

    elif change_type == 'salary_adjustment':
        current_index = config.salary_bands.index(str(state['salary_band']))
        if current_index < len(config.salary_bands) - 1:
            updated['salary_band'] = config.salary_bands[current_index + 1]
        else:
            updated['supervisor_cluster'] = _supervisor_cluster(
                rng,
                str(state['department_code']),
                config,
                current=str(state['supervisor_cluster']),
            )

    elif change_type == 'shift_change':
        shifts = config.direct_shifts if is_direct else config.indirect_shifts
        updated['shift_code'] = _choose_different(
            rng,
            shifts,
            str(state['shift_code']),
        )
        if updated['shift_code'] == state['shift_code']:
            updated['supervisor_cluster'] = _supervisor_cluster(
                rng,
                str(state['department_code']),
                config,
                current=str(state['supervisor_cluster']),
            )

    elif change_type == 'supervisor_change':
        updated['supervisor_cluster'] = _supervisor_cluster(
            rng,
            str(state['department_code']),
            config,
            current=str(state['supervisor_cluster']),
        )

    elif change_type == 'line_transfer':
        if is_direct:
            updated['production_line'] = _choose_different(
                rng,
                config.production_lines,
                str(state['production_line']),
            )
            if updated['production_line'] == state['production_line']:
                updated['supervisor_cluster'] = _supervisor_cluster(
                    rng,
                    str(state['department_code']),
                    config,
                    current=str(state['supervisor_cluster']),
                )
        else:
            updated['supervisor_cluster'] = _supervisor_cluster(
                rng,
                str(state['department_code']),
                config,
                current=str(state['supervisor_cluster']),
            )
    else:
        raise ValueError(f'Unsupported organization change type: {change_type}')

    return updated


def _recorded_at(
    rng: np.random.Generator,
    effective_start: pd.Timestamp,
    effective_end: pd.Timestamp | None,
    config: OrganizationHistoryGeneratorConfig,
    *,
    initial_record: bool,
) -> pd.Timestamp:
    if initial_record or rng.random() >= config.late_recording_probability:
        return effective_start

    delay_days = int(
        rng.integers(
            config.late_recording_min_days,
            config.late_recording_max_days + 1,
        )
    )
    candidate = effective_start + pd.Timedelta(days=delay_days)

    availability_cutoff = (
        pd.Timestamp(config.observation_end_date, tz='UTC')
        + pd.Timedelta(days=1)
        - pd.Timedelta(seconds=1)
    )
    if effective_end is not None:
        availability_cutoff = min(
            availability_cutoff,
            effective_end - pd.Timedelta(seconds=1),
        )
    return max(effective_start, min(candidate, availability_cutoff))


def generate_organization_history(
    employment_episode: pd.DataFrame,
    config: OrganizationHistoryGeneratorConfig,
) -> OrganizationHistoryTables:
    config.validate()
    required_columns = {
        'employment_episode_id',
        'episode_start_date',
        'episode_end_date',
        'labor_type',
    }
    missing = sorted(required_columns - set(employment_episode.columns))
    if missing:
        raise ValueError(f'Employment episodes are missing columns: {missing}')

    rng = np.random.default_rng(config.seed)
    rows: list[dict[str, Any]] = []

    ordered_episodes = employment_episode.sort_values(
        'employment_episode_id',
        ignore_index=True,
    )

    for episode in ordered_episodes.itertuples(index=False):
        episode_start = pd.Timestamp(episode.episode_start_date).date()
        episode_end = (
            None
            if pd.isna(episode.episode_end_date)
            else pd.Timestamp(episode.episode_end_date).date()
        )
        active_end_date = min(
            episode_end or config.observation_end_date,
            config.observation_end_date,
        )
        if active_end_date < episode_start:
            raise ValueError(
                f'Episode starts after observation end: '
                f'{episode.employment_episode_id}'
            )

        duration_years = max(
            (active_end_date - episode_start).days / 365.25,
            0.0,
        )
        requested_changes = min(
            int(rng.poisson(config.annual_change_rate * duration_years)),
            config.maximum_records_per_episode - 1,
        )
        change_dates = _sample_change_dates(
            rng,
            episode_start,
            active_end_date,
            requested_changes,
            config.minimum_days_between_changes,
        )
        starts = [episode_start, *change_dates]

        state = _initial_state(rng, str(episode.labor_type), config)
        change_names, change_probabilities = _normalized_change_probabilities(
            config,
            str(episode.labor_type),
        )

        for index, state_start_date in enumerate(starts):
            effective_start = _timestamp_utc(state_start_date)

            if index + 1 < len(starts):
                effective_end: pd.Timestamp | None = _timestamp_utc(
                    starts[index + 1]
                )
            elif episode_end is not None:
                effective_end = _timestamp_utc(
                    episode_end + timedelta(days=1)
                )
            else:
                effective_end = None

            if index > 0:
                change_type = str(
                    rng.choice(
                        change_names,
                        p=change_probabilities,
                    )
                )
                state = _apply_change(
                    rng,
                    state,
                    str(episode.labor_type),
                    change_type,
                    config,
                )

            rows.append(
                {
                    'employment_episode_id': str(
                        episode.employment_episode_id
                    ),
                    'effective_start': effective_start,
                    'effective_end': effective_end,
                    'recorded_at': _recorded_at(
                        rng,
                        effective_start,
                        effective_end,
                        config,
                        initial_record=index == 0,
                    ),
                    **state,
                }
            )

    organization_history = pd.DataFrame(rows).sort_values(
        ['employment_episode_id', 'effective_start'],
        ignore_index=True,
    )
    validate_organization_history(
        organization_history,
        employment_episode,
        config,
    )
    return OrganizationHistoryTables(
        organization_history=organization_history,
    )


def validate_organization_history(
    organization_history: pd.DataFrame,
    employment_episode: pd.DataFrame,
    config: OrganizationHistoryGeneratorConfig,
) -> None:
    required_columns = {
        'employment_episode_id',
        'effective_start',
        'effective_end',
        'recorded_at',
        'department_code',
        'production_line',
        'job_level',
        'salary_band',
        'shift_code',
        'supervisor_cluster',
    }
    missing = sorted(required_columns - set(organization_history.columns))
    if missing:
        raise ValueError(f'Organization history is missing columns: {missing}')

    if organization_history.duplicated(
        ['employment_episode_id', 'effective_start']
    ).any():
        raise ValueError(
            'Organization-history primary keys must be unique.'
        )

    known_episodes = set(employment_episode['employment_episode_id'])
    referenced_episodes = set(
        organization_history['employment_episode_id']
    )
    unknown = referenced_episodes - known_episodes
    if unknown:
        raise ValueError(
            f'Unknown employment episodes in organization history: {unknown}'
        )
    missing_episodes = known_episodes - referenced_episodes
    if missing_episodes:
        raise ValueError(
            f'Employment episodes without organization history: '
            f'{missing_episodes}'
        )

    episode_lookup = employment_episode.set_index(
        'employment_episode_id',
        drop=False,
    )

    for episode_id, history_rows in organization_history.groupby(
        'employment_episode_id'
    ):
        episode = episode_lookup.loc[episode_id]
        ordered = history_rows.sort_values('effective_start')
        first = ordered.iloc[0]
        expected_first_start = _timestamp_utc(
            pd.Timestamp(episode['episode_start_date']).date()
        )
        if first['effective_start'] != expected_first_start:
            raise ValueError(
                f'Organization history does not start with episode {episode_id}.'
            )

        for index, row in enumerate(ordered.itertuples(index=False)):
            if row.recorded_at < row.effective_start:
                raise ValueError(
                    f'recorded_at precedes effective_start for {episode_id}.'
                )
            if row.effective_end is not None and not pd.isna(row.effective_end):
                if row.effective_end <= row.effective_start:
                    raise ValueError(
                        f'Invalid effective interval for {episode_id}.'
                    )
                if row.recorded_at >= row.effective_end:
                    raise ValueError(
                        f'recorded_at falls outside its interval for {episode_id}.'
                    )

            if index + 1 < len(ordered):
                next_start = ordered.iloc[index + 1]['effective_start']
                if row.effective_end != next_start:
                    raise ValueError(
                        f'Organization history is not contiguous for {episode_id}.'
                    )

        episode_end_value = episode['episode_end_date']
        final_end = ordered.iloc[-1]['effective_end']
        if pd.isna(episode_end_value):
            if not pd.isna(final_end):
                raise ValueError(
                    f'Open episode must have open organization history: '
                    f'{episode_id}.'
                )
        else:
            expected_final_end = _timestamp_utc(
                pd.Timestamp(episode_end_value).date() + timedelta(days=1)
            )
            if final_end != expected_final_end:
                raise ValueError(
                    f'Closed episode has incorrect effective_end: {episode_id}.'
                )

        labor_type = str(episode['labor_type'])
        if labor_type == LaborType.DIRECT.value:
            if ordered['production_line'].isna().any():
                raise ValueError(
                    f'Direct-labor history requires production line: {episode_id}.'
                )
            if not set(ordered['department_code']).issubset(
                set(config.direct_departments)
            ):
                raise ValueError(
                    f'Direct-labor department is invalid: {episode_id}.'
                )
        else:
            if ordered['production_line'].notna().any():
                raise ValueError(
                    f'Indirect-labor history must not have production line: '
                    f'{episode_id}.'
                )
            if not set(ordered['department_code']).issubset(
                set(config.indirect_departments)
            ):
                raise ValueError(
                    f'Indirect-labor department is invalid: {episode_id}.'
                )

        if not set(ordered['job_level']).issubset(set(config.job_levels)):
            raise ValueError(f'Invalid job level for {episode_id}.')
        if not set(ordered['salary_band']).issubset(
            set(config.salary_bands)
        ):
            raise ValueError(f'Invalid salary band for {episode_id}.')


def write_organization_history(
    tables: OrganizationHistoryTables,
    output_dir: str | Path,
    config: OrganizationHistoryGeneratorConfig,
) -> dict[str, str]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    history_path = destination / 'organization_history.parquet'
    summary_path = destination / 'organization_history_summary.json'

    tables.organization_history.to_parquet(history_path, index=False)

    history = tables.organization_history
    episode_counts = history.groupby('employment_episode_id').size()
    summary = {
        'config': {
            **asdict(config),
            'observation_end_date': config.observation_end_date.isoformat(),
            'direct_departments': list(config.direct_departments),
            'indirect_departments': list(config.indirect_departments),
            'production_lines': list(config.production_lines),
            'direct_shifts': list(config.direct_shifts),
            'indirect_shifts': list(config.indirect_shifts),
            'job_levels': list(config.job_levels),
            'salary_bands': list(config.salary_bands),
            'change_weights': dict(config.change_weights),
        },
        'row_counts': {
            'organization_history': len(history),
            'employment_episodes': int(history['employment_episode_id'].nunique()),
        },
        'episodes_with_change': int((episode_counts > 1).sum()),
        'late_recorded_rows': int(
            (history['recorded_at'] > history['effective_start']).sum()
        ),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding='utf-8',
    )

    return {
        'organization_history': str(history_path),
        'summary': str(summary_path),
    }
