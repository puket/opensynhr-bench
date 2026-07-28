from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from opensynhr.contracts import ContractType, LaborType


@dataclass(frozen=True)
class PopulationGeneratorConfig:
    population_size: int
    history_start_date: date
    observation_end_date: date
    seed: int
    minimum_hire_age: int = 18
    maximum_hire_age: int = 55
    minimum_episode_days: int = 90
    episode_end_probability: float = 0.35
    rehire_probability: float = 0.08
    maximum_episodes_per_person: int = 2
    rehire_gap_min_days: int = 30
    rehire_gap_max_days: int = 365
    fixed_term_probability: float = 0.25
    direct_labor_probability: float = 0.65
    fixed_term_days: tuple[int, ...] = (180, 365, 730)

    def validate(self) -> None:
        if self.population_size < 1:
            raise ValueError('population_size must be at least 1.')
        if self.history_start_date >= self.observation_end_date:
            raise ValueError('history_start_date must precede observation_end_date.')
        if not 16 <= self.minimum_hire_age <= self.maximum_hire_age <= 80:
            raise ValueError('Hire-age bounds are invalid.')
        if self.minimum_episode_days < 1:
            raise ValueError('minimum_episode_days must be positive.')
        if self.maximum_episodes_per_person not in {1, 2}:
            raise ValueError('Issue #3 supports one or two episodes per person.')
        if self.rehire_gap_min_days < 1:
            raise ValueError('rehire_gap_min_days must be positive.')
        if self.rehire_gap_max_days < self.rehire_gap_min_days:
            raise ValueError('rehire_gap_max_days must be at least the minimum gap.')
        for field_name, value in {
            'episode_end_probability': self.episode_end_probability,
            'rehire_probability': self.rehire_probability,
            'fixed_term_probability': self.fixed_term_probability,
            'direct_labor_probability': self.direct_labor_probability,
        }.items():
            if not 0 <= value <= 1:
                raise ValueError(f'{field_name} must be between 0 and 1.')
        if not self.fixed_term_days or any(days < 1 for days in self.fixed_term_days):
            raise ValueError('fixed_term_days must contain positive durations.')


@dataclass(frozen=True)
class PopulationTables:
    employee_master: pd.DataFrame
    employment_episode: pd.DataFrame


def _parse_date(value: Any, *, field_name: str) -> date:
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(f'{field_name} must be an ISO date string.')
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f'{field_name} must use YYYY-MM-DD format.') from exc


def load_population_config(path: str | Path) -> PopulationGeneratorConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f'Population config not found: {config_path}')

    loaded = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(loaded, dict):
        raise TypeError('Population config must contain a YAML mapping.')

    required = {'population_size', 'history_start_date', 'observation_end_date', 'seed'}
    missing = sorted(required - loaded.keys())
    if missing:
        raise ValueError(f'Missing required population fields: {missing}')

    config = PopulationGeneratorConfig(
        population_size=int(loaded['population_size']),
        history_start_date=_parse_date(
            loaded['history_start_date'], field_name='history_start_date'
        ),
        observation_end_date=_parse_date(
            loaded['observation_end_date'], field_name='observation_end_date'
        ),
        seed=int(loaded['seed']),
        minimum_hire_age=int(loaded.get('minimum_hire_age', 18)),
        maximum_hire_age=int(loaded.get('maximum_hire_age', 55)),
        minimum_episode_days=int(loaded.get('minimum_episode_days', 90)),
        episode_end_probability=float(loaded.get('episode_end_probability', 0.35)),
        rehire_probability=float(loaded.get('rehire_probability', 0.08)),
        maximum_episodes_per_person=int(loaded.get('maximum_episodes_per_person', 2)),
        rehire_gap_min_days=int(loaded.get('rehire_gap_min_days', 30)),
        rehire_gap_max_days=int(loaded.get('rehire_gap_max_days', 365)),
        fixed_term_probability=float(loaded.get('fixed_term_probability', 0.25)),
        direct_labor_probability=float(loaded.get('direct_labor_probability', 0.65)),
        fixed_term_days=tuple(
            int(days) for days in loaded.get('fixed_term_days', [180, 365, 730])
        ),
    )
    config.validate()
    return config


def _random_date(
    rng: np.random.Generator,
    start: date,
    end: date,
) -> date:
    if end < start:
        raise ValueError('Random-date end must not precede start.')
    offset = int(rng.integers(0, (end - start).days + 1))
    return start + timedelta(days=offset)


def _choose_contract(
    rng: np.random.Generator,
    config: PopulationGeneratorConfig,
    episode_start: date,
) -> tuple[str, date | None]:
    is_fixed_term = bool(rng.random() < config.fixed_term_probability)
    if not is_fixed_term:
        return ContractType.PERMANENT.value, None

    duration_days = int(rng.choice(config.fixed_term_days))
    planned_end = episode_start + timedelta(days=duration_days)
    return ContractType.FIXED_TERM.value, planned_end


def generate_population(config: PopulationGeneratorConfig) -> PopulationTables:
    config.validate()
    rng = np.random.default_rng(config.seed)

    latest_first_start = config.observation_end_date - timedelta(
        days=config.minimum_episode_days
    )
    if latest_first_start < config.history_start_date:
        raise ValueError('Observation period is too short for minimum_episode_days.')

    person_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    episode_counter = 1

    sex_values = np.array(['F', 'M', 'X', 'UNKNOWN'], dtype=object)
    sex_probabilities = np.array([0.48, 0.48, 0.02, 0.02])
    education_values = np.array(
        [
            'LOWER_SECONDARY',
            'UPPER_SECONDARY',
            'VOCATIONAL',
            'BACHELOR',
            'POSTGRADUATE',
            'UNKNOWN',
        ],
        dtype=object,
    )
    education_probabilities = np.array([0.08, 0.20, 0.38, 0.26, 0.05, 0.03])
    distance_values = np.array(
        ['LT_5KM', 'KM_5_15', 'KM_15_30', 'GT_30KM', 'UNKNOWN'],
        dtype=object,
    )
    distance_probabilities = np.array([0.14, 0.34, 0.31, 0.18, 0.03])

    for person_index in range(1, config.population_size + 1):
        person_id = f'P{person_index:08d}'
        first_start = _random_date(rng, config.history_start_date, latest_first_start)
        hire_age = int(
            rng.integers(config.minimum_hire_age, config.maximum_hire_age + 1)
        )
        birth_year = first_start.year - hire_age

        person_rows.append(
            {
                'synthetic_person_id': person_id,
                'birth_year': birth_year,
                'sex_group': str(rng.choice(sex_values, p=sex_probabilities)),
                'education_level': str(
                    rng.choice(education_values, p=education_probabilities)
                ),
                'distance_band': str(
                    rng.choice(distance_values, p=distance_probabilities)
                ),
            }
        )

        episode_start = first_start
        for episode_number in range(1, config.maximum_episodes_per_person + 1):
            episode_id = f'E{episode_counter:09d}'
            episode_counter += 1

            contract_type, planned_contract_end = _choose_contract(
                rng,
                config,
                episode_start,
            )
            labor_type = (
                LaborType.DIRECT.value
                if rng.random() < config.direct_labor_probability
                else LaborType.INDIRECT.value
            )

            earliest_end = episode_start + timedelta(days=config.minimum_episode_days)
            may_end = earliest_end <= config.observation_end_date
            closes_in_window = may_end and rng.random() < config.episode_end_probability

            episode_end: date | None = None
            if closes_in_window:
                latest_end = config.observation_end_date
                if planned_contract_end is not None:
                    latest_end = min(latest_end, planned_contract_end)
                if latest_end >= earliest_end:
                    episode_end = _random_date(rng, earliest_end, latest_end)

            episode_rows.append(
                {
                    'employment_episode_id': episode_id,
                    'synthetic_person_id': person_id,
                    'episode_start_date': episode_start,
                    'episode_end_date': episode_end,
                    'contract_type': contract_type,
                    'labor_type': labor_type,
                    'planned_contract_end_date': planned_contract_end,
                }
            )

            if (
                episode_number >= config.maximum_episodes_per_person
                or episode_end is None
                or rng.random() >= config.rehire_probability
            ):
                break

            latest_rehire_start = config.observation_end_date - timedelta(
                days=config.minimum_episode_days
            )
            maximum_gap_that_fits = (latest_rehire_start - episode_end).days
            if maximum_gap_that_fits < config.rehire_gap_min_days:
                break

            gap_upper = min(config.rehire_gap_max_days, maximum_gap_that_fits)
            gap_days = int(
                rng.integers(config.rehire_gap_min_days, gap_upper + 1)
            )
            episode_start = episode_end + timedelta(days=gap_days)

    employee_master = pd.DataFrame(person_rows).sort_values(
        'synthetic_person_id', ignore_index=True
    )
    employment_episode = pd.DataFrame(episode_rows).sort_values(
        ['synthetic_person_id', 'episode_start_date'], ignore_index=True
    )

    validate_population_tables(employee_master, employment_episode, config)
    return PopulationTables(
        employee_master=employee_master,
        employment_episode=employment_episode,
    )


def validate_population_tables(
    employee_master: pd.DataFrame,
    employment_episode: pd.DataFrame,
    config: PopulationGeneratorConfig,
) -> None:
    if len(employee_master) != config.population_size:
        raise ValueError('Generated employee_master row count is incorrect.')
    if employee_master['synthetic_person_id'].duplicated().any():
        raise ValueError('synthetic_person_id values must be unique.')
    if employment_episode['employment_episode_id'].duplicated().any():
        raise ValueError('employment_episode_id values must be unique.')

    known_people = set(employee_master['synthetic_person_id'])
    episode_people = set(employment_episode['synthetic_person_id'])
    unknown_people = episode_people - known_people
    if unknown_people:
        raise ValueError(f'Unknown synthetic persons in episodes: {unknown_people}')

    for person_id, rows in employment_episode.groupby('synthetic_person_id'):
        ordered = rows.sort_values('episode_start_date')
        previous_end: date | None = None
        for row in ordered.itertuples(index=False):
            if row.episode_end_date is not None:
                if row.episode_end_date < row.episode_start_date:
                    raise ValueError(f'Episode ends before it starts for {person_id}.')
                duration = (row.episode_end_date - row.episode_start_date).days
                if duration < config.minimum_episode_days:
                    raise ValueError(f'Episode is shorter than the configured minimum for {person_id}.')
            if previous_end is not None and row.episode_start_date <= previous_end:
                raise ValueError(f'Overlapping employment episodes for {person_id}.')
            previous_end = row.episode_end_date

    fixed_rows = employment_episode['contract_type'] == ContractType.FIXED_TERM.value
    if employment_episode.loc[fixed_rows, 'planned_contract_end_date'].isna().any():
        raise ValueError('Fixed-term episodes require planned_contract_end_date.')

    permanent_rows = employment_episode['contract_type'] == ContractType.PERMANENT.value
    if employment_episode.loc[permanent_rows, 'planned_contract_end_date'].notna().any():
        raise ValueError('Permanent episodes must not have planned_contract_end_date.')


def write_population_tables(
    tables: PopulationTables,
    output_dir: str | Path,
    config: PopulationGeneratorConfig,
) -> dict[str, str]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    employee_path = destination / 'employee_master.parquet'
    episode_path = destination / 'employment_episode.parquet'
    summary_path = destination / 'population_generation_summary.json'

    tables.employee_master.to_parquet(employee_path, index=False)
    tables.employment_episode.to_parquet(episode_path, index=False)

    summary = {
        'config': {
            **asdict(config),
            'history_start_date': config.history_start_date.isoformat(),
            'observation_end_date': config.observation_end_date.isoformat(),
            'fixed_term_days': list(config.fixed_term_days),
        },
        'row_counts': {
            'employee_master': len(tables.employee_master),
            'employment_episode': len(tables.employment_episode),
        },
        'persons_with_rehire': int(
            (tables.employment_episode.groupby('synthetic_person_id').size() > 1).sum()
        ),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding='utf-8',
    )

    return {
        'employee_master': str(employee_path),
        'employment_episode': str(episode_path),
        'summary': str(summary_path),
    }
