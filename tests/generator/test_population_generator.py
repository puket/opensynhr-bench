from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from opensynhr.contracts import ContractType
from opensynhr.generator.population import (
    PopulationGeneratorConfig,
    generate_population,
    validate_population_tables,
)


def small_config(seed: int = 1234) -> PopulationGeneratorConfig:
    return PopulationGeneratorConfig(
        population_size=120,
        history_start_date=date(2021, 1, 1),
        observation_end_date=date(2024, 3, 31),
        seed=seed,
        episode_end_probability=0.75,
        rehire_probability=0.60,
        fixed_term_probability=0.35,
    )


def test_generation_is_deterministic_for_same_seed() -> None:
    first = generate_population(small_config(seed=7))
    second = generate_population(small_config(seed=7))

    pd.testing.assert_frame_equal(first.employee_master, second.employee_master)
    pd.testing.assert_frame_equal(first.employment_episode, second.employment_episode)


def test_different_seed_changes_generated_population() -> None:
    first = generate_population(small_config(seed=7))
    second = generate_population(small_config(seed=8))

    assert not first.employee_master.equals(second.employee_master)


def test_population_size_and_identifiers_are_valid() -> None:
    tables = generate_population(small_config())

    assert len(tables.employee_master) == 120
    assert tables.employee_master['synthetic_person_id'].is_unique
    assert tables.employment_episode['employment_episode_id'].is_unique
    assert set(tables.employment_episode['synthetic_person_id']).issubset(
        set(tables.employee_master['synthetic_person_id'])
    )


def test_episode_dates_do_not_overlap_within_person() -> None:
    tables = generate_population(small_config(seed=44))

    for _, rows in tables.employment_episode.groupby('synthetic_person_id'):
        ordered = rows.sort_values('episode_start_date')
        previous_end = None
        for row in ordered.itertuples(index=False):
            if previous_end is not None:
                assert row.episode_start_date > previous_end
            previous_end = row.episode_end_date


def test_contract_end_semantics_are_valid() -> None:
    tables = generate_population(small_config(seed=33))
    episodes = tables.employment_episode

    fixed = episodes['contract_type'] == ContractType.FIXED_TERM.value
    permanent = episodes['contract_type'] == ContractType.PERMANENT.value

    assert episodes.loc[fixed, 'planned_contract_end_date'].notna().all()
    assert episodes.loc[permanent, 'planned_contract_end_date'].isna().all()


def test_rehire_uses_new_episode_id_and_nonoverlapping_dates() -> None:
    tables = generate_population(small_config(seed=99))
    episode_counts = tables.employment_episode.groupby('synthetic_person_id').size()
    rehire_people = episode_counts[episode_counts > 1]

    assert not rehire_people.empty
    for person_id in rehire_people.index:
        rows = tables.employment_episode.loc[
            tables.employment_episode['synthetic_person_id'] == person_id
        ].sort_values('episode_start_date')
        assert rows['employment_episode_id'].nunique() == len(rows)
        assert rows.iloc[1]['episode_start_date'] > rows.iloc[0]['episode_end_date']


def test_validator_rejects_overlapping_episodes() -> None:
    config = small_config(seed=55)
    tables = generate_population(config)
    episodes = tables.employment_episode.copy()

    first_person = episodes.iloc[0]['synthetic_person_id']
    first_row = episodes.loc[episodes['synthetic_person_id'] == first_person].iloc[0]
    duplicate = first_row.copy()
    duplicate['employment_episode_id'] = 'E999999999'
    duplicate['episode_start_date'] = first_row['episode_start_date']
    duplicate['episode_end_date'] = first_row['episode_end_date']
    episodes = pd.concat([episodes, duplicate.to_frame().T], ignore_index=True)

    with pytest.raises(ValueError, match='Overlapping employment episodes'):
        validate_population_tables(tables.employee_master, episodes, config)
