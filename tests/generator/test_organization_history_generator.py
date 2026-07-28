from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from opensynhr.generator.organization_history import (
    OrganizationHistoryGeneratorConfig,
    generate_organization_history,
    validate_organization_history,
)
from opensynhr.generator.population import (
    PopulationGeneratorConfig,
    generate_population,
)


def _population(seed: int = 111) -> pd.DataFrame:
    config = PopulationGeneratorConfig(
        population_size=120,
        history_start_date=date(2021, 1, 1),
        observation_end_date=date(2024, 3, 31),
        seed=seed,
        episode_end_probability=0.70,
        rehire_probability=0.40,
    )
    return generate_population(config).employment_episode


def _config(
    seed: int = 222,
    *,
    late_recording_probability: float = 0.35,
) -> OrganizationHistoryGeneratorConfig:
    return OrganizationHistoryGeneratorConfig(
        seed=seed,
        observation_end_date=date(2024, 3, 31),
        annual_change_rate=1.40,
        maximum_records_per_episode=5,
        minimum_days_between_changes=60,
        late_recording_probability=late_recording_probability,
        late_recording_min_days=1,
        late_recording_max_days=10,
    )


def test_generation_is_deterministic_for_same_seed() -> None:
    episodes = _population()
    first = generate_organization_history(episodes, _config(seed=7))
    second = generate_organization_history(episodes, _config(seed=7))

    pd.testing.assert_frame_equal(
        first.organization_history,
        second.organization_history,
    )


def test_different_seed_changes_history() -> None:
    episodes = _population()
    first = generate_organization_history(episodes, _config(seed=7))
    second = generate_organization_history(episodes, _config(seed=8))

    assert not first.organization_history.equals(second.organization_history)


def test_every_episode_has_an_initial_organization_state() -> None:
    episodes = _population()
    history = generate_organization_history(
        episodes,
        _config(),
    ).organization_history

    assert history['employment_episode_id'].nunique() == len(episodes)

    first_rows = (
        history.sort_values(['employment_episode_id', 'effective_start'])
        .groupby('employment_episode_id', as_index=False)
        .first()
    )
    episode_starts = episodes.set_index('employment_episode_id')[
        'episode_start_date'
    ]

    for row in first_rows.itertuples(index=False):
        expected = pd.Timestamp(
            episode_starts.loc[row.employment_episode_id],
            tz='UTC',
        )
        assert row.effective_start == expected


def test_effective_intervals_are_contiguous_and_final_boundaries_are_valid() -> None:
    episodes = _population(seed=112)
    history = generate_organization_history(
        episodes,
        _config(seed=223),
    ).organization_history
    episode_lookup = episodes.set_index('employment_episode_id')

    for episode_id, rows in history.groupby('employment_episode_id'):
        ordered = rows.sort_values('effective_start')
        for index in range(len(ordered) - 1):
            assert (
                ordered.iloc[index]['effective_end']
                == ordered.iloc[index + 1]['effective_start']
            )

        episode_end = episode_lookup.loc[episode_id, 'episode_end_date']
        final_end = ordered.iloc[-1]['effective_end']
        if pd.isna(episode_end):
            assert pd.isna(final_end)
        else:
            expected = (
                pd.Timestamp(episode_end, tz='UTC')
                + pd.Timedelta(days=1)
            )
            assert final_end == expected


def test_labor_type_controls_department_and_production_line() -> None:
    episodes = _population(seed=113)
    config = _config(seed=224)
    history = generate_organization_history(
        episodes,
        config,
    ).organization_history
    joined = history.merge(
        episodes[['employment_episode_id', 'labor_type']],
        on='employment_episode_id',
        validate='many_to_one',
    )

    direct = joined['labor_type'] == 'DIRECT'
    indirect = joined['labor_type'] == 'INDIRECT'

    assert joined.loc[direct, 'production_line'].notna().all()
    assert joined.loc[indirect, 'production_line'].isna().all()
    assert set(joined.loc[direct, 'department_code']).issubset(
        set(config.direct_departments)
    )
    assert set(joined.loc[indirect, 'department_code']).issubset(
        set(config.indirect_departments)
    )


def test_late_recorded_rows_never_precede_effective_start() -> None:
    episodes = _population(seed=114)
    history = generate_organization_history(
        episodes,
        _config(seed=225, late_recording_probability=1.0),
    ).organization_history

    assert (history['recorded_at'] >= history['effective_start']).all()
    changed_rows = history.groupby('employment_episode_id').cumcount() > 0
    assert (
        history.loc[changed_rows, 'recorded_at']
        > history.loc[changed_rows, 'effective_start']
    ).any()


def test_validator_rejects_noncontiguous_history() -> None:
    episodes = _population(seed=115)
    config = _config(seed=226)
    history = generate_organization_history(
        episodes,
        config,
    ).organization_history.copy()

    episode_counts = history.groupby('employment_episode_id').size()
    episode_id = str(episode_counts[episode_counts > 1].index[0])
    index = history.index[
        history['employment_episode_id'] == episode_id
    ][0]
    history.loc[index, 'effective_end'] = (
        history.loc[index, 'effective_end'] + pd.Timedelta(days=1)
    )

    with pytest.raises(ValueError, match='not contiguous'):
        validate_organization_history(history, episodes, config)
