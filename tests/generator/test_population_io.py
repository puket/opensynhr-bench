from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from opensynhr.generator.population import (
    PopulationGeneratorConfig,
    generate_population,
    write_population_tables,
)


def test_population_tables_can_be_written_and_read(tmp_path: Path) -> None:
    config = PopulationGeneratorConfig(
        population_size=25,
        history_start_date=date(2021, 1, 1),
        observation_end_date=date(2024, 3, 31),
        seed=2026,
    )
    tables = generate_population(config)
    outputs = write_population_tables(tables, tmp_path, config)

    employee_master = pd.read_parquet(outputs['employee_master'])
    employment_episode = pd.read_parquet(outputs['employment_episode'])
    summary = json.loads(Path(outputs['summary']).read_text(encoding='utf-8'))

    assert len(employee_master) == 25
    assert len(employment_episode) >= 25
    assert summary['config']['seed'] == 2026
    assert summary['row_counts']['employee_master'] == 25
