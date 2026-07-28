from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from opensynhr.generator.population import (
    PopulationGeneratorConfig,
    generate_population,
)


def _json_ready(record: dict[str, object]) -> dict[str, object]:
    return {
        key: value.isoformat() if isinstance(value, date) else value
        for key, value in record.items()
    }


def test_generated_rows_match_canonical_schemas() -> None:
    config = PopulationGeneratorConfig(
        population_size=50,
        history_start_date=date(2021, 1, 1),
        observation_end_date=date(2024, 3, 31),
        seed=404,
    )
    tables = generate_population(config)

    employee_schema = json.loads(
        Path('schemas/employee_master.schema.json').read_text(encoding='utf-8')
    )
    episode_schema = json.loads(
        Path('schemas/employment_episode.schema.json').read_text(encoding='utf-8')
    )

    employee_validator = Draft202012Validator(
        employee_schema,
        format_checker=FormatChecker(),
    )
    episode_validator = Draft202012Validator(
        episode_schema,
        format_checker=FormatChecker(),
    )

    for record in tables.employee_master.head(20).to_dict(orient='records'):
        employee_validator.validate(_json_ready(record))
    for record in tables.employment_episode.head(20).to_dict(orient='records'):
        episode_validator.validate(_json_ready(record))
