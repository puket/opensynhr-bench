from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from opensynhr.generator.manifest import validate_generation_manifest


def _valid_manifest() -> dict[str, object]:
    return {
        "dataset_instance_id": "S01-mini-seed20260728",
        "benchmark_version": "0.1.0",
        "generator_version": "0.1.0",
        "scenario_id": "S01",
        "edition": "mini",
        "seed": 20260728,
        "config_sha256": "a" * 64,
        "created_at": "2026-07-29T00:00:00Z",
        "row_counts": {"employee_master": 2000},
        "file_sha256": {"employee_master.parquet": "b" * 64},
        "notice_buffer_days": 0,
    }


def test_manifest_matches_canonical_schema() -> None:
    schema = json.loads(
        Path("schemas/generation_manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )
    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker(),
    )

    errors = list(validator.iter_errors(_valid_manifest()))

    assert not errors
    validate_generation_manifest(_valid_manifest())
