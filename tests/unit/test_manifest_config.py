from __future__ import annotations

from pathlib import Path

import pytest

from opensynhr.generator.manifest import (
    GenerationManifestConfig,
    load_generation_manifest_config,
)


def test_loads_repository_generation_manifest_config() -> None:
    config = load_generation_manifest_config(
        Path("configs/generator/generation_manifest_mini.yaml")
    )

    assert config.dataset_instance_id == "S01-mini-seed20260728"
    assert config.edition == "mini"
    assert config.seed == 20260728
    assert len(config.config_files) == 7
    assert len(config.dataset_files) == 7
    assert config.created_at == "2026-07-29T00:00:00Z"


def test_rejects_missing_generation_manifest_config(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        load_generation_manifest_config(tmp_path / "missing.yaml")


def test_rejects_unsafe_relative_paths() -> None:
    config = GenerationManifestConfig(
        dataset_instance_id="S01-mini-seed1",
        benchmark_version="0.1.0",
        generator_version="0.1.0",
        scenario_id="S01",
        edition="mini",
        seed=1,
        created_at="2026-07-29T00:00:00Z",
        notice_buffer_days=0,
        config_files=("../secret.yaml",),
        dataset_files=("table.parquet",),
    )

    with pytest.raises(ValueError, match="safe relative paths"):
        config.validate()
