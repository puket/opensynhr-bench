from __future__ import annotations

from pathlib import Path

import pandas as pd

from opensynhr.generator.manifest import (
    GenerationManifestConfig,
    build_generation_manifest,
    config_bundle_sha256,
)


def _write_parquet(path: Path, rows: int) -> None:
    pd.DataFrame(
        {
            "row_id": list(range(rows)),
            "value": [f"value-{index}" for index in range(rows)],
        }
    ).to_parquet(path, index=False)


def _config() -> GenerationManifestConfig:
    return GenerationManifestConfig(
        dataset_instance_id="S01-mini-seed17",
        benchmark_version="0.1.0",
        generator_version="0.1.0",
        scenario_id="S01",
        edition="mini",
        seed=17,
        created_at="2026-07-29T00:00:00Z",
        notice_buffer_days=0,
        config_files=("configs/a.yaml", "configs/b.yaml"),
        dataset_files=("first.parquet", "second.parquet"),
    )


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    repo_root = tmp_path / "repo"
    dataset_dir = tmp_path / "dataset"
    (repo_root / "configs").mkdir(parents=True)
    (repo_root / "schemas").mkdir(parents=True)
    dataset_dir.mkdir()

    (repo_root / "configs" / "a.yaml").write_text(
        "seed: 17\n",
        encoding="utf-8",
    )
    (repo_root / "configs" / "b.yaml").write_text(
        "scenario: S01\n",
        encoding="utf-8",
    )
    source_schema = Path("schemas/generation_manifest.schema.json")
    (repo_root / "schemas" / source_schema.name).write_bytes(
        source_schema.read_bytes()
    )
    _write_parquet(dataset_dir / "first.parquet", 3)
    _write_parquet(dataset_dir / "second.parquet", 5)
    return repo_root, dataset_dir


def test_manifest_generation_is_deterministic(tmp_path: Path) -> None:
    repo_root, dataset_dir = _inputs(tmp_path)

    first = build_generation_manifest(dataset_dir, _config(), repo_root)
    second = build_generation_manifest(dataset_dir, _config(), repo_root)

    assert first == second
    assert first["row_counts"] == {"first": 3, "second": 5}
    assert list(first["file_sha256"]) == [
        "first.parquet",
        "second.parquet",
    ]


def test_config_bundle_hash_is_order_independent(tmp_path: Path) -> None:
    repo_root, _ = _inputs(tmp_path)

    first = config_bundle_sha256(
        ("configs/a.yaml", "configs/b.yaml"),
        repo_root,
    )
    second = config_bundle_sha256(
        ("configs/b.yaml", "configs/a.yaml"),
        repo_root,
    )

    assert first == second


def test_config_bundle_hash_changes_after_config_edit(tmp_path: Path) -> None:
    repo_root, _ = _inputs(tmp_path)
    config_files = ("configs/a.yaml", "configs/b.yaml")
    first = config_bundle_sha256(config_files, repo_root)

    (repo_root / "configs" / "a.yaml").write_text(
        "seed: 18\n",
        encoding="utf-8",
    )
    second = config_bundle_sha256(config_files, repo_root)

    assert first != second


def test_dataset_file_change_updates_hash_and_row_count(tmp_path: Path) -> None:
    repo_root, dataset_dir = _inputs(tmp_path)
    first = build_generation_manifest(dataset_dir, _config(), repo_root)

    _write_parquet(dataset_dir / "first.parquet", 4)
    second = build_generation_manifest(dataset_dir, _config(), repo_root)

    assert first["file_sha256"]["first.parquet"] != second["file_sha256"][
        "first.parquet"
    ]
    assert second["row_counts"]["first"] == 4
