from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from opensynhr.generator.manifest import (
    GenerationManifestConfig,
    build_generation_manifest,
    verify_generation_manifest,
    write_generation_manifest,
    write_verification_report,
)


def _prepare(tmp_path: Path) -> tuple[Path, Path, GenerationManifestConfig]:
    repo_root = tmp_path / "repo"
    dataset_dir = tmp_path / "dataset"
    (repo_root / "configs").mkdir(parents=True)
    (repo_root / "schemas").mkdir(parents=True)
    dataset_dir.mkdir()

    (repo_root / "configs" / "generator.yaml").write_text(
        "seed: 91\n",
        encoding="utf-8",
    )
    schema = Path("schemas/generation_manifest.schema.json")
    (repo_root / "schemas" / schema.name).write_bytes(schema.read_bytes())
    pd.DataFrame({"id": [1, 2, 3]}).to_parquet(
        dataset_dir / "table.parquet",
        index=False,
    )
    config = GenerationManifestConfig(
        dataset_instance_id="S01-mini-seed91",
        benchmark_version="0.1.0",
        generator_version="0.1.0",
        scenario_id="S01",
        edition="mini",
        seed=91,
        created_at="2026-07-29T00:00:00Z",
        notice_buffer_days=0,
        config_files=("configs/generator.yaml",),
        dataset_files=("table.parquet",),
    )
    return repo_root, dataset_dir, config


def test_manifest_and_verification_report_are_stable(tmp_path: Path) -> None:
    repo_root, dataset_dir, config = _prepare(tmp_path)
    manifest = build_generation_manifest(dataset_dir, config, repo_root)
    manifest_path = dataset_dir / "generation_manifest.json"
    report_path = dataset_dir / "generation_manifest_verification.json"

    write_generation_manifest(manifest, manifest_path, repo_root)
    first_report = verify_generation_manifest(
        manifest_path,
        dataset_dir,
        config,
        repo_root,
    )
    write_verification_report(first_report, report_path)
    first_bytes = report_path.read_bytes()

    second_report = verify_generation_manifest(
        manifest_path,
        dataset_dir,
        config,
        repo_root,
    )
    write_verification_report(second_report, report_path)

    assert first_report["verified"] is True
    assert first_report["checked_file_count"] == 1
    assert report_path.read_bytes() == first_bytes
    assert json.loads(report_path.read_text(encoding="utf-8"))["verified"]


def test_verification_detects_dataset_mutation(tmp_path: Path) -> None:
    repo_root, dataset_dir, config = _prepare(tmp_path)
    manifest_path = dataset_dir / "generation_manifest.json"
    manifest = build_generation_manifest(dataset_dir, config, repo_root)
    write_generation_manifest(manifest, manifest_path, repo_root)

    pd.DataFrame({"id": [1, 2, 3, 4]}).to_parquet(
        dataset_dir / "table.parquet",
        index=False,
    )
    report = verify_generation_manifest(
        manifest_path,
        dataset_dir,
        config,
        repo_root,
    )

    assert report["verified"] is False
    assert report["file_sha256_match"] is False
    assert report["row_counts_match"] is False
    assert "table.parquet" in report["file_mismatches"]
    assert "table" in report["row_count_mismatches"]


def test_verification_detects_config_drift(tmp_path: Path) -> None:
    repo_root, dataset_dir, config = _prepare(tmp_path)
    manifest_path = dataset_dir / "generation_manifest.json"
    manifest = build_generation_manifest(dataset_dir, config, repo_root)
    write_generation_manifest(manifest, manifest_path, repo_root)

    (repo_root / "configs" / "generator.yaml").write_text(
        "seed: 92\n",
        encoding="utf-8",
    )
    report = verify_generation_manifest(
        manifest_path,
        dataset_dir,
        config,
        repo_root,
    )

    assert report["verified"] is False
    assert report["config_sha256_match"] is False
