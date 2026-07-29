from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml
from jsonschema import Draft202012Validator, FormatChecker

_ALLOWED_EDITIONS = frozenset({"mini", "standard", "stress"})


@dataclass(frozen=True)
class GenerationManifestConfig:
    dataset_instance_id: str
    benchmark_version: str
    generator_version: str
    scenario_id: str
    edition: str
    seed: int
    created_at: str
    notice_buffer_days: int
    config_files: tuple[str, ...]
    dataset_files: tuple[str, ...]

    def validate(self) -> None:
        required_text = {
            "dataset_instance_id": self.dataset_instance_id,
            "benchmark_version": self.benchmark_version,
            "generator_version": self.generator_version,
            "scenario_id": self.scenario_id,
            "created_at": self.created_at,
        }
        for field_name, value in required_text.items():
            if not value.strip():
                raise ValueError(f"{field_name} must not be empty.")

        if self.edition not in _ALLOWED_EDITIONS:
            raise ValueError(
                f"edition must be one of {sorted(_ALLOWED_EDITIONS)}."
            )
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if self.notice_buffer_days < 0:
            raise ValueError("notice_buffer_days must be non-negative.")
        _normalize_utc_datetime(self.created_at)
        _validate_relative_paths(self.config_files, "config_files")
        _validate_relative_paths(self.dataset_files, "dataset_files")

        stems = [Path(value).stem for value in self.dataset_files]
        if len(stems) != len(set(stems)):
            raise ValueError(
                "dataset_files must have unique filename stems for row counts."
            )


def _validate_relative_paths(values: tuple[str, ...], field_name: str) -> None:
    if not values:
        raise ValueError(f"{field_name} must not be empty.")
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must contain unique paths.")

    for value in values:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(
                f"{field_name} must contain safe relative paths: {value}"
            )


def _normalize_utc_datetime(value: str) -> str:
    candidate = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise ValueError(
            "created_at must be an ISO 8601 datetime with a UTC offset."
        ) from exc

    if parsed.tzinfo is None:
        raise ValueError("created_at must include a UTC offset.")
    normalized = parsed.astimezone(UTC).replace(microsecond=0)
    return normalized.isoformat().replace("+00:00", "Z")


def _as_path_tuple(
    loaded: dict[str, Any],
    field_name: str,
) -> tuple[str, ...]:
    values = loaded.get(field_name)
    if not isinstance(values, list):
        raise TypeError(f"{field_name} must be a YAML sequence.")
    return tuple(Path(str(value)).as_posix() for value in values)


def load_generation_manifest_config(
    path: str | Path,
) -> GenerationManifestConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Generation-manifest config not found: {config_path}"
        )

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("Generation-manifest config must contain a YAML mapping.")

    required = {
        "dataset_instance_id",
        "benchmark_version",
        "generator_version",
        "scenario_id",
        "edition",
        "seed",
        "created_at",
        "notice_buffer_days",
        "config_files",
        "dataset_files",
    }
    missing = sorted(required - loaded.keys())
    if missing:
        raise ValueError(
            f"Missing required generation-manifest fields: {missing}"
        )

    config = GenerationManifestConfig(
        dataset_instance_id=str(loaded["dataset_instance_id"]),
        benchmark_version=str(loaded["benchmark_version"]),
        generator_version=str(loaded["generator_version"]),
        scenario_id=str(loaded["scenario_id"]),
        edition=str(loaded["edition"]),
        seed=int(loaded["seed"]),
        created_at=_normalize_utc_datetime(str(loaded["created_at"])),
        notice_buffer_days=int(loaded["notice_buffer_days"]),
        config_files=_as_path_tuple(loaded, "config_files"),
        dataset_files=_as_path_tuple(loaded, "dataset_files"),
    )
    config.validate()
    return config


def sha256_file(path: str | Path) -> str:
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def config_bundle_sha256(
    config_files: tuple[str, ...],
    repo_root: str | Path,
) -> str:
    root = Path(repo_root).resolve()
    entries: dict[str, str] = {}
    for relative_name in sorted(config_files):
        source = root / relative_name
        if not source.is_file():
            raise FileNotFoundError(f"Config file not found: {source}")
        entries[Path(relative_name).as_posix()] = sha256_file(source)

    canonical = json.dumps(
        entries,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _row_count(path: Path) -> int:
    return int(pq.ParquetFile(path).metadata.num_rows)


def build_generation_manifest(
    dataset_dir: str | Path,
    config: GenerationManifestConfig,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    config.validate()
    dataset_root = Path(dataset_dir)
    file_hashes: dict[str, str] = {}
    row_counts: dict[str, int] = {}

    for relative_name in sorted(config.dataset_files):
        source = dataset_root / relative_name
        if not source.is_file():
            raise FileNotFoundError(f"Dataset file not found: {source}")
        normalized_name = Path(relative_name).as_posix()
        file_hashes[normalized_name] = sha256_file(source)
        row_counts[Path(relative_name).stem] = _row_count(source)

    manifest = {
        "dataset_instance_id": config.dataset_instance_id,
        "benchmark_version": config.benchmark_version,
        "generator_version": config.generator_version,
        "scenario_id": config.scenario_id,
        "edition": config.edition,
        "seed": config.seed,
        "config_sha256": config_bundle_sha256(
            config.config_files,
            repo_root,
        ),
        "created_at": config.created_at,
        "row_counts": dict(sorted(row_counts.items())),
        "file_sha256": dict(sorted(file_hashes.items())),
        "notice_buffer_days": config.notice_buffer_days,
    }
    validate_generation_manifest(manifest, repo_root)
    return manifest


def _schema_path(repo_root: str | Path) -> Path:
    return Path(repo_root) / "schemas" / "generation_manifest.schema.json"


def validate_generation_manifest(
    manifest: dict[str, Any],
    repo_root: str | Path = ".",
) -> None:
    schema_path = _schema_path(repo_root)
    if not schema_path.is_file():
        raise FileNotFoundError(f"Generation-manifest schema not found: {schema_path}")

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(
        schema,
        format_checker=FormatChecker(),
    )
    errors = sorted(validator.iter_errors(manifest), key=lambda error: list(error.path))
    if errors:
        messages = [error.message for error in errors]
        raise ValueError(f"Generation manifest violates its schema: {messages}")


def write_generation_manifest(
    manifest: dict[str, Any],
    output_path: str | Path,
    repo_root: str | Path = ".",
) -> str:
    validate_generation_manifest(manifest, repo_root)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return str(destination)


def _load_manifest(path: str | Path) -> dict[str, Any]:
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("Generation manifest must contain a JSON object.")
    return loaded


def _verification_report(
    manifest: dict[str, Any],
    expected: dict[str, Any],
    manifest_path: Path,
) -> dict[str, Any]:
    metadata_fields = (
        "dataset_instance_id",
        "benchmark_version",
        "generator_version",
        "scenario_id",
        "edition",
        "seed",
        "created_at",
        "notice_buffer_days",
    )
    metadata_mismatches = {
        field_name: {
            "expected": expected[field_name],
            "actual": manifest.get(field_name),
        }
        for field_name in metadata_fields
        if manifest.get(field_name) != expected[field_name]
    }

    actual_hashes = manifest.get("file_sha256", {})
    expected_hashes = expected["file_sha256"]
    file_mismatches = {
        name: {
            "expected": expected_hash,
            "actual": actual_hashes.get(name),
        }
        for name, expected_hash in expected_hashes.items()
        if actual_hashes.get(name) != expected_hash
    }
    unexpected_files = sorted(set(actual_hashes) - set(expected_hashes))

    actual_counts = manifest.get("row_counts", {})
    expected_counts = expected["row_counts"]
    row_count_mismatches = {
        name: {
            "expected": expected_count,
            "actual": actual_counts.get(name),
        }
        for name, expected_count in expected_counts.items()
        if actual_counts.get(name) != expected_count
    }
    unexpected_row_counts = sorted(set(actual_counts) - set(expected_counts))

    config_match = manifest.get("config_sha256") == expected["config_sha256"]
    metadata_match = not metadata_mismatches
    file_hashes_match = not file_mismatches and not unexpected_files
    row_counts_match = not row_count_mismatches and not unexpected_row_counts
    verified = (
        metadata_match
        and config_match
        and file_hashes_match
        and row_counts_match
    )

    return {
        "verified": verified,
        "manifest_sha256": sha256_file(manifest_path),
        "dataset_instance_id": expected["dataset_instance_id"],
        "schema_valid": True,
        "metadata_match": metadata_match,
        "config_sha256_match": config_match,
        "file_sha256_match": file_hashes_match,
        "row_counts_match": row_counts_match,
        "checked_file_count": len(expected_hashes),
        "metadata_mismatches": metadata_mismatches,
        "file_mismatches": file_mismatches,
        "unexpected_files": unexpected_files,
        "row_count_mismatches": row_count_mismatches,
        "unexpected_row_counts": unexpected_row_counts,
    }


def verify_generation_manifest(
    manifest_path: str | Path,
    dataset_dir: str | Path,
    config: GenerationManifestConfig,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    source = Path(manifest_path)
    manifest = _load_manifest(source)
    validate_generation_manifest(manifest, repo_root)
    expected = build_generation_manifest(dataset_dir, config, repo_root)
    return _verification_report(manifest, expected, source)


def write_verification_report(
    report: dict[str, Any],
    output_path: str | Path,
) -> str:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return str(destination)
