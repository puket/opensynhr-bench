"""Load and validate benchmark evaluation artifacts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

from opensynhr.contracts import OfficialSplit
from opensynhr.evaluation.config import EvaluationConfig
from opensynhr.generator.manifest import (
    load_generation_manifest_config,
    verify_generation_manifest,
)

ManifestConfigLoader = Callable[[str | Path], Any]
ManifestVerifier = Callable[..., Mapping[str, Any]]


class EvaluationArtifactError(ValueError):
    """Raised when evaluation artifacts violate their contract."""


@dataclass(frozen=True)
class EvaluationArtifactPaths:
    """Resolved paths used during artifact validation."""

    dataset_dir: Path
    feature_artifact: Path
    split_artifact: Path
    manifest_artifact: Path
    manifest_config: Path


@dataclass(frozen=True)
class SplitArtifactSummary:
    """Deterministic summary for one official temporal split."""

    split: str
    total_rows: int
    unique_episodes: int
    labeled_rows: int
    eligible_rows: int
    eligible_unique_episodes: int
    positive_rows: int


@dataclass(frozen=True)
class EvaluationArtifacts:
    """Validated artifacts and deterministic eligibility outputs."""

    paths: EvaluationArtifactPaths
    manifest_report: Mapping[str, Any]
    feature_columns: tuple[str, ...]
    split_columns: tuple[str, ...]
    eligible_row_indices: tuple[int, ...]
    split_summaries: tuple[SplitArtifactSummary, ...]

    @property
    def total_feature_rows(self) -> int:
        """Return the total number of feature-mart rows."""
        return sum(
            summary.total_rows
            for summary in self.split_summaries
        )

    @property
    def eligible_supervised_rows(self) -> int:
        """Return the number of eligible supervised rows."""
        return len(self.eligible_row_indices)


@dataclass(frozen=True)
class _DatasetConfig:
    feature_artifact: str
    split_artifact: str
    manifest_artifact: str
    manifest_config: str
    require_verified_manifest: bool


@dataclass(frozen=True)
class _SplitMappingConfig:
    reference_month: str
    split: str
    split_order: str
    reference_month_format: str


@dataclass(frozen=True)
class _EligibilityConfig:
    require_true: tuple[str, ...]
    require_false: tuple[str, ...]
    require_non_null: tuple[str, ...]


def _load_yaml_mapping(
    path: Path,
) -> Mapping[str, Any]:
    try:
        document = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        raise
    except yaml.YAMLError as exc:
        raise EvaluationArtifactError(
            f"Invalid evaluation YAML: {path}"
        ) from exc

    if not isinstance(document, Mapping):
        raise EvaluationArtifactError(
            "Evaluation configuration root must be a mapping"
        )

    return document


def _required_mapping(
    document: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any]:
    value = document.get(key)

    if not isinstance(value, Mapping):
        raise EvaluationArtifactError(
            f"Configuration section {key!r} must be a mapping"
        )

    return value


def _required_string(
    section: Mapping[str, Any],
    key: str,
) -> str:
    value = section.get(key)

    if not isinstance(value, str) or not value.strip():
        raise EvaluationArtifactError(
            f"Configuration field {key!r} must be "
            "a non-empty string"
        )

    return value


def _required_bool(
    section: Mapping[str, Any],
    key: str,
) -> bool:
    value = section.get(key)

    if not isinstance(value, bool):
        raise EvaluationArtifactError(
            f"Configuration field {key!r} must be a boolean"
        )

    return value


def _string_tuple(
    section: Mapping[str, Any],
    key: str,
) -> tuple[str, ...]:
    value = section.get(key)

    if not isinstance(value, list):
        raise EvaluationArtifactError(
            f"Configuration field {key!r} must be a list"
        )

    if not all(
        isinstance(item, str) and item.strip()
        for item in value
    ):
        raise EvaluationArtifactError(
            f"Configuration field {key!r} must contain "
            "non-empty strings"
        )

    result = tuple(value)

    duplicates = sorted(
        item
        for item, count in Counter(result).items()
        if count > 1
    )

    if duplicates:
        raise EvaluationArtifactError(
            f"Configuration field {key!r} contains "
            f"duplicates: {duplicates}"
        )

    return result


def _load_runtime_sections(
    config: EvaluationConfig,
) -> tuple[
    _DatasetConfig,
    _SplitMappingConfig,
    _EligibilityConfig,
]:
    document = _load_yaml_mapping(config.source_path)

    dataset_section = _required_mapping(
        document,
        "dataset",
    )
    split_section = _required_mapping(
        document,
        "split_mapping",
    )
    eligibility_section = _required_mapping(
        document,
        "eligibility",
    )

    dataset_config = _DatasetConfig(
        feature_artifact=_required_string(
            dataset_section,
            "feature_artifact",
        ),
        split_artifact=_required_string(
            dataset_section,
            "split_artifact",
        ),
        manifest_artifact=_required_string(
            dataset_section,
            "manifest_artifact",
        ),
        manifest_config=_required_string(
            dataset_section,
            "manifest_config",
        ),
        require_verified_manifest=_required_bool(
            dataset_section,
            "require_verified_manifest",
        ),
    )

    split_mapping = _SplitMappingConfig(
        reference_month=_required_string(
            split_section,
            "reference_month",
        ),
        split=_required_string(
            split_section,
            "split",
        ),
        split_order=_required_string(
            split_section,
            "split_order",
        ),
        reference_month_format=_required_string(
            split_section,
            "reference_month_format",
        ),
    )

    eligibility = _EligibilityConfig(
        require_true=_string_tuple(
            eligibility_section,
            "require_true",
        ),
        require_false=_string_tuple(
            eligibility_section,
            "require_false",
        ),
        require_non_null=_string_tuple(
            eligibility_section,
            "require_non_null",
        ),
    )

    return dataset_config, split_mapping, eligibility


def _resolve_paths(
    *,
    dataset_dir: Path,
    repo_root: Path,
    dataset_config: _DatasetConfig,
) -> EvaluationArtifactPaths:
    resolved_dataset_dir = dataset_dir.resolve()
    resolved_repo_root = repo_root.resolve()

    if not resolved_dataset_dir.is_dir():
        raise FileNotFoundError(
            "Evaluation artifact directory not found: "
            f"{resolved_dataset_dir}"
        )

    paths = EvaluationArtifactPaths(
        dataset_dir=resolved_dataset_dir,
        feature_artifact=(
            resolved_dataset_dir
            / dataset_config.feature_artifact
        ),
        split_artifact=(
            resolved_dataset_dir
            / dataset_config.split_artifact
        ),
        manifest_artifact=(
            resolved_dataset_dir
            / dataset_config.manifest_artifact
        ),
        manifest_config=(
            resolved_repo_root
            / dataset_config.manifest_config
        ),
    )

    required_paths = {
        "feature artifact": paths.feature_artifact,
        "split artifact": paths.split_artifact,
        "generation manifest": paths.manifest_artifact,
        "generation manifest configuration": (
            paths.manifest_config
        ),
    }

    for label, path in required_paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Required {label} not found: {path}"
            )

    return paths


def _verify_manifest(
    *,
    paths: EvaluationArtifactPaths,
    repo_root: Path,
    require_verified: bool,
    manifest_config_loader: ManifestConfigLoader,
    manifest_verifier: ManifestVerifier,
) -> Mapping[str, Any]:
    manifest_config = manifest_config_loader(
        paths.manifest_config
    )

    report = manifest_verifier(
        paths.manifest_artifact,
        paths.dataset_dir,
        manifest_config,
        repo_root.resolve(),
    )

    if not isinstance(report, Mapping):
        raise EvaluationArtifactError(
            "Generation-manifest verifier must return a mapping"
        )

    report_copy = dict(report)

    if (
        require_verified
        and report_copy.get("verified") is not True
    ):
        failed_checks = sorted(
            key
            for key, value in report_copy.items()
            if (
                key.endswith("_match")
                or key == "schema_valid"
            )
            and value is False
        )

        raise EvaluationArtifactError(
            "Generation manifest verification failed; "
            f"failed_checks={failed_checks}"
        )

    return report_copy


def _validate_exact_columns(
    *,
    actual: tuple[str, ...],
    expected: tuple[str, ...],
    artifact_label: str,
) -> None:
    actual_set = set(actual)
    expected_set = set(expected)

    missing = sorted(expected_set - actual_set)
    unexpected = sorted(actual_set - expected_set)

    if missing or unexpected:
        raise EvaluationArtifactError(
            f"{artifact_label} column mismatch; "
            f"missing={missing}, unexpected={unexpected}"
        )


def _reference_month(
    value: object,
    format_string: str,
) -> str:
    if isinstance(value, datetime):
        date_value = value.date()
    elif isinstance(value, date):
        date_value = value
    else:
        raise EvaluationArtifactError(
            "Feature reference date must be a date value"
        )

    return date_value.strftime(format_string)


def _load_split_mapping(
    *,
    split_path: Path,
    mapping: _SplitMappingConfig,
    allowed_splits: tuple[str, ...],
) -> tuple[dict[str, str], tuple[str, ...]]:
    parquet = pq.ParquetFile(split_path)
    actual_columns = tuple(
        parquet.schema_arrow.names
    )

    expected_columns = (
        mapping.reference_month,
        mapping.split,
        mapping.split_order,
    )

    _validate_exact_columns(
        actual=actual_columns,
        expected=expected_columns,
        artifact_label="Official split artifact",
    )

    table = pq.read_table(
        split_path,
        columns=list(expected_columns),
    )

    months = table[
        mapping.reference_month
    ].to_pylist()
    splits = table[mapping.split].to_pylist()
    orders = table[
        mapping.split_order
    ].to_pylist()

    canonical_splits = {
        item.value
        for item in OfficialSplit
    }
    configured_splits = set(allowed_splits)

    if configured_splits != canonical_splits:
        raise EvaluationArtifactError(
            "Configured allowed splits do not match "
            "the canonical split contract"
        )

    rows: list[tuple[str, str, int]] = []

    for month, split_name, order in zip(
        months,
        splits,
        orders,
        strict=True,
    ):
        if (
            not isinstance(month, str)
            or not month.strip()
        ):
            raise EvaluationArtifactError(
                "Official reference months must be "
                "non-empty strings"
            )

        if not isinstance(split_name, str):
            raise EvaluationArtifactError(
                "Official split values must be strings"
            )

        if split_name not in canonical_splits:
            raise EvaluationArtifactError(
                "Official split mapping contains unknown split: "
                f"{split_name!r}"
            )

        if not isinstance(order, int):
            raise EvaluationArtifactError(
                "Official split_order values must be integers"
            )

        rows.append((month, split_name, order))

    duplicate_months = sorted(
        month
        for month, count in Counter(
            row[0] for row in rows
        ).items()
        if count > 1
    )

    if duplicate_months:
        raise EvaluationArtifactError(
            "Official split mapping contains duplicate months: "
            f"{duplicate_months}"
        )

    duplicate_orders = sorted(
        order
        for order, count in Counter(
            row[2] for row in rows
        ).items()
        if count > 1
    )

    if duplicate_orders:
        raise EvaluationArtifactError(
            "Official split mapping contains duplicate "
            f"split_order values: {duplicate_orders}"
        )

    split_mapping = {
        month: split_name
        for month, split_name, _order in rows
    }

    observed_splits = set(split_mapping.values())

    if observed_splits != canonical_splits:
        missing = sorted(
            canonical_splits - observed_splits
        )

        raise EvaluationArtifactError(
            "Official split mapping does not contain all "
            f"canonical split values; missing={missing}"
        )

    return split_mapping, actual_columns


def _validate_boolean_values(
    *,
    field_name: str,
    values: list[object],
) -> None:
    invalid_indices = [
        index
        for index, value in enumerate(values)
        if not isinstance(value, bool)
    ]

    if invalid_indices:
        raise EvaluationArtifactError(
            f"Field {field_name!r} must contain "
            "only boolean values"
        )


def _summarize_feature_rows(
    *,
    config: EvaluationConfig,
    eligibility: _EligibilityConfig,
    split_mapping: Mapping[str, str],
    feature_path: Path,
    reference_month_format: str,
) -> tuple[
    tuple[str, ...],
    tuple[int, ...],
    tuple[SplitArtifactSummary, ...],
]:
    parquet = pq.ParquetFile(feature_path)
    actual_columns = tuple(
        parquet.schema_arrow.names
    )

    expected_columns = (
        config.features.model_features
        + config.features.control_fields
    )

    _validate_exact_columns(
        actual=actual_columns,
        expected=expected_columns,
        artifact_label="Employee-month feature artifact",
    )

    control_columns = (
        config.columns.episode_id,
        config.columns.reference_date,
        config.columns.target,
        config.columns.official_split,
        config.columns.complete_followup,
        config.columns.competing_event,
        config.columns.proactive_eligible,
    )

    eligibility_fields = (
        eligibility.require_true
        + eligibility.require_false
        + eligibility.require_non_null
    )

    unknown_fields = sorted(
        set(eligibility_fields)
        - set(actual_columns)
    )

    if unknown_fields:
        raise EvaluationArtifactError(
            "Eligibility configuration references unknown "
            f"fields: {unknown_fields}"
        )

    read_columns = tuple(
        dict.fromkeys(
            control_columns + eligibility_fields
        )
    )

    table = pq.read_table(
        feature_path,
        columns=list(read_columns),
    )

    columns = {
        name: table[name].to_pylist()
        for name in read_columns
    }

    for field_name in (
        *eligibility.require_true,
        *eligibility.require_false,
    ):
        _validate_boolean_values(
            field_name=field_name,
            values=columns[field_name],
        )

    target_values = columns[
        config.columns.target
    ]

    invalid_targets = sorted(
        {
            value
            for value in target_values
            if value not in (None, 0, 1)
        }
    )

    if invalid_targets:
        raise EvaluationArtifactError(
            "Target field contains values outside "
            f"{{0, 1, null}}: {invalid_targets}"
        )

    canonical_splits = {
        item.value
        for item in OfficialSplit
    }
    supervised_splits = set(
        config.splits.supervised
    )

    total_rows = {
        split_name: 0
        for split_name in config.splits.allowed
    }
    labeled_rows = {
        split_name: 0
        for split_name in config.splits.allowed
    }
    eligible_rows = {
        split_name: 0
        for split_name in config.splits.allowed
    }
    positive_rows = {
        split_name: 0
        for split_name in config.splits.allowed
    }
    episodes = {
        split_name: set()
        for split_name in config.splits.allowed
    }
    eligible_episodes = {
        split_name: set()
        for split_name in config.splits.allowed
    }

    eligible_indices: list[int] = []

    for index in range(table.num_rows):
        episode_id = columns[
            config.columns.episode_id
        ][index]
        reference_date = columns[
            config.columns.reference_date
        ][index]
        actual_split = columns[
            config.columns.official_split
        ][index]
        target_value = columns[
            config.columns.target
        ][index]

        if (
            not isinstance(episode_id, str)
            or not episode_id.strip()
        ):
            raise EvaluationArtifactError(
                "Employment episode identifiers must be "
                "non-empty strings"
            )

        if actual_split not in canonical_splits:
            raise EvaluationArtifactError(
                "Feature artifact contains unknown "
                f"official split: {actual_split!r}"
            )

        month = _reference_month(
            reference_date,
            reference_month_format,
        )
        expected_split = split_mapping.get(month)

        if expected_split is None:
            raise EvaluationArtifactError(
                "Feature row reference month is missing "
                f"from official split mapping: {month}"
            )

        if actual_split != expected_split:
            raise EvaluationArtifactError(
                "Feature official_split disagrees with "
                "the official month mapping; "
                f"row={index}, month={month}, "
                f"actual={actual_split!r}, "
                f"expected={expected_split!r}"
            )

        total_rows[actual_split] += 1
        episodes[actual_split].add(episode_id)

        if target_value is not None:
            labeled_rows[actual_split] += 1

        is_eligible = (
            actual_split in supervised_splits
            and all(
                columns[field_name][index] is True
                for field_name in eligibility.require_true
            )
            and all(
                columns[field_name][index] is False
                for field_name in eligibility.require_false
            )
            and all(
                columns[field_name][index] is not None
                for field_name
                in eligibility.require_non_null
            )
        )

        if not is_eligible:
            continue

        eligible_indices.append(index)
        eligible_rows[actual_split] += 1
        eligible_episodes[actual_split].add(
            episode_id
        )

        if target_value == 1:
            positive_rows[actual_split] += 1

    summaries = tuple(
        SplitArtifactSummary(
            split=split_name,
            total_rows=total_rows[split_name],
            unique_episodes=len(
                episodes[split_name]
            ),
            labeled_rows=labeled_rows[split_name],
            eligible_rows=eligible_rows[split_name],
            eligible_unique_episodes=len(
                eligible_episodes[split_name]
            ),
            positive_rows=positive_rows[split_name],
        )
        for split_name in config.splits.allowed
    )

    return (
        actual_columns,
        tuple(eligible_indices),
        summaries,
    )


def load_evaluation_artifacts(
    *,
    config: EvaluationConfig,
    dataset_dir: str | Path,
    repo_root: str | Path,
    manifest_config_loader: ManifestConfigLoader = (
        load_generation_manifest_config
    ),
    manifest_verifier: ManifestVerifier = (
        verify_generation_manifest
    ),
) -> EvaluationArtifacts:
    """Load and validate artifacts for supervised evaluation."""
    (
        dataset_config,
        split_config,
        eligibility,
    ) = _load_runtime_sections(config)

    dataset_path = Path(dataset_dir)
    repository_path = Path(repo_root)

    paths = _resolve_paths(
        dataset_dir=dataset_path,
        repo_root=repository_path,
        dataset_config=dataset_config,
    )

    manifest_report = _verify_manifest(
        paths=paths,
        repo_root=repository_path,
        require_verified=(
            dataset_config.require_verified_manifest
        ),
        manifest_config_loader=manifest_config_loader,
        manifest_verifier=manifest_verifier,
    )

    split_mapping, split_columns = (
        _load_split_mapping(
            split_path=paths.split_artifact,
            mapping=split_config,
            allowed_splits=config.splits.allowed,
        )
    )

    (
        feature_columns,
        eligible_row_indices,
        split_summaries,
    ) = _summarize_feature_rows(
        config=config,
        eligibility=eligibility,
        split_mapping=split_mapping,
        feature_path=paths.feature_artifact,
        reference_month_format=(
            split_config.reference_month_format
        ),
    )

    return EvaluationArtifacts(
        paths=paths,
        manifest_report=manifest_report,
        feature_columns=feature_columns,
        split_columns=split_columns,
        eligible_row_indices=eligible_row_indices,
        split_summaries=split_summaries,
    )