"""Load and validate benchmark-evaluation configuration."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from opensynhr.contracts import (
    PROHIBITED_CLEAN_FEATURE_FIELDS,
    OfficialSplit,
)

REQUIRED_TOP_LEVEL_SECTIONS = frozenset(
    {
        "schema_version",
        "benchmark",
        "dataset",
        "columns",
        "split_mapping",
        "splits",
        "eligibility",
        "features",
        "preprocessing",
        "models",
        "metrics",
        "calibration",
        "threshold_selection",
        "temporal_diagnostics",
        "subgroup_diagnostics",
        "explainability",
        "uncertainty",
        "reproducibility",
        "outputs",
        "limitations",
    }
)


class EvaluationConfigError(ValueError):
    """Raised when an evaluation configuration violates its contract."""


@dataclass(frozen=True)
class EvaluationColumns:
    """Canonical columns used by the benchmark evaluation."""

    episode_id: str
    reference_date: str
    target: str
    official_split: str
    complete_followup: str
    competing_event: str
    proactive_eligible: str


@dataclass(frozen=True)
class EvaluationSplits:
    """Official split roles and policies."""

    allowed: tuple[str, ...]
    supervised: tuple[str, ...]
    excluded: tuple[str, ...]
    training: str
    threshold_selection: str
    final_evaluation: str
    random_row_split_allowed: bool


@dataclass(frozen=True)
class EvaluationFeatures:
    """Ordered model, audit, control, and forbidden feature fields."""

    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    identifier_fields: tuple[str, ...]
    temporal_audit_fields: tuple[str, ...]
    label_control_fields: tuple[str, ...]
    forbidden_model_inputs: tuple[str, ...]

    @property
    def model_features(self) -> tuple[str, ...]:
        """Return model features in deterministic configured order."""
        return self.numeric + self.categorical

    @property
    def control_fields(self) -> tuple[str, ...]:
        """Return all non-model identifier, temporal, and label fields."""
        return (
            self.identifier_fields
            + self.temporal_audit_fields
            + self.label_control_fields
        )


@dataclass(frozen=True)
class EvaluationConfig:
    """Validated evaluation configuration required by Phase 2."""

    source_path: Path
    schema_version: str
    columns: EvaluationColumns
    splits: EvaluationSplits
    features: EvaluationFeatures


def _load_yaml(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Evaluation configuration not found: {path}"
        )

    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise EvaluationConfigError(
            f"Invalid evaluation YAML: {path}"
        ) from exc

    if not isinstance(document, Mapping):
        raise EvaluationConfigError(
            "Evaluation configuration root must be a mapping"
        )

    return document


def _validate_top_level(document: Mapping[str, Any]) -> None:
    missing = sorted(REQUIRED_TOP_LEVEL_SECTIONS - set(document))

    if missing:
        raise EvaluationConfigError(
            f"Missing required top-level sections: {missing}"
        )


def _require_mapping(
    document: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any]:
    value = document.get(key)

    if not isinstance(value, Mapping):
        raise EvaluationConfigError(
            f"Configuration section {key!r} must be a mapping"
        )

    return value


def _required_string(
    section: Mapping[str, Any],
    key: str,
) -> str:
    value = section.get(key)

    if not isinstance(value, str) or not value.strip():
        raise EvaluationConfigError(
            f"Configuration field {key!r} must be a non-empty string"
        )

    return value


def _string_tuple(
    section: Mapping[str, Any],
    key: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    value = section.get(key)

    if not isinstance(value, list):
        raise EvaluationConfigError(
            f"Configuration field {key!r} must be a list"
        )

    if not all(isinstance(item, str) and item for item in value):
        raise EvaluationConfigError(
            f"Configuration field {key!r} must contain non-empty strings"
        )

    result = tuple(value)

    if not allow_empty and not result:
        raise EvaluationConfigError(
            f"Configuration field {key!r} must not be empty"
        )

    return result


def _ensure_unique(
    values: tuple[str, ...],
    label: str,
) -> None:
    duplicates = sorted(
        item
        for item, count in Counter(values).items()
        if count > 1
    )

    if duplicates:
        raise EvaluationConfigError(
            f"Duplicate {label}: {duplicates}"
        )


def _validate_columns(
    document: Mapping[str, Any],
) -> EvaluationColumns:
    section = _require_mapping(document, "columns")

    return EvaluationColumns(
        episode_id=_required_string(section, "episode_id"),
        reference_date=_required_string(section, "reference_date"),
        target=_required_string(section, "target"),
        official_split=_required_string(section, "official_split"),
        complete_followup=_required_string(
            section,
            "complete_followup",
        ),
        competing_event=_required_string(
            section,
            "competing_event",
        ),
        proactive_eligible=_required_string(
            section,
            "proactive_eligible",
        ),
    )


def _validate_splits(
    document: Mapping[str, Any],
) -> EvaluationSplits:
    section = _require_mapping(document, "splits")

    allowed = _string_tuple(section, "allowed")
    supervised = _string_tuple(section, "supervised")
    excluded = _string_tuple(section, "excluded")

    _ensure_unique(allowed, "allowed split values")
    _ensure_unique(supervised, "supervised split values")
    _ensure_unique(excluded, "excluded split values")

    allowed_set = set(allowed)
    supervised_set = set(supervised)
    excluded_set = set(excluded)
    canonical_set = {item.value for item in OfficialSplit}

    if allowed_set != canonical_set:
        missing = sorted(canonical_set - allowed_set)
        unknown = sorted(allowed_set - canonical_set)
        raise EvaluationConfigError(
            "Official split mismatch; "
            f"missing={missing}, unknown={unknown}"
        )

    overlap = sorted(supervised_set & excluded_set)

    if overlap:
        raise EvaluationConfigError(
            f"Supervised and excluded splits overlap: {overlap}"
        )

    if supervised_set | excluded_set != allowed_set:
        unassigned = sorted(
            allowed_set - supervised_set - excluded_set
        )
        raise EvaluationConfigError(
            f"Official splits are not fully assigned: {unassigned}"
        )

    training = _required_string(section, "training")
    threshold_selection = _required_string(
        section,
        "threshold_selection",
    )
    final_evaluation = _required_string(
        section,
        "final_evaluation",
    )

    role_assignments = {
        "training": training,
        "threshold_selection": threshold_selection,
        "final_evaluation": final_evaluation,
    }

    for role, split_name in role_assignments.items():
        if split_name not in supervised_set:
            raise EvaluationConfigError(
                f"Split role {role!r} must use a supervised split"
            )

    random_row_split_allowed = section.get(
        "random_row_split_allowed"
    )

    if not isinstance(random_row_split_allowed, bool):
        raise EvaluationConfigError(
            "random_row_split_allowed must be a boolean"
        )

    if random_row_split_allowed:
        raise EvaluationConfigError(
            "Random row-level splitting is prohibited"
        )

    return EvaluationSplits(
        allowed=allowed,
        supervised=supervised,
        excluded=excluded,
        training=training,
        threshold_selection=threshold_selection,
        final_evaluation=final_evaluation,
        random_row_split_allowed=random_row_split_allowed,
    )


def _validate_features(
    document: Mapping[str, Any],
) -> EvaluationFeatures:
    section = _require_mapping(document, "features")

    numeric = _string_tuple(section, "numeric")
    categorical = _string_tuple(
        section,
        "categorical",
        allow_empty=True,
    )
    identifier_fields = _string_tuple(
        section,
        "identifier_fields",
    )
    temporal_audit_fields = _string_tuple(
        section,
        "temporal_audit_fields",
    )
    label_control_fields = _string_tuple(
        section,
        "label_control_fields",
    )
    forbidden_model_inputs = _string_tuple(
        section,
        "forbidden_model_inputs",
    )

    groups = {
        "numeric features": numeric,
        "categorical features": categorical,
        "identifier fields": identifier_fields,
        "temporal audit fields": temporal_audit_fields,
        "label control fields": label_control_fields,
        "forbidden model inputs": forbidden_model_inputs,
    }

    for label, values in groups.items():
        _ensure_unique(values, label)

    model_features = numeric + categorical
    control_fields = (
        identifier_fields
        + temporal_audit_fields
        + label_control_fields
    )

    _ensure_unique(model_features, "model features")
    _ensure_unique(control_fields, "control fields")

    model_set = set(model_features)
    control_set = set(control_fields)
    forbidden_set = set(forbidden_model_inputs)
    canonical_prohibited = set(
        PROHIBITED_CLEAN_FEATURE_FIELDS
    )

    if not model_features:
        raise EvaluationConfigError(
            "At least one model feature must be configured"
        )

    canonical_overlap = sorted(
        model_set & canonical_prohibited
    )

    if canonical_overlap:
        raise EvaluationConfigError(
            "Model features contain canonical prohibited fields: "
            f"{canonical_overlap}"
        )

    forbidden_overlap = sorted(model_set & forbidden_set)

    if forbidden_overlap:
        raise EvaluationConfigError(
            "Model features overlap forbidden inputs: "
            f"{forbidden_overlap}"
        )

    control_overlap = sorted(model_set & control_set)

    if control_overlap:
        raise EvaluationConfigError(
            "Model features overlap control fields: "
            f"{control_overlap}"
        )

    return EvaluationFeatures(
        numeric=numeric,
        categorical=categorical,
        identifier_fields=identifier_fields,
        temporal_audit_fields=temporal_audit_fields,
        label_control_fields=label_control_fields,
        forbidden_model_inputs=forbidden_model_inputs,
    )


def _validate_column_alignment(
    columns: EvaluationColumns,
    features: EvaluationFeatures,
) -> None:
    identifiers = set(features.identifier_fields)
    temporal_fields = set(features.temporal_audit_fields)
    label_fields = set(features.label_control_fields)
    forbidden_fields = set(features.forbidden_model_inputs)

    expected_identifiers = {columns.episode_id}
    expected_temporal = {
        columns.reference_date,
        columns.official_split,
    }
    expected_label_fields = {
        columns.target,
        columns.complete_followup,
        columns.competing_event,
        columns.proactive_eligible,
    }
    required_forbidden = (
        expected_identifiers
        | expected_temporal
        | expected_label_fields
    )

    if not expected_identifiers <= identifiers:
        raise EvaluationConfigError(
            "Episode identifier is missing from identifier_fields"
        )

    if not expected_temporal <= temporal_fields:
        raise EvaluationConfigError(
            "Reference or split field is missing from "
            "temporal_audit_fields"
        )

    if not expected_label_fields <= label_fields:
        raise EvaluationConfigError(
            "Target or eligibility field is missing from "
            "label_control_fields"
        )

    if not required_forbidden <= forbidden_fields:
        missing = sorted(required_forbidden - forbidden_fields)
        raise EvaluationConfigError(
            "Control fields are missing from forbidden_model_inputs: "
            f"{missing}"
        )


def load_evaluation_config(
    path: str | Path,
) -> EvaluationConfig:
    """Load and semantically validate an evaluation YAML file."""
    source_path = Path(path)
    document = _load_yaml(source_path)

    _validate_top_level(document)

    schema_version = _required_string(
        document,
        "schema_version",
    )
    columns = _validate_columns(document)
    splits = _validate_splits(document)
    features = _validate_features(document)

    _validate_column_alignment(columns, features)

    return EvaluationConfig(
        source_path=source_path,
        schema_version=schema_version,
        columns=columns,
        splits=splits,
        features=features,
    )