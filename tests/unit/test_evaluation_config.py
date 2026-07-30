from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from opensynhr.evaluation.config import (
    EvaluationConfigError,
    load_evaluation_config,
)

CONFIG_PATH = Path(
    "configs/evaluation/manufacturing_attrition_v1.yaml"
)

EXPECTED_MODEL_FEATURES = (
    "available_history_days",
    "available_history_months",
    "tenure_months",
    "overtime_hours_1m",
    "overtime_hours_3m",
    "overtime_hours_6m",
    "absence_days_1m",
    "absence_days_3m",
    "absence_days_6m",
    "shift_rotation_3m",
    "months_since_promotion",
)


def _load_document() -> dict[str, Any]:
    document = yaml.safe_load(
        CONFIG_PATH.read_text(encoding="utf-8")
    )
    assert isinstance(document, dict)
    return document


def _write_config(
    tmp_path: Path,
    document: Any,
) -> Path:
    path = tmp_path / "evaluation.yaml"
    path.write_text(
        yaml.safe_dump(
            document,
            sort_keys=False,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return path


def test_loads_canonical_evaluation_config() -> None:
    config = load_evaluation_config(CONFIG_PATH)

    assert config.schema_version == "0.1-draft"
    assert config.columns.target == "voluntary_attrition_90d"
    assert config.splits.allowed == (
        "train",
        "validation",
        "embargo",
        "test",
        "followup",
    )
    assert config.splits.supervised == (
        "train",
        "validation",
        "test",
    )
    assert config.splits.excluded == (
        "embargo",
        "followup",
    )
    assert config.features.model_features == (
        EXPECTED_MODEL_FEATURES
    )


def test_rejects_missing_evaluation_config(
    tmp_path: Path,
) -> None:
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(
        FileNotFoundError,
        match="Evaluation configuration not found",
    ):
        load_evaluation_config(missing_path)


def test_rejects_non_mapping_yaml_root(
    tmp_path: Path,
) -> None:
    path = tmp_path / "evaluation.yaml"
    path.write_text(
        "- train\n- test\n",
        encoding="utf-8",
    )

    with pytest.raises(
        EvaluationConfigError,
        match="root must be a mapping",
    ):
        load_evaluation_config(path)


def test_rejects_missing_required_section(
    tmp_path: Path,
) -> None:
    document = _load_document()
    document.pop("features")
    path = _write_config(tmp_path, document)

    with pytest.raises(
        EvaluationConfigError,
        match="Missing required top-level sections",
    ):
        load_evaluation_config(path)


def test_rejects_unknown_official_split(
    tmp_path: Path,
) -> None:
    document = _load_document()
    document["splits"]["allowed"].append("future")
    path = _write_config(tmp_path, document)

    with pytest.raises(
        EvaluationConfigError,
        match="Official split mismatch",
    ):
        load_evaluation_config(path)


def test_rejects_missing_canonical_split(
    tmp_path: Path,
) -> None:
    document = _load_document()
    document["splits"]["allowed"].remove("embargo")
    document["splits"]["excluded"].remove("embargo")
    path = _write_config(tmp_path, document)

    with pytest.raises(
        EvaluationConfigError,
        match="Official split mismatch",
    ):
        load_evaluation_config(path)


def test_rejects_overlapping_split_roles(
    tmp_path: Path,
) -> None:
    document = _load_document()
    document["splits"]["excluded"].append("train")
    path = _write_config(tmp_path, document)

    with pytest.raises(
        EvaluationConfigError,
        match="Supervised and excluded splits overlap",
    ):
        load_evaluation_config(path)


def test_rejects_duplicate_model_features(
    tmp_path: Path,
) -> None:
    document = _load_document()
    document["features"]["numeric"].append(
        "available_history_days"
    )
    path = _write_config(tmp_path, document)

    with pytest.raises(
        EvaluationConfigError,
        match="Duplicate numeric features",
    ):
        load_evaluation_config(path)


def test_rejects_prohibited_model_feature(
    tmp_path: Path,
) -> None:
    document = _load_document()
    document["features"]["numeric"].append(
        "voluntary_attrition_90d"
    )
    path = _write_config(tmp_path, document)

    with pytest.raises(
        EvaluationConfigError,
        match="canonical prohibited fields",
    ):
        load_evaluation_config(path)


def test_rejects_random_row_splitting(
    tmp_path: Path,
) -> None:
    document = _load_document()
    document["splits"]["random_row_split_allowed"] = True
    path = _write_config(tmp_path, document)

    with pytest.raises(
        EvaluationConfigError,
        match="Random row-level splitting is prohibited",
    ):
        load_evaluation_config(path)