from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from opensynhr.evaluation import (
    EvaluationArtifactPaths,
    EvaluationArtifacts,
    EvaluationDatasetError,
    SplitArtifactSummary,
    load_evaluation_config,
    materialize_evaluation_dataset,
)

CONFIG_PATH = Path(
    "configs/evaluation/manufacturing_attrition_v1.yaml"
)

FEATURE_SCHEMA = pa.schema(
    [
        pa.field("employment_episode_id", pa.string()),
        pa.field("reference_date", pa.date32()),
        pa.field("available_history_days", pa.int64()),
        pa.field("available_history_months", pa.float64()),
        pa.field("tenure_months", pa.int64()),
        pa.field("overtime_hours_1m", pa.float64()),
        pa.field("overtime_hours_3m", pa.float64()),
        pa.field("overtime_hours_6m", pa.float64()),
        pa.field("absence_days_1m", pa.float64()),
        pa.field("absence_days_3m", pa.float64()),
        pa.field("absence_days_6m", pa.float64()),
        pa.field("shift_rotation_3m", pa.int64()),
        pa.field("months_since_promotion", pa.float64()),
        pa.field("complete_followup_90d", pa.bool_()),
        pa.field("competing_event_90d", pa.bool_()),
        pa.field("proactive_prediction_eligible", pa.bool_()),
        pa.field("voluntary_attrition_90d", pa.int8()),
        pa.field("official_split", pa.string()),
    ]
)


def _row(
    *,
    episode_id: str,
    reference_date: date,
    split: str,
    target: int | None,
) -> dict[str, Any]:
    return {
        "employment_episode_id": episode_id,
        "reference_date": reference_date,
        "available_history_days": 180,
        "available_history_months": 6.0,
        "tenure_months": 12,
        "overtime_hours_1m": 2.0,
        "overtime_hours_3m": 5.0,
        "overtime_hours_6m": 9.0,
        "absence_days_1m": 0.0,
        "absence_days_3m": 1.0,
        "absence_days_6m": 2.0,
        "shift_rotation_3m": 1,
        "months_since_promotion": 4.0,
        "complete_followup_90d": True,
        "competing_event_90d": False,
        "proactive_prediction_eligible": True,
        "voluntary_attrition_90d": target,
        "official_split": split,
    }


def _rows() -> list[dict[str, Any]]:
    return [
        _row(
            episode_id="E-TRAIN",
            reference_date=date(2024, 1, 31),
            split="train",
            target=0,
        ),
        _row(
            episode_id="E-VALIDATION",
            reference_date=date(2024, 2, 29),
            split="validation",
            target=1,
        ),
        _row(
            episode_id="E-EMBARGO",
            reference_date=date(2024, 3, 31),
            split="embargo",
            target=0,
        ),
        _row(
            episode_id="E-TEST",
            reference_date=date(2024, 4, 30),
            split="test",
            target=0,
        ),
        _row(
            episode_id="E-FOLLOWUP",
            reference_date=date(2024, 5, 31),
            split="followup",
            target=None,
        ),
    ]


def _write_feature_artifact(
    tmp_path: Path,
    *,
    rows: list[dict[str, Any]] | None = None,
) -> Path:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()

    table = pa.Table.from_pylist(
        rows or _rows(),
        schema=FEATURE_SCHEMA,
    )

    pq.write_table(
        table,
        dataset_dir / "employee_month_features.parquet",
    )

    return dataset_dir


def _summary(
    split: str,
    *,
    eligible_rows: int,
    positive_rows: int,
) -> SplitArtifactSummary:
    return SplitArtifactSummary(
        split=split,
        total_rows=1,
        unique_episodes=1,
        labeled_rows=1,
        eligible_rows=eligible_rows,
        eligible_unique_episodes=eligible_rows,
        positive_rows=positive_rows,
    )


def _artifacts(
    dataset_dir: Path,
    *,
    eligible_indices: tuple[int, ...] = (0, 1, 3),
) -> EvaluationArtifacts:
    feature_path = (
        dataset_dir
        / "employee_month_features.parquet"
    )

    return EvaluationArtifacts(
        paths=EvaluationArtifactPaths(
            dataset_dir=dataset_dir,
            feature_artifact=feature_path,
            split_artifact=(
                dataset_dir / "official_splits.parquet"
            ),
            manifest_artifact=(
                dataset_dir / "generation_manifest.json"
            ),
            manifest_config=(
                Path("configs/generator/")
                / "generation_manifest_mini.yaml"
            ),
        ),
        manifest_report={"verified": True},
        feature_columns=tuple(
            FEATURE_SCHEMA.names
        ),
        split_columns=(
            "reference_month",
            "split",
            "split_order",
        ),
        eligible_row_indices=eligible_indices,
        split_summaries=(
            _summary(
                "train",
                eligible_rows=1,
                positive_rows=0,
            ),
            _summary(
                "validation",
                eligible_rows=1,
                positive_rows=1,
            ),
            _summary(
                "embargo",
                eligible_rows=0,
                positive_rows=0,
            ),
            _summary(
                "test",
                eligible_rows=1,
                positive_rows=0,
            ),
            _summary(
                "followup",
                eligible_rows=0,
                positive_rows=0,
            ),
        ),
    )


def _materialize(
    dataset_dir: Path,
    artifacts: EvaluationArtifacts | None = None,
):
    config = load_evaluation_config(CONFIG_PATH)

    return materialize_evaluation_dataset(
        config=config,
        artifacts=(
            artifacts
            if artifacts is not None
            else _artifacts(dataset_dir)
        ),
    )


def test_materializes_canonical_supervised_splits(
    tmp_path: Path,
) -> None:
    dataset_dir = _write_feature_artifact(tmp_path)
    bundle = _materialize(dataset_dir)

    assert bundle.feature_names == (
        load_evaluation_config(
            CONFIG_PATH
        ).features.model_features
    )
    assert bundle.total_rows == 3
    assert bundle.train.row_count == 1
    assert bundle.validation.row_count == 1
    assert bundle.test.row_count == 1
    assert bundle.train.source_row_indices == (0,)
    assert bundle.validation.source_row_indices == (1,)
    assert bundle.test.source_row_indices == (3,)
    assert bundle.validation.positive_count == 1
    assert bundle.train.feature_count == 11


def test_materialization_is_deterministic_and_read_only(
    tmp_path: Path,
) -> None:
    dataset_dir = _write_feature_artifact(tmp_path)

    first = _materialize(dataset_dir)
    second = _materialize(dataset_dir)

    np.testing.assert_array_equal(
        first.train.features,
        second.train.features,
    )
    np.testing.assert_array_equal(
        first.validation.targets,
        second.validation.targets,
    )

    assert first.train.features.flags.writeable is False
    assert first.train.targets.flags.writeable is False

    with pytest.raises(ValueError):
        first.train.features[0, 0] = 999.0


def test_rejects_non_increasing_source_indices(
    tmp_path: Path,
) -> None:
    dataset_dir = _write_feature_artifact(tmp_path)
    artifacts = _artifacts(
        dataset_dir,
        eligible_indices=(1, 0, 3),
    )

    with pytest.raises(
        EvaluationDatasetError,
        match="strictly increasing",
    ):
        _materialize(dataset_dir, artifacts)


def test_rejects_out_of_range_source_index(
    tmp_path: Path,
) -> None:
    dataset_dir = _write_feature_artifact(tmp_path)
    artifacts = _artifacts(
        dataset_dir,
        eligible_indices=(0, 1, 99),
    )

    with pytest.raises(
        EvaluationDatasetError,
        match="outside the feature artifact",
    ):
        _materialize(dataset_dir, artifacts)


def test_preserves_null_model_feature_as_nan(
    tmp_path: Path,
) -> None:
    rows = _rows()
    rows[0]["overtime_hours_1m"] = None

    dataset_dir = _write_feature_artifact(
        tmp_path,
        rows=rows,
    )

    bundle = _materialize(dataset_dir)

    feature_index = bundle.feature_names.index(
        "overtime_hours_1m"
    )

    assert np.isnan(
        bundle.train.features[0, feature_index]
    )
    assert bundle.train.features.flags.writeable is False


def test_rejects_non_finite_model_feature(
    tmp_path: Path,
) -> None:
    rows = _rows()
    rows[0]["overtime_hours_1m"] = float("inf")
    dataset_dir = _write_feature_artifact(
        tmp_path,
        rows=rows,
    )

    with pytest.raises(
        EvaluationDatasetError,
        match="contains infinite values",
    ):
        _materialize(dataset_dir)


def test_rejects_non_binary_target(
    tmp_path: Path,
) -> None:
    rows = _rows()
    rows[0]["voluntary_attrition_90d"] = 2
    dataset_dir = _write_feature_artifact(
        tmp_path,
        rows=rows,
    )

    with pytest.raises(
        EvaluationDatasetError,
        match="non-binary values",
    ):
        _materialize(dataset_dir)


def test_rejects_excluded_split_in_eligible_rows(
    tmp_path: Path,
) -> None:
    dataset_dir = _write_feature_artifact(tmp_path)
    original = _artifacts(dataset_dir)

    summaries = tuple(
        replace(
            summary,
            eligible_rows=1,
            eligible_unique_episodes=1,
        )
        if summary.split == "embargo"
        else summary
        for summary in original.split_summaries
    )

    artifacts = replace(
        original,
        eligible_row_indices=(0, 1, 2, 3),
        split_summaries=summaries,
    )

    with pytest.raises(
        EvaluationDatasetError,
        match="excluded or unknown official splits",
    ):
        _materialize(dataset_dir, artifacts)


def test_rejects_artifact_summary_disagreement(
    tmp_path: Path,
) -> None:
    dataset_dir = _write_feature_artifact(tmp_path)
    original = _artifacts(dataset_dir)

    summaries = tuple(
        replace(
            summary,
            eligible_rows=2,
            eligible_unique_episodes=2,
        )
        if summary.split == "train"
        else summary
        for summary in original.split_summaries
    )

    artifacts = replace(
        original,
        split_summaries=summaries,
    )

    with pytest.raises(
        EvaluationDatasetError,
        match="row count disagrees",
    ):
        _materialize(dataset_dir, artifacts)


def test_rejects_artifact_feature_contract_mismatch(
    tmp_path: Path,
) -> None:
    dataset_dir = _write_feature_artifact(tmp_path)
    original = _artifacts(dataset_dir)

    artifacts = replace(
        original,
        feature_columns=(
            original.feature_columns[:-1]
        ),
    )

    with pytest.raises(
        EvaluationDatasetError,
        match="artifact columns do not match",
    ):
        _materialize(dataset_dir, artifacts)
