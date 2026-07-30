from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from opensynhr.evaluation import (
    EvaluationArtifactError,
    EvaluationArtifacts,
    load_evaluation_artifacts,
    load_evaluation_config,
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

SPLIT_SCHEMA = pa.schema(
    [
        pa.field("reference_month", pa.string()),
        pa.field("split", pa.string()),
        pa.field("split_order", pa.int64()),
    ]
)


def _feature_row(
    *,
    episode_id: str,
    reference_date: date,
    split: str,
    target: int | None,
    complete_followup: bool = True,
    competing_event: bool = False,
    proactive_eligible: bool = True,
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
        "complete_followup_90d": complete_followup,
        "competing_event_90d": competing_event,
        "proactive_prediction_eligible": proactive_eligible,
        "voluntary_attrition_90d": target,
        "official_split": split,
    }


def _feature_rows() -> list[dict[str, Any]]:
    return [
        _feature_row(
            episode_id="E-TRAIN",
            reference_date=date(2024, 1, 31),
            split="train",
            target=0,
        ),
        _feature_row(
            episode_id="E-VALIDATION",
            reference_date=date(2024, 2, 29),
            split="validation",
            target=1,
        ),
        _feature_row(
            episode_id="E-EMBARGO",
            reference_date=date(2024, 3, 31),
            split="embargo",
            target=0,
        ),
        _feature_row(
            episode_id="E-TEST-INCOMPLETE",
            reference_date=date(2024, 4, 30),
            split="test",
            target=None,
            complete_followup=False,
        ),
        _feature_row(
            episode_id="E-TEST-COMPETING",
            reference_date=date(2024, 4, 30),
            split="test",
            target=None,
            competing_event=True,
        ),
        _feature_row(
            episode_id="E-FOLLOWUP",
            reference_date=date(2024, 5, 31),
            split="followup",
            target=None,
            complete_followup=False,
        ),
    ]


def _split_rows() -> list[dict[str, Any]]:
    return [
        {
            "reference_month": "2024-01",
            "split": "train",
            "split_order": 1,
        },
        {
            "reference_month": "2024-02",
            "split": "validation",
            "split_order": 2,
        },
        {
            "reference_month": "2024-03",
            "split": "embargo",
            "split_order": 3,
        },
        {
            "reference_month": "2024-04",
            "split": "test",
            "split_order": 4,
        },
        {
            "reference_month": "2024-05",
            "split": "followup",
            "split_order": 5,
        },
    ]


def _write_dataset(
    tmp_path: Path,
    *,
    feature_rows: list[dict[str, Any]] | None = None,
    split_rows: list[dict[str, Any]] | None = None,
) -> Path:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()

    feature_table = pa.Table.from_pylist(
        feature_rows or _feature_rows(),
        schema=FEATURE_SCHEMA,
    )
    split_table = pa.Table.from_pylist(
        split_rows or _split_rows(),
        schema=SPLIT_SCHEMA,
    )

    pq.write_table(
        feature_table,
        dataset_dir / "employee_month_features.parquet",
    )
    pq.write_table(
        split_table,
        dataset_dir / "official_splits.parquet",
    )

    (
        dataset_dir / "generation_manifest.json"
    ).write_text(
        "{}\n",
        encoding="utf-8",
    )

    return dataset_dir


def _verified_report(
    *_args: object,
    **_kwargs: object,
) -> dict[str, Any]:
    return {
        "verified": True,
        "schema_valid": True,
        "metadata_match": True,
        "config_sha256_match": True,
        "file_sha256_match": True,
        "row_counts_match": True,
    }


def _manifest_config_loader(
    _path: str | Path,
) -> object:
    return object()


def _load(
    dataset_dir: Path,
    *,
    verifier: Callable[..., dict[str, Any]] = _verified_report,
) -> EvaluationArtifacts:
    config = load_evaluation_config(CONFIG_PATH)

    return load_evaluation_artifacts(
        config=config,
        dataset_dir=dataset_dir,
        repo_root=Path("."),
        manifest_config_loader=_manifest_config_loader,
        manifest_verifier=verifier,
    )


def test_loads_and_summarizes_valid_artifacts(
    tmp_path: Path,
) -> None:
    artifacts = _load(_write_dataset(tmp_path))

    assert artifacts.total_feature_rows == 6
    assert artifacts.eligible_supervised_rows == 2
    assert artifacts.eligible_row_indices == (0, 1)

    summaries = {
        summary.split: summary
        for summary in artifacts.split_summaries
    }

    assert summaries["train"].eligible_rows == 1
    assert summaries["validation"].eligible_rows == 1
    assert summaries["validation"].positive_rows == 1
    assert summaries["embargo"].eligible_rows == 0
    assert summaries["test"].eligible_rows == 0
    assert summaries["followup"].eligible_rows == 0


def test_selection_is_deterministic(
    tmp_path: Path,
) -> None:
    dataset_dir = _write_dataset(tmp_path)

    first = _load(dataset_dir)
    second = _load(dataset_dir)

    assert first.eligible_row_indices == (
        second.eligible_row_indices
    )
    assert first.split_summaries == second.split_summaries


def test_rejects_missing_artifact_directory(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        FileNotFoundError,
        match="artifact directory not found",
    ):
        _load(tmp_path / "missing")


def test_rejects_missing_required_artifact(
    tmp_path: Path,
) -> None:
    dataset_dir = _write_dataset(tmp_path)
    (
        dataset_dir / "official_splits.parquet"
    ).unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Required split artifact not found",
    ):
        _load(dataset_dir)


def test_rejects_unverified_manifest(
    tmp_path: Path,
) -> None:
    dataset_dir = _write_dataset(tmp_path)

    def unverified_report(
        *_args: object,
        **_kwargs: object,
    ) -> dict[str, Any]:
        return {
            "verified": False,
            "schema_valid": True,
            "metadata_match": True,
            "config_sha256_match": True,
            "file_sha256_match": False,
            "row_counts_match": True,
        }

    with pytest.raises(
        EvaluationArtifactError,
        match="manifest verification failed",
    ):
        _load(
            dataset_dir,
            verifier=unverified_report,
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "unexpected",
    ],
)
def test_rejects_feature_column_mismatch(
    tmp_path: Path,
    mutation: str,
) -> None:
    dataset_dir = _write_dataset(tmp_path)
    path = dataset_dir / "employee_month_features.parquet"
    table = pq.read_table(path)

    if mutation == "missing":
        selected = [
            name
            for name in table.column_names
            if name != "months_since_promotion"
        ]
        table = table.select(selected)
    else:
        table = table.append_column(
            "unexpected_feature",
            pa.array([1] * table.num_rows),
        )

    pq.write_table(table, path)

    with pytest.raises(
        EvaluationArtifactError,
        match="Employee-month feature artifact column mismatch",
    ):
        _load(dataset_dir)


def test_rejects_duplicate_split_month(
    tmp_path: Path,
) -> None:
    split_rows = _split_rows()
    split_rows.append(
        {
            "reference_month": "2024-01",
            "split": "train",
            "split_order": 6,
        }
    )

    dataset_dir = _write_dataset(
        tmp_path,
        split_rows=split_rows,
    )

    with pytest.raises(
        EvaluationArtifactError,
        match="duplicate months",
    ):
        _load(dataset_dir)


def test_rejects_unknown_split_value(
    tmp_path: Path,
) -> None:
    split_rows = _split_rows()
    split_rows[2]["split"] = "future"

    dataset_dir = _write_dataset(
        tmp_path,
        split_rows=split_rows,
    )

    with pytest.raises(
        EvaluationArtifactError,
        match="unknown split",
    ):
        _load(dataset_dir)


def test_rejects_feature_split_disagreement(
    tmp_path: Path,
) -> None:
    feature_rows = _feature_rows()
    feature_rows[0]["official_split"] = "test"

    dataset_dir = _write_dataset(
        tmp_path,
        feature_rows=feature_rows,
    )

    with pytest.raises(
        EvaluationArtifactError,
        match="official_split disagrees",
    ):
        _load(dataset_dir)