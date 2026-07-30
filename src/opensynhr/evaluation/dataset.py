"""Materialize deterministic supervised evaluation datasets."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from opensynhr.evaluation.artifacts import (
    EvaluationArtifacts,
    SplitArtifactSummary,
)
from opensynhr.evaluation.config import EvaluationConfig


class EvaluationDatasetError(ValueError):
    """Raised when a materialized evaluation dataset is invalid."""


@dataclass(frozen=True)
class EvaluationSplitDataset:
    """Immutable model-ready data for one official supervised split."""

    split: str
    feature_names: tuple[str, ...]
    features: NDArray[np.float64]
    targets: NDArray[np.int8]
    episode_ids: tuple[str, ...]
    reference_dates: tuple[date, ...]
    source_row_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        feature_matrix = np.asarray(self.features)

        if feature_matrix.ndim != 2:
            raise EvaluationDatasetError(
                "Feature matrix must be two-dimensional"
            )

        if feature_matrix.shape[1] != len(self.feature_names):
            raise EvaluationDatasetError(
                "Feature matrix width does not match "
                "the declared feature names"
            )

        try:
            numeric_features = feature_matrix.astype(
                np.float64,
                copy=True,
            )
        except (TypeError, ValueError) as exc:
            raise EvaluationDatasetError(
                "Feature matrix must contain numeric values"
            ) from exc

        if np.isinf(numeric_features).any():
            raise EvaluationDatasetError(
                "Feature matrix contains infinite values"
            )

        raw_targets = np.asarray(self.targets)

        if raw_targets.ndim != 1:
            raise EvaluationDatasetError(
                "Target vector must be one-dimensional"
            )

        if not np.isin(raw_targets, (0, 1)).all():
            raise EvaluationDatasetError(
                "Target vector must contain only binary values"
            )

        binary_targets = raw_targets.astype(
            np.int8,
            copy=True,
        )

        row_count = numeric_features.shape[0]

        aligned_lengths = {
            row_count,
            binary_targets.shape[0],
            len(self.episode_ids),
            len(self.reference_dates),
            len(self.source_row_indices),
        }

        if len(aligned_lengths) != 1:
            raise EvaluationDatasetError(
                "Features, targets, identifiers, dates, and "
                "source indices must have equal row counts"
            )

        if any(
            not isinstance(value, str) or not value.strip()
            for value in self.episode_ids
        ):
            raise EvaluationDatasetError(
                "Episode identifiers must be non-empty strings"
            )

        if any(
            not isinstance(value, date)
            for value in self.reference_dates
        ):
            raise EvaluationDatasetError(
                "Reference dates must be date values"
            )

        if any(
            not isinstance(value, int)
            for value in self.source_row_indices
        ):
            raise EvaluationDatasetError(
                "Source row indices must be integers"
            )

        if any(
            current >= following
            for current, following in zip(
                self.source_row_indices,
                self.source_row_indices[1:],
                strict=False,
            )
        ):
            raise EvaluationDatasetError(
                "Source row indices must be strictly increasing"
            )

        numeric_features.setflags(write=False)
        binary_targets.setflags(write=False)

        object.__setattr__(
            self,
            "features",
            numeric_features,
        )
        object.__setattr__(
            self,
            "targets",
            binary_targets,
        )

    @property
    def row_count(self) -> int:
        """Return the number of rows in this split."""
        return self.features.shape[0]

    @property
    def feature_count(self) -> int:
        """Return the number of model features."""
        return self.features.shape[1]

    @property
    def positive_count(self) -> int:
        """Return the number of positive targets."""
        return int(np.count_nonzero(self.targets == 1))

    @property
    def negative_count(self) -> int:
        """Return the number of negative targets."""
        return int(np.count_nonzero(self.targets == 0))

    @property
    def positive_rate(self) -> float:
        """Return the positive-target prevalence."""
        if self.row_count == 0:
            return 0.0

        return self.positive_count / self.row_count


@dataclass(frozen=True)
class EvaluationDatasetBundle:
    """Immutable train, validation, and test datasets."""

    feature_names: tuple[str, ...]
    train: EvaluationSplitDataset
    validation: EvaluationSplitDataset
    test: EvaluationSplitDataset

    def __post_init__(self) -> None:
        datasets = (
            self.train,
            self.validation,
            self.test,
        )

        expected_names = (
            "train",
            "validation",
            "test",
        )
        actual_names = tuple(
            dataset.split
            for dataset in datasets
        )

        if actual_names != expected_names:
            raise EvaluationDatasetError(
                "Evaluation dataset bundle must contain "
                "train, validation, and test in canonical order"
            )

        for dataset in datasets:
            if dataset.feature_names != self.feature_names:
                raise EvaluationDatasetError(
                    "All supervised splits must use identical "
                    "feature names and ordering"
                )

    @property
    def splits(
        self,
    ) -> tuple[
        EvaluationSplitDataset,
        EvaluationSplitDataset,
        EvaluationSplitDataset,
    ]:
        """Return supervised datasets in canonical order."""
        return (
            self.train,
            self.validation,
            self.test,
        )

    @property
    def total_rows(self) -> int:
        """Return the total supervised row count."""
        return sum(
            dataset.row_count
            for dataset in self.splits
        )

    def get_split(
        self,
        split_name: str,
    ) -> EvaluationSplitDataset:
        """Return a supervised dataset by its official name."""
        datasets = {
            dataset.split: dataset
            for dataset in self.splits
        }

        try:
            return datasets[split_name]
        except KeyError as exc:
            raise EvaluationDatasetError(
                f"Unknown supervised split: {split_name!r}"
            ) from exc


def _validate_artifact_contract(
    *,
    config: EvaluationConfig,
    artifacts: EvaluationArtifacts,
) -> None:
    expected_columns = (
        config.features.model_features
        + config.features.control_fields
    )
    actual_columns = artifacts.feature_columns

    if (
        len(actual_columns) != len(expected_columns)
        or set(actual_columns) != set(expected_columns)
    ):
        missing = sorted(
            set(expected_columns) - set(actual_columns)
        )
        unexpected = sorted(
            set(actual_columns) - set(expected_columns)
        )

        raise EvaluationDatasetError(
            "Validated artifact columns do not match "
            "the evaluation configuration; "
            f"missing={missing}, unexpected={unexpected}"
        )

    feature_names = config.features.model_features

    if len(feature_names) != len(set(feature_names)):
        raise EvaluationDatasetError(
            "Model feature names must be unique"
        )

    leaked_controls = sorted(
        set(feature_names)
        & set(config.features.control_fields)
    )

    if leaked_controls:
        raise EvaluationDatasetError(
            "Control fields cannot enter the model feature "
            f"matrix: {leaked_controls}"
        )


def _validate_source_indices(
    *,
    indices: tuple[int, ...],
    total_rows: int,
) -> None:
    if any(
        not isinstance(index, int)
        for index in indices
    ):
        raise EvaluationDatasetError(
            "Eligible source row indices must be integers"
        )

    if any(
        index < 0 or index >= total_rows
        for index in indices
    ):
        raise EvaluationDatasetError(
            "Eligible source row index is outside "
            "the feature artifact"
        )

    if any(
        current >= following
        for current, following in itertools.pairwise(indices)
    ):
        raise EvaluationDatasetError(
            "Eligible source row indices must be unique "
            "and strictly increasing"
        )


def _read_materialization_table(
    *,
    config: EvaluationConfig,
    artifacts: EvaluationArtifacts,
) -> pa.Table:
    feature_names = config.features.model_features

    read_columns = (
        feature_names
        + (
            config.columns.episode_id,
            config.columns.reference_date,
            config.columns.target,
            config.columns.official_split,
        )
    )

    parquet = pq.ParquetFile(
        artifacts.paths.feature_artifact
    )
    total_rows = parquet.metadata.num_rows

    if total_rows != artifacts.total_feature_rows:
        raise EvaluationDatasetError(
            "Feature artifact row count disagrees with "
            "the validated artifact summary"
        )

    _validate_source_indices(
        indices=artifacts.eligible_row_indices,
        total_rows=total_rows,
    )

    try:
        table = pq.read_table(
            artifacts.paths.feature_artifact,
            columns=list(read_columns),
        )
    except (OSError, pa.ArrowException) as exc:
        raise EvaluationDatasetError(
            "Unable to read the evaluation feature artifact"
        ) from exc

    selected_indices = pa.array(
        artifacts.eligible_row_indices,
        type=pa.int64(),
    )

    return table.take(selected_indices)


def _feature_matrix(
    *,
    table: pa.Table,
    feature_names: tuple[str, ...],
) -> NDArray[np.float64]:
    feature_columns: list[NDArray[np.float64]] = []

    for feature_name in feature_names:
        column = table[feature_name]

        if not (
            pa.types.is_integer(column.type)
            or pa.types.is_floating(column.type)
        ):
            raise EvaluationDatasetError(
                f"Model feature {feature_name!r} is not numeric"
            )

        try:
            values = np.asarray(
                column.to_pylist(),
                dtype=np.float64,
            )
        except (TypeError, ValueError) as exc:
            raise EvaluationDatasetError(
                f"Model feature {feature_name!r} "
                "cannot be converted to numeric values"
            ) from exc

        if np.isinf(values).any():
            raise EvaluationDatasetError(
                f"Model feature {feature_name!r} "
                "contains infinite values"
            )

        feature_columns.append(values)

    if not feature_columns:
        return np.empty(
            (table.num_rows, 0),
            dtype=np.float64,
        )

    return np.column_stack(feature_columns)


def _target_vector(
    *,
    table: pa.Table,
    target_name: str,
) -> NDArray[np.int8]:
    target_column = table[target_name]

    if target_column.null_count:
        raise EvaluationDatasetError(
            "Materialized target vector contains null values"
        )

    values = target_column.to_pylist()

    if any(
        value not in (0, 1)
        for value in values
    ):
        raise EvaluationDatasetError(
            "Materialized target vector contains "
            "non-binary values"
        )

    return np.asarray(
        values,
        dtype=np.int8,
    )


def _episode_ids(
    *,
    table: pa.Table,
    field_name: str,
) -> tuple[str, ...]:
    values = table[field_name].to_pylist()

    if any(
        not isinstance(value, str) or not value.strip()
        for value in values
    ):
        raise EvaluationDatasetError(
            "Materialized episode identifiers must be "
            "non-empty strings"
        )

    return tuple(values)


def _reference_dates(
    *,
    table: pa.Table,
    field_name: str,
) -> tuple[date, ...]:
    normalized: list[date] = []

    for value in table[field_name].to_pylist():
        if isinstance(value, datetime):
            normalized.append(value.date())
        elif isinstance(value, date):
            normalized.append(value)
        else:
            raise EvaluationDatasetError(
                "Materialized reference dates must be "
                "date or datetime values"
            )

    return tuple(normalized)


def _official_splits(
    *,
    table: pa.Table,
    field_name: str,
    supervised_splits: tuple[str, ...],
) -> tuple[str, ...]:
    values = table[field_name].to_pylist()
    supervised_set = set(supervised_splits)

    invalid_values = sorted(
        {
            value
            for value in values
            if value not in supervised_set
        },
        key=str,
    )

    if invalid_values:
        raise EvaluationDatasetError(
            "Eligible rows contain excluded or unknown "
            f"official splits: {invalid_values}"
        )

    return tuple(values)


def _summary_map(
    artifacts: EvaluationArtifacts,
) -> dict[str, SplitArtifactSummary]:
    summaries: dict[str, SplitArtifactSummary] = {}

    for summary in artifacts.split_summaries:
        if summary.split in summaries:
            raise EvaluationDatasetError(
                "Validated artifact summaries contain "
                f"a duplicate split: {summary.split!r}"
            )

        summaries[summary.split] = summary

    return summaries


def _materialize_split(
    *,
    split_name: str,
    feature_names: tuple[str, ...],
    feature_matrix: NDArray[np.float64],
    target_vector: NDArray[np.int8],
    episode_ids: tuple[str, ...],
    reference_dates: tuple[date, ...],
    source_indices: tuple[int, ...],
    row_splits: tuple[str, ...],
    expected_summary: SplitArtifactSummary,
) -> EvaluationSplitDataset:
    positions = tuple(
        index
        for index, row_split in enumerate(row_splits)
        if row_split == split_name
    )

    split_dataset = EvaluationSplitDataset(
        split=split_name,
        feature_names=feature_names,
        features=feature_matrix[list(positions), :],
        targets=target_vector[list(positions)],
        episode_ids=tuple(
            episode_ids[index]
            for index in positions
        ),
        reference_dates=tuple(
            reference_dates[index]
            for index in positions
        ),
        source_row_indices=tuple(
            source_indices[index]
            for index in positions
        ),
    )

    if split_dataset.row_count != expected_summary.eligible_rows:
        raise EvaluationDatasetError(
            f"Materialized {split_name!r} row count "
            "disagrees with the validated artifact summary"
        )

    if (
        split_dataset.positive_count
        != expected_summary.positive_rows
    ):
        raise EvaluationDatasetError(
            f"Materialized {split_name!r} positive count "
            "disagrees with the validated artifact summary"
        )

    return split_dataset


def materialize_evaluation_dataset(
    *,
    config: EvaluationConfig,
    artifacts: EvaluationArtifacts,
) -> EvaluationDatasetBundle:
    """Materialize deterministic train, validation, and test datasets."""
    _validate_artifact_contract(
        config=config,
        artifacts=artifacts,
    )

    if config.splits.supervised != (
        "train",
        "validation",
        "test",
    ):
        raise EvaluationDatasetError(
            "Supervised splits must use the canonical "
            "train, validation, test order"
        )

    table = _read_materialization_table(
        config=config,
        artifacts=artifacts,
    )

    if table.num_rows != artifacts.eligible_supervised_rows:
        raise EvaluationDatasetError(
            "Selected feature rows disagree with the "
            "validated eligible-row count"
        )

    feature_names = config.features.model_features

    features = _feature_matrix(
        table=table,
        feature_names=feature_names,
    )
    targets = _target_vector(
        table=table,
        target_name=config.columns.target,
    )
    episodes = _episode_ids(
        table=table,
        field_name=config.columns.episode_id,
    )
    dates = _reference_dates(
        table=table,
        field_name=config.columns.reference_date,
    )
    row_splits = _official_splits(
        table=table,
        field_name=config.columns.official_split,
        supervised_splits=config.splits.supervised,
    )

    source_indices = artifacts.eligible_row_indices

    aligned_lengths = {
        features.shape[0],
        targets.shape[0],
        len(episodes),
        len(dates),
        len(row_splits),
        len(source_indices),
    }

    if len(aligned_lengths) != 1:
        raise EvaluationDatasetError(
            "Materialized evaluation fields are not aligned"
        )

    summaries = _summary_map(artifacts)

    missing_summaries = sorted(
        set(config.splits.supervised)
        - set(summaries)
    )

    if missing_summaries:
        raise EvaluationDatasetError(
            "Validated artifact summaries are missing "
            f"supervised splits: {missing_summaries}"
        )

    datasets = tuple(
        _materialize_split(
            split_name=split_name,
            feature_names=feature_names,
            feature_matrix=features,
            target_vector=targets,
            episode_ids=episodes,
            reference_dates=dates,
            source_indices=source_indices,
            row_splits=row_splits,
            expected_summary=summaries[split_name],
        )
        for split_name in config.splits.supervised
    )

    bundle = EvaluationDatasetBundle(
        feature_names=feature_names,
        train=datasets[0],
        validation=datasets[1],
        test=datasets[2],
    )

    if bundle.total_rows != artifacts.eligible_supervised_rows:
        raise EvaluationDatasetError(
            "Materialized supervised total disagrees with "
            "the validated eligible-row count"
        )

    return bundle
