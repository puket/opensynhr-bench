"""Deterministic monthly temporal evaluation diagnostics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from opensynhr.evaluation.calibration import (
    EvaluationCalibrationConfig,
    ExpectedCalibrationErrorResult,
    calculate_expected_calibration_error,
)
from opensynhr.evaluation.config import EvaluationConfig
from opensynhr.evaluation.dataset import EvaluationSplitDataset
from opensynhr.evaluation.metrics import (
    EvaluationMetricsConfig,
    MetricValue,
    SelectedThreshold,
    ThresholdMetricResult,
    calculate_probability_metrics,
    calculate_threshold_metrics,
    evaluate_baseline_model_scores,
)
from opensynhr.evaluation.models import BaselineModelScores

_REFERENCE_MONTH = "reference_month"


class EvaluationTemporalError(ValueError):
    """Raised when temporal diagnostics violate their contract."""


@dataclass(frozen=True)
class EvaluationTemporalConfig:
    """Configured temporal-diagnostic contract."""

    enabled: bool
    grouping: str
    final_evaluation_split: str
    minimum_rows_per_period: int
    minimum_positive_rows_per_period: int
    report_prevalence: bool
    report_missingness: bool
    report_metrics_by_period: bool

    def __post_init__(self) -> None:
        if self.grouping != _REFERENCE_MONTH:
            raise EvaluationTemporalError(
                "Only reference_month temporal grouping is supported"
            )

        if not self.final_evaluation_split.strip():
            raise EvaluationTemporalError(
                "Final evaluation split must be non-empty"
            )

        if self.minimum_rows_per_period <= 0:
            raise EvaluationTemporalError(
                "Minimum rows per period must be positive"
            )

        if self.minimum_positive_rows_per_period < 0:
            raise EvaluationTemporalError(
                "Minimum positive rows per period "
                "cannot be negative"
            )


@dataclass(frozen=True)
class FeatureMissingnessDiagnostic:
    """Pre-imputation missingness for one feature and period."""

    feature_name: str
    missing_row_count: int
    observed_row_count: int
    missing_rate: float

    def __post_init__(self) -> None:
        if not self.feature_name.strip():
            raise EvaluationTemporalError(
                "Feature name must be non-empty"
            )

        if self.missing_row_count < 0:
            raise EvaluationTemporalError(
                "Missing row count cannot be negative"
            )

        if self.observed_row_count < 0:
            raise EvaluationTemporalError(
                "Observed row count cannot be negative"
            )

        if (
            not np.isfinite(self.missing_rate)
            or self.missing_rate < 0.0
            or self.missing_rate > 1.0
        ):
            raise EvaluationTemporalError(
                "Missing rate must be finite and within [0, 1]"
            )

        total = (
            self.missing_row_count
            + self.observed_row_count
        )

        if total == 0:
            raise EvaluationTemporalError(
                "Missingness diagnostic cannot describe "
                "an empty period"
            )

        expected_rate = self.missing_row_count / total

        if not np.isclose(
            self.missing_rate,
            expected_rate,
            rtol=0.0,
            atol=1e-15,
        ):
            raise EvaluationTemporalError(
                "Missing rate does not reconcile with counts"
            )


@dataclass(frozen=True)
class TemporalPeriodDatasetDiagnostic:
    """Dataset support, prevalence, and missingness for one month."""

    period: str
    row_count: int
    positive_count: int
    negative_count: int
    positive_prevalence: float | None
    meets_minimum_rows: bool
    meets_minimum_positive_rows: bool
    metrics_reportable: bool
    unavailability_reason: str | None
    missingness: tuple[FeatureMissingnessDiagnostic, ...]

    def __post_init__(self) -> None:
        if len(self.period) != 7 or self.period[4] != "-":
            raise EvaluationTemporalError(
                "Temporal period must use YYYY-MM format"
            )

        if self.row_count <= 0:
            raise EvaluationTemporalError(
                "Temporal period row count must be positive"
            )

        if (
            self.positive_count < 0
            or self.negative_count < 0
            or self.positive_count + self.negative_count
            != self.row_count
        ):
            raise EvaluationTemporalError(
                "Temporal class counts do not reconcile"
            )

        if self.positive_prevalence is not None:
            if (
                not np.isfinite(self.positive_prevalence)
                or self.positive_prevalence < 0.0
                or self.positive_prevalence > 1.0
            ):
                raise EvaluationTemporalError(
                    "Temporal prevalence must be within [0, 1]"
                )

            expected_prevalence = (
                self.positive_count / self.row_count
            )

            if not np.isclose(
                self.positive_prevalence,
                expected_prevalence,
                rtol=0.0,
                atol=1e-15,
            ):
                raise EvaluationTemporalError(
                    "Temporal prevalence does not reconcile "
                    "with class counts"
                )

        if self.metrics_reportable:
            if not (
                self.meets_minimum_rows
                and self.meets_minimum_positive_rows
            ):
                raise EvaluationTemporalError(
                    "Reportable period does not meet support "
                    "requirements"
                )

            if self.unavailability_reason is not None:
                raise EvaluationTemporalError(
                    "Reportable period cannot include an "
                    "unavailability reason"
                )
        elif not self.unavailability_reason:
            raise EvaluationTemporalError(
                "Suppressed period must include an "
                "unavailability reason"
            )

        if self.missingness:
            feature_names = tuple(
                item.feature_name
                for item in self.missingness
            )

            if len(feature_names) != len(set(feature_names)):
                raise EvaluationTemporalError(
                    "Temporal missingness contains duplicate "
                    "feature names"
                )

            for item in self.missingness:
                if (
                    item.missing_row_count
                    + item.observed_row_count
                    != self.row_count
                ):
                    raise EvaluationTemporalError(
                        "Feature missingness counts do not "
                        "reconcile with period rows"
                    )


@dataclass(frozen=True)
class TemporalPeriodModelDiagnostic:
    """Model metrics for one reference month."""

    model_id: str
    period: str
    row_count: int
    selected_threshold: float
    reportable: bool
    unavailability_reason: str | None
    probability_metrics: tuple[MetricValue, ...] | None
    threshold_metrics: ThresholdMetricResult | None
    calibration: ExpectedCalibrationErrorResult | None

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise EvaluationTemporalError(
                "Temporal model identifier must be non-empty"
            )

        if self.row_count <= 0:
            raise EvaluationTemporalError(
                "Temporal model period must contain rows"
            )

        if (
            not np.isfinite(self.selected_threshold)
            or self.selected_threshold < 0.0
            or self.selected_threshold > 1.0
        ):
            raise EvaluationTemporalError(
                "Temporal selected threshold must be "
                "within [0, 1]"
            )

        metric_objects = (
            self.probability_metrics,
            self.threshold_metrics,
            self.calibration,
        )

        if self.reportable:
            if self.unavailability_reason is not None:
                raise EvaluationTemporalError(
                    "Reportable model period cannot include "
                    "an unavailability reason"
                )

            if any(
                item is None
                for item in metric_objects
            ):
                raise EvaluationTemporalError(
                    "Reportable model period must include all "
                    "configured metric diagnostics"
                )

            assert self.threshold_metrics is not None
            assert self.calibration is not None

            if self.threshold_metrics.row_count != self.row_count:
                raise EvaluationTemporalError(
                    "Temporal confusion counts do not "
                    "reconcile with period rows"
                )

            if self.calibration.row_count != self.row_count:
                raise EvaluationTemporalError(
                    "Temporal calibration rows do not "
                    "reconcile with period rows"
                )

            if not np.isclose(
                self.threshold_metrics.threshold,
                self.selected_threshold,
                rtol=0.0,
                atol=0.0,
            ):
                raise EvaluationTemporalError(
                    "Temporal threshold metrics do not use "
                    "the selected validation threshold"
                )
        else:
            if not self.unavailability_reason:
                raise EvaluationTemporalError(
                    "Suppressed model period must include an "
                    "unavailability reason"
                )

            if any(
                item is not None
                for item in metric_objects
            ):
                raise EvaluationTemporalError(
                    "Suppressed model period cannot expose "
                    "model metrics"
                )


@dataclass(frozen=True)
class TemporalModelDiagnostics:
    """Monthly diagnostics for one baseline model."""

    model_id: str
    selected_threshold: SelectedThreshold
    periods: tuple[TemporalPeriodModelDiagnostic, ...]

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise EvaluationTemporalError(
                "Temporal model identifier must be non-empty"
            )

        if not self.periods:
            raise EvaluationTemporalError(
                "Temporal model diagnostics cannot be empty"
            )

        period_names = tuple(
            result.period
            for result in self.periods
        )

        if period_names != tuple(sorted(period_names)):
            raise EvaluationTemporalError(
                "Temporal model periods must be "
                "chronologically ordered"
            )

        if len(period_names) != len(set(period_names)):
            raise EvaluationTemporalError(
                "Temporal model periods must be unique"
            )

        for result in self.periods:
            if result.model_id != self.model_id:
                raise EvaluationTemporalError(
                    "Temporal model identifiers do not align"
                )

            if not np.isclose(
                result.selected_threshold,
                self.selected_threshold.threshold,
                rtol=0.0,
                atol=0.0,
            ):
                raise EvaluationTemporalError(
                    "Temporal periods use inconsistent thresholds"
                )


@dataclass(frozen=True)
class TemporalDiagnosticsReport:
    """Dataset and model temporal diagnostics."""

    split: str
    grouping: str
    feature_names: tuple[str, ...]
    minimum_rows_per_period: int
    minimum_positive_rows_per_period: int
    periods: tuple[TemporalPeriodDatasetDiagnostic, ...]
    models: tuple[TemporalModelDiagnostics, ...]

    def __post_init__(self) -> None:
        if not self.periods:
            raise EvaluationTemporalError(
                "Temporal diagnostics report cannot be empty"
            )

        period_names = tuple(
            result.period
            for result in self.periods
        )

        if period_names != tuple(sorted(period_names)):
            raise EvaluationTemporalError(
                "Temporal report periods must be ordered"
            )

        if len(period_names) != len(set(period_names)):
            raise EvaluationTemporalError(
                "Temporal report periods must be unique"
            )

        model_ids = tuple(
            result.model_id
            for result in self.models
        )

        if len(model_ids) != len(set(model_ids)):
            raise EvaluationTemporalError(
                "Temporal report contains duplicate models"
            )

        for model in self.models:
            model_periods = tuple(
                result.period
                for result in model.periods
            )

            if model_periods != period_names:
                raise EvaluationTemporalError(
                    "Temporal model periods do not align "
                    "with dataset periods"
                )


def _required_mapping(
    document: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any]:
    value = document.get(key)

    if not isinstance(value, Mapping):
        raise EvaluationTemporalError(
            f"Configuration section {key!r} must be a mapping"
        )

    return value


def _required_bool(
    document: Mapping[str, Any],
    key: str,
) -> bool:
    value = document.get(key)

    if not isinstance(value, bool):
        raise EvaluationTemporalError(
            f"Configuration field {key!r} must be boolean"
        )

    return value


def _required_int(
    document: Mapping[str, Any],
    key: str,
) -> int:
    value = document.get(key)

    if isinstance(value, bool) or not isinstance(value, int):
        raise EvaluationTemporalError(
            f"Configuration field {key!r} must be an integer"
        )

    return value


def _required_string(
    document: Mapping[str, Any],
    key: str,
) -> str:
    value = document.get(key)

    if not isinstance(value, str) or not value.strip():
        raise EvaluationTemporalError(
            f"Configuration field {key!r} must be "
            "a non-empty string"
        )

    return value


def load_evaluation_temporal_config(
    config: EvaluationConfig,
) -> EvaluationTemporalConfig:
    """Load temporal-diagnostic configuration."""
    path = Path(config.source_path)

    try:
        document = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        raise
    except yaml.YAMLError as exc:
        raise EvaluationTemporalError(
            f"Invalid evaluation YAML: {path}"
        ) from exc

    if not isinstance(document, Mapping):
        raise EvaluationTemporalError(
            "Evaluation configuration root must be a mapping"
        )

    splits = _required_mapping(document, "splits")
    temporal = _required_mapping(
        document,
        "temporal_diagnostics",
    )

    return EvaluationTemporalConfig(
        enabled=_required_bool(
            temporal,
            "enabled",
        ),
        grouping=_required_string(
            temporal,
            "grouping",
        ),
        final_evaluation_split=_required_string(
            splits,
            "final_evaluation",
        ),
        minimum_rows_per_period=_required_int(
            temporal,
            "minimum_rows_per_period",
        ),
        minimum_positive_rows_per_period=_required_int(
            temporal,
            "minimum_positive_rows_per_period",
        ),
        report_prevalence=_required_bool(
            temporal,
            "report_prevalence",
        ),
        report_missingness=_required_bool(
            temporal,
            "report_missingness",
        ),
        report_metrics_by_period=_required_bool(
            temporal,
            "report_metrics_by_period",
        ),
    )


def _validate_alignment(
    *,
    raw_test: EvaluationSplitDataset,
    score_test: Any,
    config: EvaluationTemporalConfig,
) -> None:
    if raw_test.split != config.final_evaluation_split:
        raise EvaluationTemporalError(
            "Raw temporal dataset is not the configured "
            "final-evaluation split"
        )

    if score_test.split != config.final_evaluation_split:
        raise EvaluationTemporalError(
            "Temporal model scores are not from the "
            "configured final-evaluation split"
        )

    if raw_test.feature_names != score_test.feature_names:
        raise EvaluationTemporalError(
            "Temporal feature names are not aligned"
        )

    if raw_test.targets.shape[0] != score_test.row_count:
        raise EvaluationTemporalError(
            "Temporal raw rows and score rows do not align"
        )

    if not np.array_equal(
        raw_test.targets,
        score_test.targets,
    ):
        raise EvaluationTemporalError(
            "Temporal targets are not aligned"
        )

    if raw_test.episode_ids != score_test.episode_ids:
        raise EvaluationTemporalError(
            "Temporal episode identifiers are not aligned"
        )

    if raw_test.reference_dates != score_test.reference_dates:
        raise EvaluationTemporalError(
            "Temporal reference dates are not aligned"
        )

    if (
        raw_test.source_row_indices
        != score_test.source_row_indices
    ):
        raise EvaluationTemporalError(
            "Temporal source-row indices are not aligned"
        )


def _period_indices(
    reference_dates: tuple[Any, ...],
) -> tuple[tuple[str, NDArray[np.int64]], ...]:
    grouped: dict[str, list[int]] = defaultdict(list)

    for row_index, reference_date in enumerate(
        reference_dates
    ):
        grouped[
            reference_date.strftime("%Y-%m")
        ].append(row_index)

    return tuple(
        (
            period,
            np.asarray(
                grouped[period],
                dtype=np.int64,
            ),
        )
        for period in sorted(grouped)
    )


def _support_reason(
    *,
    row_count: int,
    positive_count: int,
    config: EvaluationTemporalConfig,
) -> str | None:
    reasons: list[str] = []

    if not config.report_metrics_by_period:
        reasons.append(
            "metrics-by-period reporting is disabled"
        )

    if row_count < config.minimum_rows_per_period:
        reasons.append(
            f"period has {row_count} rows; minimum is "
            f"{config.minimum_rows_per_period}"
        )

    if (
        positive_count
        < config.minimum_positive_rows_per_period
    ):
        reasons.append(
            f"period has {positive_count} positive rows; "
            f"minimum is "
            f"{config.minimum_positive_rows_per_period}"
        )

    if not reasons:
        return None

    return "; ".join(reasons)


def _missingness_for_period(
    *,
    raw_test: EvaluationSplitDataset,
    indices: NDArray[np.int64],
    config: EvaluationTemporalConfig,
) -> tuple[FeatureMissingnessDiagnostic, ...]:
    if not config.report_missingness:
        return ()

    period_features = raw_test.features[indices]
    row_count = int(indices.shape[0])

    results: list[FeatureMissingnessDiagnostic] = []

    for feature_index, feature_name in enumerate(
        raw_test.feature_names
    ):
        feature_values = period_features[:, feature_index]
        missing_count = int(
            np.count_nonzero(
                np.isnan(feature_values)
            )
        )
        observed_count = row_count - missing_count

        results.append(
            FeatureMissingnessDiagnostic(
                feature_name=feature_name,
                missing_row_count=missing_count,
                observed_row_count=observed_count,
                missing_rate=float(
                    missing_count / row_count
                ),
            )
        )

    return tuple(results)


def _dataset_periods(
    *,
    raw_test: EvaluationSplitDataset,
    period_indices: tuple[
        tuple[str, NDArray[np.int64]],
        ...,
    ],
    config: EvaluationTemporalConfig,
) -> tuple[TemporalPeriodDatasetDiagnostic, ...]:
    results: list[TemporalPeriodDatasetDiagnostic] = []

    for period, indices in period_indices:
        period_targets = raw_test.targets[indices]
        row_count = int(indices.shape[0])
        positive_count = int(
            np.count_nonzero(period_targets == 1)
        )
        negative_count = row_count - positive_count

        meets_rows = (
            row_count
            >= config.minimum_rows_per_period
        )
        meets_positives = (
            positive_count
            >= config.minimum_positive_rows_per_period
        )

        reason = _support_reason(
            row_count=row_count,
            positive_count=positive_count,
            config=config,
        )

        results.append(
            TemporalPeriodDatasetDiagnostic(
                period=period,
                row_count=row_count,
                positive_count=positive_count,
                negative_count=negative_count,
                positive_prevalence=(
                    float(
                        positive_count / row_count
                    )
                    if config.report_prevalence
                    else None
                ),
                meets_minimum_rows=meets_rows,
                meets_minimum_positive_rows=(
                    meets_positives
                ),
                metrics_reportable=reason is None,
                unavailability_reason=reason,
                missingness=_missingness_for_period(
                    raw_test=raw_test,
                    indices=indices,
                    config=config,
                ),
            )
        )

    return tuple(results)


def _model_periods(
    *,
    model_scores: BaselineModelScores,
    selected_threshold: SelectedThreshold,
    period_indices: tuple[
        tuple[str, NDArray[np.int64]],
        ...,
    ],
    dataset_periods: tuple[
        TemporalPeriodDatasetDiagnostic,
        ...,
    ],
    metrics_config: EvaluationMetricsConfig,
    calibration_config: EvaluationCalibrationConfig,
) -> tuple[TemporalPeriodModelDiagnostic, ...]:
    results: list[TemporalPeriodModelDiagnostic] = []

    probability_metric_names = (
        *metrics_config.discrimination_metrics,
        *metrics_config.probabilistic_metrics,
    )

    for (
        (period, indices),
        dataset_period,
    ) in zip(
        period_indices,
        dataset_periods,
        strict=True,
    ):
        if period != dataset_period.period:
            raise EvaluationTemporalError(
                "Temporal period alignment failed"
            )

        row_count = int(indices.shape[0])

        if not dataset_period.metrics_reportable:
            results.append(
                TemporalPeriodModelDiagnostic(
                    model_id=model_scores.model.model_id,
                    period=period,
                    row_count=row_count,
                    selected_threshold=(
                        selected_threshold.threshold
                    ),
                    reportable=False,
                    unavailability_reason=(
                        dataset_period.unavailability_reason
                    ),
                    probability_metrics=None,
                    threshold_metrics=None,
                    calibration=None,
                )
            )
            continue

        targets = model_scores.test.targets[indices]
        probabilities = (
            model_scores.test.probabilities[indices]
        )

        probability_metrics = (
            calculate_probability_metrics(
                targets=targets,
                probabilities=probabilities,
                metric_names=probability_metric_names,
            )
        )

        threshold_metrics = (
            calculate_threshold_metrics(
                targets=targets,
                probabilities=probabilities,
                threshold=selected_threshold.threshold,
                metric_names=(
                    metrics_config.threshold_metrics
                ),
            )
        )

        calibration = (
            calculate_expected_calibration_error(
                model_id=model_scores.model.model_id,
                split=model_scores.test.split,
                targets=targets,
                probabilities=probabilities,
                config=calibration_config,
            )
        )

        results.append(
            TemporalPeriodModelDiagnostic(
                model_id=model_scores.model.model_id,
                period=period,
                row_count=row_count,
                selected_threshold=(
                    selected_threshold.threshold
                ),
                reportable=True,
                unavailability_reason=None,
                probability_metrics=probability_metrics,
                threshold_metrics=threshold_metrics,
                calibration=calibration,
            )
        )

    return tuple(results)


def evaluate_monthly_temporal_diagnostics(
    *,
    raw_test: EvaluationSplitDataset,
    scores: tuple[BaselineModelScores, ...],
    temporal_config: EvaluationTemporalConfig,
    metrics_config: EvaluationMetricsConfig,
    calibration_config: EvaluationCalibrationConfig,
) -> TemporalDiagnosticsReport:
    """Evaluate deterministic monthly diagnostics on final test rows."""
    if not temporal_config.enabled:
        raise EvaluationTemporalError(
            "Temporal diagnostics are disabled"
        )

    if not scores:
        raise EvaluationTemporalError(
            "Temporal diagnostics require model scores"
        )

    if not calibration_config.expected_calibration_error_enabled:
        raise EvaluationTemporalError(
            "Configured temporal diagnostics require "
            "expected calibration error"
        )

    period_indices = _period_indices(
        raw_test.reference_dates
    )

    if not period_indices:
        raise EvaluationTemporalError(
            "Temporal diagnostics found no reference periods"
        )

    dataset_periods = _dataset_periods(
        raw_test=raw_test,
        period_indices=period_indices,
        config=temporal_config,
    )

    models: list[TemporalModelDiagnostics] = []

    for model_scores in scores:
        _validate_alignment(
            raw_test=raw_test,
            score_test=model_scores.test,
            config=temporal_config,
        )

        overall_evaluation = (
            evaluate_baseline_model_scores(
                scores=model_scores,
                config=metrics_config,
            )
        )

        models.append(
            TemporalModelDiagnostics(
                model_id=model_scores.model.model_id,
                selected_threshold=(
                    overall_evaluation.selected_threshold
                ),
                periods=_model_periods(
                    model_scores=model_scores,
                    selected_threshold=(
                        overall_evaluation.selected_threshold
                    ),
                    period_indices=period_indices,
                    dataset_periods=dataset_periods,
                    metrics_config=metrics_config,
                    calibration_config=calibration_config,
                ),
            )
        )

    reconciled_rows = sum(
        period.row_count
        for period in dataset_periods
    )

    if reconciled_rows != raw_test.targets.shape[0]:
        raise EvaluationTemporalError(
            "Temporal period rows do not reconcile "
            "with the final-evaluation split"
        )

    return TemporalDiagnosticsReport(
        split=temporal_config.final_evaluation_split,
        grouping=temporal_config.grouping,
        feature_names=raw_test.feature_names,
        minimum_rows_per_period=(
            temporal_config.minimum_rows_per_period
        ),
        minimum_positive_rows_per_period=(
            temporal_config.minimum_positive_rows_per_period
        ),
        periods=dataset_periods,
        models=tuple(models),
    )
