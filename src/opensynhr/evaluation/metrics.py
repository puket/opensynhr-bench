"""Deterministic evaluation metrics and threshold selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from opensynhr.evaluation.config import EvaluationConfig
from opensynhr.evaluation.models import (
    BaselineModelScores,
    ModelScoreDataset,
)

_SUPPORTED_DISCRIMINATION_METRICS = {
    "average_precision",
    "roc_auc",
}

_SUPPORTED_PROBABILISTIC_METRICS = {
    "log_loss",
    "brier_score",
}

_SUPPORTED_THRESHOLD_METRICS = {
    "precision",
    "recall",
    "f1",
    "specificity",
    "true_positive",
    "false_positive",
    "true_negative",
    "false_negative",
}

_SUPPORTED_THRESHOLD_STRATEGY = (
    "maximize_f1_on_fixed_grid"
)

_SUPPORTED_TIE_BREAK = (
    "higher_precision",
    "lower_threshold",
)

_COMPARISON_RULE = "probability_greater_than_or_equal"


class EvaluationMetricError(ValueError):
    """Raised when metric evaluation violates its contract."""


@dataclass(frozen=True)
class MetricValue:
    """One available or explicitly unavailable metric value."""

    name: str
    value: float | int | None
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise EvaluationMetricError(
                "Metric name must be non-empty"
            )

        if self.value is None:
            if not self.unavailable_reason:
                raise EvaluationMetricError(
                    "Unavailable metrics must include a reason"
                )

            return

        if self.unavailable_reason is not None:
            raise EvaluationMetricError(
                "Available metrics cannot include an "
                "unavailable reason"
            )

        if isinstance(self.value, bool):
            raise EvaluationMetricError(
                "Metric values cannot be boolean"
            )

        if (
            isinstance(self.value, float)
            and not np.isfinite(self.value)
        ):
            raise EvaluationMetricError(
                "Available metric values must be finite"
            )


@dataclass(frozen=True)
class ThresholdSelectionConfig:
    """Fixed validation-only threshold-selection contract."""

    split: str
    strategy: str
    thresholds: tuple[float, ...]
    tie_break: tuple[str, ...]
    test_split_selection_allowed: bool
    comparison_rule: str = _COMPARISON_RULE

    def __post_init__(self) -> None:
        if self.split != "validation":
            raise EvaluationMetricError(
                "Threshold selection must use validation only"
            )

        if self.strategy != _SUPPORTED_THRESHOLD_STRATEGY:
            raise EvaluationMetricError(
                "Unsupported threshold-selection strategy: "
                f"{self.strategy!r}"
            )

        if self.tie_break != _SUPPORTED_TIE_BREAK:
            raise EvaluationMetricError(
                "Unsupported threshold tie-break contract"
            )

        if self.test_split_selection_allowed:
            raise EvaluationMetricError(
                "Test split threshold selection must be disabled"
            )

        if self.comparison_rule != _COMPARISON_RULE:
            raise EvaluationMetricError(
                "Unsupported threshold comparison rule"
            )

        if not self.thresholds:
            raise EvaluationMetricError(
                "Threshold grid cannot be empty"
            )

        values = np.asarray(
            self.thresholds,
            dtype=np.float64,
        )

        if not np.isfinite(values).all():
            raise EvaluationMetricError(
                "Threshold grid must contain finite values"
            )

        if np.any(values < 0.0) or np.any(values > 1.0):
            raise EvaluationMetricError(
                "Thresholds must fall within [0, 1]"
            )

        if np.any(np.diff(values) <= 0.0):
            raise EvaluationMetricError(
                "Threshold grid must be strictly increasing"
            )


@dataclass(frozen=True)
class EvaluationMetricsConfig:
    """Configured probability and threshold metrics."""

    primary_metric: str
    discrimination_metrics: tuple[str, ...]
    probabilistic_metrics: tuple[str, ...]
    threshold_metrics: tuple[str, ...]
    threshold_selection: ThresholdSelectionConfig

    def __post_init__(self) -> None:
        unsupported_discrimination = (
            set(self.discrimination_metrics)
            - _SUPPORTED_DISCRIMINATION_METRICS
        )
        unsupported_probabilistic = (
            set(self.probabilistic_metrics)
            - _SUPPORTED_PROBABILISTIC_METRICS
        )
        unsupported_threshold = (
            set(self.threshold_metrics)
            - _SUPPORTED_THRESHOLD_METRICS
        )

        if unsupported_discrimination:
            raise EvaluationMetricError(
                "Unsupported discrimination metrics: "
                f"{sorted(unsupported_discrimination)}"
            )

        if unsupported_probabilistic:
            raise EvaluationMetricError(
                "Unsupported probabilistic metrics: "
                f"{sorted(unsupported_probabilistic)}"
            )

        if unsupported_threshold:
            raise EvaluationMetricError(
                "Unsupported threshold metrics: "
                f"{sorted(unsupported_threshold)}"
            )

        all_probability_metrics = {
            *self.discrimination_metrics,
            *self.probabilistic_metrics,
        }

        if self.primary_metric not in all_probability_metrics:
            raise EvaluationMetricError(
                "Primary metric must be included in the "
                "configured probability metrics"
            )


@dataclass(frozen=True)
class ThresholdMetricResult:
    """Threshold metrics and confusion counts for one split."""

    threshold: float
    comparison_rule: str
    metrics: tuple[MetricValue, ...]
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int

    @property
    def row_count(self) -> int:
        """Return the reconciled confusion-matrix row count."""
        return (
            self.true_positive
            + self.false_positive
            + self.true_negative
            + self.false_negative
        )

    def metric_value(
        self,
        name: str,
    ) -> float | int | None:
        """Return a configured metric value by name."""
        for metric in self.metrics:
            if metric.name == name:
                return metric.value

        raise EvaluationMetricError(
            f"Metric {name!r} is not present"
        )


@dataclass(frozen=True)
class SelectedThreshold:
    """Validation-selected threshold and objective evidence."""

    threshold: float
    validation_f1: float
    validation_precision: float
    comparison_rule: str
    candidate_count: int


@dataclass(frozen=True)
class SplitEvaluationMetrics:
    """Probability and threshold metrics for one model split."""

    model_id: str
    split: str
    row_count: int
    probability_metrics: tuple[MetricValue, ...]
    threshold_metrics: ThresholdMetricResult

    def probability_metric_value(
        self,
        name: str,
    ) -> float | int | None:
        """Return a probability metric value by name."""
        for metric in self.probability_metrics:
            if metric.name == name:
                return metric.value

        raise EvaluationMetricError(
            f"Metric {name!r} is not present"
        )


@dataclass(frozen=True)
class BaselineModelEvaluation:
    """Evaluation results for one fitted baseline model."""

    model_id: str
    selected_threshold: SelectedThreshold
    train: SplitEvaluationMetrics
    validation: SplitEvaluationMetrics
    test: SplitEvaluationMetrics

    @property
    def splits(
        self,
    ) -> tuple[SplitEvaluationMetrics, ...]:
        """Return results in official split order."""
        return (
            self.train,
            self.validation,
            self.test,
        )


def _required_mapping(
    document: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any]:
    value = document.get(key)

    if not isinstance(value, Mapping):
        raise EvaluationMetricError(
            f"Configuration section {key!r} must be a mapping"
        )

    return value


def _required_string(
    document: Mapping[str, Any],
    key: str,
) -> str:
    value = document.get(key)

    if not isinstance(value, str) or not value.strip():
        raise EvaluationMetricError(
            f"Configuration field {key!r} must be "
            "a non-empty string"
        )

    return value


def _required_bool(
    document: Mapping[str, Any],
    key: str,
) -> bool:
    value = document.get(key)

    if not isinstance(value, bool):
        raise EvaluationMetricError(
            f"Configuration field {key!r} must be boolean"
        )

    return value


def _required_number(
    document: Mapping[str, Any],
    key: str,
) -> float:
    value = document.get(key)

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
    ):
        raise EvaluationMetricError(
            f"Configuration field {key!r} must be numeric"
        )

    result = float(value)

    if not np.isfinite(result):
        raise EvaluationMetricError(
            f"Configuration field {key!r} must be finite"
        )

    return result


def _required_strings(
    document: Mapping[str, Any],
    key: str,
) -> tuple[str, ...]:
    value = document.get(key)

    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
    ):
        raise EvaluationMetricError(
            f"Configuration field {key!r} must be a sequence"
        )

    result: list[str] = []

    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise EvaluationMetricError(
                f"Configuration field {key!r} must contain "
                "non-empty strings"
            )

        result.append(item)

    if len(result) != len(set(result)):
        raise EvaluationMetricError(
            f"Configuration field {key!r} contains duplicates"
        )

    return tuple(result)


def _build_threshold_grid(
    *,
    minimum: float,
    maximum: float,
    step: float,
) -> tuple[float, ...]:
    minimum_decimal = Decimal(str(minimum))
    maximum_decimal = Decimal(str(maximum))
    step_decimal = Decimal(str(step))

    if step_decimal <= 0:
        raise EvaluationMetricError(
            "Threshold grid step must be positive"
        )

    if maximum_decimal < minimum_decimal:
        raise EvaluationMetricError(
            "Threshold grid maximum cannot be below minimum"
        )

    span = maximum_decimal - minimum_decimal

    if span % step_decimal != 0:
        raise EvaluationMetricError(
            "Threshold grid range must be divisible by step"
        )

    count = int(span / step_decimal) + 1

    return tuple(
        float(
            minimum_decimal
            + step_decimal * index
        )
        for index in range(count)
    )


def load_evaluation_metrics_config(
    config: EvaluationConfig,
) -> EvaluationMetricsConfig:
    """Load metrics and threshold-selection configuration."""
    path = Path(config.source_path)

    try:
        document = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        raise
    except yaml.YAMLError as exc:
        raise EvaluationMetricError(
            f"Invalid evaluation YAML: {path}"
        ) from exc

    if not isinstance(document, Mapping):
        raise EvaluationMetricError(
            "Evaluation configuration root must be a mapping"
        )

    splits = _required_mapping(document, "splits")
    metrics = _required_mapping(document, "metrics")
    threshold = _required_mapping(
        document,
        "threshold_selection",
    )
    grid = _required_mapping(threshold, "grid")

    selection_split = _required_string(
        threshold,
        "split",
    )
    split_contract = _required_string(
        splits,
        "threshold_selection",
    )

    if selection_split != split_contract:
        raise EvaluationMetricError(
            "Threshold-selection split conflicts with "
            "the official split contract"
        )

    threshold_selection = ThresholdSelectionConfig(
        split=selection_split,
        strategy=_required_string(
            threshold,
            "strategy",
        ),
        thresholds=_build_threshold_grid(
            minimum=_required_number(
                grid,
                "minimum",
            ),
            maximum=_required_number(
                grid,
                "maximum",
            ),
            step=_required_number(
                grid,
                "step",
            ),
        ),
        tie_break=_required_strings(
            threshold,
            "tie_break",
        ),
        test_split_selection_allowed=_required_bool(
            threshold,
            "test_split_selection_allowed",
        ),
    )

    return EvaluationMetricsConfig(
        primary_metric=_required_string(
            metrics,
            "primary",
        ),
        discrimination_metrics=_required_strings(
            metrics,
            "discrimination",
        ),
        probabilistic_metrics=_required_strings(
            metrics,
            "probabilistic",
        ),
        threshold_metrics=_required_strings(
            metrics,
            "threshold",
        ),
        threshold_selection=threshold_selection,
    )


def _validated_targets_and_probabilities(
    *,
    targets: NDArray[np.int8],
    probabilities: NDArray[np.float64],
) -> tuple[
    NDArray[np.int8],
    NDArray[np.float64],
]:
    target_values = np.asarray(targets)
    probability_values = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if target_values.ndim != 1:
        raise EvaluationMetricError(
            "Metric targets must be one-dimensional"
        )

    if probability_values.ndim != 1:
        raise EvaluationMetricError(
            "Metric probabilities must be one-dimensional"
        )

    if target_values.shape[0] != probability_values.shape[0]:
        raise EvaluationMetricError(
            "Targets and probabilities are not aligned"
        )

    if target_values.shape[0] == 0:
        raise EvaluationMetricError(
            "Metric inputs cannot be empty"
        )

    if not np.isin(target_values, (0, 1)).all():
        raise EvaluationMetricError(
            "Metric targets must be binary"
        )

    if not np.isfinite(probability_values).all():
        raise EvaluationMetricError(
            "Metric probabilities must be finite"
        )

    if (
        np.any(probability_values < 0.0)
        or np.any(probability_values > 1.0)
    ):
        raise EvaluationMetricError(
            "Metric probabilities must fall within [0, 1]"
        )

    return (
        np.asarray(target_values, dtype=np.int8),
        probability_values,
    )


def _average_precision(
    targets: NDArray[np.int8],
    probabilities: NDArray[np.float64],
) -> MetricValue:
    positive_count = int(
        np.count_nonzero(targets == 1)
    )

    if positive_count == 0:
        return MetricValue(
            name="average_precision",
            value=None,
            unavailable_reason=(
                "average precision requires at least "
                "one positive target"
            ),
        )

    order = np.argsort(
        -probabilities,
        kind="stable",
    )
    ordered_targets = targets[order]
    ordered_probabilities = probabilities[order]

    group_ends = np.concatenate(
        (
            np.flatnonzero(
                ordered_probabilities[:-1]
                != ordered_probabilities[1:]
            ),
            np.asarray(
                [ordered_probabilities.shape[0] - 1],
                dtype=np.int64,
            ),
        )
    )

    cumulative_positive = np.cumsum(
        ordered_targets,
        dtype=np.int64,
    )

    true_positive = cumulative_positive[group_ends]
    predicted_positive = group_ends + 1

    precision = (
        true_positive
        / predicted_positive
    )
    recall = (
        true_positive
        / positive_count
    )

    recall_increments = np.diff(
        np.concatenate(
            (
                np.asarray([0.0]),
                recall,
            )
        )
    )

    value = float(
        np.sum(
            recall_increments * precision,
            dtype=np.float64,
        )
    )

    return MetricValue(
        name="average_precision",
        value=value,
    )


def _roc_auc(
    targets: NDArray[np.int8],
    probabilities: NDArray[np.float64],
) -> MetricValue:
    positive_count = int(
        np.count_nonzero(targets == 1)
    )
    negative_count = int(
        np.count_nonzero(targets == 0)
    )

    if positive_count == 0 or negative_count == 0:
        return MetricValue(
            name="roc_auc",
            value=None,
            unavailable_reason=(
                "ROC AUC requires both binary target classes"
            ),
        )

    order = np.argsort(
        probabilities,
        kind="stable",
    )
    ordered_targets = targets[order]
    ordered_probabilities = probabilities[order]

    group_starts = np.concatenate(
        (
            np.asarray([0], dtype=np.int64),
            np.flatnonzero(
                ordered_probabilities[:-1]
                != ordered_probabilities[1:]
            ) + 1,
        )
    )
    group_ends = np.concatenate(
        (
            group_starts[1:],
            np.asarray(
                [ordered_targets.shape[0]],
                dtype=np.int64,
            ),
        )
    )

    negatives_before = 0
    concordance = 0.0

    for start, end in zip(
        group_starts,
        group_ends,
        strict=True,
    ):
        group = ordered_targets[start:end]
        group_positive = int(
            np.count_nonzero(group == 1)
        )
        group_negative = int(
            np.count_nonzero(group == 0)
        )

        concordance += group_positive * (
            negatives_before
            + 0.5 * group_negative
        )
        negatives_before += group_negative

    value = float(
        concordance
        / (positive_count * negative_count)
    )

    return MetricValue(
        name="roc_auc",
        value=value,
    )


def _log_loss(
    targets: NDArray[np.int8],
    probabilities: NDArray[np.float64],
) -> MetricValue:
    epsilon = np.finfo(np.float64).eps
    clipped = np.clip(
        probabilities,
        epsilon,
        1.0 - epsilon,
    )

    value = float(
        -np.mean(
            targets * np.log(clipped)
            + (1 - targets) * np.log1p(-clipped),
            dtype=np.float64,
        )
    )

    return MetricValue(
        name="log_loss",
        value=value,
    )


def _brier_score(
    targets: NDArray[np.int8],
    probabilities: NDArray[np.float64],
) -> MetricValue:
    value = float(
        np.mean(
            np.square(
                probabilities - targets
            ),
            dtype=np.float64,
        )
    )

    return MetricValue(
        name="brier_score",
        value=value,
    )


def calculate_probability_metrics(
    *,
    targets: NDArray[np.int8],
    probabilities: NDArray[np.float64],
    metric_names: tuple[str, ...],
) -> tuple[MetricValue, ...]:
    """Calculate configured probability metrics."""
    target_values, probability_values = (
        _validated_targets_and_probabilities(
            targets=targets,
            probabilities=probabilities,
        )
    )

    calculators = {
        "average_precision": _average_precision,
        "roc_auc": _roc_auc,
        "log_loss": _log_loss,
        "brier_score": _brier_score,
    }

    results: list[MetricValue] = []

    for metric_name in metric_names:
        calculator = calculators.get(metric_name)

        if calculator is None:
            raise EvaluationMetricError(
                "Unsupported probability metric: "
                f"{metric_name!r}"
            )

        results.append(
            calculator(
                target_values,
                probability_values,
            )
        )

    return tuple(results)


def _ratio_metric(
    *,
    name: str,
    numerator: int,
    denominator: int,
    unavailable_reason: str,
) -> MetricValue:
    if denominator == 0:
        return MetricValue(
            name=name,
            value=None,
            unavailable_reason=unavailable_reason,
        )

    return MetricValue(
        name=name,
        value=float(numerator / denominator),
    )


def calculate_threshold_metrics(
    *,
    targets: NDArray[np.int8],
    probabilities: NDArray[np.float64],
    threshold: float,
    metric_names: tuple[str, ...],
) -> ThresholdMetricResult:
    """Calculate threshold metrics using probability >= threshold."""
    target_values, probability_values = (
        _validated_targets_and_probabilities(
            targets=targets,
            probabilities=probabilities,
        )
    )

    if not np.isfinite(threshold):
        raise EvaluationMetricError(
            "Classification threshold must be finite"
        )

    if threshold < 0.0 or threshold > 1.0:
        raise EvaluationMetricError(
            "Classification threshold must fall within [0, 1]"
        )

    predicted_positive = probability_values >= threshold
    target_positive = target_values == 1

    true_positive = int(
        np.count_nonzero(
            predicted_positive & target_positive
        )
    )
    false_positive = int(
        np.count_nonzero(
            predicted_positive & ~target_positive
        )
    )
    true_negative = int(
        np.count_nonzero(
            ~predicted_positive & ~target_positive
        )
    )
    false_negative = int(
        np.count_nonzero(
            ~predicted_positive & target_positive
        )
    )

    available_metrics = {
        "precision": _ratio_metric(
            name="precision",
            numerator=true_positive,
            denominator=true_positive + false_positive,
            unavailable_reason=(
                "precision requires at least one "
                "predicted positive"
            ),
        ),
        "recall": _ratio_metric(
            name="recall",
            numerator=true_positive,
            denominator=true_positive + false_negative,
            unavailable_reason=(
                "recall requires at least one positive target"
            ),
        ),
        "f1": _ratio_metric(
            name="f1",
            numerator=2 * true_positive,
            denominator=(
                2 * true_positive
                + false_positive
                + false_negative
            ),
            unavailable_reason=(
                "F1 requires a nonzero classification "
                "support denominator"
            ),
        ),
        "specificity": _ratio_metric(
            name="specificity",
            numerator=true_negative,
            denominator=true_negative + false_positive,
            unavailable_reason=(
                "specificity requires at least one "
                "negative target"
            ),
        ),
        "true_positive": MetricValue(
            name="true_positive",
            value=true_positive,
        ),
        "false_positive": MetricValue(
            name="false_positive",
            value=false_positive,
        ),
        "true_negative": MetricValue(
            name="true_negative",
            value=true_negative,
        ),
        "false_negative": MetricValue(
            name="false_negative",
            value=false_negative,
        ),
    }

    results: list[MetricValue] = []

    for metric_name in metric_names:
        metric = available_metrics.get(metric_name)

        if metric is None:
            raise EvaluationMetricError(
                "Unsupported threshold metric: "
                f"{metric_name!r}"
            )

        results.append(metric)

    return ThresholdMetricResult(
        threshold=float(threshold),
        comparison_rule=_COMPARISON_RULE,
        metrics=tuple(results),
        true_positive=true_positive,
        false_positive=false_positive,
        true_negative=true_negative,
        false_negative=false_negative,
    )


def select_validation_threshold(
    *,
    validation: ModelScoreDataset,
    config: EvaluationMetricsConfig,
) -> SelectedThreshold:
    """Select one threshold from validation data only."""
    if validation.split != config.threshold_selection.split:
        raise EvaluationMetricError(
            "Threshold selection received a non-validation split"
        )

    best_key: tuple[float, float, float] | None = None
    best_threshold: float | None = None
    best_f1: float | None = None
    best_precision: float | None = None

    for threshold in config.threshold_selection.thresholds:
        result = calculate_threshold_metrics(
            targets=validation.targets,
            probabilities=validation.probabilities,
            threshold=threshold,
            metric_names=(
                "precision",
                "f1",
            ),
        )

        f1_value = result.metric_value("f1")
        precision_value = result.metric_value("precision")

        if not isinstance(f1_value, float):
            continue

        precision_for_tie_break = (
            precision_value
            if isinstance(precision_value, float)
            else float("-inf")
        )

        candidate_key = (
            f1_value,
            precision_for_tie_break,
            -threshold,
        )

        if best_key is None or candidate_key > best_key:
            best_key = candidate_key
            best_threshold = threshold
            best_f1 = f1_value
            best_precision = precision_for_tie_break

    if (
        best_threshold is None
        or best_f1 is None
        or best_precision is None
        or not np.isfinite(best_precision)
    ):
        raise EvaluationMetricError(
            "No valid validation threshold could be selected"
        )

    return SelectedThreshold(
        threshold=float(best_threshold),
        validation_f1=float(best_f1),
        validation_precision=float(best_precision),
        comparison_rule=_COMPARISON_RULE,
        candidate_count=len(
            config.threshold_selection.thresholds
        ),
    )


def _evaluate_split(
    *,
    scores: ModelScoreDataset,
    selected_threshold: SelectedThreshold,
    config: EvaluationMetricsConfig,
) -> SplitEvaluationMetrics:
    metric_names = (
        *config.discrimination_metrics,
        *config.probabilistic_metrics,
    )

    probability_metrics = calculate_probability_metrics(
        targets=scores.targets,
        probabilities=scores.probabilities,
        metric_names=metric_names,
    )

    threshold_metrics = calculate_threshold_metrics(
        targets=scores.targets,
        probabilities=scores.probabilities,
        threshold=selected_threshold.threshold,
        metric_names=config.threshold_metrics,
    )

    if threshold_metrics.row_count != scores.row_count:
        raise EvaluationMetricError(
            "Confusion counts do not reconcile with score rows"
        )

    return SplitEvaluationMetrics(
        model_id=scores.model_id,
        split=scores.split,
        row_count=scores.row_count,
        probability_metrics=probability_metrics,
        threshold_metrics=threshold_metrics,
    )


def evaluate_baseline_model_scores(
    *,
    scores: BaselineModelScores,
    config: EvaluationMetricsConfig,
) -> BaselineModelEvaluation:
    """Evaluate one model using a validation-selected threshold."""
    selected_threshold = select_validation_threshold(
        validation=scores.validation,
        config=config,
    )

    return BaselineModelEvaluation(
        model_id=scores.model.model_id,
        selected_threshold=selected_threshold,
        train=_evaluate_split(
            scores=scores.train,
            selected_threshold=selected_threshold,
            config=config,
        ),
        validation=_evaluate_split(
            scores=scores.validation,
            selected_threshold=selected_threshold,
            config=config,
        ),
        test=_evaluate_split(
            scores=scores.test,
            selected_threshold=selected_threshold,
            config=config,
        ),
    )


def evaluate_baseline_models(
    *,
    scores: tuple[BaselineModelScores, ...],
    config: EvaluationMetricsConfig,
) -> tuple[BaselineModelEvaluation, ...]:
    """Evaluate baseline models in configured model order."""
    return tuple(
        evaluate_baseline_model_scores(
            scores=model_scores,
            config=config,
        )
        for model_scores in scores
    )
