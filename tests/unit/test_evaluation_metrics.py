from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from opensynhr.evaluation import (
    BaselineModelEvaluation,
    BaselineModelScores,
    EvaluationMetricError,
    EvaluationMetricsConfig,
    FittedBaselineModel,
    ModelScoreDataset,
    ThresholdSelectionConfig,
    calculate_probability_metrics,
    calculate_threshold_metrics,
    evaluate_baseline_model_scores,
    load_evaluation_config,
    load_evaluation_metrics_config,
    select_validation_threshold,
)

CONFIG_PATH = Path(
    "configs/evaluation/manufacturing_attrition_v1.yaml"
)


def _readonly(
    values: list[float],
) -> np.ndarray:
    result = np.asarray(
        values,
        dtype=np.float64,
    )
    result.setflags(write=False)

    return result


def _targets(
    values: list[int],
) -> np.ndarray:
    result = np.asarray(
        values,
        dtype=np.int8,
    )
    result.setflags(write=False)

    return result


def _score_dataset(
    *,
    model_id: str,
    split: str,
    targets: list[int],
    probabilities: list[float],
    source_start: int,
) -> ModelScoreDataset:
    row_count = len(targets)
    start_date = date(2024, 1, 1)

    return ModelScoreDataset(
        model_id=model_id,
        split=split,
        feature_names=("feature_a",),
        probabilities=_readonly(probabilities),
        targets=_targets(targets),
        episode_ids=tuple(
            f"{split}-{index}"
            for index in range(row_count)
        ),
        reference_dates=tuple(
            start_date + timedelta(days=index)
            for index in range(row_count)
        ),
        source_row_indices=tuple(
            range(
                source_start,
                source_start + row_count,
            )
        ),
    )


def _model_scores(
    *,
    train_targets: list[int] | None = None,
    train_probabilities: list[float] | None = None,
    validation_targets: list[int] | None = None,
    validation_probabilities: list[float] | None = None,
    test_targets: list[int] | None = None,
    test_probabilities: list[float] | None = None,
) -> BaselineModelScores:
    train_targets = (
        train_targets
        if train_targets is not None
        else [0, 0, 1, 1]
    )
    train_probabilities = (
        train_probabilities
        if train_probabilities is not None
        else [0.1, 0.4, 0.35, 0.8]
    )
    validation_targets = (
        validation_targets
        if validation_targets is not None
        else [0, 0, 1, 1]
    )
    validation_probabilities = (
        validation_probabilities
        if validation_probabilities is not None
        else [0.1, 0.4, 0.35, 0.8]
    )
    test_targets = (
        test_targets
        if test_targets is not None
        else [0, 1, 0, 1]
    )
    test_probabilities = (
        test_probabilities
        if test_probabilities is not None
        else [0.2, 0.7, 0.3, 0.9]
    )

    model = FittedBaselineModel(
        model_id="example_model",
        implementation="custom",
        parameters=(),
        evaluation_seed=20260729,
        estimator_random_state=None,
        feature_names=("feature_a",),
        training_row_count=len(train_targets),
        training_negative_count=(
            train_targets.count(0)
        ),
        training_positive_count=(
            train_targets.count(1)
        ),
        package_versions=(("numpy", np.__version__),),
        _estimator=object(),
    )

    return BaselineModelScores(
        model=model,
        train=_score_dataset(
            model_id=model.model_id,
            split="train",
            targets=train_targets,
            probabilities=train_probabilities,
            source_start=0,
        ),
        validation=_score_dataset(
            model_id=model.model_id,
            split="validation",
            targets=validation_targets,
            probabilities=validation_probabilities,
            source_start=len(train_targets),
        ),
        test=_score_dataset(
            model_id=model.model_id,
            split="test",
            targets=test_targets,
            probabilities=test_probabilities,
            source_start=(
                len(train_targets)
                + len(validation_targets)
            ),
        ),
    )


def _metrics_config(
    *,
    thresholds: tuple[float, ...] = (
        0.01,
        0.25,
        0.50,
        0.75,
        0.99,
    ),
) -> EvaluationMetricsConfig:
    return EvaluationMetricsConfig(
        primary_metric="average_precision",
        discrimination_metrics=(
            "average_precision",
            "roc_auc",
        ),
        probabilistic_metrics=(
            "log_loss",
            "brier_score",
        ),
        threshold_metrics=(
            "precision",
            "recall",
            "f1",
            "specificity",
            "true_positive",
            "false_positive",
            "true_negative",
            "false_negative",
        ),
        threshold_selection=ThresholdSelectionConfig(
            split="validation",
            strategy="maximize_f1_on_fixed_grid",
            thresholds=thresholds,
            tie_break=(
                "higher_precision",
                "lower_threshold",
            ),
            test_split_selection_allowed=False,
        ),
    )


def test_loads_configured_metrics_and_threshold_grid() -> None:
    evaluation_config = load_evaluation_config(
        CONFIG_PATH
    )

    config = load_evaluation_metrics_config(
        evaluation_config
    )

    assert config.primary_metric == "average_precision"
    assert config.discrimination_metrics == (
        "average_precision",
        "roc_auc",
    )
    assert config.probabilistic_metrics == (
        "log_loss",
        "brier_score",
    )
    assert len(
        config.threshold_selection.thresholds
    ) == 99
    assert (
        config.threshold_selection.thresholds[0]
        == 0.01
    )
    assert (
        config.threshold_selection.thresholds[-1]
        == 0.99
    )


def test_probability_metrics_match_reference_values() -> None:
    results = calculate_probability_metrics(
        targets=_targets([0, 0, 1, 1]),
        probabilities=_readonly(
            [0.1, 0.4, 0.35, 0.8]
        ),
        metric_names=(
            "average_precision",
            "roc_auc",
            "log_loss",
            "brier_score",
        ),
    )

    values = {
        result.name: result.value
        for result in results
    }

    assert values["average_precision"] == pytest.approx(
        0.8333333333333333
    )
    assert values["roc_auc"] == pytest.approx(0.75)
    assert values["log_loss"] == pytest.approx(
        0.47228795380917615
    )
    assert values["brier_score"] == pytest.approx(
        0.15812500000000002
    )


def test_probability_metrics_mark_single_class_unavailable() -> None:
    results = calculate_probability_metrics(
        targets=_targets([0, 0, 0]),
        probabilities=_readonly([0.1, 0.2, 0.3]),
        metric_names=(
            "average_precision",
            "roc_auc",
            "log_loss",
            "brier_score",
        ),
    )

    values = {
        result.name: result
        for result in results
    }

    assert values["average_precision"].value is None
    assert (
        values["average_precision"].unavailable_reason
        is not None
    )
    assert values["roc_auc"].value is None
    assert values["roc_auc"].unavailable_reason is not None
    assert isinstance(values["log_loss"].value, float)
    assert isinstance(values["brier_score"].value, float)


def test_threshold_metrics_use_greater_than_or_equal() -> None:
    result = calculate_threshold_metrics(
        targets=_targets([1, 0, 1, 0]),
        probabilities=_readonly(
            [0.5, 0.5, 0.49, 0.1]
        ),
        threshold=0.5,
        metric_names=(
            "precision",
            "recall",
            "f1",
            "specificity",
            "true_positive",
            "false_positive",
            "true_negative",
            "false_negative",
        ),
    )

    assert result.true_positive == 1
    assert result.false_positive == 1
    assert result.true_negative == 1
    assert result.false_negative == 1
    assert result.row_count == 4
    assert result.metric_value("precision") == 0.5
    assert result.metric_value("recall") == 0.5
    assert result.metric_value("f1") == 0.5
    assert result.metric_value("specificity") == 0.5


def test_selects_higher_precision_on_f1_tie() -> None:
    scores = _score_dataset(
        model_id="example",
        split="validation",
        targets=[1, 0, 0, 0, 1, 1],
        probabilities=[
            0.9,
            0.8,
            0.7,
            0.6,
            0.5,
            0.4,
        ],
        source_start=0,
    )

    config = _metrics_config(
        thresholds=(0.45, 0.85),
    )

    selected = select_validation_threshold(
        validation=scores,
        config=config,
    )

    assert selected.threshold == 0.85
    assert selected.validation_f1 == pytest.approx(0.5)
    assert selected.validation_precision == pytest.approx(
        1.0
    )


def test_selects_lower_threshold_after_precision_tie() -> None:
    scores = _score_dataset(
        model_id="example",
        split="validation",
        targets=[1, 0, 1, 0],
        probabilities=[0.9, 0.6, 0.5, 0.2],
        source_start=0,
    )

    config = _metrics_config(
        thresholds=(0.70, 0.80),
    )

    selected = select_validation_threshold(
        validation=scores,
        config=config,
    )

    assert selected.threshold == 0.70


def test_train_and_test_changes_do_not_change_threshold() -> None:
    config = _metrics_config()

    first = evaluate_baseline_model_scores(
        scores=_model_scores(),
        config=config,
    )

    second = evaluate_baseline_model_scores(
        scores=_model_scores(
            train_targets=[1, 1, 1, 0],
            train_probabilities=[
                0.99,
                0.98,
                0.97,
                0.01,
            ],
            test_targets=[1, 1, 0, 0],
            test_probabilities=[
                0.01,
                0.02,
                0.98,
                0.99,
            ],
        ),
        config=config,
    )

    assert (
        first.selected_threshold
        == second.selected_threshold
    )


def test_evaluates_all_splits_with_validation_threshold() -> None:
    result = evaluate_baseline_model_scores(
        scores=_model_scores(),
        config=_metrics_config(),
    )

    assert isinstance(result, BaselineModelEvaluation)
    assert result.model_id == "example_model"

    selected = result.selected_threshold.threshold

    for split_result in result.splits:
        assert (
            split_result.threshold_metrics.threshold
            == selected
        )
        assert (
            split_result.threshold_metrics.row_count
            == split_result.row_count
        )

        assert (
            split_result.probability_metric_value(
                "average_precision"
            )
            is not None
        )


def test_repeated_evaluation_is_deterministic() -> None:
    scores = _model_scores()
    config = _metrics_config()

    first = evaluate_baseline_model_scores(
        scores=scores,
        config=config,
    )
    second = evaluate_baseline_model_scores(
        scores=scores,
        config=config,
    )

    assert first == second


def test_rejects_unsupported_metric_identifier() -> None:
    with pytest.raises(
        EvaluationMetricError,
        match="Unsupported discrimination metrics",
    ):
        EvaluationMetricsConfig(
            primary_metric="unsupported",
            discrimination_metrics=("unsupported",),
            probabilistic_metrics=("log_loss",),
            threshold_metrics=("f1",),
            threshold_selection=(
                _metrics_config().threshold_selection
            ),
        )


def test_rejects_non_binary_targets() -> None:
    with pytest.raises(
        EvaluationMetricError,
        match="targets must be binary",
    ):
        calculate_probability_metrics(
            targets=np.asarray(
                [0, 1, 2],
                dtype=np.int8,
            ),
            probabilities=_readonly(
                [0.1, 0.5, 0.9]
            ),
            metric_names=("average_precision",),
        )


def test_rejects_probability_outside_unit_interval() -> None:
    with pytest.raises(
        EvaluationMetricError,
        match=r"within \[0, 1\]",
    ):
        calculate_probability_metrics(
            targets=_targets([0, 1]),
            probabilities=_readonly([-0.1, 1.1]),
            metric_names=("brier_score",),
        )


def test_metrics_import_does_not_import_sklearn_or_pandas() -> None:
    script = """
import sys

from opensynhr.evaluation.metrics import (
    EvaluationMetricsConfig,
    calculate_probability_metrics,
)

assert "sklearn" not in sys.modules
assert "pandas" not in sys.modules

print(EvaluationMetricsConfig.__name__)
print(calculate_probability_metrics.__name__)
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "EvaluationMetricsConfig",
        "calculate_probability_metrics",
    ]
