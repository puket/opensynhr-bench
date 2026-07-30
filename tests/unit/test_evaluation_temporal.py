from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from opensynhr.evaluation import (
    BaselineModelScores,
    EvaluationCalibrationConfig,
    EvaluationMetricsConfig,
    EvaluationSplitDataset,
    EvaluationTemporalConfig,
    EvaluationTemporalError,
    FittedBaselineModel,
    ModelScoreDataset,
    ThresholdSelectionConfig,
    evaluate_monthly_temporal_diagnostics,
    load_evaluation_config,
    load_evaluation_temporal_config,
)

CONFIG_PATH = Path(
    "configs/evaluation/manufacturing_attrition_v1.yaml"
)


def _readonly_float(
    values: list[float] | list[list[float]],
) -> np.ndarray:
    result = np.asarray(
        values,
        dtype=np.float64,
    )
    result.setflags(write=False)
    return result


def _readonly_targets(
    values: list[int],
) -> np.ndarray:
    result = np.asarray(
        values,
        dtype=np.int8,
    )
    result.setflags(write=False)
    return result


def _dates() -> tuple[date, ...]:
    return (
        date(2023, 1, 1),
        date(2023, 1, 10),
        date(2023, 1, 20),
        date(2023, 2, 1),
        date(2023, 2, 10),
        date(2023, 2, 20),
    )


def _raw_test(
    *,
    targets: list[int] | None = None,
    source_row_indices: tuple[int, ...] | None = None,
) -> EvaluationSplitDataset:
    target_values = (
        targets
        if targets is not None
        else [0, 1, 0, 1, 0, 1]
    )

    return EvaluationSplitDataset(
        split="test",
        feature_names=(
            "feature_a",
            "feature_b",
        ),
        features=_readonly_float(
            [
                [1.0, np.nan],
                [2.0, 2.0],
                [np.nan, 3.0],
                [4.0, np.nan],
                [5.0, 5.0],
                [6.0, 6.0],
            ]
        ),
        targets=_readonly_targets(target_values),
        episode_ids=tuple(
            f"episode-{index}"
            for index in range(6)
        ),
        reference_dates=_dates(),
        source_row_indices=(
            source_row_indices
            if source_row_indices is not None
            else tuple(range(6))
        ),
    )


def _score_dataset(
    *,
    split: str,
    targets: list[int],
    probabilities: list[float],
    reference_dates: tuple[date, ...],
    episode_ids: tuple[str, ...],
    source_row_indices: tuple[int, ...],
) -> ModelScoreDataset:
    return ModelScoreDataset(
        model_id="example_model",
        split=split,
        feature_names=(
            "feature_a",
            "feature_b",
        ),
        probabilities=_readonly_float(
            probabilities
        ),
        targets=_readonly_targets(targets),
        episode_ids=episode_ids,
        reference_dates=reference_dates,
        source_row_indices=source_row_indices,
    )


def _model_scores(
    *,
    test_targets: list[int] | None = None,
    test_probabilities: list[float] | None = None,
    test_source_row_indices: tuple[int, ...] | None = None,
) -> BaselineModelScores:
    train_dates = (
        date(2022, 9, 1),
        date(2022, 9, 2),
        date(2022, 9, 3),
        date(2022, 9, 4),
    )
    validation_dates = (
        date(2023, 3, 1),
        date(2023, 3, 2),
        date(2023, 3, 3),
        date(2023, 3, 4),
    )

    train_ids = tuple(
        f"train-{index}"
        for index in range(4)
    )
    validation_ids = tuple(
        f"validation-{index}"
        for index in range(4)
    )
    test_ids = tuple(
        f"episode-{index}"
        for index in range(6)
    )

    model = FittedBaselineModel(
        model_id="example_model",
        implementation="custom",
        parameters=(),
        evaluation_seed=20260729,
        estimator_random_state=None,
        feature_names=(
            "feature_a",
            "feature_b",
        ),
        training_row_count=4,
        training_negative_count=2,
        training_positive_count=2,
        package_versions=(("numpy", np.__version__),),
        _estimator=object(),
    )

    return BaselineModelScores(
        model=model,
        train=_score_dataset(
            split="train",
            targets=[0, 0, 1, 1],
            probabilities=[0.1, 0.2, 0.7, 0.8],
            reference_dates=train_dates,
            episode_ids=train_ids,
            source_row_indices=(10, 11, 12, 13),
        ),
        validation=_score_dataset(
            split="validation",
            targets=[0, 0, 1, 1],
            probabilities=[0.1, 0.4, 0.6, 0.9],
            reference_dates=validation_dates,
            episode_ids=validation_ids,
            source_row_indices=(20, 21, 22, 23),
        ),
        test=_score_dataset(
            split="test",
            targets=(
                test_targets
                if test_targets is not None
                else [0, 1, 0, 1, 0, 1]
            ),
            probabilities=(
                test_probabilities
                if test_probabilities is not None
                else [0.1, 0.8, 0.3, 0.7, 0.2, 0.9]
            ),
            reference_dates=_dates(),
            episode_ids=test_ids,
            source_row_indices=(
                test_source_row_indices
                if test_source_row_indices is not None
                else tuple(range(6))
            ),
        ),
    )


def _temporal_config(
    *,
    minimum_rows: int = 2,
    minimum_positives: int = 1,
    enabled: bool = True,
) -> EvaluationTemporalConfig:
    return EvaluationTemporalConfig(
        enabled=enabled,
        grouping="reference_month",
        final_evaluation_split="test",
        minimum_rows_per_period=minimum_rows,
        minimum_positive_rows_per_period=(
            minimum_positives
        ),
        report_prevalence=True,
        report_missingness=True,
        report_metrics_by_period=True,
    )


def _metrics_config() -> EvaluationMetricsConfig:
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
            thresholds=(0.25, 0.5, 0.75),
            tie_break=(
                "higher_precision",
                "lower_threshold",
            ),
            test_split_selection_allowed=False,
        ),
    )


def _calibration_config() -> EvaluationCalibrationConfig:
    return EvaluationCalibrationConfig(
        expected_calibration_error_enabled=True,
        bin_count=2,
        binning="uniform",
        calibration_intercept_enabled=False,
        calibration_slope_enabled=False,
    )


def _evaluate(
    *,
    raw_test: EvaluationSplitDataset | None = None,
    scores: BaselineModelScores | None = None,
    temporal_config: EvaluationTemporalConfig | None = None,
):
    return evaluate_monthly_temporal_diagnostics(
        raw_test=(
            raw_test
            if raw_test is not None
            else _raw_test()
        ),
        scores=(
            scores
            if scores is not None
            else _model_scores()
        ,),
        temporal_config=(
            temporal_config
            if temporal_config is not None
            else _temporal_config()
        ),
        metrics_config=_metrics_config(),
        calibration_config=_calibration_config(),
    )


def test_loads_temporal_configuration() -> None:
    evaluation_config = load_evaluation_config(
        CONFIG_PATH
    )

    config = load_evaluation_temporal_config(
        evaluation_config
    )

    assert config.enabled is True
    assert config.grouping == "reference_month"
    assert config.final_evaluation_split == "test"
    assert config.minimum_rows_per_period == 30
    assert config.minimum_positive_rows_per_period == 5
    assert config.report_prevalence is True
    assert config.report_missingness is True
    assert config.report_metrics_by_period is True


def test_orders_months_and_reconciles_rows() -> None:
    result = _evaluate()

    assert result.split == "test"
    assert [
        period.period
        for period in result.periods
    ] == [
        "2023-01",
        "2023-02",
    ]

    assert sum(
        period.row_count
        for period in result.periods
    ) == 6

    assert [
        period.positive_count
        for period in result.periods
    ] == [1, 2]


def test_reports_pre_imputation_feature_missingness() -> None:
    result = _evaluate()

    january = result.periods[0]
    february = result.periods[1]

    january_missingness = {
        item.feature_name: item
        for item in january.missingness
    }
    february_missingness = {
        item.feature_name: item
        for item in february.missingness
    }

    assert (
        january_missingness[
            "feature_a"
        ].missing_row_count
        == 1
    )
    assert (
        january_missingness[
            "feature_b"
        ].missing_row_count
        == 1
    )
    assert (
        january_missingness[
            "feature_a"
        ].missing_rate
        == pytest.approx(1 / 3)
    )

    assert (
        february_missingness[
            "feature_a"
        ].missing_row_count
        == 0
    )
    assert (
        february_missingness[
            "feature_b"
        ].missing_row_count
        == 1
    )


def test_suppresses_period_below_minimum_rows() -> None:
    result = _evaluate(
        temporal_config=_temporal_config(
            minimum_rows=4,
            minimum_positives=1,
        )
    )

    assert all(
        not period.metrics_reportable
        for period in result.periods
    )
    assert all(
        "minimum is 4"
        in (period.unavailability_reason or "")
        for period in result.periods
    )

    for period in result.models[0].periods:
        assert period.reportable is False
        assert period.probability_metrics is None
        assert period.threshold_metrics is None
        assert period.calibration is None


def test_suppresses_period_below_positive_support() -> None:
    targets = [0, 0, 0, 1, 0, 1]

    result = _evaluate(
        raw_test=_raw_test(
            targets=targets
        ),
        scores=_model_scores(
            test_targets=targets
        ),
        temporal_config=_temporal_config(
            minimum_rows=2,
            minimum_positives=1,
        ),
    )

    january = result.periods[0]
    february = result.periods[1]

    assert january.metrics_reportable is False
    assert (
        "0 positive rows"
        in (january.unavailability_reason or "")
    )

    assert february.metrics_reportable is True


def test_supported_periods_use_validation_selected_threshold() -> None:
    result = _evaluate()

    model_result = result.models[0]

    assert (
        model_result.selected_threshold.threshold
        == 0.5
    )

    for period in model_result.periods:
        assert period.reportable is True
        assert period.selected_threshold == 0.5
        assert period.threshold_metrics is not None
        assert period.threshold_metrics.threshold == 0.5
        assert period.probability_metrics is not None
        assert period.calibration is not None
        assert (
            period.threshold_metrics.row_count
            == period.row_count
        )
        assert (
            period.calibration.row_count
            == period.row_count
        )


def test_test_probability_changes_do_not_change_threshold() -> None:
    first = _evaluate()

    second = _evaluate(
        scores=_model_scores(
            test_probabilities=[
                0.99,
                0.98,
                0.97,
                0.03,
                0.02,
                0.01,
            ]
        )
    )

    assert (
        first.models[0].selected_threshold
        == second.models[0].selected_threshold
    )


def test_rejects_source_row_misalignment() -> None:
    with pytest.raises(
        EvaluationTemporalError,
        match="source-row indices are not aligned",
    ):
        _evaluate(
            scores=_model_scores(
                test_source_row_indices=(
                    5,
                    4,
                    3,
                    2,
                    1,
                    0,
                )
            )
        )


def test_rejects_disabled_temporal_diagnostics() -> None:
    with pytest.raises(
        EvaluationTemporalError,
        match="Temporal diagnostics are disabled",
    ):
        _evaluate(
            temporal_config=_temporal_config(
                enabled=False
            )
        )


def test_rejects_unsupported_temporal_grouping() -> None:
    with pytest.raises(
        EvaluationTemporalError,
        match="Only reference_month",
    ):
        EvaluationTemporalConfig(
            enabled=True,
            grouping="reference_quarter",
            final_evaluation_split="test",
            minimum_rows_per_period=30,
            minimum_positive_rows_per_period=5,
            report_prevalence=True,
            report_missingness=True,
            report_metrics_by_period=True,
        )


def test_repeated_temporal_evaluation_is_deterministic() -> None:
    first = _evaluate()
    second = _evaluate()

    assert first == second


def test_temporal_import_does_not_import_sklearn_or_pandas() -> None:
    script = """
import sys

from opensynhr.evaluation.temporal import (
    EvaluationTemporalConfig,
    evaluate_monthly_temporal_diagnostics,
)

assert "sklearn" not in sys.modules
assert "pandas" not in sys.modules

print(EvaluationTemporalConfig.__name__)
print(evaluate_monthly_temporal_diagnostics.__name__)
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
        "EvaluationTemporalConfig",
        "evaluate_monthly_temporal_diagnostics",
    ]
