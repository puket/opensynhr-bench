from __future__ import annotations

import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from opensynhr.evaluation import (
    BaselineModelScores,
    EvaluationCalibrationConfig,
    EvaluationCalibrationError,
    FittedBaselineModel,
    ModelScoreDataset,
    calculate_expected_calibration_error,
    evaluate_baseline_model_calibration,
    load_evaluation_calibration_config,
    load_evaluation_config,
)

CONFIG_PATH = Path(
    "configs/evaluation/manufacturing_attrition_v1.yaml"
)


def _readonly_probabilities(
    values: list[float],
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


def _config(
    *,
    bins: int = 10,
) -> EvaluationCalibrationConfig:
    return EvaluationCalibrationConfig(
        expected_calibration_error_enabled=True,
        bin_count=bins,
        binning="uniform",
        calibration_intercept_enabled=False,
        calibration_slope_enabled=False,
    )


def _score_dataset(
    *,
    split: str,
    targets: list[int],
    probabilities: list[float],
    source_start: int,
) -> ModelScoreDataset:
    start_date = date(2024, 1, 1)
    row_count = len(targets)

    return ModelScoreDataset(
        model_id="example_model",
        split=split,
        feature_names=("feature_a",),
        probabilities=_readonly_probabilities(
            probabilities
        ),
        targets=_readonly_targets(targets),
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


def _model_scores() -> BaselineModelScores:
    model = FittedBaselineModel(
        model_id="example_model",
        implementation="custom",
        parameters=(),
        evaluation_seed=20260729,
        estimator_random_state=None,
        feature_names=("feature_a",),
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
            probabilities=[0.1, 0.4, 0.35, 0.8],
            source_start=0,
        ),
        validation=_score_dataset(
            split="validation",
            targets=[0, 1, 0, 1],
            probabilities=[0.2, 0.7, 0.3, 0.9],
            source_start=4,
        ),
        test=_score_dataset(
            split="test",
            targets=[1, 0, 1, 0],
            probabilities=[0.6, 0.1, 0.8, 0.2],
            source_start=8,
        ),
    )


def test_loads_calibration_configuration() -> None:
    evaluation_config = load_evaluation_config(
        CONFIG_PATH
    )

    config = load_evaluation_calibration_config(
        evaluation_config
    )

    assert (
        config.expected_calibration_error_enabled
        is True
    )
    assert config.bin_count == 10
    assert config.binning == "uniform"
    assert config.calibration_intercept_enabled is False
    assert config.calibration_slope_enabled is False


def test_expected_calibration_error_matches_manual_example() -> None:
    result = calculate_expected_calibration_error(
        model_id="example",
        split="test",
        targets=_readonly_targets([0, 1, 1, 0]),
        probabilities=_readonly_probabilities(
            [0.05, 0.15, 0.85, 0.95]
        ),
        config=_config(bins=2),
    )

    assert result.expected_calibration_error == pytest.approx(
        0.4
    )
    assert result.bins[0].row_count == 2
    assert result.bins[0].mean_probability == pytest.approx(
        0.1
    )
    assert result.bins[0].observed_event_rate == 0.5
    assert result.bins[0].weighted_contribution == pytest.approx(
        0.2
    )
    assert result.bins[1].weighted_contribution == pytest.approx(
        0.2
    )


def test_internal_edges_enter_higher_bin() -> None:
    result = calculate_expected_calibration_error(
        model_id="example",
        split="test",
        targets=_readonly_targets([0, 1, 0, 1]),
        probabilities=_readonly_probabilities(
            [0.0, 0.1, 0.999, 1.0]
        ),
        config=_config(),
    )

    assert result.bins[0].row_count == 1
    assert result.bins[1].row_count == 1
    assert result.bins[9].row_count == 2
    assert result.bins[0].lower_inclusive is True
    assert result.bins[0].upper_inclusive is False
    assert result.bins[9].upper_inclusive is True


def test_empty_bins_are_explicitly_unavailable() -> None:
    result = calculate_expected_calibration_error(
        model_id="example",
        split="validation",
        targets=_readonly_targets([0, 1]),
        probabilities=_readonly_probabilities([0.05, 0.95]),
        config=_config(),
    )

    empty_bin = result.bins[4]

    assert empty_bin.row_count == 0
    assert empty_bin.positive_count == 0
    assert empty_bin.mean_probability is None
    assert empty_bin.observed_event_rate is None
    assert empty_bin.absolute_gap is None
    assert empty_bin.weighted_contribution == 0.0


def test_bin_counts_and_contributions_reconcile() -> None:
    result = calculate_expected_calibration_error(
        model_id="example",
        split="validation",
        targets=_readonly_targets(
            [0, 1, 1, 0, 1]
        ),
        probabilities=_readonly_probabilities(
            [0.02, 0.12, 0.52, 0.82, 1.0]
        ),
        config=_config(),
    )

    assert sum(
        bin_result.row_count
        for bin_result in result.bins
    ) == result.row_count

    assert sum(
        bin_result.positive_count
        for bin_result in result.bins
    ) == 3

    assert sum(
        bin_result.weighted_contribution
        for bin_result in result.bins
    ) == pytest.approx(
        result.expected_calibration_error
    )


def test_repeated_calculation_is_deterministic() -> None:
    arguments = {
        "model_id": "example",
        "split": "test",
        "targets": _readonly_targets([0, 1, 0, 1]),
        "probabilities": _readonly_probabilities(
            [0.1, 0.4, 0.6, 0.9]
        ),
        "config": _config(),
    }

    first = calculate_expected_calibration_error(
        **arguments
    )
    second = calculate_expected_calibration_error(
        **arguments
    )

    assert first == second


def test_evaluates_all_supervised_model_splits() -> None:
    result = evaluate_baseline_model_calibration(
        scores=_model_scores(),
        config=_config(),
    )

    assert result.model_id == "example_model"
    assert [
        split_result.split
        for split_result in result.splits
    ] == [
        "train",
        "validation",
        "test",
    ]

    for split_result in result.splits:
        assert split_result.bin_count == 10
        assert (
            sum(
                bin_result.row_count
                for bin_result in split_result.bins
            )
            == split_result.row_count
        )


def test_rejects_enabled_calibration_intercept() -> None:
    with pytest.raises(
        EvaluationCalibrationError,
        match="Calibration intercept is not implemented",
    ):
        EvaluationCalibrationConfig(
            expected_calibration_error_enabled=True,
            bin_count=10,
            binning="uniform",
            calibration_intercept_enabled=True,
            calibration_slope_enabled=False,
        )


def test_rejects_non_binary_targets() -> None:
    with pytest.raises(
        EvaluationCalibrationError,
        match="targets must be binary",
    ):
        calculate_expected_calibration_error(
            model_id="example",
            split="test",
            targets=np.asarray(
                [0, 1, 2],
                dtype=np.int8,
            ),
            probabilities=_readonly_probabilities(
                [0.1, 0.5, 0.9]
            ),
            config=_config(),
        )


def test_rejects_probabilities_outside_unit_interval() -> None:
    with pytest.raises(
        EvaluationCalibrationError,
        match=r"within \[0, 1\]",
    ):
        calculate_expected_calibration_error(
            model_id="example",
            split="test",
            targets=_readonly_targets([0, 1]),
            probabilities=_readonly_probabilities(
                [-0.1, 1.1]
            ),
            config=_config(),
        )


def test_calibration_import_does_not_import_sklearn_or_pandas() -> None:
    script = """
import sys

from opensynhr.evaluation.calibration import (
    EvaluationCalibrationConfig,
    calculate_expected_calibration_error,
)

assert "sklearn" not in sys.modules
assert "pandas" not in sys.modules

print(EvaluationCalibrationConfig.__name__)
print(calculate_expected_calibration_error.__name__)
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
        "EvaluationCalibrationConfig",
        "calculate_expected_calibration_error",
    ]
